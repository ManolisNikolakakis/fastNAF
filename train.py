import os
import os.path as osp
import math
import time
import argparse
from datetime import datetime

import numpy as np
import torch
import imageio.v2 as iio

from src.config.configloading import load_config
from src.render import render, run_network
from src.trainer import Trainer
from src.loss import calc_mse_loss, calc_prior_regularization_loss
from src.utils import get_psnr, get_mse, get_psnr_3d, get_ssim_3d, cast_to_image

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True, help="config file")
parser.add_argument("--seed", type=int, default=None, help="global seed (default 42); appends _s<seed> to expname")
parser.add_argument("--resume", action="store_true", help="resume from <expdir>/<expname>/ckpt.tar")
args = parser.parse_args()
cfg = load_config(args.config)

seed = 42 if args.seed is None else args.seed
if args.seed is not None:
    cfg["exp"]["expname"] += f"_s{seed}"
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
torch.backends.cudnn.deterministic = True
if args.resume:
    cfg["train"]["resume"] = True

if os.name == "nt":  # keep Windows from sleeping during training (cleared on exit)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)

if cfg["wandb"]:
    import wandb
    os.makedirs(cfg["exp"]["expdir"], exist_ok=True)
    wandb.init(dir=cfg["exp"]["expdir"], project=f"fastNAF_{datetime.now().strftime('%m%d%Y')}",
               name=cfg["exp"]["expname"] + ("_resume" if cfg["train"]["resume"] else ""), config=cfg)

device = torch.device("cuda")


class BasicTrainer(Trainer):
    def __init__(self):
        super().__init__(cfg, device)
        # Change weight (CW): per-voxel trust in the prior in [0, 1], multiplies the voxel-wise prior loss
        self.prior_wmap = None
        if cfg.get("prior_voxel_weight"):
            self.prior_wmap = torch.tensor(np.load(cfg["prior_voxel_weight"]), dtype=torch.float32, device=device).flatten()

    def compute_loss(self, data, global_step, idx_epoch):
        rays = data["rays"].reshape(-1, 8)
        projs = data["projs"].reshape(-1)
        prior_recon = data["prior_recon"].squeeze() if "prior_recon" in data else None
        r = self.conf["render"]
        projs_pred = render(rays, self.net, r["n_samples"], r["perturb"], self.netchunk, prior_recon, self.use_rho)

        loss = {"loss": 0.}
        if self.conf.get("prior_loss", False) and prior_recon is not None:
            # CAPL: prior weight decays from w0 to 0 (cosine) over decay_epochs; projection weight = 1 - prior weight
            w0, decay = self.conf.get("prior_initial_weight", 1), self.conf.get("prior_decay_epochs", 300)
            prior_weight = 0.5 * w0 * (1 + math.cos(math.pi * min(idx_epoch, decay) / decay))
            calc_mse_loss(loss, projs, projs_pred, 1.0 - prior_weight)
            if idx_epoch < decay:  # voxel-wise MSE to the prior at 8192 random voxels
                voxels_flat = self.eval_dset.voxels.reshape(-1, 3)
                idx = torch.randint(0, voxels_flat.shape[0], (8192,), device=voxels_flat.device)
                pred = run_network(voxels_flat[idx], self.net, self.netchunk, prior_recon, self.use_rho)
                calc_prior_regularization_loss(loss, pred.squeeze(), prior_recon.flatten()[idx], prior_weight,
                                               self.prior_wmap[idx] if self.prior_wmap is not None else None)
        else:
            calc_mse_loss(loss, projs, projs_pred)

        for k in loss:
            self.writer.add_scalar(f"train/{k}", loss[k].item(), global_step)
        if self.conf["wandb"] and global_step % 10 == 0:
            wandb.log({"train/loss": loss["loss"].item(), "train/epoch": idx_epoch,
                       "train/lr": self.optimizer.param_groups[0]["lr"]}, step=global_step)
        return loss["loss"]

    def eval_step(self, global_step, idx_epoch):
        # One random validation projection (proj metrics) and the full volume (psnr_3d, ssim_3d)
        select_ind = np.random.choice(len(self.eval_dset))
        projs = self.eval_dset.projs[select_ind]
        rays = self.eval_dset.rays[select_ind].reshape(-1, 8)
        prior_recon = self.eval_dset.prior_recon
        n_samples = self.conf["render"]["n_samples"]
        projs_pred = torch.cat([render(rays[i:i + self.n_rays], self.net, n_samples, False, self.netchunk, prior_recon, self.use_rho)
                                for i in range(0, rays.shape[0], self.n_rays)], 0).reshape(projs.shape)
        image = self.eval_dset.image
        image_pred = run_network(self.eval_dset.voxels, self.net, self.netchunk, prior_recon, self.use_rho).squeeze()

        stats = {
            "proj_mse": get_mse(projs_pred, projs),
            "proj_psnr": get_psnr(projs_pred, projs),
            "psnr_3d": get_psnr_3d(image_pred, image),
            "ssim_3d": get_ssim_3d(image_pred, image),
        }
        step = image.shape[-1] // 5  # 5 axial slices: GT (top row) vs prediction
        show_density = torch.cat([torch.cat([image[..., i], image_pred[..., i]], dim=0) for i in range(0, 5 * step, step)], dim=1)
        show_proj = torch.cat([projs, projs_pred], dim=1)
        self.writer.add_image("eval/density (row1: gt, row2: pred)", cast_to_image(show_density), global_step, dataformats="HWC")
        self.writer.add_image("eval/projection (left: gt, right: pred)", cast_to_image(show_proj), global_step, dataformats="HWC")
        for k, v in stats.items():
            self.writer.add_scalar(f"eval/{k}", v, global_step)
        if self.conf["wandb"]:
            wandb.log({f"eval/{k}": v for k, v in stats.items()}, step=global_step)

        out = osp.join(self.evaldir, f"epoch_{idx_epoch:05d}")
        os.makedirs(out, exist_ok=True)
        # save_eval_volume: final -> prediction volume only at the last epoch, no GT copy (saves disk)
        final_only = self.conf.get("save_eval_volume") == "final"
        if not final_only or idx_epoch == self.epochs:
            np.save(osp.join(out, "image_pred.npy"), image_pred.cpu().numpy())
        if not final_only:
            np.save(osp.join(out, "image_gt.npy"), image.cpu().numpy())
        iio.imwrite(osp.join(out, "slice_show_row1_gt_row2_pred.png"), (cast_to_image(show_density) * 255).astype(np.uint8).squeeze(-1))
        iio.imwrite(osp.join(out, "proj_show_left_gt_right_pred.png"), (cast_to_image(show_proj) * 255).astype(np.uint8).squeeze(-1))
        with open(osp.join(out, "stats.txt"), "w") as f:
            for k, v in stats.items():
                f.write("%s: %f\n" % (k, v.item()))
        return stats


start_time = time.time()
BasicTrainer().start()
print(f"Training completed in {(time.time() - start_time) / 3600:.2f} h")
if cfg["wandb"]:
    wandb.finish()
