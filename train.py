import os.path as osp
import torch
import imageio.v2 as iio
import numpy as np
import argparse
import wandb
import math
from datetime import datetime
import os

from src.config.configloading import load_config
from src.render import render, run_network
from src.trainer import Trainer
from src.loss import calc_mse_loss, calc_prior_regularization_loss
from src.utils import get_psnr, get_mse, get_psnr_3d, get_ssim_3d, cast_to_image
import time

def config_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config/abdomen_50.yaml",
                        help="configs file path")
    parser.add_argument("--seed", type=int, default=None,
                        help="global seed (default 42); if given, _s<seed> is appended to expname")
    parser.add_argument("--resume", action="store_true",
                        help="resume from <expdir>/<expname>/ckpt.tar (overrides train.resume)")
    return parser

parser = config_parser()
args = parser.parse_args()

cfg = load_config(args.config)

# Reproducibility (default seed 42, as in all earlier runs)
seed = 42 if args.seed is None else args.seed
if args.seed is not None:
    cfg["exp"]["expname"] += f"_s{seed}"
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
torch.backends.cudnn.deterministic = True

if args.resume:
    cfg["train"]["resume"] = True

# Keep Windows awake while training: on 2026-11-02 two runs were killed when the
# laptop entered Modern Standby on idle timeout. Cleared automatically on exit.
if os.name == "nt":
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)

if cfg['wandb']==True:
    current_date = datetime.now().strftime("%m%d%Y")
    os.makedirs(cfg['exp']['expdir'], exist_ok=True)  # local wandb files next to the runs, not in the repo
    wandb.init(
        dir=cfg['exp']['expdir'],
        project=f"fastNAF_{current_date}",
        name=cfg['exp']['expname'] + ("_resume" if cfg["train"]["resume"] else ""),
        config=cfg
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BasicTrainer(Trainer):
    def __init__(self):
        """
        Basic network trainer.
        """
        super().__init__(cfg, device)
        self.sp_diag = float(np.linalg.norm(self.eval_dset.geo.sVoxel))  # volume diagonal (world units)
        # Opt-in change-aware prior (2026-11-12, E2): .npy volume on the prior's grid/orientation, values in [0, 1],
        # multiplies the voxel-wise prior MSE. Absent -> unchanged behaviour.
        self.prior_wmap = None
        if cfg.get("prior_voxel_weight"):
            self.prior_wmap = torch.tensor(np.load(cfg["prior_voxel_weight"]), dtype=torch.float32, device=device).flatten()
            print(f"[prior] voxel weight map {cfg['prior_voxel_weight']}, mean {self.prior_wmap.mean().item():.3f}")
        print(f"[Start] exp: {cfg['exp']['expname']}, net: Basic network")

    def compute_loss(self, data, global_step, idx_epoch):
        rays = data["rays"].reshape(-1, 8)
        projs = data["projs"].reshape(-1)
        prior_recon = None
        if "prior_recon" in data:
            prior_recon = data.get("prior_recon", None).squeeze()

        # Stochastic preconditioning (Ling et al. 2025): jitter render queries with sigma decaying
        # exponentially from sp_alpha0 * volume diagonal to 1% of that at sp_decay_epochs, then 0.
        sp_sigma = 0.0
        sp_alpha0 = self.conf.get("sp_alpha0", 0.0)
        if sp_alpha0 > 0 and idx_epoch < self.conf["sp_decay_epochs"]:
            sp_sigma = sp_alpha0 * self.sp_diag * 0.01 ** (idx_epoch / self.conf["sp_decay_epochs"])

        ret = render(
            rays, self.net, self.net_fine,
            prior_recon=prior_recon,
            n_samples=self.conf["render"]["n_samples"],
            n_fine=self.conf["render"]["n_fine"],
            perturb=self.conf["render"]["perturb"],
            netchunk=self.conf["render"]["netchunk"],
            raw_noise_std=self.conf["render"]["raw_noise_std"],
            coord_noise_std=self.conf["render"]["coord_noise_std"],
            method=self.conf["render"]["method"],
            use_anatomy_sampling=self.conf["render"].get("use_anatomy_sampling", False),
            anatomy=self.anatomy,
            uniform_frac=self.conf["render"].get("uniform_frac", 0.3),
            use_rho_coordinate=self.conf.get("rho_coordinate", False),
            sp_sigma=sp_sigma
        )
        projs_pred = ret["acc"]

        loss = {"loss": 0.}
        prior_loss = self.conf.get("prior_loss", False)
        if prior_loss and prior_recon is not None:
            initial_weight = self.conf.get("prior_initial_weight", 1)
            decay_epochs = self.conf.get("prior_decay_epochs", 300)
            schedule = self.conf.get("prior_schedule", "cosine")
            if schedule == "cosine":  # ReNAF: annealed to 0 at decay_epochs
                prior_weight = 0.5 * initial_weight * (1 + math.cos(math.pi * min(idx_epoch, decay_epochs) / decay_epochs))
                prior_active = idx_epoch < decay_epochs
            elif schedule == "constant":  # ablation: no annealing, same weight for all of training
                prior_weight = initial_weight
                prior_active = True
            else:
                raise ValueError(f"Unknown prior_schedule {schedule}")
            rendering_weight = 1.0 - prior_weight
            calc_mse_loss(loss, projs, projs_pred, rendering_weight)
            if prior_active:
                net = self.net_fine if self.net_fine is not None else self.net
                n_samples = 8192
                voxels_flat = self.eval_dset.voxels.reshape(-1, 3)
                indices = torch.randint(0, voxels_flat.shape[0], (n_samples,), device=voxels_flat.device)
                sampled_voxels = voxels_flat[indices]
                sampled_prior = prior_recon.flatten()[indices]
                neural_samples = run_network(sampled_voxels, net, self.netchunk,
                                            self.conf["render"]["method"], prior_recon,
                                            use_rho_coordinate=self.conf.get("rho_coordinate", False))
                calc_prior_regularization_loss(loss, neural_samples.squeeze(), sampled_prior, prior_weight,
                                               self.prior_wmap[indices] if self.prior_wmap is not None else None)
        else:
            calc_mse_loss(loss, projs, projs_pred)

        # Log
        for ls in loss.keys():
            self.writer.add_scalar(f"train/{ls}", loss[ls].item(), global_step)
        if self.conf["wandb"] == True:
            if self.global_step % 10 == 0:  # Log every 10 steps to avoid spam
                wandb.log({
                    "train/loss": loss["loss"].item(),
                    "train/epoch": idx_epoch,
                    "train/lr": self.optimizer.param_groups[0]['lr']
                }, step=self.global_step)

        return loss["loss"]

    def eval_step(self, global_step, idx_epoch):
        """
        Evaluation step
        """
        # Evaluate projection
        select_ind = np.random.choice(len(self.eval_dset))
        projs = self.eval_dset.projs[select_ind]
        rays = self.eval_dset.rays[select_ind].reshape(-1, 8)
        prior_recon = self.eval_dset.prior_recon
        H, W = projs.shape
        projs_pred = []

        use_rho = self.conf.get("rho_coordinate", False)
        render_conf = {**self.conf["render"], "perturb": False, "coord_noise_std": 0.0, "use_rho_coordinate": use_rho}

        for i in range(0, rays.shape[0], self.n_rays):
            projs_pred.append(render(rays[i:i+self.n_rays], self.net, self.net_fine,
                                prior_recon=prior_recon,
                                **render_conf)["acc"])

        projs_pred = torch.cat(projs_pred, 0).reshape(H, W)

        # Evaluate density
        image = self.eval_dset.image
        net = self.net_fine if self.net_fine is not None else self.net

        n_voxels_total = int(np.prod(self.eval_dset.geo.nVoxel))
        if n_voxels_total > 40_000_000:
            # Offload large tensors to CPU to free GPU memory for eval
            torch.cuda.empty_cache()
            prior_recon_device = prior_recon.device if prior_recon is not None else None
            if prior_recon is not None:
                prior_recon = prior_recon.cpu()
            self.eval_dset.image = self.eval_dset.image.cpu()
            self.eval_dset.voxels = self.eval_dset.voxels.cpu()

            #import pdb; pdb.set_trace()
            voxels_flat = self.eval_dset.voxels.reshape(-1, 3)
            image_pred_list = []
            batch_size = 500_000

            for i in range(0, voxels_flat.shape[0], batch_size):
                batch = voxels_flat[i:i+batch_size].cuda()
                pred = run_network(batch, net, self.netchunk, self.conf["render"]["method"],
                                   prior_recon.cuda() if prior_recon is not None else None,
                                   coord_noise_std=0.0, use_rho_coordinate=use_rho)
                image_pred_list.append(pred.squeeze().cpu())

            image_pred = torch.cat(image_pred_list, 0).reshape(self.eval_dset.image.shape)

            # Restore tensors back to GPU
            if prior_recon is not None:
                prior_recon = prior_recon.to(prior_recon_device)
            image = image.cuda()
            image_pred = image_pred.cuda()
            self.eval_dset.image = self.eval_dset.image.cuda()
            self.eval_dset.voxels = self.eval_dset.voxels.cuda()
        else:
            image_pred = run_network(self.eval_dset.voxels, net, self.netchunk,
                                     self.conf["render"]["method"], prior_recon,
                                     coord_noise_std=0.0, use_rho_coordinate=use_rho).squeeze()

        loss = {
            "proj_mse": get_mse(projs_pred, projs),
            "proj_psnr": get_psnr(projs_pred, projs),
            "psnr_3d": get_psnr_3d(image_pred, image),
            "ssim_3d": get_ssim_3d(image_pred, image),
        }

        # Logging
        show_slice = 5
        show_step = image.shape[-1]//show_slice
        show_image = image[...,::show_step]
        show_image_pred = image_pred[...,::show_step]
        show = []
        for i_show in range(show_slice):
            show.append(torch.concat([show_image[..., i_show], show_image_pred[..., i_show]], dim=0))
        show_density = torch.concat(show, dim=1)
        show_proj = torch.concat([projs, projs_pred], dim=1)

        self.writer.add_image("eval/density (row1: gt, row2: pred)", cast_to_image(show_density), global_step, dataformats="HWC")
        self.writer.add_image("eval/projection (left: gt, right: pred)", cast_to_image(show_proj), global_step, dataformats="HWC")

        for ls in loss.keys():
            self.writer.add_scalar(f"eval/{ls}", loss[ls], global_step)
        if self.conf["wandb"]==True:
            wandb.log({
                "eval/proj_mse": loss["proj_mse"],
                "eval/proj_psnr": loss["proj_psnr"],
                "eval/psnr_3d": loss["psnr_3d"],
                "eval/ssim_3d": loss["ssim_3d"],
                "eval/density_comparison": wandb.Image(cast_to_image(show_density), caption="Top: GT, Bottom: Pred"),
                "eval/projection_comparison": wandb.Image(cast_to_image(show_proj), caption="Left: GT, Right: Pred")
            }, step=self.global_step)

        # Save
        eval_save_dir = osp.join(self.evaldir, f"epoch_{idx_epoch:05d}")
        os.makedirs(eval_save_dir, exist_ok=True)
        # Opt-in disk saver (2026-11-17): `save_eval_volume: final` writes image_pred.npy only at the last epoch and no GT
        # copy (stats.txt + PNGs still at every eval). Absent -> unchanged: both volumes at every eval.
        final_only = self.conf.get("save_eval_volume") == "final"
        if not final_only or idx_epoch == self.epochs:
            np.save(osp.join(eval_save_dir, "image_pred.npy"), image_pred.cpu().detach().numpy())
        if not final_only:
            np.save(osp.join(eval_save_dir, "image_gt.npy"), image.cpu().detach().numpy())
        iio.imwrite(osp.join(eval_save_dir, "slice_show_row1_gt_row2_pred.png"), (cast_to_image(show_density)*255).astype(np.uint8).squeeze(-1))
        iio.imwrite(osp.join(eval_save_dir, "proj_show_left_gt_right_pred.png"), (cast_to_image(show_proj)*255).astype(np.uint8).squeeze(-1))
        with open(osp.join(eval_save_dir, "stats.txt"), "w") as f:
            for key, value in loss.items():
                f.write("%s: %f\n" % (key, value.item()))

        return loss

start_time = time.time()
trainer = BasicTrainer()

trainer.start()
total_time = (time.time() - start_time)/3600

print(f"\n{'='*50}")
print(f"Training completed in {total_time:.2f}h")
print(f"{'='*50}")

wandb.finish()
