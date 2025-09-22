import os
import os.path as osp
import torch
import imageio.v2 as iio
import numpy as np
import argparse
import wandb

from src.config.configloading import load_config
from src.render import render, run_network
from src.trainer import Trainer
from src.loss import calc_mse_loss, calc_fdk_regularization_loss
from src.utils import get_psnr, get_mse, get_psnr_3d, get_ssim_3d, cast_to_image

# Reproducibility
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
torch.backends.cudnn.deterministic = True


def config_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config/abdomen_50.yaml",
                        help="configs file path")
    return parser

parser = config_parser()
args = parser.parse_args()

cfg = load_config(args.config)
if cfg['wandb']==True:
    wandb.init(
        project="fastNAF_20092025",
        name=cfg['exp']['expname'],
        config=cfg
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BasicTrainer(Trainer):
    def __init__(self):
        """
        Basic network trainer.
        """
        super().__init__(cfg, device)
        print(f"[Start] exp: {cfg['exp']['expname']}, net: Basic network")

    def compute_loss(self, data, global_step, idx_epoch):
        rays = data["rays"].reshape(-1, 8)
        projs = data["projs"].reshape(-1)
        fdk_recon = None
        attn_importance_map = None
        if "fdk_recon" in data:
            fdk_recon = data.get("fdk_recon", None).squeeze()
        if "attn_importance_map" in data:
            attn_importance_map = data.get("attn_importance_map", None).squeeze()
        ret = render(
            rays, self.net, self.net_fine,
            fdk_recon=fdk_recon,
            attn_importance_map=attn_importance_map,
            use_anatomy_sampling=self.conf["render"].get("use_anatomy_sampling", False),
            n_samples=self.conf["render"]["n_samples"],
            n_fine=self.conf["render"]["n_fine"],
            perturb=self.conf["render"]["perturb"] and idx_epoch < self.conf["render"]["perturb_epochs"],
            netchunk=self.conf["render"]["netchunk"],
            raw_noise_std=self.conf["render"]["raw_noise_std"],
            method=self.conf["render"]["method"]
        )

        projs_pred = ret["acc"]

        loss = {"loss": 0.}
        fdk_loss = self.conf.get("fdk_loss", False)
        if fdk_loss and fdk_recon is not None:
            initial_weight = self.conf.get("fdk_initial_weight", 1)
            decay_epochs = self.conf.get("fdk_decay_epochs", 50)
            fdk_weight = initial_weight * torch.exp(torch.tensor(-5.0 * idx_epoch / decay_epochs))
            rendering_weight = 1.0 - fdk_weight
            calc_mse_loss(loss, projs, projs_pred, rendering_weight.item())
            if idx_epoch < decay_epochs:
                print(f"Epoch {idx_epoch}: Using FDK regularization with weight {fdk_weight.item():.4f}")
                neural_volume = run_network(
                    self.eval_dset.voxels,
                    self.net_fine if self.net_fine is not None else self.net,
                    self.netchunk,
                    self.conf["render"]["method"],
                    fdk_recon
                ).squeeze()
                calc_fdk_regularization_loss(loss, neural_volume, fdk_recon, fdk_weight.item())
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
        fdk_recon = self.eval_dset.fdk_recon
        attn_importance_map = self.eval_dset.attn_importance_map
        H, W = projs.shape
        projs_pred = []
        for i in range(0, rays.shape[0], self.n_rays):
            projs_pred.append(render(
                rays[i:i+self.n_rays], self.net, self.net_fine,
                fdk_recon=fdk_recon,
                attn_importance_map=attn_importance_map,
                use_anatomy_sampling=self.conf["render"].get("use_anatomy_sampling", False),
                n_samples=self.conf["render"]["n_samples"],
                n_fine=self.conf["render"]["n_fine"],
                perturb=self.conf["render"]["perturb"] and idx_epoch < self.conf["render"]["perturb_epochs"],
                netchunk=self.conf["render"]["netchunk"],
                raw_noise_std=self.conf["render"]["raw_noise_std"],
                method=self.conf["render"]["method"]
            )["acc"])
        projs_pred = torch.cat(projs_pred, 0).reshape(H, W)

        # Evaluate density
        image = self.eval_dset.image
        image_pred = run_network(self.eval_dset.voxels, self.net_fine if self.net_fine is not None else self.net, 
                            self.netchunk, self.conf["render"]["method"], fdk_recon)
        image_pred = image_pred.squeeze()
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
        np.save(osp.join(eval_save_dir, "image_pred.npy"), image_pred.cpu().detach().numpy())
        np.save(osp.join(eval_save_dir, "image_gt.npy"), image.cpu().detach().numpy())
        iio.imwrite(osp.join(eval_save_dir, "slice_show_row1_gt_row2_pred.png"), (cast_to_image(show_density)*255).astype(np.uint8))
        iio.imwrite(osp.join(eval_save_dir, "proj_show_left_gt_right_pred.png"), (cast_to_image(show_proj)*255).astype(np.uint8))
        with open(osp.join(eval_save_dir, "stats.txt"), "w") as f: 
            for key, value in loss.items(): 
                f.write("%s: %f\n" % (key, value.item()))

        return loss


trainer = BasicTrainer()
trainer.start()
wandb.finish()
        
