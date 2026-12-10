import os
import os.path as osp
import json
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm, trange
from shutil import copyfile
import numpy as np
from src.utils import create_anatomy_mask

from .dataset import TIGREDataset as Dataset
from .network import get_network
from .encoder import get_encoder
from .render import run_network


class Trainer:
    def __init__(self, cfg, device="cuda"):

        # Args
        self.global_step = 0
        self.conf = cfg
        self.n_fine = cfg["render"]["n_fine"]
        self.epochs = cfg["train"]["epoch"]
        self.i_eval = cfg["log"]["i_eval"]
        self.i_save = cfg["log"]["i_save"]
        self.netchunk = cfg["render"]["netchunk"]
        self.n_rays = cfg["train"]["n_rays"]
  
        # Log direcotry
        self.expdir = osp.join(cfg["exp"]["expdir"], cfg["exp"]["expname"])
        self.ckptdir = osp.join(self.expdir, "ckpt.tar")
        self.ckptdir_backup = osp.join(self.expdir, "ckpt_backup.tar")
        self.evaldir = osp.join(self.expdir, "eval")
        os.makedirs(self.evaldir, exist_ok=True)

        # Dataset
        train_dset = Dataset(
            cfg["exp"]["datadir"],
            cfg["train"]["n_rays"],
            "train",
            device,
            cfg.get("prior_path"),
            cfg.get("rho_coordinate", False),
            cfg.get("render", {}).get("use_anatomy_sampling", False),
            cfg.get("prior_minmax", True),
        )
        self.anatomy = train_dset.anatomy

        # Projection percentages
        proj_percent = float(cfg["exp"]["projection_percentage"])
        num_proj = len(train_dset.projs)
        subset = max(1, int(num_proj * proj_percent / 100))
        indices = torch.linspace(0, num_proj - 1, subset, dtype=torch.long)
        train_dset.projs = train_dset.projs[indices]
        train_dset.rays = train_dset.rays[indices]
        print(f"[Projection Percentage] Using {subset}/{num_proj} projections ({proj_percent}%) for training.")

        self.eval_dset = Dataset(
            cfg["exp"]["datadir"],
            cfg["train"]["n_rays"],
            "val",
            device,
            cfg.get("prior_path"),
            cfg.get("rho_coordinate", False),
            cfg.get("render", {}).get("use_anatomy_sampling", False),
            cfg.get("prior_minmax", True),
            ) if self.i_eval > 0 else None

        self.train_dloader = torch.utils.data.DataLoader(train_dset, batch_size=cfg["train"]["n_batch"])
        self.voxels = self.eval_dset.voxels if self.i_eval > 0 else None
        
        self.anatomy_mask = None
        #if cfg.get("prior_path") is not None and hasattr(train_dset, 'prior_recon'):
            #mask_threshold = cfg.get("prior_mask_threshold", 0.1)
            #mask_erode = cfg.get("prior_mask_erode", 2)
            #print(f"Creating anatomy mask (threshold={mask_threshold}, erode={mask_erode})...")
            #self.anatomy_mask = create_anatomy_mask(train_dset.prior_recon, threshold=mask_threshold, erode_iterations=mask_erode)
            #active_pct = 100 * self.anatomy_mask.mean().item()
            #print(f"Anatomy mask created: {self.anatomy_mask.sum().item()}/{self.anatomy_mask.numel()} active voxels ({active_pct:.1f}%)")
    
        # Network
        network = get_network(cfg["network"]["net_type"])
        cfg["network"].pop("net_type", None)
        encoder = get_encoder(**cfg["encoder"])
        self.net = network(encoder, **cfg["network"]).to(device)
        grad_vars = list(self.net.parameters())
        self.net_fine = None
        if self.n_fine > 0:
            self.net_fine = network(encoder, **cfg["network"]).to(device)
            grad_vars += list(self.net_fine.parameters())

        # Voxel-centre box (world units) used to look up the prior for rho_coordinate
        geo = train_dset.geo
        prior_box = tuple(torch.tensor(x, dtype=torch.float32, device=device)
                          for x in (geo.offOrigin, geo.sVoxel / 2 - geo.dVoxel / 2))
        for net in (self.net, self.net_fine):
            if net is not None:
                net.prior_box = prior_box

        # Optimizer
        self.optimizer = torch.optim.Adam(params=grad_vars, lr=cfg["train"]["lrate"], betas=(0.9, 0.999))
        # self.lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        #     optimizer=self.optimizer, gamma=cfg["train"]["lrate_gamma"])
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer=self.optimizer, step_size=cfg["train"]["lrate_step"], gamma=cfg["train"]["lrate_gamma"])

        # Load checkpoints
        self.epoch_start = 0
        if cfg["train"]["resume"] and osp.exists(self.ckptdir):
            print(f"Load checkpoints from {self.ckptdir}.")
            ckpt = torch.load(self.ckptdir)
            self.epoch_start = ckpt["epoch"] + 1
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.global_step = self.epoch_start * len(self.train_dloader)
            self.net.load_state_dict(ckpt["network"])
            if self.n_fine > 0:
                self.net_fine.load_state_dict(ckpt["network_fine"])
            if "lr_scheduler" in ckpt:
                self.lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
            if "rng_torch" in ckpt:
                torch.set_rng_state(ckpt["rng_torch"])
                torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
                np.random.set_state(ckpt["rng_numpy"])

        # Summary writer
        self.writer = SummaryWriter(self.expdir)
        self.writer.add_text("parameters", self.args2string(cfg), global_step=0)

    def args2string(self, hp):
        """
        Transfer args to string.
        """
        json_hp = json.dumps(hp, indent=2)
        return "".join("\t" + line for line in json_hp.splitlines(True))

    def warmstart(self, n_iters, n_samples=8192):
        """NeRP-style weight warm-start: fit the network to the prior volume (voxel MSE, same
        sampling as the prior loss) with its own Adam before projection training starts."""
        prior = self.eval_dset.prior_recon
        assert prior is not None, "prior_warmstart_iters needs prior_path"
        voxels, target = self.eval_dset.voxels.reshape(-1, 3), prior.flatten()
        use_rho = self.conf.get("rho_coordinate", False)
        # optional (2026-11-16): weight the pre-fit MSE by the change-aware voxel weight (prior_voxel_weight); default off
        wmap = getattr(self, "prior_wmap", None) if self.conf.get("prior_warmstart_weighted", False) else None
        assert wmap is not None or not self.conf.get("prior_warmstart_weighted", False), "needs prior_voxel_weight"
        for net in (self.net, self.net_fine):
            if net is None:
                continue
            # optional NeRP settings (2026-11-16); defaults = previous behaviour (train lrate, no weight decay)
            opt = torch.optim.Adam(net.parameters(), lr=self.conf.get("prior_warmstart_lrate", self.conf["train"]["lrate"]),
                                   betas=(0.9, 0.999), weight_decay=self.conf.get("prior_warmstart_weight_decay", 0.0))
            for _ in trange(n_iters, desc="warm-start"):
                idx = torch.randint(0, voxels.shape[0], (n_samples,), device=voxels.device)
                pred = run_network(voxels[idx], net, self.netchunk, self.conf["render"]["method"],
                                   prior, use_rho_coordinate=use_rho).squeeze(-1)
                err = (pred - target[idx]) ** 2
                loss = torch.mean(err * wmap[idx]) if wmap is not None else torch.mean(err)
                opt.zero_grad()
                loss.backward()
                opt.step()
            tqdm.write(f"[WARM-START] {n_iters} iters, final prior MSE {loss.item():.3g}")

    def update_level_mask(self, idx_epoch):
        """Coarse-to-fine hash-level masking (FACT / Neuralangelo style): start with
        level_mask_start levels and unlock one more every level_mask_epochs epochs."""
        n_start = self.conf.get("level_mask_start", 0)
        if n_start <= 0:
            return
        enc = self.net.encoder
        n_active = min(enc.num_levels, n_start + idx_epoch // self.conf["level_mask_epochs"])
        mask = (torch.arange(enc.num_levels, device=enc.embeddings.device) < n_active).float()
        mask = mask.repeat_interleave(enc.level_dim)  # encoder output is level-major [L * C]
        for net in (self.net, self.net_fine):
            if net is not None:
                net.level_mask = mask

    def start(self):
        """
        Main loop.
        """
        def fmt_loss_str(losses):
            return "".join(", " + k + ": " + f"{losses[k].item():.3g}" for k in losses)
        iter_per_epoch = len(self.train_dloader)
        pbar = tqdm(total= iter_per_epoch * self.epochs, leave=True)
        if self.epoch_start > 0:
            pbar.update(self.epoch_start*iter_per_epoch)
        elif self.conf.get("prior_warmstart_iters", 0) > 0:
            self.warmstart(self.conf["prior_warmstart_iters"], self.conf.get("prior_warmstart_samples", 8192))

        for idx_epoch in range(self.epoch_start, self.epochs+1):
            self.update_level_mask(idx_epoch)

            # Evaluate
            if (idx_epoch % self.i_eval == 0 or idx_epoch == self.epochs) and self.i_eval > 0:
                self.net.eval()
                with torch.no_grad():
                    loss_test = self.eval_step(global_step=self.global_step, idx_epoch=idx_epoch)
                self.net.train()
                tqdm.write(f"[EVAL] epoch: {idx_epoch}/{self.epochs}{fmt_loss_str(loss_test)}")
            
            # Train
            for data in self.train_dloader:
                self.global_step += 1
                # Train
                self.net.train()
                loss_train = self.train_step(data, global_step=self.global_step, idx_epoch=idx_epoch)
                pbar.set_description(f"epoch={idx_epoch}/{self.epochs}, loss={loss_train:.3g}, lr={self.optimizer.param_groups[0]['lr']:.3g}")
                pbar.update(1)
            
            # Save
            if (idx_epoch % self.i_save == 0 or idx_epoch == self.epochs) and self.i_save > 0 and idx_epoch > 0:
                if osp.exists(self.ckptdir):
                    copyfile(self.ckptdir, self.ckptdir_backup)
                tqdm.write(f"[SAVE] epoch: {idx_epoch}/{self.epochs}, path: {self.ckptdir}")
                torch.save(
                    {
                        "epoch": idx_epoch,
                        "network": self.net.state_dict(),
                        "network_fine": self.net_fine.state_dict() if self.n_fine > 0 else None,
                        "optimizer": self.optimizer.state_dict(),
                        "lr_scheduler": self.lr_scheduler.state_dict(),
                        "rng_torch": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all(),
                        "rng_numpy": np.random.get_state(),
                    },
                    self.ckptdir,
                )

            # Update lrate
            self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], self.global_step)
            self.lr_scheduler.step()

        tqdm.write(f"Training complete! See logs in {self.expdir}")

    def train_step(self, data, global_step, idx_epoch):
        """
        Training step
        """
        self.optimizer.zero_grad()
        loss = self.compute_loss(data, global_step, idx_epoch)
        loss.backward()
        self.optimizer.step()
        return loss.item()
        
    def compute_loss(self, data, global_step, idx_epoch):
        """
        Training step
        """
        raise NotImplementedError()


    def eval_step(self, global_step, idx_epoch):
        """
        Evaluation step
        """
        raise NotImplementedError()
        