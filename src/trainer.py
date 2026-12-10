import os
import os.path as osp
import json
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm, trange

from .dataset import TIGREDataset as Dataset
from .network import get_network
from .encoder import get_encoder
from .render import run_network


class Trainer:
    def __init__(self, cfg, device="cuda"):
        self.conf = cfg
        self.global_step = 0
        self.epochs = cfg["train"]["epoch"]
        self.i_eval = cfg["log"]["i_eval"]
        self.i_save = cfg["log"]["i_save"]
        self.netchunk = cfg["render"]["netchunk"]
        self.n_rays = cfg["train"]["n_rays"]
        self.use_rho = cfg.get("rho_coordinate", False)

        self.expdir = osp.join(cfg["exp"]["expdir"], cfg["exp"]["expname"])
        self.ckptdir = osp.join(self.expdir, "ckpt.tar")
        self.evaldir = osp.join(self.expdir, "eval")
        os.makedirs(self.evaldir, exist_ok=True)

        # Data: training rays from evenly spaced views, evaluation on the full volume
        prior_path, prior_minmax = cfg.get("prior_path"), cfg.get("prior_minmax", True)
        train_dset = Dataset(cfg["exp"]["datadir"], self.n_rays, "train", device, prior_path, prior_minmax)
        num_proj = len(train_dset.projs)
        subset = max(1, int(num_proj * float(cfg["exp"]["projection_percentage"]) / 100))
        indices = torch.linspace(0, num_proj - 1, subset, dtype=torch.long)
        train_dset.projs, train_dset.rays = train_dset.projs[indices], train_dset.rays[indices]
        print(f"Using {subset}/{num_proj} projections for training.")
        self.eval_dset = Dataset(cfg["exp"]["datadir"], self.n_rays, "val", device, prior_path, prior_minmax)
        self.train_dloader = torch.utils.data.DataLoader(train_dset, batch_size=cfg["train"]["n_batch"])

        # Network
        network = get_network(cfg["network"].pop("net_type"))
        self.net = network(get_encoder(**cfg["encoder"]), **cfg["network"]).to(device)
        geo = train_dset.geo  # box spanned by the voxel centres (world units), for box mask/coords and rho lookup
        self.net.prior_box = tuple(torch.tensor(x, dtype=torch.float32, device=device)
                                   for x in (geo.offOrigin, geo.sVoxel / 2 - geo.dVoxel / 2))

        self.optimizer = torch.optim.Adam(params=self.net.parameters(), lr=cfg["train"]["lrate"], betas=(0.9, 0.999))
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer=self.optimizer, step_size=cfg["train"]["lrate_step"], gamma=cfg["train"]["lrate_gamma"])

        self.epoch_start = 0
        if cfg["train"]["resume"] and osp.exists(self.ckptdir):
            print(f"Load checkpoint {self.ckptdir}.")
            ckpt = torch.load(self.ckptdir)
            self.epoch_start = ckpt["epoch"] + 1
            self.global_step = self.epoch_start * len(self.train_dloader)
            self.net.load_state_dict(ckpt["network"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
            torch.set_rng_state(ckpt["rng_torch"])
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
            np.random.set_state(ckpt["rng_numpy"])

        self.writer = SummaryWriter(self.expdir)
        self.writer.add_text("parameters", json.dumps(cfg, indent=2), global_step=0)

    def prefit(self, n_iters, n_samples):
        """Pre-fit (NeRP-style warm start): fit the network to the prior (voxel-wise MSE) with its own Adam."""
        prior = self.eval_dset.prior_recon
        voxels, target = self.eval_dset.voxels.reshape(-1, 3), prior.flatten()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.conf.get("prior_warmstart_lrate", self.conf["train"]["lrate"]),
                               betas=(0.9, 0.999), weight_decay=self.conf.get("prior_warmstart_weight_decay", 0.0))
        for _ in trange(n_iters, desc="pre-fit"):
            idx = torch.randint(0, voxels.shape[0], (n_samples,), device=voxels.device)
            pred = run_network(voxels[idx], self.net, self.netchunk, prior, self.use_rho).squeeze(-1)
            loss = torch.mean((pred - target[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

    def start(self):
        iter_per_epoch = len(self.train_dloader)
        pbar = tqdm(total=iter_per_epoch * self.epochs, initial=self.epoch_start * iter_per_epoch)
        if self.epoch_start == 0 and self.conf.get("prior_warmstart_iters", 0) > 0:
            self.prefit(self.conf["prior_warmstart_iters"], self.conf.get("prior_warmstart_samples", 8192))

        for idx_epoch in range(self.epoch_start, self.epochs + 1):
            if idx_epoch % self.i_eval == 0 or idx_epoch == self.epochs:
                self.net.eval()
                with torch.no_grad():
                    stats = self.eval_step(self.global_step, idx_epoch)
                self.net.train()
                tqdm.write(f"[EVAL] epoch {idx_epoch}/{self.epochs}" + "".join(f", {k}: {v.item():.3g}" for k, v in stats.items()))

            for data in self.train_dloader:
                self.global_step += 1
                self.optimizer.zero_grad()
                loss = self.compute_loss(data, self.global_step, idx_epoch)
                loss.backward()
                self.optimizer.step()
                pbar.set_description(f"epoch={idx_epoch}/{self.epochs}, loss={loss.item():.3g}")
                pbar.update(1)

            if idx_epoch > 0 and (idx_epoch % self.i_save == 0 or idx_epoch == self.epochs):
                torch.save({
                    "epoch": idx_epoch,
                    "network": self.net.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "lr_scheduler": self.lr_scheduler.state_dict(),
                    "rng_torch": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all(),
                    "rng_numpy": np.random.get_state(),
                }, self.ckptdir)

            self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], self.global_step)
            self.lr_scheduler.step()

    def compute_loss(self, data, global_step, idx_epoch):
        raise NotImplementedError

    def eval_step(self, global_step, idx_epoch):
        raise NotImplementedError
