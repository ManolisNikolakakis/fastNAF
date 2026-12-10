import numpy as np
import torch
import torch.nn as nn


class SirenLayer(nn.Module):
    """NeRP's SirenLayer (github.com/liyues/NeRP, networks.py): sin(w0 * Wx + b), linear if last.
    Init: W ~ U(-1/in, 1/in) for the first layer, U(-sqrt(6/in)/w0, sqrt(6/in)/w0) otherwise; bias = PyTorch default."""

    def __init__(self, in_f, out_f, w0=30.0, is_first=False, is_last=False):
        super().__init__()
        self.w0, self.is_last = w0, is_last
        self.linear = nn.Linear(in_f, out_f)
        b = 1.0 / in_f if is_first else np.sqrt(6.0 / in_f) / w0
        with torch.no_grad():
            self.linear.weight.uniform_(-b, b)

    def forward(self, x):
        x = self.linear(x)
        return x if self.is_last else torch.sin(self.w0 * x)


class SirenNetwork(nn.Module):
    """NeRP network (2026-11-16, opt-in `net_type: siren`): Gaussian Fourier features (encoder `gaussff`) + SIREN,
    num_layers Linear layers (first, num_layers-2 hidden, linear output), w0 = 30, no output activation.
    World coordinates are mapped to [0, 1] over the voxel box (`prior_box`, set by the Trainer), NeRP's grid range."""

    def __init__(self, encoder, bound=0.3, num_layers=8, hidden_dim=256, out_dim=1, w0=30.0, box_coords=True,
                 box_mask=True, **unused):
        super().__init__()
        # opt-in (2026-11-19, encoding x MLP factorial): box_coords False feeds world coordinates to the encoder in its
        # native convention (hash grid: encoder(x, bound)); box_mask False drops the outside-box zeroing. Defaults = NeRP.
        self.box_coords, self.box_mask = box_coords, box_mask
        self.bound = bound  # ray-sample clamp used by the renderer (same as DensityNetwork)
        self.n_voxel = 128  # voxels per axis of the volume box (4D-Lung / NAF volumes are 128^3)
        self.encoder = encoder
        layers = [SirenLayer(encoder.output_dim, hidden_dim, w0, is_first=True)]
        layers += [SirenLayer(hidden_dim, hidden_dim, w0) for _ in range(1, num_layers - 1)]
        layers.append(SirenLayer(hidden_dim, out_dim, w0, is_last=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x, rho=None):
        origin, half = self.prior_box  # voxel-centre box: c in [0, 1] at the outermost voxel centres
        c = (x - origin) / (2 * half) + 0.5
        # NeRP's image exists only on the voxel grid (its projector integrates the grid), so density is 0 outside
        # the volume box (+ half a voxel); otherwise the SIREN's arbitrary values there enter the ray integrals.
        tol = 0.5 / (self.n_voxel - 1)
        inside = ((c >= -tol) & (c <= 1 + tol)).all(dim=-1, keepdim=True)
        out = self.net(self.encoder(c) if self.box_coords else self.encoder(x, self.bound))
        return out * inside if self.box_mask else out
