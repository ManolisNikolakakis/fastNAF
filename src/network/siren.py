import numpy as np
import torch
import torch.nn as nn

from .network import box_coords


class SirenLayer(nn.Module):
    """sin(w0 * (Wx + b)), linear if last. Initialisation as in NeRP (github.com/liyues/NeRP)."""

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
    """SIREN MLP (NeRP's network with the gaussff encoder). Density is 0 outside the volume box by default."""

    def __init__(self, encoder, bound=0.3, num_layers=8, hidden_dim=256, out_dim=1, w0=30.0, box_coords=True, box_mask=True):
        super().__init__()
        self.box_coords, self.box_mask = box_coords, box_mask  # box_coords False: hash grid on world coordinates
        self.bound = bound
        self.n_voxel = 128
        self.encoder = encoder
        layers = [SirenLayer(encoder.output_dim, hidden_dim, w0, is_first=True)]
        layers += [SirenLayer(hidden_dim, hidden_dim, w0) for _ in range(1, num_layers - 1)]
        layers.append(SirenLayer(hidden_dim, out_dim, w0, is_last=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x, rho=None):
        c, inside = box_coords(x, self.prior_box, self.n_voxel)
        out = self.net(self.encoder(c) if self.box_coords else self.encoder(x, self.bound))
        return out * inside if self.box_mask else out
