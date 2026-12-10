import torch
import torch.nn as nn
import torch.nn.functional as F


def box_coords(x, box, n_voxel):
    """World coordinates -> [0, 1] over the voxel box, and a mask of points inside the box (+ half a voxel)."""
    origin, half = box
    c = (x - origin) / (2 * half) + 0.5
    tol = 0.5 / (n_voxel - 1)
    return c, ((c >= -tol) & (c <= 1 + tol)).all(dim=-1, keepdim=True)


class DensityNetwork(nn.Module):
    """NAF MLP: encoder features -> LeakyReLU layers (with skip connections) -> sigmoid density."""

    def __init__(self, encoder, bound=0.3, num_layers=4, hidden_dim=32, skips=[2], out_dim=1,
                 box_coords=False, box_mask=False):
        super().__init__()
        self.encoder, self.bound, self.skips = encoder, bound, skips
        self.box_coords = box_coords  # encoder input in [0, 1] over the volume box (needed for Fourier features)
        self.box_mask = box_mask  # density 0 outside the volume box (our addition; original NAF has none)
        self.n_voxel = 128  # all volumes are 128^3
        # rho-NAF: linear(rho) is appended to the features (zeros without rho). Created in every run, so all runs
        # draw the same initial weights as the paper runs.
        self.rho_encoder = nn.Linear(1, 8)
        in_dim = encoder.output_dim + 8
        self.layers = nn.ModuleList(
            [nn.Linear(in_dim, hidden_dim)]
            + [nn.Linear(hidden_dim + in_dim if i in skips else hidden_dim, hidden_dim) for i in range(1, num_layers - 1)]
            + [nn.Linear(hidden_dim, out_dim)])

    def forward(self, x, rho=None):
        if self.box_coords or self.box_mask:
            c, inside = box_coords(x, self.prior_box, self.n_voxel)
        h = self.encoder(c) if self.box_coords else self.encoder(x, self.bound)
        r = self.rho_encoder(rho.reshape(-1, 1)) if rho is not None else torch.zeros(h.shape[0], 8, device=h.device)
        h = inp = torch.cat([h, r], dim=-1)
        for i, layer in enumerate(self.layers):
            if i in self.skips:
                h = torch.cat([inp, h], -1)
            h = layer(h)
            h = torch.sigmoid(h) if i == len(self.layers) - 1 else F.leaky_relu(h)
        return h * inside if self.box_mask else h
