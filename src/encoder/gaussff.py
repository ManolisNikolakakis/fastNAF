import math

import torch
import torch.nn as nn


class GaussFFEncoder(nn.Module):
    """Gaussian random Fourier features as in NeRP (Shen et al. 2022, github.com/liyues/NeRP, networks.py
    Positional_Encoder, 'gauss'): B ~ N(0, scale^2) of shape [embedding_size, input_dim], fixed (not trained);
    gamma(x) = [sin(2 pi x B^T), cos(2 pi x B^T)]. Inputs are expected in [0, 1] (NeRP's grid range); the network
    maps world coordinates to [0, 1] over the volume box. B is a buffer, so it is saved in checkpoints."""

    def __init__(self, input_dim=3, embedding_size=256, scale=4.0):
        super().__init__()
        self.register_buffer("B", torch.randn(embedding_size, input_dim) * scale)
        self.output_dim = 2 * embedding_size

    def forward(self, x, **kwargs):
        x = (2.0 * math.pi * x) @ self.B.t()
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
