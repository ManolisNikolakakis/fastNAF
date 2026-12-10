import math

import torch
import torch.nn as nn


class GaussFFEncoder(nn.Module):
    """Gaussian Fourier features (as in NeRP): [sin(2 pi x B^T), cos(2 pi x B^T)], B ~ N(0, scale^2), fixed.
    Inputs are expected in [0, 1]."""

    def __init__(self, input_dim=3, embedding_size=256, scale=4.0):
        super().__init__()
        self.register_buffer("B", torch.randn(embedding_size, input_dim) * scale)  # saved in checkpoints
        self.output_dim = 2 * embedding_size

    def forward(self, x):
        x = (2.0 * math.pi * x) @ self.B.t()
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)
