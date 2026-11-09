import torch
import torch.nn as nn


class DensityNetwork(nn.Module):
    def __init__(self, encoder, bound=0.2, num_layers=8, hidden_dim=256, skips=[4], out_dim=1, last_activation="sigmoid", rho_plain=False):
        super().__init__()
        self.rho_plain = rho_plain  # rho-NAF variant: plain concat of hash features and linear(rho), no LayerNorm/x50 scale
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.skips = skips
        self.encoder = encoder
        self.rho_encoder = nn.Linear(1, 8)
        self.in_dim = encoder.output_dim + 8 # 8 is the dimension of the encoded rho
        self.bound = bound
        self.spatial_norm = nn.LayerNorm(encoder.output_dim)
        self.rho_norm = nn.LayerNorm(8)
        self.spatial_scale = nn.Parameter(torch.tensor(50.0))
        
        # Linear layers
        self.layers = nn.ModuleList(
            [nn.Linear(self.in_dim, hidden_dim)] + [nn.Linear(hidden_dim, hidden_dim) if i not in skips 
                else nn.Linear(hidden_dim + self.in_dim, hidden_dim) for i in range(1, num_layers-1, 1)])
        self.layers.append(nn.Linear(hidden_dim, out_dim))

        # Activations
        self.activations = nn.ModuleList([nn.LeakyReLU() for i in range(0, num_layers-1, 1)])
        if last_activation == "sigmoid":
            self.activations.append(nn.Sigmoid())
        elif last_activation == "relu":
            self.activations.append(nn.LeakyReLU())
        else:
            raise NotImplementedError("Unknown last activation")

    def forward(self, x, rho=None):
        x = self.encoder(x, self.bound)
        if getattr(self, "level_mask", None) is not None:  # coarse-to-fine hash-level masking (set by Trainer)
            x = x * self.level_mask
        if rho is not None:
            if not self.rho_plain:
                x = self.spatial_norm(x) * self.spatial_scale # learnable scale that balances the contribution
            rho = rho.reshape(-1, 1)  # Reshape to [N, 1]
            rho = self.rho_encoder(rho)
            if not self.rho_plain:
                rho = self.rho_norm(rho)
            x = torch.cat([x, rho], dim=-1)
        else:
            zeros = torch.zeros(x.shape[0], 8, device=x.device) # Adding just zeros...could be improved
            x = torch.cat([x, zeros], dim=-1)

        input_pts = x[..., :self.in_dim]

        for i in range(len(self.layers)):

            linear = self.layers[i]
            activation = self.activations[i]

            if i in self.skips:
                x = torch.cat([input_pts, x], -1)

            x = linear(x)
            x = activation(x)
        
        return x
    