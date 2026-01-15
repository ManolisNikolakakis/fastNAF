import torch
import torch.nn.functional as F

def get_attenuation_value(coords, prior_recon, method):
    """ Generates an attenuation value for the given coordinate"""
    D, H, W = prior_recon.shape # gets the shape of the prior_recon tensor to convert 0-1 to grid coordinates
    grid_coords = coords * torch.tensor([D-1, H-1, W-1], device=coords.device) # converts from 0-1 to grid coordinates based on resolution

    min_val = torch.zeros(3, device=coords.device, dtype=torch.long)
    max_val = torch.tensor([D-1, H-1, W-1], device=coords.device)
     
    if method == 'nearest':
        indices = grid_coords.round().long().clamp(min_val, max_val)
        return prior_recon[indices[:, 0], indices[:, 1], indices[:, 2]]
    elif method == 'mean':
        floor_coords = grid_coords.floor().long().clamp(min_val, max_val) # lower corner
        ceil_coords = (floor_coords + 1).clamp(min_val, max_val) # upper corner
        values = []
        for i, j, k in [(0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0), (1,0,1), (1,1,0), (1,1,1)]: # the 8 corner voxels
            d = floor_coords[:, 0] if i == 0 else ceil_coords[:, 0]
            h = floor_coords[:, 1] if j == 0 else ceil_coords[:, 1] 
            w = floor_coords[:, 2] if k == 0 else ceil_coords[:, 2]
            values.append(prior_recon[d, h, w])
        return torch.stack(values, dim=1).mean(dim=1) # convert to 2D vector and calculate average in GPU
    elif method == 'trilinear':
        coords_normalized = coords * 2.0 - 1.0
        coords_grid = coords_normalized.view(1, 1, 1, -1, 3) # -1 defaults to the coords dimensions (N)
        prior_batch = prior_recon.unsqueeze(0).unsqueeze(0)
        return F.grid_sample(prior_batch, coords_grid, align_corners=True).squeeze() # double check this line of code