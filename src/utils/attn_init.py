import torch
import torch.nn.functional as F

def get_attenuation_value(coords, fdk_recon, method):
    """
    coords: (N, 3) normalized between 0,1
    fdk_recon: (D, H, W) 3D tensor
    method: 'nearest', 'mean', 'trilinear'
    """
    D, H, W = fdk_recon.shape # gets the shape of the fdk_recon tensor to convert 0-1 to grid coordinates
    grid_coords = coords * torch.tensor([D-1, H-1, W-1], device=coords.device) # converts from 0-1 to grid coordinates based on resolution
     
    if method == 'nearest':
        indices = grid_coords.round().long().clamp(0, torch.tensor([D-1, H-1, W-1], device=coords.device))
        return fdk_recon[indices[:, 0], indices[:, 1], indices[:, 2]]
    elif method == 'mean':
        floor_coords = grid_coords.floor().long().clamp(0, torch.tensor([D-1, H-1, W-1], device=coords.device)) # lower corner
        ceil_coords = (floor_coords + 1).clamp(0, torch.tensor([D-1, H-1, W-1], device=coords.device)) # upper corner
        values = []
        for i, j, k in [(0,0,0), (0,0,1), (0,1,0), (0,1,1), (1,0,0), (1,0,1), (1,1,0), (1,1,1)]: # the 8 corner voxels
            d = floor_coords[:, 0] if i == 0 else ceil_coords[:, 0]
            h = floor_coords[:, 1] if j == 0 else ceil_coords[:, 1] 
            w = floor_coords[:, 2] if k == 0 else ceil_coords[:, 2]
            values.append(fdk_recon[d, h, w])
        return torch.stack(values, dim=1).mean(dim=1) # convert to 2D vector and calculate average in GPU
    elif method == 'trilinear':
        coords_grid = coords.view(1, 1, 1, -1, 3) # -1 defaults to the coords dimensions (N)
        fdk_batch = fdk_recon.unsqueeze(0).unsqueeze(0)
        return F.grid_sample(fdk_batch, coords_grid, align_corners=True).squeeze()