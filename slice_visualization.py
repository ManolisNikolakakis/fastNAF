import matplotlib.pyplot as plt
import torch
from src.network.network import DensityNetwork
from src.encoder.hashencoder import HashEncoder
from src.render.render import run_network
from src.utils.attn_init import get_attenuation_value
import pickle

def create_slice_coords(volume_size, slice_idx, axis='z', bound=0.0625, device='cuda'):
    if isinstance(volume_size, int):
        D, H, W = volume_size, volume_size, volume_size
    else:
        D, H, W = volume_size
    if axis == 'z': # axial slice
        z_coord = (slice_idx / (D - 1)) * 2 - 1  # Convert to [-1, 1]
        z_coord = z_coord * bound  # Scale to [-bound, bound]
        x_coords = torch.linspace(-bound, bound, W, device=device)
        y_coords = torch.linspace(-bound, bound, H, device=device)
        y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
        z_grid = torch.full_like(x_grid, z_coord)
    elif axis == 'y': # coronal slice
        y_coord = (slice_idx / (H - 1)) * 2 - 1
        y_coord = y_coord * bound
        x_coords = torch.linspace(-bound, bound, W, device=device)
        z_coords = torch.linspace(-bound, bound, D, device=device)
        z_grid, x_grid = torch.meshgrid(z_coords, x_coords, indexing='ij')
        y_grid = torch.full_like(x_grid, y_coord)
    elif axis == 'x': # sagital slice
        x_coord = (slice_idx / (W - 1)) * 2 - 1
        x_coord = x_coord * bound
        y_coords = torch.linspace(-bound, bound, H, device=device)
        z_coords = torch.linspace(-bound, bound, D, device=device)
        z_grid, y_grid = torch.meshgrid(z_coords, y_coords, indexing='ij')
        x_grid = torch.full_like(y_grid, x_coord)
    coords = torch.stack([x_grid, y_grid, z_grid], dim=-1)
    coords = torch.clamp(coords, -0.299, 0.299)  # dunno why bound was not working
    return coords.reshape(-1, 3)

# both next files defined based on configuration file
encoder = HashEncoder(input_dim=3, num_levels=16, level_dim=2, base_resolution=16, log2_hashmap_size=19).cuda()
net = DensityNetwork(encoder, bound=0.3, num_layers=4, hidden_dim=32, skips=[2]).cuda()

with open('src/utils/chest_fbp_tigre.pkl', 'rb') as f:
    data = pickle.load(f)
fdk_volume = data['fdk_recon']

checkpoint = torch.load("logs/tests_withfdk/chest_50/ckpt.tar", weights_only=True)
net.load_state_dict(checkpoint['network'])

slice_coords = create_slice_coords(128, 64)
#print(f"Slice coords range: [{slice_coords.min():.10f}, {slice_coords.max():.10f}]")

slice_coords_normalized = (slice_coords + 0.0625) / 0.125  # Convert [-bound, bound] to [0, 1]
rho = get_attenuation_value(slice_coords_normalized.cpu(), fdk_volume, method='nearest')
rho = (rho + 1000) / 1000  # Normalize HU from [-1000, 1000] to [-1, 1]
rho = torch.from_numpy(rho).float().cuda().unsqueeze(1)

#import pdb; pdb.set_trace()

dummy_rho = torch.zeros(slice_coords.shape[0], 1, device=slice_coords.device)
with torch.no_grad():
    slice_prediction = net(slice_coords, rho)
slice_image = slice_prediction.reshape(128, 128)

plt.figure(figsize=(6, 6))
plt.imshow(slice_image.cpu().numpy(), cmap='gray')
plt.axis('off')
plt.savefig('slice_pnaf.jpg', dpi=300, bbox_inches='tight')
plt.close()
