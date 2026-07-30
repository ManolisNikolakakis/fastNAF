import numpy as np
import torch
from scipy.ndimage import gaussian_filter, sobel
import matplotlib.pyplot as plt

from src.utils.attn_init import get_attenuation_value

# # HU threshold ranges for different tissues
# HU_THRESHOLDS = {
#     'air': (-1000, -950),
#     'lung_tissue': (-950, -500),
#     'breast_tissue': (-50, 50),
#     'water_liquid': (-10, 10),
#     'brain_gray_matter': (30, 45),
#     'brain_white_matter': (20, 35),
#     'soft_tissue': (10, 80),
#     'blood_whole': (30, 70),
#     'muscle_skeletal': (35, 80),
#     'bone_cortical': (200, 3000)
# }

# def get_tissue_mask(volume, tissue_type):
#     """ Create a binary mask for specific tissue type based on HU values. """
#     if tissue_type not in HU_THRESHOLDS:
#         raise ValueError(f"Unknown tissue type: {tissue_type}")
#
#     min_hu, max_hu = HU_THRESHOLDS[tissue_type]
#     mask = (volume >= min_hu) & (volume <= max_hu)
#
#     return mask.astype(bool)

def save_visualization(volume, importance_map):
    z_mid = importance_map.shape[0] // 2

    if volume is None:
        plt.figure(figsize=(6, 4))
        im = plt.imshow(importance_map[z_mid], cmap='hot', vmin=0, vmax=1)
        plt.title('Importance Map')
        plt.axis('off')
        plt.colorbar(im, fraction=0.046)
    else:
        plt.figure(figsize=(8, 4))
        plt.subplot(121)
        plt.imshow(volume[z_mid], cmap='gray')
        plt.title('Original')
        plt.axis('off')

        plt.subplot(122)
        im = plt.imshow(importance_map[z_mid], cmap='hot', vmin=0, vmax=1)
        plt.title('Importance Map')
        plt.axis('off')
        plt.colorbar(im, fraction=0.046)

    plt.tight_layout()
    plt.savefig('importance_map.jpg', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved importance_map.jpg")

def get_anatomy_importance_map(volume):
    """Generate multi-scale anatomy-aware importance map for smart ray sampling."""

    importance_map = np.zeros_like(volume, dtype=np.float32)
    
    # Multi-scale gradient analysis for different anatomical structures
    # Fine scale: vessels, small structures
    volume_fine = volume
    grad_x_fine = sobel(volume_fine, axis=0)
    grad_y_fine = sobel(volume_fine, axis=1)
    grad_z_fine = sobel(volume_fine, axis=2)
    fine_magnitude = np.sqrt(grad_x_fine**2 + grad_y_fine**2 + grad_z_fine**2)

    # Coarse scale: organ boundaries (smoothed before differentiating, sigma=1.5)
    volume_coarse = gaussian_filter(volume, sigma=1.5)
    grad_x_coarse = sobel(volume_coarse, axis=0)
    grad_y_coarse = sobel(volume_coarse, axis=1)
    grad_z_coarse = sobel(volume_coarse, axis=2)
    coarse_magnitude = np.sqrt(grad_x_coarse**2 + grad_y_coarse**2 + grad_z_coarse**2)

    # Combine with different importance weights
    # Fine structures get higher priority for detail preservation
    combined_gradients = 0.7 * fine_magnitude + 0.3 * coarse_magnitude

    border = 3
    combined_gradients[:border, :, :] = 0
    combined_gradients[-border:, :, :] = 0
    combined_gradients[:, :border, :] = 0
    combined_gradients[:, -border:, :] = 0
    combined_gradients[:, :, :border] = 0
    combined_gradients[:, :, -border:] = 0

    # Multi-threshold approach instead of single threshold
    # Use percentiles to adapt to each volume's gradient distribution
    low_threshold = np.percentile(combined_gradients, 60)   # Subtle boundaries
    med_threshold = np.percentile(combined_gradients, 80)   # Clear boundaries
    high_threshold = np.percentile(combined_gradients, 90)  # Sharp boundaries

    # Create importance levels
    importance_map = np.zeros_like(combined_gradients)
    importance_map[combined_gradients > low_threshold] = 0.3
    importance_map[combined_gradients > med_threshold] = 0.6
    importance_map[combined_gradients > high_threshold] = 1.0

    # Add base importance to avoid completely ignoring smooth regions
    base_importance = 0.1
    importance_map = base_importance + (1.0 - base_importance) * importance_map

    # Light smoothing to reduce noise while preserving structure
    importance_map = gaussian_filter(importance_map, sigma=0.8)

    # Final normalization to [0,1]
    importance_map = (importance_map - importance_map.min()) / \
                    (importance_map.max() - importance_map.min() + 1e-8)
    
    save_visualization(volume, importance_map)

    return importance_map


def project_importance_to_views(importance_map, rays, bound, n_depth_samples=32, grid_size=128):
    """Forward-project a 3D importance volume into a per-view 2D pixel importance
    map by marching each ray and averaging the interpolated importance along it.

    Rays are marched on a coarse grid_size x grid_size subsample of the detector
    (importance varies smoothly across neighboring rays) and upsampled back to
    full detector resolution, since marching every pixel of a large detector at
    full resolution is prohibitively slow/memory-heavy.

    rays: [n_views, H, W, 8] tensor (rays_o[3], rays_d[3], near[1], far[1])
    Returns: [n_views, H, W] tensor of per-pixel importance.
    """
    bound_eps = bound - 1e-6
    device = rays.device
    t_vals = torch.linspace(0., 1., steps=n_depth_samples, device=device)
    H, W = rays.shape[1], rays.shape[2]
    stride_h = max(1, H // grid_size)
    stride_w = max(1, W // grid_size)

    views = []
    for view_rays in rays:
        coarse_rays = view_rays[::stride_h, ::stride_w]
        rays_o, rays_d = coarse_rays[..., :3], coarse_rays[..., 3:6]
        near, far = coarse_rays[..., 6:7], coarse_rays[..., 7:8]
        z_vals = near * (1. - t_vals) + far * t_vals  # [h, w, n_depth_samples]
        pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., None]
        pts = pts.clamp(-bound_eps, bound_eps)
        coords = ((pts + bound) / (2 * bound)).reshape(-1, 3)

        values = get_attenuation_value(coords, importance_map, method='trilinear')
        h, w = coarse_rays.shape[:2]
        coarse_importance = values.reshape(h, w, n_depth_samples).mean(dim=-1)

        full_importance = torch.nn.functional.interpolate(
            coarse_importance[None, None], size=(H, W), mode='bilinear', align_corners=True
        )[0, 0]
        views.append(full_importance)

    return torch.stack(views, dim=0)