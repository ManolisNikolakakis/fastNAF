import numpy as np
from scipy.ndimage import gaussian_filter, sobel
import matplotlib.pyplot as plt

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

def get_anatomy_importance_map(volume, edge_enhancement=True):
    """Generate multi-scale anatomy-aware importance map for smart ray sampling."""

    importance_map = np.zeros_like(volume, dtype=np.float32)
    
    if edge_enhancement:
        # Multi-scale gradient analysis for different anatomical structures
        # Fine scale: vessels, small structures (sigma=0.5, kernel effectively ~3px)
        volume_fine = gaussian_filter(volume, sigma=0.5)
        grad_x_fine = sobel(volume_fine, axis=0)
        grad_y_fine = sobel(volume_fine, axis=1)
        grad_z_fine = sobel(volume_fine, axis=2)
        fine_magnitude = np.sqrt(grad_x_fine**2 + grad_y_fine**2 + grad_z_fine**2)

        # Coarse scale: organ boundaries (sigma=1.5, kernel effectively ~7px)
        volume_coarse = gaussian_filter(volume, sigma=1.5)
        grad_x_coarse = sobel(volume_coarse, axis=0)
        grad_y_coarse = sobel(volume_coarse, axis=1)
        grad_z_coarse = sobel(volume_coarse, axis=2)
        coarse_magnitude = np.sqrt(grad_x_coarse**2 + grad_y_coarse**2 + grad_z_coarse**2)

        # Combine with different importance weights
        # Fine structures get higher priority for detail preservation
        combined_gradients = 0.7 * fine_magnitude + 0.3 * coarse_magnitude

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

    return importance_map