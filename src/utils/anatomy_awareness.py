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
    """ Generate a gradient-based importance map for smart ray sampling."""
    
    # # Add importance based on tissue interfaces
    # importance_map = np.zeros_like(volume, dtype=np.float32)
    # for tissue in tissues_of_interest:
    #     mask = get_tissue_mask(volume, tissue)
    #     importance_map += mask.astype(np.float32)
    
    # Use pure gradient-based importance
    importance_map = np.zeros_like(volume, dtype=np.float32)
    
    if edge_enhancement:
        # Compute gradient magnitude
        grad_x = sobel(volume, axis=0)
        grad_y = sobel(volume, axis=1) 
        grad_z = sobel(volume, axis=2)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
        
        # Smooth and normalize gradient
        gradient_smooth = gaussian_filter(gradient_magnitude, sigma=1.0)
        importance_map = (gradient_smooth - gradient_smooth.min()) / \
                        (gradient_smooth.max() - gradient_smooth.min() + 1e-8)

    save_visualization(volume, importance_map)
    
    return importance_map