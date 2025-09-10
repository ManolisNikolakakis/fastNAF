import numpy as np

# HU threshold ranges for different tissues
HU_THRESHOLDS = {
    'air': (-1000, -950),
    'lung_tissue': (-950, -500),
    'breast_tissue': (-50, 50),
    'water_liquid': (-10, 10),
    'brain_gray_matter': (30, 45),
    'brain_white_matter': (20, 35),
    'soft_tissue': (10, 80),
    'blood_whole': (30, 70),
    'muscle_skeletal': (35, 80),
    'bone_cortical': (200, 3000)
}

# Alternative single-threshold values for binary segmentation
HU_BINARY_THRESHOLDS = {
    'air': -950,
    'lung_tissue': -500,
    'breast_tissue': 0,
    'water_liquid': 0,
    'brain_gray_matter': 37,
    'brain_white_matter': 27,
    'soft_tissue': 45,
    'blood_whole': 50,
    'muscle_skeletal': 55,
    'bone_cortical': 200
}

def get_tissue_mask(volume, tissue_type, method='range'):
    """ Create a binary mask for specific tissue type based on HU values. """

    if tissue_type not in HU_THRESHOLDS:
        raise ValueError(f"Unknown tissue type: {tissue_type}")
    
    if method == 'range':
        min_hu, max_hu = HU_THRESHOLDS[tissue_type]
        mask = (volume >= min_hu) & (volume <= max_hu)
    elif method == 'binary':
        threshold = HU_BINARY_THRESHOLDS[tissue_type]
        if tissue_type in ['air', 'lung_tissue']:
            mask = volume <= threshold  # Below threshold for low-density tissues
        else:
            mask = volume >= threshold  # Above threshold for dense tissues
    else:
        raise ValueError("Method must be 'range' or 'binary'")
    
    return mask.astype(bool)


def get_anatomy_importance_map(volume, tissues_of_interest=['bone_cortical', 'lung_tissue', 'soft_tissue'], edge_enhancement=True):
    """ Generate an anatomy importance map for smart ray sampling."""
    
    # Initialize importance map
    importance_map = np.zeros_like(volume, dtype=np.float32)
    
    # Add importance based on tissue interfaces
    for tissue in tissues_of_interest:
        mask = get_tissue_mask(volume, tissue, method='range')
        importance_map += mask.astype(np.float32)
    
    # Enhance edges between different tissue types
    if edge_enhancement:
        from scipy.ndimage import gaussian_filter, sobel
        
        # Compute gradient magnitude
        grad_x = sobel(volume, axis=0)
        grad_y = sobel(volume, axis=1) 
        grad_z = sobel(volume, axis=2)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
        
        # Smooth and normalize gradient
        gradient_smooth = gaussian_filter(gradient_magnitude, sigma=1.0)
        gradient_norm = (gradient_smooth - gradient_smooth.min()) / \
                       (gradient_smooth.max() - gradient_smooth.min() + 1e-8)
        
        importance_map += gradient_norm
    
    # Normalize final importance map
    importance_map = (importance_map - importance_map.min()) / \
                    (importance_map.max() - importance_map.min() + 1e-8)
    
    return importance_map


def print_hu_reference():
    """Print a reference table of HU values for different tissues."""
    print("Hounsfield Unit (HU) Reference Table")
    print("=" * 40)
    print(f"{'Tissue Type':<20} {'Range':<15}")
    print("-" * 40)
    for tissue in HU_THRESHOLDS:
        min_hu, max_hu = HU_THRESHOLDS[tissue]
        print(f"{tissue.replace('_', ' ').title():<20} {min_hu:>4} to {max_hu:<4}")


if __name__ == "__main__":
    print_hu_reference()