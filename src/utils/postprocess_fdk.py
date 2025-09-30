import pickle
import numpy as np
import argparse
import matplotlib.pyplot as plt
import time
from skimage.restoration import denoise_tv_chambolle, denoise_bilateral
from scipy.ndimage import gaussian_filter

def load_fdk_reconstruction(input_path):
    with open(input_path, 'rb') as f:
        data = pickle.load(f)
    
    reconstruction = data.get('fdk_recon', data[list(data.keys())[0]])
    print(f"Loaded: {reconstruction.shape}, range: [{reconstruction.min():.2f}, {reconstruction.max():.2f}]")
    return reconstruction

def normalize_volume(volume):
    vmin, vmax = volume.min(), volume.max()
    return (volume - vmin) / (vmax - vmin), vmin, vmax

def denormalize_volume(normalized, vmin, vmax):
    return normalized * (vmax - vmin) + vmin

def anisotropic_diffusion_3d(volume, niter=20, kappa=0.05, gamma=0.1):
    img = volume.copy().astype(np.float32)
    for _ in range(niter):
        gradients = [
            np.roll(img, -1, axis=i) - img for i in range(3)
        ] + [
            np.roll(img, 1, axis=i) - img for i in range(3)
        ]
        
        diffusion_coeffs = [np.exp(-((grad/kappa)**2)) for grad in gradients]
        img += gamma * sum(c * g for c, g in zip(diffusion_coeffs, gradients))
    
    return img

def apply_filter(volume, method, **kwargs):
    print(f"Applying {method} filtering...")
    start_time = time.time()
    
    normalized, vmin, vmax = normalize_volume(volume)
    
    if method == 'tv':
        filtered = denoise_tv_chambolle(normalized, weight=kwargs.get('weight', 0.1))
    elif method == 'anisotropic':
        filtered = anisotropic_diffusion_3d(normalized, 
                                          niter=kwargs.get('niter', 20),
                                          kappa=kwargs.get('kappa', 0.05))
    elif method == 'bilateral':
        filtered = np.zeros_like(normalized)
        for i in range(normalized.shape[2]):
            filtered[:, :, i] = denoise_bilateral(normalized[:, :, i],
                                                sigma_color=kwargs.get('sigma_color', 0.1),
                                                sigma_spatial=kwargs.get('sigma_spatial', 1.5))
    else:
        raise ValueError(f"Unknown method: {method}")
    
    result = denormalize_volume(filtered, vmin, vmax)
    print(f"Completed in {time.time() - start_time:.2f}s")
    return result

def save_results(filtered_volume, output_path, original_volume, method):
    with open(output_path, 'wb') as f:
        pickle.dump({'fdk_recon': filtered_volume}, f)
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    mid_z, quarter_z = original_volume.shape[2] // 2, original_volume.shape[2] // 4
    vmin, vmax = min(original_volume.min(), filtered_volume.min()), max(original_volume.max(), filtered_volume.max())
    
    slices = [(original_volume, 'Original'), (filtered_volume, f'{method.upper()} Filtered')]
    views = [(':, :, quarter_z', 'Quarter'), (':, :, mid_z', 'Middle'), ('mid_z, :, :', 'Sagittal')]
    
    for row, (vol, title) in enumerate(slices):
        for col, (slice_expr, view_name) in enumerate(views):
            slice_data = eval(f"vol[{slice_expr}]")
            axes[row, col].imshow(slice_data, cmap='gray', vmin=vmin, vmax=vmax)
            axes[row, col].set_title(f'{title} - {view_name}')
            axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path.replace('.pkl', '_comparison.jpg'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='3D volume filtering')
    parser.add_argument('--input', required=True, help='Input pickle file')
    parser.add_argument('--output', required=True, help='Output pickle file')
    parser.add_argument('--method', choices=['tv', 'anisotropic', 'bilateral'], default='tv')
    parser.add_argument('--weight', type=float, default=0.1, help='TV weight')
    parser.add_argument('--niter', type=int, default=20, help='Anisotropic iterations')
    parser.add_argument('--kappa', type=float, default=0.05, help='Anisotropic kappa')
    parser.add_argument('--sigma_color', type=float, default=0.1, help='Bilateral sigma_color')
    parser.add_argument('--sigma_spatial', type=float, default=1.5, help='Bilateral sigma_spatial')
    
    args = parser.parse_args()
    
    volume = load_fdk_reconstruction(args.input)
    
    # Extract filter parameters excluding method, input, output
    filter_params = {k: v for k, v in vars(args).items() 
                    if k not in ['input', 'output', 'method']}
    
    filtered = apply_filter(volume, args.method, **filter_params)
    save_results(filtered, args.output, volume, args.method)

if __name__ == "__main__":
    main()