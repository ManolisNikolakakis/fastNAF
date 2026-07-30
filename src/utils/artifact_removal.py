import pickle
import numpy as np
import matplotlib.pyplot as plt
import argparse


def remove_artifacts(reconstruction, air_threshold=-850):
    """Remove streak artifacts by thresholding air regions"""
    cleaned = reconstruction.copy()
    cleaned[reconstruction < air_threshold] = -1000
    return cleaned


def main():
    parser = argparse.ArgumentParser(description='Remove CT artifacts')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--threshold', type=float, default=-850)
    args = parser.parse_args()
    
    # Load
    with open(args.input, 'rb') as f:
        data = pickle.load(f)
    recon = data['prior_recon'] if isinstance(data, dict) else data
    
    print(f"Original - Min: {recon.min():.2f}, Max: {recon.max():.2f}, Mean: {recon.mean():.2f} HU")
    
    # Clean
    cleaned = remove_artifacts(recon, args.threshold)
    
    print(f"Cleaned  - Min: {cleaned.min():.2f}, Max: {cleaned.max():.2f}, Mean: {cleaned.mean():.2f} HU")
    
    # Save
    with open(args.output, 'wb') as f:
        pickle.dump({'prior_recon': cleaned, 'shape': cleaned.shape, 
                     'dtype': str(cleaned.dtype)}, f)
    
    # Quick visual check
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    mid = recon.shape[0] // 2
    
    axes[0, 0].imshow(recon[mid], cmap='gray', vmin=-1000, vmax=500)
    axes[0, 0].set_title('Original - Middle Slice')
    
    axes[0, 1].imshow(recon[recon.shape[0]//4], cmap='gray', vmin=-1000, vmax=500)
    axes[0, 1].set_title('Original - 1/4 Slice')
    
    axes[0, 2].imshow(recon[3*recon.shape[0]//4], cmap='gray', vmin=-1000, vmax=500)
    axes[0, 2].set_title('Original - 3/4 Slice')
    
    axes[1, 0].imshow(cleaned[mid], cmap='gray', vmin=-1000, vmax=500)
    axes[1, 0].set_title('Cleaned - Middle Slice')
    
    axes[1, 1].imshow(cleaned[recon.shape[0]//4], cmap='gray', vmin=-1000, vmax=500)
    axes[1, 1].set_title('Cleaned - 1/4 Slice')
    
    axes[1, 2].imshow(cleaned[3*recon.shape[0]//4], cmap='gray', vmin=-1000, vmax=500)
    axes[1, 2].set_title('Cleaned - 3/4 Slice')
    
    plt.tight_layout()
    plt.savefig(args.output.replace('.pkl', '.png'))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()