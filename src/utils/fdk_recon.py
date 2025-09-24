import os
import pickle
import numpy as np
import argparse
import tigre
import tigre.algorithms as algs
import matplotlib.pyplot as plt
import imageio.v2 as iio
import time


def load_data(data_path, data_type):
    """Load data based on type: pickle, radiographs, or sinogram"""
    
    if data_type == "pickle":
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        projections = data["train"]["projections"]
        angles = data["train"]["angles"]
        
        # Build TIGRE geometry from parameters
        geo = tigre.geometry()
        geo.DSD = data["DSD"]
        geo.DSO = data["DSO"]
        geo.nDetector = np.array(data["nDetector"])
        geo.dDetector = np.array(data["dDetector"])
        geo.sDetector = geo.nDetector * geo.dDetector
        geo.nVoxel = np.array(data["nVoxel"])
        geo.dVoxel = np.array(data["dVoxel"])
        geo.sVoxel = geo.nVoxel * geo.dVoxel
        geo.offOrigin = np.array(data["offOrigin"])
        geo.offDetector = np.array(data["offDetector"])
        geo.mode = data.get("mode", "cone")  # Explicitly set cone beam mode
        geo.accuracy = data.get("accuracy", 0.5)
        
        return projections, geo, angles
        
    elif data_type == "radiographs":
        if data_path.endswith('.npy'):
            radiographs = np.load(data_path)
        else:
            files = sorted([f for f in os.listdir(data_path) if f.endswith(('.png', '.jpg', '.tiff'))])
            radiographs = np.array([iio.imread(os.path.join(data_path, f)) for f in files])
        
        projections = radiographs.transpose(1, 0, 2) if radiographs.ndim == 3 else radiographs.T
        return projections, None, None
    
    elif data_type == "sinogram":
        if data_path.endswith('.npy'):
            projections = np.load(data_path)
        elif data_path.endswith('.pkl'):
            with open(data_path, 'rb') as f:
                projections = pickle.load(f)
        else:
            raise ValueError(f"Unsupported format: {data_path}")
        
        return projections, None, None
    
    else:
        raise ValueError(f"Unknown data type: {data_type}")


def perform_fdk(projections, geo, angles):
    """Perform FDK reconstruction using TIGRE"""
    
    # Default geometry if not provided
    if geo is None:
        geo = tigre.geometry_default(high_quality=False)
        if projections.ndim == 3:
            geo.nDetector = np.array(projections.shape[1:])
            geo.nVoxel = np.array([256, 256, projections.shape[0]])
        else:
            geo.nDetector = np.array(projections.shape)
            geo.nVoxel = np.array([256, 256, 1])
    
    # Default angles if not provided
    if angles is None:
        angles = np.linspace(0, 2*np.pi, projections.shape[0], endpoint=False)
    
    print(f"TIGRE Geometry:")
    print(f"  Detector: {geo.nDetector} pixels, {geo.dDetector} spacing")
    print(f"  Volume: {geo.nVoxel} voxels, {geo.dVoxel} spacing")
    print(f"  DSD: {geo.DSD}, DSO: {geo.DSO}")
    print(f"  Projections shape: {projections.shape}")
    print(f"  Angles: {len(angles)} views from {np.degrees(angles[0]):.1f}° to {np.degrees(angles[-1]):.1f}°")
    
    # Time the FDK reconstruction
    print(f"\nStarting FDK reconstruction...")
    start_time = time.time()
    
    reconstruction = algs.fdk(projections, geo, angles)
    
    end_time = time.time()
    reconstruction_time = end_time - start_time
    
    print(f"FDK reconstruction completed in {reconstruction_time:.2f} seconds ({reconstruction_time/60:.2f} minutes)")
    
    return reconstruction


def save_results(reconstruction, output_path, projections):
    """Save reconstruction results"""
    
    # Apply coordinate transformations to match volume in ground truth pickle file
    reconstruction = np.rot90(reconstruction, k=1, axes=(0,2))  # 90° around y-axis
    reconstruction = np.flip(reconstruction, axis=2)           # Flip z-axis
    reconstruction = np.flip(reconstruction, axis=0)           # Flip x-axis

    # Save as pickle for compatibility with your training pipeline
    result_data = {
        'fdk_recon': reconstruction,
        'shape': reconstruction.shape,
        'dtype': str(reconstruction.dtype)
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(result_data, f)
    
    # Save visualization as sanity check
    save_visualization(projections, reconstruction, output_path.replace('.pkl', '_sanity_check.jpg'))
    
    print(f"FDK reconstruction saved to: {output_path}")
    print(f"Shape: {reconstruction.shape}")
    print(f"Value range: [{reconstruction.min():.3f}, {reconstruction.max():.3f}]")


def save_visualization(projections, reconstruction, save_path):
    """Save visualization as sanity check"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Projections
    axes[0,0].imshow(projections[0], cmap='gray', aspect='auto')
    axes[0,0].set_title('First Projection')
    axes[0,0].set_xlabel('Detector U')
    axes[0,0].set_ylabel('Detector V')
    
    axes[0,1].imshow(projections[len(projections)//2], cmap='gray', aspect='auto')
    axes[0,1].set_title('Middle Projection')
    axes[0,1].set_xlabel('Detector U')
    axes[0,1].set_ylabel('Detector V')
    
    # Reconstruction slices
    if reconstruction.ndim == 3:
        # Show different slices to check anatomy
        slice_quarter = reconstruction.shape[2] // 4
        slice_half = reconstruction.shape[2] // 2
        slice_three_quarter = 3 * reconstruction.shape[2] // 4
        
        axes[0,2].imshow(reconstruction[:, :, slice_quarter], cmap='gray')
        axes[0,2].set_title(f'Axial Slice {slice_quarter}')
        
        axes[1,0].imshow(reconstruction[:, :, slice_half], cmap='gray')
        axes[1,0].set_title(f'Axial Slice {slice_half}')
        
        axes[1,1].imshow(reconstruction[:, :, slice_three_quarter], cmap='gray')
        axes[1,1].set_title(f'Axial Slice {slice_three_quarter}')
    else:
        axes[0,2].imshow(reconstruction, cmap='gray')
        axes[0,2].set_title('FDK Reconstruction')
    
    # Histogram
    axes[1,2].hist(reconstruction.flatten(), bins=50, alpha=0.7)
    axes[1,2].set_title('Intensity Distribution')
    axes[1,2].set_xlabel('HU Value')
    axes[1,2].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Sanity check visualization saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='TIGRE FDK CT Reconstruction')
    parser.add_argument('--input', required=True, help='Input data path')
    parser.add_argument('--output', required=True, help='Output pickle file path')
    parser.add_argument('--type', choices=['pickle', 'radiographs', 'sinogram'], 
                       default='pickle', help='Input data type')
    
    args = parser.parse_args()
    
    print(f"Loading {args.type} data from: {args.input}")
    projections, geo, angles = load_data(args.input, args.type)
    
    print(f"Performing TIGRE FDK reconstruction...")
    reconstruction = perform_fdk(projections, geo, angles)

    # Convert linear attenuation to HU (assuming water attenuation ~0.02 cm^-1)
    mu_water = 0.02  # Adjust based on your geometry/energy
    reconstruction_hu = (reconstruction - mu_water) / mu_water * 1000
    
    print("Saving results...")
    save_results(reconstruction_hu, args.output, projections)


if __name__ == "__main__":
    main()