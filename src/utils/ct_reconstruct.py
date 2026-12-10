import os
import pickle
import numpy as np
import argparse
import tigre
import tigre.algorithms as algs
import matplotlib.pyplot as plt
import imageio.v2 as iio
import time

UNIT_SCALE = False  # set by --unit_scale in main()
PICCS_PRIOR, PICCS_RATIO = None, None  # set by --prior / --prior_ratio (method piccs only)


def downsample_volume(geo, factor=2):
    """Create a downsampled geometry."""
    geo_low = tigre.geometry()
    geo_low.DSD = geo.DSD
    geo_low.DSO = geo.DSO
    geo_low.nDetector = geo.nDetector
    geo_low.dDetector = geo.dDetector
    geo_low.sDetector = geo.sDetector
    geo_low.nVoxel = (geo.nVoxel // factor).astype(int)
    geo_low.dVoxel = geo.dVoxel * factor
    geo_low.sVoxel = geo_low.nVoxel * geo_low.dVoxel
    geo_low.offOrigin = geo.offOrigin
    geo_low.offDetector = geo.offDetector
    geo_low.mode = geo.mode
    geo_low.accuracy = geo.accuracy
    return geo_low

def load_data(data_path, data_type):
    """Load data based on type: pickle, radiographs, or sinogram"""
    if data_type == "pickle":
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        projections = data["train"]["projections"]
        angles = data["train"]["angles"]
        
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
        geo.mode = data.get("mode", "cone")
        geo.accuracy = data.get("accuracy", 0.5)

        #converting mm to cm
        geo.DSD = geo.DSD / 10.0
        geo.DSO = geo.DSO / 10.0
        geo.dDetector = geo.dDetector / 10.0
        geo.dVoxel = geo.dVoxel / 10.0
        geo.sDetector = geo.nDetector * geo.dDetector
        geo.sVoxel = geo.nVoxel * geo.dVoxel

        if UNIT_SCALE:
            # GT-free: NAF data were simulated with the geometry in metres (dataGenerator/generateData.py),
            # here it is in cm, so line integrals differ by exactly 100x.
            projections = projections * 100.0
            print("Applied unit scaling factor: 100 (m -> cm), no GT used")
        elif data.get("normalize", False):
            # NOTE: uses the GT volume to set a global scale (old behaviour, kept as default).
            gt_volume = data["image"]
            gt_projections = tigre.Ax(gt_volume, geo, angles)
            scaling_factor = gt_projections.max() / projections.max()
            projections = projections * scaling_factor
            print(f"Applied scaling factor: {scaling_factor:.2f}")
        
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


def apply_subset(projections, angles, subset_pct):
    """Evenly sample a percentage of projections (and matching angles)."""
    total = projections.shape[0]
    n_keep = max(1, round(total * subset_pct / 100.0))
    indices = np.linspace(0, total - 1, n_keep, dtype=int)
    projections = projections[indices]
    if angles is not None:
        angles = angles[indices]
    print(f"Subset: using {n_keep}/{total} radiographs ({subset_pct}%)")
    return projections, angles


def reconstruct(projections, geo, angles, method):
    """Perform reconstruction using specified method"""
    if geo is None:
        geo = tigre.geometry_default(high_quality=False)
        if projections.ndim == 3:
            geo.nDetector = np.array(projections.shape[1:])
            geo.nVoxel = np.array([256, 256, projections.shape[0]])
        else:
            geo.nDetector = np.array(projections.shape)
            geo.nVoxel = np.array([256, 256, 1])
    
    if angles is None:
        angles = np.linspace(0, 2*np.pi, projections.shape[0], endpoint=False)
    
    start_time = time.time()
    
    if method == "fdk":
        result = algs.fdk(projections, geo, angles)
    
    elif method == "sart":
        result = algs.sart(projections, geo, angles, niter=200, blocksize=10, lmbda=0.5)
    
    elif method == "cgls":
        result = algs.cgls(projections, geo, angles, niter=100)
    
    elif method == "asd_pocs":
        result = algs.asd_pocs(projections, geo, angles, niter=30, alpha=0.001, 
                            epsilon=1e-4, ng=20, delta=-0.005, blocksize=20)

    elif method == "piccs":
        # 2026-11-16 (opt-in): PICCS (Chen et al. 2008), TIGRE piccs (blocksize 1; os_piccs with blocksize 20
        # under-converged on P114 10 v: ratio 0 -> 19.6 dB vs piccs 24.9). niter/alpha/tviter as asd_pocs above;
        # deterministic. prior_ratio = weight of TV(x - prior) vs TV(x). Prior in NAF layout -> inverse of save_results().
        prior = np.flip(np.flip(PICCS_PRIOR, axis=0), axis=2)
        prior = np.ascontiguousarray(np.rot90(prior, k=-1, axes=(0, 2))).astype(np.float32)
        result = algs.piccs(projections, geo, angles, niter=30, alpha=0.001, tviter=20,
                            prior=prior, prior_ratio=PICCS_RATIO)

    else:
        raise ValueError(f"Unknown method: {method}")
    
    elapsed = time.time() - start_time
    print(f"Reconstruction completed in {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    
    return result


def save_results(reconstruction, output_path, projections):
    """Save reconstruction results"""
    reconstruction = np.rot90(reconstruction, k=1, axes=(0,2))
    reconstruction = np.flip(reconstruction, axis=2)
    reconstruction = np.flip(reconstruction, axis=0)

    result_data = {
        'prior_recon': reconstruction,
        'shape': reconstruction.shape,
        'dtype': str(reconstruction.dtype)
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(result_data, f)
    
    save_visualization(projections, reconstruction, output_path.replace('.pkl', '_sanity_check.jpg'))
    
    print(f"Reconstruction saved to: {output_path}")
    print(f"Shape: {reconstruction.shape}, Range: [{reconstruction.min():.3f}, {reconstruction.max():.3f}]")


def save_visualization(projections, reconstruction, save_path):
    """Save visualization"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0,0].imshow(projections[0], cmap='gray', aspect='auto')
    axes[0,0].set_title('First Projection')
    
    axes[0,1].imshow(projections[len(projections)//2], cmap='gray', aspect='auto')
    axes[0,1].set_title('Middle Projection')
    
    if reconstruction.ndim == 3:
        axes[0,2].imshow(reconstruction[:, :, reconstruction.shape[2]//4], cmap='gray')
        axes[0,2].set_title(f'Axial Slice (1/4)')
        
        axes[1,0].imshow(reconstruction[:, :, reconstruction.shape[2]//2], cmap='gray')
        axes[1,0].set_title(f'Axial Slice (1/2)')
        
        axes[1,1].imshow(reconstruction[:, :, 3*reconstruction.shape[2]//4], cmap='gray')
        axes[1,1].set_title(f'Axial Slice (3/4)')
    else:
        axes[0,2].imshow(reconstruction, cmap='gray')
        axes[0,2].set_title('Reconstruction')
    
    axes[1,2].hist(reconstruction.flatten(), bins=50, alpha=0.7)
    axes[1,2].set_title('Intensity Distribution')
    axes[1,2].set_xlabel('Value')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='TIGRE CT Reconstruction')
    parser.add_argument('--input', required=True, help='Input data path')
    parser.add_argument('--output', required=True, help='Output pickle file path')
    parser.add_argument('--method', required=True, choices=['fdk', 'sart', 'cgls', 'asd_pocs', 'piccs'],
                       help='Reconstruction method')
    parser.add_argument('--type', choices=['pickle', 'radiographs', 'sinogram'], 
                       default='pickle', help='Input data type')
    parser.add_argument('--subset', type=float, default=100.0,
                       help='Percentage of radiographs to use, sampled evenly (0-100, default: 100)')
    parser.add_argument('--no_hu', action='store_true',
                       help='Skip the percentile-HU conversion and [-1000, 3000] clip (default off = old behaviour)')

    parser.add_argument('--unit_scale', action='store_true',
                       help='Scale projections by the fixed m->cm factor 100 instead of the GT-based factor (default off = old behaviour)')

    parser.add_argument('--prior', help='piccs only: prior .pkl (NAF layout, prior_recon), e.g. registered old scan')
    parser.add_argument('--prior_ratio', type=float, default=0.5, help='piccs only: weight of TV(x - prior)')

    args = parser.parse_args()
    global UNIT_SCALE, PICCS_PRIOR, PICCS_RATIO
    UNIT_SCALE = args.unit_scale
    if args.method == 'piccs':
        PICCS_PRIOR = np.clip(pickle.load(open(args.prior, 'rb'))['prior_recon'].astype(np.float32), 0, 1)
        PICCS_RATIO = args.prior_ratio

    if not (0 < args.subset <= 100):
        parser.error("--subset must be between 0 (exclusive) and 100 (inclusive)")
    
    print(f"Loading {args.type} data from: {args.input}")
    projections, geo, angles = load_data(args.input, args.type)

    if args.subset < 100.0:
        projections, angles = apply_subset(projections, angles, args.subset)
    
    print(f"Performing {args.method.upper()} reconstruction...")
    n_voxels_total = int(np.prod(geo.nVoxel)) if geo is not None else 0
    if n_voxels_total > 40_000_000:
        from scipy.ndimage import zoom
        print(f"Large volume detected ({geo.nVoxel}), downsampling for reconstruction...")
        geo_low = downsample_volume(geo, factor=1)
        print(f"Reconstructing at: {geo_low.nVoxel}")
        reconstruction = reconstruct(projections, geo_low, angles, args.method)
        # Upsample back to original resolution
        zoom_factors = geo.nVoxel / geo_low.nVoxel
        print(f"Upsampling back to: {geo.nVoxel}")
        reconstruction = zoom(reconstruction, zoom_factors, order=1)
    else:
        reconstruction = reconstruct(projections, geo, angles, args.method)

    print(f"Raw reconstruction - Min: {reconstruction.min():.6f}, Max: {reconstruction.max():.6f}, Mean: {reconstruction.mean():.6f}")

    if args.no_hu:
        # Keep the reconstruction in the data's own attenuation units (same units as the GT 'image');
        # only negatives are clipped. Training min-max normalises the prior either way.
        reconstruction = np.clip(reconstruction, 0, None)
        save_results(reconstruction, args.output, projections)
        return

    # Use percentile-based calibration instead of fixed mu_water
    mu_water = np.percentile(reconstruction, 85)  # or use reconstruction.mean()

    # Convert to HU
    reconstruction = (reconstruction - mu_water) / mu_water * 1000

    print(f"Before clipping - Min: {reconstruction.min():.2f}, Max: {reconstruction.max():.2f}")
    print(f"Values below -1000: {(reconstruction < -1000).sum()} voxels")
    print(f"Values above 3000: {(reconstruction > 3000).sum()} voxels")

    # Clip to reasonable CT range
    reconstruction = np.clip(reconstruction, -1000, 3000)

    save_results(reconstruction, args.output, projections)

    print(f"After HU conversion - Min: {reconstruction.min():.2f}, Max: {reconstruction.max():.2f}, Mean: {reconstruction.mean():.2f}")


if __name__ == "__main__":
    main()