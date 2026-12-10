"""Longitudinal 4D-Lung (TCIA) -> NAF pickle + previous-scan prior.

Run in the `tigre` conda env (TIGRE, SimpleITK, pydicom).

  target: python dataGenerator/longitudinal_4dlung.py target --dicom <dir> --out data/x.pickle
  prior:  python dataGenerator/longitudinal_4dlung.py prior  --dicom <prior dir> --pickle data/x.pickle
              --ref <recon .pkl from ct_reconstruct.py> --out <prior .pkl>

Conventions mirror data/chest_50.pickle (NAF): 128^3 volume in [0, 1], declared 1 mm voxels,
DSD 1500, DSO 1000, 256^2 detector of 1 mm, 50 train views over 180 deg, 50 random val views,
no noise. image layout = [AP, LR, z] (axial slice = image[:, :, k]).
Physically the cube is `--side` mm wide (default 300 mm -> 2.34 mm voxels), centred on the lungs.
Projections are simulated from a 256^3 version of the volume (avoids the inverse crime);
`image` (the GT) is the 128^3 version.
HU -> [0, 1]: clip to [-1000, 1000] and scale linearly (attenuation is linear in HU).
"""
import argparse
import os
import pickle

import numpy as np
import SimpleITK as sitk

HU_MIN, HU_MAX = -1000.0, 1000.0


def read_series(d):
    if d.endswith((".nii", ".nii.gz")):  # opt-in (2026-11-18, NLST): a single NIfTI volume in HU; DICOM dirs unchanged
        return sitk.Cast(sitk.ReadImage(d), sitk.sitkFloat32)
    sub = [r for r, _, f in os.walk(d) if any(x.endswith(".dcm") for x in f)][0]
    r = sitk.ImageSeriesReader()
    r.SetFileNames(r.GetGDCMSeriesFileNames(sub))
    return sitk.Cast(r.Execute(), sitk.sitkFloat32)


def strip_couch(img):
    """Keep the largest connected body component (HU > -500, holes filled per slice); rest = air."""
    body = sitk.BinaryThreshold(img, -500, 1e6)
    body = sitk.BinaryMorphologicalOpening(body, [3, 3, 0])
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(body), sortByObjectSize=True) == 1
    arr = sitk.GetArrayFromImage(cc).astype(bool)
    from scipy.ndimage import binary_fill_holes
    arr = np.stack([binary_fill_holes(s) for s in arr])
    a = sitk.GetArrayFromImage(img)
    a[~arr] = -1000.0
    out = sitk.GetImageFromArray(a)
    out.CopyInformation(img)
    return out, arr


def cube_ref(center, side, n):
    sp = side / n
    ref = sitk.Image([n] * 3, sitk.sitkFloat32)
    ref.SetSpacing([sp] * 3)
    ref.SetOrigin([c - side / 2 + sp / 2 for c in center])
    return ref


def resample(img, ref, tfm=None, smooth=True):
    if smooth:  # anti-alias to the target spacing
        sig = [max(0.0, (rs ** 2 - s ** 2)) ** 0.5 / 2.355 for rs, s in zip(ref.GetSpacing(), img.GetSpacing())]
        img = sitk.SmoothingRecursiveGaussian(img, [max(s, 1e-3) for s in sig])
    return sitk.Resample(img, ref, tfm or sitk.Transform(), sitk.sitkLinear, -1000.0)


def to_naf(img):
    """sitk HU image -> NAF array [AP, LR, z] in [0, 1]."""
    a = sitk.GetArrayFromImage(img)  # (z, y, x)
    a = (np.clip(a, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
    return np.ascontiguousarray(np.transpose(a, (1, 2, 0))).astype(np.float32)


def from_naf(arr, ref):
    img = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(arr, (2, 0, 1))).astype(np.float32))
    img.CopyInformation(ref)
    return img


def naf_geo(n_voxel, d_voxel):
    from tigre.utilities.geometry import Geometry
    g = Geometry()
    g.DSD, g.DSO = 1.5, 1.0
    g.nDetector = np.array([256, 256]); g.dDetector = np.array([1.0, 1.0]) / 1000
    g.sDetector = g.nDetector * g.dDetector
    g.nVoxel = np.array([n_voxel] * 3); g.dVoxel = np.array([d_voxel] * 3) / 1000
    g.sVoxel = g.nVoxel * g.dVoxel
    g.offOrigin = np.zeros(3); g.offDetector = np.zeros(3)
    g.accuracy = 0.5; g.mode = "cone"; g.filter = None
    return g


def project(img_naf, angles):
    import tigre
    n = img_naf.shape[0]
    geo = naf_geo(n, 128.0 / n)  # same physical box as the 128^3 / 1 mm NAF volume
    # identical call to dataGenerator/generateData.py
    return tigre.Ax(np.transpose(img_naf, (2, 1, 0)).copy(), geo, angles)[:, ::-1, :]


def make_target(a):
    img, mask = strip_couch(read_series(a.dicom))
    arr = sitk.GetArrayFromImage(img)
    lung = (arr < -400) & mask
    zz, yy, xx = np.nonzero(lung)
    idx_c = [(xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2, (zz.min() + zz.max()) / 2]
    center = img.TransformContinuousIndexToPhysicalPoint(idx_c)
    if a.overlap_dicom:  # opt-in: keep the cube inside the z-overlap of target and prior scan (scanner coordinates)
        zr = lambda im: sorted(im.TransformIndexToPhysicalPoint([0, 0, k])[2] for k in (0, im.GetSize()[2] - 1))
        (t0, t1), (p0, p1) = zr(img), zr(read_series(a.overlap_dicom))
        lo, hi = max(t0, p0), min(t1, p1)
        a.side = min(a.side, hi - lo)
        center = (center[0], center[1], float(np.clip(center[2], lo + a.side / 2, hi - a.side / 2)))
        print(f"z overlap [{lo:.0f}, {hi:.0f}] mm -> side {a.side:.1f} mm, centre z {center[2]:.0f}")
    ref128, ref256 = cube_ref(center, a.side, 128), cube_ref(center, a.side, 256)
    gt = to_naf(resample(img, ref128))
    hi = to_naf(resample(img, ref256))
    rng = np.random.default_rng(0)
    data = dict(numTrain=50, numVal=50, DSD=1500.0, DSO=1000.0, nDetector=[256, 256], dDetector=[1.0, 1.0],
                nVoxel=[128, 128, 128], dVoxel=[1.0, 1.0, 1.0], offOrigin=[0, 0, 0], offDetector=[0, 0],
                accuracy=0.5, mode="cone", filter=None, totalAngle=180.0, startAngle=0.0, randomAngle=False,
                convert=False, rescale_slope=1.0, rescale_intercept=0.0, normalize=True, noise=0)
    data["image"] = gt
    tr = np.linspace(0, np.pi, 51)[:-1]
    va = np.sort(rng.random(50) * np.pi)
    data["train"] = {"angles": tr, "projections": project(hi, tr).astype(np.float32)}
    data["val"] = {"angles": va, "projections": project(hi, va).astype(np.float32)}
    # extra (ignored by the NAF loader): physical cube, to resample other scans onto the same grid
    data["cube"] = {"origin": ref128.GetOrigin(), "spacing": ref128.GetSpacing(), "side_mm": a.side,
                    "hu_window": (HU_MIN, HU_MAX), "dicom": a.dicom}
    with open(a.out, "wb") as f:
        pickle.dump(data, f)
    print(f"saved {a.out}: image {gt.shape} [{gt.min():.3f},{gt.max():.3f}], "
          f"proj max {data['train']['projections'].max():.3f}, voxel {ref128.GetSpacing()[0]:.2f} mm")


def make_prior(a):
    """Previous scan -> target cube. Rigid registration (Mattes MI) to a reconstruction of the
    *target's sparse projections* (`--ref`, e.g. ASD-POCS from ct_reconstruct.py), never to the GT."""
    with open(a.pickle, "rb") as f:
        d = pickle.load(f)
    ref128 = sitk.Image([128] * 3, sitk.sitkFloat32)
    ref128.SetOrigin(d["cube"]["origin"]); ref128.SetSpacing(d["cube"]["spacing"])
    prior, _ = strip_couch(read_series(a.dicom))

    # unregistered: scanner coordinates only
    out = {"none": to_naf(resample(prior, ref128))}
    if a.ref:
        with open(a.ref, "rb") as f:
            r = pickle.load(f)["prior_recon"]
        r = (r - r.min()) / (r.max() - r.min())  # same normalisation as the NAF loader
        fixed = from_naf(r.astype(np.float32), ref128)
        moving = sitk.Cast(sitk.IntensityWindowing(prior, HU_MIN, HU_MAX, 0.0, 1.0), sitk.sitkFloat32)
        init = sitk.Euler3DTransform()  # identity = scanner coordinates (cube centre as rotation centre)
        init.SetCenter(ref128.TransformContinuousIndexToPhysicalPoint([63.5] * 3))
        if a.init == "moments":  # scans in different scanner frames (no overlap at identity): align centres of mass
            init = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                                     sitk.CenteredTransformInitializerFilter.MOMENTS)
        R = sitk.ImageRegistrationMethod()
        R.SetMetricAsMattesMutualInformation(32)
        R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, 0)
        R.SetInterpolator(sitk.sitkLinear)
        R.SetOptimizerAsRegularStepGradientDescent(2.0, 1e-4, 300)
        R.SetOptimizerScalesFromPhysicalShift()
        R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0])
        R.SetInitialTransform(init, inPlace=False)
        tfm = R.Execute(fixed, moving)
        print("rigid:", tfm.GetParameters() if hasattr(tfm, "GetParameters") else tfm,
              "metric", R.GetMetricValue(), R.GetOptimizerStopConditionDescription())
        out["rigid"] = to_naf(resample(prior, ref128, tfm))
        if a.bspline:
            # Deformable refinement: B-spline (mesh a.mesh^3) optimised on top of the rigid transform
            # (moving = original prior, rigid as moving-initial transform), then rigid+B-spline composed
            # and applied ONCE to the original DICOM (no double interpolation).
            bs = sitk.BSplineTransformInitializer(fixed, [a.mesh] * 3, order=3)
            B = sitk.ImageRegistrationMethod()
            B.SetMetricAsMattesMutualInformation(32)
            B.SetMetricSamplingStrategy(B.RANDOM); B.SetMetricSamplingPercentage(0.2, 0)
            B.SetInterpolator(sitk.sitkLinear)
            B.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=100)
            B.SetShrinkFactorsPerLevel([4, 2, 1]); B.SetSmoothingSigmasPerLevel([2, 1, 0])
            B.SetMovingInitialTransform(tfm)
            B.SetInitialTransform(bs, inPlace=True)
            B.Execute(fixed, moving)
            print("bspline metric", B.GetMetricValue(), B.GetOptimizerStopConditionDescription())
            comp = sitk.CompositeTransform(tfm)  # applied last
            comp.AddTransform(bs)                # applied first (fixed -> B-spline -> rigid -> prior)
            out["bspline"] = to_naf(resample(prior, ref128, comp))
    gt = d["image"]
    for k, v in out.items():
        mse = np.mean((v - gt) ** 2)
        print(f"prior[{k}] vs target GT: PSNR {10 * np.log10(1 / mse):.2f} dB")
        path = a.out.replace(".pkl", f"_{k}{a.tag}.pkl")
        with open(path, "wb") as f:
            pickle.dump({"prior_recon": v, "shape": v.shape, "dtype": str(v.dtype)}, f)
        print("saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["target", "prior"])
    p.add_argument("--dicom", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pickle", help="target pickle (prior mode)")
    p.add_argument("--ref", help="recon of target sparse projections to register to (prior mode)")
    p.add_argument("--bspline", action="store_true", help="also save a B-spline-refined prior (prior mode)")
    p.add_argument("--mesh", type=int, default=4, help="B-spline control mesh size per axis (prior mode)")
    p.add_argument("--tag", default="", help="suffix for output names (prior mode)")
    p.add_argument("--side", type=float, default=300.0, help="cube side in mm (target mode)")
    p.add_argument("--overlap_dicom", help="prior scan (target mode): limit the cube to the z-overlap of both scans")
    p.add_argument("--init", choices=["identity", "moments"], default="identity",
                   help="rigid initialisation (prior mode): scanner coordinates, or centres of mass")
    a = p.parse_args()
    make_target(a) if a.mode == "target" else make_prior(a)
