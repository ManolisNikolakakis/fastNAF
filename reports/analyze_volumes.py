"""Per-frequency-band and per-region error of reconstructions vs GT (chest, 128^3).
Usage: python analyze.py name=path.npy|pkl ...   (pkl = prior, min-max normalised as in training)"""
import sys, pickle, numpy as np
from scipy.ndimage import gaussian_filter, sobel
gt = pickle.load(open('data/chest_50.pickle', 'rb'))['image'].astype(np.float32)
def load(p):
    if p.endswith('.npy'): return np.load(p).astype(np.float32)
    v = pickle.load(open(p, 'rb'))['prior_recon']; return ((v - v.min()) / (v.max() - v.min())).astype(np.float32)
# radial frequency bins (cycles/voxel, Nyquist 0.5)
f = np.fft.fftfreq(128); FX, FY, FZ = np.meshgrid(f, f, f, indexing='ij'); R = np.sqrt(FX**2 + FY**2 + FZ**2)
bands = [(0, .05), (.05, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1)]
Gf = np.fft.fftn(gt)
body = gaussian_filter(gt, 1) > 0.05
grad = np.sqrt(sum(sobel(gaussian_filter(gt, 1), axis=a)**2 for a in range(3)))
edge = body & (grad > np.percentile(grad[body], 80)); smooth = body & ~edge
def psnr(a, b, m=None):
    m = np.ones_like(a, bool) if m is None else m
    return 10 * np.log10(1.0 / np.mean((a[m] - b[m])**2))
print('%-14s %6s %6s %6s %6s | rel. error energy per band (|E_f|^2/|G_f|^2), cycles/voxel' % ('vol', 'all', 'body', 'edge', 'smooth'))
print('%-14s %27s | ' % ('', '') + ' '.join('%5.2f-%-4.2f' % b for b in bands))
for arg in sys.argv[1:]:
    name, p = arg.split('=', 1); v = load(p)
    Ef = np.fft.fftn(v - gt)
    rel = [np.sum(np.abs(Ef[(R >= lo) & (R < hi)])**2) / np.sum(np.abs(Gf[(R >= lo) & (R < hi)])**2) for lo, hi in bands]
    print('%-14s %6.2f %6.2f %6.2f %6.2f | ' % (name, psnr(v, gt), psnr(v, gt, body), psnr(v, gt, edge), psnr(v, gt, smooth)) + ' '.join('%10.4f' % r for r in rel))
