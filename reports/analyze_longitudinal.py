"""Error in changed vs unchanged regions for the longitudinal (previous-scan prior) experiment.
Usage: python reports/analyze_longitudinal.py <target.pickle> <prev_prior.pkl> name=path.npy|pkl ...
  changed region = body voxels where |GT - prev_prior| > 0.05 (= 100 HU with the [-1000, 1000] window).
  pull = mean_changed |pred - GT| / mean_changed |prev - GT|  (1 = as wrong as the old scan, 0 = perfect).
  pkl = prior, min-max normalised as in training."""
import sys, pickle, numpy as np
from scipy.ndimage import gaussian_filter


def load(p):
    if p.endswith('.npy'):
        return np.load(p).astype(np.float32)
    v = pickle.load(open(p, 'rb'))['prior_recon']
    return ((v - v.min()) / (v.max() - v.min())).astype(np.float32)


gt = pickle.load(open(sys.argv[1], 'rb'))['image'].astype(np.float32)
prev = load(sys.argv[2])
body = gaussian_filter(gt, 1) > 0.05
chg = body & (np.abs(gt - prev) > 0.05)
unc = body & ~chg
psnr = lambda a, m: 10 * np.log10(1.0 / np.mean((a[m] - gt[m]) ** 2))
print(f'changed: {chg.sum() / body.sum():.1%} of body voxels')
print('%-22s %6s %6s %7s %7s %6s' % ('vol', 'all', 'body', 'changed', 'unchgd', 'pull'))
den = np.abs(prev - gt)[chg].mean()
for arg in sys.argv[3:]:
    name, p = arg.split('=', 1)
    v = load(p)
    m = np.ones_like(gt, bool)
    print('%-22s %6.2f %6.2f %7.2f %7.2f %6.3f' % (name, psnr(v, m), psnr(v, body), psnr(v, chg), psnr(v, unc),
                                                np.abs(v - gt)[chg].mean() / den))
