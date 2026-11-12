"""Common evaluator: re-score predicted volumes from any method (ReNAF/NAF runs, SAX-NeRF, R2-Gaussian, priors)
against the GT volume of a NAF pickle with the SAME metric code used in training (src/utils/util.py:
get_psnr_3d / get_ssim_3d, data range 1). Usage (naf env, repo root):
  python reports/eval_volumes.py data/chest_50.pickle name=path.npy|path.pkl ...
.pkl = prior (min-max normalised as in training)."""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.util import get_psnr_3d, get_ssim_3d


def load(p):
    if p.endswith('.npy'):
        return np.load(p).astype(np.float32)
    v = pickle.load(open(p, 'rb'))['prior_recon'].astype(np.float32)
    return (v - v.min()) / (v.max() - v.min())


gt = pickle.load(open(sys.argv[1], 'rb'))['image'].astype(np.float32)
print('%-40s %7s %6s' % ('volume', 'PSNR', 'SSIM'))
for arg in sys.argv[2:]:
    name, p = arg.split('=', 1)
    v = load(p).reshape(gt.shape)
    print('%-40s %7.2f %6.3f' % (name, get_psnr_3d(v, gt), get_ssim_3d(v, gt)))
