"""E2 (2026-11-12): change-aware prior weight maps, GT-free.
d(x) = G_1.5(|ASD - prior|), ASD = unit-scaled ASD-POCS recon of the same sparse views, prior = rigid old scan
registered to it. w(x) = 1 - clip((d - P50) / (P90 - P50), 0, 1), percentiles of d over a GT-free body mask
(G_2(ASD) > 0.05) -> per-volume calibration, no tuning. (A fixed threshold, w = 1 - clip(d / 0.05), switched the
prior off in most unchanged tissue: mean w there 0.12-0.45, because sparse-view ASD disagrees with the sharp prior
almost everywhere.) Saved next to the prior as <prior>_wp5090.npy (used via `prior_voxel_weight`).
Prints diagnostics vs GT (mean w in changed / unchanged body voxels, |GT - prior| > 0.05) -- reporting only.
Usage (naf env, repo root): python reports/make_change_weights.py P114:S304:S300 P115:S305:S300 ...
"""
import pickle, sys, numpy as np
from scipy.ndimage import gaussian_filter as G

P = 'src/utils/4dlungpriors/'
ld = lambda f: np.clip(pickle.load(open(f, 'rb'))['prior_recon'].astype(np.float32), 0, 1)
for spec in sys.argv[1:]:
    pid, tgt, pre = spec.split(':')
    gt = pickle.load(open(f'data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    body = G(gt, 1) > 0.05
    for v in (10, 5):
        pf = P + f'{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}.pkl'
        prior, asd = ld(pf), ld(P + f'{pid}_{tgt}_asd_v{v}_unit.pkl')
        d = G(np.abs(asd - prior), 1.5)
        lo, hi = np.percentile(d[G(asd, 2) > 0.05], [50, 90])
        w = 1 - np.clip((d - lo) / (hi - lo), 0, 1)
        np.save(pf.replace('.pkl', '_wp5090.npy'), w.astype(np.float32))
        chg = body & (np.abs(gt - prior) > 0.05)
        print(f'{pid} v{v}: mean w changed {w[chg].mean():.3f} | unchanged {w[body & ~chg].mean():.3f}')
