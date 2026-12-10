"""Changed/unchanged-region table for the GT-free prior runs (E2 + test set), seed 42, final epoch.
Same definitions as region_table_longitudinal.py, but the symmetric change mask uses the GT-free priors:
changed = body voxels where GT differs > 0.05 (100 HU) from EITHER the rigid (`_rigid_asdunitreg`) or the B-spline
(`_bspline_asdunitregbs`) old-scan prior of the same view count. GT is used only for scoring.
Usage (naf env, repo root): python reports/region_table_e2.py P114:S304:S300:lung4d_S304 P115:S305:S300 ...
(4th field = run-name prefix of the older runs, default lung4d_<pid>_<tgt>)."""
import os, pickle, sys, numpy as np
from scipy.ndimage import gaussian_filter

R, P = 'D:/ReNAF_runs/', './src/utils/4dlungpriors/'
METH = ['naf', 'renaf_asdunit', 'rho_rigu', 'warm_rigu', 'renaf_rigu', 'renaf_rigu_cw', 'nerpasd', 'nerp_rigu']
# 2026-11-18: NeRP (SIREN) runs: name suffix + final epoch; all other methods unchanged (epoch_03000, no suffix)
RUN = {'nerp_rigu': ('_e500', 'epoch_00500'), 'nerpasd': ('_e500', 'epoch_00500')}
ld = lambda f: np.clip(pickle.load(open(f, 'rb'))['prior_recon'].astype(np.float32), 0, 1)


def pred(run, ep='epoch_03000'):
    f = os.path.join(R, run, 'eval', ep, 'image_pred.npy')
    return np.load(f).astype(np.float32) if os.path.exists(f) else None


print('| patient | views | method | PSNR body | changed | unchanged |')
print('|---|---|---|---|---|---|')
for spec in sys.argv[1:]:
    pid, tgt, pre, *old = spec.split(':')
    old = old[0] if old else f'lung4d_{pid}_{tgt}'
    gt = pickle.load(open(f'./data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    body = gaussian_filter(gt, 1) > 0.05
    psnr = lambda a, m: 10 * np.log10(1.0 / np.mean((a[m] - gt[m]) ** 2))
    for v in (10, 5):
        rig = ld(P + f'{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}.pkl')
        bs = ld(P + f'{pid}_{tgt}_prev{pre}_bspline_asdunitregbs_v{v}.pkl')
        chg = body & ((np.abs(gt - rig) > 0.05) | (np.abs(gt - bs) > 0.05))
        unc = body & ~chg
        rows = [('prior rigid', rig), ('prior bspline', bs), ('ASD alone', ld(P + f'{pid}_{tgt}_asd_v{v}_unit.pkl'))]
        for m in METH:
            suf, ep = RUN.get(m, ('', 'epoch_03000'))
            run = f'lung4d_{pid}_{tgt}_{m}_v{v}{suf}'
            if not os.path.isdir(R + run):
                run = f'{old}_{m}_v{v}{suf}'
            rows.append((m, pred(run, ep)))
        for name, x in rows:
            if x is not None:
                print(f'| {pid} | {v} | {name} | {psnr(x, body):.2f} | {psnr(x, chg):.2f} | {psnr(x, unc):.2f} |')
        print(f'| {pid} | {v} | (changed = {chg.sum() / body.sum():.1%} of body) | | | |', flush=True)
