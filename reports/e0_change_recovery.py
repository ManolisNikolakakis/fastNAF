"""E0 (2026-11-19): change-recovery ratio rho, analysis only (no training).
rho = <mu - prior, GT - prior> / ||GT - prior||^2 over the CHANGED body voxels, prior = the registered rigid GT-free old
scan of the same view count (for every method, also those trained with an ASD prior: rho always measures how much of the
true old-scan -> target change appears). rho = 1: all true change recovered; 0: old scan copied; < 0: moved away.
Changed mask = same symmetric GT-free mask as region_table_e2.py (|GT - rigid| > 0.05 or |GT - bspline| > 0.05, in body).
Cf. "prior-image bias" in prior-image-based CT (Zhang et al.; venue to check). Seed 42, final epoch, TEST set.
Usage (naf env, repo root): python reports/e0_change_recovery.py > reports/2026-11-19_e0_rho.md"""
import os, pickle, numpy as np
from scipy.ndimage import gaussian_filter

R, P = 'D:/ReNAF_runs/', './src/utils/4dlungpriors/'
PAT = [('P107', 'S304', 'S302'), ('P108', 'S305', 'S301'), ('P109', 'S305', 'S300'), ('P110', 'S306', 'S300'),
       ('P111', 'S304', 'S301'), ('P112', 'S306', 'S301'), ('P116', 'S303', 'S300'), ('P117', 'S308', 'S301')]
# method -> (run-name suffix, final epoch dir)
METH = {'naf': ('', 'epoch_03000'), 'renaf_asdunit': ('', 'epoch_03000'), 'warm_rigu': ('', 'epoch_03000'),
        'renaf_rigu': ('', 'epoch_03000'), 'renaf_rigu_cw': ('', 'epoch_03000'), 'nerpasd': ('_e500', 'epoch_00500'),
        'nerp_rigu': ('_e500', 'epoch_00500'), 'nerpw_rigu': ('_e500', 'epoch_00500'),
        'sirenloss_rigu': ('_e1000', 'epoch_01000')}
ld = lambda f: np.clip(pickle.load(open(f, 'rb'))['prior_recon'].astype(np.float32), 0, 1)

res = {}
for pid, tgt, pre in PAT:
    gt = pickle.load(open(f'./data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    body = gaussian_filter(gt, 1) > 0.05
    for v in (10, 5):
        rig = ld(P + f'{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}.pkl')
        bs = ld(P + f'{pid}_{tgt}_prev{pre}_bspline_asdunitregbs_v{v}.pkl')
        chg = body & ((np.abs(gt - rig) > 0.05) | (np.abs(gt - bs) > 0.05))
        dt = (gt - rig)[chg]
        rows = {'ASD alone': ld(P + f'{pid}_{tgt}_asd_v{v}_unit.pkl')}
        for m, (suf, ep) in METH.items():
            f = f'{R}lung4d_{pid}_{tgt}_{m}_v{v}{suf}/eval/{ep}/image_pred.npy'
            rows[m] = np.load(f).astype(np.float32).reshape(gt.shape) if os.path.exists(f) else None
        for m, x in rows.items():
            if x is not None:
                res.setdefault((m, v), {})[pid] = float(np.dot((x - rig)[chg], dt) / np.dot(dt, dt))

print('# E0 change-recovery ratio rho (test set, seed 42; 1 = all true change, 0 = old scan copied)\n')
for v in (10, 5):
    print(f'\n## {v} views\n\n| method | ' + ' | '.join(p for p, _, _ in PAT) + ' | mean |\n|---|' + '---|' * (len(PAT) + 1))
    for m in ['ASD alone'] + list(METH):
        d = res.get((m, v), {})
        if d:
            vals = [d.get(p) for p, _, _ in PAT]
            ok = [x for x in vals if x is not None]
            print(f'| {m} | ' + ' | '.join('–' if x is None else f'{x:.2f}' for x in vals) + f' | {np.mean(ok):.2f} (n={len(ok)}) |')
