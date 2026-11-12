"""Changed/unchanged-region table for all longitudinal runs (seed 42, final epoch), symmetric change mask.
Changed = body voxels where GT differs > 0.05 (100 HU) from EITHER the rigid or the B-spline old-scan prior
(the ones registered to the same-view ASD recon), so neither prior is favoured. Same definitions as
analyze_longitudinal.py. Usage (naf env, repo root): python reports/region_table_longitudinal.py > out.md"""
import os, pickle, re, numpy as np
from scipy.ndimage import gaussian_filter

R, P = 'D:/ReNAF_runs/', './src/utils/4dlungpriors/'
PAT = [('P114', 'S304', 'lung4d_S304'), ('P119', 'S307', 'lung4d_P119_S307'),
       ('P115', 'S305', 'lung4d_P115_S305'), ('P113', 'S304', 'lung4d_P113_S304')]
METH = ['naf', 'renaf_prev', 'renaf_prevbs2', 'rho_prevbs2', 'renaf_asd', 'warm_prevbs2', 'const_prevbs2']


def prior(p):
    v = pickle.load(open(p, 'rb'))['prior_recon'].astype(np.float32)
    return (v - v.min()) / (v.max() - v.min())


def last_pred(run):
    ev = os.path.join(R, run, 'eval')
    if not os.path.isdir(ev):
        return None
    eps = sorted(d for d in os.listdir(ev) if d.startswith('epoch_'))
    f = os.path.join(ev, eps[-1], 'image_pred.npy') if eps else None
    return (np.load(f).astype(np.float32), eps[-1]) if f and os.path.exists(f) else None


print('| patient | views | method | ep | PSNR | body | changed | unchanged | pull |')
print('|---|---|---|---|---|---|---|---|---|')
for pid, tgt, pre in PAT:
    gt = pickle.load(open(f'./data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    body = gaussian_filter(gt, 1) > 0.05
    psnr = lambda a, m: 10 * np.log10(1.0 / np.mean((a[m] - gt[m]) ** 2))
    for v in (10, 5):
        rig = prior(P + f'{pid}_{tgt}_prevS300_rigid_asdreg_v{v}.pkl')
        bs = prior(P + f'{pid}_{tgt}_prevS300_bspline_asdreg_v{v}.pkl')
        chg = body & ((np.abs(gt - rig) > 0.05) | (np.abs(gt - bs) > 0.05))
        unc = body & ~chg
        den = np.abs(bs - gt)[chg].mean()  # pull relative to the B-spline prior
        rows = [('prior rigid', rig, '-'), ('prior bspline', bs, '-'),
                ('prior asd', prior(P + f'{pid}_{tgt}_asd_v{v}.pkl'), '-')]
        for m in METH:
            r = last_pred(f'{pre}_{m}_v{v}')
            if r is not None:
                rows.append((m, r[0], r[1][6:]))
        print(f'| {pid} | {v} | changed = {chg.sum() / body.sum():.1%} of body | | | | | | |')
        for name, vol, ep in rows:
            a = np.ones_like(gt, bool)
            print(f'| {pid} | {v} | {name} | {ep} | {psnr(vol, a):.2f} | {psnr(vol, body):.2f} | '
                  f'{psnr(vol, chg):.2f} | {psnr(vol, unc):.2f} | {np.abs(vol - gt)[chg].mean() / den:.3f} |')
