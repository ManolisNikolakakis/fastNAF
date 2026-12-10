"""2026-11-27 4D-Lung test lesion analysis incl. the Fourier-feature networks (runs D:/ReNAF_runs/tools/runs_1124_les_gff.py).
Same metric code as reports/ablation_lesion_noise.py / reports/lesion_nlst.py. Question: is the lesion trade-off
(hash admits new lesions, NeRP avoids ghosts) caused by the encoding/network or by NeRP's pre-fit?
  FF + ReLU 8x256 (annealed loss), FF + SIREN 8x256 (annealed loss, = NeRP's network without pre-fit), NeRP (pre-fit).
ReNAF 2.0 / no weight here = box-mask reruns `_bm` (D:/ReNAF_runs/tools/runs_1127_les_bm.py, 2026-11-28); the 11-27
version of this report used the mask-off runs.
Usage (naf env, repo root): python reports/lesion_4dlung_gff.py > reports/2026-11-27_lesions_4dlung_gff.md"""
import json, pickle, sys
import numpy as np
sys.path.insert(0, 'dataGenerator'); sys.path.insert(0, '.')
import os
from ablation_4dlung import soft_mask, unit, P

R = 'D:/ReNAF_runs/'


def pred(name, ep):  # helpers as in reports/lesion_nlst.py (importing it would run its analysis)
    f = f'{R}{name}/eval/{ep}/image_pred.npy'
    return np.load(f).astype(np.float32) if os.path.exists(f) else None


def contrast(v, core, shell):
    return v[core].mean() - v[shell].mean()


def regions(shape, side, les):
    m_in = soft_mask(shape, side, [les]) > 0.5
    vox = side / 128.0
    big = soft_mask(shape, side, [dict(les, radius_mm=les['radius_mm'] + 3 * vox)]) > 0.5
    near = soft_mask(shape, side, [dict(les, radius_mm=les['radius_mm'] + 1 * vox)]) > 0.5
    return m_in, big & ~near

PAT = [('P107', 'S304', 'S302'), ('P108', 'S305', 'S301'), ('P109', 'S305', 'S300'), ('P110', 'S306', 'S300'),
       ('P111', 'S304', 'S301'), ('P112', 'S306', 'S301'), ('P116', 'S303', 'S300'), ('P117', 'S308', 'S301')]
M = [('ReNAF 2.0', 'renaf_rigu_cw_v{v}_bm', 'epoch_03000'), ('no weight', 'renaf_rigu_v{v}_bm', 'epoch_03000'),
     ('FF+ReLU', 'fac_gff_relu_b_rigu_v{v}_lr1e-03_e1000', 'epoch_01000'),
     ('FF+SIREN', 'fac_gff_siren_b_rigu_v{v}_lr1e-04_e1000', 'epoch_01000'), ('NeRP', 'nerp_rigu_v{v}_e500', 'epoch_00500'),
     ('pre-fit', 'warm_rigu_v{v}_bm', 'epoch_03000')]  # NAF + pre-fit (hash, box mask), runs_1207_les_noise_bm.py, added 12-08
rows, per = {}, {}
for pid, tgt, pre in PAT:
    L = json.load(open(f'data/lesions_{pid}_{tgt}.json'))
    gt0 = pickle.load(open(f'data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    gtl = pickle.load(open(f'data/4dlung_{pid}_{tgt}les_50.pickle', 'rb'))['image'].astype(np.float32)
    for v in (10, 5):
        for kind in ('les', 'lesrm'):
            ref = gtl if kind == 'les' else unit(f'{P}{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}_lesrm.pkl')
            vols = [pred(f'lung4d_{pid}_{tgt}{kind}_' + pat.format(v=v), ep) for _, pat, ep in M]
            for les in L['lesions']:
                core, shell = regions(gt0.shape, L['side_mm'], les)
                c = contrast(ref, core, shell); d = round(2 * les['radius_mm'])
                vals = [None if x is None else contrast(x, core, shell) / c for x in vols]
                per[(pid, kind, v, d)] = vals
                for (lab, _, _), x in zip(M, vals):
                    if x is not None: rows.setdefault((kind, v, d, lab), []).append(x)
print('# 4D-Lung test lesions incl. Fourier-feature networks (seed 42)\n')
print('CR insert (higher better), GR remove (lower better); mean over 8 patients; last columns = cases better than NeRP.\n')
print('| views | lesion | arm | ' + ' | '.join(m[0] for m in M) + ' | ReNAF 2.0 better | FF+ReLU better | FF+SIREN better | pre-fit better |')
print('|---|---|---|' + '---|' * (len(M) + 4))
for kind in ('les', 'lesrm'):
    for v in (10, 5):
        for d in (6, 10, 20):
            cells = [f'{np.mean(rows[(kind, v, d, m[0])]):.2f} (n={len(rows[(kind, v, d, m[0])])})' if rows.get((kind, v, d, m[0])) else '-' for m in M]
            wins = []
            for j in (0, 2, 3, 5):
                pr = [(val[j], val[4]) for (p, k, vv, dd), val in per.items() if k == kind and vv == v and dd == d and val[j] is not None and val[4] is not None]
                wins.append(f'{sum((a > b) if kind == "les" else (a < b) for a, b in pr)}/{len(pr)}')
            print(f'| {v} | {d} mm | {"insert CR" if kind == "les" else "remove GR"} | ' + ' | '.join(cells) + ' | ' + ' | '.join(wins) + ' |')
