"""2026-11-17 DEV analysis (P114, P115): network x prior mechanism x change weight, + NeRP lesion cases (P114).
Final epoch of each run (hash 3000, SIREN 1000) + best eval epoch (stats.txt; for information only, never used to
pick results). Regions: symmetric GT-free change mask as reports/region_table_e2.py. Lesion CR/GR as
reports/ablation_lesion_noise.py. Runs are looked up on D:/ReNAF_runs and C:/ReNAF_runs_local.
Usage (naf env, repo root): python reports/dev_factorial_1117.py"""
import glob, json, os, pickle, sys
import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, 'dataGenerator'); sys.path.insert(0, '.')
from ablation_4dlung import soft_mask, unit
from src.utils.util import get_ssim_3d
ROOTS, P = ['D:/ReNAF_runs/', 'C:/ReNAF_runs_local/'], './src/utils/4dlungpriors/'
ld = lambda f: np.clip(pickle.load(open(f, 'rb'))['prior_recon'].astype(np.float32), 0, 1)

def run_dir(name):
    for r in ROOTS:
        if os.path.isdir(r + name): return r + name
def final(name):
    d = run_dir(name)
    if d is None: return None, None
    eps = sorted(glob.glob(d + '/eval/epoch_*/image_pred.npy'))
    if not eps: return None, None
    best = max(((float(open(os.path.dirname(e) + '/stats.txt').read().split('psnr_3d:')[1].split()[0]), os.path.dirname(e)[-5:])
                for e in eps), default=None)
    return np.load(eps[-1]).astype(np.float32), (eps[-1].split('epoch_')[1][:5], best)

ARMS = [('hash', 'pre-fit', 'no', 'warm_rigu'), ('hash', 'pre-fit', 'yes', 'warmw_rigu'),
        ('hash', 'loss', 'no', 'renaf_rigu'), ('hash', 'loss', 'yes', 'renaf_rigu_cw'),
        ('SIREN', 'pre-fit (NeRP)', 'no', 'nerp_rigu_{v}_e1000'), ('SIREN', 'pre-fit (NeRP)', 'yes', 'nerpw_rigu_{v}_e1000'),
        ('SIREN', 'pre-fit + loss', 'yes', 'nerpcw_rigu_{v}_e1000'),
        ('SIREN', 'loss lr1e-4', 'no', 'sirenloss_rigu_{v}_lr1e-4_e1000'), ('SIREN', 'loss lr1e-4', 'yes', 'sirencw_rigu_{v}_lr1e-4_e1000'),
        ('SIREN', 'loss lr1e-5', 'no', 'sirenloss_rigu_{v}_lr1e-5_e1000'), ('SIREN', 'loss lr1e-5', 'yes', 'sirencw_rigu_{v}_lr1e-5_e1000'),
        ('-', 'ReNAF-ASD', '-', 'renaf_asdunit')]
def rname(pid, tgt, arm, v, var=''):
    s = arm.format(v=f'v{v}') if '{v}' in arm else f'{arm}_v{v}'
    n = f'lung4d_{pid}_{tgt}{var}_{s}'
    if pid == 'P114' and v == 10 and arm.startswith('nerp_') and not var: n = 'lung4d_P114_S304_nerp_rigu_v10_pilot1000'
    return n

print('| patient | views | network | mechanism | change w | run | final ep | PSNR | SSIM | body | changed | unchanged | best ep (PSNR) |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for pid, tgt, pre in [('P114', 'S304', 'S300'), ('P115', 'S305', 'S300')]:
    gt = pickle.load(open(f'./data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    body = gaussian_filter(gt, 1) > 0.05
    ps = lambda a, m: 10 * np.log10(1.0 / np.mean((a[m] - gt[m]) ** 2))
    for v in (10, 5):
        rig = ld(P + f'{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}.pkl'); bs = ld(P + f'{pid}_{tgt}_prev{pre}_bspline_asdunitregbs_v{v}.pkl')
        ch = body & ((np.abs(gt - rig) > 0.05) | (np.abs(gt - bs) > 0.05)); un = body & ~ch
        extra = [('-', 'old scan alone', '-', rig, None)]
        pf = f'D:/ReNAF_runs/piccs/dev_{pid}_{tgt}_v{v}_r0.8.pkl'
        if os.path.exists(pf): extra.append(('-', 'PICCS (r 0.8)', '-', ld(pf), None))
        rows = [(n, m, c, *final(rname(pid, tgt, a, v)), rname(pid, tgt, a, v)) for n, m, c, a in ARMS]
        for n, m, c, x, info, *rn in rows + [(n, m, c, x, i, '') for n, m, c, x, i in extra]:
            if x is None: continue
            x = x.reshape(gt.shape)
            fe, best = info if info else ('-', None)
            bs_ = f'{best[1]} ({best[0]:.2f})' if best else '-'
            print(f'| {pid} | {v} | {n} | {m} | {c} | {rn[0] if rn else ""} | {fe} | {ps(x, np.ones_like(body)):.2f} | {get_ssim_3d(x, gt):.3f} | '
                  f'{ps(x, body):.2f} | {ps(x, ch):.2f} | {ps(x, un):.2f} | {bs_} |')

# lesions, P114
print('\n**Lesions P114** (insert: contrast recovery CR, 1 = admitted; remove: ghost ratio GR, 0 = no ghost), 20 / 10 / 6 mm\n')
print('| views | arm | old scan | ASD | ReNAF 2.0 (hash, loss, w) | no weight (hash, loss) | NeRP (SIREN, pre-fit) |')
print('|---|---|---|---|---|---|---|')
pid, tgt, pre = 'P114', 'S304', 'S300'
L = json.load(open(f'data/lesions_{pid}_{tgt}.json'))
gt0 = pickle.load(open(f'data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
gtl = pickle.load(open(f'data/4dlung_{pid}_{tgt}les_50.pickle', 'rb'))['image'].astype(np.float32)
def regions(les):
    vox = L['side_mm'] / 128.0
    m_in = soft_mask(gt0.shape, L['side_mm'], [les]) > 0.5
    big = soft_mask(gt0.shape, L['side_mm'], [dict(les, radius_mm=les['radius_mm'] + 3 * vox)]) > 0.5
    near = soft_mask(gt0.shape, L['side_mm'], [dict(les, radius_mm=les['radius_mm'] + vox)]) > 0.5
    return m_in, big & ~near
con = lambda x, c, s: x[c].mean() - x[s].mean()
for kind in ('les', 'lesrm'):
    for v in (10, 5):
        if kind == 'les':
            ref, old, asd = gtl, unit(f'{P}{pid}_{tgt}les_prev{pre}_rigid_asdunitreg_v{v}.pkl'), unit(f'{P}{pid}_{tgt}les_asd_v{v}_unit.pkl')
        else:
            old = unit(f'{P}{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}_lesrm.pkl'); ref, asd = old, unit(f'{P}{pid}_{tgt}_asd_v{v}_unit.pkl')
        vols = [old, asd] + [final(f'lung4d_{pid}_{tgt}{kind}_{s}')[0] for s in
                             (f'renaf_rigu_cw_v{v}', f'renaf_rigu_v{v}', f'nerp_rigu_v{v}_e1000')]
        cells = []
        for x in vols:
            if x is None: cells.append('-'); continue
            x = x.reshape(gt0.shape); vals = []
            for les in sorted(L['lesions'], key=lambda l: -l['radius_mm']):
                c, s = regions(les); vals.append(con(x, c, s) / con(ref, c, s))
            cells.append(' / '.join(f'{a:.2f}' for a in vals))
        print(f'| {v} | {"insert CR" if kind == "les" else "remove GR"} | ' + ' | '.join(cells) + ' |')
