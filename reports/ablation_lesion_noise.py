"""Analysis of the 2026-11-15 ablations (dataGenerator/ablation_4dlung.py, configs tools/runs_1115_ablation.py).
Lesions, per lesion (core = soft mask > 0.5, shell = 1-3 voxels outside the sphere, contrast = mean(core) - mean(shell)):
  insert: contrast recovery CR = contrast(recon) / contrast(GT with lesion)  (1 = lesion fully admitted, 0 = absent)
  remove: ghost ratio GR = contrast(recon) / contrast(old-scan prior with lesion)  (0 = no ghost, 1 = full ghost)
  w = mean change weight in the core (did the GT-free change map flag the lesion?).
  References: old scan alone (the registered prior) and ASD-POCS alone, same views.
Noise: whole-volume PSNR / SSIM vs the clean ReNAF 2.0 run (seed 42).
Usage (naf env, repo root): python reports/ablation_lesion_noise.py [P114]  -> prints markdown"""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, 'dataGenerator'); sys.path.insert(0, '.')
from ablation_4dlung import soft_mask, unit, P
from src.utils.util import get_psnr_3d, get_ssim_3d

R = 'D:/ReNAF_runs/'
PAT = [('P107', 'S304', 'S302'), ('P108', 'S305', 'S301'), ('P109', 'S305', 'S300'), ('P110', 'S306', 'S300'),
       ('P111', 'S304', 'S301'), ('P112', 'S306', 'S301'), ('P116', 'S303', 'S300'), ('P117', 'S308', 'S301')]
if len(sys.argv) > 1 and sys.argv[1] == 'P114':
    PAT = [('P114', 'S304', 'S300')]
METHODS = [('renaf_rigu_cw', 'ReNAF 2.0'), ('renaf_rigu', 'no weight'), ('nerp_rigu', 'NeRP')]
SUFFIX = {'nerp_rigu': '_e500'}  # 2026-11-17: NeRP test runs (500 epochs, final epoch read)


def pred(name, ep='epoch_03000'):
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


rows = {}  # (kind, v, method, radius) -> list of values
fmt = lambda x: '  -  ' if x is None else f'{x:5.2f}'
out = ['| patient | views | lesion | arm | ' + ' | '.join(['old scan', 'ASD'] + [m[1] for m in METHODS]) + ' | w (cw) |',
       '|---|---|---|---|' + '---|' * (len(METHODS) + 3)]
for pid, tgt, pre in PAT:
    jf = f'data/lesions_{pid}_{tgt}.json'
    if not os.path.exists(jf):
        continue
    L = json.load(open(jf))
    gt0 = pickle.load(open(f'data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    gtl = pickle.load(open(f'data/4dlung_{pid}_{tgt}les_50.pickle', 'rb'))['image'].astype(np.float32)
    for v in (10, 5):
        for kind in ('les', 'lesrm'):
            if kind == 'les':
                ref, old = gtl, unit(f'{P}{pid}_{tgt}les_prev{pre}_rigid_asdunitreg_v{v}.pkl')
                asd = unit(f'{P}{pid}_{tgt}les_asd_v{v}_unit.pkl')
                w = np.load(f'{P}{pid}_{tgt}les_prev{pre}_rigid_asdunitreg_v{v}_wp5090.npy')
            else:
                old = unit(f'{P}{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}_lesrm.pkl')
                ref, asd = old, unit(f'{P}{pid}_{tgt}_asd_v{v}_unit.pkl')
                w = np.load(f'{P}{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}_lesrm_wp5090.npy')
            vols = [old, asd] + [pred(f'lung4d_{pid}_{tgt}{kind}_{m}_v{v}' + SUFFIX.get(m, ''), 'epoch_00500' if m in SUFFIX else 'epoch_03000') for m, _ in METHODS]
            for les in L['lesions']:
                core, shell = regions(gt0.shape, L['side_mm'], les)
                c_ref = contrast(ref, core, shell)
                vals = [None if x is None else contrast(x, core, shell) / c_ref for x in vols]
                d = 2 * les['radius_mm']
                for name, x in zip(['old', 'asd'] + [m for m, _ in METHODS] + ['w'], vals + [w[core].mean()]):
                    if x is not None:
                        rows.setdefault((kind, v, d, name), []).append(x)
                arm = 'insert CR' if kind == 'les' else 'remove GR'
                out.append(f'| {pid} | {v} | {d:.0f} mm | {arm} | ' + ' | '.join(fmt(x) for x in vals) +
                           f' | {w[core].mean():.2f} |')
print('\n'.join(out))

print('\n**Mean over patients** (CR: higher = better; GR: lower = better; n = patients with that run)\n')
print('| views | lesion | arm | old scan | ASD | ' + ' | '.join(m[1] for m in METHODS) + ' | w |')
print('|---|---|---|' + '---|' * (len(METHODS) + 3))
for kind in ('les', 'lesrm'):
    for v in (10, 5):
        for d in (6, 10, 20):
            cells = []
            for name in ['old', 'asd'] + [m for m, _ in METHODS] + ['w']:
                x = rows.get((kind, v, d, name))
                cells.append('  -  ' if not x else f'{np.mean(x):.2f} (n={len(x)})')
            print(f'| {v} | {d} mm | {"insert CR" if kind == "les" else "remove GR"} | ' + ' | '.join(cells) + ' |')

print('\n**Poisson noise, whole-volume PSNR / SSIM** (I0 1e4 baselines: NAF, ReNAF-ASD from the noisy views)\n')
NZ = [('renaf_rigu_cw', ''), ('renaf_rigu_cw', 'n1e5'), ('renaf_rigu_cw', 'n1e4'), ('naf', ''), ('naf', 'n1e4'),
      ('renaf_asdunit', ''), ('renaf_asdunit', 'n1e4')]
print('| patient | views | ' + ' | '.join(f'{m} {k or "clean"}' for m, k in NZ) + ' |')
print('|---|---|' + '---|' * len(NZ))
acc = {}
for pid, tgt, pre in PAT:
    gt = pickle.load(open(f'data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    for v in (10, 5):
        cells = []
        for m, k in NZ:
            x = pred(f'lung4d_{pid}_{tgt}{k}_{m}_v{v}')
            if x is None:
                cells.append('-'); continue
            ps, ss = get_psnr_3d(x.reshape(gt.shape), gt), get_ssim_3d(x.reshape(gt.shape), gt)
            acc.setdefault((v, m, k), []).append((ps, ss)); cells.append(f'{ps:.2f} / {ss:.3f}')
        print(f'| {pid} | {v} | ' + ' | '.join(cells) + ' |')
for v in (10, 5):
    print(f'| **mean** | {v} | ' + ' | '.join(
        f'{np.mean([a for a, _ in acc[(v, m, k)]]):.2f} / {np.mean([b for _, b in acc[(v, m, k)]]):.3f} (n={len(acc[(v, m, k)])})'
        if acc.get((v, m, k)) else '-' for m, k in NZ) + ' |')
