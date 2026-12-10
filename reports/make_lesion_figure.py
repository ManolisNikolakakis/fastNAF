"""Lesion close-ups (2026-11-18; 2026-11-28: ReNAF 2.0 = box-mask runs `_bm`, FF+ReLU column added, CR/GR computed here
with the same code as reports/lesion_4dlung_gff.py instead of read from the 11-18 table): new lesion (inserted into the
target) and removed lesion (only in the old scan), for one test patient and view count. Crops around each lesion centre,
axial slice through the centre, window as make_figures.py (0..0.6).
Usage (naf env, repo root): python reports/make_lesion_figure.py [P107 S304 S302 10]  -> results/fig_lesions_<p>_v<V>.png/.pdf"""
import json, pickle, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, 'dataGenerator')
from ablation_4dlung import unit, P, soft_mask

p, t, s, V = (sys.argv[1:5] if len(sys.argv) > 4 else ('P107', 'S304', 'S302', '10'))
R = 'D:/ReNAF_runs/'
NAME = 'NAF + CAPL + CW'  # display name of renaf_rigu_cw_bm in the figure
L = json.load(open(f'data/lesions_{p}_{t}.json'))
gt0 = pickle.load(open(f'data/4dlung_{p}_{t}_50.pickle', 'rb'))['image'].astype(np.float32)
gtl = pickle.load(open(f'data/4dlung_{p}_{t}les_50.pickle', 'rb'))['image'].astype(np.float32)
ld = lambda f: np.load(f).astype(np.float32).reshape(gt0.shape)
run = lambda k: [('NeRP', ld(f'{R}lung4d_{p}_{t}{k}_nerp_rigu_v{V}_e500/eval/epoch_00500/image_pred.npy')),
                 ('FF+ReLU 8x256', ld(f'{R}lung4d_{p}_{t}{k}_fac_gff_relu_b_rigu_v{V}_lr1e-03_e1000/eval/epoch_01000/image_pred.npy')),
                 (NAME, ld(f'{R}lung4d_{p}_{t}{k}_renaf_rigu_cw_v{V}_bm/eval/epoch_03000/image_pred.npy'))]
old_rm = unit(f'{P}{p}_{t}_prev{s}_rigid_asdunitreg_v{V}_lesrm.pkl').reshape(gt0.shape)
vol = {'les': [('Target (truth)', gtl), ('ASD-POCS alone', unit(f'{P}{p}_{t}les_asd_v{V}_unit.pkl').reshape(gt0.shape))] + run('les'),
       'lesrm': [('Old scan (prior)', old_rm), ('Target (truth)', gt0)] + run('lesrm')}
ref = {'les': gtl, 'lesrm': old_rm}


def regions(les):  # identical to reports/lesion_4dlung_gff.py
    vox = L['side_mm'] / 128.0
    core = soft_mask(gt0.shape, L['side_mm'], [les]) > 0.5
    big = soft_mask(gt0.shape, L['side_mm'], [dict(les, radius_mm=les['radius_mm'] + 3 * vox)]) > 0.5
    near = soft_mask(gt0.shape, L['side_mm'], [dict(les, radius_mm=les['radius_mm'] + 1 * vox)]) > 0.5
    return core, big & ~near


lesions = [x for x in L['lesions'] if x['radius_mm'] in (5.0, 3.0)]  # 10 mm and 6 mm
rows = [(kind, les) for les in lesions for kind in ('les', 'lesrm')]
fig, axs = plt.subplots(len(rows), 5, figsize=(10, 2.15 * len(rows)))
for i, (kind, les) in enumerate(rows):
    x0, y0, z0 = les['center_vox128']; h = 14
    d = f"{2 * les['radius_mm']:.0f} mm"
    core, shell = regions(les)
    c_ref = ref[kind][core].mean() - ref[kind][shell].mean()
    for j, (name, v) in enumerate(vol[kind]):
        a = axs[i, j]
        a.imshow(v[max(0, x0 - h):x0 + h, max(0, y0 - h):y0 + h, z0], cmap='gray', vmin=0, vmax=0.6)
        a.set_xticks([]); a.set_yticks([])
        sc = (v[core].mean() - v[shell].mean()) / c_ref
        lab = ('CR ' if kind == 'les' else 'GR ') + f'{sc:.2f}' if 'truth' not in name and 'prior' not in name else ''
        a.set_title(f'{name}\n{lab}', fontsize=8)
    axs[i, 0].set_ylabel(('New lesion ' if kind == 'les' else 'Removed lesion ') + d, fontsize=9)
fig.suptitle(f'{p}, {V} views: CR = contrast recovery (1 = fully visible), GR = ghost ratio (0 = no ghost)', fontsize=9)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(f'results/fig_lesions_{p}_v{V}.{ext}', dpi=200)
print('saved', f'results/fig_lesions_{p}_v{V}.png')
