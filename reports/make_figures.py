"""Figures for manuscript/slides (2026-11-15) -> results/ (gitignored). Test set (8 patients), seed 42 unless noted.
Usage (naf env, repo root): python reports/make_figures.py [patient for slice figures, default P109_S305:S300]
Reads run outputs from D:/ReNAF_runs/, priors from src/utils/4dlungpriors/, region table from
reports/2026-11-13_regions_testset.md. Metrics: same code as training (src/utils/util.py)."""
import os, sys, csv, pickle, re, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.util import get_psnr_3d, get_ssim_3d

R, PR, OUT = 'D:/ReNAF_runs/', 'src/utils/4dlungpriors/', 'results/'
os.makedirs(OUT, exist_ok=True)
PAT = ['P107_S304', 'P108_S305', 'P109_S305', 'P110_S306', 'P111_S304', 'P112_S306', 'P116_S303', 'P117_S308']
PRE = dict(P107='S302', P108='S301', P109='S300', P110='S300', P111='S301', P112='S301', P116='S300', P117='S301')
# (key, label); order = display order, ours last
METH = [('naf', 'NAF'), ('r2gs', 'R²-GS'), ('r2gs_old', 'R²-GS, old-scan init'), ('rho_rigu', 'ρ-NAF, old scan'),
        ('renaf_asdunit', 'ReNAF, ASD prior'), ('warm_rigu', 'Warm-start, old scan'),
        ('renaf_rigu', 'ReNAF, old scan'), ('nerpasd', 'NeRP, ASD prior'), ('nerp_rigu', 'NeRP, old scan'),
        ('renaf_rigu_cw', 'ReNAF 2.0')]
# 2026-11-18: NeRP (SIREN) runs have a suffix and a different final epoch; all other methods unchanged
RUN = {'nerp_rigu': ('_e500', 'epoch_00500'), 'nerpasd': ('_e500', 'epoch_00500')}
LAB = dict(METH)
BLUE, GREY, INK, MUTED, ORANGE = '#2a78d6', '#9aa0a6', '#1f2328', '#59636e', '#eb6834'
plt.rcParams.update({'font.size': 6.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans', 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
gt_of = lambda p: pickle.load(open(f'data/4dlung_{p}_50.pickle', 'rb'))['image'].astype(np.float32)
ld = lambda f: np.clip(pickle.load(open(f, 'rb'))['prior_recon'].astype(np.float32), 0, 1)


def vol(m, p, v, sd=''):
    if m.startswith('r2gs'):
        f = f'{R}r2gs/r2gs_4dlung_{p}_{v}v{"_oldscan" if m == "r2gs_old" else ""}/point_cloud/iteration_30000/vol_pred.npy'
    else:
        suf, ep = RUN.get(m, ('', 'epoch_03000'))
        f = f'{R}lung4d_{p}_{m}_v{v}{sd}{suf}/eval/{ep}/image_pred.npy'
    return np.load(f).astype(np.float32) if os.path.exists(f) else None


def stats(m, p, v, sd):
    suf, ep = RUN.get(m, ('', 'epoch_03000'))
    f = f'{R}lung4d_{p}_{m}_v{v}{sd}{suf}/eval/{ep}/stats.txt'
    if not os.path.exists(f):
        return None
    d = dict(l.split(':') for l in open(f) if ':' in l)
    return float(d['psnr_3d']), float(d['ssim_3d'])


def save(fig, name):
    fig.savefig(OUT + name + '.png'); fig.savefig(OUT + name + '.pdf'); plt.close(fig)


# ---------------- 1. per-patient metrics table (CSV) ----------------
rows = []
for p in PAT:
    gt = None
    for v in (10, 5):
        for m, _ in METH:
            for sd in (['', '_s43', '_s44'] if not m.startswith('r2gs') else ['']):
                if m.startswith('r2gs'):
                    x = vol(m, p, v)
                    if x is None:
                        continue
                    gt = gt_of(p) if gt is None else gt
                    x = x.reshape(gt.shape); s = (get_psnr_3d(x, gt), get_ssim_3d(x, gt))
                else:
                    s = stats(m, p, v, sd)
                if s is not None:
                    rows.append(dict(patient=p, views=v, method=m, seed=sd.strip('_s') or '42', psnr=round(float(s[0]), 3),
                                     ssim=round(float(s[1]), 4)))
with open(OUT + 'per_patient_metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
s42 = {(r['patient'], r['views'], r['method']): r['psnr'] for r in rows if r['seed'] == '42'}

# ---------------- 2. dot plot: whole-volume PSNR per method ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, v in zip(axs, (10, 5)):
    for i, (m, lab) in enumerate(METH):
        y = [s42[(p, v, m)] for p in PAT if (p, v, m) in s42]
        if len(y) < len(PAT):
            continue
        c = BLUE if m == 'renaf_rigu_cw' else GREY
        jit = np.linspace(-0.18, 0.18, len(y))
        ax.scatter(y, i + jit, s=10, color=c, alpha=0.55, linewidths=0, zorder=2)
        ax.plot([np.mean(y)] * 2, [i - 0.32, i + 0.32], color=BLUE if m == 'renaf_rigu_cw' else INK, lw=2, zorder=3)
        ax.text(max(y) + 0.15, i, f'{np.mean(y):.2f}', ha='left', va='center', fontsize=5.8,
                color=BLUE if m == 'renaf_rigu_cw' else INK)
    ax.set_yticks(range(len(METH))); ax.set_yticklabels([l for _, l in METH])
    ax.set_title(f'{v} views', color=INK, fontsize=7.5, pad=4); ax.set_xlabel('PSNR (dB), whole volume')
    ax.grid(axis='x', color='#e6e8eb', lw=0.6); ax.set_axisbelow(True); ax.set_ylim(-0.6, len(METH) - 0.2)
fig.suptitle('Test set (8 patients, seed 42): dots = patients, bar and number = mean', fontsize=6.5, color=MUTED, y=1.07)
save(fig, 'fig_psnr_per_method')

# ---------------- 3. paired differences: ours minus baseline, per patient ----------------
base = [m for m, _ in METH if m != 'renaf_rigu_cw']
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, v in zip(axs, (10, 5)):
    for i, m in enumerate(base):
        d = [s42[(p, v, 'renaf_rigu_cw')] - s42[(p, v, m)] for p in PAT if (p, v, m) in s42]
        if len(d) < len(PAT):
            continue
        ax.scatter(d, [i] * len(d), s=12, color=BLUE, alpha=0.6, linewidths=0, zorder=2)
        ax.text(max(d) + 0.25, i, f'{sum(x > 0 for x in d)}/{len(d)}', va='center', fontsize=5.8, color=MUTED)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(base))); ax.set_yticklabels([LAB[m] for m in base])
    ax.set_title(f'{v} views', color=INK, fontsize=7.5, pad=4); ax.set_xlabel('PSNR gain of ReNAF 2.0 over baseline (dB)')
    ax.grid(axis='x', color='#e6e8eb', lw=0.6); ax.set_axisbelow(True)
fig.suptitle('Per-patient paired difference (seed 42); right = ReNAF 2.0 better, n/8 = patients where ReNAF 2.0 wins',
             fontsize=6.5, color=MUTED, y=1.07)
save(fig, 'fig_paired_gain')

# ---------------- 4. changed vs unchanged regions (from region table) ----------------
reg = {}
for l in open('reports/2026-11-18_regions_testset.md'):  # 2026-11-18: same table + NeRP rows
    c = [x.strip() for x in l.strip().strip('|').split('|')]
    if len(c) == 6 and re.match(r'P\d+', c[0]) and c[3]:
        reg.setdefault((int(c[1]), c[2]), []).append((float(c[4]), float(c[5])))
show = [('prior rigid', 'Old scan alone'), ('ASD alone', 'ASD-POCS alone'), ('naf', 'NAF'), ('rho_rigu', 'ρ-NAF'),
        ('renaf_asdunit', 'ReNAF, ASD'), ('warm_rigu', 'Warm-start'), ('renaf_rigu', 'ReNAF, old scan'),
        ('nerp_rigu', 'NeRP'), ('renaf_rigu_cw', 'ReNAF 2.0')]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1))
for ax, v in zip(axs, (10, 5)):
    for m, lab in show:
        a = np.array(reg[(v, m)]).mean(0)
        ref = m in ('prior rigid', 'ASD alone')
        c = BLUE if m == 'renaf_rigu_cw' else GREY
        ax.scatter(*a, s=40 if m == 'renaf_rigu_cw' else 26, facecolor='white' if ref else c, edgecolor=c if not ref else MUTED,
                   linewidths=1.2, zorder=3)
        off, ha = ((5, -9), 'left') if m in ('renaf_asdunit', 'nerp_rigu') else (((-5, 3), 'right') if m == 'ASD alone' else ((5, 3), 'left'))
        ax.annotate(lab, a, xytext=off, textcoords='offset points', fontsize=6, color=INK, ha=ha)
    ax.set_xlabel('PSNR in changed regions (dB)'); ax.set_ylabel('PSNR in unchanged regions (dB)')
    ax.set_title(f'{v} views', color=INK, fontsize=7.5, pad=4); ax.grid(color='#e6e8eb', lw=0.6); ax.set_axisbelow(True)
    ax.margins(x=0.25, y=0.08)
fig.suptitle('Mean of 8 test patients (body voxels, seed 42); hollow = prior alone, no network. Up-right is better',
             fontsize=6.5, color=MUTED, y=1.06)
fig.tight_layout()
save(fig, 'fig_regions_scatter')

# ---------------- 5/6. slice figures for one patient ----------------
spec = sys.argv[1] if len(sys.argv) > 1 else 'P109_S305:S300'
p, pre = spec.split(':'); pid = p.split('_')[0]
gt = gt_of(p); body = gaussian_filter(gt, 1) > 0.05
SL = [('naf', 'NAF'), ('renaf_asdunit', 'ReNAF, ASD'), ('warm_rigu', 'Warm-start'), ('renaf_rigu', 'ReNAF, old scan'),
      ('nerp_rigu', 'NeRP'), ('renaf_rigu_cw', 'ReNAF 2.0')]
disp = lambda a: a  # axial slice image[:, :, k] = [AP, LR]: anterior up, spine down (checked visually)
for v in (10, 5):
    rig = ld(PR + f'{p}_prev{pre}_rigid_asdunitreg_v{v}.pkl'); bs = ld(PR + f'{p}_prev{pre}_bspline_asdunitregbs_v{v}.pkl')
    asd = ld(PR + f'{p}_asd_v{v}_unit.pkl')
    chg = body & ((np.abs(gt - rig) > 0.05) | (np.abs(gt - bs) > 0.05))
    zs = np.arange(int(0.25 * 128), int(0.75 * 128))
    k = int(zs[np.argmax(chg[:, :, zs].sum((0, 1)))])
    cols = [('Ground truth', gt), ('Old scan (registered)', rig)] + [(l, vol(m, p, v)) for m, l in SL]
    fig, axs = plt.subplots(2, len(cols), figsize=(1.45 * len(cols), 3.1))
    for j, (t, x) in enumerate(cols):
        sl = x[:, :, k]
        axs[0, j].imshow(disp(sl), cmap='gray', vmin=0, vmax=0.6)
        ps = get_psnr_3d(x, gt) if j else None
        axs[0, j].set_title(t + (f'\n{ps:.2f} dB' if j else '\n'), fontsize=6, color=BLUE if t == 'ReNAF 2.0' else INK)
        if j:
            im = axs[1, j].imshow(disp(2000 * np.abs(sl - gt[:, :, k])), cmap='Reds', vmin=0, vmax=300)
        else:
            axs[1, j].imshow(disp(gt[:, :, k]), cmap='gray', vmin=0, vmax=0.6)
            axs[1, j].contour(disp(chg[:, :, k].astype(float)), levels=[0.5], colors=ORANGE, linewidths=0.6)
            axs[1, j].set_title('changed region', fontsize=5.5, color=ORANGE)
        for a in axs[:, j]:
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    cb = fig.colorbar(im, ax=axs[1, :].tolist(), fraction=0.015, pad=0.01)
    cb.set_label('|error| (HU)', fontsize=5.5); cb.ax.tick_params(labelsize=5)
    fig.suptitle(f'{v} views, axial slice {k} (most changed voxels); display window -1000..200 HU; '
                 f'PSNR = whole volume', fontsize=6, color=MUTED, y=1.03)
    save(fig, f'fig_slices_{pid}_v{v}')

    # change map figure (10 v and 5 v)
    d = gaussian_filter(np.abs(asd - rig), 1.5)
    wmap = np.load(PR + f'{p}_prev{pre}_rigid_asdunitreg_v{v}_wp5090.npy')
    true = body & (np.abs(gt - rig) > 0.05)
    pan = [('Target (ground truth)', gt, 'gray', 0, 0.6), ('Old scan (registered)', rig, 'gray', 0, 0.6),
           (f'ASD-POCS, {v} views', asd, 'gray', 0, 0.6), ('Change map', 2000 * d, 'Reds', 0, 240),
           ('Prior weight', wmap, 'gray', 0, 1)]
    fig, axs = plt.subplots(1, 5, figsize=(7.3, 1.85))
    for a, (t, x, cm, lo, hi) in zip(axs, pan):
        a.imshow(disp(x[:, :, k]), cmap=cm, vmin=lo, vmax=hi); a.set_title(t, fontsize=6, color=INK)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    axs[4].contour(disp(true[:, :, k].astype(float)), levels=[0.5], colors=ORANGE, linewidths=0.6)
    # 2026-12-03: header text removed (paper caption carries it: white = keep old scan, orange = true change > 100 HU)
    save(fig, f'fig_change_map_{pid}_v{v}')
print('written:', sorted(os.listdir(OUT)))
