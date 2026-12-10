"""2026-11-28 paper figures for the final method set -> results/ (gitignored). Seed 42, final epochs, our metric code.
  fig_factorial          encoding x MLP size x activation, FAC protocol (annealed loss, no change weight, 1000 ep, box mask);
                         dev = 4 patients x 8 cells (filled), test = 8 patients x the 4 cells run on test (hollow).
  fig_prior_quality      prior PSNR (rigid GT-free registered old scan) vs PSNR(NeRP) - PSNR(method), both datasets,
                         parsed from reports/2026-11-24_prior_quality_nlst_stats.md (per-case table).
  fig_slices_<case>_v<V> axial slice + |error| for the final method set; 4D-Lung P110 (typical NeRP lead, chosen 11-18)
                         and the NLST case with the median ReNAF 2.0 PSNR at 10 views (rule fixed before plotting).
Usage (naf env, repo root): python reports/make_paper_figures.py"""
import json, os, pickle, re, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, binary_fill_holes
from scipy.stats import spearmanr
sys.path.insert(0, '.')
from src.utils.util import get_psnr_3d

R, PR, OUT = 'D:/ReNAF_runs/', 'src/utils/4dlungpriors/', 'results/'
BLUE, ORANGE, GREY, INK, MUTED = '#2a78d6', '#eb6834', '#9aa0a6', '#1f2328', '#59636e'
plt.rcParams.update({'font.size': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans', 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
NAME = 'NAF + CAPL + CW'  # display name of renaf_rigu_cw_bm in figures (report tables still key it as 'ReNAF 2.0')
LR = json.load(open('D:/ReNAF_runs/tools/lr_1119.json'))
DEV = [('P113', 'S304'), ('P114', 'S304'), ('P115', 'S305'), ('P119', 'S307')]
TEST = [('P107', 'S304'), ('P108', 'S305'), ('P109', 'S305'), ('P110', 'S306'), ('P111', 'S304'), ('P112', 'S306'),
        ('P116', 'S303'), ('P117', 'S308')]


def save(fig, name):
    fig.savefig(OUT + name + '.png'); fig.savefig(OUT + name + '.pdf'); plt.close(fig); print('saved', name)


def psnr_of(run, ep):
    f = f'{R}{run}/eval/{ep}/stats.txt'
    if not os.path.exists(f): return None
    return float(re.search(r'psnr_3d: ([\d.]+)', open(f).read()).group(1))


def mean_over(cases, name_fn, ep):
    x = [psnr_of(name_fn(p, t), ep) for p, t in cases]
    return None if any(v is None for v in x) else float(np.mean(x))


# ---------------- 1. factorial ----------------
cells = [(e, s, a) for e in ('hash', 'gff') for s in ('s', 'b') for a in ('relu', 'siren')]
fac = lambda c, v, lr: (lambda p, t: f'lung4d_{p}_{t}_fac_{c}_rigu_v{v}_lr{lr:.0e}_e1000')
test_name = {'hash_relu_s': None, 'hash_relu_b': None, 'gff_relu_b': None,
             'gff_siren_b': lambda v: (lambda p, t: f'lung4d_{p}_{t}_sirenloss_rigu_v{v}_e1000')}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=False)
for ax, v in zip(axs, (10, 5)):
    for i, (e, s, a) in enumerate(cells):
        c = f'{e}_{a}_{s}'
        col, mk = (BLUE, 'o') if a == 'relu' else (ORANGE, '^')
        dv = mean_over(DEV, fac(c, v, LR[c]), 'epoch_01000')
        if dv is not None:
            ax.scatter(i, dv, s=34, color=col, marker=mk, zorder=3, linewidths=0)
            ax.text(i, dv + 0.25, f'{dv:.1f}', ha='center', va='bottom', fontsize=6, color=INK)
        if c in test_name:
            fn = test_name[c](v) if test_name[c] else fac(c, v, LR[c])
            tv = mean_over(TEST, fn, 'epoch_01000')
            if tv is not None:
                ax.scatter(i, tv, s=34, facecolor='white', edgecolor=col, marker=mk, linewidths=1.2, zorder=3)
                ax.text(i + 0.18, tv, f'{tv:.1f}', ha='left', va='center', fontsize=6, color=MUTED)
        if c == 'hash_siren_b':
            ax.annotate('lr 1e-5\n(others collapse)', (i, dv), xytext=(7, 0), textcoords='offset points', ha='left',
                        va='center', fontsize=5.5, color=MUTED)
    nerp = mean_over(TEST, lambda p, t: f'lung4d_{p}_{t}_nerp_rigu_v{v}_e500', 'epoch_00500')
    ax.axhline(nerp, color=GREY, lw=0.9, ls='--', zorder=1)
    ax.text(-0.5, nerp + 0.08, f'NeRP, test: {nerp:.1f}', va='bottom', ha='left', fontsize=6, color=MUTED)
    ax.set_xticks([k + 0.5 for k in range(0, 8, 2)])
    ax.set_xticklabels([f"{'Hash' if e == 'hash' else 'FF'} {'4×32' if s == 's' else '8×256'}" for e, s, a in cells[::2]], fontsize=6.3)
    for k in (1.5, 3.5, 5.5): ax.axvline(k, color='#e6e8eb', lw=0.6, zorder=0)
    ax.set_xlim(-0.6, 7.6); ax.set_ylabel('PSNR (dB), mean'); ax.set_title(f'{v} views', fontsize=8, color=INK)
    ax.grid(axis='y', color='#eef0f2', lw=0.6); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', color=BLUE, label='ReLU'), Line2D([], [], marker='^', ls='', color=ORANGE, label='SIREN (sine)'),
     Line2D([], [], marker='o', ls='', color=MUTED, label='filled = dev (4 patients)'),
     Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=MUTED, label='hollow = test (8 patients)')]
fig.legend(handles=h, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=6.5)
fig.tight_layout()
save(fig, 'fig_factorial')

# ---------------- 2. prior quality ----------------
rows, sp = [], {}
for l in open('reports/2026-11-24_prior_quality_nlst_stats.md'):
    c = [x.strip() for x in l.strip().strip('|').split('|')]
    if len(c) == 5 and c[1] == 'ReNAF 2.0':  # Spearman row (unrounded inputs) -> label text, same as the paper table
        sp[(int(c[0]), '4D-Lung')], sp[(int(c[0]), 'NLST')] = c[3], c[4]
    if len(c) == 10 and c[0] in ('4D-Lung', 'NLST'):
        rows.append(dict(ds=c[0], v=int(c[2]), prior=float(c[3]), nerp=float(c[4]), renaf=float(c[5]), ffrelu=float(c[6])))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, v in zip(axs, (10, 5)):
    for ds, col, mk in (('4D-Lung', BLUE, 'o'), ('NLST', ORANGE, '^')):
        r = [x for x in rows if x['ds'] == ds and x['v'] == v]
        X = [x['prior'] for x in r]; Y = [x['nerp'] - x['renaf'] for x in r]
        rho, p = sp[(v, ds)].split(' (')[0], sp[(v, ds)].split('(')[1].split(',')[0]
        ax.scatter(X, Y, s=18, color=col, marker=mk, alpha=0.85, linewidths=0, label=f'{ds} (n={len(r)}): ρ = {rho}, p = {p}')
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xlabel('Old-scan prior PSNR (dB)'); ax.set_title(f'{v} views', fontsize=8, color=INK)
    ax.grid(color='#eef0f2', lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=6, loc='upper left')
axs[0].set_ylabel(f'PSNR(NeRP) − PSNR({NAME}) (dB)\nabove 0 = NeRP better')
fig.tight_layout()
save(fig, 'fig_prior_quality')

# ---------------- 3. slices ----------------
ld = lambda f: np.clip(pickle.load(open(f, 'rb'))['prior_recon'].astype(np.float32), 0, 1)
ids = json.load(open('D:/ReNAF_data/nlst/selection_seed0.json')); ids = ids.get('selected', ids) if isinstance(ids, dict) else ids
nl = sorted([(psnr_of(f'nlst_N0{int(i)}_FU_renaf_rigu_cw_v10_bm', 'epoch_03000'), f'N0{int(i)}') for i in ids])
nl_case = nl[len(nl) // 2][1]  # upper median (20 cases)
print('NLST median case (ReNAF 2.0 10 v):', nl_case, nl[len(nl) // 2][0])
E3, E1, E5 = 'epoch_03000', 'epoch_01000', 'epoch_00500'
SET = [('NAF', 'naf_v{v}_bm', E3), ('NAF + CAPL (ASD)', 'renaf_asdunit_v{v}_bm', E3), (NAME, 'renaf_rigu_cw_v{v}_bm', E3),
       ('FF+ReLU 8×256', 'fac_gff_relu_b_rigu_v{v}_lr1e-03_e1000', E1), ('FF+SIREN 8×256', None, E1), ('NeRP', 'nerp_rigu_v{v}_e500', E5)]
for ds, pid, tgt, pre in (('4D-Lung', 'P110', 'S306', 'S300'), ('NLST', nl_case, 'FU', 'BL')):
    pref = f'lung4d_{pid}_{tgt}_' if ds == '4D-Lung' else f'nlst_{pid}_{tgt}_'
    gt = pickle.load(open(f'data/4dlung_{pid}_{tgt}_50.pickle', 'rb'))['image'].astype(np.float32)
    body = gaussian_filter(gt, 1) > 0.05
    if ds == 'NLST': body = np.stack([binary_fill_holes(body[:, :, k]) for k in range(body.shape[2])], axis=2)
    disp = (lambda a: a) if ds == '4D-Lung' else (lambda a: a[::-1, :])  # NLST is AP-flipped vs 4D-Lung (display only)
    for v in (10, 5):
        rig = ld(PR + f'{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}.pkl').reshape(gt.shape)
        fb = PR + f'{pid}_{tgt}_prev{pre}_bspline_asdunitregbs_v{v}.pkl'
        bs = ld(fb).reshape(gt.shape) if os.path.exists(fb) else rig
        chg = body & ((np.abs(gt - rig) > 0.05) | (np.abs(gt - bs) > 0.05))
        zs = np.arange(32, 96); k = int(zs[np.argmax(chg[:, :, zs].sum((0, 1)))])
        cols = [('Ground truth', gt), ('Old scan (registered)', rig)]
        for lab, pat, ep in SET:
            if pat is None:
                pat = 'sirenloss_rigu_v{v}_e1000' if ds == '4D-Lung' else 'fac_gff_siren_b_rigu_v{v}_lr1e-04_e1000'
            cols.append((lab, np.load(f'{R}{pref}{pat.format(v=v)}/eval/{ep}/image_pred.npy').astype(np.float32).reshape(gt.shape)))
        fig, axs = plt.subplots(2, len(cols), figsize=(1.2 * len(cols), 2.75))
        for j, (t, x) in enumerate(cols):
            sl = x[:, :, k]
            axs[0, j].imshow(disp(sl), cmap='gray', vmin=0, vmax=0.6)
            axs[0, j].set_title(t + (f'\n{get_psnr_3d(x, gt):.2f} dB' if j else '\n'), fontsize=5.8, color=INK)
            if j:
                im = axs[1, j].imshow(disp(2000 * np.abs(sl - gt[:, :, k])), cmap='Reds', vmin=0, vmax=300)
            else:
                axs[1, j].imshow(disp(gt[:, :, k]), cmap='gray', vmin=0, vmax=0.6)
                axs[1, j].contour(disp(chg[:, :, k].astype(float)), levels=[0.5], colors=ORANGE, linewidths=0.6)
                axs[1, j].set_title('changed region', fontsize=5.5, color=ORANGE)
            for a in axs[:, j]:
                a.set_xticks([]); a.set_yticks([])
                for s_ in a.spines.values(): s_.set_visible(False)
        cb = fig.colorbar(im, ax=axs[1, :].tolist(), fraction=0.012, pad=0.01)
        cb.set_label('|error| (HU)', fontsize=5.5); cb.ax.tick_params(labelsize=5)
        # 2026-12-03: grey header removed (caption carries slice choice, window, PSNR definition)
        save(fig, f'fig_slices_final_{pid}_v{v}')
