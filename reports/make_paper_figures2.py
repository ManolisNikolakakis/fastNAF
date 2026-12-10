"""2026-12-02 compact paper figures -> results/ (gitignored). Seed 42, final epochs, same loaders/metrics as the tables.
  fig_table3_P110_v10   all methods of the regions table (Table 3), 4D-Lung test P110, 10 views: slice + |error|;
                        labels = this patient's body PSNR in changed / unchanged regions (same masks as regions_final.py).
  fig_lesion_noise      (a) lesion insertion/removal close-ups, all methods of the lesion table (Table 4), P107, 10 views,
                        6/10/20 mm; labels = CR / GR (same code as lesion_4dlung_gff.py).
                        (b) Poisson noise I0 = 1e4 vs clean, methods of the noise table (Table 5), P110, 10 views;
                        labels = whole-volume PSNR.
  fig_nlst_N0261        NLST methods of Table 2, case N0261 (median NAF + CAPL + CW PSNR at 10 views, rule fixed 11-28), 10 + 5 views,
                        slice + |error|; labels = whole-volume PSNR.
Cases: P110 (typical NeRP lead, chosen 11-18), P107 (first test patient, lesion figure since 11-18), N0261 (median rule).
Usage (naf env, repo root): python reports/make_paper_figures2.py"""
import json, os, pickle, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.ndimage import gaussian_filter, binary_fill_holes
sys.path.insert(0, '.'); sys.path.insert(0, 'dataGenerator')
from src.utils.util import get_psnr_3d
from ablation_4dlung import soft_mask

R, P, OUT = 'D:/ReNAF_runs/', 'src/utils/4dlungpriors/', 'results/'
ORANGE, INK, MUTED = '#eb6834', '#1f2328', '#59636e'
plt.rcParams.update({'font.size': 6, 'font.family': 'DejaVu Sans', 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
E3, E1, E5 = 'epoch_03000', 'epoch_01000', 'epoch_00500'
VMAX, EMAX = 0.6, 300  # display window [0, 0.6] = -1000..200 HU; |error| 0..300 HU


def save(fig, name):
    fig.savefig(OUT + name + '.png'); fig.savefig(OUT + name + '.pdf'); plt.close(fig); print('saved', name)


prior = lambda f: np.clip(pickle.load(open(P + f, 'rb'))['prior_recon'].astype(np.float32), 0, 1)
gt_of = lambda c: pickle.load(open(f'data/4dlung_{c}_50.pickle', 'rb'))['image'].astype(np.float32)
pred = lambda run, ep: np.load(f'{R}{run}/eval/{ep}/image_pred.npy').astype(np.float32)


def body_mask(gt, nlst=False):
    b = gaussian_filter(gt, 1) > 0.05
    return np.stack([binary_fill_holes(b[:, :, k]) for k in range(b.shape[2])], axis=2) if nlst else b


def change_mask(gt, body, rig, bs):  # as regions_final.py
    return body & ((np.abs(gt - rig) > 0.05) | (np.abs(gt - bs) > 0.05))


def slice_of(chg):  # as make_paper_figures.py: axial slice with most changed voxels in 32..95
    zs = np.arange(32, 96); return int(zs[np.argmax(chg[:, :, zs].sum((0, 1)))])


def crop_of(m, pad=3):
    r, c = np.where(m)
    return slice(max(r.min() - pad, 0), r.max() + pad + 1), slice(max(c.min() - pad, 0), c.max() + pad + 1)


def off(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)


def recon_error_grid(cols, gt, k, chg, cr, disp, ncol, title_fn, sup, name, row_labels=None, blocks=None):
    """cols: list of (label, volume or None for GT); blocks: list of column lists for multi-block layouts (rows of ncol)."""
    blocks = blocks or [cols[i:i + ncol] for i in range(0, len(cols), ncol)]
    nb = len(blocks)
    h, w = gt[cr[0], cr[1], k].shape
    W = 6.6; pw = W / ncol; ph = pw * h / w; tt = 0.24  # panel width/height, title height (inches)
    H = nb * (2 * ph + tt) + 0.04  # 2026-12-03: header removed (was 0.18 top margin)
    fig = plt.figure(figsize=(W + 0.45, H))
    axs = np.empty((2 * nb, ncol), dtype=object)
    for b in range(nb):
        top = 1 - (0.04 + b * (2 * ph + tt) + tt) / H
        for r in range(2):
            for j in range(ncol):
                axs[2 * b + r, j] = fig.add_axes([j * pw / (W + 0.45), top - (r + 1) * ph / H, pw * 0.97 / (W + 0.45), ph * 0.97 / H])
    im = None
    for b, blk in enumerate(blocks):
        for j in range(ncol):
            a, e = axs[2 * b, j], axs[2 * b + 1, j]
            off(a); off(e)
            if j >= len(blk): a.set_visible(False); e.set_visible(False); continue
            lab, x = blk[j]
            g = gt[cr[0], cr[1], k]
            if x is None:
                a.imshow(disp(g), cmap='gray', vmin=0, vmax=VMAX, interpolation='nearest')
                a.set_title(lab, fontsize=5.6, color=INK, pad=2)
                e.imshow(disp(g), cmap='gray', vmin=0, vmax=VMAX, interpolation='nearest')
                e.contour(disp(chg[cr[0], cr[1], k].astype(float)), levels=[0.5], colors=ORANGE, linewidths=0.5)
                e.text(0.03, 0.97, 'changed\nregion', transform=e.transAxes, fontsize=5.0, color=ORANGE, va='top',
                       bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.8))
                continue
            s = x[cr[0], cr[1], k]
            a.imshow(disp(s), cmap='gray', vmin=0, vmax=VMAX, interpolation='nearest')
            a.set_title(title_fn(lab, x), fontsize=5.3, color=INK, pad=2, linespacing=1.15)
            im = e.imshow(disp(2000 * np.abs(s - g)), cmap='Reds', vmin=0, vmax=EMAX, interpolation='nearest')
        if row_labels:
            axs[2 * b, 0].set_ylabel(row_labels[b][0], fontsize=6); axs[2 * b + 1, 0].set_ylabel(row_labels[b][1], fontsize=6)
            axs[2 * b, 0].yaxis.set_visible(True); axs[2 * b + 1, 0].yaxis.set_visible(True)
    cax = fig.add_axes([(W + 0.08) / (W + 0.45), 0.08, 0.06 / (W + 0.45), 0.8])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('|error| (HU)', fontsize=5.5); cb.ax.tick_params(labelsize=5)
    # 2026-12-03: grey header (`sup`) no longer drawn; the paper caption carries it
    save(fig, name)


# ---------------- 1. Table 3 methods, P110, 10 views ----------------
pid, tgt, pre, v = 'P110', 'S306', 'S300', 10
gt = gt_of(f'{pid}_{tgt}'); body = body_mask(gt)
rig = prior(f'{pid}_{tgt}_prev{pre}_rigid_asdunitreg_v{v}.pkl').reshape(gt.shape)
bs = prior(f'{pid}_{tgt}_prev{pre}_bspline_asdunitregbs_v{v}.pkl').reshape(gt.shape)
chg = change_mask(gt, body, rig, bs); unc = body & ~chg
k110 = slice_of(chg); cr110 = crop_of(body[:, :, k110])
pre4 = f'lung4d_{pid}_{tgt}_'
# 2026-12-03: old-scan / ASD-POCS reference panels dropped (rows removed from Table 3); 12 panels -> 2 rows of 6
T3 = [('Ground truth', None),
      ('NAF', pred(pre4 + 'naf_v10_bm', E3)), ('NAF + CAPL (ASD)', pred(pre4 + 'renaf_asdunit_v10_bm', E3)),
      ('NeRP (ASD)', pred(pre4 + 'nerpasd_v10_e500', E5)), ('ρ-NAF', pred(pre4 + 'rho_rigu_v10', E3)),
      ('NAF + pre-fit', pred(pre4 + 'warm_rigu_v10_bm', E3)), ('NAF + CAPL', pred(pre4 + 'renaf_rigu_v10_bm', E3)),
      ('NAF + CAPL + CW', pred(pre4 + 'renaf_rigu_cw_v10_bm', E3)),
      ('Hash+ReLU 8×256', pred(pre4 + 'fac_hash_relu_b_rigu_v10_lr1e-03_e1000', E1)),
      ('FF+ReLU 8×256', pred(pre4 + 'fac_gff_relu_b_rigu_v10_lr1e-03_e1000', E1)),
      ('FF+SIREN 8×256', pred(pre4 + 'sirenloss_rigu_v10_e1000', E1)), ('NeRP', pred(pre4 + 'nerp_rigu_v10_e500', E5))]
T3 = [(l, None if x is None else x.reshape(gt.shape)) for l, x in T3]
bpsnr = lambda x, m: 10 * np.log10(1.0 / np.mean((x[m] - gt[m]) ** 2))
recon_error_grid(T3, gt, k110, chg, cr110, lambda a: a, 6,
                 lambda l, x: f'{l}\n{bpsnr(x, chg):.1f} | {bpsnr(x, unc):.1f} dB',
                 f'4D-Lung, 10 views, axial slice {k110}; labels: body PSNR changed | unchanged region',
                 f'fig_table3_{pid}_v{v}')
print('P110 changed fraction', chg.sum() / body.sum())

# ---------------- 2. lesions (a) + noise (b) ----------------
lp, lt, ls_ = 'P107', 'S304', 'S302'
L = json.load(open(f'data/lesions_{lp}_{lt}.json'))
gt0 = gt_of(f'{lp}_{lt}'); gtl = gt_of(f'{lp}_{lt}les')
ldp = lambda run, ep: pred(run, ep).reshape(gt0.shape)
pl = f'lung4d_{lp}_{lt}'
NETS = [('NAF + CAPL', 'renaf_rigu_v10_bm', E3), ('NAF + CAPL + CW', 'renaf_rigu_cw_v10_bm', E3),
        ('NAF + pre-fit', 'warm_rigu_v10_bm', E3),  # 2026-12-08: pre-fit lesion runs (runs_1207_les_noise_bm.py)
        ('FF+ReLU 8×256', 'fac_gff_relu_b_rigu_v10_lr1e-03_e1000', E1),
        ('FF+SIREN 8×256', 'fac_gff_siren_b_rigu_v10_lr1e-04_e1000', E1), ('NeRP', 'nerp_rigu_v10_e500', E5)]
old_rm = prior(f'{lp}_{lt}_prev{ls_}_rigid_asdunitreg_v10_lesrm.pkl').reshape(gt0.shape)
LV = {'les': [('Target (truth)', gtl), ('Old scan', prior(f'{lp}_{lt}les_prev{ls_}_rigid_asdunitreg_v10.pkl').reshape(gt0.shape)),
              ('ASD-POCS', prior(f'{lp}_{lt}les_asd_v10_unit.pkl').reshape(gt0.shape))]
             + [(n, ldp(f'{pl}les_{r}', e)) for n, r, e in NETS],
      'lesrm': [('Target (truth)', gt0), ('Old scan', old_rm), ('ASD-POCS', prior(f'{lp}_{lt}_asd_v10_unit.pkl').reshape(gt0.shape))]
               + [(n, ldp(f'{pl}lesrm_{r}', e)) for n, r, e in NETS]}
REF = {'les': gtl, 'lesrm': old_rm}
vox = L['side_mm'] / 128.0


def regions(les):  # identical to lesion_4dlung_gff.py / make_lesion_figure.py
    core = soft_mask(gt0.shape, L['side_mm'], [les]) > 0.5
    big = soft_mask(gt0.shape, L['side_mm'], [dict(les, radius_mm=les['radius_mm'] + 3 * vox)]) > 0.5
    near = soft_mask(gt0.shape, L['side_mm'], [dict(les, radius_mm=les['radius_mm'] + 1 * vox)]) > 0.5
    return core, big & ~near


# 2026-12-03: footnote markers (* and dagger) removed from labels; pre-fit / CAPL in Fig. 2 use the _bm reruns.
# noise volumes (P110, 10 views). 2026-12-08: hash runs = box-mask reruns (_bm) + NAF + pre-fit, as in the updated noise table
NZ = [('NAF', 'naf_v10_bm', E3), ('NAF + CAPL (ASD)', 'renaf_asdunit_v10_bm', E3), ('NAF + pre-fit', 'warm_rigu_v10_bm', E3),
      ('NAF + CAPL + CW', 'renaf_rigu_cw_v10_bm', E3),
      ('NeRP', 'nerp_rigu_v10_e500', E5)]
# 2026-12-03: method name once above each clean/noisy pair; panel title = PSNR only; outline green = clean, red = noisy
GREEN, RED = '#2e9d4f', '#d62f2f'
nz = [('Ground truth', None, None)]
for n, r, e in NZ:
    nz += [(n, pred(pre4 + r, e).reshape(gt.shape), GREEN), (n, pred(f'lung4d_{pid}_{tgt}n1e4_{r}', e).reshape(gt.shape), RED)]

lesions = sorted(L['lesions'], key=lambda x: x['radius_mm'])  # 6, 10, 20 mm
rows = [(kind, les) for kind in ('les', 'lesrm') for les in lesions]
HW = {3.0: 8, 5.0: 10, 10.0: 14}  # crop half-width (voxels) per lesion radius (mm)
ncl, ncn = 3 + len(NETS), 1 + 2 * len(NZ)  # 2026-12-08: was 8, 9 (fixed counts)
h110, w110 = gt[cr110[0], cr110[1], k110].shape
LM, W = 0.32, 6.6  # left margin for row labels, panel area width (inches)
lsz, npw = W / ncl, W / ncn; nph = npw * h110 / w110
y_hdr, gap, ggap = 0.04 + 0.26, 0.025, 0.09  # 2026-12-03: header line removed (was 0.20 + 0.26)  # (a) title + column headers; gap between rows / between new and removed
y_b = y_hdr + len(rows) * (lsz + gap) + ggap + 0.10  # start of (b)
HT = y_b + 0.40 + nph + 0.02
WT = LM + W
fig = plt.figure(figsize=(WT, HT))
ax_at = lambda x, y, w, h: fig.add_axes([x / WT, 1 - (y + h) / HT, w / WT, h / HT])  # inches from top-left
for i, (kind, les) in enumerate(rows):
    x0, y0, z0 = les['center_vox128']; h = HW[les['radius_mm']]
    core, shell = regions(les)
    c_ref = REF[kind][core].mean() - REF[kind][shell].mean()
    yi = y_hdr + i * (lsz + gap) + (ggap if kind == 'lesrm' else 0)
    for j, (name, vol) in enumerate(LV[kind]):
        a = ax_at(LM + j * lsz, yi, lsz * 0.97, lsz * 0.97); off(a)
        a.imshow(vol[max(0, x0 - h):x0 + h, max(0, y0 - h):y0 + h, z0], cmap='gray', vmin=0, vmax=VMAX, interpolation='nearest')
        a.add_patch(Circle((min(y0, h) - 0.5, min(x0, h) - 0.5), les['radius_mm'] / vox + 2.5, fill=False, ec=ORANGE,
                           lw=0.5, ls=(0, (2, 2))))
        if i == 0: a.set_title(name.replace(' 8×256', '\n8×256').replace(', no', ',\nno'), fontsize=5.4, color=INK, pad=2,
                               linespacing=1.1)
        if 'truth' not in name:
            sc = (vol[core].mean() - vol[shell].mean()) / c_ref
            a.text(0.04, 0.04, ('CR ' if kind == 'les' else 'GR ') + f'{sc:.2f}', transform=a.transAxes, fontsize=5.2,
                   color='white', va='bottom', ha='left', bbox=dict(boxstyle='square,pad=0.15', fc='black', ec='none', alpha=0.6))
        if j == 0:
            a.set_ylabel(('new' if kind == 'les' else 'removed') + f"\n{2 * les['radius_mm']:.0f} mm", fontsize=5.8)
fig.text(0.0, 1.0, '(a)', fontsize=8, fontweight='bold', va='top')
# 2026-12-03: grey header sentences for (a) and (b) removed (caption carries them)
fig.text(0.0, 1 - y_b / HT, '(b)', fontsize=8, fontweight='bold', va='top')
yb = y_b + 0.40
for j, (lab, x, col) in enumerate(nz):
    a = ax_at(LM + j * npw, yb, npw * 0.97, nph * 0.97); off(a)
    a.imshow((gt if x is None else x)[cr110[0], cr110[1], k110], cmap='gray', vmin=0, vmax=VMAX, interpolation='nearest')
    if x is None:
        a.set_title(lab, fontsize=5.3, color=INK, pad=2)
        continue
    a.set_title(f'{get_psnr_3d(x, gt):.2f} dB', fontsize=5.3, color=INK, pad=2)
    for sp in a.spines.values(): sp.set_visible(True); sp.set_color(col); sp.set_linewidth(1.3)
    if col == GREEN:  # method name centred over the clean/noisy pair
        fig.text((LM + (j + 1) * npw - 0.015 * npw) / WT, 1 - (yb - 0.17) / HT, lab, fontsize=5.6, color=INK, ha='center', va='bottom')
save(fig, 'fig_lesion_noise')

# ---------------- 3. NLST, N0261, 10 + 5 views ----------------
nid = 'N0261'
gtn = gt_of(f'{nid}_FU'); bn = body_mask(gtn, nlst=True)
rn = {v: prior(f'{nid}_FU_prevBL_rigid_asdunitreg_v{v}.pkl').reshape(gtn.shape) for v in (10, 5)}
bsn = prior(f'{nid}_FU_prevBL_bspline_asdunitregbs_v10.pkl').reshape(gtn.shape)
chn = change_mask(gtn, bn, rn[10], bsn)
kn = slice_of(chn); crn = crop_of(bn[:, :, kn])
MNL = [('NAF', 'naf_v{v}_bm', E3), ('NAF + CAPL (ASD)', 'renaf_asdunit_v{v}_bm', E3), ('NAF + CAPL + CW', 'renaf_rigu_cw_v{v}_bm', E3),
       ('FF+ReLU 8×256', 'fac_gff_relu_b_rigu_v{v}_lr1e-03_e1000', E1),
       ('FF+SIREN 8×256', 'fac_gff_siren_b_rigu_v{v}_lr1e-04_e1000', E1), ('NeRP', 'nerp_rigu_v{v}_e500', E5)]
blocks = []
for v in (10, 5):
    blocks.append([('Ground truth', None), ('Old scan (rigid)', rn[v])]
                  + [(n, pred(f'nlst_{nid}_FU_' + r.format(v=v), e).reshape(gtn.shape)) for n, r, e in MNL])
recon_error_grid(None, gtn, kn, chn, crn, lambda a: a[::-1, :], 8, lambda l, x: f'{l}\n{get_psnr_3d(x, gtn):.2f} dB',
                 f'NLST, axial slice {kn}; PSNR = whole volume; '
                 'changed region from the 10-view registrations', f'fig_nlst_{nid}',
                 row_labels=[('10 views', '|error|'), ('5 views', '|error|')], blocks=blocks)
