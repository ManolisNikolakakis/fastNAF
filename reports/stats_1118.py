"""Statistics for the longitudinal test set (2026-11-18). Read-only: uses finished runs, writes markdown to stdout.
Usage (naf env, repo root): python reports/stats_1118.py > reports/2026-11-18_stats.md

Unit of analysis = patient (n = 8 test patients). For 3-seed methods the per-patient value is the mean over seeds
42/43/44; single-run methods (rho, NeRP, NeRP-ASD, SIREN no prior, PICCS, R2-GS) use their one run.
Per method: mean, SD over patients, 95% bootstrap CI of the mean (10k resamples of patients, seed 0).
Paired vs ReNAF 2.0: mean difference (method - ReNAF 2.0), bootstrap CI, wins (ReNAF 2.0 better) / 8, Wilcoxon signed-rank
two-sided exact p, Holm-adjusted within each table. With n = 8 the smallest possible two-sided p is 2/256 = 0.0078.
Lesions: per-patient CR/GR from reports/2026-11-18_lesions_testset.md (made by reports/ablation_lesion_noise.py)."""
import os, sys, pickle
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, '.')
from src.utils.util import get_psnr_3d, get_ssim_3d

R = 'D:/ReNAF_runs/'
PAT = [('P107', 'S304'), ('P108', 'S305'), ('P109', 'S305'), ('P110', 'S306'), ('P111', 'S304'), ('P112', 'S306'),
       ('P116', 'S303'), ('P117', 'S308')]
RNG = np.random.default_rng(0)
# label, run-name pattern ({p}_{t}, {v}), final epoch dir, seed suffixes
NEURAL = [('NAF', '{pt}_naf_v{v}', 'epoch_03000', ['', '_s43', '_s44']),
          ('rho-NAF (old scan)', '{pt}_rho_rigu_v{v}', 'epoch_03000', ['']),
          ('Warm-start, hash (old scan)', '{pt}_warm_rigu_v{v}', 'epoch_03000', ['', '_s43', '_s44']),
          ('ReNAF-ASD', '{pt}_renaf_asdunit_v{v}', 'epoch_03000', ['', '_s43', '_s44']),
          ('ReNAF, no weight (old scan)', '{pt}_renaf_rigu_v{v}', 'epoch_03000', ['', '_s43', '_s44']),
          ('SIREN, no prior', '{pt}_sirennp_v{v}_e1000', 'epoch_01000', ['']),
          ('NeRP-ASD (SIREN)', '{pt}_nerpasd_v{v}_e500', 'epoch_00500', ['']),
          ('NeRP (SIREN, old scan)', '{pt}_nerp_rigu_v{v}_e500', 'epoch_00500', ['']),
          ('ReNAF 2.0', '{pt}_renaf_rigu_cw_v{v}', 'epoch_03000', ['', '_s43', '_s44'])]
REF = 'ReNAF 2.0'


def stat(run, ep, key):
    f = f'{R}lung4d_{run}/eval/{ep}/stats.txt'
    for l in open(f):
        if l.startswith(key + ':'):
            return float(l.split()[1])
    raise KeyError(f)


def boot_ci(x):
    x = np.asarray(x, float)
    m = x[RNG.integers(0, len(x), (10000, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def wil(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, alternative='two-sided', method='exact' if len(set(np.abs(d))) == len(d) else 'auto').pvalue)


def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (len(ps) - k) * ps[i])); out[i] = run
    return out


def vol_metrics(x, gt):
    return get_psnr_3d(x, gt), get_ssim_3d(x, gt)


def table(vals, ref, better_high=True, fmt='.2f'):
    """vals: {label: array(8)}; prints mean/SD/CI and paired stats vs ref."""
    labs = [l for l in vals if l != ref]
    ps = [wil(vals[l] - vals[ref]) for l in labs]
    ph = holm(np.array(ps)) if ps else []
    print(f'| method | mean | SD | 95% CI | diff vs {ref} [95% CI] | {ref} better | Wilcoxon p | Holm p |')
    print('|---|---|---|---|---|---|---|---|')
    for l in list(vals):
        x = vals[l]; lo, hi = boot_ci(x)
        row = f'| {l} | {x.mean():{fmt}} | {x.std(ddof=1):{fmt}} | [{lo:{fmt}}, {hi:{fmt}}] |'
        if l == ref:
            print(row + ' - | - | - | - |'); continue
        d = x - vals[ref]; dlo, dhi = boot_ci(d); i = labs.index(l)
        wins = int(((vals[ref] > x) if better_high else (vals[ref] < x)).sum())
        print(row + f' {d.mean():+{fmt}} [{dlo:+{fmt}}, {dhi:+{fmt}}] | {wins}/8 | {ps[i]:.4f} | {ph[i]:.4f} |')
    print()


print(__doc__.replace('\n', '\n> ').join(['> ', '']) if False else '# Test-set statistics (2026-11-18)\n')
print('Unit = patient (n = 8). 3-seed methods: per-patient mean over seeds 42/43/44. Diff = method - reference '
      '(negative PSNR diff = reference better). Wilcoxon signed-rank two-sided; with n = 8 the smallest possible p is '
      '0.0078. Holm adjustment within each table.\n')
for V in (10, 5):
    gts = {pt: pickle.load(open(f'data/4dlung_{pt[0]}_{pt[1]}_50.pickle', 'rb'))['image'].astype(np.float32) for pt in PAT}
    res = {'PSNR': {}, 'SSIM': {}}
    for lab, pat, ep, seeds in NEURAL:
        for key, k in (('psnr_3d', 'PSNR'), ('ssim_3d', 'SSIM')):
            res[k][lab] = np.array([np.mean([stat(pat.format(pt=f'{p}_{t}', v=V) + s, ep, key) for s in seeds]) for p, t in PAT])
    extra = {'PICCS (old scan)': lambda p, t: np.clip(pickle.load(open(f'{R}piccs/test_{p}_{t}_v{V}_r0.8.pkl', 'rb'))['prior_recon'], 0, 1),
             'R2-GS (FDK init)': lambda p, t: np.load(f'{R}r2gs/r2gs_4dlung_{p}_{t}_{V}v/point_cloud/iteration_30000/vol_pred.npy'),
             'R2-GS (old-scan init)': lambda p, t: np.load(f'{R}r2gs/r2gs_4dlung_{p}_{t}_{V}v_oldscan/point_cloud/iteration_30000/vol_pred.npy')}
    for lab, ld in extra.items():
        m = np.array([vol_metrics(ld(p, t).astype(np.float32).reshape(gts[(p, t)].shape), gts[(p, t)]) for p, t in PAT])
        res['PSNR'][lab], res['SSIM'][lab] = m[:, 0], m[:, 1]
    order = [l for l, *_ in NEURAL[:-1]] + list(extra) + [REF]
    for k, f in (('PSNR', '.2f'), ('SSIM', '.3f')):
        print(f'## {V} views, whole-volume {k}\n')
        table({l: res[k][l] for l in order}, REF, fmt=f)

# ---- lesions ----
rows = {}
for l in open('reports/2026-11-18_lesions_testset.md'):
    c = [x.strip() for x in l.split('|')]
    if len(c) > 10 and c[4] in ('insert CR', 'remove GR') and c[1].startswith('P'):
        rows[(c[4], int(c[2]), c[3], c[1])] = [float(x) for x in c[5:10]]  # old, ASD, ReNAF 2.0, no weight, NeRP
print('## Lesions (per patient, n = 8 per cell)\n')
print('CR: higher = better (new lesion visible); GR: lower = better (no ghost). Diff = ReNAF 2.0 - other. p = Wilcoxon '
      'two-sided, Holm over the 24 tests of this table.\n')
cells, ps = [], []
for arm in ('insert CR', 'remove GR'):
    for V in (10, 5):
        for size in ('6 mm', '10 mm', '20 mm'):
            a = np.array([rows[(arm, V, size, p)] for p, _ in PAT])
            for j, other in ((4, 'NeRP'), (3, 'no weight')):
                d = a[:, 2] - a[:, j]; lo, hi = boot_ci(d)
                better = int(((d > 0) if arm == 'insert CR' else (d < 0)).sum())
                cells.append((arm, V, size, other, a[:, 2].mean(), a[:, j].mean(), d.mean(), lo, hi, better)); ps.append(wil(d))
ph = holm(np.array(ps))
print('| arm | views | lesion | vs | ReNAF 2.0 | other | diff [95% CI] | ReNAF 2.0 better | p | Holm p |')
print('|---|---|---|---|---|---|---|---|---|---|')
for (arm, V, size, other, m1, m2, d, lo, hi, b), p, q in zip(cells, ps, ph):
    print(f'| {arm} | {V} | {size} | {other} | {m1:.2f} | {m2:.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {b}/8 | {p:.4f} | {q:.4f} |')
