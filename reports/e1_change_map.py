"""E1 (2026-11-12): can a measurement-driven change map find where the registered old-scan prior is wrong?

For each patient / view count:  residual = p_measured - A(prior)  (same sparse views, geometry and unit scaling as
ct_reconstruct.py --unit_scale), c(x) = |recon(residual)| smoothed, with recon = FDK or CGLS. Baseline map:
|prior - ASD recon of the same views| (image domain). Scored inside the body against the true "prior is wrong" mask
|GT - prior| > 0.05 (100 HU) with ROC-AUC (GT used only for scoring and for the orientation sanity check).
Usage (tigre env, repo root): python reports/e1_change_map.py
"""
import copy, pickle, sys, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata
import tigre, tigre.algorithms as algs

sys.path.insert(0, 'src/utils')
import ct_reconstruct as ctr
ctr.UNIT_SCALE = True

P = 'src/utils/4dlungpriors/'
PAT = [('P114', 'S304'), ('P119', 'S307'), ('P115', 'S305'), ('P113', 'S304')]


def to_tigre(v):  # inverse of ct_reconstruct.save_results (NAF orientation -> TIGRE orientation)
    v = np.flip(np.flip(v, 0), 2)
    return np.ascontiguousarray(np.rot90(v, k=-1, axes=(0, 2))).astype(np.float32)


def to_naf(v):  # same as ct_reconstruct.save_results
    return np.flip(np.flip(np.rot90(v, k=1, axes=(0, 2)), 2), 0)


def auc(score, label):
    r = rankdata(score)
    n1 = float(label.sum()); n0 = label.size - n1
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(f):
    return pickle.load(open(f, 'rb'))['prior_recon'].astype(np.float32)


print('| patient | views | wrong % of body | AUC FDK-residual | AUC CGLS-residual | AUC abs(prior-ASD) |')
print('|---|---|---|---|---|---|')
for pid, tgt in PAT:
    pk = f'data/4dlung_{pid}_{tgt}_50.pickle'
    proj_all, geo, ang_all = ctr.load_data(pk, 'pickle')
    gt = pickle.load(open(pk, 'rb'))['image'].astype(np.float32)
    body = gaussian_filter(gt, 1) > 0.05
    # orientation / scale sanity check on all 50 views (GT only used here)
    sim = tigre.Ax(to_tigre(gt), copy.deepcopy(geo), ang_all)
    rel = np.abs(sim - proj_all).mean() / np.abs(proj_all).mean()
    print(f'<!-- {pid}: |A(GT) - p| / |p| = {rel:.4f} -->', flush=True)
    for v in (10, 5):
        proj, ang = ctr.apply_subset(proj_all, ang_all, 2 * v)
        prior = np.clip(load(P + f'{pid}_{tgt}_prevS300_rigid_asdreg_v{v}.pkl'), 0, 1)
        asd = np.clip(load(P + f'{pid}_{tgt}_asd_v{v}_unit.pkl'), 0, 1)
        res = (proj - tigre.Ax(to_tigre(prior), copy.deepcopy(geo), ang)).astype(np.float32)
        maps = {'fdk': to_naf(algs.fdk(res, copy.deepcopy(geo), ang)),
                'cgls': to_naf(algs.cgls(res, copy.deepcopy(geo), ang, niter=10)),
                'img': asd - prior}
        wrong = (np.abs(gt - prior) > 0.05)[body]
        a = {k: auc(gaussian_filter(np.abs(m), 1.5)[body], wrong) for k, m in maps.items()}
        print(f"| {pid} | {v} | {wrong.mean():.1%} | {a['fdk']:.3f} | {a['cgls']:.3f} | {a['img']:.3f} |", flush=True)
        np.save(f'D:/ReNAF_runs/e1/{pid}_{tgt}_v{v}_cmap_cgls.npy', maps['cgls'].astype(np.float32))
