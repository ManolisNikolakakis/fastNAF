"""Ablation data for ReNAF 2.0 on 4D-Lung (2026-11-15): synthetic lesions and Poisson noise.
New file; existing pickles/priors are only read, never modified. Run in the `tigre` env from the repo root.

  place  : choose 3 lesion sites per patient (6/10/20 mm spheres) inside lung tissue that is unchanged between
           the old scan and the target (|G1(GT) - G1(rigid prior)| < 0.05 everywhere inside the sphere + 2 voxels).
           Placement uses the GT (experiment design only; the method never sees it). -> data/lesions_<p>_<t>.json
  insert : lesion INSERTED into the target (new lesion, absent from the old scan). The 128^3 GT and a 256^3 volume
           re-resampled from DICOM (same cube as longitudinal_4dlung.py) get the lesions; train/val projections are
           re-simulated from 256^3 (same as the original data). -> data/4dlung_<p>_<t>les_50.pickle
  remove : lesion put into the registered OLD-SCAN priors (v10 and v5); target unchanged (lesion "resolved").
           Simplification: registration is not re-run (lesion assumed not to affect it).
           -> src/utils/4dlungpriors/<p>_<t>_prev<S>_rigid_asdunitreg_v<V>_lesrm.pkl
  noise  : Poisson noise on the train projections, TIGRE CTnoise.add(Poisson=I0, Gaussian=[0, 10]) and negatives
           clipped to 0, exactly as dataGenerator/generateData.py; val projections stay clean (not used for metrics).
           -> data/4dlung_<p>_<t>n<I0 tag>_50.pickle
  weights: change-weight map with the frozen rule of reports/make_change_weights.py (same formula, copied here so it
           can take arbitrary prior / ASD paths): <prior>_wp5090.npy
Lesion intensity: 40 HU soft tissue -> (40 + 1000) / 2000 = 0.52; soft edge 1 voxel (128 grid) wide.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, maximum_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

P = 'src/utils/4dlungpriors/'
RADII_MM = (3.0, 5.0, 10.0)  # diameters 6, 10, 20 mm
LESION_VAL = (40.0 + 1000.0) / 2000.0


def ld(path):
    return pickle.load(open(path, 'rb'))


def unit(path):
    return np.clip(ld(path)['prior_recon'].astype(np.float32), 0, 1)


def ball(r):
    g = np.arange(-r, r + 1)
    return (g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2) <= r * r


def soft_mask(shape, side_mm, lesions):
    """Fraction of each voxel (grid `shape` over the cube) covered by the lesions; centres in 128-grid voxel units."""
    n = shape[0]
    sp = side_mm / n
    edge = side_mm / 128.0  # 1 voxel of the 128 grid, same in mm on both grids
    c = (np.arange(n) + 0.5) * sp  # voxel centres in mm from the cube corner
    m = np.zeros(shape, np.float32)
    for les in lesions:
        cz = [(x + 0.5) * side_mm / 128.0 for x in les['center_vox128']]
        dist = np.sqrt((c[:, None, None] - cz[0]) ** 2 + (c[None, :, None] - cz[1]) ** 2 + (c[None, None, :] - cz[2]) ** 2)
        m = np.maximum(m, np.clip((les['radius_mm'] - dist) / edge + 0.5, 0, 1))
    return m


def add_lesions(vol, side_mm, lesions):
    m = soft_mask(vol.shape, side_mm, lesions)
    return ((1 - m) * vol + m * LESION_VAL).astype(np.float32)


def place(a):
    d = ld(f'data/4dlung_{a.p}_{a.t}_50.pickle')
    gt = d['image'].astype(np.float32)
    prior = unit(f'{P}{a.p}_{a.t}_prev{a.s}_rigid_asdunitreg_v10.pkl')
    side = d['cube']['side_mm']
    sm = gaussian_filter(gt, 1)
    body = sm > 0.05
    if a.fill_body:  # opt-in (2026-11-18, NLST: lungs ~-910 HU = 0.045 fall below 0.05): fill the body per axial slice
        from scipy.ndimage import binary_fill_holes
        body = np.stack([binary_fill_holes(body[:, :, k]) for k in range(body.shape[2])], axis=2)
    lung = body & (sm < 0.25)
    changed = np.abs(sm - gaussian_filter(prior, 1)) > 0.05
    rng = np.random.default_rng(a.seed)
    lesions, taken = [], np.zeros_like(lung)
    for r_mm in sorted(RADII_MM, reverse=True):  # biggest first (hardest to fit)
        rv = int(np.ceil(r_mm / (side / 128.0))) + 2
        ok = binary_erosion(lung, ball(rv)) & ~maximum_filter(changed, footprint=ball(rv)) & ~taken
        cand = np.argwhere(ok)
        if len(cand) == 0:
            sys.exit(f'{a.p}: no unchanged lung site for r = {r_mm} mm')
        c = cand[rng.integers(len(cand))]
        lesions.append({'radius_mm': r_mm, 'center_vox128': [int(x) for x in c]})
        sl = tuple(slice(max(0, x - 3 * rv), x + 3 * rv + 1) for x in c)
        taken[sl] = True  # keep lesions apart
        print(f'{a.p}: r {r_mm} mm at {c.tolist()} ({len(cand)} candidate voxels)')
    json.dump({'patient': a.p, 'target': a.t, 'prior': a.s, 'seed': a.seed, 'value': LESION_VAL, 'side_mm': side,
               'lesions': lesions}, open(f'data/lesions_{a.p}_{a.t}.json', 'w'), indent=1)


def hires_from_dicom(d):
    """256^3 version of the target, identical to longitudinal_4dlung.make_target()."""
    import longitudinal_4dlung as L
    side, o, sp = d['cube']['side_mm'], d['cube']['origin'], d['cube']['spacing'][0]
    center = [x - sp / 2 + side / 2 for x in o]
    img, _ = L.strip_couch(L.read_series(d['cube']['dicom']))
    ref128, ref256 = L.cube_ref(center, side, 128), L.cube_ref(center, side, 256)
    gt128 = L.to_naf(L.resample(img, ref128))
    assert np.abs(gt128 - d['image']).max() < 1e-5, 'cube reconstruction from DICOM does not match the pickle'
    return L.to_naf(L.resample(img, ref256))


def insert(a):
    import longitudinal_4dlung as L
    src = f'data/4dlung_{a.p}_{a.t}_50.pickle'
    d = ld(src)
    les = json.load(open(f'data/lesions_{a.p}_{a.t}.json'))
    hi = hires_from_dicom(d)
    p0 = L.project(hi, d['train']['angles'])
    err = np.abs(p0 - d['train']['projections']).max() / d['train']['projections'].max()
    print(f'reprojection of the unmodified 256^3 volume vs pickle: max rel. diff {err:.2e}')
    assert err < 1e-3
    side = les['side_mm']
    d['image'] = add_lesions(d['image'], side, les['lesions'])
    hi = add_lesions(hi, side, les['lesions'])
    for k in ('train', 'val'):
        d[k]['projections'] = L.project(hi, d[k]['angles']).astype(np.float32)
    d['ablation'] = {'kind': 'lesion_insert', 'source': src, **les}
    out = f'data/4dlung_{a.p}_{a.t}les_50.pickle'
    pickle.dump(d, open(out, 'wb'))
    print('saved', out)


def remove(a):
    les = json.load(open(f'data/lesions_{a.p}_{a.t}.json'))
    for v in (10, 5):
        src = f'{P}{a.p}_{a.t}_prev{a.s}_rigid_asdunitreg_v{v}.pkl'
        r = ld(src)
        r['prior_recon'] = add_lesions(np.clip(r['prior_recon'].astype(np.float32), 0, 1), les['side_mm'], les['lesions'])
        r['ablation'] = {'kind': 'lesion_remove', 'source': src, **les}
        out = src.replace('.pkl', '_lesrm.pkl')
        pickle.dump(r, open(out, 'wb'))
        print('saved', out)


def noise(a):
    from tigre.utilities import CTnoise
    src = f'data/4dlung_{a.p}_{a.t}_50.pickle'
    d = ld(src)
    np.random.seed(a.seed)  # CTnoise uses TIGRE's own RNG; recorded for completeness
    p = CTnoise.add(d['train']['projections'], Poisson=a.i0, Gaussian=np.array([0, 10]))
    p[p < 0.0] = 0.0
    d['train']['projections'] = p.astype(np.float32)
    d['ablation'] = {'kind': 'poisson_noise', 'source': src, 'I0': a.i0, 'gaussian_sigma': 10}
    out = f'data/4dlung_{a.p}_{a.t}n{a.tag}_50.pickle'
    pickle.dump(d, open(out, 'wb'))
    print('saved', out)


def weights(a):
    """Frozen rule, identical to reports/make_change_weights.py."""
    prior, asd = unit(a.prior), unit(a.asd)
    d = gaussian_filter(np.abs(asd - prior), 1.5)
    lo, hi = np.percentile(d[gaussian_filter(asd, 2) > 0.05], [50, 90])
    w = 1 - np.clip((d - lo) / (hi - lo), 0, 1)
    out = a.prior.replace('.pkl', '_wp5090.npy')
    np.save(out, w.astype(np.float32))
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['place', 'insert', 'remove', 'noise', 'weights'])
    ap.add_argument('--p'); ap.add_argument('--t'); ap.add_argument('--s', help='prior session')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--i0', type=float, default=1e5); ap.add_argument('--tag', default='1e5')
    ap.add_argument('--prior'); ap.add_argument('--asd')
    ap.add_argument('--fill_body', action='store_true', help='place: fill body mask holes (lungs darker than 0.05)')
    a = ap.parse_args()
    globals()[a.mode](a)
