"""Does render.py's near_boundary rule (any sample |coord| > 0.95*(bound-1e-6)) ever fire?
Ray samples lie on the segment [near, far]; max |coord| on a segment is at an endpoint (convex), so checking
both endpoints of every detector ray covers perturbed samples too. All 50 angles (val set = all views)."""
import glob, sys, yaml, collections
import torch
sys.path.insert(0, '.')
from src.dataset.tigre import TIGREDataset
bounds = collections.Counter(); data = {}
for f in glob.glob('config/**/*.yaml', recursive=True):
    try: c = yaml.safe_load(open(f))
    except Exception: continue
    if not isinstance(c, dict) or 'network' not in c or 'exp' not in c: continue
    b = c['network'].get('bound'); d = c['exp'].get('datadir')
    bounds[b] += 1
    if d: data.setdefault(d, set()).add(b)
print('bound values over configs:', dict(bounds))
for d in sorted(data):
    try: ds = TIGREDataset(d, type='val', device='cpu')
    except Exception as e: print(d, 'SKIP', type(e).__name__); continue
    r = ds.rays.reshape(-1, 8)
    o, dr, n, fa = r[:, :3], r[:, 3:6], r[:, 6:7], r[:, 7:8]
    m = torch.maximum((o + dr * n).abs().amax(1), (o + dr * fa).abs().amax(1))
    for b in sorted(x for x in data[d] if x is not None):
        thr = 0.95 * (b - 1e-6)
        print(f'{d}  bound {b}: max |coord| {m.max():.4f} m, thr {thr:.4f}, rays firing {(m > thr).float().mean():.4%}, '
              f'near {ds.near:.4f} far {ds.far:.4f}')
