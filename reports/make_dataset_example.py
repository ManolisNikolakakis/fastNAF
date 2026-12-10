"""Dataset example: axial / coronal / sagittal slices of one 4D-Lung patient, earlier 4DCT (registered old scan,
the prior) and later 4DCT (target GT) -> results/dataset_example/ (gitignored).
Usage (naf env, repo root): python reports/make_dataset_example.py [P109_S305:S300]
Volume layout [AP, LR, z] (see dataGenerator/longitudinal_4dlung.py), values = HU window [-1000, 1000] -> [0, 1]."""
import os, sys, pickle, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

OUT = 'results/dataset_example/'
os.makedirs(OUT, exist_ok=True)
spec = sys.argv[1] if len(sys.argv) > 1 else 'P109_S305:S300'
p, pre = spec.split(':'); pid, tgt = p.split('_')
d = pickle.load(open(f'data/4dlung_{p}_50.pickle', 'rb'))
gt = d['image'].astype(np.float32)
old = np.clip(pickle.load(open(f'src/utils/4dlungpriors/{p}_prev{pre}_rigid_asdunitreg_v10.pkl', 'rb'))['prior_recon'], 0, 1)
mm = d['cube']['spacing'][0]

# slice through the lung centre (centre of mass of lung voxels inside the body)
body = gaussian_filter(gt, 1) > 0.05
lung = body & (gaussian_filter(gt, 1) < 0.3)
ia, il, iz = [int(round(c)) for c in np.argwhere(lung).mean(0)]

PLANES = {  # name -> (slice function, display transform); checked visually: anterior up / superior up
    'axial': (lambda v: v[:, :, iz], lambda s: s),
    'coronal': (lambda v: v[ia, :, :], lambda s: np.flipud(s.T)),
    'sagittal': (lambda v: v[:, il, :], lambda s: np.flipud(s.T)),
}
VOLS = [(f'Earlier 4DCT ({pre}, registered old scan = prior)', 'prior', old),
        (f'Later 4DCT ({tgt}, target ground truth)', 'target', gt)]
W = dict(cmap='gray', vmin=0, vmax=0.6)  # display window -1000..200 HU

# single images (one per plane and scan), no axes - for slides
for title, tag, v in VOLS:
    for pl, (sl, tr) in PLANES.items():
        fig = plt.figure(figsize=(2.4, 2.4)); ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(tr(sl(v)), **W); ax.axis('off')
        fig.savefig(f'{OUT}{pid}_{tag}_{pl}.png', dpi=300, facecolor='black'); plt.close(fig)

# combined panel: rows = scans, columns = planes
fig, axs = plt.subplots(2, 3, figsize=(6.0, 4.3))
for r, (title, tag, v) in enumerate(VOLS):
    for c, (pl, (sl, tr)) in enumerate(PLANES.items()):
        a = axs[r, c]; a.imshow(tr(sl(v)), **W); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if r == 0:
            a.set_title(pl.capitalize(), fontsize=8, color='#1f2328')
    axs[r, 0].set_ylabel(title.replace(', ', ',\n', 1), fontsize=6.5, color='#1f2328')
fig.suptitle(f'TCIA 4D-Lung, patient {pid}, 50% respiratory phase; {d["cube"]["side_mm"]:.0f} mm cube, 128³, '
             f'{mm:.2f} mm voxels; window -1000..200 HU', fontsize=6, color='#59636e', y=0.99)
fig.tight_layout()
fig.savefig(f'{OUT}{pid}_three_planes.png', dpi=300, facecolor='white'); fig.savefig(f'{OUT}{pid}_three_planes.pdf')
print('slices (AP, LR, z):', ia, il, iz, sorted(os.listdir(OUT)))
