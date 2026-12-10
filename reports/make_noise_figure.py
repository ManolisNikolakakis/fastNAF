"""Noise figure (2026-11-18): ReNAF 2.0 (renaf_rigu_cw, seed 42) on one test patient trained from clean, mild
(I0 1e5) and strong (I0 1e4) Poisson-noise projections, 10 and 5 views, next to the truth and the registered old scan
(prior). The old-scan column is the prior of the strong-noise run (registered GT-free to that run's noisy ASD-POCS);
the PSNR of each noise level's prior is printed. Axial slice, display window as make_figures.py (0..0.6 = -1000..200 HU),
absolute error in HU (0..300). Titles: whole-volume PSNR of that volume.
Usage (naf env, repo root): python reports/make_noise_figure.py [P110 S306 S300 64]  -> results/fig_noise_<p>.png/.pdf"""
import pickle, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.'); sys.path.insert(0, 'dataGenerator')
from src.utils.util import get_psnr_3d
from ablation_4dlung import unit, P

p, t, s, k = (sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])) if len(sys.argv) > 4 else ('P110', 'S306', 'S300', 64)
R = 'D:/ReNAF_runs/'
gt = pickle.load(open(f'data/4dlung_{p}_{t}_50.pickle', 'rb'))['image'].astype(np.float32)
LV = [('', 'Clean'), ('n1e5', 'Mild noise (I₀ 1e5)'), ('n1e4', 'Strong noise (I₀ 1e4)')]
fig, axs = plt.subplots(2, 8, figsize=(16, 4.3))
for i, v in enumerate((10, 5)):
    pri = {tag: unit(f'{P}{p}_{t}{tag}_prev{s}_rigid_asdunitreg_v{v}.pkl') for tag, _ in LV}
    print(f'{v} views, old-scan prior PSNR vs truth: ' + ', '.join(f'{n} {get_psnr_3d(pri[tag], gt):.2f}' for tag, n in LV)
          + f'; max |strong - clean prior| {np.abs(pri["n1e4"] - pri[""]).max():.3f}')
    axs[i, 0].imshow(gt[:, :, k], cmap='gray', vmin=0, vmax=0.6)
    axs[i, 0].set_title('Target (truth)', fontsize=8)
    axs[i, 0].set_ylabel(f'{v} views', fontsize=10)
    axs[i, 1].imshow(pri['n1e4'][:, :, k], cmap='gray', vmin=0, vmax=0.6)
    axs[i, 1].set_title(f'Old scan (prior)\n{get_psnr_3d(pri["n1e4"], gt):.2f} dB', fontsize=8)
    for j, (tag, name) in enumerate(LV):
        x = np.load(f'{R}lung4d_{p}_{t}{tag}_renaf_rigu_cw_v{v}/eval/epoch_03000/image_pred.npy').astype(np.float32)
        x = x.reshape(gt.shape)
        axs[i, 2 + j].imshow(x[:, :, k], cmap='gray', vmin=0, vmax=0.6)
        axs[i, 2 + j].set_title(f'{name}\n{get_psnr_3d(x, gt):.2f} dB', fontsize=8)
        im = axs[i, 5 + j].imshow(2000 * np.abs(x[:, :, k] - gt[:, :, k]), cmap='Reds', vmin=0, vmax=300)
        axs[i, 5 + j].set_title(f'|error|, {name.split(" (")[0].lower()}', fontsize=8)
for a in axs.ravel():
    a.set_xticks([]); a.set_yticks([])
cb = fig.colorbar(im, ax=axs[:, 5:].ravel().tolist(), fraction=0.02, pad=0.01)
cb.set_label('|error| (HU)', fontsize=8); cb.ax.tick_params(labelsize=7)
fig.suptitle(f'ReNAF 2.0, {p}, axial slice {k}; display window -1000..200 HU; PSNR = whole volume', fontsize=9)
for ext in ('png', 'pdf'):
    fig.savefig(f'results/fig_noise_{p}.{ext}', dpi=200, bbox_inches='tight')
print('saved', f'results/fig_noise_{p}.png')
