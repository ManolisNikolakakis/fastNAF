"""Main ReNAF 2.0 equations as images (white background) -> results/equations/ (gitignored).
Matches the implementation: train.py (loss, schedule), src/loss/loss.py (weighted prior term),
reports/make_change_weights.py (change map, weight). Usage (naf env, repo root): python reports/make_equations.py"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'results/equations/'
os.makedirs(OUT, exist_ok=True)
plt.rcParams['mathtext.fontset'] = 'cm'
EQ = [
    ('eq1_rendering', r'$\hat{p}(\mathbf{r}) = \sum_{i=1}^{N_s} f_\theta(\mathbf{x}_i)\,\delta_i$'),
    ('eq2_change_map', r'$d(\mathbf{x}) = \left( G_\sigma * |a - y| \right)(\mathbf{x})$'),
    ('eq3_weight', r'$w(\mathbf{x}) = 1 - \mathrm{clip}\left( \frac{d(\mathbf{x}) - P_{50}}{P_{90} - P_{50}},\ 0,\ 1 \right)$'),
    ('eq4_total_loss', r'$\mathcal{L} = \left(1 - \lambda(e)\right)\,\mathcal{L}_{\mathrm{proj}} + \lambda(e)\,\mathcal{L}_{\mathrm{prior}}$'),
    ('eq5_projection_loss', r'$\mathcal{L}_{\mathrm{proj}} = \frac{1}{|\mathcal{R}|} \sum_{\mathbf{r} \in \mathcal{R}} '
                            r'\left( p(\mathbf{r}) - \hat{p}(\mathbf{r}) \right)^2$'),
    ('eq6_prior_loss', r'$\mathcal{L}_{\mathrm{prior}} = \frac{1}{M} \sum_{j=1}^{M} w(\mathbf{v}_j)\, '
                       r'\left( f_\theta(\mathbf{v}_j) - y(\mathbf{v}_j) \right)^2$'),
    ('eq7_schedule', r'$\lambda(e) = \frac{\lambda_0}{2} \left( 1 + \cos\left( \pi\, \frac{\min(e,\,T)}{T} \right) \right)$'),
]
for name, tex in EQ:
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=22, color='black')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}{name}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.08, facecolor='white')
    plt.close(fig)

# one sheet with all equations + symbol legend (for slides / quick reference)
legend = [r'$f_\theta$: neural attenuation field;  $\mathbf{x}_i$, $\delta_i$: ray samples and spacing ($N_s = 192$)',
          r'$a$: ASD-POCS recon from the same sparse views;  $y$: old scan registered (rigid, GT-free) to $a$',
          r'$G_\sigma$: Gaussian, $\sigma = 1.5$ voxels;  $P_{50}, P_{90}$: percentiles of $d$ in the body mask $(G_2 * a) > 0.05$',
          r'$\mathcal{R}$: 1024 rays with $p > 0$ per iteration;  $\mathbf{v}_j$: $M = 8192$ random voxel centres per iteration',
          r'$\lambda_0 = 1$, $T = 300$ epochs; prior term dropped for $e \geq T$ (3000 epochs total)']
fig = plt.figure(figsize=(9, 7.6))
for i, (_, tex) in enumerate(EQ):
    fig.text(0.04, 0.95 - i * 0.095, f'({i + 1})', fontsize=14, va='center', color='#59636e')
    fig.text(0.11, 0.95 - i * 0.095, tex, fontsize=18, va='center')
for i, t in enumerate(legend):
    fig.text(0.04, 0.24 - i * 0.045, t, fontsize=10.5, va='center', color='#1f2328')
fig.savefig(OUT + 'all_equations.png', dpi=300, facecolor='white'); fig.savefig(OUT + 'all_equations.pdf', facecolor='white')
print(sorted(os.listdir(OUT)))
