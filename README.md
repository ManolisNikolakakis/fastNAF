# fastNAF: previous-scan priors for sparse-view CT with neural attenuation fields

Code for our MIDL 2027 submission (under review). It compares ways of injecting a prior volume (here a registered
previous scan of the same patient) into a neural attenuation field (NAF) for sparse-view (10 / 5 views) cone-beam CT:
a cosine-annealed prior loss (CAPL), an optional per-voxel change weight (CW), pre-fitting to the prior (NeRP-style),
and input conditioning (ρ-NAF), on hash-grid and Fourier-feature networks.

> Status: review release. Training code and the configs of every method in the paper are here; the scripts that
> rebuild all tables and figures and the precomputed priors will follow with the camera-ready version.

## Install

Needs conda, a CUDA 12.x toolkit (`nvcc`) and a C++ compiler (Linux: gcc; Windows: Visual Studio 2022).

```sh
bash setup.sh            # creates envs `naf` (training) and `tigre` (data + priors), builds TIGRE 3.1.3 and the hash encoder
```

The hash encoder is compiled on first import. On Windows run from a VS developer prompt (`vcvars64.bat`); if linking
fails with `unresolved external symbol __std_search_1`, delete the stale torch extension cache or set
`TORCH_EXTENSIONS_DIR` to an empty folder.

## Data and priors

See [data/README.md](data/README.md): 4D-Lung (TCIA) for the main experiments, NLST (Learn2Reg) for external
validation. Per patient (target scan + earlier scan of the same patient), in the `tigre` env:

```sh
# 1. target volume + simulated projections (50 views over 180 deg, NAF pickle format)
python dataGenerator/longitudinal_4dlung.py target --dicom <target scan dir> --overlap_dicom <old scan dir> \
    --out data/4dlung_<P>_<T>_50.pickle
# 2. classical sparse-view recon of the target (ASD-POCS); --subset 20 = 10 views, 10 = 5 views
python src/utils/ct_reconstruct.py --input data/4dlung_<P>_<T>_50.pickle --method asd_pocs --subset 20 --no_hu --unit_scale \
    --output src/utils/4dlungpriors/<P>_<T>_asd_v10_unit.pkl
# 3. old scan rigidly registered to that recon (ground truth is never used) -> <P>_<T>_prev<S>_rigid_asdunitreg_v10.pkl
python dataGenerator/longitudinal_4dlung.py prior --dicom <old scan dir> --pickle data/4dlung_<P>_<T>_50.pickle \
    --ref src/utils/4dlungpriors/<P>_<T>_asd_v10_unit.pkl --out src/utils/4dlungpriors/<P>_<T>_prev<S>.pkl --tag _asdunitreg_v10
```

Then, in the `naf` env, the change-weight maps (`..._wp5090.npy`, for CW):

```sh
python reports/make_change_weights.py <P>:<T>:<S>
```

## Train

```sh
conda activate naf
python train.py --config config/lung4d/capl_cw.yaml [--seed 42] [--resume]
```

| Config | Method in the paper |
|---|---|
| `naf.yaml` | NAF (no prior) |
| `capl_asd.yaml` | NAF + CAPL, ASD-POCS prior |
| `capl.yaml` | NAF + CAPL, old-scan prior |
| `capl_cw.yaml` | NAF + CAPL + CW |
| `prefit.yaml` | NAF + pre-fit |
| `rho_naf.yaml` | ρ-NAF |
| `nerp.yaml` | NeRP (reimplemented: SIREN + Fourier features, pre-fit) |
| `ff_relu_capl.yaml`, `ff_relu_capl_cw.yaml` | FF + ReLU (large) + CAPL (+ CW) |
| `ff_siren_capl.yaml` | FF + SIREN (large) + CAPL |

The configs are set up for one example case (4D-Lung patient 107, 10 views). For another case change `datadir`,
`prior_path` and `prior_voxel_weight`; for 5 views set `projection_percentage: 10` and use the `_v5` priors.
`box_mask: true` (density 0 outside the volume box) is our addition; `false` gives the original NAF rendering.
Outputs (checkpoints, eval stats, final volume) go to `./logs/<expname>/`; set `wandb: true` to log to Weights & Biases.

PICCS baseline (`tigre` env), same views and scaling as the ASD-POCS prior:

```sh
python src/utils/ct_reconstruct.py --input data/4dlung_<P>_<T>_50.pickle --method piccs --subset 20 --no_hu --unit_scale \
    --prior src/utils/4dlungpriors/<P>_<T>_prev<S>_rigid_asdunitreg_v10.pkl --prior_ratio 0.8 --output <out>.pkl
```

## Evaluate

`eval/epoch_<N>/stats.txt` holds PSNR / SSIM of the final volume. To score any volume (also baselines) with the same
metric code:

```sh
python reports/eval_volumes.py data/4dlung_<P>_<T>_50.pickle name=logs/<expname>/eval/epoch_03000/image_pred.npy
```

The other scripts in `reports/` are the analyses behind the paper (regions, lesions, noise, statistics); they still
contain the paths of our machine and will be cleaned up for the camera-ready release.

## Acknowledgements and licence

Built on [NAF](https://github.com/Ruyi-Zha/naf_cbct) (MIT, see `LICENSE`) and uses [TIGRE](https://github.com/CERN/TIGRE)
for projection simulation and classical reconstruction. Data: 4D-Lung (TCIA, CC BY 3.0) and NLST via Learn2Reg
(TCIA, CC BY 4.0); cite the datasets as required by TCIA.
