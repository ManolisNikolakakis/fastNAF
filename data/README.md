# Data

**4D-Lung** (TCIA, CC BY 3.0, doi:10.7937/K9/TCIA.2016.ELN8YGLE): weekly 4DCTs of lung cancer patients. We use the
50% phase of two fan-beam 4DCTs per patient (earlier scan = prior, later scan = target). Patients with at least two
4DCTs of sufficient axial coverage: 107-117 and 119 (development: 113, 114, 115, 119; test: 107-112, 116, 117).
Download the series with the NBIA Data Retriever. Patient 113's scans are in different scanner frames: register its
prior with `--init moments`.

| Patient | Prior scan | Target scan |
|---|---|---|
| 107 | S302 | S304 |
| 108 | S301 | S305 |
| 109 | S300 | S305 |
| 110 | S300 | S306 |
| 111 | S301 | S304 |
| 112 | S301 | S306 |
| 116 | S300 | S303 |
| 117 | S301 | S308 |
| 113 | S300 | S304 |
| 114 | S300 | S304 |
| 115 | S300 | S305 |
| 119 | S300 | S307 |

**NLST** (external validation): Learn2Reg 2023 NLST task (baseline `_0000` = prior, follow-up `_0001` = target), NIfTI
inputs are read directly by `dataGenerator/longitudinal_4dlung.py`.

Generated files (see the main README):

```
data/4dlung_<P>_<T>_50.pickle                                   # target volume + 50 simulated projections
src/utils/4dlungpriors/<P>_<T>_asd_v{10,5}_unit.pkl              # ASD-POCS recon of the sparse views
src/utils/4dlungpriors/<P>_<T>_prev<S>_rigid_asdunitreg_v{10,5}.pkl        # registered old scan (prior)
src/utils/4dlungpriors/<P>_<T>_prev<S>_rigid_asdunitreg_v{10,5}_wp5090.npy # change-weight map (CW)
```
