"""Box mask off vs on, 4D-Lung test set, seed 42, final epoch 3000 (appendix table tab:boxmask).
Reads D:/ReNAF_runs/lung4d_<p>_<t>_<method>_v<V>[_bm]/eval/epoch_03000/stats.txt and prints
per-method means, per-patient win counts and the LaTeX table."""
import os

R = "D:/ReNAF_runs"
PTS = [("P107", "S304"), ("P108", "S305"), ("P109", "S305"), ("P110", "S306"),
       ("P111", "S304"), ("P112", "S306"), ("P116", "S303"), ("P117", "S308")]
METHODS = [("naf", "NAF"), ("warm_rigu", "NAF + pre-fit"), ("renaf_rigu", "NAF + CAPL"),
           ("renaf_rigu_cw", "NAF + CAPL + CW"), ("renaf_asdunit", "NAF + CAPL (ASD)"),
           ("rho_rigu", r"$\rho$-NAF")]  # rho_rigu added 2026-12-07
# 2026-12-08: FF + ReLU (large) + CAPL (common protocol, 1000 epochs); mask off = runs_1207_gff_nomask.py.
# Listed below a rule; NOT counted in the hash-grid pair counts of the caption.
EXTRA = [("FF + ReLU (large) + CAPL", "fac_gff_relu_b_nomask_rigu_v{v}_lr1e-03_e1000",
          "fac_gff_relu_b_rigu_v{v}_lr1e-03_e1000", "epoch_01000")]


def stats(d, ep="epoch_03000"):
    f = os.path.join(R, d, "eval", ep, "stats.txt")
    s = dict(l.split(": ") for l in open(f).read().splitlines() if ": " in l)
    return float(s["psnr_3d"]), float(s["ssim_3d"])


def fmt(x):
    return f"{x[0]:.2f}/{x[1]:.3f}".replace("/0.", "/.")


rows, n_psnr, n_ssim, n = [], 0, 0, 0
for m, name in METHODS:
    cells = []
    for v in (10, 5):
        off = [stats(f"lung4d_{p}_{t}_{m}_v{v}") for p, t in PTS]
        on = [stats(f"lung4d_{p}_{t}_{m}_v{v}_bm") for p, t in PTS]
        mo = [sum(x[i] for x in off) / len(off) for i in (0, 1)]
        mn = [sum(x[i] for x in on) / len(on) for i in (0, 1)]
        wp = sum(b[0] > a[0] for a, b in zip(off, on))
        ws = sum(b[1] > a[1] for a, b in zip(off, on))
        n += len(off); n_psnr += wp; n_ssim += ws
        cells.append((mo, mn))
        print(f"{name:18s} {v:2d}v off {fmt(mo)} on {fmt(mn)} d {mn[0]-mo[0]:+.2f} "
              f"PSNR better {wp}/8 SSIM better {ws}/8")
    rows.append((name, cells))
print(f"PSNR better {n_psnr}/{n}, SSIM better {n_ssim}/{n}\n")
extra = []
for name, poff, pon, ep in EXTRA:
    cells = []
    for v in (10, 5):
        off = [stats(f"lung4d_{p}_{t}_" + poff.format(v=v), ep) for p, t in PTS]
        on = [stats(f"lung4d_{p}_{t}_" + pon.format(v=v), ep) for p, t in PTS]
        mo = [sum(x[i] for x in off) / len(off) for i in (0, 1)]
        mn = [sum(x[i] for x in on) / len(on) for i in (0, 1)]
        wp = sum(b[0] > a[0] for a, b in zip(off, on))
        ws = sum(b[1] > a[1] for a, b in zip(off, on))
        cells.append((mo, mn))
        print(f"{name:18s} {v:2d}v off {fmt(mo)} on {fmt(mn)} d {mn[0]-mo[0]:+.2f} "
              f"PSNR better {wp}/8 SSIM better {ws}/8")
    extra.append((name, cells))

BS = "\\"
out = [
    BS + "begin{table}[htbp]",
    BS + "centering",
    BS + "caption{Box mask off vs." + BS + " on for the hash-grid methods, 4D-Lung test set (8 patients, seed 42). "
    "Mean whole-volume PSNR (dB) / SSIM; $" + BS + "Delta$: PSNR gain. PSNR is higher with the mask for every "
    f"patient ({n_psnr}/{n} pairs), SSIM in {n_ssim}/{n}." + "}",
    BS + "label{tab:boxmask}",
    BS + "small",
    BS + "setlength{" + BS + "tabcolsep}{4pt}",
    BS + "begin{tabular}{lcccccc}",
    BS + "toprule",
    " & " + BS + "multicolumn{3}{c}{10 views} & " + BS + "multicolumn{3}{c}{5 views} " + BS * 2,
    BS + "cmidrule(lr){2-4}" + BS + "cmidrule(lr){5-7}",
    "Method & off & on & $" + BS + "Delta$ & off & on & $" + BS + "Delta$ " + BS * 2,
    BS + "midrule",
]
for name, cells in rows:
    c = " & ".join(f"{fmt(mo)} & {fmt(mn)} & $+${mn[0]-mo[0]:.2f}" for mo, mn in cells)
    out.append(f"{name} & {c} " + BS * 2)
if extra:
    out.append(BS + "midrule")
for name, cells in extra:  # sign printed explicitly: the FF delta can be negative
    c = " & ".join(f"{fmt(mo)} & {fmt(mn)} & ${mn[0]-mo[0]:+.2f}$" for mo, mn in cells)
    out.append(f"{name} & {c} " + BS * 2)
out += [BS + "bottomrule", BS + "end{tabular}", BS + "end{table}"]
print("\n".join(out))
