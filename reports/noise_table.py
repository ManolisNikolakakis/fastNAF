"""2026-12-08 noise table (tab:noise): clean vs Poisson-Gaussian I0 = 1e4, 4D-Lung test set, seed 42, final epoch.
Hash-grid runs = box-mask runs (_bm; noisy ones from D:/ReNAF_runs/tools/runs_1207_les_noise_bm.py), NeRP unchanged.
Prints per-cell n (incomplete cells are marked) and the LaTeX rows.
Usage (naf env, repo root): python reports/noise_table.py"""
import os

R = "D:/ReNAF_runs"
PTS = [("P107", "S304"), ("P108", "S305"), ("P109", "S305"), ("P110", "S306"),
       ("P111", "S304"), ("P112", "S306"), ("P116", "S303"), ("P117", "S308")]
# (label, run suffix pattern, final epoch)
M = [("NAF", "naf_v{v}_bm", "epoch_03000"), ("NAF + CAPL (ASD)", "renaf_asdunit_v{v}_bm", "epoch_03000"),
     ("NAF + pre-fit", "warm_rigu_v{v}_bm", "epoch_03000"), ("NAF + CAPL + CW", "renaf_rigu_cw_v{v}_bm", "epoch_03000"),
     ("NeRP", "nerp_rigu_v{v}_e500", "epoch_00500")]


def stats(d, ep):
    f = os.path.join(R, d, "eval", ep, "stats.txt")
    if not os.path.exists(f):
        return None
    s = dict(l.split(": ") for l in open(f).read().splitlines() if ": " in l)
    return float(s["psnr_3d"]), float(s["ssim_3d"])


def cell(noise, pat, v, ep):
    xs = [stats(f"lung4d_{p}_{t}{noise}_" + pat.format(v=v), ep) for p, t in PTS]
    xs = [x for x in xs if x is not None]
    if not xs:
        return "--", 0, None
    m = [sum(x[i] for x in xs) / len(xs) for i in (0, 1)]
    return f"{m[0]:.2f}/{m[1]:.3f}".replace("/0.", "/."), len(xs), m


for lab, pat, ep in M:
    cs = []
    for v in (10, 5):
        for noise in ("", "n1e4"):
            txt, n, m = cell(noise, pat, v, ep)
            cs.append(txt if n == 8 else f"{txt} (n={n})")
    print(f"{lab} & " + " & ".join(cs) + " \\\\")
