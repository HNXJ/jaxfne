import json
import sys

import numpy as np
from scipy import stats

PAPER = {"L23E": 0.86, "L4E": 4.45, "L5E": 7.59, "L6E": 1.09}
rows = json.load(open(sys.argv[1]))["runs"]  # scale_pilot_results.json
scales = sorted({r["scale"] for r in rows})
pops = sorted(rows[0]["pops"])
print("runs", len(rows), "scales", scales)
print("cells/edges:", {s: (next(r for r in rows if r["scale"] == s)["n_cells"], next(r for r in rows if r["scale"] == s)["n_edges"]) for s in scales})
print("sim wall s:", {s: [round(r["wall_s"]["simulate"]) for r in rows if r["scale"] == s] for s in scales})
print("peak rss MB:", {s: [round(r["peak_rss_MB"]) for r in rows if r["scale"] == s] for s in scales})


def table(field, fmt):
    print("\n%s (mean over seeds [sd])" % field)
    print("pop    " + " ".join("%14s" % ("s=%g" % s) for s in scales))
    for p in pops:
        cells = []
        for s in scales:
            v = [r["pops"][p][field] for r in rows if r["scale"] == s and r["pops"][p][field] is not None]
            cells.append("%14s" % (fmt % (np.mean(v)) + "[" + (fmt % np.std(v, ddof=1) if len(v) > 1 else "-") + "]"))
        print("%-6s " % p + " ".join(cells))


for fld, fmt in (("rate_hz", "%.3f"), ("corr_3ms", "%.4f"), ("corr_100ms", "%.4f"), ("cv_isi", "%.3f"), ("input_var_3ms", "%.3f")):
    table(fld, fmt)

print("\nFit z = z_inf + c/s over all (seed, scale) points; t interval df=n-2")
for p in pops:
    x = np.array([1.0 / r["scale"] for r in rows])
    z = np.array([r["pops"][p]["rate_hz"] for r in rows])
    f = stats.linregress(x, z)
    n = len(x)
    t = stats.t.ppf(0.975, n - 2)
    lo, hi = f.intercept - t * f.intercept_stderr, f.intercept + t * f.intercept_stderr
    z01 = np.mean([r["pops"][p]["rate_hz"] for r in rows if abs(r["scale"] - 0.1) < 1e-9])
    crel = 10 * f.slope / z01
    s = "%-5s n=%d z_inf=%.3f [%.3f, %.3f] c=%.4f (p=%.3g) c_rel=%.3f" % (p, n, f.intercept, lo, hi, f.slope, f.pvalue, crel)
    if p in PAPER:
        y = PAPER[p]
        s += " | paper %.2f e(z_inf)=%.3f band [%.3f,%.3f] ci_halfwidth/y=%.2f" % (y, abs(f.intercept - y) / y, 0.8 * y, 1.2 * y, (hi - lo) / 2 / y)
    print(s)

print("\nLog-log slope of mean pairwise correlation vs s (positive means only)")
for fld in ("corr_3ms", "corr_100ms"):
    for p in pops:
        pts = [(r["scale"], r["pops"][p][fld]) for r in rows if r["pops"][p][fld] and r["pops"][p][fld] > 0]
        if len(pts) < 4:
            print(fld, p, "too few positive points", len(pts))
            continue
        ls = np.log([a for a, _ in pts])
        lr = np.log([b for _, b in pts])
        f = stats.linregress(ls, lr)
        t = stats.t.ppf(0.975, len(pts) - 2)
        print("%s %-5s n=%d slope=%.2f [%.2f, %.2f]" % (fld, p, len(pts), f.slope, f.slope - t * f.stderr, f.slope + t * f.stderr))

print("\nFit input_var_3ms = a + b/s")
for p in pops:
    x = np.array([1.0 / r["scale"] for r in rows])
    v = np.array([r["pops"][p]["input_var_3ms"] for r in rows])
    f = stats.linregress(x, v)
    print("%-5s a=%.3f b=%.3f (p=%.3g)" % (p, f.intercept, f.slope, f.pvalue))
