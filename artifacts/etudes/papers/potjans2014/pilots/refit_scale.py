"""Can the pilots tell the finite-size laws z = z_inf + c / s**p apart? Written after the 0.3 runs, on request of a review.

For each law: the prediction of the 9 points at s <= 0.2 for the mean at s = 0.3, with the uncertainty of the fit and of a mean of the
runs at 0.3; then a fit of all points and the scale at which the rate enters the paper band.
Usage: refit_scale.py scale_pilot_results.json
"""
import json
import sys

import numpy as np
from scipy import optimize, stats

BAND = {"L23E": (0.688, 1.032), "L5E": (6.072, 9.108)}
rows = json.load(open(sys.argv[1]))["runs"]
s = np.array([r["scale"] for r in rows])


def fit(x, z):
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, z, rcond=None)
    rss = float(((z - X @ coef) ** 2).sum())
    return coef, rss, np.linalg.inv(X.T @ X)


for pop, (lo, hi) in BAND.items():
    z = np.array([r["pops"][pop]["rate_hz"] for r in rows])
    old, new = s < 0.25, s > 0.25
    print(pop, "points", old.sum(), "+", new.sum(), "observed at 0.3:", z[new].round(3), "mean", z[new].mean().round(3))
    for p in (1.0, 1.5, 2.0):
        c, rss, inv = fit(s[old] ** -p, z[old])
        x0 = np.array([1.0, 0.3 ** -p])
        var = rss / (old.sum() - 2)
        se_fit = np.sqrt(var * x0 @ inv @ x0)
        t = (z[new].mean() - x0 @ c) / se_fit
        a, rss_all, _ = fit(s ** -p, z)
        enters = (a[1] / (hi - a[0])) ** (1 / p) if a[0] < hi else np.inf
        print(f"  1/s^{p:g}: predicted {x0 @ c:.3f} +- {se_fit:.3f}, t = {t:+.2f}, p = {2 * stats.t.sf(abs(t), old.sum() - 2):.2f};"
              f" all points: z_inf {a[0]:.3f}, residual sum of squares {rss_all:.3f}, enters the band at s = {enters:.2f}")
    free, cov = optimize.curve_fit(lambda s, a, c, p: a + c * s ** -p, s, z, p0=[z.min(), 0.05, 1.5], maxfev=20000)
    print(f"  free exponent {free[2]:.2f} +- {np.sqrt(cov[2, 2]):.2f}")
