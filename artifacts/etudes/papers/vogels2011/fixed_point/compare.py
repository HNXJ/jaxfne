"""Compare a variant run with the baseline A: difference in E excess with its 95 % interval.

Usage: compare.py A_an.json X_an.json
Standard error: block bootstrap (5 s blocks) of the window per-second E rate, per run, added in quadrature
(runs use independent noise; same wiring seed). Minimum detectable change at 80 % power = 2.8 SE.
Outcome: "changed" if the 95 % interval excludes 0; "unchanged" if the whole interval lies inside
+-0.25 Hz of 0 (the coordinator's bound, +-0.25 of A's excess in Hz); else "not resolved".
Also reports whether the interval excludes the weight-fluctuation alternative (excess falls to 25 % of A)
and the seconds of window that would give SE <= 0.25/2.8 (scaling SE ~ 1/sqrt(T)).
"""

from __future__ import annotations

import json
import sys

import numpy as np

from summarize import block_se


def main(a_path, x_path):
    a = json.load(open(a_path))
    x = json.load(open(x_path))
    sa, sx = block_se(a["e_rate_per_s_window_hz"]), block_se(x["e_rate_per_s_window_hz"])
    d = x["e_rate_mean_hz"] - a["e_rate_mean_hz"]
    se = float(np.hypot(sa, sx))
    lo, hi = d - 1.96 * se, d + 1.96 * se
    mde = 2.8 * se
    outcome = ("changed" if (lo > 0 or hi < 0) else
               "unchanged within +-0.25 Hz" if (lo > -0.25 and hi < 0.25) else "not resolved")
    alt = -0.75 * (a["e_rate_mean_hz"] - 3.0)  # difference if excess fell to 25 % of A
    excl_alt = not (lo <= alt <= hi)
    n_s = len(a["e_rate_per_s_window_hz"])
    need = n_s * (se / (0.25 / 2.8)) ** 2 if se > 0.25 / 2.8 else n_s
    print(json.dumps({
        "A_mean": a["e_rate_mean_hz"], "X_mean": x["e_rate_mean_hz"], "diff": d, "se_diff": se,
        "ci95": [lo, hi], "min_detectable_80pct": mde, "outcome": outcome,
        "alt_diff_if_excess_25pct": alt, "interval_excludes_alt": bool(excl_alt),
        "window_s_each_run_now": n_s, "window_s_each_run_for_mde_0.25": float(need)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
