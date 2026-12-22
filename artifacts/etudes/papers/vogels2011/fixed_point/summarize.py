"""Table of ``net_analyze.py`` outputs with a block-bootstrap standard error of the window E rate.

Usage: summarize.py LABEL=ANALYSIS.json [...]   (block = 5 s of per-second rates)
"""

from __future__ import annotations

import json
import sys

import numpy as np

BLOCK = 5


def block_se(x, block=BLOCK, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    nb = x.size // block
    blocks = x[:nb * block].reshape(nb, block).mean(1)
    rng = np.random.default_rng(seed)
    means = [blocks[rng.integers(0, nb, nb)].mean() for _ in range(n_boot)]
    return float(np.std(means))


def main(items):
    print("%-8s %5s %6s %6s %6s | %7s %7s %7s | %6s %6s" % (
        "run", "n_e", "mean", "se", "median", "conn", "unconn", "c-u", "predC", "w_mean"))
    for it in items:
        lab, path = it.split("=", 1)
        d = json.loads(open(path).read())
        se = block_se(d["e_rate_per_s_window_hz"])
        c, u = d["excess_from_connected_pairs_hz"], d["excess_from_unconnected_pairs_hz"]
        print("%-8s %5d %6.3f %6.3f %6.2f | %7.3f %7.3f %7.3f | %6.3f %6.3f" % (
            lab, d["n_e"], d["e_rate_mean_hz"], se, d["e_rate_median_hz"], c, u, c - u,
            d["pred_rate_connected_cellmean_hz"], d["w_final_mean_nS"]))
        s = d.get("stationarity")
        if s:
            print("         stationarity: 2nd-1st half %+.3f Hz | cell-rate corr halves %.2f | w slope %s nS/s | measured-identity %+.3f Hz" % (
                s["half_difference_hz"], s["cell_rate_corr_halves"],
                "n/a" if s["w_mean_slope_nS_per_s"] is None else "%+.5f" % s["w_mean_slope_nS_per_s"],
                s["measured_minus_identity_hz"]))


if __name__ == "__main__":
    main(sys.argv[1:])
