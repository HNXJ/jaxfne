"""Post hoc, not a criterion: the scored GSDR with only the stochastic term removed.

Control K1 (PREREG_fig2.md) also changes the inner step and drops momentum, so it is run beside
this arm, not replaced by it. Here ``stochastic_scale=0`` and everything else is as scored: inner
SGD 0.1 with momentum 0.4, ``a`` still walks and scales the inner step by ``1 - a``.

Also checks that the GD end points are local minima of the mean function (eta = 0.5).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

import numpy as np  # noqa: E402

import run_fig2 as base  # noqa: E402

SCALE0 = {"kw": {"stochastic_scale": 0.0}}


def mean_function_at(x):
    """Gradient norm and smallest Hessian eigenvalue of F at eta = 0.5."""
    x1, x2 = x
    w = 2.0 * math.pi
    grad = [x2 + 2 * x1 + 2 * w * math.sin(w * x1), x1 + 2 * x2 + 2 * w * math.sin(w * x2)]
    hess = [[2 + 2 * w * w * math.cos(w * x1), 1.0], [1.0, 2 + 2 * w * w * math.cos(w * x2)]]
    return {"grad_norm": float(np.linalg.norm(grad)),
            "min_hessian_eigenvalue": float(np.linalg.eigvalsh(hess)[0])}


def sign_test_p(a, b):
    """Exact two-sided McNemar p from the two discordant counts."""
    n = a + b
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2.0 ** n) if n else 1.0


def main():
    root = Path(__file__).resolve().parents[6]
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    stored = json.loads((HERE / "fig2_score.json").read_text())
    import jax

    seeds = list(base.POP) + list(base.PANEL_SEEDS.values())
    with mp.get_context("spawn").Pool(4) as pool:
        scored = pool.map(base.run, [("gsdr", s, {}) for s in seeds], chunksize=1)
        scale0 = pool.map(base.run, [("gsdr", s, SCALE0) for s in seeds], chunksize=1)
    n = len(base.POP)
    reproduced = all(abs(r["distance"] - stored["population_gsdr_runs"][str(s)]["distance"]) < 1e-5
                     for s, r in zip(base.POP, scored[:n]))
    reach_a = np.asarray([r["reach"] for r in scored[:n]])
    reach_b = np.asarray([r["reach"] for r in scale0[:n]])
    only_a, only_b = int((reach_a & ~reach_b).sum()), int((~reach_a & reach_b).sum())
    out = {"status": "post hoc, not a criterion", "code_sha": sha, "jax": jax.__version__,
           "scored_gsdr": base.shares(scored[:n]), "scored_gsdr_reproduces_receipt": bool(reproduced),
           "stochastic_scale_0": base.shares(scale0[:n]),
           "paired": {"both_reach": int((reach_a & reach_b).sum()), "only_scored": only_a,
                      "only_scale_0": only_b, "mcnemar_exact_p": sign_test_p(only_a, only_b)},
           "panel_seeds": {p: {"scored_distance": scored[n + i]["distance"],
                               "scale_0_distance": scale0[n + i]["distance"]}
                           for i, p in enumerate(base.PANEL_SEEDS)},
           "gd_end_points": {p: mean_function_at(v["gd"]["end"]) for p, v in stored["panels"].items()},
           "scale_0_runs": {str(s): r for s, r in zip(base.POP, scale0[:n])}}
    (HERE / "fig2_posthoc_scale0.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "scale_0_runs"}, indent=1))


if __name__ == "__main__":
    main()
