"""Post hoc diagnostic, not a criterion: move the minimum of the Fig. 2 function off the origin.

The GSDR stochastic term is ``noise * params``; a multiplicative walk drifts to zero whatever
the loss is, and zero is where the paper's function has its minimum. Run after the scored run.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

import numpy as np  # noqa: E402

import run_fig2 as base  # noqa: E402

SHIFTS = ((0.0, 0.0), (2.0, 2.0), (-2.0, 2.0))
SETTINGS = {"defaults": {}, "a fixed 1": {"kw": {"a_init": 1.0, "a_dynamic": False}},
            "a from 1": {"kw": {"a_init": 1.0}}, "C 10": {"kw": {"deselection_threshold": 10.0}}}


def run_shifted(task):
    """``base.run`` on F(x - m); distance is measured to m."""
    import jax
    import jax.numpy as jnp

    shift, seed, cfg = task
    m = jnp.asarray(shift, dtype=jnp.float32)

    def f(x, eta):
        y = x - m
        return 2.0 * eta * y[0] * y[1] + jnp.sum(y ** 2 - 2.0 * jnp.cos(2.0 * jnp.pi * y))

    base._FN = jax.jit(jax.value_and_grad(f))
    end = base.run(("gsdr", seed, cfg))["end"]
    return float(np.linalg.norm(np.asarray(end) - np.asarray(shift))), float(np.linalg.norm(end))


def main():
    out = {}
    with mp.get_context("spawn").Pool(4) as pool:
        for shift in SHIFTS:
            for name, cfg in SETTINGS.items():
                d = np.asarray(pool.map(run_shifted, [(shift, s, cfg) for s in base.SENS], chunksize=1))
                key = f"minimum {shift} {name}"
                out[key] = {"reach_share": float(np.mean(d[:, 0] <= base.RADIUS)),
                            "median_distance_to_minimum": float(np.median(d[:, 0])),
                            "share_near_origin": float(np.mean(d[:, 1] <= base.RADIUS))}
                print(key, out[key], flush=True)
    (HERE / "fig2_diag_shift.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
