"""Held-out recovery evaluation for GSDR 2026 Fig. 2 (panels 2A, 2B, 2C).

Criteria: ``artifacts/etudes/papers/gsdr2026/fig2/recovery/PREREG_recovery.md``
(draft, not owner-signed; frozen before running held-out seeds 2000..2099).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[6]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PANEL_SEEDS = {"2A": 101, "2B": 102, "2C": 103}
HELDOUT_SEEDS = tuple(range(2000, 2100))
SHIFT_SEEDS = tuple(range(2000, 2030))
SHIFTS = ((2.0, 2.0), (-2.0, 2.0))
START = (-4.0, -3.9)
N_ITER = 1000
RADIUS = 0.5
OFFSET = 4.0

RECOVERY_LR = 0.1
RECOVERY_MOM = 0.4
RECOVERY_KW = {
    "a_rule": "authors",
    "reset_inner_state": True,
    "deselection_threshold": 10.0,
    "a_init": 0.0,
    "a_dynamic": True,
    "stochastic_scale": 1.0,
    "lambda_schedule": "constant",
    "lambda_d": 1.0,
    "checkpoint_n": 5,
}
GD_SGD_STEP = 0.01

_FN_CACHE: dict[tuple[float, float], object] = {}


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out or "unknown"
    except OSError:
        return "unknown"


def _jax_backend() -> str:
    import jax

    return jax.devices()[0].platform


def _get_fn(shift: tuple[float, float]):
    if shift not in _FN_CACHE:
        import jax
        import jax.numpy as jnp

        m = jnp.asarray(shift, dtype=jnp.float32)

        def f(x, eta):
            y = x - m
            return 2.0 * eta * y[0] * y[1] + jnp.sum(y**2 - 2.0 * jnp.cos(2.0 * jnp.pi * y))

        _FN_CACHE[shift] = jax.jit(jax.value_and_grad(f))
    return _FN_CACHE[shift]


def run_one(task: tuple[str, int, tuple[float, float], tuple[float, float]]) -> dict:
    """Run one 1000-iteration optimization trajectory."""
    import jax
    import jax.numpy as jnp
    import optax

    import jaxfne
    from jaxfne.optim import step_gsgd_transform
    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    assert "site-packages" not in jaxfne.__file__, "must run checkout jaxfne"

    arm, seed, shift, start = task
    key = jax.random.PRNGKey(seed)
    noise = np.asarray(jax.random.uniform(jax.random.fold_in(key, 0), (N_ITER,)))
    opt_keys = np.asarray(
        jax.vmap(lambda t: jax.random.fold_in(jax.random.fold_in(key, 1), t))(jnp.arange(N_ITER))
    )
    x = jnp.asarray(start, dtype=jnp.float32)
    value_grad = _get_fn(shift)

    if arm in ("recovery", "K_nostoch", "K_nodesel"):
        kw = dict(RECOVERY_KW)
        if arm == "K_nostoch":
            kw["stochastic_scale"] = 0.0
        elif arm == "K_nodesel":
            kw["deselection_threshold"] = 1e9
        tx = gsdr_mcdp_transform(inner_optimizer=optax.sgd(RECOVERY_LR, momentum=RECOVERY_MOM), **kw)
        state = tx.init(x)
        ones = jnp.ones(2, dtype=jnp.float32)
    else:
        tx = None
        state = None
        ones = None

    for t in range(N_ITER):
        eta = 0.5 if arm in ("gd", "K_basin") else noise[t]
        value, grad = value_grad(x, eta)
        loss = float(value) + OFFSET
        if arm in ("gd", "sgd", "K_basin"):
            x, _ = step_gsgd_transform(x, grad, None, {"eta": GD_SGD_STEP})
        else:
            upd, state = tx.update(grad, state, x, loss=loss, key=jnp.asarray(opt_keys[t]), mcdp=ones)
            x = x + upd

    end = np.asarray(x, dtype=float)
    d_min = float(np.linalg.norm(end - np.asarray(shift, dtype=float)))
    d_orig = float(np.linalg.norm(end))
    return {
        "seed": int(seed),
        "end": [float(end[0]), float(end[1])],
        "distance": d_min,
        "reach": bool(d_min <= RADIUS),
        "near_origin": bool(d_orig <= RADIUS),
    }


def _exact_mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    both = int(np.sum(a & b))
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    neither = int(np.sum(~a & ~b))
    disc = only_a + only_b
    p_val = float(binomtest(only_a, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "both_reach": both,
        "only_recovery": only_a,
        "only_nostoch": only_b,
        "neither": neither,
        "exact_two_sided_p": p_val,
    }


def _summary(rows: list[dict]) -> dict:
    dists = np.asarray([r["distance"] for r in rows], dtype=float)
    reaches = np.asarray([r["reach"] for r in rows], dtype=bool)
    origins = np.asarray([r["near_origin"] for r in rows], dtype=bool)
    return {
        "n": len(rows),
        "reach_share": float(reaches.mean()),
        "stuck_share": float((~reaches).mean()),
        "near_origin_share": float(origins.mean()),
        "median_distance": float(np.median(dists)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GSDR 2026 Fig. 2 held-out recovery.")
    parser.add_argument("--out", type=Path, default=HERE / "scores")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    origin = (0.0, 0.0)
    with mp.get_context("spawn").Pool(min(args.workers, 4)) as pool:
        heldout_arms = {}
        for arm in ("recovery", "gd", "sgd", "K_nostoch", "K_nodesel"):
            tasks = [(arm, s, origin, START) for s in HELDOUT_SEEDS]
            heldout_arms[arm] = pool.map(run_one, tasks, chunksize=2)
            print(f"heldout {arm}: {_summary(heldout_arms[arm])}", flush=True)

        panels = {}
        for pid, seed in PANEL_SEEDS.items():
            p_res = {
                arm: run_one((arm, seed, origin, START))
                for arm in ("recovery", "gd", "sgd", "K_nostoch")
            }
            panels[pid] = p_res
            print(f"panel {pid} (seed {seed}): rec={p_res['recovery']['distance']:.3f}", flush=True)

        k_basin = run_one(("K_basin", 0, origin, (0.3, 0.3)))

        shifted = {}
        for sh in SHIFTS:
            st = (START[0] + sh[0], START[1] + sh[1])
            tasks = [("recovery", s, sh, st) for s in SHIFT_SEEDS]
            rows = pool.map(run_one, tasks, chunksize=2)
            key = f"({sh[0]:.1f},{sh[1]:.1f})"
            shifted[key] = _summary(rows)
            print(f"shifted {key}: {shifted[key]}", flush=True)

    rec_arr = np.asarray([r["reach"] for r in heldout_arms["recovery"]], dtype=bool)
    ns_arr = np.asarray([r["reach"] for r in heldout_arms["K_nostoch"]], dtype=bool)
    gd_arr = np.asarray([r["reach"] for r in heldout_arms["gd"]], dtype=bool)
    sgd_arr = np.asarray([r["reach"] for r in heldout_arms["sgd"]], dtype=bool)
    mcnemar = _exact_mcnemar(rec_arr, ns_arr)

    r1_pass = bool(rec_arr.mean() >= 0.80 and (~gd_arr).mean() >= 0.80 and (~sgd_arr).mean() >= 0.80)
    r3_pass = bool(ns_arr.mean() <= 0.30 and mcnemar["exact_two_sided_p"] < 0.001)
    r6_pass = bool(k_basin["reach"])

    r2_per_panel = {}
    panel_verdicts = {}
    for pid, p_res in panels.items():
        ok = bool(p_res["recovery"]["reach"] and (not p_res["gd"]["reach"]) and (not p_res["sgd"]["reach"]))
        r2_per_panel[pid] = ok
        panel_verdicts[pid] = "recovery pass (considerable)" if (r1_pass and r3_pass and r6_pass and ok) else "recovery open"

    payload = {
        "prereg": "artifacts/etudes/papers/gsdr2026/fig2/recovery/PREREG_recovery.md",
        "code_sha": _git_sha(),
        "backend": _jax_backend(),
        "dtype": "float32",
        "n_iter": N_ITER,
        "radius": RADIUS,
        "start": list(START),
        "config": {
            "inner_lr": RECOVERY_LR,
            "inner_momentum": RECOVERY_MOM,
            "gsdr_kwargs": RECOVERY_KW,
            "gd_sgd_step": GD_SGD_STEP,
        },
        "heldout_summary": {arm: _summary(rows) for arm, rows in heldout_arms.items()},
        "mcnemar_recovery_vs_nostoch": mcnemar,
        "k_basin": k_basin,
        "shifted_diagnostic": shifted,
        "panels": panels,
        "criteria": {
            "R1_population_pass": r1_pass,
            "R2_per_panel_pass": r2_per_panel,
            "R3_nostoch_breaks_pass": r3_pass,
            "R6_k_basin_pass": r6_pass,
        },
        "panel_verdicts": panel_verdicts,
        "heldout_distances": {
            arm: [round(r["distance"], 5) for r in rows] for arm, rows in heldout_arms.items()
        },
    }
    out_file = args.out / "fig2_recovery_score.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_file}")
    print(json.dumps({"criteria": payload["criteria"], "panel_verdicts": panel_verdicts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
