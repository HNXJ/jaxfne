"""Fig. 2: GSDR, GD and SGD on the noisy Rastrigin function (criteria: ../fig2/PREREG_fig2.md, draft).

The optimizers are the ones in ``jaxfne.optim``; only the test function and the loop are local.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

PANEL_SEEDS = {"2A": 101, "2B": 102, "2C": 103}
POP = tuple(range(1000, 1100))
SENS = tuple(range(1000, 1030))
START = (-4.0, -3.9)
N_ITER = 1000
RADIUS = 0.5
FIGURE_GD_END = (-2.85, -2.7)

_FN = None


def _fn():
    """Jitted (value, gradient) of F, built once per process."""
    global _FN
    if _FN is None:
        import jax
        import jax.numpy as jnp

        def f(x, eta):
            return 2.0 * eta * x[0] * x[1] + jnp.sum(x ** 2 - 2.0 * jnp.cos(2.0 * jnp.pi * x))

        _FN = jax.jit(jax.value_and_grad(f))
    return _FN


def run(task):
    """One run. ``task``: (arm, seed, settings). Returns the end point and distances."""
    import jax
    import jax.numpy as jnp
    import optax

    import jaxfne
    from jaxfne.optim import gsdr_transform, step_gsgd_transform
    from jaxfne.optim.gsdr import gsdr_mcdp_transform

    assert "site-packages" not in jaxfne.__file__
    arm, seed, cfg = task
    key = jax.random.PRNGKey(seed)
    noise = np.asarray(jax.random.uniform(jax.random.fold_in(key, 0), (N_ITER,)))
    opt_keys = jax.vmap(lambda t: jax.random.fold_in(jax.random.fold_in(key, 1), t))(jnp.arange(N_ITER))
    opt_keys = np.asarray(opt_keys)
    x = jnp.asarray(cfg.get("start", START), dtype=jnp.float32)
    value_grad = _fn()
    offset = cfg.get("offset", 4.0)
    if arm == "gsdr":
        kw = dict(cfg.get("kw", {}))
        lr, mom = cfg.get("inner", (0.1, 0.4))
        tx = gsdr_mcdp_transform(inner_optimizer=optax.sgd(lr, momentum=mom or None), **kw)
        state = tx.init(x)
        ones = jnp.ones(2, dtype=jnp.float32)
    elif arm == "gsdr_core":
        tx = gsdr_transform()
        state = tx.init(x)
    xs = np.empty((N_ITER, 2))
    best, best_x = np.inf, np.asarray(x)
    for t in range(N_ITER):
        eta = 0.5 if cfg.get("eta_fixed") else noise[t]
        if arm == "gd":
            eta = 0.5
        value, grad = value_grad(x, eta)
        loss = float(value) + offset
        if loss < best:
            best, best_x = loss, np.asarray(x)
        if arm in ("gd", "sgd"):
            x, _ = step_gsgd_transform(x, grad, None, {"eta": cfg.get("step", 0.01)})
        elif arm == "gsdr":
            upd, state = tx.update(grad, state, x, loss=loss, key=jnp.asarray(opt_keys[t]), mcdp=ones)
            x = x + upd
        else:
            upd, state = tx.update(grad, state, x, key=jnp.asarray(opt_keys[t]), loss=loss)
            x = x + upd
        if cfg.get("clip"):
            x = jnp.clip(x, -5.0, 5.0)
        xs[t] = np.asarray(x)
    dist = np.sqrt((xs ** 2).sum(axis=1))
    inside = np.flatnonzero(dist <= RADIUS)
    end = xs[-1]
    out = {"end": [float(end[0]), float(end[1])], "distance": float(dist[-1]),
           "reach": bool(dist[-1] <= RADIUS), "ever_inside": bool(inside.size),
           "first_inside_iter": int(inside[0]) + 1 if inside.size else None,
           "best_loss_point_distance": float(np.linalg.norm(best_x)),
           "distance_to_figure_gd_end": float(np.linalg.norm(end - np.asarray(FIGURE_GD_END)))}
    if arm == "gsdr":
        out["a_final"] = float(state[0].a)
        out["n_reverts"] = int(state[0].reset_counter)
    return out


def sensitivity_settings():
    table = {}
    for step in (0.001, 0.003, 0.02, 0.05, 0.1):
        for arm in ("gd", "sgd"):
            table[f"{arm} step {step}"] = (arm, {"step": step})
    gsdr = {
        "inner step 0.01": {"inner": (0.01, 0.4)}, "inner step 0.03": {"inner": (0.03, 0.4)},
        "momentum 0": {"inner": (0.1, 0.0)},
        "C 1.5": {"kw": {"deselection_threshold": 1.5}}, "C 2": {"kw": {"deselection_threshold": 2.0}},
        "C 10": {"kw": {"deselection_threshold": 10.0}},
        "checkpoint 10": {"kw": {"checkpoint_n": 10}}, "checkpoint 50": {"kw": {"checkpoint_n": 50}},
        "scale 0": {"kw": {"stochastic_scale": 0.0}}, "scale 0.1": {"kw": {"stochastic_scale": 0.1}},
        "scale 0.3": {"kw": {"stochastic_scale": 0.3}}, "scale 3": {"kw": {"stochastic_scale": 3.0}},
        "a fixed 0.5": {"kw": {"a_init": 0.5, "a_dynamic": False}},
        "a fixed 1": {"kw": {"a_init": 1.0, "a_dynamic": False}},
        "a from 0.5": {"kw": {"a_init": 0.5}}, "a from 1": {"kw": {"a_init": 1.0}},
        "no offset": {"offset": 0.0}, "eta 0.5": {"eta_fixed": True},
    }
    for name, cfg in gsdr.items():
        table[f"gsdr {name}"] = ("gsdr", cfg)
    for name, cfg in {"start (-4.1,-3.7)": {"start": (-4.1, -3.7)}, "start (-3.8,-4.1)": {"start": (-3.8, -4.1)},
                      "clipped": {"clip": True}}.items():
        for arm in ("gsdr", "gd", "sgd"):
            table[f"{arm} {name}"] = (arm, cfg)
    return table


K1 = {"kw": {"stochastic_scale": 0.0}, "inner": (0.01, 0.0)}


def shares(results):
    d = [r["distance"] for r in results]
    return {"n": len(results), "reach_share": float(np.mean([r["reach"] for r in results])),
            "ever_inside_share": float(np.mean([r["ever_inside"] for r in results])),
            "median_distance": float(np.median(d)),
            "median_distance_to_figure_gd_end": float(np.median([r["distance_to_figure_gd_end"] for r in results]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "fig2_score.json"))
    a = ap.parse_args()
    import jax

    sha = subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    out = {"criteria": "PREREG_fig2.md (draft, not owner-signed)", "code_sha": sha, "jax": jax.__version__,
           "panels": {}, "population": {}, "controls": {}, "also": {}, "sensitivity": {}}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        def many(arm, seeds, cfg):
            return pool.map(run, [(arm, s, cfg) for s in seeds], chunksize=1)

        for panel, seed in PANEL_SEEDS.items():
            out["panels"][panel] = {arm: many(arm, [seed], {})[0] for arm in ("gsdr", "gd", "sgd")}
            print(panel, {k: (v["reach"], round(v["distance"], 3)) for k, v in out["panels"][panel].items()},
                  flush=True)
        pop = {arm: many(arm, POP, {}) for arm in ("gsdr", "gd", "sgd")}
        out["population"] = {arm: shares(r) for arm, r in pop.items()}
        out["population_gsdr_runs"] = {str(s): r for s, r in zip(POP, pop["gsdr"])}
        print("population", out["population"], flush=True)
        out["controls"]["K1"] = shares(many("gsdr", POP, K1))
        k2 = many("gd", [0], {"start": (0.3, 0.3)})[0]
        out["controls"]["K2"] = k2
        out["also"]["gsdr_transform"] = shares(many("gsdr_core", POP, {}))
        print("controls", out["controls"], "core", out["also"], flush=True)
        for name, (arm, cfg) in sensitivity_settings().items():
            out["sensitivity"][name] = shares(many(arm, SENS, cfg))
            print(name, out["sensitivity"][name]["reach_share"],
                  round(out["sensitivity"][name]["median_distance"], 3), flush=True)

    p = out["population"]
    p_ok = bool(p["gsdr"]["reach_share"] >= 0.8 and 1 - p["gd"]["reach_share"] >= 0.8
                and 1 - p["sgd"]["reach_share"] >= 0.8)
    out["P"] = "pass" if p_ok else "fail"
    out["verdicts"] = {}
    for panel, r in out["panels"].items():
        hits = int(r["gsdr"]["reach"]) + int(not r["gd"]["reach"] and not r["sgd"]["reach"])
        verdict = ("fail", "partial", "pass")[hits]
        out["verdicts"][panel] = "partial" if (verdict == "pass" and not p_ok) else verdict
    out["controls_ok"] = {"K1": out["controls"]["K1"]["reach_share"] <= 0.05,
                          "K2": out["controls"]["K2"]["reach"]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("P", out["P"], out["verdicts"], out["controls_ok"])


if __name__ == "__main__":
    main()
