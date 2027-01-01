#!/usr/bin/env python3
"""Block A.3: Reproduce soft-rate 1/dt scaling, nonzero rest bias, float32 hardcoding,
and stochastic winner-selection bias in Model.tune / _run_agsdr_optimization_loop.

Run BEFORE applying Block D.2 repairs to preserve exact red-first evidence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import jaxfne as jtfne  # noqa: E402
from jaxfne._model_evaluate import _evaluate_soft_rate_targets  # noqa: E402
from jaxfne.optim.core import _run_agsdr_optimization_loop  # noqa: E402

_jaxfne_file = getattr(jtfne, "__file__", None)
if _jaxfne_file is None or "site-packages" in _jaxfne_file or "dist-packages" in _jaxfne_file:
    raise RuntimeError(
        f"P-025: jaxfne resolved outside repo / site-packages ({_jaxfne_file!r})"
    )


def audit_soft_rate() -> dict[str, Any]:
    duration_ms = 50.0
    threshold = -45.0
    temperature = 5.0
    groups = {"E": [0, 1, 2, 3]}
    targets = {"E": 10.0}
    dt_rows = []
    for dt_ms in (1.0, 0.5, 0.2, 0.1, 0.05):
        n_steps = int(round(duration_ms / dt_ms))
        v_rest_f64 = jnp.full((n_steps, 4), -65.0, dtype=jnp.float64)
        loss = _evaluate_soft_rate_targets(
            V_m=v_rest_f64,
            groups=groups,
            targets_hz=targets,
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            threshold=threshold,
            temperature=temperature,
        )
        # Reconstruct soft_rate_hz directly from normalized MSE: loss = ((r - 10) / 10)^2 for r > 10
        soft_spikes = jax.nn.sigmoid((v_rest_f64 - threshold) / temperature)
        implied_rate_hz = float(jnp.sum(soft_spikes) / ((duration_ms / 1000.0) * 4))
        dt_rows.append({
            "dt_ms": dt_ms,
            "n_steps": n_steps,
            "input_dtype": str(v_rest_f64.dtype),
            "output_loss_dtype": str(loss.dtype),
            "rest_implied_soft_rate_hz": implied_rate_hz,
            "rest_loss": float(loss),
        })

    # Real spiking model (izhikevich) minimum check across dt_ms
    cfg = (
        jtfne.configuration()
        .network(n=20, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    model = jtfne.construct(cfg)
    spiking_dt_rows = []
    for dt_ms in (0.5, 0.2, 0.1):
        sim = jtfne.simulation(duration_ms=50.0, dt_ms=dt_ms, seed=0)
        sig = model.simulate(sim)
        loss = _evaluate_soft_rate_targets(
            V_m=sig.V_m,
            groups={"all": list(range(20))},
            targets_hz={"all": 15.0},
            duration_ms=50.0,
            dt_ms=dt_ms,
        )
        hard_rate = float(jnp.sum(sig.spikes) / ((50.0 / 1000.0) * 20))
        spiking_dt_rows.append({
            "dt_ms": dt_ms,
            "hard_rate_hz": hard_rate,
            "soft_loss": float(loss),
            "loss_dtype": str(loss.dtype),
        })

    return {
        "rest_minus65mV_dt_sweep": dt_rows,
        "ratio_dt005_over_dt10": float(
            dt_rows[-1]["rest_implied_soft_rate_hz"] / max(dt_rows[0]["rest_implied_soft_rate_hz"], 1e-12)
        ),
        "all_outputs_downcast_to_float32": all(r["output_loss_dtype"] == "float32" for r in dt_rows),
        "spiking_izhikevich_dt_sweep": spiking_dt_rows,
    }


def audit_winner_selection_bias() -> dict[str, Any]:
    """Null flat-mean noisy objective: f(theta) = 10.0 + N(0, 1.0), 48 evals (6 gen x 8 pop)."""
    true_mu = 10.0
    tau = 1.0
    n_reps = 20
    reported_bests = []
    reeval_means = []
    for rep in range(n_reps):
        eval_rng = np.random.default_rng(91000 + rep)
        fresh_rng = np.random.default_rng(92000 + rep)

        def _noisy_eval(_theta: dict[str, float]) -> float:
            return float(true_mu + eval_rng.normal(0.0, tau))

        out = _run_agsdr_optimization_loop(
            evaluate_fn=_noisy_eval,
            parameter_bounds={"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
            n_generations=6,
            n_population=8,
            seed=9100 + rep,
        )
        reported_bests.append(float(out["best_score"]))
        # Independent fresh-seed re-evaluation (mean of 16 draws at winner)
        reeval_means.append(float(np.mean(true_mu + fresh_rng.normal(0.0, tau, size=16))))

    rep_arr = np.asarray(reported_bests, dtype=np.float64)
    ree_arr = np.asarray(reeval_means, dtype=np.float64)
    return {
        "true_mean": true_mu,
        "noise_std_tau": tau,
        "n_evals_per_run": 48,
        "n_replicates": n_reps,
        "mean_reported_best_score": float(np.mean(rep_arr)),
        "sd_reported_best_score": float(np.std(rep_arr, ddof=1)),
        "mean_selection_bias": float(np.mean(rep_arr - true_mu)),
        "mean_fresh_reeval_score": float(np.mean(ree_arr)),
        "mean_optimism_gap": float(np.mean(ree_arr - rep_arr)),
    }


def main() -> None:
    report = {
        "schema_version": "block_a3_tune_math_defects_pre_fix_v1",
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "soft_rate_audit": audit_soft_rate(),
        "winner_selection_bias_audit": audit_winner_selection_bias(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
