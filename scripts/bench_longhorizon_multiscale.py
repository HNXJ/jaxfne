#!/usr/bin/env python3
"""Smoke benchmark for continuous non-reset integration.

Streams an AdEx run of ``--duration-s`` in chunks and reports time and RSS.
Separately, a fixed 200-step STDP run (independent of ``--duration-s``) reports
whether its weights moved and how far float32 and float64 weights differ.

Usage:
    python scripts/bench_longhorizon_multiscale.py --duration-s 200 --chunk-s 20 --n-neurons 32 --backend cpu
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _rss_mib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration-s", type=float, default=200.0)
    ap.add_argument("--chunk-s", type=float, default=20.0)
    ap.add_argument("--n-neurons", type=int, default=32)
    ap.add_argument("--dt-ms", type=float, default=1.0)
    ap.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = ap.parse_args()

    # Apply requested backend before importing/initializing JAX.
    os.environ["JAX_PLATFORMS"] = args.backend

    import jax
    import jax.numpy as jnp

    actual_backend = jax.default_backend()
    if actual_backend != args.backend:
        raise RuntimeError(f"Requested backend {args.backend!r} but JAX initialized {actual_backend!r}")

    import jaxfne as jtfne
    from jaxfne.emitters_adex import simulate_adex_chunks

    cfg = (
        jtfne.configuration()
        .network(name="V1_bench", n=args.n_neurons, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_e",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=0.25,
            weight=35.0,
            mechanism="AMPA",
            delay_ms=1.0,
        )
    )
    model = jtfne.construct(cfg)
    sim = jtfne.simulation(
        duration_ms=args.duration_s * 1000.0,
        dt_ms=args.dt_ms,
        poisson_drive={
            "n_sources": 4,
            "rate_hz": 250.0,
            "weight_nS": 2.5,
            "mechanism": "AMPA",
            "target_cell_types": ["E", "PV"],
            "delay_ms": 1.0,
            "seed": 13,
        },
    )
    chunk_steps = max(1, int(round(args.chunk_s * 1000.0 / args.dt_ms)))

    rss_start = _rss_mib()
    rss_peak = rss_start
    total_spikes = 0
    t0 = time.perf_counter()
    for ch in simulate_adex_chunks(model, sim, chunk_steps=chunk_steps, record_v=False):
        total_spikes += int(np.sum(ch["spikes"]))
        rss_peak = max(rss_peak, _rss_mib())
    wall_s = time.perf_counter() - t0

    # Fixed 200-step STDP run, float32 vs float64; --duration-s does not reach it.
    _, exc_mask, inh_mask, W = jtfne.make_ei_cloud_network(min(12, args.n_neurons), seed=7)
    n_stdp = W.shape[0]
    rng = np.random.default_rng(7)
    stim_np = rng.uniform(4.0, 14.0, size=(200, n_stdp))

    def _run_stdp(dtype):
        inp = {
            "v_init": jnp.full(n_stdp, -65.0, dtype=dtype),
            "u_init": jnp.zeros(n_stdp, dtype=dtype),
            "s_init": jnp.zeros(n_stdp, dtype=dtype),
            "stdp_state": jtfne.STDPState(
                W=jnp.asarray(W, dtype=dtype),
                trace_pre=jnp.zeros(n_stdp, dtype=dtype),
                trace_post=jnp.zeros(n_stdp, dtype=dtype),
            ),
            "stim_drive": jnp.asarray(stim_np, dtype=dtype),
            "noise": jnp.zeros((200, n_stdp), dtype=dtype),
            "solver_config": jtfne.SolverConfig(method="euler", dt=0.5),
            "plasticity_config": jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012),
            "plasticity_scale": 0.1,
            "exc_mask": exc_mask,
            "inh_mask": inh_mask,
            "a": jnp.full(n_stdp, 0.02, dtype=dtype),
            "b": jnp.full(n_stdp, 0.2, dtype=dtype),
            "c": jnp.full(n_stdp, -65.0, dtype=dtype),
            "d": jnp.full(n_stdp, 8.0, dtype=dtype),
        }
        (_, _, _, st), _ = jtfne.run_stdp_stream(**inp, chunk_size_ms=100.0, downsample_factor=10)
        return np.asarray(st.W)

    w32 = _run_stdp(jnp.float32)
    with jax.enable_x64():
        w64 = _run_stdp(jnp.float64)

    delta_w = float(np.max(np.abs(w32 - np.asarray(W, dtype=np.float32))))
    out = {
        "backend": jax.default_backend(),
        "requested_backend": args.backend,
        "duration_s": args.duration_s,
        "chunk_s": args.chunk_s,
        "n_neurons": args.n_neurons,
        "dt_ms": args.dt_ms,
        "total_spikes": total_spikes,
        "wall_s": round(wall_s, 3),
        "sim_s_per_wall_s": round(args.duration_s / max(wall_s, 1e-9), 3),
        "rss_start_mib": round(rss_start, 2),
        "rss_peak_mib": round(rss_peak, 2),
        "rss_delta_mib": round(rss_peak - rss_start, 2),
        "stdp_200_step_w_unchanged": delta_w == 0.0,
        "stdp_200_step_max_abs_w_f32_vs_f64": round(float(np.max(np.abs(w64 - w32))), 8),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
