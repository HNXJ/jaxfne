#!/usr/bin/env python3
"""Post-hoist GPU re-check of workload defaults and Model.tune(batch_candidates=True).

Preserves ``workload_defaults_0520.json`` untouched and writes an additive receipt
``workload_defaults_0520_posthoist.json`` covering:
1. Small-N CPU vs GPU crossover (reused directly from ``bench_workload_defaults_0520``).
2. Batched GPU throughput via ``Model.simulate_batch`` (reused).
3. ``record_v`` / ``record_sources`` trace-byte and wall-time trade-off (reused).
4. ``Model.tune(batch_candidates=True)`` vs ``batch_candidates=False`` end-to-end
   wall-clock timing, simulation-only breakdown, and exact numerical parity at
   B in (16, 64) on GPU (N=128, 200 ms, dt=0.5 ms, float32).

Run CPU and GPU halves in separate processes:
    JAX_PLATFORMS=cpu python bench_workload_defaults_0520_posthoist.py --part cpu --cpu-cache <tmp.json>
    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench_workload_defaults_0520_posthoist.py --part gpu --cpu-cache <tmp.json> --host-load-note "..." --host-load-snapshot-json <tmp.json>
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_JSON = BENCH_DIR / "workload_defaults_0520_posthoist.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_workload_defaults_0520 as base_bench  # noqa: E402
import jax  # noqa: E402

import jaxfne  # noqa: E402

assert "site-packages" not in jaxfne.__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne import (  # noqa: E402
    RuntimeConfig,
    Simulation,
    _JAXFNE_VERSION,
)
from jaxfne._model_simulate import _simulate_scalar_candidate_batch  # noqa: E402
from jaxfne.optim import propose_blackbox_candidates  # noqa: E402
from jaxfne.optim.core import _candidate_sim_seed, _resolve_optimizer  # noqa: E402

TUNE_BATCH_GRID = (16, 64)
TUNE_PARAMETER = "drive_gain"
TUNE_OPTIMIZER = "RANDOM_SEARCH"
TUNE_SEED = 7
TUNE_TARGET_RATE_HZ = 12.0
TUNE_WARMUP_RUNS = 1
TUNE_TIMED_RUNS = 3


def _git_head_sha() -> str:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _time_first_and_steady(fn, repeats: int = TUNE_TIMED_RUNS) -> tuple[float, float, list[float], Any]:
    t0 = time.perf_counter()
    first = fn()
    base_bench._block_tree(first)
    first_call_ms = (time.perf_counter() - t0) * 1000.0

    samples_ms: list[float] = []
    last = first
    for _ in range(repeats):
        t1 = time.perf_counter()
        last = fn()
        base_bench._block_tree(last)
        samples_ms.append((time.perf_counter() - t1) * 1000.0)
    return float(first_call_ms), float(statistics.median(samples_ms)), [float(x) for x in samples_ms], last


def _run_tune_batch_candidates_gpu() -> dict[str, Any]:
    n_neurons = base_bench.BATCH_N
    duration_ms = base_bench.CROSSOVER_DURATION_MS
    dt_ms = base_bench.CROSSOVER_DT_MS
    n_steps = int(round(duration_ms / dt_ms))
    bounds = (0.25, 4.0)
    obj = jaxfne.objective().loss("rate_loss", target=TUNE_TARGET_RATE_HZ, metric="spike_rate_hz_mean")
    spec = _resolve_optimizer(TUNE_OPTIMIZER)

    rt_serial = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="dense",
    )
    rt_batch = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=True,
        recurrent_backend="dense",
    )
    sim_serial = Simulation(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        seed=TUNE_SEED,
        record_sources=True,
        record_fields=False,
        runtime=rt_serial,
    )
    sim_batch = Simulation(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        seed=TUNE_SEED,
        record_sources=True,
        record_fields=False,
        runtime=rt_batch,
    )

    rows: list[dict[str, Any]] = []
    for n_cand in TUNE_BATCH_GRID:
        model_serial = base_bench._build_model(n_neurons)
        model_batch = base_bench._build_model(n_neurons)
        model_sim_only = base_bench._build_model(n_neurons)

        s_first, s_med, s_samples, res_serial = _time_first_and_steady(
            lambda m=model_serial, nc=n_cand: m.tune(
                obj,
                optimizer=TUNE_OPTIMIZER,
                steps=nc,
                seed=TUNE_SEED,
                simulation=sim_serial,
                parameter=TUNE_PARAMETER,
                bounds=bounds,
                batch_candidates=False,
            )
        )
        b_first, b_med, b_samples, res_batch = _time_first_and_steady(
            lambda m=model_batch, nc=n_cand: m.tune(
                obj,
                optimizer=TUNE_OPTIMIZER,
                steps=nc,
                seed=TUNE_SEED,
                simulation=sim_batch,
                parameter=TUNE_PARAMETER,
                bounds=bounds,
                batch_candidates=True,
            )
        )

        # Isolate _simulate_scalar_candidate_batch (vmap kernel + per-candidate Signals slicing)
        candidates = [
            float(c)
            for c in propose_blackbox_candidates(
                optimizer=spec,
                n_steps=n_cand,
                seed=TUNE_SEED,
                bounds=bounds,
            )
        ]
        cand_seeds = [int(_candidate_sim_seed(TUNE_SEED, 0, idx)) for idx in range(len(candidates))]
        sim_first, sim_med, sim_samples, _ = _time_first_and_steady(
            lambda m=model_sim_only, cs=candidates, ss=cand_seeds: _simulate_scalar_candidate_batch(
                m, sim_batch, TUNE_PARAMETER, cs, ss
            )
        )

        hist_s = res_serial.summary["candidate_history"]
        hist_b = res_batch.summary["candidate_history"]
        scores_s = np.asarray([float(h["score"]) for h in hist_s], dtype=np.float64)
        scores_b = np.asarray([float(h["score"]) for h in hist_b], dtype=np.float64)
        vals_s = [float(h["candidate_value"]) for h in hist_s]
        vals_b = [float(h["candidate_value"]) for h in hist_b]
        gates_s = [bool(h["all_gates_pass"]) for h in hist_s]
        gates_b = [bool(h["all_gates_pass"]) for h in hist_b]
        all_finite = bool(np.all(np.isfinite(scores_s)) and np.all(np.isfinite(scores_b)))
        max_abs_diff = float(np.max(np.abs(scores_b - scores_s)))
        best_score_diff = float(abs(float(res_batch.best_score) - float(res_serial.best_score)))

        rows.append(
            {
                "B": n_cand,
                "N": n_neurons,
                "n_steps": n_steps,
                "serial_candidate_batch_mode": res_serial.summary["candidate_batch_mode"],
                "batched_candidate_batch_mode": res_batch.summary["candidate_batch_mode"],
                "serial_first_call_ms": s_first,
                "serial_steady_median_ms": s_med,
                "serial_steady_samples_ms": s_samples,
                "serial_amortized_ms_per_candidate": float(s_med / n_cand),
                "batched_first_call_ms": b_first,
                "batched_steady_median_ms": b_med,
                "batched_steady_samples_ms": b_samples,
                "batched_amortized_ms_per_candidate": float(b_med / n_cand),
                "batched_simulate_only_first_call_ms": sim_first,
                "batched_simulate_only_steady_median_ms": sim_med,
                "batched_simulate_only_steady_samples_ms": sim_samples,
                "eval_overhead_est_ms": float(max(0.0, b_med - sim_med)),
                "speedup_steady_batched_vs_serial": float(s_med / b_med) if b_med > 0 else 0.0,
                "speedup_first_call_batched_vs_serial": float(s_first / b_first) if b_first > 0 else 0.0,
                "parity": {
                    "n_candidates_compared": len(hist_s),
                    "candidate_values_exact_equal": vals_s == vals_b,
                    "all_gates_pass_exact_equal": gates_s == gates_b,
                    "all_scores_finite": all_finite,
                    "best_parameter_serial": float(res_serial.summary["best_parameter_value"]),
                    "best_parameter_batched": float(res_batch.summary["best_parameter_value"]),
                    "best_parameter_equal": bool(
                        res_serial.summary["best_parameter_value"] == res_batch.summary["best_parameter_value"]
                    ),
                    "best_score_serial": float(res_serial.best_score),
                    "best_score_batched": float(res_batch.best_score),
                    "best_score_abs_diff": best_score_diff,
                    "max_abs_candidate_score_diff": max_abs_diff,
                    "candidate_scores_allclose_1e6": bool(np.allclose(scores_b, scores_s, rtol=1e-6, atol=1e-6)),
                },
            }
        )

    return {
        "api": "Model.tune",
        "N": n_neurons,
        "duration_ms": duration_ms,
        "dt_ms": dt_ms,
        "n_steps": n_steps,
        "dtype": "float32",
        "recurrent_backend": "dense",
        "record_sources": True,
        "record_fields": False,
        "parameter": TUNE_PARAMETER,
        "bounds": list(bounds),
        "optimizer": TUNE_OPTIMIZER,
        "seed": TUNE_SEED,
        "objective_metric": "spike_rate_hz_mean",
        "objective_target_hz": TUNE_TARGET_RATE_HZ,
        "warmup_runs": TUNE_WARMUP_RUNS,
        "timed_runs": TUNE_TIMED_RUNS,
        "timing_note": (
            "first_call_ms measures the first invocation on a fresh Model instance after earlier "
            "benchmark sections may have warmed module-level hoisted scan kernels; the jax.vmap "
            "wrapper compiles once per batch size B. steady_median_ms is the median of 3 timed "
            "calls after that warmup call."
        ),
        "rows": rows,
    }


def _validate_host_load_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    allowed_keys = {
        "active_jobs",
        "active_ram_gib",
        "active_cpus",
        "active_vram_gib",
        "host_ram_avail_gib",
        "host_ram_total_gib",
        "host_cpus",
        "gpu_vram_free_gib",
        "gpu_vram_total_gib",
        "exclusive_lock_state",
        "queue_state",
    }
    extra = sorted(set(snap) - allowed_keys)
    missing = sorted(allowed_keys - set(snap))
    if extra or missing:
        raise ValueError(f"Invalid host_load_snapshot keys (extra={extra}, missing={missing})")
    for k, v in snap.items():
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            raise ValueError(f"Non-finite host_load_snapshot value for {k}: {v!r}")
    return snap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--cpu-cache", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--host-load-note", type=str, default="")
    parser.add_argument("--host-load-snapshot-json", type=Path, default=None)
    args = parser.parse_args()

    if args.part == "cpu":
        backend = jax.default_backend()
        if backend != "cpu":
            raise RuntimeError(f"Expected CPU backend for --part cpu, got {backend!r}")
        cpu_data = base_bench._run_small_n_benchmark("cpu", include_arrays=True)
        args.cpu_cache.parent.mkdir(parents=True, exist_ok=True)
        args.cpu_cache.write_text(
            json.dumps(cpu_data, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote CPU benchmark cache: {len(cpu_data['rows'])} rows")
        return

    backend = jax.default_backend()
    if backend != "gpu":
        raise RuntimeError(f"Expected GPU backend for --part gpu, got {backend!r}")
    if not args.host_load_note.strip():
        raise ValueError("--host-load-note is required for --part gpu")
    if args.host_load_snapshot_json is None:
        raise ValueError("--host-load-snapshot-json is required for --part gpu")

    snapshot = _validate_host_load_snapshot(
        json.loads(args.host_load_snapshot_json.read_text(encoding="utf-8"))
    )
    cpu_data = json.loads(args.cpu_cache.read_text(encoding="utf-8"))
    gpu_small_n = base_bench._run_small_n_benchmark("gpu", include_arrays=True)
    crossover = base_bench._merge_crossover(cpu_data, gpu_small_n)
    batched = base_bench._run_batched_gpu()
    record_flags = base_bench._run_record_flags_gpu()
    tune_batch = _run_tune_batch_candidates_gpu()

    payload = {
        "schema": "jaxfne_workload_defaults_0520_posthoist_v1",
        "base_commit": _git_head_sha(),
        "jaxfne_version": _JAXFNE_VERSION,
        "jax_version": jax.__version__,
        "jax_default_matmul_precision": os.environ.get("JAX_DEFAULT_MATMUL_PRECISION", "default"),
        "device": gpu_small_n["device"],
        "cpu_device": cpu_data["device"],
        "host_load_note": args.host_load_note.strip(),
        "host_load_snapshot": snapshot,
        "defaults_changed": False,
        "small_n_crossover": crossover,
        "batched_gpu_throughput": batched,
        "record_flags_tradeoff": record_flags,
        "tune_batch_candidates": tune_batch,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote post-hoist GPU benchmark JSON: {args.out_json.name} "
        f"(jax={jax.__version__}, jaxfne={_JAXFNE_VERSION}, base={payload['base_commit'][:8]})"
    )


if __name__ == "__main__":
    main()
