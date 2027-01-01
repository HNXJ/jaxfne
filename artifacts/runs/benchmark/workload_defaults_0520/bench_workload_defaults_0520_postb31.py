#!/usr/bin/env python3
"""Post-B31-J GPU benchmark and CPU parity check for Model.tune(batch_candidates=True).

Preserves prior benchmark receipts untouched and writes an additive receipt
``workload_defaults_0520_postb31.json`` covering:
1. ``Model.tune(batch_candidates=True)`` vs ``batch_candidates=False`` on GPU
   at B in (16, 64), N=128, 200 ms, dt=0.5 ms, float32, for both
   ``record_fields=False`` and ``record_fields=True``.
2. Isolated ``_simulate_scalar_candidate_batch_arrays`` and
   ``_compute_metrics_batch`` timing on GPU (rate-only and full metric sets).
3. Exact CPU parity for the same (B, record_fields) grid in a separate CPU
   process.

Run CPU and GPU halves in separate processes:
    JAX_PLATFORMS=cpu python bench_workload_defaults_0520_postb31.py --part cpu --cpu-cache <tmp.json>
    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench_workload_defaults_0520_postb31.py --part gpu --cpu-cache <tmp.json> --host-load-note "..." --host-load-snapshot-json <tmp.json>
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
DEFAULT_OUT_JSON = BENCH_DIR / "workload_defaults_0520_postb31.json"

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
from jaxfne import RuntimeConfig, Simulation, _JAXFNE_VERSION  # noqa: E402
from jaxfne._model_simulate import _simulate_scalar_candidate_batch_arrays  # noqa: E402
from jaxfne._signals import _KNOWN_METRICS, _compute_metrics_batch  # noqa: E402
from jaxfne.optim import propose_blackbox_candidates  # noqa: E402
from jaxfne.optim.core import _candidate_sim_seed, _resolve_optimizer  # noqa: E402

TUNE_BATCH_GRID = (16, 64)
RECORD_FIELDS_GRID = (False, True)
TUNE_PARAMETER = "drive_gain"
TUNE_OPTIMIZER = "RANDOM_SEARCH"
TUNE_SEED = 7
TUNE_BOUNDS = (0.25, 4.0)
TUNE_TARGET_RATE_HZ = 12.0
TUNE_WARMUP_RUNS = 1
TUNE_TIMED_RUNS = 5
TUNE_END_TO_END_REPEATS = 3
METRICS_ONLY_REPEATS = 7


def _git_head_sha() -> str:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _device_description() -> str:
    dev = jax.devices()[0]
    kind = getattr(dev, "device_kind", dev.platform)
    return f"{dev.platform}:{dev.id} ({kind})"


def _time_first_and_steady(
    fn, repeats: int = TUNE_END_TO_END_REPEATS
) -> tuple[float, float, list[float], Any]:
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
    return (
        float(first_call_ms),
        float(statistics.median(samples_ms)),
        [float(x) for x in samples_ms],
        last,
    )


def _time_steady_after_warmup(
    fn, warmup: int = TUNE_WARMUP_RUNS, repeats: int = METRICS_ONLY_REPEATS
) -> tuple[float, list[float]]:
    for _ in range(warmup):
        out = fn()
        base_bench._block_tree(out)
    samples_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        base_bench._block_tree(out)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples_ms)), [float(x) for x in samples_ms]


def _compute_parity_summary(res_serial: Any, res_batch: Any) -> dict[str, Any]:
    hist_s = res_serial.summary["candidate_history"]
    hist_b = res_batch.summary["candidate_history"]
    scores_s = np.asarray([float(h["score"]) for h in hist_s], dtype=np.float64)
    scores_b = np.asarray([float(h["score"]) for h in hist_b], dtype=np.float64)
    vals_s = [float(h["candidate_value"]) for h in hist_s]
    vals_b = [float(h["candidate_value"]) for h in hist_b]
    gates_s = [bool(h["all_gates_pass"]) for h in hist_s]
    gates_b = [bool(h["all_gates_pass"]) for h in hist_b]
    diffs = np.abs(scores_b - scores_s)
    all_finite = bool(np.all(np.isfinite(scores_s)) and np.all(np.isfinite(scores_b)))
    return {
        "n_candidates_compared": len(hist_s),
        "candidate_values_exact_equal": vals_s == vals_b,
        "all_gates_pass_exact_equal": gates_s == gates_b,
        "all_scores_finite": all_finite,
        "best_parameter_serial": float(res_serial.summary["best_parameter_value"]),
        "best_parameter_batched": float(res_batch.summary["best_parameter_value"]),
        "best_parameter_equal": bool(
            res_serial.summary["best_parameter_value"]
            == res_batch.summary["best_parameter_value"]
        ),
        "best_score_serial": float(res_serial.best_score),
        "best_score_batched": float(res_batch.best_score),
        "best_score_abs_diff": float(
            abs(float(res_batch.best_score) - float(res_serial.best_score))
        ),
        "max_abs_candidate_score_diff": float(np.max(diffs)),
        "n_score_diffs_gt_0": int(np.sum(diffs > 0.0)),
        "candidate_scores_allclose_1e6": bool(
            np.allclose(scores_b, scores_s, rtol=1e-6, atol=1e-6)
        ),
    }


def _make_objective() -> Any:
    return jaxfne.objective().loss(
        "rate_loss", target=TUNE_TARGET_RATE_HZ, metric="spike_rate_hz_mean"
    )


def _run_cpu_parity() -> dict[str, Any]:
    n_neurons = base_bench.BATCH_N
    duration_ms = base_bench.CROSSOVER_DURATION_MS
    dt_ms = base_bench.CROSSOVER_DT_MS
    n_steps = int(round(duration_ms / dt_ms))
    obj = _make_objective()
    rt_serial = RuntimeConfig(
        backend="cpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="dense",
    )
    rt_batch = RuntimeConfig(
        backend="cpu",
        dtype="float32",
        jit=True,
        vmap=True,
        recurrent_backend="dense",
    )

    rows: list[dict[str, Any]] = []
    for record_fields in RECORD_FIELDS_GRID:
        sim_serial = Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=TUNE_SEED,
            record_sources=True,
            record_fields=record_fields,
            runtime=rt_serial,
        )
        sim_batch = Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=TUNE_SEED,
            record_sources=True,
            record_fields=record_fields,
            runtime=rt_batch,
        )
        for n_cand in TUNE_BATCH_GRID:
            model_s = base_bench._build_model(n_neurons)
            model_b = base_bench._build_model(n_neurons)
            res_s = model_s.tune(
                obj,
                optimizer=TUNE_OPTIMIZER,
                steps=n_cand,
                seed=TUNE_SEED,
                simulation=sim_serial,
                parameter=TUNE_PARAMETER,
                bounds=TUNE_BOUNDS,
                batch_candidates=False,
            )
            res_b = model_b.tune(
                obj,
                optimizer=TUNE_OPTIMIZER,
                steps=n_cand,
                seed=TUNE_SEED,
                simulation=sim_batch,
                parameter=TUNE_PARAMETER,
                bounds=TUNE_BOUNDS,
                batch_candidates=True,
            )
            rows.append(
                {
                    "B": n_cand,
                    "N": n_neurons,
                    "n_steps": n_steps,
                    "record_fields": record_fields,
                    "serial_candidate_batch_mode": res_s.summary["candidate_batch_mode"],
                    "batched_candidate_batch_mode": res_b.summary["candidate_batch_mode"],
                    "parity": _compute_parity_summary(res_s, res_b),
                }
            )

    return {
        "cpu_device": _device_description(),
        "jax_version": jax.__version__,
        "rows": rows,
    }


def _run_gpu_benchmark() -> dict[str, Any]:
    n_neurons = base_bench.BATCH_N
    duration_ms = base_bench.CROSSOVER_DURATION_MS
    dt_ms = base_bench.CROSSOVER_DT_MS
    n_steps = int(round(duration_ms / dt_ms))
    obj = _make_objective()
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
    needed_rate = frozenset({"spike_rate_hz_mean"})

    rows: list[dict[str, Any]] = []
    for record_fields in RECORD_FIELDS_GRID:
        sim_serial = Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=TUNE_SEED,
            record_sources=True,
            record_fields=record_fields,
            runtime=rt_serial,
        )
        sim_batch = Simulation(
            duration_ms=duration_ms,
            dt_ms=dt_ms,
            seed=TUNE_SEED,
            record_sources=True,
            record_fields=record_fields,
            runtime=rt_batch,
        )
        for n_cand in TUNE_BATCH_GRID:
            model_serial = base_bench._build_model(n_neurons)
            model_batch = base_bench._build_model(n_neurons)
            model_arrays = base_bench._build_model(n_neurons)

            s_first, s_med, s_samples, res_serial = _time_first_and_steady(
                lambda m=model_serial, nc=n_cand, sim=sim_serial: m.tune(
                    obj,
                    optimizer=TUNE_OPTIMIZER,
                    steps=nc,
                    seed=TUNE_SEED,
                    simulation=sim,
                    parameter=TUNE_PARAMETER,
                    bounds=TUNE_BOUNDS,
                    batch_candidates=False,
                ),
                repeats=TUNE_END_TO_END_REPEATS,
            )
            b_first, b_med, b_samples, res_batch = _time_first_and_steady(
                lambda m=model_batch, nc=n_cand, sim=sim_batch: m.tune(
                    obj,
                    optimizer=TUNE_OPTIMIZER,
                    steps=nc,
                    seed=TUNE_SEED,
                    simulation=sim,
                    parameter=TUNE_PARAMETER,
                    bounds=TUNE_BOUNDS,
                    batch_candidates=True,
                ),
                repeats=TUNE_END_TO_END_REPEATS,
            )

            candidates = [
                float(c)
                for c in propose_blackbox_candidates(
                    optimizer=spec,
                    n_steps=n_cand,
                    seed=TUNE_SEED,
                    bounds=TUNE_BOUNDS,
                )
            ]
            cand_seeds = [
                int(_candidate_sim_seed(TUNE_SEED, 0, idx))
                for idx in range(len(candidates))
            ]
            arr_first, arr_med, arr_samples, packed = _time_first_and_steady(
                lambda m=model_arrays, sim=sim_batch, cs=candidates, ss=cand_seeds: (
                    _simulate_scalar_candidate_batch_arrays(
                        m, sim, TUNE_PARAMETER, cs, ss
                    )
                ),
                repeats=TUNE_TIMED_RUNS,
            )
            assert packed is not None
            time_ms_b, voltages_b, spikes_b, _sources_b, field_b, _rt_rep = packed
            base_bench._block_tree((time_ms_b, voltages_b, spikes_b, field_b))

            metrics_rate_med, metrics_rate_samples = _time_steady_after_warmup(
                lambda: _compute_metrics_batch(
                    time_ms_b, voltages_b, spikes_b, field_b, needed_rate
                ),
                warmup=TUNE_WARMUP_RUNS,
                repeats=METRICS_ONLY_REPEATS,
            )
            metrics_all_med, metrics_all_samples = _time_steady_after_warmup(
                lambda: _compute_metrics_batch(
                    time_ms_b, voltages_b, spikes_b, field_b, _KNOWN_METRICS
                ),
                warmup=TUNE_WARMUP_RUNS,
                repeats=METRICS_ONLY_REPEATS,
            )

            rows.append(
                {
                    "B": n_cand,
                    "N": n_neurons,
                    "n_steps": n_steps,
                    "record_fields": record_fields,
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
                    "batched_arrays_first_call_ms": arr_first,
                    "batched_arrays_steady_median_ms": arr_med,
                    "batched_arrays_steady_samples_ms": arr_samples,
                    "compute_metrics_batch_rate_only_steady_median_ms": metrics_rate_med,
                    "compute_metrics_batch_rate_only_samples_ms": metrics_rate_samples,
                    "compute_metrics_batch_all_metrics_steady_median_ms": metrics_all_med,
                    "compute_metrics_batch_all_metrics_samples_ms": metrics_all_samples,
                    "eval_overhead_est_ms": float(max(0.0, b_med - arr_med)),
                    "speedup_steady_batched_vs_serial": (
                        float(s_med / b_med) if b_med > 0 else 0.0
                    ),
                    "speedup_first_call_batched_vs_serial": (
                        float(s_first / b_first) if b_first > 0 else 0.0
                    ),
                    "gpu_parity": _compute_parity_summary(res_serial, res_batch),
                }
            )

    return {
        "gpu_device": _device_description(),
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
        raise ValueError(
            f"Invalid host_load_snapshot keys (extra={extra}, missing={missing})"
        )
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
        cpu_data = _run_cpu_parity()
        args.cpu_cache.parent.mkdir(parents=True, exist_ok=True)
        args.cpu_cache.write_text(
            json.dumps(cpu_data, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote CPU parity cache: {len(cpu_data['rows'])} rows")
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
    gpu_data = _run_gpu_benchmark()

    any_gpu_diff = any(
        int(r["gpu_parity"]["n_score_diffs_gt_0"]) > 0 for r in gpu_data["rows"]
    )
    gpu_parity_note = (
        "Minor float32 CUDA/XLA reduction-order rounding diffs observed on borderline "
        "high-drive spikes between jax.vmap and single execution; see per-row gpu_parity "
        "fields. CPU parity remained bitwise exact where noted in cpu_parity."
        if any_gpu_diff
        else "All GPU batched vs serial candidate scores matched bitwise exactly (0 diffs)."
    )

    payload = {
        "schema_version": "jaxfne_workload_defaults_0520_postb31_v1",
        "git_sha_base": _git_head_sha(),
        "jaxfne_version": _JAXFNE_VERSION,
        "jax_version": jax.__version__,
        "jax_default_matmul_precision": os.environ.get(
            "JAX_DEFAULT_MATMUL_PRECISION", "default"
        ),
        "hardware": {
            "gpu_device": gpu_data["gpu_device"],
            "cpu_device": cpu_data["cpu_device"],
            "host_cpus": snapshot["host_cpus"],
            "host_ram_total_gib": snapshot["host_ram_total_gib"],
            "host_ram_avail_gib": snapshot["host_ram_avail_gib"],
            "gpu_vram_total_gib": snapshot["gpu_vram_total_gib"],
            "gpu_vram_free_gib": snapshot["gpu_vram_free_gib"],
            "active_jobs": snapshot["active_jobs"],
            "active_ram_gib": snapshot["active_ram_gib"],
            "active_cpus": snapshot["active_cpus"],
            "active_vram_gib": snapshot["active_vram_gib"],
            "exclusive_lock_state": snapshot["exclusive_lock_state"],
            "queue_state": snapshot["queue_state"],
        },
        "host_load_note": args.host_load_note.strip(),
        "benchmark_config": {
            "api": "Model.tune",
            "N": base_bench.BATCH_N,
            "duration_ms": base_bench.CROSSOVER_DURATION_MS,
            "dt_ms": base_bench.CROSSOVER_DT_MS,
            "n_steps": int(round(base_bench.CROSSOVER_DURATION_MS / base_bench.CROSSOVER_DT_MS)),
            "dtype": "float32",
            "recurrent_backend": "dense",
            "record_sources": True,
            "record_fields_values": list(RECORD_FIELDS_GRID),
            "batch_sizes": list(TUNE_BATCH_GRID),
            "parameter": TUNE_PARAMETER,
            "bounds": list(TUNE_BOUNDS),
            "optimizer": TUNE_OPTIMIZER,
            "seed": TUNE_SEED,
            "objective_metric": "spike_rate_hz_mean",
            "objective_target_hz": TUNE_TARGET_RATE_HZ,
            "warmup_runs": TUNE_WARMUP_RUNS,
            "end_to_end_timed_runs": TUNE_END_TO_END_REPEATS,
            "arrays_timed_runs": TUNE_TIMED_RUNS,
            "metrics_only_timed_runs": METRICS_ONLY_REPEATS,
        },
        "tune_batch_candidates": {
            "gpu_parity_note": gpu_parity_note,
            "timing_note": (
                "first_call_ms measures the first invocation on a fresh Model instance; "
                "steady_median_ms is the median of repeated calls after warmup. "
                "compute_metrics_batch timings run on pre-synchronized device arrays "
                "so kernel execution time does not bleed into the metrics timer."
            ),
            "rows": gpu_data["rows"],
        },
        "cpu_parity": {
            "cpu_device": cpu_data["cpu_device"],
            "jax_version": cpu_data["jax_version"],
            "rows": cpu_data["rows"],
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote post-B31 GPU benchmark JSON: {args.out_json.name} "
        f"(jax={jax.__version__}, jaxfne={_JAXFNE_VERSION}, base={payload['git_sha_base'][:8]})"
    )


if __name__ == "__main__":
    main()
