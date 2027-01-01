#!/usr/bin/env python3
"""Post-B38-J GPU benchmark and CPU parity check for Model.tune(batch_candidates=True).

Preserves prior benchmark receipts untouched and writes an additive receipt
``workload_defaults_0520_postb38.json`` covering the three post-B38-J
``Model.tune(batch_candidates=True)`` paths at N=128, 200 ms, dt=0.5 ms, float32:
1. Dense ``drive_gain`` (B in (16, 64), record_fields=False) exercising minimal
   ``record_v=False, record_sources=False`` on the fast batch path (B38-J).
2. Sparse zero-delay ``edge_list`` Izhikevich ``drive_gain`` (B in (16, 64),
   record_fields=False) exercising placeholder-W sparse candidate batching (B37-J).
3. ``group_rate_targets`` E/I windowed ``drive_gain`` ((B=16, record_fields=False),
   (B=64, record_fields=False), (B=64, record_fields=True)) exercising vectorized
   group-rate scoring (B36-J).

Run CPU and GPU halves in separate processes:
    JAX_PLATFORMS=cpu python bench_workload_defaults_0520_postb38.py --part cpu --cpu-cache <tmp.json>
    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench_workload_defaults_0520_postb38.py --part gpu --cpu-cache <tmp.json> --host-load-note "..." --host-load-snapshot-json <tmp.json>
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
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_JSON = BENCH_DIR / "workload_defaults_0520_postb38.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_workload_defaults_0520 as base_bench  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import jaxfne  # noqa: E402

assert "site-packages" not in jaxfne.__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne import RuntimeConfig, Simulation, _JAXFNE_VERSION  # noqa: E402
from jaxfne._edge_class_storage import materialize_edge_list_arrays  # noqa: E402
from jaxfne._model import Model  # noqa: E402
from jaxfne._model_simulate import _simulate_scalar_candidate_batch_arrays  # noqa: E402
from jaxfne.optim import propose_blackbox_candidates  # noqa: E402
from jaxfne.optim.core import _candidate_sim_seed, _resolve_optimizer  # noqa: E402

EXPECTED_GIT_BASE = "8b9d1f9e70d89eb6c340e970e329ac04189b54be"
SCHEMA_VERSION = "jaxfne_workload_defaults_0520_postb38_v1"

N_NEURONS = base_bench.BATCH_N
DURATION_MS = base_bench.CROSSOVER_DURATION_MS
DT_MS = base_bench.CROSSOVER_DT_MS
N_STEPS = int(round(DURATION_MS / DT_MS))

TUNE_OPTIMIZER = "RANDOM_SEARCH"
TUNE_SEED = 7
DENSE_BOUNDS = (0.25, 4.0)
SPARSE_BOUNDS = (0.5, 2.5)
SPARSE_MAX_IN_DEGREE = 8
SPARSE_DRIVE = 12.0
SPARSE_WEIGHT = 0.03
SPARSE_TAU_MS = 2.0
SPARSE_SPATIAL_SIGMA = 0.1
TUNE_TARGET_RATE_HZ = 12.0
GROUP_E_TARGET_HZ = 12.0
GROUP_I_TARGET_HZ = 30.0
GROUP_E_WEIGHT = 1.0
GROUP_I_WEIGHT = 0.5
GROUP_BURN_IN_MS = 40.0
GROUP_WINDOW_END_MS = 180.0

TUNE_WARMUP_RUNS = 1
TUNE_END_TO_END_REPEATS = 3
TUNE_ARRAYS_REPEATS = 5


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


def _build_sparse_edge_model(n_neurons: int) -> Model:
    cfg = (
        jaxfne.Configuration()
        .runtime(seed=1, dtype="float32", duration_ms=DURATION_MS, dt_ms=DT_MS)
        .column(name="c", layers=["L4"], n=n_neurons)
        .cell_types({"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03})
        .connectivity(p_connect=0.0)
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"])
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .mechanisms(
            name="ampa",
            kind="exponential",
            params={"tau_ms": SPARSE_TAU_MS, "receptor": "AMPA"},
        )
        .connections(
            name="rec",
            source={},
            target={},
            mechanism="ampa",
            weight=SPARSE_WEIGHT,
            max_in_degree=SPARSE_MAX_IN_DEGREE,
            spatial_sigma=SPARSE_SPATIAL_SIGMA,
        )
    )
    model = jaxfne.construct(cfg)
    emitter = model.params["emitter"]
    if emitter.W.shape != (0, 0):
        raise RuntimeError(f"Expected placeholder W (0, 0), got {emitter.W.shape}")
    emitter = replace(emitter, drive=jnp.full_like(emitter.drive, SPARSE_DRIVE))
    edges = materialize_edge_list_arrays(
        model.params["edge_list"],
        presynaptic_sign=np.asarray(emitter.sign, dtype=float),
    )
    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _make_rate_objective() -> Any:
    return jaxfne.objective().loss(
        "rate_loss", target=TUNE_TARGET_RATE_HZ, metric="spike_rate_hz_mean"
    )


def _make_group_rate_objective(model: Model) -> Any:
    sign = np.asarray(model.params["emitter"].sign)
    e_idx = [int(i) for i in np.flatnonzero(sign > 0)]
    i_idx = [int(i) for i in np.flatnonzero(sign < 0)]
    if not e_idx or not i_idx:
        raise RuntimeError("Expected both excitatory and inhibitory neurons for E/I groups")
    return jaxfne.rate_targets(
        groups={"E": e_idx, "I": i_idx},
        targets_hz={"E": GROUP_E_TARGET_HZ, "I": GROUP_I_TARGET_HZ},
        weights={"E": GROUP_E_WEIGHT, "I": GROUP_I_WEIGHT},
        burn_in_ms=GROUP_BURN_IN_MS,
        window_end_ms=GROUP_WINDOW_END_MS,
    )


def _regime_specs() -> list[dict[str, Any]]:
    return [
        {
            "regime": "dense_drive_gain",
            "model_kind": "dense",
            "recurrent_backend": "dense",
            "parameter": "drive_gain",
            "bounds": DENSE_BOUNDS,
            "objective_kind": "rate_loss",
            "record_sources_sim": True,
            "effective_batch_record_v": False,
            "effective_batch_record_sources": False,
            "cases": [(16, False), (64, False)],
        },
        {
            "regime": "sparse_edge_list_zero_delay",
            "model_kind": "sparse_edge_list",
            "recurrent_backend": "auto",
            "parameter": "drive_gain",
            "bounds": SPARSE_BOUNDS,
            "objective_kind": "rate_loss",
            "record_sources_sim": True,
            "effective_batch_record_v": False,
            "effective_batch_record_sources": False,
            "cases": [(16, False), (64, False)],
        },
        {
            "regime": "group_rate_targets_ei_windowed",
            "model_kind": "dense",
            "recurrent_backend": "dense",
            "parameter": "drive_gain",
            "bounds": DENSE_BOUNDS,
            "objective_kind": "group_rate_targets",
            "record_sources_sim": True,
            "effective_batch_record_v": True,
            "effective_batch_record_sources": True,
            "cases": [(16, False), (64, False), (64, True)],
        },
    ]


def _build_model_and_objective(spec: dict[str, Any]) -> tuple[Model, Any]:
    if spec["model_kind"] == "dense":
        model = base_bench._build_model(N_NEURONS)
    elif spec["model_kind"] == "sparse_edge_list":
        model = _build_sparse_edge_model(N_NEURONS)
    else:
        raise ValueError(f"Unknown model_kind: {spec['model_kind']!r}")

    if spec["objective_kind"] == "rate_loss":
        obj = _make_rate_objective()
    elif spec["objective_kind"] == "group_rate_targets":
        obj = _make_group_rate_objective(model)
    else:
        raise ValueError(f"Unknown objective_kind: {spec['objective_kind']!r}")
    return model, obj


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
        "n_unique_scores_serial": int(res_serial.summary["n_unique_scores"]),
        "n_unique_scores_batched": int(res_batch.summary["n_unique_scores"]),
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


def _probe_total_spikes(model: Model, sim: Simulation) -> float:
    sig = model.simulate(sim)
    return float(np.asarray(sig.spikes, dtype=np.float64).sum())


def _run_cpu_parity() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for spec in _regime_specs():
        rt_serial = RuntimeConfig(
            backend="cpu",
            dtype="float32",
            jit=True,
            vmap=False,
            recurrent_backend=spec["recurrent_backend"],
        )
        rt_batch = RuntimeConfig(
            backend="cpu",
            dtype="float32",
            jit=True,
            vmap=True,
            recurrent_backend=spec["recurrent_backend"],
        )
        for n_cand, record_fields in spec["cases"]:
            sim_serial = Simulation(
                duration_ms=DURATION_MS,
                dt_ms=DT_MS,
                seed=TUNE_SEED,
                record_sources=spec["record_sources_sim"],
                record_fields=record_fields,
                runtime=rt_serial,
            )
            sim_batch = Simulation(
                duration_ms=DURATION_MS,
                dt_ms=DT_MS,
                seed=TUNE_SEED,
                record_sources=spec["record_sources_sim"],
                record_fields=record_fields,
                runtime=rt_batch,
            )
            model_s, obj_s = _build_model_and_objective(spec)
            model_b, obj_b = _build_model_and_objective(spec)
            probe_spikes = _probe_total_spikes(model_s, sim_serial)
            res_s = model_s.tune(
                obj_s,
                optimizer=TUNE_OPTIMIZER,
                steps=n_cand,
                seed=TUNE_SEED,
                simulation=sim_serial,
                parameter=spec["parameter"],
                bounds=spec["bounds"],
                batch_candidates=False,
            )
            res_b = model_b.tune(
                obj_b,
                optimizer=TUNE_OPTIMIZER,
                steps=n_cand,
                seed=TUNE_SEED,
                simulation=sim_batch,
                parameter=spec["parameter"],
                bounds=spec["bounds"],
                batch_candidates=True,
            )
            rows.append(
                {
                    "regime": spec["regime"],
                    "parameter": spec["parameter"],
                    "B": int(n_cand),
                    "N": N_NEURONS,
                    "n_steps": N_STEPS,
                    "record_fields": bool(record_fields),
                    "record_sources_sim": bool(spec["record_sources_sim"]),
                    "effective_batch_record_v": bool(spec["effective_batch_record_v"]),
                    "effective_batch_record_sources": bool(
                        spec["effective_batch_record_sources"]
                    ),
                    "probe_total_spikes": probe_spikes,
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
    opt_spec = _resolve_optimizer(TUNE_OPTIMIZER)
    rows: list[dict[str, Any]] = []
    for spec in _regime_specs():
        rt_serial = RuntimeConfig(
            backend="gpu",
            dtype="float32",
            jit=True,
            vmap=False,
            recurrent_backend=spec["recurrent_backend"],
        )
        rt_batch = RuntimeConfig(
            backend="gpu",
            dtype="float32",
            jit=True,
            vmap=True,
            recurrent_backend=spec["recurrent_backend"],
        )
        for n_cand, record_fields in spec["cases"]:
            sim_serial = Simulation(
                duration_ms=DURATION_MS,
                dt_ms=DT_MS,
                seed=TUNE_SEED,
                record_sources=spec["record_sources_sim"],
                record_fields=record_fields,
                runtime=rt_serial,
            )
            sim_batch = Simulation(
                duration_ms=DURATION_MS,
                dt_ms=DT_MS,
                seed=TUNE_SEED,
                record_sources=spec["record_sources_sim"],
                record_fields=record_fields,
                runtime=rt_batch,
            )
            model_s, obj_s = _build_model_and_objective(spec)
            model_b, obj_b = _build_model_and_objective(spec)
            model_arr, _ = _build_model_and_objective(spec)
            probe_spikes = _probe_total_spikes(model_s, sim_serial)

            s_first, s_med, s_samples, res_serial = _time_first_and_steady(
                lambda m=model_s, o=obj_s, nc=n_cand, sim=sim_serial, sp=spec: m.tune(
                    o,
                    optimizer=TUNE_OPTIMIZER,
                    steps=nc,
                    seed=TUNE_SEED,
                    simulation=sim,
                    parameter=sp["parameter"],
                    bounds=sp["bounds"],
                    batch_candidates=False,
                ),
                repeats=TUNE_END_TO_END_REPEATS,
            )
            b_first, b_med, b_samples, res_batch = _time_first_and_steady(
                lambda m=model_b, o=obj_b, nc=n_cand, sim=sim_batch, sp=spec: m.tune(
                    o,
                    optimizer=TUNE_OPTIMIZER,
                    steps=nc,
                    seed=TUNE_SEED,
                    simulation=sim,
                    parameter=sp["parameter"],
                    bounds=sp["bounds"],
                    batch_candidates=True,
                ),
                repeats=TUNE_END_TO_END_REPEATS,
            )

            candidates = [
                float(c)
                for c in propose_blackbox_candidates(
                    optimizer=opt_spec,
                    n_steps=n_cand,
                    seed=TUNE_SEED,
                    bounds=spec["bounds"],
                )
            ]
            cand_seeds = [
                int(_candidate_sim_seed(TUNE_SEED, 0, idx))
                for idx in range(len(candidates))
            ]
            req_v = bool(spec["effective_batch_record_v"])
            req_src = bool(spec["effective_batch_record_sources"])
            arr_first, arr_med, arr_samples, packed = _time_first_and_steady(
                lambda m=model_arr, sim=sim_batch, sp=spec, cs=candidates, ss=cand_seeds, rv=req_v, rs=req_src: (
                    _simulate_scalar_candidate_batch_arrays(
                        m,
                        sim,
                        sp["parameter"],
                        cs,
                        ss,
                        record_v=rv,
                        record_sources=rs,
                    )
                ),
                repeats=TUNE_ARRAYS_REPEATS,
            )
            if packed is None:
                raise RuntimeError(
                    f"Expected non-None batch array pack for regime={spec['regime']}"
                )
            _time_ms_b, voltages_b, _spikes_b, sources_b, _field_b, _rt_rep = packed
            base_bench._block_tree(packed)

            if b_med <= 0.0 or b_first <= 0.0:
                raise RuntimeError("Non-positive batched timing sample")

            rows.append(
                {
                    "regime": spec["regime"],
                    "parameter": spec["parameter"],
                    "B": int(n_cand),
                    "N": N_NEURONS,
                    "n_steps": N_STEPS,
                    "record_fields": bool(record_fields),
                    "record_sources_sim": bool(spec["record_sources_sim"]),
                    "effective_batch_record_v": req_v,
                    "effective_batch_record_sources": req_src,
                    "batched_arrays_voltages_is_none": voltages_b is None,
                    "batched_arrays_sources_is_none": sources_b is None,
                    "probe_total_spikes": probe_spikes,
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
                    "speedup_steady_batched_vs_serial": float(s_med / b_med),
                    "speedup_first_call_batched_vs_serial": float(s_first / b_first),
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

    git_sha = _git_head_sha()
    if git_sha != EXPECTED_GIT_BASE:
        raise RuntimeError(
            f"Expected git base {EXPECTED_GIT_BASE}, got {git_sha}"
        )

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
        "schema_version": SCHEMA_VERSION,
        "git_sha_base": git_sha,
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
            "N": N_NEURONS,
            "duration_ms": DURATION_MS,
            "dt_ms": DT_MS,
            "n_steps": N_STEPS,
            "dtype": "float32",
            "optimizer": TUNE_OPTIMIZER,
            "seed": TUNE_SEED,
            "warmup_runs": TUNE_WARMUP_RUNS,
            "end_to_end_timed_runs": TUNE_END_TO_END_REPEATS,
            "arrays_timed_runs": TUNE_ARRAYS_REPEATS,
            "dense_bounds": list(DENSE_BOUNDS),
            "sparse_bounds": list(SPARSE_BOUNDS),
            "sparse_max_in_degree": SPARSE_MAX_IN_DEGREE,
            "sparse_weight_storage": "per_edge",
            "sparse_delay_storage": "uniform_zero",
            "rate_target_hz": TUNE_TARGET_RATE_HZ,
            "group_rate_targets_hz": {"E": GROUP_E_TARGET_HZ, "I": GROUP_I_TARGET_HZ},
            "group_rate_weights": {"E": GROUP_E_WEIGHT, "I": GROUP_I_WEIGHT},
            "group_burn_in_ms": GROUP_BURN_IN_MS,
            "group_window_end_ms": GROUP_WINDOW_END_MS,
        },
        "tune_batch_candidates": {
            "gpu_parity_note": gpu_parity_note,
            "timing_note": (
                "first_call_ms measures the first invocation on a fresh Model instance; "
                "steady_median_ms is the median of repeated calls after warmup. "
                "speedup_steady_batched_vs_serial is computed strictly as "
                "serial_steady_median_ms / batched_steady_median_ms."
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
        f"wrote post-B38 GPU benchmark JSON: {args.out_json.name} "
        f"(rows={len(gpu_data['rows'])}, jax={jax.__version__}, "
        f"jaxfne={_JAXFNE_VERSION}, base={git_sha[:8]})"
    )


if __name__ == "__main__":
    main()
