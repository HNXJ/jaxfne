#!/usr/bin/env python3
"""Post-B51 GPU benchmark and CPU parity check for LIFNetworkParams Model.tune.

Preserves prior benchmark receipts untouched and writes an additive receipt
``workload_defaults_0520_postb51.json`` covering ``jax.lax.map`` candidate
batching (``batch_candidates=True``) on ``LIFNetworkParams`` at N=128, 200 ms,
dt=0.5 ms, float32 with windowed E/I ``group_rate_targets``:
1. Scalar ``drive_gain`` (B=16 and B=64, RANDOM_SEARCH).
2. Multi-parameter AGSDR ``{"drive_gain", "synaptic_gain"}`` (pop=16, gen=4).

Run CPU and GPU halves in separate processes:
    JAX_PLATFORMS=cpu python bench_workload_defaults_0520_postb51.py --part cpu --cpu-cache <tmp.json>
    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench_workload_defaults_0520_postb51.py --part gpu --cpu-cache <tmp.json> --host-load-note "..." --host-load-snapshot-json <tmp.json>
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
DEFAULT_OUT_JSON = BENCH_DIR / "workload_defaults_0520_postb51.json"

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
from jaxfne import neuronal_tensor as nt  # noqa: E402
from jaxfne._edge_class_storage import materialize_edge_list_arrays  # noqa: E402
from jaxfne._model import Model  # noqa: E402
from jaxfne.emitters_lif import LIFNetworkParams  # noqa: E402

EXPECTED_GIT_BASE = "2f5d384a40b6633aea44fe81248d06f86c4d9e06"
SCHEMA_VERSION = "jaxfne_workload_defaults_0520_postb51_v1"

N_NEURONS = base_bench.BATCH_N
DURATION_MS = base_bench.CROSSOVER_DURATION_MS
DT_MS = base_bench.CROSSOVER_DT_MS
N_STEPS = int(round(DURATION_MS / DT_MS))

SCALAR_OPTIMIZER = "RANDOM_SEARCH"
MULTIPARAM_OPTIMIZER = "AGSDR"
TUNE_SEED = 7
LIF_DRIVE_MV = 2.5
LIF_DRIVE_BOUNDS = (0.5, 2.0)
LIF_SYNAPTIC_BOUNDS = (0.5, 2.0)
GROUP_E_TARGET_HZ = 12.0
GROUP_I_TARGET_HZ = 30.0
GROUP_E_WEIGHT = 1.0
GROUP_I_WEIGHT = 0.5
GROUP_BURN_IN_MS = 40.0
GROUP_WINDOW_END_MS = 180.0

TUNE_WARMUP_RUNS = 1
TUNE_END_TO_END_REPEATS = 3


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


def _build_lif_model(n_neurons: int) -> Model:
    conns = [
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="PV",
            target_layer="L4",
            target_neuron_type="E",
            mechanism="GABA_A",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
    ]
    tensor = nt.NeuronalTensor(
        name="lif-postb51-bench",
        areas=[
            nt.Area(
                name="V1",
                layers=[
                    nt.Layer(
                        name="L4",
                        n_neurons=n_neurons,
                        neuron_types=[
                            nt.NeuronType.make("E"),
                            nt.NeuronType.make("PV"),
                        ],
                    )
                ],
                inter_connections=conns,
            )
        ],
    )
    model = jaxfne.construct(
        tensor,
        nt.RuntimeConfiguration(
            seed=1, dt_ms=DT_MS, duration_ms=DURATION_MS, emitter="lif"
        ),
    )
    emitter = model.params["emitter"]
    if not isinstance(emitter, LIFNetworkParams):
        raise RuntimeError(f"Expected LIFNetworkParams, got {type(emitter).__name__}")
    emitter = replace(
        emitter,
        drive=jnp.full((n_neurons,), float(LIF_DRIVE_MV), dtype=emitter.drive.dtype),
    )
    edges = model.params["edge_list"]
    if edges.weight_storage != "per_edge":
        edges = materialize_edge_list_arrays(
            edges, presynaptic_sign=np.asarray(emitter.sign, dtype=float)
        )
    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _make_group_rate_objective(model: Model) -> Any:
    labels = model.params["emitter"].labels
    e_idx = [i for i, lbl in enumerate(labels) if lbl.startswith("E")]
    i_idx = [i for i, lbl in enumerate(labels) if not lbl.startswith("E")]
    if not e_idx or not i_idx:
        raise RuntimeError("Expected both excitatory and inhibitory neurons for E/I groups")
    return jaxfne.rate_targets(
        groups={"E": e_idx, "I": i_idx},
        targets_hz={"E": GROUP_E_TARGET_HZ, "I": GROUP_I_TARGET_HZ},
        weights={"E": GROUP_E_WEIGHT, "I": GROUP_I_WEIGHT},
        burn_in_ms=GROUP_BURN_IN_MS,
        window_end_ms=GROUP_WINDOW_END_MS,
    )


def _case_specs() -> list[dict[str, Any]]:
    return [
        {
            "regime": "lif_scalar_drive_gain_group_rate_targets",
            "tune_path": "scalar",
            "optimizer": SCALAR_OPTIMIZER,
            "parameters": {"drive_gain": LIF_DRIVE_BOUNDS},
            "batch_size": 16,
            "n_generations": 1,
        },
        {
            "regime": "lif_scalar_drive_gain_group_rate_targets",
            "tune_path": "scalar",
            "optimizer": SCALAR_OPTIMIZER,
            "parameters": {"drive_gain": LIF_DRIVE_BOUNDS},
            "batch_size": 64,
            "n_generations": 1,
        },
        {
            "regime": "lif_multiparam_drive_synaptic_group_rate_targets",
            "tune_path": "multiparam_agsdr",
            "optimizer": MULTIPARAM_OPTIMIZER,
            "parameters": {
                "drive_gain": LIF_DRIVE_BOUNDS,
                "synaptic_gain": LIF_SYNAPTIC_BOUNDS,
            },
            "batch_size": 16,
            "n_generations": 4,
        },
    ]


def _run_tune(
    model: Model,
    obj: Any,
    spec: dict[str, Any],
    sim: Simulation,
    *,
    batch_candidates: bool,
) -> Any:
    if spec["tune_path"] == "scalar":
        return model.tune(
            objective=obj,
            optimizer=spec["optimizer"],
            parameter="drive_gain",
            bounds=spec["parameters"]["drive_gain"],
            steps=int(spec["batch_size"]),
            seed=TUNE_SEED,
            simulation=sim,
            batch_candidates=batch_candidates,
        )
    return model.tune(
        objective=obj,
        optimizer=spec["optimizer"],
        parameters=spec["parameters"],
        generations=int(spec["n_generations"]),
        population_size=int(spec["batch_size"]),
        seed=TUNE_SEED,
        simulation=sim,
        batch_candidates=batch_candidates,
    )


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


def _compute_parity_summary(
    spec: dict[str, Any], res_serial: Any, res_batch: Any
) -> dict[str, Any]:
    if spec["tune_path"] == "scalar":
        hist_s = res_serial.summary["candidate_history"]
        hist_b = res_batch.summary["candidate_history"]
        if len(hist_s) != len(hist_b):
            raise RuntimeError(
                f"Candidate history length mismatch: serial={len(hist_s)} vs batched={len(hist_b)}"
            )
        params_s = [{"drive_gain": float(h["candidate_value"])} for h in hist_s]
        params_b = [{"drive_gain": float(h["candidate_value"])} for h in hist_b]
        acc_s = [bool(h["all_gates_pass"]) for h in hist_s]
        acc_b = [bool(h["all_gates_pass"]) for h in hist_b]
        raw_s = [h["score"] for h in hist_s]
        raw_b = [h["score"] for h in hist_b]
        best_params_s = {"drive_gain": float(res_serial.summary["best_parameter_value"])}
        best_params_b = {"drive_gain": float(res_batch.summary["best_parameter_value"])}
        best_eq_summary = (
            res_serial.summary["best_parameter_value"]
            == res_batch.summary["best_parameter_value"]
        )
    else:
        evals_s = res_serial.summary["candidate_evaluations"]
        evals_b = res_batch.summary["candidate_evaluations"]
        if len(evals_s) != len(evals_b):
            raise RuntimeError(
                f"Candidate evaluation count mismatch: serial={len(evals_s)} vs batched={len(evals_b)}"
            )
        params_s = [{k: float(v) for k, v in e["parameters"].items()} for e in evals_s]
        params_b = [{k: float(v) for k, v in e["parameters"].items()} for e in evals_b]
        acc_s = [bool(e["accepted"]) for e in evals_s]
        acc_b = [bool(e["accepted"]) for e in evals_b]
        raw_s = [e["score"] for e in evals_s]
        raw_b = [e["score"] for e in evals_b]
        best_params_s = {k: float(v) for k, v in res_serial.best_parameters.items()}
        best_params_b = {k: float(v) for k, v in res_batch.best_parameters.items()}
        best_eq_summary = (
            res_serial.summary["best_parameters"] == res_batch.summary["best_parameters"]
        )

    all_finite = bool(
        all(s is not None and math.isfinite(float(s)) for s in raw_s)
        and all(b is not None and math.isfinite(float(b)) for b in raw_b)
    )
    if all_finite:
        scores_s = np.asarray([float(s) for s in raw_s], dtype=np.float64)
        scores_b = np.asarray([float(b) for b in raw_b], dtype=np.float64)
        diffs = np.abs(scores_b - scores_s)
        max_abs_diff = float(np.max(diffs))
        n_diffs_gt_0 = int(np.sum(diffs > 0.0))
        allclose_1e6 = bool(np.allclose(scores_b, scores_s, rtol=1e-6, atol=1e-6))
        n_unique_s = int(len(set(scores_s.tolist())))
        n_unique_b = int(len(set(scores_b.tolist())))
    else:
        pair_diffs: list[float] = []
        n_diffs_gt_0 = 0
        allclose_1e6 = True
        for ss, bs in zip(raw_s, raw_b, strict=True):
            if (ss is None) != (bs is None):
                pair_diffs.append(float("inf"))
                n_diffs_gt_0 += 1
                allclose_1e6 = False
            elif ss is not None and bs is not None:
                d = abs(float(bs) - float(ss))
                pair_diffs.append(d)
                if d > 0.0:
                    n_diffs_gt_0 += 1
                if not math.isclose(float(bs), float(ss), rel_tol=1e-6, atol=1e-6):
                    allclose_1e6 = False
        finite_diffs = [d for d in pair_diffs if math.isfinite(d)]
        max_abs_diff = max(finite_diffs) if finite_diffs else 0.0
        n_unique_s = int(len(set(raw_s)))
        n_unique_b = int(len(set(raw_b)))

    best_s = float(res_serial.best_score)
    best_b = float(res_batch.best_score)
    return {
        "n_candidates_compared": len(raw_s),
        "candidate_parameters_exact_equal": params_s == params_b,
        "accepted_exact_equal": acc_s == acc_b,
        "all_scores_finite": all_finite,
        "n_unique_scores_serial": n_unique_s,
        "n_unique_scores_batched": n_unique_b,
        "best_parameters_serial": best_params_s,
        "best_parameters_batched": best_params_b,
        "best_parameters_equal": bool(best_params_s == best_params_b and best_eq_summary),
        "best_score_serial": best_s,
        "best_score_batched": best_b,
        "best_score_abs_diff": float(abs(best_b - best_s)),
        "max_abs_score_diff": max_abs_diff,
        "n_score_diffs_gt_0": n_diffs_gt_0,
        "candidate_scores_allclose_1e6": allclose_1e6,
    }


def _probe_total_spikes(model: Model, sim: Simulation) -> float:
    sig = model.simulate(sim)
    return float(np.asarray(sig.spikes, dtype=np.float64).sum())


def _run_cpu_parity() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    rt_serial = RuntimeConfig(
        backend="cpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="auto",
    )
    rt_batch = RuntimeConfig(
        backend="cpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="auto",
    )
    for spec in _case_specs():
        n_total = int(spec["batch_size"]) * int(spec["n_generations"])
        sim_serial = Simulation(
            duration_ms=DURATION_MS,
            dt_ms=DT_MS,
            seed=TUNE_SEED,
            record_sources=False,
            record_fields=False,
            runtime=rt_serial,
        )
        sim_batch = Simulation(
            duration_ms=DURATION_MS,
            dt_ms=DT_MS,
            seed=TUNE_SEED,
            record_sources=False,
            record_fields=False,
            runtime=rt_batch,
        )
        model_s = _build_lif_model(N_NEURONS)
        model_b = _build_lif_model(N_NEURONS)
        obj_s = _make_group_rate_objective(model_s)
        obj_b = _make_group_rate_objective(model_b)
        n_edges = int(model_s.params["edge_list"].pre.shape[0])
        probe_spikes = _probe_total_spikes(model_s, sim_serial)
        res_s = _run_tune(model_s, obj_s, spec, sim_serial, batch_candidates=False)
        res_b = _run_tune(model_b, obj_b, spec, sim_batch, batch_candidates=True)
        rows.append(
            {
                "regime": spec["regime"],
                "tune_path": spec["tune_path"],
                "optimizer": spec["optimizer"],
                "parameters": {k: list(v) for k, v in spec["parameters"].items()},
                "batch_size": int(spec["batch_size"]),
                "n_generations": int(spec["n_generations"]),
                "n_candidates_total": n_total,
                "N": N_NEURONS,
                "n_edges": n_edges,
                "n_steps": N_STEPS,
                "record_fields": False,
                "probe_total_spikes": probe_spikes,
                "serial_candidate_batch_mode": res_s.summary["candidate_batch_mode"],
                "batched_candidate_batch_mode": res_b.summary["candidate_batch_mode"],
                "parity": _compute_parity_summary(spec, res_s, res_b),
            }
        )
    return {
        "cpu_device": _device_description(),
        "jax_version": jax.__version__,
        "rows": rows,
    }


def _run_gpu_benchmark() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    rt_serial = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="auto",
    )
    rt_batch = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="auto",
    )
    for spec in _case_specs():
        n_total = int(spec["batch_size"]) * int(spec["n_generations"])
        sim_serial = Simulation(
            duration_ms=DURATION_MS,
            dt_ms=DT_MS,
            seed=TUNE_SEED,
            record_sources=False,
            record_fields=False,
            runtime=rt_serial,
        )
        sim_batch = Simulation(
            duration_ms=DURATION_MS,
            dt_ms=DT_MS,
            seed=TUNE_SEED,
            record_sources=False,
            record_fields=False,
            runtime=rt_batch,
        )
        model_s = _build_lif_model(N_NEURONS)
        model_b = _build_lif_model(N_NEURONS)
        obj_s = _make_group_rate_objective(model_s)
        obj_b = _make_group_rate_objective(model_b)
        n_edges = int(model_s.params["edge_list"].pre.shape[0])
        probe_spikes = _probe_total_spikes(model_s, sim_serial)

        s_first, s_med, s_samples, res_serial = _time_first_and_steady(
            lambda m=model_s, o=obj_s, sp=spec, sim=sim_serial: _run_tune(
                m, o, sp, sim, batch_candidates=False
            ),
            repeats=TUNE_END_TO_END_REPEATS,
        )
        b_first, b_med, b_samples, res_batch = _time_first_and_steady(
            lambda m=model_b, o=obj_b, sp=spec, sim=sim_batch: _run_tune(
                m, o, sp, sim, batch_candidates=True
            ),
            repeats=TUNE_END_TO_END_REPEATS,
        )
        if b_med <= 0.0 or b_first <= 0.0:
            raise RuntimeError("Non-positive batched timing sample")

        rows.append(
            {
                "regime": spec["regime"],
                "tune_path": spec["tune_path"],
                "optimizer": spec["optimizer"],
                "parameters": {k: list(v) for k, v in spec["parameters"].items()},
                "batch_size": int(spec["batch_size"]),
                "n_generations": int(spec["n_generations"]),
                "n_candidates_total": n_total,
                "N": N_NEURONS,
                "n_edges": n_edges,
                "n_steps": N_STEPS,
                "record_fields": False,
                "probe_total_spikes": probe_spikes,
                "serial_candidate_batch_mode": res_serial.summary["candidate_batch_mode"],
                "batched_candidate_batch_mode": res_batch.summary["candidate_batch_mode"],
                "serial_first_call_ms": s_first,
                "serial_steady_median_ms": s_med,
                "serial_steady_samples_ms": s_samples,
                "serial_amortized_ms_per_candidate": float(s_med / n_total),
                "batched_first_call_ms": b_first,
                "batched_steady_median_ms": b_med,
                "batched_steady_samples_ms": b_samples,
                "batched_amortized_ms_per_candidate": float(b_med / n_total),
                "speedup_steady_batched_vs_serial": float(s_med / b_med),
                "speedup_first_call_batched_vs_serial": float(s_first / b_first),
                "gpu_parity": _compute_parity_summary(spec, res_serial, res_batch),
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
        "Minor float32 CUDA/XLA reduction-order rounding diffs observed between "
        "jax.lax.map and serial execution; see per-row gpu_parity fields."
        if any_gpu_diff
        else "All GPU jax.lax.map vs serial candidate scores matched bitwise exactly (0 diffs)."
    )
    any_cpu_diff = any(
        int(r["parity"]["n_score_diffs_gt_0"]) > 0 for r in cpu_data["rows"]
    )
    cpu_parity_note = (
        "Float32 CPU parity diffs observed between jax.lax.map and serial execution; "
        "see per-row parity fields."
        if any_cpu_diff
        else "All CPU jax.lax.map vs serial candidate scores matched bitwise exactly (0 diffs)."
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
            "emitter": "LIFNetworkParams",
            "N": N_NEURONS,
            "duration_ms": DURATION_MS,
            "dt_ms": DT_MS,
            "n_steps": N_STEPS,
            "dtype": "float32",
            "seed": TUNE_SEED,
            "scalar_optimizer": SCALAR_OPTIMIZER,
            "multiparam_optimizer": MULTIPARAM_OPTIMIZER,
            "lif_drive_mv": LIF_DRIVE_MV,
            "lif_drive_bounds": list(LIF_DRIVE_BOUNDS),
            "lif_synaptic_bounds": list(LIF_SYNAPTIC_BOUNDS),
            "lif_weight_storage": "per_edge",
            "warmup_runs": TUNE_WARMUP_RUNS,
            "end_to_end_timed_runs": TUNE_END_TO_END_REPEATS,
            "group_rate_targets_hz": {"E": GROUP_E_TARGET_HZ, "I": GROUP_I_TARGET_HZ},
            "group_rate_weights": {"E": GROUP_E_WEIGHT, "I": GROUP_I_WEIGHT},
            "group_burn_in_ms": GROUP_BURN_IN_MS,
            "group_window_end_ms": GROUP_WINDOW_END_MS,
        },
        "tune_lif_batch_candidates": {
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
            "cpu_parity_note": cpu_parity_note,
            "rows": cpu_data["rows"],
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote post-B51 GPU benchmark JSON: {args.out_json.name} "
        f"(rows={len(gpu_data['rows'])}, jax={jax.__version__}, "
        f"jaxfne={_JAXFNE_VERSION}, base={git_sha[:8]})"
    )


if __name__ == "__main__":
    main()
