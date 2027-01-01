#!/usr/bin/env python3
"""Benchmark workload-dependent execution defaults on jaxfne 0.5.20.

Measures three regimes without modifying library defaults:
1. Small-N CPU vs GPU crossover (N in (32, 64, 128, 256, 512), 200 ms, dt=0.5 ms).
2. Batched GPU throughput via Model.simulate_batch (B in (1, 16, 64), N=128, 200 ms, dt=0.5 ms)
   and numerical parity against serial simulate_eig_izhikevich (and zero-noise Model.simulate).
3. record_v / record_sources output-size and wall-time trade-off on
   simulate_edge_recurrent_izhikevich (N=256, 500 ms, dt=0.5 ms, cuda:0).

Run the CPU and GPU halves under separate processes (so JAX_PLATFORMS=cpu is clean):
    JAX_PLATFORMS=cpu python bench_workload_defaults_0520.py --part cpu --cpu-cache <tmp.json>
    XLA_PYTHON_CLIENT_PREALLOCATE=false python bench_workload_defaults_0520.py --part gpu --cpu-cache <tmp.json> --host-load-note "..."
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import argparse
import base64
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_JSON = BENCH_DIR / "workload_defaults_0520.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402

from jaxfne import (  # noqa: E402
    RuntimeConfig,
    Simulation,
    _JAXFNE_VERSION,
    configuration,
    construct,
)

assert "site-packages" not in sys.modules["jaxfne"].__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne.emitters import (  # noqa: E402
    simulate_edge_recurrent_izhikevich,
    simulate_eig_izhikevich,
)

SMALL_N_GRID = (32, 64, 128, 256, 512)
BATCH_GRID = (1, 16, 64)
CROSSOVER_DURATION_MS = 200.0
CROSSOVER_DT_MS = 0.5
BATCH_N = 128
RECORD_N = 256
RECORD_DURATION_MS = 500.0
RECORD_DT_MS = 0.5
WARMUP_RUNS = 1
TIMED_RUNS = 3
BASE_SEED = 0


def _build_model(n_neurons: int, *, n_contacts: int = 8):
    cfg = (
        configuration()
        .network(n=n_neurons)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="p", n_contacts=n_contacts)
    )
    return construct(cfg)


def _block_tree(obj: Any) -> None:
    jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        obj,
    )


def _time_steady_state(fn, warmup: int = WARMUP_RUNS, repeats: int = TIMED_RUNS) -> tuple[float, list[float], Any]:
    last = None
    for _ in range(warmup):
        last = fn()
        _block_tree(last)
    samples_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        _block_tree(last)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples_ms)), [float(x) for x in samples_ms], last


def _encode_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def _decode_f32(payload: str, shape: tuple[int, ...]) -> np.ndarray:
    raw = base64.b64decode(payload.encode("ascii"))
    return np.frombuffer(raw, dtype=np.float32).reshape(shape)


def _device_label() -> str:
    dev = jax.devices()[0]
    kind = getattr(dev, "device_kind", "") or dev.platform
    return f"{dev.platform}:{dev.id} ({kind})"


def _run_small_n_benchmark(backend: str, *, include_arrays: bool) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, Any]] = {}
    auto_threshold = 50_000
    n_steps = int(round(CROSSOVER_DURATION_MS / CROSSOVER_DT_MS))
    for n in SMALL_N_GRID:
        model = _build_model(n)
        rt = RuntimeConfig(
            backend=backend,
            dtype="float32",
            jit=True,
            vmap=False,
            recurrent_backend="dense",
        )
        sim = Simulation(
            duration_ms=CROSSOVER_DURATION_MS,
            dt_ms=CROSSOVER_DT_MS,
            seed=BASE_SEED,
            record_sources=True,
            record_fields=False,
            runtime=rt,
        )
        median_ms, samples_ms, sig = _time_steady_state(lambda m=model, s=sim: m.simulate(s))
        v_np = np.asarray(sig.V_m, dtype=np.float32)
        spk_np = np.asarray(sig.spikes, dtype=np.float32)
        spike_count = int(np.sum(spk_np > 0.5))
        mean_rate_hz = float(spike_count / (n * (CROSSOVER_DURATION_MS / 1000.0)))
        rows.append(
            {
                "N": n,
                "n_steps": n_steps,
                "n_steps_x_N": n_steps * n,
                "jit_auto_would_compile": bool(n_steps * n > auto_threshold),
                "median_ms": median_ms,
                "samples_ms": samples_ms,
                "spike_count": spike_count,
                "mean_rate_hz": mean_rate_hz,
                "v_m_finite": bool(np.all(np.isfinite(v_np))),
                "v_m_mean_mV": float(np.mean(v_np)),
            }
        )
        if include_arrays:
            arrays[str(n)] = {
                "shape": list(v_np.shape),
                "v_m_b64": _encode_f32(v_np),
                "spikes_b64": _encode_f32(spk_np),
            }
    out: dict[str, Any] = {
        "backend": backend,
        "device": _device_label(),
        "jax_version": jax.__version__,
        "jaxfne_version": _JAXFNE_VERSION,
        "duration_ms": CROSSOVER_DURATION_MS,
        "dt_ms": CROSSOVER_DT_MS,
        "n_steps": n_steps,
        "dtype": "float32",
        "jit_policy_measured": True,
        "record_sources": True,
        "record_fields": False,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "rows": rows,
    }
    if include_arrays:
        out["arrays"] = arrays
    return out


def _run_batched_gpu() -> dict[str, Any]:
    model = _build_model(BATCH_N)
    emitter = model.params["emitter"]
    n_steps = int(round(CROSSOVER_DURATION_MS / CROSSOVER_DT_MS))
    rt_batch = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=True,
        recurrent_backend="dense",
    )
    sim = Simulation(
        duration_ms=CROSSOVER_DURATION_MS,
        dt_ms=CROSSOVER_DT_MS,
        seed=BASE_SEED,
        record_sources=True,
        record_fields=False,
        runtime=rt_batch,
    )

    # Also measure serial model.simulate(B=1) for direct comparison.
    rt_serial = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="dense",
    )
    sim_serial = Simulation(
        duration_ms=CROSSOVER_DURATION_MS,
        dt_ms=CROSSOVER_DT_MS,
        seed=BASE_SEED,
        record_sources=True,
        record_fields=False,
        runtime=rt_serial,
    )
    serial_b1_ms, serial_b1_samples, _ = _time_steady_state(lambda: model.simulate(sim_serial))

    rows: list[dict[str, Any]] = []
    b1_wall_ms: float | None = None
    for b in BATCH_GRID:
        median_ms, samples_ms, batch_out = _time_steady_state(
            lambda b_val=b: model.simulate_batch(sim, n_seeds=b_val, seed=BASE_SEED)
        )
        if b == 1:
            b1_wall_ms = median_ms
        # Serial parity for member 0 using the exact split key simulate_batch assigns to member 0.
        key_0 = jax.random.split(jax.random.PRNGKey(BASE_SEED), b)[0]
        serial_v, serial_spk, serial_src = jax.jit(
            lambda k: simulate_eig_izhikevich(
                emitter, n_steps, CROSSOVER_DT_MS, k, dtype="float32"
            )
        )(key_0)
        _block_tree((serial_v, serial_spk, serial_src))

        bv0 = np.asarray(batch_out["V_m"][0], dtype=np.float32)
        bs0 = np.asarray(batch_out["spikes"][0], dtype=np.float32)
        bsrc0 = np.asarray(batch_out["sources"][0], dtype=np.float32)
        sv = np.asarray(serial_v, dtype=np.float32)
        ss = np.asarray(serial_spk, dtype=np.float32)
        ssrc = np.asarray(serial_src, dtype=np.float32)

        assert b1_wall_ms is not None
        amortized_ms = median_ms / float(b)
        rows.append(
            {
                "B": b,
                "N": BATCH_N,
                "n_steps": n_steps,
                "median_wall_ms": median_ms,
                "samples_ms": samples_ms,
                "amortized_ms_per_sim": amortized_ms,
                "speedup_vs_B1_wall": float(b1_wall_ms / amortized_ms),
                "speedup_vs_serial_model_simulate": float(serial_b1_ms / amortized_ms),
                "batch_execution_mode": batch_out["metadata"]["batch_execution_mode"],
                "v_m_shape": list(batch_out["V_m"].shape),
                "spikes_shape": list(batch_out["spikes"].shape),
                "sources_shape": list(batch_out["sources"].shape),
                "parity_seed0_vs_serial": {
                    "key_source": "jax.random.split(PRNGKey(0), B)[0]",
                    "max_abs_dV_mV": float(np.max(np.abs(bv0 - sv))),
                    "max_abs_dsources": float(np.max(np.abs(bsrc0 - ssrc))),
                    "spike_count_batch0": int(np.sum(bs0 > 0.5)),
                    "spike_count_serial": int(np.sum(ss > 0.5)),
                    "spikes_exact_equal": bool(np.array_equal(bs0, ss)),
                },
            }
        )

    # Zero-noise parity directly through Model.simulate_batch vs Model.simulate.
    rt_zn_batch = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=True,
        recurrent_backend="dense",
        hdp_params={"noise_scale": 0.0},
    )
    rt_zn_serial = RuntimeConfig(
        backend="gpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="dense",
        hdp_params={"noise_scale": 0.0},
    )
    sim_zn_b = Simulation(
        duration_ms=CROSSOVER_DURATION_MS,
        dt_ms=CROSSOVER_DT_MS,
        seed=BASE_SEED,
        record_sources=True,
        record_fields=False,
        runtime=rt_zn_batch,
    )
    sim_zn_s = Simulation(
        duration_ms=CROSSOVER_DURATION_MS,
        dt_ms=CROSSOVER_DT_MS,
        seed=BASE_SEED,
        record_sources=True,
        record_fields=False,
        runtime=rt_zn_serial,
    )
    zn_batch = model.simulate_batch(sim_zn_b, n_seeds=4, seed=BASE_SEED)
    zn_serial = model.simulate(sim_zn_s)
    zn_bv0 = np.asarray(zn_batch["V_m"][0], dtype=np.float32)
    zn_sv = np.asarray(zn_serial.V_m, dtype=np.float32)
    zn_bs0 = np.asarray(zn_batch["spikes"][0], dtype=np.float32)
    zn_ss = np.asarray(zn_serial.spikes, dtype=np.float32)

    return {
        "N": BATCH_N,
        "duration_ms": CROSSOVER_DURATION_MS,
        "dt_ms": CROSSOVER_DT_MS,
        "n_steps": n_steps,
        "dtype": "float32",
        "serial_model_simulate_B1_median_ms": serial_b1_ms,
        "serial_model_simulate_B1_samples_ms": serial_b1_samples,
        "rows": rows,
        "zero_noise_model_api_parity_B4": {
            "max_abs_dV_mV": float(np.max(np.abs(zn_bv0 - zn_sv))),
            "spikes_exact_equal": bool(np.array_equal(zn_bs0, zn_ss)),
            "spike_count_batch0": int(np.sum(zn_bs0 > 0.5)),
            "spike_count_serial": int(np.sum(zn_ss > 0.5)),
        },
    }


def _array_nbytes(arr: Any) -> int:
    if arr is None:
        return 0
    return int(np.asarray(arr).nbytes)


def _run_record_flags_gpu() -> dict[str, Any]:
    model = _build_model(RECORD_N)
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    n_steps = int(round(RECORD_DURATION_MS / RECORD_DT_MS))
    key = jax.random.PRNGKey(BASE_SEED)

    combos = ((True, True), (False, True), (True, False), (False, False))
    rows: list[dict[str, Any]] = []
    ref_spikes: np.ndarray | None = None
    ref_bytes: int | None = None
    ref_ms: float | None = None

    for record_v, record_sources in combos:
        fn = jax.jit(
            lambda k, rv=record_v, rs=record_sources: simulate_edge_recurrent_izhikevich(
                emitter,
                edges,
                n_steps,
                RECORD_DT_MS,
                k,
                dtype="float32",
                record_v=rv,
                record_sources=rs,
            )
        )
        median_ms, samples_ms, out = _time_steady_state(lambda f=fn: f(key))
        voltages, spikes, sources, final_state = out
        v_bytes = _array_nbytes(voltages)
        s_bytes = _array_nbytes(spikes)
        src_bytes = _array_nbytes(sources)
        total_trace_bytes = v_bytes + s_bytes + src_bytes
        state_bytes = sum(_array_nbytes(val) for val in final_state.values())
        spk_np = np.asarray(spikes, dtype=np.float32)
        if ref_spikes is None:
            ref_spikes = spk_np
            ref_bytes = total_trace_bytes
            ref_ms = median_ms
        assert ref_spikes is not None and ref_bytes is not None and ref_ms is not None
        rows.append(
            {
                "record_v": record_v,
                "record_sources": record_sources,
                "median_wall_ms": median_ms,
                "samples_ms": samples_ms,
                "wall_ratio_vs_full": float(median_ms / ref_ms) if ref_ms > 0 else 0.0,
                "voltages_nbytes": v_bytes,
                "spikes_nbytes": s_bytes,
                "sources_nbytes": src_bytes,
                "total_trace_nbytes": total_trace_bytes,
                "final_state_nbytes": state_bytes,
                "trace_byte_ratio_vs_full": float(total_trace_bytes / ref_bytes),
                "trace_bytes_saved_vs_full": int(ref_bytes - total_trace_bytes),
                "spike_count": int(np.sum(spk_np > 0.5)),
                "spikes_exact_equal_to_full": bool(np.array_equal(spk_np, ref_spikes)),
                "v_m_is_none": voltages is None,
                "sources_is_none": sources is None,
            }
        )

    return {
        "api": "simulate_edge_recurrent_izhikevich",
        "model_simulate_note": (
            "Model.simulate currently exposes record_sources and record_fields; "
            "record_v is exposed on the lower-level emitter kernels only."
        ),
        "N": RECORD_N,
        "n_edges": int(edges.n_edges),
        "duration_ms": RECORD_DURATION_MS,
        "dt_ms": RECORD_DT_MS,
        "n_steps": n_steps,
        "dtype": "float32",
        "rows": rows,
    }


def _merge_crossover(cpu_data: dict[str, Any], gpu_data: dict[str, Any]) -> dict[str, Any]:
    cpu_by_n = {int(r["N"]): r for r in cpu_data["rows"]}
    gpu_by_n = {int(r["N"]): r for r in gpu_data["rows"]}
    cpu_arrs = cpu_data.get("arrays", {})
    gpu_arrs = gpu_data.get("arrays", {})

    rows: list[dict[str, Any]] = []
    for n in SMALL_N_GRID:
        cr = cpu_by_n[n]
        gr = gpu_by_n[n]
        speedup = float(cr["median_ms"] / gr["median_ms"]) if gr["median_ms"] > 0 else 0.0
        faster = "gpu" if gr["median_ms"] < cr["median_ms"] else "cpu"
        ca = cpu_arrs[str(n)]
        ga = gpu_arrs[str(n)]
        shape = tuple(ca["shape"])
        cv = _decode_f32(ca["v_m_b64"], shape)
        gv = _decode_f32(ga["v_m_b64"], shape)
        cs = _decode_f32(ca["spikes_b64"], shape)
        gs = _decode_f32(ga["spikes_b64"], shape)
        rows.append(
            {
                "N": n,
                "n_steps": cr["n_steps"],
                "n_steps_x_N": cr["n_steps_x_N"],
                "jit_auto_would_compile": cr["jit_auto_would_compile"],
                "cpu_median_ms": cr["median_ms"],
                "cpu_samples_ms": cr["samples_ms"],
                "gpu_median_ms": gr["median_ms"],
                "gpu_samples_ms": gr["samples_ms"],
                "gpu_speedup_over_cpu": speedup,
                "faster_backend": faster,
                "cpu_spike_count": cr["spike_count"],
                "gpu_spike_count": gr["spike_count"],
                "spike_count_diff": int(gr["spike_count"] - cr["spike_count"]),
                "spikes_exact_equal": bool(np.array_equal(cs, gs)),
                "cpu_mean_rate_hz": cr["mean_rate_hz"],
                "gpu_mean_rate_hz": gr["mean_rate_hz"],
                "mean_rate_diff_hz": float(gr["mean_rate_hz"] - cr["mean_rate_hz"]),
                "max_abs_dV_mV": float(np.max(np.abs(gv - cv))),
            }
        )
    return {
        "duration_ms": CROSSOVER_DURATION_MS,
        "dt_ms": CROSSOVER_DT_MS,
        "n_steps": cpu_data["n_steps"],
        "dtype": "float32",
        "jit_policy_measured": True,
        "jit_auto_threshold_steps_x_N": 50_000,
        "record_sources": True,
        "record_fields": False,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "cpu_device": cpu_data["device"],
        "gpu_device": gpu_data["device"],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--cpu-cache", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--host-load-note", type=str, default="")
    args = parser.parse_args()

    if args.part == "cpu":
        backend = jax.default_backend()
        if backend != "cpu":
            raise RuntimeError(f"Expected CPU backend for --part cpu, got {backend!r}")
        cpu_data = _run_small_n_benchmark("cpu", include_arrays=True)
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

    cpu_data = json.loads(args.cpu_cache.read_text(encoding="utf-8"))
    gpu_small_n = _run_small_n_benchmark("gpu", include_arrays=True)
    crossover = _merge_crossover(cpu_data, gpu_small_n)
    batched = _run_batched_gpu()
    record_flags = _run_record_flags_gpu()

    payload = {
        "schema": "jaxfne_workload_defaults_0520_v1",
        "jaxfne_version": _JAXFNE_VERSION,
        "jax_version": jax.__version__,
        "jax_default_matmul_precision": os.environ.get("JAX_DEFAULT_MATMUL_PRECISION", "default"),
        "device": gpu_small_n["device"],
        "cpu_device": cpu_data["device"],
        "host_load_note": args.host_load_note.strip(),
        "defaults_changed": False,
        "small_n_crossover": crossover,
        "batched_gpu_throughput": batched,
        "record_flags_tradeoff": record_flags,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote GPU benchmark JSON: {args.out_json.name} (jax={jax.__version__}, jaxfne={_JAXFNE_VERSION})")


if __name__ == "__main__":
    main()
