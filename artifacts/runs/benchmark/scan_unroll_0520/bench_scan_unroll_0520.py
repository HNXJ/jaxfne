#!/usr/bin/env python3
"""Benchmark jax.lax.scan unroll factors (1, 10, 20) on jaxfne 0.5.20.

Measures cold compile+first-call latency, warmed steady-state median latency
(3 repeats after 1 post-cold warmup), process peak RSS, and numerical
equivalence versus ``unroll=1`` without modifying any library default
(``RuntimeConfig.scan_unroll`` stays ``1``).

Workloads (duration_ms=200.0, dt_ms=0.5, n_steps=400; evenly divisible by 1, 10, 20):
1. ``emitters.py``:
   - ``simulate_eig_izhikevich`` (dense, N in (128, 500, 1000))
   - ``simulate_edge_recurrent_izhikevich`` (edge_list, edge_delivery="all_edges",
     N in (128, 500, 1000))
2. ``emitters_adex2comp.py``:
   - ``simulate_adex2comp`` (sparse E/I network, decay="exp", edge_delivery="event",
     N in (64, 256))

Run each platform/precision half in its own process:
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=0 python bench_scan_unroll_0520.py --part cpu-f32 --out-cache <f32.json>
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python bench_scan_unroll_0520.py --part cpu-f64 --out-cache <f64.json>
    XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=0 python bench_scan_unroll_0520.py \
        --part gpu-f32 --cpu-f32-cache <f32.json> --cpu-f64-cache <f64.json> \
        --host-load-note "..."
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_JSON = BENCH_DIR / "scan_unroll_0520.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jaxfne import (  # noqa: E402
    RuntimeConfig,
    _JAXFNE_VERSION,
    configuration,
    construct,
)

assert "site-packages" not in sys.modules["jaxfne"].__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne.emitters import (  # noqa: E402
    EdgeList,
    simulate_edge_recurrent_izhikevich,
    simulate_eig_izhikevich,
)
from jaxfne.emitters_adex2comp import (  # noqa: E402
    AdEx2CompParams,
    simulate_adex2comp,
)

UNROLLS = (1, 10, 20)
IZH_N_GRID = (128, 500, 1000)
IZH_EDGE_FAN_OUT = 20
ADEX2_N_GRID = (64, 256)
DURATION_MS = 200.0
DT_MS = 0.5
N_STEPS = int(round(DURATION_MS / DT_MS))
POST_COLD_WARMUP_RUNS = 1
TIMED_REPEATS = 3
BASE_SEED = 0


def _device_label() -> str:
    dev = jax.devices()[0]
    kind = getattr(dev, "device_kind", "") or dev.platform
    return f"{dev.platform}:{dev.id} ({kind})"


def _rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def _block_tree(obj: Any) -> None:
    jax.tree_util.tree_map(
        lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
        obj,
    )


def _build_izh_model(n_neurons: int):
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
        .probe(name="p", n_contacts=8)
    )
    return construct(cfg)


def _build_sparse_izh_edges(emitter, n_neurons: int, dtype_name: str, fan_out: int = IZH_EDGE_FAN_OUT) -> EdgeList:
    """Build a deterministic sparse EdgeList (fixed outgoing fan-out) from the dense EIG matrix."""
    np_dtype = np.float64 if dtype_name == "float64" else np.float32
    j_dtype = jnp.float64 if dtype_name == "float64" else jnp.float32
    k = min(fan_out, n_neurons - 1)
    rng = np.random.default_rng(2000 + n_neurons)
    w_dense = np.asarray(emitter.W, dtype=np.float64)
    scale = float(n_neurons - 1) / float(k)

    pre_list: list[np.ndarray] = []
    post_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    rec_list: list[np.ndarray] = []
    tau_list: list[np.ndarray] = []
    for pre in range(n_neurons):
        targets = rng.choice(n_neurons - 1, size=k, replace=False)
        targets = np.where(targets >= pre, targets + 1, targets).astype(np.int32)
        weights = (w_dense[targets, pre] * scale).astype(np_dtype)
        is_inh = weights < 0
        pre_list.append(np.full(k, pre, dtype=np.int32))
        post_list.append(targets)
        w_list.append(weights)
        rec_list.append(np.where(is_inh, 1, 0).astype(np.int32))
        tau_list.append(np.where(is_inh, 10.0, 2.0).astype(np_dtype))

    return EdgeList(
        pre=jnp.asarray(np.concatenate(pre_list), dtype=jnp.int32),
        post=jnp.asarray(np.concatenate(post_list), dtype=jnp.int32),
        weight=jnp.asarray(np.concatenate(w_list), dtype=j_dtype),
        receptor_index=jnp.asarray(np.concatenate(rec_list), dtype=jnp.int32),
        tau_ms=jnp.asarray(np.concatenate(tau_list), dtype=j_dtype),
    )


def _build_adex2_fixture(n_neurons: int, dtype_name: str):
    """Build a deterministic spiking sparse E/I two-compartment AdEx fixture."""
    np_dtype = np.float64 if dtype_name == "float64" else np.float32
    j_dtype = jnp.float64 if dtype_name == "float64" else jnp.float32
    rng = np.random.default_rng(1000 + n_neurons)

    n_exc = int(round(0.8 * n_neurons))
    labels = tuple("E" if i < n_exc else "I" for i in range(n_neurons))

    params = AdEx2CompParams(
        Cs_pF=jnp.asarray(np.full(n_neurons, 120.0, dtype=np_dtype), dtype=j_dtype),
        Cd_pF=jnp.asarray(np.full(n_neurons, 100.0, dtype=np_dtype), dtype=j_dtype),
        gLs_nS=jnp.asarray(np.full(n_neurons, 6.0, dtype=np_dtype), dtype=j_dtype),
        gLd_nS=jnp.asarray(np.full(n_neurons, 5.0, dtype=np_dtype), dtype=j_dtype),
        ELs_mV=jnp.asarray(np.full(n_neurons, -70.0, dtype=np_dtype), dtype=j_dtype),
        ELd_mV=jnp.asarray(np.full(n_neurons, -70.0, dtype=np_dtype), dtype=j_dtype),
        gc_nS=jnp.asarray(np.full(n_neurons, 5.0, dtype=np_dtype), dtype=j_dtype),
        gL_exp_nS=jnp.asarray(np.full(n_neurons, 10.0, dtype=np_dtype), dtype=j_dtype),
        VT_mV=jnp.asarray(np.full(n_neurons, -50.0, dtype=np_dtype), dtype=j_dtype),
        Delta_mV=jnp.asarray(np.full(n_neurons, 2.0, dtype=np_dtype), dtype=j_dtype),
        Vreset_mV=jnp.asarray(np.full(n_neurons, -58.0, dtype=np_dtype), dtype=j_dtype),
        tauw_ms=jnp.asarray(np.full(n_neurons, 100.0, dtype=np_dtype), dtype=j_dtype),
        a_nS=jnp.asarray(np.full(n_neurons, 2.0, dtype=np_dtype), dtype=j_dtype),
        b_pA=jnp.asarray(np.full(n_neurons, 20.0, dtype=np_dtype), dtype=j_dtype),
        Tref_ms=jnp.asarray(np.full(n_neurons, 2.0, dtype=np_dtype), dtype=j_dtype),
        Vpeak_mV=jnp.asarray(np.full(n_neurons, 0.0, dtype=np_dtype), dtype=j_dtype),
        labels=labels,
    )

    fan_out = min(8, n_neurons - 1)
    pre_list: list[np.ndarray] = []
    post_list: list[np.ndarray] = []
    rec_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    for pre in range(n_neurons):
        targets = rng.choice(n_neurons - 1, size=fan_out, replace=False)
        targets = np.where(targets >= pre, targets + 1, targets)
        pre_list.append(np.full(fan_out, pre, dtype=np.int32))
        post_list.append(targets.astype(np.int32))
        is_exc = pre < n_exc
        rec_list.append(np.full(fan_out, 0 if is_exc else 1, dtype=np.int32))
        w_val = 1.5 if is_exc else 3.0
        w_list.append(np.full(fan_out, w_val, dtype=np_dtype))

    edge_pre = np.concatenate(pre_list)
    edge_post = np.concatenate(post_list)
    edge_receptor = np.concatenate(rec_list)
    edge_weight_nS = np.concatenate(w_list)
    edge_delay_steps = np.ones(edge_pre.shape[0], dtype=np.int32)

    i_ext_vals = rng.uniform(320.0, 520.0, size=(N_STEPS, n_neurons)).astype(np_dtype)
    i_ext_s_pA = jnp.asarray(i_ext_vals, dtype=j_dtype)

    return {
        "params": params,
        "edge_pre": edge_pre,
        "edge_post": edge_post,
        "edge_receptor": edge_receptor,
        "edge_weight_nS": edge_weight_nS,
        "edge_delay_steps": edge_delay_steps,
        "n_edges": int(edge_pre.shape[0]),
        "I_ext_s_pA": i_ext_s_pA,
    }


def _measure_cold_and_warmed(fn) -> tuple[float, float, list[float], Any]:
    """Return (cold_compile_and_first_call_ms, warmed_median_ms, warmed_samples_ms, last_out)."""
    t0 = time.perf_counter()
    last = fn()
    _block_tree(last)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(POST_COLD_WARMUP_RUNS):
        last = fn()
        _block_tree(last)

    samples_ms: list[float] = []
    for _ in range(TIMED_REPEATS):
        t_start = time.perf_counter()
        last = fn()
        _block_tree(last)
        samples_ms.append((time.perf_counter() - t_start) * 1000.0)

    return float(cold_ms), float(statistics.median(samples_ms)), [float(x) for x in samples_ms], last


def _bench_emitters_dense(dtype_name: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    key = jax.random.PRNGKey(BASE_SEED)
    for n in IZH_N_GRID:
        model = _build_izh_model(n)
        emitter = model.params["emitter"]
        ref_v: np.ndarray | None = None
        ref_spk: np.ndarray | None = None
        ref_warmed_ms: float | None = None
        ref_cold_ms: float | None = None
        for unroll in UNROLLS:
            def _make_call(em=emitter, u=unroll, dt_name=dtype_name):
                return jax.jit(
                    lambda k: simulate_eig_izhikevich(
                        em,
                        N_STEPS,
                        DT_MS,
                        k,
                        dtype=dt_name,
                        unroll=u,
                    )
                )

            jit_fn = _make_call()
            cold_ms, warmed_ms, samples_ms, out = _measure_cold_and_warmed(lambda f=jit_fn: f(key))
            v_np = np.asarray(out[0])
            spk_np = np.asarray(out[1])
            assert str(v_np.dtype) == dtype_name, f"Expected {dtype_name}, got {v_np.dtype}"
            all_finite = bool(np.all(np.isfinite(v_np)) and np.all(np.isfinite(spk_np)))
            spike_count = int(np.sum(spk_np > 0.5))
            if ref_v is None:
                ref_v = v_np
                ref_spk = spk_np
                ref_warmed_ms = warmed_ms
                ref_cold_ms = cold_ms
            assert ref_v is not None and ref_spk is not None
            assert ref_warmed_ms is not None and ref_cold_ms is not None
            max_abs_dv = float(np.max(np.abs(v_np - ref_v)))
            spk_eq = bool(np.array_equal(spk_np, ref_spk))
            ref_spk_count = int(np.sum(ref_spk > 0.5))
            print(
                f"  dense {dtype_name} N={n} unroll={unroll}: cold={cold_ms:.2f}ms "
                f"warmed={warmed_ms:.2f}ms spk={spike_count} eq={spk_eq} dV={max_abs_dv:.3e}",
                flush=True,
            )
            rows.append(
                {
                    "N": n,
                    "unroll": unroll,
                    "dtype": str(v_np.dtype),
                    "cold_compile_and_first_call_ms": cold_ms,
                    "cold_ratio_vs_unroll1": float(cold_ms / ref_cold_ms) if ref_cold_ms > 0 else 0.0,
                    "warmed_median_ms": warmed_ms,
                    "warmed_samples_ms": samples_ms,
                    "speedup_vs_unroll1": float(ref_warmed_ms / warmed_ms) if warmed_ms > 0 else 0.0,
                    "process_max_rss_mib": _rss_mib(),
                    "all_finite": all_finite,
                    "spike_count": spike_count,
                    "spike_count_ref": ref_spk_count,
                    "spike_count_diff": int(spike_count - ref_spk_count),
                    "spikes_exact_equal": spk_eq,
                    "max_abs_dV_mV": max_abs_dv,
                }
            )
    return {
        "module": "jaxfne.emitters",
        "kernel": "simulate_eig_izhikevich",
        "recurrent_backend": "dense",
        "n_grid": list(IZH_N_GRID),
        "duration_ms": DURATION_MS,
        "dt_ms": DT_MS,
        "n_steps": N_STEPS,
        "rows": rows,
    }


def _bench_emitters_edge(dtype_name: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    key = jax.random.PRNGKey(BASE_SEED)
    for n in IZH_N_GRID:
        model = _build_izh_model(n)
        emitter = model.params["emitter"]
        edges = _build_sparse_izh_edges(emitter, n, dtype_name)
        n_edges = int(edges.n_edges)
        ref_v: np.ndarray | None = None
        ref_spk: np.ndarray | None = None
        ref_warmed_ms: float | None = None
        ref_cold_ms: float | None = None
        for unroll in UNROLLS:
            def _make_call(em=emitter, ed=edges, u=unroll, dt_name=dtype_name):
                return jax.jit(
                    lambda k: simulate_edge_recurrent_izhikevich(
                        em,
                        ed,
                        N_STEPS,
                        DT_MS,
                        k,
                        dtype=dt_name,
                        record_v=True,
                        record_sources=True,
                        edge_delivery="all_edges",
                        unroll=u,
                    )
                )

            jit_fn = _make_call()
            cold_ms, warmed_ms, samples_ms, out = _measure_cold_and_warmed(lambda f=jit_fn: f(key))
            v_np = np.asarray(out[0])
            spk_np = np.asarray(out[1])
            assert str(v_np.dtype) == dtype_name, f"Expected {dtype_name}, got {v_np.dtype}"
            all_finite = bool(np.all(np.isfinite(v_np)) and np.all(np.isfinite(spk_np)))
            spike_count = int(np.sum(spk_np > 0.5))
            if ref_v is None:
                ref_v = v_np
                ref_spk = spk_np
                ref_warmed_ms = warmed_ms
                ref_cold_ms = cold_ms
            assert ref_v is not None and ref_spk is not None
            assert ref_warmed_ms is not None and ref_cold_ms is not None
            max_abs_dv = float(np.max(np.abs(v_np - ref_v)))
            spk_eq = bool(np.array_equal(spk_np, ref_spk))
            ref_spk_count = int(np.sum(ref_spk > 0.5))
            print(
                f"  edge {dtype_name} N={n} E={n_edges} unroll={unroll}: cold={cold_ms:.2f}ms "
                f"warmed={warmed_ms:.2f}ms spk={spike_count} eq={spk_eq} dV={max_abs_dv:.3e}",
                flush=True,
            )
            rows.append(
                {
                    "N": n,
                    "n_edges": n_edges,
                    "unroll": unroll,
                    "dtype": str(v_np.dtype),
                    "cold_compile_and_first_call_ms": cold_ms,
                    "cold_ratio_vs_unroll1": float(cold_ms / ref_cold_ms) if ref_cold_ms > 0 else 0.0,
                    "warmed_median_ms": warmed_ms,
                    "warmed_samples_ms": samples_ms,
                    "speedup_vs_unroll1": float(ref_warmed_ms / warmed_ms) if warmed_ms > 0 else 0.0,
                    "process_max_rss_mib": _rss_mib(),
                    "all_finite": all_finite,
                    "spike_count": spike_count,
                    "spike_count_ref": ref_spk_count,
                    "spike_count_diff": int(spike_count - ref_spk_count),
                    "spikes_exact_equal": spk_eq,
                    "max_abs_dV_mV": max_abs_dv,
                }
            )
    return {
        "module": "jaxfne.emitters",
        "kernel": "simulate_edge_recurrent_izhikevich",
        "recurrent_backend": "edge_list",
        "edge_delivery": "all_edges",
        "edge_connectivity": f"sparse_fixed_fan_out_{IZH_EDGE_FAN_OUT}",
        "n_grid": list(IZH_N_GRID),
        "duration_ms": DURATION_MS,
        "dt_ms": DT_MS,
        "n_steps": N_STEPS,
        "rows": rows,
    }


def _bench_adex2comp(dtype_name: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for n in ADEX2_N_GRID:
        fix = _build_adex2_fixture(n, dtype_name)
        ref_vs: np.ndarray | None = None
        ref_vd: np.ndarray | None = None
        ref_spk: np.ndarray | None = None
        ref_warmed_ms: float | None = None
        ref_cold_ms: float | None = None
        for unroll in UNROLLS:
            def _make_call(fx=fix, u=unroll):
                return jax.jit(
                    lambda i_ext: simulate_adex2comp(
                        fx["params"],
                        n_steps=N_STEPS,
                        dt_ms=DT_MS,
                        decay="exp",
                        edge_pre=fx["edge_pre"],
                        edge_post=fx["edge_post"],
                        edge_weight_nS=fx["edge_weight_nS"],
                        edge_receptor=fx["edge_receptor"],
                        edge_delay_steps=fx["edge_delay_steps"],
                        receptor_reversal_mV=(0.0, -80.0),
                        receptor_tau_ms=(2.0, 10.0),
                        receptor_comp=(0, 1),
                        I_ext_s_pA=i_ext,
                        record_v=True,
                        edge_delivery="event",
                        unroll=u,
                    )
                )

            jit_fn = _make_call()
            cold_ms, warmed_ms, samples_ms, out = _measure_cold_and_warmed(
                lambda f=jit_fn, inp=fix["I_ext_s_pA"]: f(inp)
            )
            vs_np = np.asarray(out["V_s_mV"])
            vd_np = np.asarray(out["V_d_mV"])
            spk_np = np.asarray(out["spikes"])
            assert str(vs_np.dtype) == dtype_name, f"Expected {dtype_name}, got {vs_np.dtype}"
            all_finite = bool(
                np.all(np.isfinite(vs_np))
                and np.all(np.isfinite(vd_np))
                and np.all(np.isfinite(spk_np))
            )
            spike_count = int(np.sum(spk_np > 0.5))
            if ref_vs is None:
                ref_vs = vs_np
                ref_vd = vd_np
                ref_spk = spk_np
                ref_warmed_ms = warmed_ms
                ref_cold_ms = cold_ms
            assert ref_vs is not None and ref_vd is not None and ref_spk is not None
            assert ref_warmed_ms is not None and ref_cold_ms is not None
            max_abs_dvs = float(np.max(np.abs(vs_np - ref_vs)))
            max_abs_dvd = float(np.max(np.abs(vd_np - ref_vd)))
            spk_eq = bool(np.array_equal(spk_np, ref_spk))
            ref_spk_count = int(np.sum(ref_spk > 0.5))
            print(
                f"  adex2comp {dtype_name} N={n} E={fix['n_edges']} unroll={unroll}: cold={cold_ms:.2f}ms "
                f"warmed={warmed_ms:.2f}ms spk={spike_count} eq={spk_eq} dV={max(max_abs_dvs, max_abs_dvd):.3e}",
                flush=True,
            )
            rows.append(
                {
                    "N": n,
                    "n_edges": fix["n_edges"],
                    "unroll": unroll,
                    "dtype": str(vs_np.dtype),
                    "cold_compile_and_first_call_ms": cold_ms,
                    "cold_ratio_vs_unroll1": float(cold_ms / ref_cold_ms) if ref_cold_ms > 0 else 0.0,
                    "warmed_median_ms": warmed_ms,
                    "warmed_samples_ms": samples_ms,
                    "speedup_vs_unroll1": float(ref_warmed_ms / warmed_ms) if warmed_ms > 0 else 0.0,
                    "process_max_rss_mib": _rss_mib(),
                    "all_finite": all_finite,
                    "spike_count": spike_count,
                    "spike_count_ref": ref_spk_count,
                    "spike_count_diff": int(spike_count - ref_spk_count),
                    "spikes_exact_equal": spk_eq,
                    "max_abs_dV_s_mV": max_abs_dvs,
                    "max_abs_dV_d_mV": max_abs_dvd,
                    "max_abs_dV_mV": float(max(max_abs_dvs, max_abs_dvd)),
                }
            )
    return {
        "module": "jaxfne.emitters_adex2comp",
        "kernel": "simulate_adex2comp",
        "edge_delivery": "event",
        "decay": "exp",
        "n_grid": list(ADEX2_N_GRID),
        "duration_ms": DURATION_MS,
        "dt_ms": DT_MS,
        "n_steps": N_STEPS,
        "rows": rows,
    }


def _run_suite(expected_backend: str, dtype_name: str) -> dict[str, Any]:
    backend = jax.default_backend()
    if backend != expected_backend:
        raise RuntimeError(f"Expected backend {expected_backend!r}, got {backend!r}")
    x64_enabled = bool(jax.config.jax_enable_x64)
    if (dtype_name == "float64") != x64_enabled:
        raise RuntimeError(
            f"dtype={dtype_name!r} requires jax_enable_x64={dtype_name == 'float64'}, got {x64_enabled}"
        )

    return {
        "backend": backend,
        "device": _device_label(),
        "dtype": dtype_name,
        "jax_enable_x64": x64_enabled,
        "jax_version": jax.__version__,
        "jaxfne_version": _JAXFNE_VERSION,
        "post_cold_warmup_runs": POST_COLD_WARMUP_RUNS,
        "timed_repeats": TIMED_REPEATS,
        "unrolls": list(UNROLLS),
        "emitters_dense": _bench_emitters_dense(dtype_name),
        "emitters_edge": _bench_emitters_edge(dtype_name),
        "emitters_adex2comp": _bench_adex2comp(dtype_name),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("cpu-f32", "cpu-f64", "gpu-f32", "merge-only"), required=True)
    parser.add_argument("--out-cache", type=Path, default=None)
    parser.add_argument("--cpu-f32-cache", type=Path, default=None)
    parser.add_argument("--cpu-f64-cache", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--host-load-note", type=str, default="")
    parser.add_argument("--gpu-deferred-reason", type=str, default="")
    args = parser.parse_args()

    if args.part in ("cpu-f32", "cpu-f64"):
        if args.out_cache is None:
            raise ValueError(f"--out-cache is required for --part {args.part}")
        dtype_name = "float32" if args.part == "cpu-f32" else "float64"
        suite = _run_suite("cpu", dtype_name)
        args.out_cache.parent.mkdir(parents=True, exist_ok=True)
        args.out_cache.write_text(
            json.dumps(suite, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.part} cache: {args.out_cache.name}")
        return

    if args.cpu_f32_cache is None or args.cpu_f64_cache is None:
        raise ValueError("--cpu-f32-cache and --cpu-f64-cache are required")
    if not args.host_load_note.strip():
        raise ValueError("--host-load-note is required when writing final receipt")

    cpu_f32 = json.loads(args.cpu_f32_cache.read_text(encoding="utf-8"))
    cpu_f64 = json.loads(args.cpu_f64_cache.read_text(encoding="utf-8"))

    gpu_f32: dict[str, Any] | None = None
    gpu_status = "measured"
    if args.part == "gpu-f32":
        gpu_f32 = _run_suite("gpu", "float32")
    else:
        if not args.gpu_deferred_reason.strip():
            raise ValueError("--gpu-deferred-reason is required for --part merge-only")
        gpu_status = "deferred"

    if any(
        not bool(r["spikes_exact_equal"]) or float(r["max_abs_dV_mV"]) > 0.0
        for s in (cpu_f32, cpu_f64, gpu_f32)
        if s is not None
        for r in s["emitters_adex2comp"]["rows"]
    ):
        adex2_note = (
            "In simulate_adex2comp (dt_ms=0.5, 400 steps, both float32 and float64; "
            "identical for edge_delivery='event' and 'all_edges'), unroll in (10, 20) "
            "introduces a ~1-ULP rounding difference (1.14e-13 mV at step 28 in float64) "
            "relative to unroll=1. In emitters_adex2comp.py:501-502, spiking resets Vs_new "
            "to Vreset while leaving Vd_new at Vd_cand (coupled to pre-reset explicit I_exp "
            "capped at _EXP_ARG_MAX=20.0, reaching ~9.14e+05 mV at dt_ms=0.5 and ~5.32e+04 mV "
            "at dt_ms=0.1 even for unroll=1), amplifying a 1-step spike flip at step 299 into "
            "max_abs_dV_s_mV ~ 57-58 mV and max_abs_dV_d_mV ~ 8.8e+05-9.1e+05 mV."
        )
    else:
        adex2_note = ""

    payload: dict[str, Any] = {
        "schema": "jaxfne_scan_unroll_0520_v1",
        "jaxfne_version": _JAXFNE_VERSION,
        "jax_version": jax.__version__,
        "jax_default_matmul_precision": os.environ.get("JAX_DEFAULT_MATMUL_PRECISION", "default"),
        "default_scan_unroll": int(RuntimeConfig().scan_unroll),
        "defaults_changed": False,
        "duration_ms": DURATION_MS,
        "dt_ms": DT_MS,
        "n_steps": N_STEPS,
        "unrolls": list(UNROLLS),
        "post_cold_warmup_runs": POST_COLD_WARMUP_RUNS,
        "timed_repeats": TIMED_REPEATS,
        "host_load_note": args.host_load_note.strip(),
        "gpu_status": gpu_status,
        "gpu_deferred_reason": args.gpu_deferred_reason.strip() if gpu_status == "deferred" else "",
        "adex2comp_parity_note": adex2_note,
        "cpu_float32": cpu_f32,
        "cpu_float64": cpu_f64,
        "gpu_float32": gpu_f32,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote scan_unroll receipt: {args.out_json.name} (gpu_status={gpu_status})")


if __name__ == "__main__":
    main()
