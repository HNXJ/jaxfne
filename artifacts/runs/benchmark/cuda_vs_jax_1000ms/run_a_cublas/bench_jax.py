"""JAX benchmark and gate runner for the CUDA vs JAX 1000 ms benchmark.

Supports:
  - Stripped ``jax.lax.scan`` on GPU (``unroll=1``, ``10``, ``20``)
  - Stripped ``jax.lax.scan`` on CPU (``unroll=1``)
  - ``jaxfne.construct`` / ``jaxfne.simulate`` (``B=1``) and ``simulate_batch`` (``B>1``)
  - Gate trace export for first 100 ms (1000 steps) at ``B=1``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Prevent JAX from preallocating most of the shared GPU memory.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

N_STEPS_TOTAL = 10_000
BIN_STEPS = 10
N_BINS = N_STEPS_TOTAL // BIN_STEPS
DT_MS = 0.1
N_WARM_RUNS = 10


def _jdtype(dtype_str: str):
    if dtype_str == "float32":
        return jnp.float32
    if dtype_str == "float64":
        return jnp.float64
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def _load_inputs_np(npz_path: Path, dtype_str: str) -> dict[str, np.ndarray]:
    np_dtype = np.float32 if dtype_str == "float32" else np.float64
    with np.load(npz_path) as data:
        return {k: np.ascontiguousarray(data[k], dtype=np_dtype) for k in ("W", "a", "b", "c", "d", "I_ext", "v0", "u0")}


def _make_init_state(v0: np.ndarray, u0: np.ndarray, b_size: int, dtype_str: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np_dtype = np.float32 if dtype_str == "float32" else np.float64
    n = v0.shape[0]
    if b_size == 1:
        return v0.copy(), u0.copy(), np.zeros((n,), dtype=np_dtype)
    offsets = (0.01 * np.arange(b_size, dtype=np_dtype))[:, None]
    v_init = np.broadcast_to(v0[None, :], (b_size, n)) + offsets
    u_init = np.broadcast_to(u0[None, :], (b_size, n)).copy()
    s_init = np.zeros((b_size, n), dtype=np_dtype)
    return np.ascontiguousarray(v_init, dtype=np_dtype), u_init, s_init


def _make_scan_fn(b_size: int, dtype_str: str, unroll: int, output_mode: str, n_steps: int = N_STEPS_TOTAL):
    jdtype = _jdtype(dtype_str)
    c004 = jnp.asarray(0.04, dtype=jdtype)
    c5 = jnp.asarray(5.0, dtype=jdtype)
    c140 = jnp.asarray(140.0, dtype=jdtype)
    c30 = jnp.asarray(30.0, dtype=jdtype)
    dt = jnp.asarray(DT_MS, dtype=jdtype)

    def one_step(v, u, prev_spikes, W_op, a, b, c, d, I_ext):
        if b_size == 1:
            syn = jnp.matmul(W_op, prev_spikes, precision=jax.lax.Precision.HIGHEST)
        else:
            syn = jnp.matmul(prev_spikes, W_op, precision=jax.lax.Precision.HIGHEST)
        i_tot = I_ext + syn
        dv = (c004 * v + c5) * v + c140 - u + i_tot
        du = a * (b * v - u)
        v_next = v + dt * dv
        u_next = u + dt * du
        fired = v_next >= c30
        v_reset = jnp.where(fired, c, v_next)
        u_reset = jnp.where(fired, u_next + d, u_next)
        spikes = fired.astype(jdtype)
        return v_reset, u_reset, spikes

    if output_mode == "full_v":
        def run_full_v(v0, u0, s0, W_op, a, b, c, d, I_ext):
            def step_fn(carry, _):
                v, u, s = carry
                v_r, u_r, spk = one_step(v, u, s, W_op, a, b, c, d, I_ext)
                return (v_r, u_r, spk), v_r

            (v_end, _, _), vs = jax.lax.scan(
                step_fn, (v0, u0, s0), xs=None, length=n_steps, unroll=unroll
            )
            return vs, v_end

        return run_full_v

    if output_mode == "gate":
        def run_gate(v0, u0, s0, W_op, a, b, c, d, I_ext):
            def step_fn(carry, _):
                v, u, s = carry
                v_r, u_r, spk = one_step(v, u, s, W_op, a, b, c, d, I_ext)
                return (v_r, u_r, spk), (v_r, spk)

            _, (vs, spks) = jax.lax.scan(
                step_fn, (v0, u0, s0), xs=None, length=n_steps, unroll=1
            )
            return vs, spks

        return run_gate

    if output_mode == "binned_spikes":
        n_bins = n_steps // BIN_STEPS
        if unroll == 1:
            # Single flat scan so XLA GPU can lower into one while-loop/command-buffer
            # without nested-scan host synchronization overhead.
            def run_binned(v0, u0, s0, W_op, a, b, c, d, I_ext):
                def step_fn(carry, _):
                    v, u, s = carry
                    v_r, u_r, spk = one_step(v, u, s, W_op, a, b, c, d, I_ext)
                    return (v_r, u_r, spk), (spk > 0)

                (v_end, _, _), spks_bool = jax.lax.scan(
                    step_fn, (v0, u0, s0), xs=None, length=n_steps, unroll=1
                )
                binned = spks_bool.reshape((n_bins, BIN_STEPS) + v0.shape).sum(
                    axis=1, dtype=jnp.int32
                )
                return binned, v_end

            return run_binned

        # For unroll=10 and unroll=20, unroll BIN_STEPS=10 steps in Python inside a single
        # flat scan of length n_bins=1000 (outer unroll=1 for 10, outer unroll=2 for 20).
        outer_unroll = max(1, unroll // BIN_STEPS)

        def run_binned_unrolled(v0, u0, s0, W_op, a, b, c, d, I_ext):
            def bin_fn(carry, _):
                v, u, s = carry
                acc = jnp.zeros_like(s, dtype=jnp.int32)
                for _ in range(BIN_STEPS):
                    v, u, s = one_step(v, u, s, W_op, a, b, c, d, I_ext)
                    acc = acc + s.astype(jnp.int32)
                return (v, u, s), acc

            (v_end, _, _), binned = jax.lax.scan(
                bin_fn, (v0, u0, s0), xs=None, length=n_bins, unroll=outer_unroll
            )
            return binned, v_end

        return run_binned_unrolled

    raise ValueError(f"Unsupported output_mode: {output_mode}")


def _time_callable(fn, args, n_warm: int = N_WARM_RUNS) -> tuple[float, float, float]:
    # First call: JIT compile + execute
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # One untimed warmup to stabilize clocks/allocator
    out = fn(*args)
    jax.block_until_ready(out)

    times_ms: list[float] = []
    for _ in range(n_warm):
        ts = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - ts) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    median_ms = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr_ms = float(q75 - q25)
    return compile_ms, median_ms, iqr_ms


def run_scan_benchmark(
    npz_path: Path,
    n: int,
    b_size: int,
    dtype_str: str,
    variant: str,
    output_mode: str,
    n_warm: int = N_WARM_RUNS,
) -> dict[str, Any]:
    if variant == "jax_cpu_unroll1":
        device = jax.devices("cpu")[0]
        unroll = 1
    elif variant.startswith("jax_scan_unroll"):
        gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
        if not gpu_devs:
            raise RuntimeError("No GPU device available in JAX")
        device = gpu_devs[0]
        unroll = int(variant.replace("jax_scan_unroll", ""))
    else:
        raise ValueError(f"Unknown scan variant: {variant}")

    inp = _load_inputs_np(npz_path, dtype_str)
    v0_np, u0_np, s0_np = _make_init_state(inp["v0"], inp["u0"], b_size, dtype_str)
    W_op_np = inp["W"] if b_size == 1 else np.ascontiguousarray(inp["W"].T)

    with jax.default_device(device):
        args = (
            jax.device_put(v0_np, device),
            jax.device_put(u0_np, device),
            jax.device_put(s0_np, device),
            jax.device_put(W_op_np, device),
            jax.device_put(inp["a"], device),
            jax.device_put(inp["b"], device),
            jax.device_put(inp["c"], device),
            jax.device_put(inp["d"], device),
            jax.device_put(inp["I_ext"], device),
        )
        fn = jax.jit(_make_scan_fn(b_size, dtype_str, unroll, output_mode, n_steps=N_STEPS_TOTAL))
        compile_ms, median_ms, iqr_ms = _time_callable(fn, args, n_warm=n_warm)

    return {
        "n": n,
        "b": b_size,
        "dtype": dtype_str,
        "variant": variant,
        "output_mode": output_mode,
        "compile_ms": round(compile_ms, 3),
        "median_ms": round(median_ms, 3),
        "iqr_ms": round(iqr_ms, 3),
        "rtf": round(1000.0 / median_ms, 3) if median_ms > 0 else None,
        "gate_pass": None,
        "max_dv": None,
        "spike_delta": None,
        "skipped_reason": None,
    }


def run_jaxfne_benchmark(
    n: int,
    b_size: int,
    dtype_str: str,
    output_mode: str,
    n_warm: int = N_WARM_RUNS,
) -> dict[str, Any]:
    import jaxfne as jtfne

    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=n, cell_types={"E": 0.80, "PV": 0.20})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="declared_proxy", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m"])
        .runtime(dtype=dtype_str, jit=True, recurrent_backend="dense", backend="gpu", seed=0)
    )
    model = jtfne.construct(cfg)

    if b_size == 1:
        sim = jtfne.simulation(
            duration_ms=1000.0,
            dt_ms=DT_MS,
            seed=0,
            record_fields=False,
            record_sources=False,
            runtime=jtfne.runtime(
                backend="gpu", dtype=dtype_str, jit=True, recurrent_backend="dense", seed=0
            ),
        )

        def call_once():
            sig = jtfne.simulate(model, sim)
            if output_mode == "binned_spikes":
                binned = sig.spikes.reshape(N_BINS, BIN_STEPS, n).sum(axis=1)
                return binned
            return sig.V_m
    else:
        sim = jtfne.simulation(
            duration_ms=1000.0,
            dt_ms=DT_MS,
            seed=0,
            record_fields=False,
            record_sources=True,
            runtime=jtfne.runtime(
                backend="gpu", dtype=dtype_str, jit=True, vmap=True, recurrent_backend="dense", seed=0
            ),
        )

        def call_once():
            out = model.simulate_batch(sim, n_seeds=b_size, seed=0)
            if output_mode == "binned_spikes":
                return out["spikes"].reshape(b_size, N_BINS, BIN_STEPS, n).sum(axis=2)
            return out["V_m"]

    t0 = time.perf_counter()
    res = call_once()
    jax.block_until_ready(res)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    # Warmup call
    res = call_once()
    jax.block_until_ready(res)

    times_ms: list[float] = []
    for _ in range(n_warm):
        ts = time.perf_counter()
        res = call_once()
        jax.block_until_ready(res)
        times_ms.append((time.perf_counter() - ts) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    median_ms = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr_ms = float(q75 - q25)

    return {
        "n": n,
        "b": b_size,
        "dtype": dtype_str,
        "variant": "jaxfne_default",
        "output_mode": output_mode,
        "compile_ms": round(compile_ms, 3),
        "median_ms": round(median_ms, 3),
        "iqr_ms": round(iqr_ms, 3),
        "rtf": round(1000.0 / median_ms, 3) if median_ms > 0 else None,
        "gate_pass": None,
        "max_dv": None,
        "spike_delta": None,
        "skipped_reason": None,
        "note": "wrapper-overhead timing (not trajectory-matched unless the gate passes)",
    }


def run_gate_dump(npz_path: Path, dtype_str: str, gate_steps: int, out_v: Path, out_s: Path) -> None:
    gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpu_devs:
        raise RuntimeError("No GPU device available in JAX for gate")
    device = gpu_devs[0]

    inp = _load_inputs_np(npz_path, dtype_str)
    v0_np, u0_np, s0_np = _make_init_state(inp["v0"], inp["u0"], 1, dtype_str)

    with jax.default_device(device):
        args = (
            jax.device_put(v0_np, device),
            jax.device_put(u0_np, device),
            jax.device_put(s0_np, device),
            jax.device_put(inp["W"], device),
            jax.device_put(inp["a"], device),
            jax.device_put(inp["b"], device),
            jax.device_put(inp["c"], device),
            jax.device_put(inp["d"], device),
            jax.device_put(inp["I_ext"], device),
        )
        fn = jax.jit(_make_scan_fn(1, dtype_str, 1, "gate", n_steps=gate_steps))
        vs, spks = fn(*args)
        jax.block_until_ready((vs, spks))

    np.save(out_v, np.asarray(vs))
    np.save(out_s, np.asarray(spks))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one JAX benchmark cell or gate trace.")
    parser.add_argument("--mode", choices=["bench", "gate", "info"], required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--n", type=int)
    parser.add_argument("--b", type=int, default=1)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--variant", type=str, default="jax_scan_unroll1")
    parser.add_argument("--output-mode", choices=["binned_spikes", "full_v"], default="binned_spikes")
    parser.add_argument("--warm-runs", type=int, default=N_WARM_RUNS)
    parser.add_argument("--gate-steps", type=int, default=1000)
    parser.add_argument("--out-v", type=Path)
    parser.add_argument("--out-s", type=Path)
    args = parser.parse_args()

    if args.mode == "info":
        info = {
            "jax_version": jax.__version__,
            "devices": [str(d) for d in jax.devices()],
            "gpu_devices": [str(d) for d in jax.devices() if d.platform == "gpu"],
            "python_version": sys.version,
            "numpy_version": np.__version__,
        }
        print(json.dumps(info))
        return

    if args.mode == "gate":
        run_gate_dump(args.inputs, args.dtype, args.gate_steps, args.out_v, args.out_s)
        print(json.dumps({"status": "ok"}))
        return

    if args.variant == "jaxfne_default":
        rec = run_jaxfne_benchmark(args.n, args.b, args.dtype, args.output_mode, n_warm=args.warm_runs)
    else:
        rec = run_scan_benchmark(
            args.inputs, args.n, args.b, args.dtype, args.variant, args.output_mode, n_warm=args.warm_runs
        )
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
