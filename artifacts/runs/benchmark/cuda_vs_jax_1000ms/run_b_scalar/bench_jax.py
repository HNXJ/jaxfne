"""JAX benchmark runner for Izhikevich E/I circuit (T = 1000.0 ms, dt = 0.1 ms)."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

DT_MS = 0.1
N_STEPS = 10000
STEPS_PER_BIN = 10
N_BINS = 1000


def _load_inputs(inputs_dir: Path, n: int, dtype_str: str) -> tuple[np.ndarray, ...]:
    npz = np.load(inputs_dir / f"inputs_N{n}_seed0.npz")
    np_dtype = np.float32 if dtype_str == "float32" else np.float64
    w_t = np.ascontiguousarray(npz["W"].T, dtype=np_dtype)
    a = np.asarray(npz["a"], dtype=np_dtype)
    b = np.asarray(npz["b"], dtype=np_dtype)
    c = np.asarray(npz["c"], dtype=np_dtype)
    d = np.asarray(npz["d"], dtype=np_dtype)
    i_ext = np.asarray(npz["I_ext"], dtype=np_dtype)
    v0 = np.asarray(npz["v0"], dtype=np_dtype)
    u0 = np.asarray(npz["u0"], dtype=np_dtype)
    return w_t, a, b, c, d, i_ext, v0, u0


def _make_step_fn(jdtype: Any, dt_val: float):
    dt = jnp.asarray(dt_val, dtype=jdtype)
    c_04 = jnp.asarray(0.04, dtype=jdtype)
    c_5 = jnp.asarray(5.0, dtype=jdtype)
    c_140 = jnp.asarray(140.0, dtype=jdtype)
    c_30 = jnp.asarray(30.0, dtype=jdtype)

    def step_fn(carry, _, w_t, a, b, c, d, i_ext):
        v, u, prev_spikes = carry
        syn = prev_spikes @ w_t
        i_tot = i_ext + syn
        dv = c_04 * v * v + c_5 * v + c_140 - u + i_tot
        du = a * (b * v - u)
        v_next = v + dt * dv
        u_next = u + dt * du
        spiked = v_next >= c_30
        v_new = jnp.where(spiked, c, v_next)
        u_new = jnp.where(spiked, u_next + d, u_next)
        spikes = spiked.astype(jdtype)
        return (v_new, u_new, spikes), (v_new, spikes)

    return step_fn


def _build_scan_fn(
    b_size: int,
    n: int,
    dtype_str: str,
    unroll: int,
    output_mode: str,
    n_steps: int = N_STEPS,
):
    jdtype = jnp.float32 if dtype_str == "float32" else jnp.float64
    step_fn = _make_step_fn(jdtype, DT_MS)

    if output_mode == "full_v":
        def run_full_v(w_t, a, b, c, d, i_ext, v0, u0):
            v_init = jnp.broadcast_to(v0[None, :], (b_size, n))
            u_init = jnp.broadcast_to(u0[None, :], (b_size, n))
            s_init = jnp.zeros((b_size, n), dtype=jdtype)
            init = (v_init, u_init, s_init)

            def body(carry, _):
                new_carry, (v_new, _spikes) = step_fn(carry, None, w_t, a, b, c, d, i_ext)
                return new_carry, v_new

            _, v_trace = jax.lax.scan(body, init, xs=None, length=n_steps, unroll=unroll)
            return v_trace

        return run_full_v

    if output_mode == "full_vs":
        def run_full_vs(w_t, a, b, c, d, i_ext, v0, u0):
            v_init = jnp.broadcast_to(v0[None, :], (b_size, n))
            u_init = jnp.broadcast_to(u0[None, :], (b_size, n))
            s_init = jnp.zeros((b_size, n), dtype=jdtype)
            init = (v_init, u_init, s_init)

            def body(carry, _):
                return step_fn(carry, None, w_t, a, b, c, d, i_ext)

            _, (v_trace, s_trace) = jax.lax.scan(body, init, xs=None, length=n_steps, unroll=unroll)
            return v_trace, s_trace

        return run_full_vs

    if output_mode == "binned_spikes":
        if unroll in (1, 10):
            n_bins = n_steps // STEPS_PER_BIN

            def run_binned(w_t, a, b, c, d, i_ext, v0, u0):
                v_init = jnp.broadcast_to(v0[None, :], (b_size, n))
                u_init = jnp.broadcast_to(u0[None, :], (b_size, n))
                s_init = jnp.zeros((b_size, n), dtype=jdtype)

                def inner_step(carry_acc, _):
                    carry, acc = carry_acc
                    new_carry, (_v_new, spikes) = step_fn(carry, None, w_t, a, b, c, d, i_ext)
                    return (new_carry, acc + spikes), None

                def outer_bin(carry, _):
                    acc0 = jnp.zeros((b_size, n), dtype=jdtype)
                    (new_carry, bin_sum), _ = jax.lax.scan(
                        inner_step, (carry, acc0), xs=None, length=STEPS_PER_BIN, unroll=unroll
                    )
                    return new_carry, bin_sum

                _, bins = jax.lax.scan(
                    outer_bin, (v_init, u_init, s_init), xs=None, length=n_bins, unroll=1
                )
                return bins

            return run_binned

        if unroll == 20:
            n_chunks = n_steps // 20

            def run_binned_u20(w_t, a, b, c, d, i_ext, v0, u0):
                v_init = jnp.broadcast_to(v0[None, :], (b_size, n))
                u_init = jnp.broadcast_to(u0[None, :], (b_size, n))
                s_init = jnp.zeros((b_size, n), dtype=jdtype)
                step_idx = jnp.arange(20)

                def inner_step(carry_accs, idx):
                    carry, acc0, acc1 = carry_accs
                    new_carry, (_v_new, spikes) = step_fn(carry, None, w_t, a, b, c, d, i_ext)
                    is_first = idx < 10
                    acc0 = jnp.where(is_first, acc0 + spikes, acc0)
                    acc1 = jnp.where(is_first, acc1, acc1 + spikes)
                    return (new_carry, acc0, acc1), None

                def outer_chunk(carry, _):
                    z = jnp.zeros((b_size, n), dtype=jdtype)
                    (new_carry, b0, b1), _ = jax.lax.scan(
                        inner_step, (carry, z, z), xs=step_idx, unroll=20
                    )
                    return new_carry, jnp.stack([b0, b1], axis=0)

                _, chunks = jax.lax.scan(
                    outer_chunk, (v_init, u_init, s_init), xs=None, length=n_chunks, unroll=1
                )
                return chunks.reshape((n_chunks * 2, b_size, n))

            return run_binned_u20

        raise ValueError(f"Unsupported unroll={unroll} for binned_spikes")

    raise ValueError(f"Unknown output_mode={output_mode!r}")


def _time_stats(times_ms: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr = float(q75 - q25)
    rtf = 1000.0 / med if med > 0.0 else float("inf")
    return med, iqr, rtf


def run_scan_benchmark(
    inputs_dir: Path,
    n: int,
    b_size: int,
    dtype_str: str,
    device_kind: str,
    unroll: int,
    output_mode: str,
    n_warm: int = 10,
) -> dict[str, Any]:
    """Run a stripped jax.lax.scan benchmark cell and return a result dict."""
    devs = jax.devices(device_kind)
    if not devs:
        return {"skipped_reason": f"no {device_kind} device available"}
    dev = devs[0]

    arrays_np = _load_inputs(inputs_dir, n, dtype_str)
    with jax.default_device(dev):
        arrays_dev = tuple(jax.device_put(a, dev) for a in arrays_np)
        jax.block_until_ready(arrays_dev)

        fn = _build_scan_fn(b_size, n, dtype_str, unroll, output_mode)
        fn_jit = jax.jit(fn)

        t0 = time.perf_counter()
        compiled = fn_jit.lower(*arrays_dev).compile()
        compile_ms = (time.perf_counter() - t0) * 1000.0

        # 1 warmup run + wall-time guard for slow CPU cells
        t_w0 = time.perf_counter()
        out = compiled(*arrays_dev)
        jax.block_until_ready(out)
        warm0_s = time.perf_counter() - t_w0

        if device_kind == "cpu" and warm0_s > 25.0:
            return {
                "compile_ms": round(compile_ms, 3),
                "median_ms": round(warm0_s * 1000.0, 3),
                "iqr_ms": 0.0,
                "rtf": round(1000.0 / (warm0_s * 1000.0), 4),
                "skipped_reason": f"cpu_single_run_exceeded_25s ({warm0_s:.1f}s)",
            }

        runs_to_do = 3 if (device_kind == "cpu" and warm0_s > 5.0) else n_warm
        times_ms: list[float] = []
        for _ in range(runs_to_do):
            t1 = time.perf_counter()
            out = compiled(*arrays_dev)
            jax.block_until_ready(out)
            times_ms.append((time.perf_counter() - t1) * 1000.0)

    med, iqr, rtf = _time_stats(times_ms)
    return {
        "compile_ms": round(compile_ms, 3),
        "median_ms": round(med, 3),
        "iqr_ms": round(iqr, 3),
        "rtf": round(rtf, 4),
        "skipped_reason": None,
    }


def run_jaxfne_benchmark(
    n: int,
    b_size: int,
    dtype_str: str,
    n_warm: int = 10,
) -> dict[str, Any]:
    """Run nearest jaxfne.construct / jaxfne.simulate Izhikevich benchmark (B=1)."""
    if b_size != 1:
        return {"skipped_reason": "jaxfne.simulate is B=1 only"}

    import jaxfne

    cfg = (
        jaxfne.configuration()
        .network(name="bench", kind="cortical_column", n=n, cell_types={"E": 0.80, "PV": 0.20})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="declared_proxy", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m"])
        .runtime(dtype=dtype_str, backend="gpu", jit=True)
    )
    model = jaxfne.construct(cfg)

    # First call includes JIT compilation + execution
    t0 = time.perf_counter()
    sig0 = jaxfne.simulate(
        model, duration_ms=1000.0, dt_ms=DT_MS, seed=0, record_sources=False, record_fields=False
    )
    jax.block_until_ready(sig0.spikes)
    first_ms = (time.perf_counter() - t0) * 1000.0

    # Extra warmup
    sig1 = jaxfne.simulate(
        model, duration_ms=1000.0, dt_ms=DT_MS, seed=0, record_sources=False, record_fields=False
    )
    jax.block_until_ready(sig1.spikes)

    times_ms: list[float] = []
    for _ in range(n_warm):
        t1 = time.perf_counter()
        sig = jaxfne.simulate(
            model, duration_ms=1000.0, dt_ms=DT_MS, seed=0, record_sources=False, record_fields=False
        )
        jax.block_until_ready(sig.spikes)
        times_ms.append((time.perf_counter() - t1) * 1000.0)

    med, iqr, rtf = _time_stats(times_ms)
    compile_ms = max(0.0, first_ms - med)
    return {
        "compile_ms": round(compile_ms, 3),
        "median_ms": round(med, 3),
        "iqr_ms": round(iqr, 3),
        "rtf": round(rtf, 4),
        "skipped_reason": None,
    }


def dump_gate(inputs_dir: Path, out_dir: Path, n: int, dtype_str: str, n_steps: int = 1000) -> None:
    """Dump 100 ms (1000 steps) B=1 GPU lax.scan(unroll=1) v and spikes for gate comparison."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = jax.devices("gpu")[0]
    arrays_np = _load_inputs(inputs_dir, n, dtype_str)
    with jax.default_device(dev):
        arrays_dev = tuple(jax.device_put(a, dev) for a in arrays_np)
        fn = _build_scan_fn(1, n, dtype_str, unroll=1, output_mode="full_vs", n_steps=n_steps)
        v_trace, s_trace = jax.jit(fn)(*arrays_dev)
        jax.block_until_ready((v_trace, s_trace))
        np_dtype = np.float32 if dtype_str == "float32" else np.float64
        np.asarray(v_trace[:, 0, :], dtype=np_dtype).tofile(out_dir / f"v_jax_N{n}_{dtype_str}.bin")
        np.asarray(s_trace[:, 0, :], dtype=np_dtype).tofile(out_dir / f"s_jax_N{n}_{dtype_str}.bin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=Path("/tmp/_temp_cudabench/scratch/inputs"))
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--b", type=int, default=1)
    parser.add_argument("--dtype", choices=["float32", "float64"], required=True)
    parser.add_argument(
        "--variant",
        choices=[
            "jaxfne_default",
            "jax_scan_gpu_u1",
            "jax_scan_gpu_u10",
            "jax_scan_gpu_u20",
            "jax_scan_cpu_u1",
        ],
        required=True,
    )
    parser.add_argument("--output-mode", choices=["binned_spikes", "full_v"], default="binned_spikes")
    parser.add_argument("--n-warm", type=int, default=10)
    parser.add_argument("--dump-gate", type=Path, default=None)
    args = parser.parse_args()

    if args.dump_gate is not None:
        dump_gate(args.inputs_dir, args.dump_gate, args.n, args.dtype)
        print(json.dumps({"gate_dumped": True, "n": args.n, "dtype": args.dtype}))
        return

    if args.variant == "jaxfne_default":
        res = run_jaxfne_benchmark(args.n, args.b, args.dtype, n_warm=args.n_warm)
    else:
        dev_kind = "cpu" if args.variant == "jax_scan_cpu_u1" else "gpu"
        unroll = int(args.variant.split("_u")[-1])
        res = run_scan_benchmark(
            args.inputs_dir,
            args.n,
            args.b,
            args.dtype,
            dev_kind,
            unroll,
            args.output_mode,
            n_warm=args.n_warm,
        )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
