"""Targeted numerical diagnostics and batched comparisons for CUDA vs JAX consolidation."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
SCRATCH = Path("/tmp/_temp_cudabench/scratch")
GATE_DIR = SCRATCH / "gate"
INPUTS_A = SCRATCH / "inputs_a"
VENV_PY = Path("/tmp/_temp_cudabench/venv/bin/python")
OUT_JSON = BENCH_DIR / "batched_and_diagnostics.json"


def query_gpu_free_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def inspect_gate_traces() -> dict[str, Any]:
    """Inspect saved Run B gate traces for float32 divergence and float64 N=10000 failure."""
    out: dict[str, Any] = {}
    for n in (100, 1000):
        vj = np.fromfile(GATE_DIR / f"v_jax_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)
        sj = np.fromfile(GATE_DIR / f"s_jax_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)
        vc = np.fromfile(GATE_DIR / f"v_cuda_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)
        sc = np.fromfile(GATE_DIR / f"s_cuda_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)

        dv = np.abs(vj - vc)
        step_max = np.max(dv, axis=1)
        any_nz = np.where(step_max > 0.0)[0]
        any_1e3 = np.where(step_max > 1e-3)[0]
        spk_any = np.where((np.sum(sj, axis=1) > 0) | (np.sum(sc, axis=1) > 0))[0]
        spk_diff = np.where(np.any(np.abs(sj - sc) > 0.5, axis=1))[0]

        first_spk = int(spk_any[0]) if len(spk_any) else None
        pre_spk_max = float(np.max(step_max[:first_spk])) if first_spk and first_spk > 0 else float(step_max[0])
        out[f"f32_N{n}"] = {
            "first_nonzero_dv_step": int(any_nz[0]) + 1 if len(any_nz) else None,
            "first_nonzero_dv_ms": round((int(any_nz[0]) + 1) * 0.1, 1) if len(any_nz) else None,
            "first_dv_gt_1e3_ms": round((int(any_1e3[0]) + 1) * 0.1, 1) if len(any_1e3) else None,
            "first_any_spike_ms": round((first_spk + 1) * 0.1, 1) if first_spk is not None else None,
            "first_spike_mismatch_ms": round((int(spk_diff[0]) + 1) * 0.1, 1) if len(spk_diff) else None,
            "max_dv_before_first_spike": pre_spk_max,
            "max_dv_100ms": float(np.max(dv)),
        }

    # Ablation: compile Run B CUDA with --fmad=false on float32
    src_b = (BENCH_DIR / "run_b_scalar" / "bench_cuda.cu").read_text()
    ablation_src = SCRATCH / "bench_cuda_fmad_off.cu"
    ablation_bin = SCRATCH / "bench_cuda_fmad_off"
    ablation_src.write_text(src_b.replace("if (is_f64) {\n        opts.push_back(\"--fmad=false\");", "if (true) {\n        opts.push_back(\"--fmad=false\");"))

    import nvidia.cuda_nvrtc
    import nvidia.cuda_runtime

    nvrtc_dir = Path(list(nvidia.cuda_nvrtc.__path__)[0])
    rt_dir = Path(list(nvidia.cuda_runtime.__path__)[0])
    subprocess.run(
        [
            "g++", "-O3", "-std=c++17", "-x", "c++", str(ablation_src),
            f"-I{rt_dir / 'include'}", f"-I{nvrtc_dir / 'include'}",
            f"-L{nvrtc_dir / 'lib'}", f"-Wl,-rpath,{nvrtc_dir / 'lib'}",
            "-lcuda", "-l:libnvrtc.so.12", "-o", str(ablation_bin),
        ],
        check=True,
    )
    ablation_dir = SCRATCH / "gate_fmad_off"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    for n in (100, 1000):
        subprocess.run(
            [
                str(ablation_bin),
                "--inputs-dir", str(SCRATCH / "inputs"),
                "--source", str(ablation_src),
                "--n", str(n), "--b", "1", "--dtype", "float32",
                "--variant", "cuda_host_loop", "--output-mode", "full_v",
                "--n-steps", "1000", "--dump-gate", str(ablation_dir),
            ],
            check=True, stdout=subprocess.DEVNULL,
        )
        vj = np.fromfile(GATE_DIR / f"v_jax_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)
        sj = np.fromfile(GATE_DIR / f"s_jax_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)
        vc = np.fromfile(ablation_dir / f"v_cuda_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)
        sc = np.fromfile(ablation_dir / f"s_cuda_N{n}_float32.bin", dtype=np.float32).reshape(1000, n)
        dv = np.abs(vj - vc)
        step_max = np.max(dv, axis=1)
        any_1e3 = np.where(step_max > 1e-3)[0]
        spk_diff = np.where(np.any(np.abs(sj - sc) > 0.5, axis=1))[0]
        out[f"f32_fmad_off_N{n}"] = {
            "first_dv_gt_1e3_ms": round((int(any_1e3[0]) + 1) * 0.1, 1) if len(any_1e3) else None,
            "first_spike_mismatch_ms": round((int(spk_diff[0]) + 1) * 0.1, 1) if len(spk_diff) else None,
            "max_dv_100ms": float(np.max(dv)),
            "spike_delta_100ms": int(np.sum(np.abs(sj - sc) > 0.5)),
        }

    # Inspect N=10000 float64 strict failure
    vj64 = np.fromfile(GATE_DIR / "v_jax_N10000_float64.bin", dtype=np.float64).reshape(1000, 10000)
    vc64 = np.fromfile(GATE_DIR / "v_cuda_N10000_float64.bin", dtype=np.float64).reshape(1000, 10000)
    sj64 = np.fromfile(GATE_DIR / "s_jax_N10000_float64.bin", dtype=np.float64).reshape(1000, 10000)
    sc64 = np.fromfile(GATE_DIR / "s_cuda_N10000_float64.bin", dtype=np.float64).reshape(1000, 10000)
    dv64 = np.abs(vj64 - vc64)
    step_max64 = np.max(dv64, axis=1)
    spk_any64 = np.where((np.sum(sj64, axis=1) > 0) | (np.sum(sc64, axis=1) > 0))[0]
    over_tol = np.where(step_max64 > 1e-9)[0]
    first_spk64 = int(spk_any64[0]) if len(spk_any64) else None
    out["f64_N10000"] = {
        "first_any_spike_ms": round((first_spk64 + 1) * 0.1, 1) if first_spk64 is not None else None,
        "max_dv_before_first_spike": float(np.max(step_max64[:first_spk64])) if first_spk64 else None,
        "first_over_1e9_ms": round((int(over_tol[0]) + 1) * 0.1, 1) if len(over_tol) else None,
        "max_dv_100ms": float(np.max(dv64)),
        "spike_delta_100ms": int(np.sum(np.abs(sj64 - sc64) > 0.5)),
    }
    return out


def run_n1000_diag() -> list[dict[str, Any]]:
    """Compare nested vs flat binned_spikes vs jaxfne_default at B=1, N=1000, float32."""
    diag_script = SCRATCH / "n1000_diag_worker.py"
    diag_script.write_text(
        """import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
import json, time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

npz = np.load("/tmp/_temp_cudabench/scratch/inputs/inputs_N1000_seed0.npz")
dev = jax.devices("gpu")[0]
with jax.default_device(dev):
    W_T = jax.device_put(np.ascontiguousarray(npz["W"].T, dtype=np.float32), dev)
    a = jax.device_put(npz["a"].astype(np.float32), dev)
    b = jax.device_put(npz["b"].astype(np.float32), dev)
    c = jax.device_put(npz["c"].astype(np.float32), dev)
    d = jax.device_put(npz["d"].astype(np.float32), dev)
    ie = jax.device_put(npz["I_ext"].astype(np.float32), dev)
    v0 = jax.device_put(npz["v0"].astype(np.float32), dev)
    u0 = jax.device_put(npz["u0"].astype(np.float32), dev)
    s0 = jnp.zeros((1000,), dtype=jnp.float32)

    def one_step(v, u, s):
        syn = s @ W_T
        itot = ie + syn
        dv = 0.04 * v * v + 5.0 * v + 140.0 - u + itot
        du = a * (b * v - u)
        vn = v + 0.1 * dv
        un = u + 0.1 * du
        fired = vn >= 30.0
        return jnp.where(fired, c, vn), jnp.where(fired, un + d, un), fired.astype(jnp.float32)

    rows = []
    for unroll in (1, 10, 20):
        def make_flat(u_val):
            def fn(v_i, u_i, s_i):
                def body(carry, _):
                    v, u, s = carry
                    vn, un, spk = one_step(v, u, s)
                    return (vn, un, spk), spk
                _, spks = jax.lax.scan(body, (v_i, u_i, s_i), xs=None, length=10000, unroll=u_val)
                return spks.reshape(1000, 10, 1000).sum(axis=1)
            return jax.jit(fn)

        fn_jit = make_flat(unroll)
        t0 = time.perf_counter()
        comp = fn_jit.lower(v0, u0, s0).compile()
        compile_ms = (time.perf_counter() - t0) * 1000.0
        jax.block_until_ready(comp(v0, u0, s0))
        times = []
        for _ in range(10):
            t1 = time.perf_counter()
            out = comp(v0, u0, s0)
            jax.block_until_ready(out)
            times.append((time.perf_counter() - t1) * 1000.0)
        ms = dev.memory_stats()
        arr = np.asarray(times)
        rows.append({
            "kind": f"flat_scan_u{unroll}",
            "compile_ms": round(compile_ms, 3),
            "median_ms": round(float(np.median(arr)), 3),
            "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 3),
            "peak_vram_mib": round(ms.get("peak_bytes_in_use", 0) / (1024 * 1024), 2),
        })
print(json.dumps(rows))
"""
    )
    out = subprocess.check_output(
        [str(VENV_PY), str(diag_script)],
        env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def compile_cublas_bench() -> Path:
    import nvidia.cublas
    import nvidia.cuda_cccl
    import nvidia.cuda_nvcc
    import nvidia.cuda_nvrtc
    import nvidia.cuda_runtime

    cublas_dir = Path(list(nvidia.cublas.__path__)[0])
    cccl_dir = Path(list(nvidia.cuda_cccl.__path__)[0])
    nvcc_dir = Path(list(nvidia.cuda_nvcc.__path__)[0])
    nvrtc_dir = Path(list(nvidia.cuda_nvrtc.__path__)[0])
    rt_dir = Path(list(nvidia.cuda_runtime.__path__)[0])

    bin_path = SCRATCH / "bench_cuda_cublas"
    src_path = BENCH_DIR / "run_a_cublas" / "bench_cuda.cu"
    rpath = f"{rt_dir / 'lib'}:{cublas_dir / 'lib'}:{nvrtc_dir / 'lib'}"
    subprocess.run(
        [
            "g++", "-O3", "-std=c++17", "-x", "c++", str(src_path),
            f"-I{rt_dir / 'include'}", f"-I{nvcc_dir / 'include'}",
            f"-I{cccl_dir / 'include'}", f"-I{cublas_dir / 'include'}", f"-I{nvrtc_dir / 'include'}",
            f"-L{rt_dir / 'lib'}", f"-L{cublas_dir / 'lib'}", f"-L{nvrtc_dir / 'lib'}",
            f"-Wl,-rpath,{rpath}",
            "-l:libcudart.so.12", "-l:libcublas.so.12", "-l:libnvrtc.so.12", "-lcuda",
            "-o", str(bin_path),
        ],
        check=True,
    )
    return bin_path


def run_batched_suite(cuda_bin: Path, wall_cap_s: float = 330.0) -> list[dict[str, Any]]:
    t0 = time.monotonic()
    subprocess.run(
        [
            str(VENV_PY), str(BENCH_DIR / "run_a_cublas" / "make_inputs.py"),
            "--sizes", "100", "500", "1000", "3000",
            "--out-dir", str(INPUTS_A),
        ],
        check=True,
    )

    cells = [
        (b, dt, n)
        for b in (1, 16, 64)
        for dt, ns in (("float32", (100, 500, 1000, 3000)), ("float64", (100, 500, 1000)))
        for n in ns
    ]
    variants = ["jax_scan_unroll1", "jax_scan_unroll10", "jax_scan_unroll20", "jaxfne_default", "cuda_host", "cuda_graph"]
    records: list[dict[str, Any]] = []
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "JAX_DEFAULT_MATMUL_PRECISION": "highest"}

    for b, dt, n in cells:
        if time.monotonic() - t0 > wall_cap_s:
            records.append({"n": n, "b": b, "dtype": dt, "variant": "ALL_REMAINING", "skipped_reason": "batched_wall_cap"})
            break
        free_mib = query_gpu_free_mib()
        elem = 8 if dt == "float64" else 4
        est_mib = (n * n * elem + 1000 * b * n * elem) / (1024 * 1024)
        if est_mib + 300 > free_mib:
            records.append({"n": n, "b": b, "dtype": dt, "variant": "ALL", "skipped_reason": f"insufficient_vram (est {est_mib:.0f} + 300 > {free_mib} MiB)"})
            continue
        inp = INPUTS_A / f"inputs_N{n}_seed0.npz"
        for var in variants:
            if time.monotonic() - t0 > wall_cap_s:
                records.append({"n": n, "b": b, "dtype": dt, "variant": var, "skipped_reason": "batched_wall_cap"})
                continue
            try:
                if var.startswith("jax"):
                    proc = subprocess.run(
                        [
                            str(VENV_PY), str(BENCH_DIR / "run_a_cublas" / "bench_jax.py"),
                            "--mode", "bench", "--inputs", str(inp),
                            "--n", str(n), "--b", str(b), "--dtype", dt,
                            "--variant", var, "--output-mode", "binned_spikes",
                        ],
                        env=env, capture_output=True, text=True, timeout=120, check=True,
                    )
                else:
                    proc = subprocess.run(
                        [
                            str(cuda_bin),
                            "--mode", "bench", "--inputs", str(inp),
                            "--n", str(n), "--b", str(b), "--dtype", dt,
                            "--variant", var, "--output-mode", "binned_spikes",
                        ],
                        capture_output=True, text=True, timeout=120, check=True,
                    )
                rec = json.loads(proc.stdout.strip().splitlines()[-1])
                rec.setdefault("n", n)
                rec.setdefault("b", b)
                rec.setdefault("dtype", dt)
                rec.setdefault("variant", var)
                records.append(rec)
                print(f"BATCH B={b} {dt} N={n} {var}: med={rec.get('median_ms')} skip={rec.get('skipped_reason')}", flush=True)
            except Exception as exc:
                records.append({"n": n, "b": b, "dtype": dt, "variant": var, "skipped_reason": f"error: {str(exc)[:120]}"})
    return records


def main() -> None:
    gate_diag = inspect_gate_traces()
    print("Gate diagnostics done.", flush=True)
    n1000_diag = run_n1000_diag()
    print("N=1000 flat-vs-nested diag done.", flush=True)
    cuda_bin = compile_cublas_bench()
    print("Compiled cuBLAS bench:", cuda_bin, flush=True)
    batched = run_batched_suite(cuda_bin)
    payload = {
        "gate_diagnostics": gate_diag,
        "n1000_flat_scan_diagnostics": n1000_diag,
        "batched_binned_spikes": batched,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUT_JSON} ({len(batched)} batched records).", flush=True)


if __name__ == "__main__":
    main()
