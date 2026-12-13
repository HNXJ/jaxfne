"""Orchestrator for the Native C++/CUDA vs Python JAX 1000 ms benchmark.

Executes in SPEC.md order:
  1. Generate shared deterministic inputs (inputs_N{N}_seed0.npz).
  2. Compile bench_cuda.cu (g++ -O3 + NVIDIA CUDA 12.9 NVRTC) and log hardware/nvidia-smi.
  3. Run Numerical Equivalence Gate at B=1 across all (N, dtype) BEFORE timing ratios.
  4. Run benchmark grid in quick-pass priority order under the 45-minute wall-time cap
     and shared-GPU memory-skip guard.
  5. Write results.json (list of records per SPEC §8) and REPORT.md (gate + tables + verdict).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
WORK_ROOT = Path("/tmp/_temp_cudabench")
VENV_PY = WORK_ROOT / "venv" / "bin" / "python"
CUDA_BIN = WORK_ROOT / "bench_cuda"
SCRATCH_DIR = WORK_ROOT / "tmp"

SIZES = (100, 500, 1000, 3000, 10000)
FULL_V_SIZES = (100, 500, 1000)
GPU_VARIANTS = (
    "cuda_persistent",
    "cuda_graph",
    "cuda_host",
    "jax_scan_unroll1",
    "jax_scan_unroll10",
    "jax_scan_unroll20",
    "jaxfne_default",
)
CPU_VARIANTS = ("jax_cpu_unroll1",)

# Default soft cap inside orchestrator (35 min) to stay comfortably under 45-min hard cap.
DEFAULT_CAP_SEC = 35 * 60
GATE_STEPS = 1000  # 100 ms at dt=0.1 ms


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TMPDIR"] = str(SCRATCH_DIR)
    env["XDG_CACHE_HOME"] = str(WORK_ROOT / "xdg-cache")
    env["CUDA_CACHE_PATH"] = str(WORK_ROOT / "nv-cache")
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    # Keep CPU threads polite on shared host (host.md: <=11 workers, BLAS threads=1 for workers;
    # for single JAX CPU benchmark process, let XLA use up to 11 threads).
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=11"
    env["OMP_NUM_THREADS"] = "11"
    return env


def query_nvidia_smi() -> dict[str, Any]:
    raw = subprocess.check_output(["nvidia-smi"], text=True)
    csv = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in csv.splitlines()[0].split(",")]
    return {
        "name": parts[0],
        "driver_version": parts[1],
        "memory_total_mib": float(parts[2]),
        "memory_used_mib": float(parts[3]),
        "memory_free_mib": float(parts[4]),
        "utilization_gpu_pct": float(parts[5]),
        "raw": raw,
    }


def compile_cuda_binary() -> tuple[bool, float, str]:
    """Compile bench_cuda.cu via g++ -O3 + CUDA 12.9 NVRTC/cuBLAS/cudart/libcuda."""
    site_pkgs = next((WORK_ROOT / "venv" / "lib").glob("python*/site-packages"))
    nv = site_pkgs / "nvidia"
    nvcc_bin = nv / "cuda_nvcc" / "bin" / "nvcc"
    src = BENCH_DIR / "bench_cuda.cu"

    t0 = time.perf_counter()
    if nvcc_bin.exists():
        cmd = [str(nvcc_bin), "-O3", str(src), "-lcublas", "-o", str(CUDA_BIN)]
        note = f"nvcc ({nvcc_bin})"
    else:
        rt_lib = nv / "cuda_runtime" / "lib"
        blas_lib = nv / "cublas" / "lib"
        nvrtc_lib = nv / "cuda_nvrtc" / "lib"
        rpath = f"{rt_lib}:{blas_lib}:{nvrtc_lib}"
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-x",
            "c++",
            str(src),
            f"-I{nv / 'cuda_runtime' / 'include'}",
            f"-I{nv / 'cuda_nvcc' / 'include'}",
            f"-I{nv / 'cuda_cccl' / 'include'}",
            f"-I{nv / 'cublas' / 'include'}",
            f"-I{nv / 'cuda_nvrtc' / 'include'}",
            f"-L{rt_lib}",
            f"-L{blas_lib}",
            f"-L{nvrtc_lib}",
            f"-Wl,-rpath,{rpath}",
            "-l:libcudart.so.12",
            "-l:libcublas.so.12",
            "-l:libnvrtc.so.12",
            "-lcuda",
            "-o",
            str(CUDA_BIN),
        ]
        note = (
            "g++ -O3 host + NVIDIA CUDA 12.9 NVRTC (libnvrtc.so.12 -> native sm_86 SASS CUBIN) "
            "+ libcudart.so.12 + libcublas.so.12 + libcuda.so "
            "(nvidia-cuda-nvcc-cu12 PyPI wheel ships ptxas/nvvm/crt without the nvcc driver binary)"
        )

    proc = subprocess.run(cmd, capture_output=True, text=True, env=_clean_env())
    build_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        return False, build_ms, f"CUDA build failed: {proc.stderr.strip()}"
    return True, build_ms, note


def estimate_gpu_mib(n: int, b: int, dtype_str: str, variant: str, output_mode: str) -> float:
    """Conservative estimate of peak GPU memory (MiB) for one benchmark cell."""
    if variant == "jax_cpu_unroll1":
        return 0.0
    elem = 4 if dtype_str == "float32" else 8
    w_bytes = n * n * elem
    # Working state arrays (v, u, s, isyn, params)
    state_bytes = (6 * b * n + 8 * n) * elem
    if variant == "jaxfne_default":
        # jaxfne allocates full (10000, B, N) for V_m, spikes, sources, bulk_noise, sched
        out_bytes = 5 * 10_000 * b * n * elem
        overhead_mib = 600.0
    elif output_mode == "full_v":
        out_bytes = 10_000 * b * n * elem
        overhead_mib = 450.0 if variant.startswith("jax") else 250.0
    else:
        # binned_spikes: (1000, B, N) int32
        out_bytes = 1_000 * b * n * 4
        if variant == "jax_scan_unroll1":
            # Flat scan collects bool spikes (10000, B, N) before 1ms sum
            out_bytes += 10_000 * b * n * 1
        if variant == "cuda_graph":
            # Graph node metadata for 20k nodes
            out_bytes += 64 * 1024 * 1024
        overhead_mib = 450.0 if variant.startswith("jax") else 250.0

    total_mib = (w_bytes + state_bytes + out_bytes) / (1024.0 * 1024.0) + overhead_mib
    return total_mib


def compare_traces(v_jax: np.ndarray, s_jax: np.ndarray, v_cu: np.ndarray, s_cu: np.ndarray, dtype_str: str) -> dict[str, Any]:
    diff_v = np.abs(v_jax.astype(np.float64) - v_cu.astype(np.float64))
    max_dv = float(np.max(diff_v))
    n = v_jax.shape[1]

    sj_bool = s_jax > 0.5
    sc_bool = s_cu > 0.5
    total_spk_jax = int(np.sum(sj_bool))
    total_spk_cu = int(np.sum(sc_bool))

    # Per-neuron spike-time comparison
    max_step_delta = 0
    unmatched_neurons = 0
    for i in range(n):
        tj = np.flatnonzero(sj_bool[:, i])
        tc = np.flatnonzero(sc_bool[:, i])
        if tj.size != tc.size:
            unmatched_neurons += 1
        elif tj.size > 0:
            d = int(np.max(np.abs(tj - tc)))
            if d > max_step_delta:
                max_step_delta = d

    # First divergence time (ms): first step where |dV| > 1e-3 mV or spike set differs.
    dv_per_step = np.max(diff_v, axis=1)
    spk_mismatch_per_step = np.any(sj_bool != sc_bool, axis=1)
    div_steps = np.flatnonzero((dv_per_step > 1e-3) | spk_mismatch_per_step)
    first_div_ms = float(div_steps[0] * 0.1) if div_steps.size > 0 else None

    if dtype_str == "float64":
        gate_pass = (max_dv <= 1e-9) and (unmatched_neurons == 0) and (max_step_delta <= 1)
        spike_delta = f"max_dt={max_step_delta} steps, count_diff={abs(total_spk_jax - total_spk_cu)}, unmatched_neurons={unmatched_neurons}"
    else:
        # Per SPEC §6: for float32, report first divergence time (ms) rather than failing.
        # Verify pre-spike/initial steps agree closely before chaotic spike divergence.
        first_spk_steps = np.flatnonzero(np.any(sj_bool | sc_bool, axis=1))
        pre_steps = int(first_spk_steps[0]) if first_spk_steps.size > 0 else v_jax.shape[0]
        pre_max_dv = float(np.max(diff_v[: max(1, pre_steps)]))
        gate_pass = pre_max_dv <= 1e-3
        div_str = f"{first_div_ms:.1f} ms" if first_div_ms is not None else "none (0-100 ms exact)"
        spike_delta = (
            f"first_div={div_str}; pre_spike_max_dv={pre_max_dv:.2e} mV; "
            f"count_jax={total_spk_jax}, count_cu={total_spk_cu}"
        )

    return {
        "gate_pass": bool(gate_pass),
        "max_dv": max_dv,
        "spike_delta": spike_delta,
        "first_divergence_ms": first_div_ms,
        "total_spikes_jax": total_spk_jax,
        "total_spikes_cuda": total_spk_cu,
        "unmatched_neurons": unmatched_neurons,
        "max_step_delta": max_step_delta,
    }


def run_gate(cuda_ok: bool) -> dict[tuple[int, str], dict[str, Any]]:
    gate_results: dict[tuple[int, str], dict[str, Any]] = {}
    env = _clean_env()

    for n in SIZES:
        inp = BENCH_DIR / f"inputs_N{n}_seed0.npz"
        for dtype_str in ("float64", "float32"):
            if not cuda_ok:
                gate_results[(n, dtype_str)] = {
                    "gate_pass": False,
                    "max_dv": None,
                    "spike_delta": "CUDA BLOCKED",
                    "first_divergence_ms": None,
                    "persistent_vs_host_max_dv": None,
                }
                continue

            jv = SCRATCH_DIR / f"gate_jax_v_N{n}_{dtype_str}.npy"
            js = SCRATCH_DIR / f"gate_jax_s_N{n}_{dtype_str}.npy"
            cv = SCRATCH_DIR / f"gate_cu_v_N{n}_{dtype_str}.npy"
            cs = SCRATCH_DIR / f"gate_cu_s_N{n}_{dtype_str}.npy"
            pv = SCRATCH_DIR / f"gate_pers_v_N{n}_{dtype_str}.npy"
            ps = SCRATCH_DIR / f"gate_pers_s_N{n}_{dtype_str}.npy"

            print(f"[gate] N={n} dtype={dtype_str} (first 100 ms = {GATE_STEPS} steps)...", flush=True)
            subprocess.run(
                [
                    str(VENV_PY),
                    str(BENCH_DIR / "bench_jax.py"),
                    "--mode", "gate",
                    "--inputs", str(inp),
                    "--dtype", dtype_str,
                    "--gate-steps", str(GATE_STEPS),
                    "--out-v", str(jv),
                    "--out-s", str(js),
                ],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            subprocess.run(
                [
                    str(CUDA_BIN),
                    "--mode", "gate",
                    "--inputs", str(inp),
                    "--n", str(n),
                    "--b", "1",
                    "--dtype", dtype_str,
                    "--variant", "cuda_host",
                    "--steps", str(GATE_STEPS),
                    "--out-v", str(cv),
                    "--out-s", str(cs),
                ],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )

            v_jax = np.load(jv)
            s_jax = np.load(js)
            v_cu = np.load(cv)
            s_cu = np.load(cs)
            res = compare_traces(v_jax, s_jax, v_cu, s_cu, dtype_str)

            # Also verify cuda_persistent matches cuda_host whenever it fits on-chip.
            pers_proc = subprocess.run(
                [
                    str(CUDA_BIN),
                    "--mode", "gate",
                    "--inputs", str(inp),
                    "--n", str(n),
                    "--b", "1",
                    "--dtype", dtype_str,
                    "--variant", "cuda_persistent",
                    "--steps", str(GATE_STEPS),
                    "--out-v", str(pv),
                    "--out-s", str(ps),
                ],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            if pv.exists() and ps.exists():
                v_pers = np.load(pv)
                s_pers = np.load(ps)
                pers_cmp = compare_traces(v_cu, s_cu, v_pers, s_pers, dtype_str)
                res["persistent_vs_host_max_dv"] = pers_cmp["max_dv"]
                res["persistent_vs_host_pass"] = pers_cmp["gate_pass"]
                res["persistent_vs_host_delta"] = pers_cmp["spike_delta"]
            else:
                res["persistent_vs_host_max_dv"] = None
                res["persistent_vs_host_pass"] = None
                res["persistent_vs_host_delta"] = "skipped (does not fit on-chip)"

            # Clean up scratch trace arrays immediately to keep /tmp tidy.
            for p in (jv, js, cv, cs, pv, ps):
                if p.exists():
                    p.unlink()

            gate_results[(n, dtype_str)] = res
            print(
                f"  -> pass={res['gate_pass']} max_dv={res['max_dv']:.3e} mV | "
                f"{res['spike_delta']} | pers_vs_host_dv={res['persistent_vs_host_max_dv']}",
                flush=True,
            )
    return gate_results


def run_cell(
    n: int,
    b: int,
    dtype_str: str,
    variant: str,
    output_mode: str,
    free_gpu_mib: float,
    cuda_ok: bool,
    gate_info: dict[str, Any] | None,
    warm_runs: int,
    cell_timeout_sec: int,
) -> dict[str, Any]:
    base_rec: dict[str, Any] = {
        "n": n,
        "b": b,
        "dtype": dtype_str,
        "variant": variant,
        "output_mode": output_mode,
        "compile_ms": None,
        "median_ms": None,
        "iqr_ms": None,
        "rtf": None,
        "gate_pass": None,
        "max_dv": None,
        "spike_delta": None,
        "skipped_reason": None,
    }

    if variant != "jaxfne_default" and gate_info is not None:
        base_rec["gate_pass"] = gate_info["gate_pass"]
        base_rec["max_dv"] = gate_info["max_dv"]
        base_rec["spike_delta"] = gate_info["spike_delta"]

    if variant.startswith("cuda_") and not cuda_ok:
        base_rec["skipped_reason"] = "BLOCKED: CUDA toolchain unavailable"
        return base_rec

    est_mib = estimate_gpu_mib(n, b, dtype_str, variant, output_mode)
    safe_budget = free_gpu_mib * 0.85
    if est_mib > safe_budget:
        base_rec["skipped_reason"] = (
            f"estimated GPU memory ({est_mib:.0f} MiB) exceeds safe budget "
            f"({safe_budget:.0f} MiB of {free_gpu_mib:.0f} MiB free)"
        )
        return base_rec

    inp = BENCH_DIR / f"inputs_N{n}_seed0.npz"
    env = _clean_env()

    if variant.startswith("cuda_"):
        cmd = [
            str(CUDA_BIN),
            "--mode", "bench",
            "--inputs", str(inp),
            "--n", str(n),
            "--b", str(b),
            "--dtype", dtype_str,
            "--variant", variant,
            "--output-mode", output_mode,
            "--steps", "10000",
            "--warm-runs", str(warm_runs),
        ]
    else:
        cmd = [
            str(VENV_PY),
            str(BENCH_DIR / "bench_jax.py"),
            "--mode", "bench",
            "--inputs", str(inp),
            "--n", str(n),
            "--b", str(b),
            "--dtype", dtype_str,
            "--variant", variant,
            "--output-mode", output_mode,
            "--warm-runs", str(warm_runs),
        ]

    for attempt in range(2):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                env=env,
                timeout=cell_timeout_sec,
            )
        except subprocess.TimeoutExpired:
            base_rec["skipped_reason"] = f"exceeded per-cell timeout ({cell_timeout_sec}s)"
            return base_rec

        if proc.returncode == 0:
            break
        err_text = (proc.stderr or proc.stdout or "")
        if attempt == 0 and est_mib < 2500.0 and "CUDA_ERROR_OUT_OF_MEMORY" in err_text:
            time.sleep(5.0)
            continue
        err_tail = err_text.strip().splitlines()[-3:]
        base_rec["skipped_reason"] = f"runtime error (rc={proc.returncode}): {' | '.join(err_tail)}"
        return base_rec

    # Parse last JSON line from stdout.
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        base_rec["skipped_reason"] = "no JSON output produced"
        return base_rec

    rec = json.loads(lines[-1])
    # Preserve exact schema keys from SPEC §8 (plus optional note for jaxfne_default).
    out = dict(base_rec)
    for k in ("compile_ms", "median_ms", "iqr_ms", "rtf", "skipped_reason"):
        if k in rec:
            out[k] = rec[k]
    if "note" in rec:
        out["note"] = rec["note"]
    return out


def build_schedule() -> list[tuple[int, int, str, str, str]]:
    """Return ordered list of (N, B, dtype, variant, output_mode) following SPEC §2 priority."""
    tasks: list[tuple[int, int, str, str, str]] = []

    def add_phase(b: int, dtype_str: str) -> None:
        # 1. GPU variants on binned_spikes for N <= 3000 first (decision-rule regime)
        for n in (100, 500, 1000, 3000):
            for v in GPU_VARIANTS:
                tasks.append((n, b, dtype_str, v, "binned_spikes"))
        # 2. GPU variants on full_v for N <= 1000
        for n in FULL_V_SIZES:
            for v in GPU_VARIANTS:
                tasks.append((n, b, dtype_str, v, "full_v"))
        # 3. GPU variants on binned_spikes for N = 10000
        for v in GPU_VARIANTS:
            tasks.append((10000, b, dtype_str, v, "binned_spikes"))
        # 4. CPU variant on binned_spikes (all N) and full_v (N <= 1000)
        for n in SIZES:
            for v in CPU_VARIANTS:
                tasks.append((n, b, dtype_str, v, "binned_spikes"))
        for n in FULL_V_SIZES:
            for v in CPU_VARIANTS:
                tasks.append((n, b, dtype_str, v, "full_v"))

    # Priority 1: B=1, float32
    add_phase(1, "float32")
    # Priority 2: B=1, float64
    add_phase(1, "float64")
    # Priority 3: B=16, 64 (float32, then float64)
    add_phase(16, "float32")
    add_phase(64, "float32")
    add_phase(16, "float64")
    add_phase(64, "float64")
    return tasks


def format_ms(val: float | None, skipped: str | None) -> str:
    if val is not None:
        return f"{val:.2f}"
    if skipped:
        if "does not fit on-chip" in skipped:
            return "skip (off-chip)"
        if "exceeded per-cell timeout" in skipped:
            return "skip (timeout)"
        if "estimated GPU memory" in skipped:
            return "skip (OOM-guard)"
        if "wall-time cap" in skipped:
            return "skip (cap)"
        return "skip"
    return "—"


def generate_report(
    records: list[dict[str, Any]],
    gate_results: dict[tuple[int, str], dict[str, Any]],
    meta: dict[str, Any],
) -> str:
    idx: dict[tuple[int, int, str, str, str], dict[str, Any]] = {
        (r["n"], r["b"], r["dtype"], r["variant"], r["output_mode"]): r for r in records
    }

    lines: list[str] = []
    lines.append("# Native C++/CUDA vs Python JAX Benchmark (`T = 1000.0 ms`, `dt = 0.1 ms`)")
    lines.append("")
    lines.append(f"**Timestamp (UTC):** {meta['timestamp_utc']}  ")
    lines.append(f"**Wall time:** {meta['elapsed_sec']:.1f} s (cap: 2700 s)  ")
    lines.append(
        f"**GPU:** {meta['cuda_info'].get('gpu_name', meta['smi_start']['name'])} "
        f"({meta['cuda_info'].get('sm', 'unknown')}, {meta['cuda_info'].get('num_sms', '?')} SMs, "
        f"{meta['cuda_info'].get('l2_cache_bytes', 0) // (1024 * 1024)} MiB L2, "
        f"{meta['smi_start']['memory_total_mib']:.0f} MiB VRAM; "
        f"free at start: {meta['smi_start']['memory_free_mib']:.0f} MiB, "
        f"util at start: {meta['smi_start']['utilization_gpu_pct']:.0f}%, "
        f"free at end: {meta['smi_end']['memory_free_mib']:.0f} MiB, "
        f"util at end: {meta['smi_end']['utilization_gpu_pct']:.0f}%)  "
    )
    lines.append(
        f"**Software:** Python {meta['jax_info']['python_version'].split()[0]}, "
        f"JAX {meta['jax_info']['jax_version']} ({', '.join(meta['jax_info']['devices'])}), "
        f"NumPy {meta['jax_info']['numpy_version']}, "
        f"CUDA Driver {meta['smi_start']['driver_version']}, "
        f"CUDA Runtime {meta['cuda_info'].get('cuda_runtime_version', 'N/A')}, "
        f"NVRTC {meta['cuda_info'].get('nvrtc_version', 'N/A')}  "
    )
    lines.append(
        f"**CUDA Build:** {meta['cuda_build_note']} "
        f"(host `g++ -O3` build time: `{meta['cuda_host_build_ms']:.1f} ms`; "
        f"per-run NVRTC `sm_86` CUBIN compile logged in `compile_ms`)."
    )
    lines.append("")

    # 1. Decision-Rule Verdict (Headline first per contract §7)
    lines.append("## 1. Decision-Rule Verdict")
    lines.append("")
    lines.append(
        "**Rule (SPEC §1):** If `cuda_persistent` at `B = 1` is at least **3.0x** faster than the "
        "best JAX GPU variant for `N <= 3000` at matched precision, wrap the persistent CUDA kernel "
        "through `jax.ffi` so `jaxfne` keeps Python/JAX ergonomics."
    )
    lines.append("")

    verdict_rows: list[str] = []
    verdict_rows.append(
        "| N | dtype | Output | `cuda_persistent` (ms) | Best JAX GPU (ms) | Best JAX Variant | Speedup (JAX / CUDA) | `>= 3x`? |"
    )
    verdict_rows.append("|---:|:---|:---|---:|---:|:---|---:|:---:|")

    all_binned_pass = True
    any_binned_pass = False
    passed_cells: list[str] = []
    failed_cells: list[str] = []

    for dtype_str in ("float32", "float64"):
        for n in (100, 500, 1000, 3000):
            pers = idx.get((n, 1, dtype_str, "cuda_persistent", "binned_spikes"))
            jax_cands = [
                idx.get((n, 1, dtype_str, v, "binned_spikes"))
                for v in ("jax_scan_unroll1", "jax_scan_unroll10", "jax_scan_unroll20", "jaxfne_default")
            ]
            jax_valid = [r for r in jax_cands if r and r["median_ms"] is not None]
            best_jax = min(jax_valid, key=lambda r: r["median_ms"]) if jax_valid else None
            if pers and pers["median_ms"] is not None and best_jax:
                ratio = best_jax["median_ms"] / pers["median_ms"]
                ok = ratio >= 3.0
                if ok:
                    any_binned_pass = True
                    passed_cells.append(f"N={n} {dtype_str} ({ratio:.2f}x)")
                else:
                    all_binned_pass = False
                    failed_cells.append(f"N={n} {dtype_str} ({ratio:.2f}x)")
                verdict_rows.append(
                    f"| {n} | `{dtype_str}` | `binned_spikes` | {pers['median_ms']:.2f} | "
                    f"{best_jax['median_ms']:.2f} | `{best_jax['variant']}` | **{ratio:.2f}x** | {'YES' if ok else 'NO'} |"
                )
            else:
                all_binned_pass = False
                failed_cells.append(f"N={n} {dtype_str} (missing/skipped)")
                verdict_rows.append(
                    f"| {n} | `{dtype_str}` | `binned_spikes` | "
                    f"{format_ms(pers['median_ms'] if pers else None, pers['skipped_reason'] if pers else None)} | "
                    f"{best_jax['median_ms'] if best_jax else '—'} | "
                    f"{best_jax['variant'] if best_jax else '—'} | — | NO |"
                )

    lines.extend(verdict_rows)
    lines.append("")
    if all_binned_pass and passed_cells:
        verdict_text = (
            "**VERDICT: TRIGGERED (`jax.ffi` RECOMMENDED across all `N <= 3000`).** "
            f"All `N <= 3000` cells met or exceeded the 3.0x threshold: {', '.join(passed_cells)}."
        )
    elif any_binned_pass:
        verdict_text = (
            "**VERDICT: PARTIALLY TRIGGERED (size/precision-dependent).** "
            f"Cells meeting `>= 3.0x`: {', '.join(passed_cells)}. "
            f"Cells below `3.0x`: {', '.join(failed_cells)}. "
            "Recommend targeted `jax.ffi` persistent kernel only if the target production regime sits in the passing `(N, dtype)` cells; otherwise XLA `lax.scan(unroll=10..20)` captures most of the headroom without custom CUDA maintenance."
        )
    else:
        verdict_text = (
            "**VERDICT: NOT TRIGGERED (stay in pure JAX / `lax.scan(unroll=10..20)`).** "
            f"No `N <= 3000` cell at `B = 1` achieved `>= 3.0x` over the best JAX GPU variant "
            f"({', '.join(failed_cells)}). Once `lax.scan` is unrolled (`unroll=10` or `20`), "
            "XLA already amortizes host launch overhead enough that a dense `O(N^2)` persistent CUDA kernel "
            "does not clear the 3x bar."
        )
    lines.append(verdict_text)
    lines.append("")

    # 2. Numerical Equivalence Gate
    lines.append("## 2. Numerical Equivalence Gate (`B = 1`, first `100 ms` = `1000` steps)")
    lines.append("")
    lines.append(
        "Compares stripped `jax_scan_unroll1` (GPU, `Precision.HIGHEST`) vs `cuda_host` (cuBLAS `CUBLAS_PEDANTIC_MATH`), "
        "plus `cuda_persistent` vs `cuda_host` verification."
    )
    lines.append("")
    lines.append("| N | dtype | Gate Pass | `max |ΔV|` (mV) | Spike / Divergence Detail | `cuda_persistent` vs `cuda_host` `max |ΔV|` |")
    lines.append("|---:|:---|:---:|---:|:---|---:|")
    for n in SIZES:
        for dtype_str in ("float64", "float32"):
            g = gate_results.get((n, dtype_str), {})
            dv_str = f"{g['max_dv']:.3e}" if g.get("max_dv") is not None else "—"
            pdv = g.get("persistent_vs_host_max_dv")
            pdv_str = f"{pdv:.3e}" if pdv is not None else g.get("persistent_vs_host_delta", "—")
            lines.append(
                f"| {n} | `{dtype_str}` | {'PASS' if g.get('gate_pass') else 'FAIL'} | {dv_str} | "
                f"{g.get('spike_delta', '—')} | {pdv_str} |"
            )
    lines.append("")

    # 3. Headline Timing Tables
    def emit_table(title: str, b: int, dtype_str: str, output_mode: str, sizes: tuple[int, ...]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        cols = [
            "cuda_persistent",
            "cuda_graph",
            "cuda_host",
            "jax_scan_unroll1",
            "jax_scan_unroll10",
            "jax_scan_unroll20",
            "jaxfne_default",
            "jax_cpu_unroll1",
        ]
        hdr = "| N | " + " | ".join(f"`{c}` (ms)" for c in cols) + " | Best RTF |"
        sep = "|---:|" + "---:|" * len(cols) + "---:|"
        lines.append(hdr)
        lines.append(sep)
        for n in sizes:
            row_vals: list[str] = []
            best_ms: float | None = None
            for c in cols:
                r = idx.get((n, b, dtype_str, c, output_mode))
                if r and r["median_ms"] is not None:
                    row_vals.append(f"{r['median_ms']:.2f} (±{r['iqr_ms']:.2f})")
                    if best_ms is None or r["median_ms"] < best_ms:
                        best_ms = r["median_ms"]
                else:
                    row_vals.append(format_ms(None, r["skipped_reason"] if r else None))
            rtf_str = f"{1000.0 / best_ms:.1f}x" if best_ms else "—"
            lines.append(f"| {n} | " + " | ".join(row_vals) + f" | {rtf_str} |")
        lines.append("")

    lines.append("## 3. Steady-State Latency & Throughput (Median ± IQR ms over 10 warm runs)")
    lines.append("")
    lines.append(
        "*Note: `jaxfne_default` uses the nearest `jaxfne.construct`/`jaxfne.simulate` (and `simulate_batch` for `B>1`) "
        "dense Izhikevich preset with `record_fields=False`; reported as wrapper-overhead timing (not trajectory-matched).*"
    )
    lines.append("")

    emit_table("B = 1, `float32`, `binned_spikes`", 1, "float32", "binned_spikes", SIZES)
    emit_table("B = 1, `float64`, `binned_spikes`", 1, "float64", "binned_spikes", SIZES)
    emit_table("B = 1, `float32`, `full_v` (HBM write bandwidth, `N <= 1000`)", 1, "float32", "full_v", FULL_V_SIZES)
    emit_table("B = 1, `float64`, `full_v` (HBM write bandwidth, `N <= 1000`)", 1, "float64", "full_v", FULL_V_SIZES)
    emit_table("B = 16, `float32`, `binned_spikes`", 16, "float32", "binned_spikes", SIZES)
    emit_table("B = 64, `float32`, `binned_spikes`", 64, "float32", "binned_spikes", SIZES)
    emit_table("B = 16, `float64`, `binned_spikes`", 16, "float64", "binned_spikes", SIZES)
    emit_table("B = 64, `float64`, `binned_spikes`", 64, "float64", "binned_spikes", SIZES)
    emit_table("B = 16, `float32`, `full_v` (`N <= 1000`)", 16, "float32", "full_v", FULL_V_SIZES)
    emit_table("B = 64, `float32`, `full_v` (`N <= 1000`)", 64, "float32", "full_v", FULL_V_SIZES)
    emit_table("B = 16, `float64`, `full_v` (`N <= 1000`)", 16, "float64", "full_v", FULL_V_SIZES)
    emit_table("B = 64, `float64`, `full_v` (`N <= 1000`)", 64, "float64", "full_v", FULL_V_SIZES)

    # 4. Compilation / Build Time Summary
    lines.append("## 4. Compilation & Graph-Capture Overhead (`B = 1`, `binned_spikes`, `float32`)")
    lines.append("")
    lines.append("| N | `cuda_persistent` NVRTC (ms) | `cuda_graph` NVRTC+Capture (ms) | `jax_scan_unroll1` JIT (ms) | `jax_scan_unroll10` JIT (ms) | `jax_scan_unroll20` JIT (ms) | `jaxfne_default` JIT (ms) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for n in SIZES:
        vals = []
        for v in ("cuda_persistent", "cuda_graph", "jax_scan_unroll1", "jax_scan_unroll10", "jax_scan_unroll20", "jaxfne_default"):
            r = idx.get((n, 1, "float32", v, "binned_spikes"))
            vals.append(f"{r['compile_ms']:.1f}" if (r and r["compile_ms"] is not None) else "—")
        lines.append(f"| {n} | " + " | ".join(vals) + " |")
    lines.append("")

    # 5. Skipped cells ledger
    skipped = [r for r in records if r.get("skipped_reason")]
    if skipped:
        lines.append("## 5. Skipped / Guarded Cells")
        lines.append("")
        lines.append(f"Total skipped cells: {len(skipped)} / {len(records)}.")
        lines.append("")
        lines.append("| N | B | dtype | variant | output_mode | reason |")
        lines.append("|---:|---:|:---|:---|:---|:---|")
        for r in skipped:
            lines.append(
                f"| {r['n']} | {r['b']} | `{r['dtype']}` | `{r['variant']}` | "
                f"`{r['output_mode']}` | {r['skipped_reason']} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CUDA vs JAX 1000 ms benchmark.")
    parser.add_argument("--warm-runs", type=int, default=10)
    parser.add_argument("--cap-sec", type=int, default=DEFAULT_CAP_SEC)
    parser.add_argument("--cpu-timeout-sec", type=int, default=45)
    parser.add_argument("--gpu-timeout-sec", type=int, default=180)
    args = parser.parse_args()

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print("[run_bench] Step 1: Ensuring shared deterministic inputs exist...", flush=True)
    subprocess.run([str(VENV_PY), str(BENCH_DIR / "make_inputs.py")], check=True, env=_clean_env())

    print("[run_bench] Step 2: Querying nvidia-smi & building bench_cuda...", flush=True)
    smi_start = query_nvidia_smi()
    print(
        f"  GPU: {smi_start['name']} | free={smi_start['memory_free_mib']:.0f} MiB / "
        f"{smi_start['memory_total_mib']:.0f} MiB | util={smi_start['utilization_gpu_pct']:.0f}%",
        flush=True,
    )

    jax_info = json.loads(
        subprocess.check_output(
            [str(VENV_PY), str(BENCH_DIR / "bench_jax.py"), "--mode", "info"],
            text=True,
            env=_clean_env(),
        )
    )
    print(f"  JAX {jax_info['jax_version']} devices={jax_info['devices']}", flush=True)

    cuda_ok, cuda_host_build_ms, cuda_build_note = compile_cuda_binary()
    cuda_info: dict[str, Any] = {}
    if cuda_ok:
        cuda_info = json.loads(
            subprocess.check_output([str(CUDA_BIN), "--info"], text=True, env=_clean_env())
        )
        print(
            f"  CUDA built in {cuda_host_build_ms:.1f} ms | {cuda_info['gpu_name']} ({cuda_info['sm']}, "
            f"{cuda_info['num_sms']} SMs, NVRTC {cuda_info['nvrtc_version']})",
            flush=True,
        )
    else:
        print(f"  CUDA BLOCKED: {cuda_build_note}", flush=True)

    print("[run_bench] Step 3: Running Numerical Equivalence Gate...", flush=True)
    gate_results = run_gate(cuda_ok)

    print("[run_bench] Step 4: Running benchmark grid in quick-pass priority order...", flush=True)
    schedule = build_schedule()
    records: list[dict[str, Any]] = []
    free_mib = smi_start["memory_free_mib"]

    for idx_i, (n, b, dtype_str, variant, output_mode) in enumerate(schedule, 1):
        elapsed = time.monotonic() - t_start
        gate_info = gate_results.get((n, dtype_str))
        if elapsed >= args.cap_sec:
            rec = {
                "n": n,
                "b": b,
                "dtype": dtype_str,
                "variant": variant,
                "output_mode": output_mode,
                "compile_ms": None,
                "median_ms": None,
                "iqr_ms": None,
                "rtf": None,
                "gate_pass": None if variant == "jaxfne_default" else (gate_info["gate_pass"] if gate_info else None),
                "max_dv": None if variant == "jaxfne_default" else (gate_info["max_dv"] if gate_info else None),
                "spike_delta": None if variant == "jaxfne_default" else (gate_info["spike_delta"] if gate_info else None),
                "skipped_reason": f"wall-time cap reached ({elapsed:.0f}s >= {args.cap_sec}s)",
            }
            records.append(rec)
            continue

        if variant == "jax_cpu_unroll1":
            timeout = args.cpu_timeout_sec
        elif n >= 10000:
            timeout = max(args.gpu_timeout_sec, 240)
        else:
            timeout = args.gpu_timeout_sec
        rec = run_cell(
            n=n,
            b=b,
            dtype_str=dtype_str,
            variant=variant,
            output_mode=output_mode,
            free_gpu_mib=free_mib,
            cuda_ok=cuda_ok,
            gate_info=gate_info,
            warm_runs=args.warm_runs,
            cell_timeout_sec=timeout,
        )
        records.append(rec)
        status_str = (
            f"med={rec['median_ms']:.2f}ms (iqr={rec['iqr_ms']:.2f}, rtf={rec['rtf']:.2f}x)"
            if rec["median_ms"] is not None
            else f"SKIP: {rec['skipped_reason']}"
        )
        print(
            f"  [{idx_i:3d}/{len(schedule)}] N={n:5d} B={b:2d} {dtype_str:7s} {output_mode:13s} {variant:18s} -> {status_str} (t={time.monotonic()-t_start:.0f}s)",
            flush=True,
        )

        # Incrementally persist results.json after every phase/cell for crash resilience.
        if idx_i % 10 == 0 or idx_i == len(schedule):
            (BENCH_DIR / "results.json").write_text(json.dumps(records, indent=2) + "\n")

    smi_end = query_nvidia_smi()
    elapsed_total = time.monotonic() - t_start

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": elapsed_total,
        "smi_start": smi_start,
        "smi_end": smi_end,
        "jax_info": jax_info,
        "cuda_info": cuda_info,
        "cuda_ok": cuda_ok,
        "cuda_host_build_ms": cuda_host_build_ms,
        "cuda_build_note": cuda_build_note,
    }

    (BENCH_DIR / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    report_md = generate_report(records, gate_results, meta)
    (BENCH_DIR / "REPORT.md").write_text(report_md)
    print(f"[run_bench] Done in {elapsed_total:.1f}s. Wrote results.json and REPORT.md.", flush=True)


if __name__ == "__main__":
    main()
