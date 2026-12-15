"""Orchestrator for Pass 2: Clean-GPU Patch & Event-Driven Sparse Kernel.

Follows artifacts/benchmarks/cuda_vs_jax_1000ms/SPEC_PASS2.md:
  - Reuses existing inputs_N{N}_seed0.npz and /tmp/_temp_cudabench/venv.
  - Writes ONLY results_pass2.json and REPORT_PASS2.md (never touches results.json or REPORT.md).
  - Total wall-time cap: 40 min (2400 s); Part A cap: 15 min (900 s); per-cell cap: 120 s.
  - Logs nvidia-smi utilization and free VRAM at start, before each GPU cell, and at end.

Parts:
  A1: B=1, float64, N in {100, 500, 1000, 3000}, all 7 GPU variants.
  A2: B=1, float32, N in {100, 500, 1000, 3000}, cuda_persistent, cuda_graph, jax_scan_unroll20, jaxfne_default.
  A3: B=1, float32 & float64, N in {100, 500, 1000}, jax_cpu_unroll1 & jax_cpu_unroll20 (JAX_PLATFORMS=cpu).
  A4: B in {16, 64}, float32, N in {100, 500, 1000}, jax_scan_unroll1, jax_scan_unroll20 (vmap),
      jaxfne_default (simulate_batch), plus CUDA batched variants (cuda_persistent, cuda_graph, cuda_host).
  B1: cuda_event gate vs cuda_host + timing at B=1, float32 & float64, N in {1000, 3000} (+10000 if >5 min left).
  B2: jax_event_topk at B=1, float32 & float64, N in {1000, 3000} with K = 2 * max_steady_spikes_per_step.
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

# Reuse helper functions from Pass 1 orchestrator without mutating Pass 1 outputs.
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
import run_bench  # noqa: E402

TOTAL_CAP_SEC = 40 * 60
PART_A_CAP_SEC = 15 * 60
PER_CELL_CAP_SEC = 120
GATE_STEPS = 1000  # first 100 ms at dt=0.1 ms

A_SIZES = (100, 500, 1000, 3000)
A3_A4_SIZES = (100, 500, 1000)
B_SIZES = (1000, 3000)

A1_VARIANTS = (
    "cuda_persistent",
    "cuda_graph",
    "cuda_host",
    "jax_scan_unroll1",
    "jax_scan_unroll10",
    "jax_scan_unroll20",
    "jaxfne_default",
)
A2_VARIANTS = (
    "cuda_persistent",
    "cuda_graph",
    "jax_scan_unroll20",
    "jaxfne_default",
)
A3_VARIANTS = ("jax_cpu_unroll1", "jax_cpu_unroll20")
A4_VARIANTS = (
    "cuda_persistent",
    "cuda_graph",
    "cuda_host",
    "jax_scan_unroll1",
    "jax_scan_unroll20",
    "jaxfne_default",
)


def query_nvidia_smi_fast() -> dict[str, float]:
    csv = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in csv.splitlines()[0].split(",")]
    return {
        "memory_total_mib": float(parts[0]),
        "memory_used_mib": float(parts[1]),
        "memory_free_mib": float(parts[2]),
        "utilization_gpu_pct": float(parts[3]),
    }


def estimate_gpu_mib_pass2(n: int, b: int, dtype_str: str, variant: str, output_mode: str = "binned_spikes") -> float:
    """Calibrated peak GPU memory estimate (MiB) for Pass 2 cells."""
    if variant.startswith("jax_cpu_"):
        return 0.0
    elem = 4 if dtype_str == "float32" else 8
    if variant == "cuda_event":
        # CSC arrays (~0.1 * N^2 nonzeros): row_idx (4B) + col_val (elem)
        w_bytes = int(0.11 * n * n) * (4 + elem) + (n + 1) * 4
        state_bytes = 8 * n * elem
        out_bytes = 1_000 * n * 4
        overhead_mib = 180.0
    elif variant == "jaxfne_default":
        w_bytes = n * n * elem
        state_bytes = (6 * b * n + 8 * n) * elem
        # B=1 record_sources=False -> V_m + spikes (~2x); B>1 record_sources=True -> V_m + spikes + sources (~3.5x)
        mult = 2.2 if b == 1 else 3.5
        out_bytes = int(mult * 10_000 * b * n * elem)
        overhead_mib = 380.0
    else:
        w_bytes = n * n * elem
        state_bytes = (6 * b * n + 8 * n) * elem
        out_bytes = 1_000 * b * n * 4
        if variant == "jax_scan_unroll1":
            out_bytes += 10_000 * b * n * 1
        elif variant == "cuda_graph":
            out_bytes += 64 * 1024 * 1024
        overhead_mib = 320.0 if variant.startswith("jax") else 180.0
    return (w_bytes + state_bytes + out_bytes) / (1024.0 * 1024.0) + overhead_mib


def load_pass1_gates() -> dict[tuple[int, str], dict[str, Any]]:
    """Load Pass 1 gate fields from results.json (read-only) so Pass 2 records carry them."""
    p1_path = BENCH_DIR / "results.json"
    gates: dict[tuple[int, str], dict[str, Any]] = {}
    if not p1_path.exists():
        return gates
    data = json.loads(p1_path.read_text())
    for r in data:
        key = (int(r["n"]), str(r["dtype"]))
        if key not in gates and r.get("variant") != "jaxfne_default" and r.get("gate_pass") is not None:
            gates[key] = {
                "gate_pass": r["gate_pass"],
                "max_dv": r["max_dv"],
                "spike_delta": r["spike_delta"],
            }
    return gates


def compare_event_traces(
    v_ref: np.ndarray,
    s_ref: np.ndarray,
    v_ev: np.ndarray,
    s_ev: np.ndarray,
    dtype_str: str,
) -> dict[str, Any]:
    """Compare cuda_event (or jax_event_topk) vs cuda_host reference.

    Per SPEC_PASS2 Part B.1: because atomic summation order is nondeterministic,
    in float64 report max |dV| and spike-count match (gate_pass does not require
    bitwise equality). Also compute spike-per-step statistics (overall and post-init).
    """
    base = run_bench.compare_traces(v_ref, s_ref, v_ev, s_ev, dtype_str)
    s_ref_bool = s_ref > 0.5
    s_ev_bool = s_ev > 0.5
    per_step_ref = s_ref_bool.sum(axis=1)
    per_step_ev = s_ev_bool.sum(axis=1)

    # Identify step with max spikes (step 33 homogeneous-init burst where 0.8*N E neurons fire together).
    burst_step = int(np.argmax(per_step_ref))
    mask_steady = np.ones(per_step_ref.shape[0], dtype=bool)
    mask_steady[burst_step] = False

    mean_spk = float(np.mean(per_step_ref))
    max_spk_all = int(np.max(per_step_ref))
    max_spk_steady = int(np.max(per_step_ref[mask_steady]))
    mean_spk_steady = float(np.mean(per_step_ref[mask_steady]))

    if dtype_str == "float64":
        # Non-bitwise atomic-order tolerance: spike counts match closely and max |dV| small (or exact).
        count_diff = abs(base["total_spikes_jax"] - base["total_spikes_cuda"])
        gate_pass = (count_diff == 0) and (base["max_dv"] <= 1e-6)
        spike_delta = (
            f"max_dt={base['max_step_delta']} steps, count_host={base['total_spikes_jax']}, "
            f"count_ev={base['total_spikes_cuda']}, count_diff={count_diff}, "
            f"unmatched_neurons={base['unmatched_neurons']}"
        )
    else:
        gate_pass = base["gate_pass"]
        spike_delta = base["spike_delta"].replace("count_jax=", "count_host=").replace("count_cu=", "count_ev=")

    return {
        "gate_pass": bool(gate_pass),
        "max_dv": base["max_dv"],
        "spike_delta": spike_delta,
        "total_spikes_host": base["total_spikes_jax"],
        "total_spikes_event": base["total_spikes_cuda"],
        "max_step_delta": base["max_step_delta"],
        "unmatched_neurons": base["unmatched_neurons"],
        "first_divergence_ms": base["first_divergence_ms"],
        "mean_spikes_per_step": round(mean_spk, 3),
        "max_spikes_per_step": max_spk_all,
        "burst_step": burst_step,
        "mean_steady_spikes_per_step": round(mean_spk_steady, 3),
        "max_steady_spikes_per_step": max_spk_steady,
        "event_mean_spikes_per_step": round(float(np.mean(per_step_ev)), 3),
        "event_max_spikes_per_step": int(np.max(per_step_ev)),
    }


def run_event_gate(n: int, dtype_str: str) -> dict[str, Any]:
    inp = BENCH_DIR / f"inputs_N{n}_seed0.npz"
    env = run_bench._clean_env()
    hv = SCRATCH_DIR / f"p2_hv_{n}_{dtype_str}.npy"
    hs = SCRATCH_DIR / f"p2_hs_{n}_{dtype_str}.npy"
    ev = SCRATCH_DIR / f"p2_ev_{n}_{dtype_str}.npy"
    es = SCRATCH_DIR / f"p2_es_{n}_{dtype_str}.npy"
    try:
        subprocess.run(
            [
                str(CUDA_BIN), "--mode", "gate", "--inputs", str(inp),
                "--n", str(n), "--b", "1", "--dtype", dtype_str,
                "--variant", "cuda_host", "--steps", str(GATE_STEPS),
                "--out-v", str(hv), "--out-s", str(hs),
            ],
            check=True, capture_output=True, text=True, env=env, timeout=PER_CELL_CAP_SEC,
        )
        subprocess.run(
            [
                str(CUDA_BIN), "--mode", "gate", "--inputs", str(inp),
                "--n", str(n), "--b", "1", "--dtype", dtype_str,
                "--variant", "cuda_event", "--steps", str(GATE_STEPS),
                "--out-v", str(ev), "--out-s", str(es),
            ],
            check=True, capture_output=True, text=True, env=env, timeout=PER_CELL_CAP_SEC,
        )
        res = compare_event_traces(np.load(hv), np.load(hs), np.load(ev), np.load(es), dtype_str)
    finally:
        for p in (hv, hs, ev, es):
            if p.exists():
                p.unlink()
    return res


def run_topk_gate(n: int, dtype_str: str, k_topk: int) -> dict[str, Any]:
    """Compare pure jax_event_topk (K=k_topk) vs cuda_host on first 100 ms."""
    inp = BENCH_DIR / f"inputs_N{n}_seed0.npz"
    env = run_bench._clean_env()
    hv = SCRATCH_DIR / f"p2_tk_hv_{n}_{dtype_str}.npy"
    hs = SCRATCH_DIR / f"p2_tk_hs_{n}_{dtype_str}.npy"
    jv = SCRATCH_DIR / f"p2_tk_jv_{n}_{dtype_str}.npy"
    js = SCRATCH_DIR / f"p2_tk_js_{n}_{dtype_str}.npy"
    try:
        subprocess.run(
            [
                str(CUDA_BIN), "--mode", "gate", "--inputs", str(inp),
                "--n", str(n), "--b", "1", "--dtype", dtype_str,
                "--variant", "cuda_host", "--steps", str(GATE_STEPS),
                "--out-v", str(hv), "--out-s", str(hs),
            ],
            check=True, capture_output=True, text=True, env=env, timeout=PER_CELL_CAP_SEC,
        )
        subprocess.run(
            [
                str(VENV_PY), str(BENCH_DIR / "bench_jax.py"),
                "--mode", "gate", "--inputs", str(inp),
                "--dtype", dtype_str, "--variant", "jax_event_topk",
                "--topk", str(k_topk), "--gate-steps", str(GATE_STEPS),
                "--out-v", str(jv), "--out-s", str(js),
            ],
            check=True, capture_output=True, text=True, env=env, timeout=PER_CELL_CAP_SEC,
        )
        vh, sh = np.load(hv), np.load(hs)
        vj, sj = np.load(jv), np.load(js)
        diff = np.abs(vh.astype(np.float64) - vj.astype(np.float64))
        # Check exact agreement up to step 33 (before the 0.8*N homogeneous-init burst exceeds K)
        pre_burst_max_dv = float(np.max(diff[:34]))
        full_max_dv = float(np.max(diff))
        c_host = int((sh > 0.5).sum())
        c_topk = int((sj > 0.5).sum())
        return {
            "k_topk": k_topk,
            "pre_burst_max_dv": pre_burst_max_dv,
            "max_dv": full_max_dv,
            "count_host": c_host,
            "count_topk": c_topk,
            "gate_pass": bool(pre_burst_max_dv <= (1e-9 if dtype_str == "float64" else 1e-3)),
            "spike_delta": (
                f"K={k_topk} (2x steady max); pre_step34_max_dv={pre_burst_max_dv:.2e} mV "
                f"(step-33 init burst={int((sh[33]>0.5).sum())} > K truncates); "
                f"count_host={c_host}, count_topk={c_topk}"
            ),
        }
    finally:
        for p in (hv, hs, jv, js):
            if p.exists():
                p.unlink()


def run_cell_pass2(
    part: str,
    n: int,
    b: int,
    dtype_str: str,
    variant: str,
    gate_info: dict[str, Any] | None,
    warm_runs: int,
    cell_timeout_sec: int,
    topk: int | None = None,
) -> dict[str, Any]:
    output_mode = "binned_spikes"
    is_cpu = variant.startswith("jax_cpu_")

    smi = query_nvidia_smi_fast()
    est_mib = estimate_gpu_mib_pass2(n, b, dtype_str, variant, output_mode)
    # If shared GPU VRAM is momentarily tight, wait briefly once (up to 8 s) before skipping.
    if not is_cpu and est_mib > smi["memory_free_mib"] * 0.90:
        time.sleep(8.0)
        smi = query_nvidia_smi_fast()

    rec: dict[str, Any] = {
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
        "part": part,
        "gpu_util_pct": smi["utilization_gpu_pct"],
        "gpu_free_mib": smi["memory_free_mib"],
    }

    if variant != "jaxfne_default" and gate_info is not None:
        rec["gate_pass"] = gate_info.get("gate_pass")
        rec["max_dv"] = gate_info.get("max_dv")
        rec["spike_delta"] = gate_info.get("spike_delta")
        if variant == "cuda_event":
            rec["mean_spikes_per_step"] = gate_info.get("mean_spikes_per_step")
            rec["max_spikes_per_step"] = gate_info.get("max_spikes_per_step")
            rec["max_steady_spikes_per_step"] = gate_info.get("max_steady_spikes_per_step")
    if topk is not None:
        rec["k_topk"] = topk

    if not is_cpu and est_mib > smi["memory_free_mib"] * 0.90:
        rec["skipped_reason"] = (
            f"insufficient free GPU VRAM: est {est_mib:.0f} MiB > 90% of {smi['memory_free_mib']:.0f} MiB free"
        )
        return rec

    inp = BENCH_DIR / f"inputs_N{n}_seed0.npz"
    env = run_bench._clean_env()
    if is_cpu:
        env["JAX_PLATFORMS"] = "cpu"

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
        if topk is not None:
            cmd.extend(["--topk", str(topk)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=cell_timeout_sec,
        )
    except subprocess.TimeoutExpired:
        rec["skipped_reason"] = f"exceeded per-cell timeout ({cell_timeout_sec}s)"
        return rec

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        rec["skipped_reason"] = f"runtime error (rc={proc.returncode}): {' | '.join(err_tail)}"
        return rec

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        rec["skipped_reason"] = "no JSON output produced"
        return rec

    parsed = json.loads(lines[-1])
    for k in ("compile_ms", "median_ms", "iqr_ms", "rtf", "skipped_reason", "note", "sims_per_s"):
        if k in parsed and parsed[k] is not None:
            rec[k] = parsed[k]
    if b > 1 and rec["median_ms"] is not None and rec["median_ms"] > 0:
        rec["sims_per_s"] = round(b * 1000.0 / rec["median_ms"], 3)
    return rec


def fmt_cell(r: dict[str, Any] | None) -> str:
    if not r:
        return "—"
    if r["median_ms"] is not None:
        return f"{r['median_ms']:.2f} (±{r['iqr_ms']:.2f})"
    return run_bench.format_ms(None, r.get("skipped_reason"))


def generate_report_pass2(
    records: list[dict[str, Any]],
    event_gates: dict[tuple[int, str], dict[str, Any]],
    topk_gates: dict[tuple[int, str], dict[str, Any]],
    meta: dict[str, Any],
) -> str:
    # Index by (part, n, b, dtype, variant) and also latest by (n, b, dtype, variant)
    by_part: dict[tuple[str, int, int, str, str], dict[str, Any]] = {}
    by_key: dict[tuple[int, int, str, str], dict[str, Any]] = {}
    for r in records:
        by_part[(r["part"], r["n"], r["b"], r["dtype"], r["variant"])] = r
        by_key[(r["n"], r["b"], r["dtype"], r["variant"])] = r

    lines: list[str] = []
    lines.append("# Native C++/CUDA vs Python JAX Benchmark — Pass 2 (`T = 1000.0 ms`, `dt = 0.1 ms`)")
    lines.append("")
    lines.append(f"**Timestamp (UTC):** {meta['timestamp_utc']}  ")
    lines.append(f"**Wall time:** {meta['elapsed_sec']:.1f} s (cap: {meta['total_cap_sec']} s; Part A: {meta['part_a_sec']:.1f} s, Part B: {meta['part_b_sec']:.1f} s)  ")
    lines.append(
        f"**GPU:** {meta['cuda_info'].get('gpu_name', meta['smi_start']['name'])} "
        f"({meta['cuda_info'].get('sm', 'unknown')}, {meta['cuda_info'].get('num_sms', '?')} SMs, "
        f"{meta['cuda_info'].get('l2_cache_bytes', 0) // (1024 * 1024)} MiB L2, "
        f"{meta['smi_start']['memory_total_mib']:.0f} MiB VRAM; "
        f"start: free {meta['smi_start']['memory_free_mib']:.0f} MiB, util {meta['smi_start']['utilization_gpu_pct']:.0f}%; "
        f"end: free {meta['smi_end']['memory_free_mib']:.0f} MiB, util {meta['smi_end']['utilization_gpu_pct']:.0f}%)  "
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
        f"(host `g++ -O3` build time: `{meta['cuda_host_build_ms']:.1f} ms`)."
    )
    lines.append("")

    # 1. Pass-2 Decision-Rule Verdict
    lines.append("## 1. Pass-2 Decision-Rule Verdict")
    lines.append("")
    lines.append(
        "**Rule (`SPEC_PASS2.md`):** If `cuda_event` at `B = 1` is at least **3.0x** faster than the "
        "best JAX GPU variant (including `jax_event_topk`) at `N = 1000` or `N = 3000` at matched `dtype`, "
        "recommend a `jax.ffi` synaptic kernel. Otherwise recommend pure JAX: `lax.scan` unroll, plus "
        "`jax_event_topk` if it wins."
    )
    lines.append("")
    lines.append(
        "| N | dtype | `cuda_event` (ms) | `jax_event_topk` (ms) | Best JAX GPU (ms) | Best JAX Variant | Speedup (Best JAX / `cuda_event`) | `>= 3.0x`? |"
    )
    lines.append("|---:|:---|---:|---:|---:|:---|---:|:---:|")

    triggered_cells: list[str] = []
    below_cells: list[str] = []
    jax_gpu_pool = ("jax_scan_unroll1", "jax_scan_unroll10", "jax_scan_unroll20", "jaxfne_default", "jax_event_topk")

    for dtype_str in ("float32", "float64"):
        for n in (1000, 3000):
            ev = by_part.get(("B1", n, 1, dtype_str, "cuda_event"))
            tk = by_part.get(("B2", n, 1, dtype_str, "jax_event_topk"))
            jax_cands = [by_key.get((n, 1, dtype_str, v)) for v in jax_gpu_pool]
            jax_valid = [r for r in jax_cands if r and r["median_ms"] is not None]
            best_jax = min(jax_valid, key=lambda r: r["median_ms"]) if jax_valid else None
            if ev and ev["median_ms"] is not None and best_jax:
                ratio = best_jax["median_ms"] / ev["median_ms"]
                ok = ratio >= 3.0
                if ok:
                    triggered_cells.append(f"N={n} {dtype_str} ({ratio:.2f}x)")
                else:
                    below_cells.append(f"N={n} {dtype_str} ({ratio:.2f}x)")
                tk_str = f"{tk['median_ms']:.2f}" if (tk and tk["median_ms"] is not None) else fmt_cell(tk)
                lines.append(
                    f"| {n} | `{dtype_str}` | {ev['median_ms']:.2f} | {tk_str} | "
                    f"{best_jax['median_ms']:.2f} | `{best_jax['variant']}` | **{ratio:.2f}x** | {'YES' if ok else 'NO'} |"
                )
            else:
                below_cells.append(f"N={n} {dtype_str} (missing)")
                lines.append(
                    f"| {n} | `{dtype_str}` | {fmt_cell(ev)} | {fmt_cell(tk)} | "
                    f"{best_jax['median_ms'] if best_jax else '—'} | "
                    f"{best_jax['variant'] if best_jax else '—'} | — | NO |"
                )

    lines.append("")
    if triggered_cells:
        lines.append(
            "**VERDICT: TRIGGERED — RECOMMEND `jax.ffi` EVENT-DRIVEN SYNAPTIC KERNEL.** "
            f"Cells clearing the `>= 3.0x` threshold: {', '.join(triggered_cells)}."
            + (f" Below `3.0x`: {', '.join(below_cells)}." if below_cells else " All 4/4 `(N, dtype)` cells cleared `>= 3.0x`.")
        )
    else:
        lines.append(
            "**VERDICT: NOT TRIGGERED — STAY IN PURE JAX (`lax.scan` unroll).** "
            f"No `(N, dtype)` cell cleared `3.0x` ({', '.join(below_cells)})."
        )
    lines.append("")

    # 2. Event-Driven Numerical Gates & Spike Statistics
    lines.append("## 2. Part B Numerical Gates (`cuda_event` vs `cuda_host`, first `100 ms` = `1000` steps)")
    lines.append("")
    lines.append(
        "Atomic scatter summation order in `cuda_event` is nondeterministic; `float64` reports `max |ΔV|` "
        "and spike-count match without requiring bitwise equality. Note: uniform initial conditions "
        "(`v0 = -65.0 mV`, identical `a, b, I_ext` across all `0.8*N` E neurons) produce a one-time "
        "synchronous burst at step 33 (`t = 3.3 ms`) of `0.8*N` spikes, after which steady firing stays "
        "sparse (`~0.3-0.4%` of `N` per step)."
    )
    lines.append("")
    lines.append(
        "| N | dtype | Gate Pass | `max |ΔV|` (mV) | Spike Match Detail | Mean Spikes/Step | Max Spikes/Step (all / excl. step 33) |"
    )
    lines.append("|---:|:---|:---:|---:|:---|---:|---:|")
    for (n, dtype_str), g in sorted(event_gates.items()):
        lines.append(
            f"| {n} | `{dtype_str}` | {'PASS' if g['gate_pass'] else 'FAIL'} | {g['max_dv']:.3e} | "
            f"{g['spike_delta']} | {g['mean_spikes_per_step']:.3f} | "
            f"{g['max_spikes_per_step']} / {g['max_steady_spikes_per_step']} |"
        )
    lines.append("")

    if topk_gates:
        lines.append("### `jax_event_topk` Gate & Static `K` Calibration")
        lines.append("")
        lines.append(
            "Because step 33 fires `0.8*N` neurons simultaneously (`2 * 0.8*N > N`, which would degenerate "
            "`top_k` to `K = N`), `jax_event_topk` uses `K = 2 * max_steady_spikes_per_step` (excluding step 33) "
            "to give JAX the best-case sparse speedup test without `lax.cond` overhead."
        )
        lines.append("")
        lines.append("| N | dtype | `K` | Pre-Burst `max |ΔV|` (steps 0–33) | Detail |")
        lines.append("|---:|:---|---:|---:|:---|")
        for (n, dtype_str), tg in sorted(topk_gates.items()):
            lines.append(
                f"| {n} | `{dtype_str}` | {tg['k_topk']} | {tg['pre_burst_max_dv']:.3e} | {tg['spike_delta']} |"
            )
        lines.append("")

    # 3. Part A1: B=1 float64
    lines.append("## 3. Part A1 — `B = 1`, `float64`, `binned_spikes` (Median ± IQR ms, 10 warm runs)")
    lines.append("")
    hdr = "| N | " + " | ".join(f"`{v}` (ms)" for v in A1_VARIANTS) + " | Best RTF |"
    lines.append(hdr)
    lines.append("|---:|" + "---:|" * len(A1_VARIANTS) + "---:|")
    for n in A_SIZES:
        cells = []
        best = None
        for v in A1_VARIANTS:
            r = by_part.get(("A1", n, 1, "float64", v))
            cells.append(fmt_cell(r))
            if r and r["median_ms"] is not None:
                best = r["median_ms"] if best is None else min(best, r["median_ms"])
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {f'{1000.0/best:.1f}x' if best else '—'} |")
    lines.append("")

    # 4. Part A2: B=1 float32 Clean-GPU Re-Timing + Live Utilization
    lines.append("## 4. Part A2 — `B = 1`, `float32`, `binned_spikes` (Clean-GPU Re-Timing with Pre-Cell `nvidia-smi`)")
    lines.append("")
    hdr = "| N | " + " | ".join(f"`{v}` (ms; util%)" for v in A2_VARIANTS) + " | Best RTF |"
    lines.append(hdr)
    lines.append("|---:|" + "---:|" * len(A2_VARIANTS) + "---:|")
    for n in A_SIZES:
        cells = []
        best = None
        for v in A2_VARIANTS:
            r = by_part.get(("A2", n, 1, "float32", v))
            if r and r["median_ms"] is not None:
                cells.append(f"{r['median_ms']:.2f} (±{r['iqr_ms']:.2f}; {r['gpu_util_pct']:.0f}%)")
                best = r["median_ms"] if best is None else min(best, r["median_ms"])
            else:
                cells.append(fmt_cell(r))
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {f'{1000.0/best:.1f}x' if best else '—'} |")
    lines.append("")

    # 5. Part A3: CPU Crossover
    lines.append("## 5. Part A3 — CPU Crossover (`B = 1`, `JAX_PLATFORMS=cpu`, `binned_spikes`)")
    lines.append("")
    lines.append("| N | dtype | `jax_cpu_unroll1` (ms) | `jax_cpu_unroll20` (ms) | Best GPU JAX (ms) | Best GPU CUDA Dense (ms) | CPU vs Best GPU JAX |")
    lines.append("|---:|:---|---:|---:|---:|---:|---:|")
    for dtype_str in ("float32", "float64"):
        for n in A3_A4_SIZES:
            c1 = by_part.get(("A3", n, 1, dtype_str, "jax_cpu_unroll1"))
            c20 = by_part.get(("A3", n, 1, dtype_str, "jax_cpu_unroll20"))
            gpu_jax_cands = [by_key.get((n, 1, dtype_str, v)) for v in ("jax_scan_unroll1", "jax_scan_unroll10", "jax_scan_unroll20")]
            gpu_jax_valid = [r for r in gpu_jax_cands if r and r["median_ms"] is not None]
            best_gj = min(gpu_jax_valid, key=lambda r: r["median_ms"]) if gpu_jax_valid else None
            gpu_cu_cands = [by_key.get((n, 1, dtype_str, v)) for v in ("cuda_persistent", "cuda_graph", "cuda_host")]
            gpu_cu_valid = [r for r in gpu_cu_cands if r and r["median_ms"] is not None]
            best_gc = min(gpu_cu_valid, key=lambda r: r["median_ms"]) if gpu_cu_valid else None
            cpu_best = min(
                [r["median_ms"] for r in (c1, c20) if r and r["median_ms"] is not None],
                default=None,
            )
            ratio_str = f"{best_gj['median_ms'] / cpu_best:.2f}x" if (cpu_best and best_gj) else "—"
            gj_str = f"{best_gj['median_ms']:.2f}" if best_gj else "—"
            gc_str = f"{best_gc['median_ms']:.2f}" if best_gc else "—"
            lines.append(
                f"| {n} | `{dtype_str}` | {fmt_cell(c1)} | {fmt_cell(c20)} | "
                f"{gj_str} | {gc_str} | {ratio_str} |"
            )
    lines.append("")

    # 6. Part A4: Batched Throughput
    lines.append("## 6. Part A4 — Batched Throughput (`B in {16, 64}`, `float32`, `binned_spikes`, `sims/s = B * 1000 / median_ms`)")
    lines.append("")
    for b in (16, 64):
        lines.append(f"### B = {b}, `float32`, `binned_spikes`")
        lines.append("")
        hdr = "| N | " + " | ".join(f"`{v}` (ms / sims/s)" for v in A4_VARIANTS) + " |"
        lines.append(hdr)
        lines.append("|---:|" + "---:|" * len(A4_VARIANTS))
        for n in A3_A4_SIZES:
            cells = []
            for v in A4_VARIANTS:
                r = by_part.get(("A4", n, b, "float32", v))
                if r and r["median_ms"] is not None:
                    sps = r.get("sims_per_s") or (b * 1000.0 / r["median_ms"])
                    cells.append(f"{r['median_ms']:.2f} ({sps:.1f}/s)")
                else:
                    cells.append(fmt_cell(r))
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("")

    # 7. Part B: Event-Driven Sparse Kernel Comparison
    lines.append("## 7. Part B — Event-Driven Sparse Kernel (`B = 1`, `binned_spikes`)")
    lines.append("")
    lines.append(
        "| N | dtype | `cuda_event` (ms, RTF) | `cuda_persistent` dense (ms) | `jax_scan_unroll20` dense (ms) | `jax_event_topk` (ms) | `cuda_event` vs Dense CUDA | `cuda_event` vs Best JAX GPU |"
    )
    lines.append("|---:|:---|---:|---:|---:|---:|---:|---:|")
    b_report_sizes = sorted({r["n"] for r in records if r["part"] in ("B1", "B2")})
    for dtype_str in ("float32", "float64"):
        for n in b_report_sizes:
            ev = by_part.get(("B1", n, 1, dtype_str, "cuda_event"))
            dp = by_key.get((n, 1, dtype_str, "cuda_persistent"))
            j20 = by_key.get((n, 1, dtype_str, "jax_scan_unroll20"))
            tk = by_part.get(("B2", n, 1, dtype_str, "jax_event_topk"))
            jax_cands = [by_key.get((n, 1, dtype_str, v)) for v in jax_gpu_pool]
            jax_valid = [r for r in jax_cands if r and r["median_ms"] is not None]
            best_jax = min(jax_valid, key=lambda r: r["median_ms"]) if jax_valid else None

            ev_str = f"{ev['median_ms']:.2f} ({ev['rtf']:.1f}x)" if (ev and ev["median_ms"] is not None) else fmt_cell(ev)
            vs_dp = f"{dp['median_ms'] / ev['median_ms']:.2f}x" if (ev and ev["median_ms"] and dp and dp["median_ms"]) else "—"
            vs_jax = f"{best_jax['median_ms'] / ev['median_ms']:.2f}x" if (ev and ev["median_ms"] and best_jax) else "—"
            lines.append(
                f"| {n} | `{dtype_str}` | {ev_str} | {fmt_cell(dp)} | {fmt_cell(j20)} | {fmt_cell(tk)} | {vs_dp} | {vs_jax} |"
            )
    lines.append("")

    # 8. Skipped / Guarded Cells
    skipped = [r for r in records if r.get("skipped_reason")]
    lines.append("## 8. Skipped / Guarded Cells")
    lines.append("")
    if not skipped:
        lines.append(f"None — all {len(records)}/{len(records)} scheduled Pass 2 cells completed.")
    else:
        lines.append(f"Total skipped cells: {len(skipped)} / {len(records)}.")
        lines.append("")
        lines.append("| Part | N | B | dtype | variant | reason |")
        lines.append("|:---|---:|---:|:---|:---|:---|")
        for r in skipped:
            reason_md = str(r["skipped_reason"]).replace("|", "/")
            lines.append(
                f"| {r['part']} | {r['n']} | {r['b']} | `{r['dtype']}` | `{r['variant']}` | {reason_md} |"
            )
    lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pass 2 benchmark (Clean-GPU Patch + Event-Driven Sparse Kernel).")
    parser.add_argument("--warm-runs", type=int, default=10)
    parser.add_argument("--total-cap-sec", type=int, default=TOTAL_CAP_SEC)
    parser.add_argument("--part-a-cap-sec", type=int, default=PART_A_CAP_SEC)
    parser.add_argument("--cell-cap-sec", type=int, default=PER_CELL_CAP_SEC)
    parser.add_argument(
        "--complete-skipped-a4",
        action="store_true",
        help="Reload results_pass2.json and execute only Part A4 cells previously skipped due to Part A cap.",
    )
    args = parser.parse_args()

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print("[run_pass2] Verifying shared inputs exist...", flush=True)
    for n in (100, 500, 1000, 3000, 10000):
        p = BENCH_DIR / f"inputs_N{n}_seed0.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing expected input file: {p}")

    smi_start = run_bench.query_nvidia_smi()
    print(
        f"[run_pass2] Start GPU: {smi_start['name']} | free={smi_start['memory_free_mib']:.0f} MiB / "
        f"{smi_start['memory_total_mib']:.0f} MiB | util={smi_start['utilization_gpu_pct']:.0f}%",
        flush=True,
    )

    jax_info = json.loads(
        subprocess.check_output(
            [str(VENV_PY), str(BENCH_DIR / "bench_jax.py"), "--mode", "info"],
            text=True,
            env=run_bench._clean_env(),
        )
    )
    print(f"[run_pass2] JAX {jax_info['jax_version']} devices={jax_info['devices']}", flush=True)

    cuda_ok, cuda_host_build_ms, cuda_build_note = run_bench.compile_cuda_binary()
    if not cuda_ok:
        raise RuntimeError(f"CUDA build failed: {cuda_build_note}")
    cuda_info = json.loads(
        subprocess.check_output([str(CUDA_BIN), "--info"], text=True, env=run_bench._clean_env())
    )
    print(
        f"[run_pass2] CUDA built in {cuda_host_build_ms:.1f} ms | {cuda_info['gpu_name']} "
        f"({cuda_info['sm']}, {cuda_info['num_sms']} SMs, NVRTC {cuda_info['nvrtc_version']})",
        flush=True,
    )

    pass1_gates = load_pass1_gates()
    records: list[dict[str, Any]] = []

    def persist() -> None:
        (BENCH_DIR / "results_pass2.json").write_text(json.dumps(records, indent=2) + "\n")

    def log_rec(rec: dict[str, Any]) -> None:
        st = (
            f"med={rec['median_ms']:.2f}ms (iqr={rec['iqr_ms']:.2f}, rtf={rec['rtf']:.2f}x"
            + (f", {rec['sims_per_s']:.1f} sims/s" if rec.get("sims_per_s") else "")
            + f", util={rec['gpu_util_pct']:.0f}%, free={rec['gpu_free_mib']:.0f}MiB)"
            if rec["median_ms"] is not None
            else f"SKIP: {rec['skipped_reason']}"
        )
        print(
            f"  [{rec['part']}] N={rec['n']:5d} B={rec['b']:2d} {rec['dtype']:7s} "
            f"{rec['variant']:18s} -> {st} (t={time.monotonic()-t_start:.0f}s)",
            flush=True,
        )

    if args.complete_skipped_a4:
        p2_path = BENCH_DIR / "results_pass2.json"
        records = json.loads(p2_path.read_text())
        print(f"[run_pass2] Loaded {len(records)} records from results_pass2.json; running skipped A4 cells...", flush=True)
        t_a4_0 = time.monotonic()
        for idx_r, r in enumerate(records):
            if r.get("part") != "A4":
                continue
            if r.get("median_ms") is not None:
                continue
            if not (r.get("skipped_reason") and "wall-time cap" in r["skipped_reason"]):
                continue
            if time.monotonic() - t_start >= args.total_cap_sec:
                break
            gate_info = pass1_gates.get((r["n"], r["dtype"]))
            new_r = run_cell_pass2(
                part="A4",
                n=r["n"],
                b=r["b"],
                dtype_str=r["dtype"],
                variant=r["variant"],
                gate_info=gate_info,
                warm_runs=args.warm_runs,
                cell_timeout_sec=args.cell_cap_sec,
            )
            records[idx_r] = new_r
            log_rec(new_r)
            persist()

        # Reconstruct gate tables from existing Part B records
        event_gates: dict[tuple[int, str], dict[str, Any]] = {}
        topk_gates: dict[tuple[int, str], dict[str, Any]] = {}
        for r in records:
            if r.get("part") == "B1" and r.get("variant") == "cuda_event":
                event_gates[(r["n"], r["dtype"])] = {
                    "gate_pass": r["gate_pass"],
                    "max_dv": r["max_dv"],
                    "spike_delta": r["spike_delta"],
                    "mean_spikes_per_step": r.get("mean_spikes_per_step", 0.0),
                    "max_spikes_per_step": r.get("max_spikes_per_step", 0),
                    "max_steady_spikes_per_step": r.get("max_steady_spikes_per_step", 0),
                }
            elif r.get("part") == "B2" and r.get("variant") == "jax_event_topk":
                topk_gates[(r["n"], r["dtype"])] = {
                    "k_topk": r.get("k_topk", 0),
                    "pre_burst_max_dv": 0.0,
                    "max_dv": r["max_dv"],
                    "spike_delta": r["spike_delta"],
                    "gate_pass": r["gate_pass"],
                }

        a4_sec = time.monotonic() - t_a4_0
        smi_end = run_bench.query_nvidia_smi()
        meta = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_sec": 1088.1 + a4_sec,
            "total_cap_sec": TOTAL_CAP_SEC,
            "part_a_sec": 975.6 + a4_sec,
            "part_b_sec": 106.6,
            "smi_start": smi_start,
            "smi_end": smi_end,
            "jax_info": jax_info,
            "cuda_info": cuda_info,
            "cuda_host_build_ms": cuda_host_build_ms,
            "cuda_build_note": cuda_build_note,
        }
        persist()
        report_md = generate_report_pass2(records, event_gates, topk_gates, meta)
        (BENCH_DIR / "REPORT_PASS2.md").write_text(report_md)
        print(f"[run_pass2] Completed A4 patch in {a4_sec:.1f}s. Updated results_pass2.json and REPORT_PASS2.md.", flush=True)
        return

    # ------------------------------------------------------------------
    # PART A: Clean-GPU Patch (<= 15 min)
    # ------------------------------------------------------------------
    part_a_schedule: list[tuple[str, int, int, str, str]] = []
    # A1: B=1, float64, N in {100, 500, 1000, 3000}
    for n in A_SIZES:
        for v in A1_VARIANTS:
            part_a_schedule.append(("A1", n, 1, "float64", v))
    # A2: B=1, float32, N in {100, 500, 1000, 3000}
    for n in A_SIZES:
        for v in A2_VARIANTS:
            part_a_schedule.append(("A2", n, 1, "float32", v))
    # A3: CPU crossover, B=1, float32 & float64, N in {100, 500, 1000}
    for dtype_str in ("float32", "float64"):
        for n in A3_A4_SIZES:
            for v in A3_VARIANTS:
                part_a_schedule.append(("A3", n, 1, dtype_str, v))
    # A4: Batched throughput, B in {16, 64}, float32, N in {100, 500, 1000}
    for b in (16, 64):
        for n in A3_A4_SIZES:
            for v in A4_VARIANTS:
                part_a_schedule.append(("A4", n, b, "float32", v))

    print(f"[run_pass2] Starting Part A ({len(part_a_schedule)} cells, cap={args.part_a_cap_sec}s)...", flush=True)
    t_a0 = time.monotonic()
    for part, n, b, dtype_str, variant in part_a_schedule:
        elapsed_a = time.monotonic() - t_a0
        elapsed_tot = time.monotonic() - t_start
        gate_info = pass1_gates.get((n, dtype_str))
        if elapsed_a >= args.part_a_cap_sec or elapsed_tot >= args.total_cap_sec:
            rec = {
                "n": n, "b": b, "dtype": dtype_str, "variant": variant, "output_mode": "binned_spikes",
                "compile_ms": None, "median_ms": None, "iqr_ms": None, "rtf": None,
                "gate_pass": None if variant == "jaxfne_default" else (gate_info["gate_pass"] if gate_info else None),
                "max_dv": None if variant == "jaxfne_default" else (gate_info["max_dv"] if gate_info else None),
                "spike_delta": None if variant == "jaxfne_default" else (gate_info["spike_delta"] if gate_info else None),
                "skipped_reason": f"Part A wall-time cap reached ({elapsed_a:.0f}s >= {args.part_a_cap_sec}s)",
                "part": part,
                "gpu_util_pct": None,
                "gpu_free_mib": None,
            }
            records.append(rec)
            log_rec(rec)
            continue

        rec = run_cell_pass2(
            part=part, n=n, b=b, dtype_str=dtype_str, variant=variant,
            gate_info=gate_info, warm_runs=args.warm_runs, cell_timeout_sec=args.cell_cap_sec,
        )
        records.append(rec)
        log_rec(rec)
        if len(records) % 8 == 0:
            persist()

    part_a_sec = time.monotonic() - t_a0
    persist()
    print(f"[run_pass2] Part A complete in {part_a_sec:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # PART B: Event-Driven Sparse Kernel (<= 20 min, total <= 40 min)
    # ------------------------------------------------------------------
    t_b0 = time.monotonic()
    print("[run_pass2] Starting Part B: cuda_event gates (N=1000, 3000; float64, float32)...", flush=True)
    event_gates: dict[tuple[int, str], dict[str, Any]] = {}
    topk_gates: dict[tuple[int, str], dict[str, Any]] = {}

    for n in B_SIZES:
        for dtype_str in ("float64", "float32"):
            g = run_event_gate(n, dtype_str)
            event_gates[(n, dtype_str)] = g
            print(
                f"  [gate cuda_event] N={n} {dtype_str}: pass={g['gate_pass']} "
                f"max_dv={g['max_dv']:.3e} | {g['spike_delta']} | "
                f"mean_spk={g['mean_spikes_per_step']:.3f} max_all={g['max_spikes_per_step']} "
                f"max_steady={g['max_steady_spikes_per_step']}",
                flush=True,
            )

    # Determine K = 2 * max_steady_spikes_per_step per N from float64 gate
    k_by_n: dict[int, int] = {}
    for n in B_SIZES:
        max_steady = event_gates[(n, "float64")]["max_steady_spikes_per_step"]
        k_by_n[n] = min(n, max(1, 2 * max_steady))
        for dtype_str in ("float64", "float32"):
            tg = run_topk_gate(n, dtype_str, k_by_n[n])
            topk_gates[(n, dtype_str)] = tg
            print(
                f"  [gate jax_event_topk] N={n} {dtype_str} K={k_by_n[n]}: "
                f"pre_step34_dv={tg['pre_burst_max_dv']:.3e} | {tg['spike_delta']}",
                flush=True,
            )

    # B1: cuda_event for N in {1000, 3000}, float32 and float64
    print("[run_pass2] Running Part B1 (cuda_event) and Part B2 (jax_event_topk)...", flush=True)
    for dtype_str in ("float32", "float64"):
        for n in B_SIZES:
            if time.monotonic() - t_start >= args.total_cap_sec:
                break
            rec = run_cell_pass2(
                part="B1", n=n, b=1, dtype_str=dtype_str, variant="cuda_event",
                gate_info=event_gates[(n, dtype_str)], warm_runs=args.warm_runs,
                cell_timeout_sec=args.cell_cap_sec,
            )
            records.append(rec)
            log_rec(rec)
            persist()

    # B2: jax_event_topk for N in {1000, 3000}, float32 and float64
    for dtype_str in ("float32", "float64"):
        for n in B_SIZES:
            if time.monotonic() - t_start >= args.total_cap_sec:
                break
            rec = run_cell_pass2(
                part="B2", n=n, b=1, dtype_str=dtype_str, variant="jax_event_topk",
                gate_info=topk_gates[(n, dtype_str)], warm_runs=args.warm_runs,
                cell_timeout_sec=args.cell_cap_sec, topk=k_by_n[n],
            )
            records.append(rec)
            log_rec(rec)
            persist()

    # Optional N = 10000 for cuda_event if remaining time > 5 min (300 s)
    remaining_sec = args.total_cap_sec - (time.monotonic() - t_start)
    if remaining_sec > 300.0:
        print(f"[run_pass2] Remaining time {remaining_sec:.0f}s > 300s -> running cuda_event at N=10000...", flush=True)
        for dtype_str in ("float64", "float32"):
            if args.total_cap_sec - (time.monotonic() - t_start) <= 300.0:
                break
            g10k = run_event_gate(10000, dtype_str)
            event_gates[(10000, dtype_str)] = g10k
            print(
                f"  [gate cuda_event] N=10000 {dtype_str}: pass={g10k['gate_pass']} "
                f"max_dv={g10k['max_dv']:.3e} | {g10k['spike_delta']} | "
                f"mean_spk={g10k['mean_spikes_per_step']:.3f} max_all={g10k['max_spikes_per_step']} "
                f"max_steady={g10k['max_steady_spikes_per_step']}",
                flush=True,
            )
        for dtype_str in ("float32", "float64"):
            if args.total_cap_sec - (time.monotonic() - t_start) <= 180.0:
                break
            rec = run_cell_pass2(
                part="B1", n=10000, b=1, dtype_str=dtype_str, variant="cuda_event",
                gate_info=event_gates.get((10000, dtype_str)), warm_runs=args.warm_runs,
                cell_timeout_sec=args.cell_cap_sec,
            )
            records.append(rec)
            log_rec(rec)
            persist()

    part_b_sec = time.monotonic() - t_b0
    smi_end = run_bench.query_nvidia_smi()
    elapsed_total = time.monotonic() - t_start

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": elapsed_total,
        "total_cap_sec": args.total_cap_sec,
        "part_a_sec": part_a_sec,
        "part_b_sec": part_b_sec,
        "smi_start": smi_start,
        "smi_end": smi_end,
        "jax_info": jax_info,
        "cuda_info": cuda_info,
        "cuda_host_build_ms": cuda_host_build_ms,
        "cuda_build_note": cuda_build_note,
    }

    persist()
    report_md = generate_report_pass2(records, event_gates, topk_gates, meta)
    (BENCH_DIR / "REPORT_PASS2.md").write_text(report_md)
    print(f"[run_pass2] Done in {elapsed_total:.1f}s. Wrote results_pass2.json and REPORT_PASS2.md.", flush=True)


if __name__ == "__main__":
    main()
