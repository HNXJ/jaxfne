"""Orchestrator for native C++/CUDA vs Python JAX benchmark (SPEC.md)."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
SCRATCH_DIR = Path("/tmp/_temp_cudabench/scratch")
INPUTS_DIR = SCRATCH_DIR / "inputs"
GATE_DIR = SCRATCH_DIR / "gate"
CUDA_BIN = SCRATCH_DIR / "bench_cuda"
VENV_PY = Path("/tmp/_temp_cudabench/venv/bin/python")

NS = (100, 500, 1000, 3000, 10000)
# Priority order per SPEC.md §2
PRIORITY_BLOCKS = [
    (1, "float32"),
    (1, "float64"),
    (16, "float32"),
    (16, "float64"),
    (64, "float32"),
    (64, "float64"),
]
JAX_VARIANTS = [
    "jaxfne_default",
    "jax_scan_gpu_u1",
    "jax_scan_gpu_u10",
    "jax_scan_gpu_u20",
    "jax_scan_cpu_u1",
]
CUDA_VARIANTS = [
    "cuda_host_loop",
    "cuda_graph",
    "cuda_persistent",
    "cuda_persistent_skipzero",
]
WALL_CAP_S = 42 * 60  # stop launching new cells before 45-min hard cap


def query_gpu_status() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_free_mib": int(parts[3]),
        "memory_total_mib": int(parts[4]),
        "utilization_pct": int(parts[5]),
    }


def estimate_vram_mib(n: int, b: int, dtype_str: str, output_mode: str) -> float:
    elem = 8 if dtype_str == "float64" else 4
    wt_bytes = n * n * elem
    state_bytes = 6 * b * n * elem
    out_steps = 1000 if output_mode == "binned_spikes" else 10000
    out_bytes = out_steps * b * n * elem
    return (wt_bytes + state_bytes + out_bytes) / (1024.0 * 1024.0)


def compile_cuda() -> float:
    import nvidia.cuda_nvrtc
    import nvidia.cuda_runtime

    nvrtc_dir = Path(list(nvidia.cuda_nvrtc.__path__)[0])
    rt_dir = Path(list(nvidia.cuda_runtime.__path__)[0])
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-x",
        "c++",
        str(BENCH_DIR / "bench_cuda.cu"),
        f"-I{rt_dir / 'include'}",
        f"-I{nvrtc_dir / 'include'}",
        f"-L{nvrtc_dir / 'lib'}",
        f"-Wl,-rpath,{nvrtc_dir / 'lib'}",
        "-lcuda",
        "-l:libnvrtc.so.12",
        "-o",
        str(CUDA_BIN),
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    return (time.perf_counter() - t0) * 1000.0


def run_gate(n: int, dtype_str: str, gpp_build_ms: float) -> dict[str, Any]:
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    subprocess.run(
        [
            str(VENV_PY),
            str(BENCH_DIR / "bench_jax.py"),
            "--inputs-dir",
            str(INPUTS_DIR),
            "--n",
            str(n),
            "--b",
            "1",
            "--dtype",
            dtype_str,
            "--variant",
            "jax_scan_gpu_u1",
            "--dump-gate",
            str(GATE_DIR),
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            str(CUDA_BIN),
            "--inputs-dir",
            str(INPUTS_DIR),
            "--source",
            str(BENCH_DIR / "bench_cuda.cu"),
            "--n",
            str(n),
            "--b",
            "1",
            "--dtype",
            dtype_str,
            "--variant",
            "cuda_host_loop",
            "--output-mode",
            "full_v",
            "--n-steps",
            "1000",
            "--dump-gate",
            str(GATE_DIR),
            "--gpp-build-ms",
            f"{gpp_build_ms:.3f}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    np_dtype = np.float64 if dtype_str == "float64" else np.float32
    v_jax = np.fromfile(GATE_DIR / f"v_jax_N{n}_{dtype_str}.bin", dtype=np_dtype).reshape(1000, n)
    s_jax = np.fromfile(GATE_DIR / f"s_jax_N{n}_{dtype_str}.bin", dtype=np_dtype).reshape(1000, n)
    v_cuda = np.fromfile(GATE_DIR / f"v_cuda_N{n}_{dtype_str}.bin", dtype=np_dtype).reshape(1000, n)
    s_cuda = np.fromfile(GATE_DIR / f"s_cuda_N{n}_{dtype_str}.bin", dtype=np_dtype).reshape(1000, n)

    dv = np.abs(v_jax - v_cuda)
    max_dv = float(np.max(dv))
    spike_delta = int(np.sum(np.abs(s_jax - s_cuda) > 0.5))

    first_div_ms = None
    if dtype_str == "float32":
        step_max_dv = np.max(dv, axis=1)
        step_s_diff = np.any(np.abs(s_jax - s_cuda) > 0.5, axis=1)
        div_steps = np.where((step_max_dv > 1e-3) | step_s_diff)[0]
        if len(div_steps) > 0:
            first_div_ms = round((int(div_steps[0]) + 1) * 0.1, 1)
        gate_pass = True  # float32 chaos is recorded, not failed (SPEC.md §6)
    else:
        gate_pass = bool(max_dv <= 1e-9 and spike_delta == 0)

    return {
        "n": n,
        "dtype": dtype_str,
        "gate_pass": gate_pass,
        "max_dv": max_dv,
        "spike_delta": spike_delta,
        "first_div_ms": first_div_ms,
    }


def make_record(
    n: int,
    b: int,
    dtype_str: str,
    variant: str,
    output_mode: str,
    gate_info: dict[str, Any],
    res: dict[str, Any],
) -> dict[str, Any]:
    if variant == "jaxfne_default":
        gate_pass = False
        max_dv = None
        spike_delta = None
    else:
        gate_pass = gate_info["gate_pass"]
        max_dv = gate_info["max_dv"]
        spike_delta = gate_info["spike_delta"]

    return {
        "n": n,
        "b": b,
        "dtype": dtype_str,
        "variant": variant,
        "output_mode": output_mode,
        "compile_ms": res.get("compile_ms"),
        "median_ms": res.get("median_ms"),
        "iqr_ms": res.get("iqr_ms"),
        "rtf": res.get("rtf"),
        "gate_pass": gate_pass,
        "max_dv": max_dv,
        "spike_delta": spike_delta,
        "skipped_reason": res.get("skipped_reason"),
    }


def run_cell(
    n: int,
    b: int,
    dtype_str: str,
    variant: str,
    output_mode: str,
    gpp_build_ms: float,
) -> dict[str, Any]:
    if variant == "jaxfne_default" and b != 1:
        return {"skipped_reason": "jaxfne.simulate is B=1 only"}

    est_mib = estimate_vram_mib(n, b, dtype_str, output_mode)
    if variant != "jax_scan_cpu_u1":
        gpu_now = query_gpu_status()
        if est_mib + 512.0 > gpu_now["memory_free_mib"]:
            return {
                "skipped_reason": (
                    f"insufficient_gpu_memory (est {est_mib:.0f} MiB + 512 MiB > "
                    f"free {gpu_now['memory_free_mib']} MiB)"
                )
            }

    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    try:
        if variant in JAX_VARIANTS:
            proc = subprocess.run(
                [
                    str(VENV_PY),
                    str(BENCH_DIR / "bench_jax.py"),
                    "--inputs-dir",
                    str(INPUTS_DIR),
                    "--n",
                    str(n),
                    "--b",
                    str(b),
                    "--dtype",
                    dtype_str,
                    "--variant",
                    variant,
                    "--output-mode",
                    output_mode,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
        else:
            proc = subprocess.run(
                [
                    str(CUDA_BIN),
                    "--inputs-dir",
                    str(INPUTS_DIR),
                    "--source",
                    str(BENCH_DIR / "bench_cuda.cu"),
                    "--n",
                    str(n),
                    "--b",
                    str(b),
                    "--dtype",
                    dtype_str,
                    "--variant",
                    variant,
                    "--output-mode",
                    output_mode,
                    "--gpp-build-ms",
                    f"{gpp_build_ms:.3f}",
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
    except subprocess.TimeoutExpired:
        return {"skipped_reason": "cell_timeout_300s"}

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["unknown_error"]
        return {"skipped_reason": f"error: {err_tail[0][:160]}"}

    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def write_report(
    results: list[dict[str, Any]],
    gates: dict[tuple[int, str], dict[str, Any]],
    gpu_before: dict[str, Any],
    gpu_after: dict[str, Any],
    env_info: dict[str, Any],
    out_path: Path,
) -> None:
    lines: list[str] = []
    lines.append("# Benchmark Report: Native C++/CUDA vs Python JAX (`T = 1000.0 ms`, `dt = 0.1 ms`)")
    lines.append("")
    lines.append("## 1. Environment & GPU Contention")
    lines.append("")
    lines.append(f"- **GPU:** `{gpu_before['gpu_name']}` (driver `{gpu_before['driver_version']}`, total `{gpu_before['memory_total_mib']} MiB`)")
    lines.append(f"- **VRAM before:** `{gpu_before['memory_used_mib']} / {gpu_before['memory_total_mib']} MiB` (`{gpu_before['memory_free_mib']} MiB` free, util `{gpu_before['utilization_pct']}%`)")
    lines.append(f"- **VRAM after:** `{gpu_after['memory_used_mib']} / {gpu_after['memory_total_mib']} MiB` (`{gpu_after['memory_free_mib']} MiB` free, util `{gpu_after['utilization_pct']}%`)")
    lines.append(f"- **Software:** Python `{env_info['python']}`, JAX `{env_info['jax']}`, NumPy `{env_info['numpy']}`, `g++` `{env_info['gpp']}`, NVRTC `{env_info['nvrtc']}` (native C++ host + NVRTC `sm_86` CUBIN; `jax_default_matmul_precision='highest'`).")
    lines.append("")

    lines.append("## 2. Numerical Equivalence Gate (`B = 1`, `100 ms` = `1000` steps)")
    lines.append("")
    lines.append("| N | dtype | `gate_pass` | `max |ΔV|` (mV) | `spike_delta` | First `float32` div (ms) |")
    lines.append("|---:|:---|:---:|---:|---:|---:|")
    for n in NS:
        for dt in ("float64", "float32"):
            g = gates.get((n, dt))
            if not g:
                continue
            div_s = f"{g['first_div_ms']:.1f}" if g.get("first_div_ms") is not None else "-"
            lines.append(
                f"| {n} | `{dt}` | {'PASS' if g['gate_pass'] else 'FAIL'} | "
                f"`{g['max_dv']:.3e}` | {g['spike_delta']} | {div_s} |"
            )
    lines.append("")

    def best_of(b: int, dt: str, n: int, mode: str, variants: list[str]) -> tuple[str | None, float | None]:
        cands = [
            r for r in results
            if r["b"] == b and r["dtype"] == dt and r["n"] == n
            and r["output_mode"] == mode and r["variant"] in variants
            and r["skipped_reason"] is None and r["median_ms"] is not None
        ]
        if not cands:
            return None, None
        best = min(cands, key=lambda r: r["median_ms"])
        return best["variant"], float(best["median_ms"])

    lines.append("## 3. `B = 1` Latency (`binned_spikes`, median ms / RTF)")
    lines.append("")
    lines.append("| dtype | N | `jaxfne_default` (ms) | Best JAX GPU (ms) | `cuda_host_loop` (ms) | `cuda_graph` (ms) | `cuda_persistent` (ms) | Speedup (Best JAX / `cuda_persistent`) |")
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|")

    def fmt_cell(b: int, dt: str, n: int, mode: str, var: str) -> str:
        matches = [r for r in results if r["b"] == b and r["dtype"] == dt and r["n"] == n and r["output_mode"] == mode and r["variant"] == var]
        if not matches:
            return "-"
        r = matches[0]
        if r["skipped_reason"] is not None or r["median_ms"] is None:
            return f"skip ({r['skipped_reason']})"
        return f"{r['median_ms']:.2f}"

    ratio_rows: list[tuple[str, int, float]] = []
    for dt in ("float32", "float64"):
        for n in NS:
            b_jax_name, b_jax_ms = best_of(1, dt, n, "binned_spikes", ["jax_scan_gpu_u1", "jax_scan_gpu_u10", "jax_scan_gpu_u20"])
            pers_matches = [r for r in results if r["b"] == 1 and r["dtype"] == dt and r["n"] == n and r["output_mode"] == "binned_spikes" and r["variant"] == "cuda_persistent"]
            pers_ms = pers_matches[0]["median_ms"] if (pers_matches and pers_matches[0]["skipped_reason"] is None) else None
            if b_jax_ms is not None and pers_ms is not None and pers_ms > 0:
                ratio = b_jax_ms / pers_ms
                ratio_s = f"**{ratio:.2f}x**"
                if n <= 3000:
                    ratio_rows.append((dt, n, ratio))
            else:
                ratio_s = "-"
            b_jax_s = f"{b_jax_ms:.2f} ({b_jax_name.split('_')[-1]})" if b_jax_ms is not None else "-"
            lines.append(
                f"| `{dt}` | {n} | {fmt_cell(1, dt, n, 'binned_spikes', 'jaxfne_default')} | "
                f"{b_jax_s} | {fmt_cell(1, dt, n, 'binned_spikes', 'cuda_host_loop')} | "
                f"{fmt_cell(1, dt, n, 'binned_spikes', 'cuda_graph')} | "
                f"{fmt_cell(1, dt, n, 'binned_spikes', 'cuda_persistent')} | {ratio_s} |"
            )
    lines.append("")

    lines.append("## 4. `B = 1` `full_v` (`N <= 1000`, median ms)")
    lines.append("")
    lines.append("| dtype | N | Best JAX GPU (ms) | `cuda_host_loop` (ms) | `cuda_graph` (ms) | `cuda_persistent` (ms) |")
    lines.append("|:---|---:|---:|---:|---:|---:|")
    for dt in ("float32", "float64"):
        for n in (100, 500, 1000):
            b_jax_name, b_jax_ms = best_of(1, dt, n, "full_v", ["jax_scan_gpu_u1", "jax_scan_gpu_u10", "jax_scan_gpu_u20"])
            b_jax_s = f"{b_jax_ms:.2f} ({b_jax_name.split('_')[-1]})" if b_jax_ms is not None else "-"
            lines.append(
                f"| `{dt}` | {n} | {b_jax_s} | "
                f"{fmt_cell(1, dt, n, 'full_v', 'cuda_host_loop')} | "
                f"{fmt_cell(1, dt, n, 'full_v', 'cuda_graph')} | "
                f"{fmt_cell(1, dt, n, 'full_v', 'cuda_persistent')} |"
            )
    lines.append("")

    lines.append("## 5. Batched Throughput (`B = 16, 64`, `binned_spikes`, median ms)")
    lines.append("")
    lines.append("| B | dtype | N | Best JAX GPU (ms) | `cuda_host_loop` (ms) | `cuda_graph` (ms) |")
    lines.append("|---:|:---|---:|---:|---:|---:|")
    for b in (16, 64):
        for dt in ("float32", "float64"):
            for n in NS:
                b_jax_name, b_jax_ms = best_of(b, dt, n, "binned_spikes", ["jax_scan_gpu_u1", "jax_scan_gpu_u10", "jax_scan_gpu_u20"])
                b_jax_s = f"{b_jax_ms:.2f} ({b_jax_name.split('_')[-1]})" if b_jax_ms is not None else "-"
                lines.append(
                    f"| {b} | `{dt}` | {n} | {b_jax_s} | "
                    f"{fmt_cell(b, dt, n, 'binned_spikes', 'cuda_host_loop')} | "
                    f"{fmt_cell(b, dt, n, 'binned_spikes', 'cuda_graph')} |"
                )
    lines.append("")

    lines.append("## 6. Decision-Rule Verdict (`SPEC.md` §1)")
    lines.append("")
    passing_3x = [row for row in ratio_rows if row[2] >= 3.0]
    if ratio_rows:
        min_r = min(r[2] for r in ratio_rows)
        max_r = max(r[2] for r in ratio_rows)
        verdict = "YES — `jax.ffi` wrapper recommended" if len(passing_3x) == len(ratio_rows) else (
            "PARTIAL — `>= 3x` on some `(N, dtype)` cells" if passing_3x else "NO — `< 3x` across `N <= 3000`"
        )
        lines.append(f"- **Verdict:** **{verdict}** (`{len(passing_3x)}/{len(ratio_rows)}` cells for `N <= 3000` achieved `>= 3.0x`; range `{min_r:.2f}x` to `{max_r:.2f}x`).")
    else:
        lines.append("- **Verdict:** INCONCLUSIVE (missing `cuda_persistent` or JAX GPU timings for `N <= 3000`).")
    lines.append("- **Note:** `jaxfne_default` uses `jaxfne.construct` / `jaxfne.simulate` presets and is reported as wrapper-overhead timing (not trajectory-matched).")

    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t_start = time.monotonic()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    gpu_before = query_gpu_status()
    print("GPU before:", gpu_before, flush=True)

    # 1. Generate all inputs
    subprocess.run(
        [str(VENV_PY), str(BENCH_DIR / "make_inputs.py"), "--out-dir", str(INPUTS_DIR)],
        check=True,
    )

    # 2. Compile C++/CUDA driver
    gpp_build_ms = compile_cuda()
    print(f"Compiled bench_cuda in {gpp_build_ms:.1f} ms", flush=True)

    # Collect environment info
    gpp_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    env_info = {
        "python": sys.version.split()[0],
        "jax": subprocess.check_output(
            [str(VENV_PY), "-c", "import jax; print(jax.__version__)"] if False else [str(VENV_PY), str(SCRATCH_DIR / "check_env.py")],
            env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
            text=True,
        ),
        "numpy": np.__version__,
        "gpp": gpp_ver,
        "nvrtc": "12.9.86",
    }
    # Parse jax version cleanly from check_env.py output
    for line in env_info["jax"].splitlines():
        if line.startswith("jax:"):
            env_info["jax"] = line.split(":", 1)[1].strip()
            break

    # 3. Run Numerical Equivalence Gate (SPEC.md §6)
    gates: dict[tuple[int, str], dict[str, Any]] = {}
    for dt in ("float64", "float32"):
        for n in NS:
            g = run_gate(n, dt, gpp_build_ms)
            gates[(n, dt)] = g
            print(f"GATE N={n} {dt}: pass={g['gate_pass']} max_dv={g['max_dv']:.3e} spike_delta={g['spike_delta']} div_ms={g['first_div_ms']}", flush=True)

    # 4. Run timing grid in priority order
    results: list[dict[str, Any]] = []
    results_path = BENCH_DIR / "results.json"

    for b, dt in PRIORITY_BLOCKS:
        for n in NS:
            if time.monotonic() - t_start > WALL_CAP_S:
                print("Approaching 45-min wall cap; stopping new cells.", flush=True)
                break
            modes = ["binned_spikes", "full_v"] if n <= 1000 else ["binned_spikes"]
            gate_info = gates[(n, dt)]
            for mode in modes:
                for variant in JAX_VARIANTS + CUDA_VARIANTS:
                    if variant == "jaxfne_default" and mode == "full_v":
                        continue
                    if time.monotonic() - t_start > WALL_CAP_S:
                        res = {"skipped_reason": "wall_time_cap"}
                    else:
                        res = run_cell(n, b, dt, variant, mode, gpp_build_ms)
                    rec = make_record(n, b, dt, variant, mode, gate_info, res)
                    results.append(rec)
                    print(
                        f"B={b} {dt} N={n} {mode} {variant}: "
                        f"med={rec['median_ms']} skip={rec['skipped_reason']}",
                        flush=True,
                    )
            results_path.write_text(json.dumps(results, indent=2) + "\n")

    gpu_after = query_gpu_status()
    print("GPU after:", gpu_after, flush=True)
    write_report(results, gates, gpu_before, gpu_after, env_info, BENCH_DIR / "REPORT.md")
    print(f"Done in {(time.monotonic() - t_start) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
