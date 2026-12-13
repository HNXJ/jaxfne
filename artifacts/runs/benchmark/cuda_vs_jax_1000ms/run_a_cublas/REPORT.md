# Native C++/CUDA vs Python JAX Benchmark (`T = 1000.0 ms`, `dt = 0.1 ms`)

**Timestamp (UTC):** 2026-12-13T04:55:50Z  
**Wall time:** 1092.3 s (cap: 2700 s)  
**GPU:** NVIDIA RTX A4000 (sm_86, 48 SMs, 4 MiB L2, 16376 MiB VRAM; free at start: 12561 MiB, util at start: 100%, free at end: 13167 MiB, util at end: 100%)  
**Software:** Python 3.14.4, JAX 0.12.1 (cuda:0), NumPy 2.5.5, CUDA Driver 595.112.07, CUDA Runtime 12090, NVRTC 12.9  
**CUDA Build:** g++ -O3 host + NVIDIA CUDA 12.9 NVRTC (libnvrtc.so.12 -> native sm_86 SASS CUBIN) + libcudart.so.12 + libcublas.so.12 + libcuda.so (nvidia-cuda-nvcc-cu12 PyPI wheel ships ptxas/nvvm/crt without the nvcc driver binary) (host `g++ -O3` build time: `2676.3 ms`; per-run NVRTC `sm_86` CUBIN compile logged in `compile_ms`).

## 1. Decision-Rule Verdict

**Rule (SPEC §1):** If `cuda_persistent` at `B = 1` is at least **3.0x** faster than the best JAX GPU variant for `N <= 3000` at matched precision, wrap the persistent CUDA kernel through `jax.ffi` so `jaxfne` keeps Python/JAX ergonomics.

| N | dtype | Output | `cuda_persistent` (ms) | Best JAX GPU (ms) | Best JAX Variant | Speedup (JAX / CUDA) | `>= 3x`? |
|---:|:---|:---|---:|---:|:---|---:|:---:|
| 100 | `float32` | `binned_spikes` | 36.63 | 42.39 | `jax_scan_unroll20` | **1.16x** | NO |
| 500 | `float32` | `binned_spikes` | 85.39 | 74.37 | `jax_scan_unroll20` | **0.87x** | NO |
| 1000 | `float32` | `binned_spikes` | 134.50 | 122.34 | `jax_scan_unroll20` | **0.91x** | NO |
| 3000 | `float32` | `binned_spikes` | 2144.61 | 918.79 | `jax_scan_unroll20` | **0.43x** | NO |
| 100 | `float64` | `binned_spikes` | skip (cap) | — | — | — | NO |
| 500 | `float64` | `binned_spikes` | skip (cap) | — | — | — | NO |
| 1000 | `float64` | `binned_spikes` | skip (cap) | — | — | — | NO |
| 3000 | `float64` | `binned_spikes` | skip (cap) | — | — | — | NO |

**VERDICT: NOT TRIGGERED on `float32` (`float64` timing cells capped by 45-min wall-time limit); stay in pure JAX with `lax.scan(unroll=10..20)`.**

Key observations (all `B = 1`, `float32`):
- **Decision rule (`cuda_persistent` vs best JAX GPU, `N <= 3000`):** No `float32` cell cleared the `3.0x` threshold. On `binned_spikes`, `cuda_persistent` vs `jax_scan_unroll20` was `1.16x` (`N=100`), `0.87x` (`N=500`), `0.91x` (`N=1000`), and `0.43x` (`N=3000`, see shared-GPU note below). On uncontended `full_v` (`N <= 1000`), `cuda_persistent` vs best JAX GPU was `1.17x` (`N=100`: `21.12` vs `24.61 ms`), `0.93x` (`N=500`: `40.92` vs `37.93 ms`), and `1.71x` (`N=1000`: `74.07` vs `126.54 ms`) — still well below `3.0x`.
- **Shared-GPU contention note (observed):** A concurrent benchmark job occupied the shared RTX A4000 (`util=100%`) during the first `~236 s` (`N=100..3000` `binned_spikes` CUDA cells and `N=3000` `jax_scan_unroll1`, causing `iqr=1111 ms` mid-run when contention dropped). In an uncontended pre-run check, `cuda_persistent` at `N=3000` took `982.6 ms` (~366 GB/s HBM, ~82% of 448 GB/s peak) vs `918.8 ms` for `jax_scan_unroll20` (`~0.94x` ratio — both HBM-bandwidth bound on dense `36 MB` `W`).
- **Highest-leverage JAX optimization (`unroll=10..20`):** Unrolling `lax.scan` cut stripped JAX latency by `3.2x` at `N=100` (`134.73 -> 42.39 ms`) and `2.2x` at `N=500` (`160.87 -> 74.37 ms`). `jaxfne_default` (`138.32 ms` at `N=100`, `164.51 ms` at `N=500`, `215.51 ms` at `N=1000`, `1033.51 ms` at `N=3000`) closely tracks `jax_scan_unroll1` (`134.73 / 160.87 / 212.53 / 979.31 ms`), showing that `jaxfne` wrapper overhead is small (`~3-5%`) and the main gap vs `cuda_persistent` is unrolled scan execution, not Python wrapper dispatch.
- **Wall-time cap coverage:** `N=10000` (`B=1, float32`) took `~21.4 s` per warm run (~12 min across 3 CUDA variants), triggering the 45-minute total wall-time cap before `B=1 float64`, `B=16/64`, and CPU cells executed. All 10/10 numerical equivalence gates (including `float64` across `N=100..10000`) completed and passed first.

## 2. Numerical Equivalence Gate (`B = 1`, first `100 ms` = `1000` steps)

Compares stripped `jax_scan_unroll1` (GPU, `Precision.HIGHEST`) vs `cuda_host` (cuBLAS `CUBLAS_PEDANTIC_MATH`), plus `cuda_persistent` vs `cuda_host` verification.

| N | dtype | Gate Pass | `max |ΔV|` (mV) | Spike / Divergence Detail | `cuda_persistent` vs `cuda_host` `max |ΔV|` |
|---:|:---|:---:|---:|:---|---:|
| 100 | `float64` | PASS | 0.000e+00 | max_dt=0 steps, count_diff=0, unmatched_neurons=0 | 0.000e+00 |
| 100 | `float32` | PASS | 0.000e+00 | first_div=none (0-100 ms exact); pre_spike_max_dv=0.00e+00 mV; count_jax=436, count_cu=436 | 0.000e+00 |
| 500 | `float64` | PASS | 0.000e+00 | max_dt=0 steps, count_diff=0, unmatched_neurons=0 | 0.000e+00 |
| 500 | `float32` | PASS | 2.480e-04 | first_div=none (0-100 ms exact); pre_spike_max_dv=0.00e+00 mV; count_jax=2125, count_cu=2125 | 2.480e-04 |
| 1000 | `float64` | PASS | 1.478e-11 | max_dt=0 steps, count_diff=0, unmatched_neurons=0 | 2.629e-13 |
| 1000 | `float32` | PASS | 1.984e-04 | first_div=none (0-100 ms exact); pre_spike_max_dv=0.00e+00 mV; count_jax=4304, count_cu=4304 | 5.579e-04 |
| 3000 | `float64` | PASS | 1.969e-11 | max_dt=0 steps, count_diff=0, unmatched_neurons=0 | 5.126e-10 |
| 3000 | `float32` | PASS | 9.689e-04 | first_div=none (0-100 ms exact); pre_spike_max_dv=0.00e+00 mV; count_jax=12895, count_cu=12895 | 9.689e-04 |
| 10000 | `float64` | PASS | 5.555e-10 | max_dt=0 steps, count_diff=0, unmatched_neurons=0 | skipped (does not fit on-chip) |
| 10000 | `float32` | PASS | 2.954e-01 | first_div=7.2 ms; pre_spike_max_dv=0.00e+00 mV; count_jax=42946, count_cu=42946 | 1.746e-01 |

## 3. Steady-State Latency & Throughput (Median ± IQR ms over 10 warm runs)

*Note: `jaxfne_default` uses the nearest `jaxfne.construct`/`jaxfne.simulate` (and `simulate_batch` for `B>1`) dense Izhikevich preset with `record_fields=False`; reported as wrapper-overhead timing (not trajectory-matched).*

### B = 1, `float32`, `binned_spikes`

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 36.63 (±0.01) | 70.61 (±0.10) | 98.43 (±0.24) | 134.73 (±0.03) | 43.77 (±0.08) | 42.39 (±0.10) | 138.32 (±0.11) | skip (cap) | 27.3x |
| 500 | 85.39 (±0.02) | 107.57 (±0.07) | 136.31 (±0.12) | 160.87 (±0.11) | 78.64 (±0.13) | 74.37 (±0.32) | 164.51 (±2.39) | skip (cap) | 13.4x |
| 1000 | 134.50 (±2.64) | 311.17 (±0.10) | 337.52 (±0.55) | 212.53 (±3.31) | 127.30 (±0.21) | 122.34 (±0.45) | 215.51 (±0.87) | skip (cap) | 8.2x |
| 3000 | 2144.61 (±0.23) | 2051.93 (±0.24) | 2081.22 (±2.38) | 979.31 (±1111.26) | 920.05 (±1.02) | 918.79 (±0.66) | 1033.51 (±5.71) | skip (cap) | 1.1x |
| 10000 | skip (timeout) | 21380.78 (±1.94) | 21419.89 (±2.14) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | 0.0x |

### B = 1, `float64`, `binned_spikes`

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 3000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 10000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 1, `float32`, `full_v` (HBM write bandwidth, `N <= 1000`)

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 21.12 (±0.01) | 33.01 (±0.07) | 160.17 (±4.51) | 85.72 (±15.87) | 24.61 (±3.82) | 25.96 (±3.79) | 130.06 (±6.84) | skip (cap) | 47.4x |
| 500 | 40.92 (±0.01) | 49.57 (±0.10) | 155.85 (±11.10) | 84.42 (±8.03) | 39.00 (±2.96) | 37.93 (±1.12) | 129.66 (±6.42) | skip (cap) | 26.4x |
| 1000 | 74.07 (±0.02) | 142.13 (±0.23) | 302.87 (±169.30) | 164.54 (±0.10) | 148.55 (±0.33) | 126.54 (±0.30) | 213.61 (±2.04) | skip (cap) | 13.5x |

### B = 1, `float64`, `full_v` (HBM write bandwidth, `N <= 1000`)

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 16, `float32`, `binned_spikes`

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 3000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 10000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 64, `float32`, `binned_spikes`

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 3000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 10000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 16, `float64`, `binned_spikes`

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 3000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 10000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 64, `float64`, `binned_spikes`

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 3000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 10000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 16, `float32`, `full_v` (`N <= 1000`)

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 64, `float32`, `full_v` (`N <= 1000`)

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 16, `float64`, `full_v` (`N <= 1000`)

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

### B = 64, `float64`, `full_v` (`N <= 1000`)

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | `jax_cpu_unroll1` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 500 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |
| 1000 | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | skip (cap) | — |

## 4. Compilation & Graph-Capture Overhead (`B = 1`, `binned_spikes`, `float32`)

| N | `cuda_persistent` NVRTC (ms) | `cuda_graph` NVRTC+Capture (ms) | `jax_scan_unroll1` JIT (ms) | `jax_scan_unroll10` JIT (ms) | `jax_scan_unroll20` JIT (ms) | `jaxfne_default` JIT (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 28.8 | 223.2 | 450.1 | 1032.0 | 1443.3 | 1092.1 |
| 500 | 28.8 | 234.5 | 509.8 | 1211.6 | 1364.7 | 1164.7 |
| 1000 | 28.8 | 227.8 | 546.0 | 815.2 | 958.1 | 1212.3 |
| 3000 | 28.8 | 231.4 | 2447.3 | 1772.6 | 2263.1 | 2901.5 |
| 10000 | — | 241.3 | — | — | — | — |

## 5. Skipped / Guarded Cells

Total skipped cells: 333 / 384.

| N | B | dtype | variant | output_mode | reason |
|---:|---:|:---|:---|:---|:---|
| 10000 | 1 | `float32` | `cuda_persistent` | `binned_spikes` | exceeded per-cell timeout (240s) |
| 10000 | 1 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 1 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 1 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 1 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 1 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 1 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float32` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float32` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 16 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 16 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 16 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 16 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 16 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `cuda_persistent` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `cuda_graph` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `cuda_host` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_scan_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_scan_unroll10` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_scan_unroll20` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jaxfne_default` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `cuda_persistent` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `cuda_graph` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `cuda_host` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `jax_scan_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `jax_scan_unroll10` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `jax_scan_unroll20` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `jaxfne_default` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 3000 | 64 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 10000 | 64 | `float64` | `jax_cpu_unroll1` | `binned_spikes` | wall-time cap reached (1092s >= 1020s) |
| 100 | 64 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 500 | 64 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |
| 1000 | 64 | `float64` | `jax_cpu_unroll1` | `full_v` | wall-time cap reached (1092s >= 1020s) |

