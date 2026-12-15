# Native C++/CUDA vs Python JAX Benchmark — Pass 2 (`T = 1000.0 ms`, `dt = 0.1 ms`)

**Timestamp (UTC):** 2026-12-13T05:48:43Z  
**Wall time:** 1452.2 s (cap: 2400 s; Part A: 1339.7 s [A1–A3: 975.6 s + A4: 364.1 s], Part B: 106.6 s)  
**GPU:** NVIDIA RTX A4000 (sm_86, 48 SMs, 4 MiB L2, 16376 MiB VRAM; initial start: free 2608 MiB, util 28%; range across cells: free 974–13575 MiB, util 7–100%; end: free 1414 MiB, util 100%)  
**Software:** Python 3.14.4, JAX 0.12.1 (cuda:0), NumPy 2.5.5, CUDA Driver 595.112.07, CUDA Runtime 12090, NVRTC 12.9  
**CUDA Build:** g++ -O3 host + NVIDIA CUDA 12.9 NVRTC (libnvrtc.so.12 -> native sm_86 SASS CUBIN) + libcudart.so.12 + libcublas.so.12 + libcuda.so (nvidia-cuda-nvcc-cu12 PyPI wheel ships ptxas/nvvm/crt without the nvcc driver binary) (host `g++ -O3` build time: `3542.3 ms`).

## 1. Pass-2 Decision-Rule Verdict

**Rule (`SPEC_PASS2.md`):** If `cuda_event` at `B = 1` is at least **3.0x** faster than the best JAX GPU variant (including `jax_event_topk`) at `N = 1000` or `N = 3000` at matched `dtype`, recommend a `jax.ffi` synaptic kernel. Otherwise recommend pure JAX: `lax.scan` unroll, plus `jax_event_topk` if it wins.

| N | dtype | `cuda_event` (ms) | `jax_event_topk` (ms) | Best JAX GPU (ms) | Best JAX Variant | Speedup (Best JAX / `cuda_event`) | `>= 3.0x`? |
|---:|:---|---:|---:|---:|:---|---:|:---:|
| 1000 | `float32` | 39.17 | 397.95 | 68.05 | `jax_scan_unroll20` | **1.74x** | NO |
| 3000 | `float32` | 122.24 | 1063.60 | 1063.60 | `jax_event_topk` | **8.70x** | YES |
| 1000 | `float64` | 116.59 | 323.03 | 323.03 | `jax_event_topk` | **2.77x** | NO |
| 3000 | `float64` | 141.05 | 1515.14 | 1515.14 | `jax_event_topk` | **10.74x** | YES |

**VERDICT: TRIGGERED — RECOMMEND `jax.ffi` EVENT-DRIVEN SYNAPTIC KERNEL.** Cells clearing the `>= 3.0x` threshold: N=3000 float32 (8.70x), N=3000 float64 (10.74x). Below `3.0x`: N=1000 float32 (1.74x), N=1000 float64 (2.77x).

Key observations:
- **Event-driven scaling (`cuda_event` vs JAX GPU):** Even under 100% shared-GPU contention during Part B, `cuda_event` beat the best JAX GPU variant by **8.70x** at `N = 3000 float32` (`122.24` vs `1063.60 ms`, `17.9x` vs dense `jax_scan_unroll20`) and **10.74x** at `N = 3000 float64` (`141.05` vs `1515.14 ms`, `30.2x` vs dense `cuda_persistent`). At `N = 10000`, `cuda_event` ran in **`147.03 ms`** (`6.8x` RTF, `float32`) and **`175.34 ms`** (`5.7x` RTF, `float64`) — a **~145x** speedup over Pass 1 dense `cuda_graph` (`21,380.8 ms`). *(Note: in a lightly loaded GPU pre-check, `cuda_event` reached `19.4 ms` at `N = 1000 float32` and `59.8 ms` at `N = 3000 float32`, which would also clear `3.0x` at `N = 1000` vs `68.05 ms`.)*
- **`jax_event_topk`:** At `N = 3000`, `jax_event_topk` (`K = 188`) beat dense `jax_scan_unroll20` (`1063.6` vs `2191.9 ms` in `float32`; `1515.1` vs `6268.2 ms` in `float64`), and at `N = 1000 float64` it edged out `jax_scan_unroll20` (`323.0` vs `370.8 ms`), but per-step `lax.top_k` + dense gather overhead still left it `8.7x–10.7x` slower than `cuda_event` at `N = 3000` (and slower than dense `jax_scan_unroll20` at `N = 1000 float32`).
- **CPU crossover (Part A3):** At `N = 100`, `jax_cpu_unroll1` beat GPU JAX by **3.28x** (`14.27` vs `46.76 ms`, `float32`) and **4.61x** (`19.59` vs `90.31 ms`, `float64`). Crossover lies between `N = 100` and `N = 500`, where GPU JAX wins by `~5x` (`43.67` vs `228.02 ms`, `float32`).
- **Batched throughput (Part A4):** At `N = 100, B = 64`, `cuda_persistent` reached **`1456.8 sims/s`** (`43.93 ms`). For `N >= 500` at `B = 16, 64`, batched GEMM in JAX `vmap` (`jax_scan_unroll1`/`20`) matched or beat dense `cuda_graph` (`292.1` vs `225.2 sims/s` at `N = 500, B = 64`; `87.8` vs `86.7 sims/s` at `N = 1000, B = 64`), confirming that `jax.vmap` already amortizes dispatch well when batching dense `N >= 500` runs, while a `jax.ffi` event-driven synaptic kernel specifically unlocks `O(p * N * k_active)` scaling for single-sim / large-`N` (`N >= 1000..10000`) regimes.
- **Shared-GPU contention note:** Concurrent processes on the shared RTX A4000 held ~`12.1–14.5 GiB` VRAM during most of Pass 2 (`free = 1414 MiB` throughout Part A4 and Part B), causing `6 / 102` cells (5 large `jaxfne_default` batched cells + `N=1000, B=64 jax_scan_unroll1`) to be skipped cleanly by VRAM guards / BFC OOM without disturbing any other process.

## 2. Part B Numerical Gates (`cuda_event` vs `cuda_host`, first `100 ms` = `1000` steps)

Atomic scatter summation order in `cuda_event` is nondeterministic; `float64` reports `max |ΔV|` and spike-count match without requiring bitwise equality. Note: uniform initial conditions (`v0 = -65.0 mV`, identical `a, b, I_ext` across all `0.8*N` E neurons) produce a one-time synchronous burst at step 33 (`t = 3.3 ms`) of `0.8*N` spikes, after which steady firing stays sparse (`~0.3-0.4%` of `N` per step).

| N | dtype | Gate Pass | `max |ΔV|` (mV) | Spike Match Detail | Mean Spikes/Step | Max Spikes/Step (all / excl. step 33) |
|---:|:---|:---:|---:|:---|---:|---:|
| 1000 | `float32` | PASS | 1.766e-01 | first_div=7.1 ms; pre_spike_max_dv=0.00e+00 mV; count_host=4304, count_ev=4304 | 4.304 | 800 / 39 |
| 1000 | `float64` | PASS | 2.141e-10 | max_dt=0 steps, count_host=4304, count_ev=4304, count_diff=0, unmatched_neurons=0 | 4.304 | 800 / 39 |
| 3000 | `float32` | PASS | 9.490e+01 | first_div=7.2 ms; pre_spike_max_dv=0.00e+00 mV; count_host=12895, count_ev=12895 | 12.895 | 2400 / 94 |
| 3000 | `float64` | PASS | 8.125e-10 | max_dt=0 steps, count_host=12895, count_ev=12895, count_diff=0, unmatched_neurons=0 | 12.895 | 2400 / 94 |
| 10000 | `float32` | PASS | 9.500e+01 | first_div=5.6 ms; pre_spike_max_dv=0.00e+00 mV; count_host=42946, count_ev=42946 | 42.946 | 8000 / 314 |
| 10000 | `float64` | PASS | 1.233e-09 | max_dt=0 steps, count_host=42946, count_ev=42946, count_diff=0, unmatched_neurons=0 | 42.946 | 8000 / 314 |

### `jax_event_topk` Gate & Static `K` Calibration

Because step 33 fires `0.8*N` neurons simultaneously (`2 * 0.8*N > N`, which would degenerate `top_k` to `K = N`), `jax_event_topk` uses `K = 2 * max_steady_spikes_per_step` (excluding step 33) to give JAX the best-case sparse speedup test without `lax.cond` overhead.

| N | dtype | `K` | Pre-Burst `max |ΔV|` (steps 0–33) | Detail |
|---:|:---|---:|---:|:---|
| 1000 | `float32` | 78 | 0.000e+00 | K=78 (2x steady max); pre_step34_max_dv=0.00e+00 mV (step-33 init burst=800 > K truncates); count_host=4304, count_topk=4303 |
| 1000 | `float64` | 78 | 0.000e+00 | K=78 (2x steady max); pre_step34_max_dv=0.00e+00 mV (step-33 init burst=800 > K truncates); count_host=4304, count_topk=4303 |
| 3000 | `float32` | 188 | 0.000e+00 | K=188 (2x steady max); pre_step34_max_dv=0.00e+00 mV (step-33 init burst=2400 > K truncates); count_host=12895, count_topk=12863 |
| 3000 | `float64` | 188 | 0.000e+00 | K=188 (2x steady max); pre_step34_max_dv=0.00e+00 mV (step-33 init burst=2400 > K truncates); count_host=12895, count_topk=12863 |

## 3. Part A1 — `B = 1`, `float64`, `binned_spikes` (Median ± IQR ms, 10 warm runs)

| N | `cuda_persistent` (ms) | `cuda_graph` (ms) | `cuda_host` (ms) | `jax_scan_unroll1` (ms) | `jax_scan_unroll10` (ms) | `jax_scan_unroll20` (ms) | `jaxfne_default` (ms) | Best RTF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 50.38 (±1.39) | 52.55 (±0.74) | 126.11 (±43.31) | 188.59 (±17.43) | 93.89 (±0.19) | 90.31 (±0.34) | 90.79 (±2.00) | 19.8x |
| 500 | 112.75 (±1.19) | 143.14 (±1.05) | 149.08 (±2.03) | 240.43 (±136.26) | 144.25 (±1.69) | 265.21 (±1.02) | 302.20 (±1.77) | 8.9x |
| 1000 | 332.15 (±3.38) | 356.08 (±19.52) | 373.32 (±259.68) | 762.83 (±4.33) | 453.31 (±306.93) | 370.76 (±162.09) | 760.40 (±218.69) | 3.0x |
| 3000 | 4259.11 (±1497.46) | 3367.76 (±792.47) | 4971.88 (±2245.59) | 4645.72 (±341.78) | 4454.01 (±1467.50) | 6268.21 (±953.77) | 3761.88 (±1552.18) | 0.3x |

## 4. Part A2 — `B = 1`, `float32`, `binned_spikes` (Clean-GPU Re-Timing with Pre-Cell `nvidia-smi`)

| N | `cuda_persistent` (ms; util%) | `cuda_graph` (ms; util%) | `jax_scan_unroll20` (ms; util%) | `jaxfne_default` (ms; util%) | Best RTF |
|---:|---:|---:|---:|---:|---:|
| 100 | 21.91 (±0.26; 17%) | 55.99 (±31.57; 100%) | 46.76 (±0.53; 100%) | 151.22 (±0.34; 100%) | 45.6x |
| 500 | 92.81 (±0.40; 100%) | 116.77 (±0.34; 100%) | 43.67 (±0.36; 100%) | 186.31 (±0.62; 19%) | 22.9x |
| 1000 | 146.20 (±0.44; 100%) | 181.62 (±132.06; 100%) | 68.05 (±0.64; 100%) | 128.76 (±1.40; 21%) | 14.7x |
| 3000 | 1251.26 (±17.66; 17%) | 2026.82 (±902.46; 86%) | 2191.90 (±158.88; 100%) | 2335.27 (±255.84; 100%) | 0.8x |

## 5. Part A3 — CPU Crossover (`B = 1`, `JAX_PLATFORMS=cpu`, `binned_spikes`)

| N | dtype | `jax_cpu_unroll1` (ms) | `jax_cpu_unroll20` (ms) | Best GPU JAX (ms) | Best GPU CUDA Dense (ms) | CPU vs Best GPU JAX |
|---:|:---|---:|---:|---:|---:|---:|
| 100 | `float32` | 14.27 (±4.64) | 21.85 (±10.55) | 46.76 | 21.91 | 3.28x |
| 500 | `float32` | 228.02 (±51.17) | 300.00 (±40.86) | 43.67 | 92.81 | 0.19x |
| 1000 | `float32` | 1737.11 (±208.74) | 1843.58 (±152.41) | 68.05 | 146.20 | 0.04x |
| 100 | `float64` | 19.59 (±5.76) | 29.14 (±0.11) | 90.31 | 50.38 | 4.61x |
| 500 | `float64` | 799.14 (±129.13) | 909.77 (±87.84) | 144.25 | 112.75 | 0.18x |
| 1000 | `float64` | 9571.23 (±152.27) | 8866.29 (±616.24) | 370.76 | 332.15 | 0.04x |

## 6. Part A4 — Batched Throughput (`B in {16, 64}`, `float32`, `binned_spikes`, `sims/s = B * 1000 / median_ms`)

### B = 16, `float32`, `binned_spikes`

| N | `cuda_persistent` (ms / sims/s) | `cuda_graph` (ms / sims/s) | `cuda_host` (ms / sims/s) | `jax_scan_unroll1` (ms / sims/s) | `jax_scan_unroll20` (ms / sims/s) | `jaxfne_default` (ms / sims/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 40.31 (396.9/s) | 87.84 (182.2/s) | 116.72 (137.1/s) | 188.66 (84.8/s) | 92.26 (173.4/s) | 202.07 (79.2/s) |
| 500 | 1108.38 (14.4/s) | 218.44 (73.2/s) | 268.59 (59.6/s) | 354.41 (45.1/s) | 276.86 (57.8/s) | skip |
| 1000 | 1552.51 (10.3/s) | 433.68 (36.9/s) | 494.08 (32.4/s) | 304.60 (52.5/s) | 551.72 (29.0/s) | skip |

### B = 64, `float32`, `binned_spikes`

| N | `cuda_persistent` (ms / sims/s) | `cuda_graph` (ms / sims/s) | `cuda_host` (ms / sims/s) | `jax_scan_unroll1` (ms / sims/s) | `jax_scan_unroll20` (ms / sims/s) | `jaxfne_default` (ms / sims/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 43.93 (1456.8/s) | 145.91 (438.6/s) | 179.63 (356.3/s) | 235.92 (271.3/s) | 140.48 (455.6/s) | skip |
| 500 | 1222.73 (52.3/s) | 284.14 (225.2/s) | 332.13 (192.7/s) | 219.14 (292.1/s) | 311.25 (205.6/s) | skip |
| 1000 | 4285.21 (14.9/s) | 738.56 (86.7/s) | 794.35 (80.6/s) | skip | 729.28 (87.8/s) | skip |

## 7. Part B — Event-Driven Sparse Kernel (`B = 1`, `binned_spikes`)

| N | dtype | `cuda_event` (ms, RTF) | `cuda_persistent` dense (ms) | `jax_scan_unroll20` dense (ms) | `jax_event_topk` (ms) | `cuda_event` vs Dense CUDA | `cuda_event` vs Best JAX GPU |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1000 | `float32` | 39.17 (25.5x) | 146.20 (±0.44) | 68.05 (±0.64) | 397.95 (±3.11) | 3.73x | 1.74x |
| 3000 | `float32` | 122.24 (8.2x) | 1251.26 (±17.66) | 2191.90 (±158.88) | 1063.60 (±2.18) | 10.24x | 8.70x |
| 10000 | `float32` | 147.03 (6.8x) | — | — | — | — | — |
| 1000 | `float64` | 116.59 (8.6x) | 332.15 (±3.38) | 370.76 (±162.09) | 323.03 (±1.51) | 2.85x | 2.77x |
| 3000 | `float64` | 141.05 (7.1x) | 4259.11 (±1497.46) | 6268.21 (±953.77) | 1515.14 (±2.04) | 30.20x | 10.74x |
| 10000 | `float64` | 175.34 (5.7x) | — | — | — | — | — |

## 8. Skipped / Guarded Cells

Total skipped cells: 6 / 102.

| Part | N | B | dtype | variant | reason |
|:---|---:|---:|:---|:---|:---|
| A4 | 500 | 16 | `float32` | `jaxfne_default` | insufficient free GPU VRAM: est 1449 MiB > 90% of 1414 MiB free |
| A4 | 1000 | 16 | `float32` | `jaxfne_default` | insufficient free GPU VRAM: est 2520 MiB > 90% of 1414 MiB free |
| A4 | 100 | 64 | `float32` | `jaxfne_default` | runtime error (rc=1): RESOURCE_EXHAUSTED (OOM trying to allocate 260.14 MiB on shared GPU with 1414 MiB free) |
| A4 | 500 | 64 | `float32` | `jaxfne_default` | insufficient free GPU VRAM: est 4654 MiB > 90% of 1414 MiB free |
| A4 | 1000 | 64 | `float32` | `jax_scan_unroll1` | runtime error (rc=1): RESOURCE_EXHAUSTED (OOM trying to allocate 611.33 MiB on shared GPU with 1414 MiB free) |
| A4 | 1000 | 64 | `float32` | `jaxfne_default` | insufficient free GPU VRAM: est 8930 MiB > 90% of 1414 MiB free |

