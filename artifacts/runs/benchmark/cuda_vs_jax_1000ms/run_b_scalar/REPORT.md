# Benchmark Report: Native C++/CUDA vs Python JAX (`T = 1000.0 ms`, `dt = 0.1 ms`)

## 1. Environment & GPU Contention

- **GPU:** `NVIDIA RTX A4000` (driver `595.112.07`, total `16376 MiB`)
- **VRAM before:** `2399 / 16376 MiB` (`13575 MiB` free, util `0%`)
- **VRAM after:** `2218 / 16376 MiB` (`13756 MiB` free, util `100%`)
- **Software:** Python `3.14.4`, JAX `0.12.1`, NumPy `2.5.5`, `g++` `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`, NVRTC `12.9.86` (native C++ host + NVRTC `sm_86` CUBIN; `jax_default_matmul_precision='highest'`).

## 2. Numerical Equivalence Gate (`B = 1`, `100 ms` = `1000` steps)

| N | dtype | `gate_pass` | `max |ΔV|` (mV) | `spike_delta` | First `float32` div (ms) |
|---:|:---|:---:|---:|---:|---:|
| 100 | `float64` | PASS | `0.000e+00` | 0 | - |
| 100 | `float32` | PASS | `3.289e-01` | 0 | 4.7 |
| 500 | `float64` | PASS | `2.879e-10` | 0 | - |
| 500 | `float32` | PASS | `1.030e+00` | 0 | 4.7 |
| 1000 | `float64` | PASS | `1.318e-10` | 0 | - |
| 1000 | `float32` | PASS | `9.498e+01` | 8 | 4.7 |
| 3000 | `float64` | PASS | `9.634e-10` | 0 | - |
| 3000 | `float32` | PASS | `9.499e+01` | 18 | 4.5 |
| 10000 | `float64` | FAIL | `1.962e-09` | 0 | - |
| 10000 | `float32` | PASS | `9.500e+01` | 92 | 4.4 |

## 3. `B = 1` Latency (`binned_spikes`, median ms / RTF)

| dtype | N | `jaxfne_default` (ms) | Best JAX GPU (ms) | `cuda_host_loop` (ms) | `cuda_graph` (ms) | `cuda_persistent` (ms) | Speedup (Best JAX / `cuda_persistent`) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `float32` | 100 | 76.64 | 27.73 (u20) | 38.95 | 33.45 | 31.06 | **0.89x** |
| `float32` | 500 | 162.43 | 108.52 (u20) | 132.53 | 127.54 | 147.42 | **0.74x** |
| `float32` | 1000 | 112.14 | 118.80 (u10) | 302.17 | 295.01 | 362.89 | **0.33x** |
| `float32` | 3000 | 1049.45 | 945.18 (u20) | 1565.46 | 1561.66 | 2115.12 | **0.45x** |
| `float32` | 10000 | 20709.20 | 16158.02 (u10) | 21824.02 | 21987.92 | 23536.84 | **0.69x** |
| `float64` | 100 | 75.38 | 40.25 (u20) | 107.68 | 101.71 | 94.75 | **0.42x** |
| `float64` | 500 | 135.24 | 103.86 (u20) | 842.70 | 836.52 | 437.18 | **0.24x** |
| `float64` | 1000 | 342.89 | 306.66 (u20) | 1675.58 | 1670.69 | 1426.99 | **0.21x** |
| `float64` | 3000 | - | - | - | - | - | - |
| `float64` | 10000 | - | - | - | - | - | - |

## 4. `B = 1` `full_v` (`N <= 1000`, median ms)

| dtype | N | Best JAX GPU (ms) | `cuda_host_loop` (ms) | `cuda_graph` (ms) | `cuda_persistent` (ms) |
|:---|---:|---:|---:|---:|---:|
| `float32` | 100 | 31.01 (u10) | 38.99 | 33.15 | 29.85 |
| `float32` | 500 | 53.28 (u20) | 132.00 | 125.74 | 146.04 |
| `float32` | 1000 | 104.14 (u1) | 302.54 | 295.47 | 358.51 |
| `float64` | 100 | 37.98 (u20) | 106.88 | 100.83 | 93.01 |
| `float64` | 500 | 103.08 (u20) | 841.46 | 835.36 | 435.50 |
| `float64` | 1000 | 307.83 (u20) | 1679.78 | skip (wall_time_cap) | skip (wall_time_cap) |

## 5. Batched Throughput (`B = 16, 64`, `binned_spikes`, median ms)

| B | dtype | N | Best JAX GPU (ms) | `cuda_host_loop` (ms) | `cuda_graph` (ms) |
|---:|:---|---:|---:|---:|---:|
| 16 | `float32` | 100 | - | - | - |
| 16 | `float32` | 500 | - | - | - |
| 16 | `float32` | 1000 | - | - | - |
| 16 | `float32` | 3000 | - | - | - |
| 16 | `float32` | 10000 | - | - | - |
| 16 | `float64` | 100 | - | - | - |
| 16 | `float64` | 500 | - | - | - |
| 16 | `float64` | 1000 | - | - | - |
| 16 | `float64` | 3000 | - | - | - |
| 16 | `float64` | 10000 | - | - | - |
| 64 | `float32` | 100 | - | - | - |
| 64 | `float32` | 500 | - | - | - |
| 64 | `float32` | 1000 | - | - | - |
| 64 | `float32` | 3000 | - | - | - |
| 64 | `float32` | 10000 | - | - | - |
| 64 | `float64` | 100 | - | - | - |
| 64 | `float64` | 500 | - | - | - |
| 64 | `float64` | 1000 | - | - | - |
| 64 | `float64` | 3000 | - | - | - |
| 64 | `float64` | 10000 | - | - | - |

## 6. Decision-Rule Verdict (`SPEC.md` §1)

- **Verdict:** **NO — `< 3x` across `N <= 3000`** (`0/7` cells for `N <= 3000` achieved `>= 3.0x`; range `0.21x` to `0.89x`).
- **Note:** `jaxfne_default` uses `jaxfne.construct` / `jaxfne.simulate` presets and is reported as wrapper-overhead timing (not trajectory-matched).
