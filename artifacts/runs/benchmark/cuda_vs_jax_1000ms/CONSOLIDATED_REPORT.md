# Consolidated Benchmark Report: Custom C++/CUDA vs Pure JAX (`T = 1000.0 ms`, `dt = 0.1 ms`)

**Date:** 2026-12-13  
**Hardware:** `NVIDIA RTX A4000` (`sm_86`, 48 SMs, 4 MiB L2, `16,376 MiB` VRAM, driver `595.112.07`)  
**Software:** Python `3.14.4`, JAX `0.12.1`, NumPy `2.5.5`, `g++` `15.2.0`, CUDA `12.9` NVRTC (`libnvrtc.so.12`, `libcublas.so.12`, `libcuda.so`)  
**Preserved Artifacts:**
- Spec: [`SPEC.md`](SPEC.md) (`0898b1b8`)
- Run A (cuBLAS + vectorized persistent): [`run_a_cublas/`](run_a_cublas/REPORT.md) (`18af56c6` on `origin/_temp_cuda_vs_jax_1000ms`)
- Run B (scalar CUDA + `skipzero` + `float64`/CPU): [`run_b_scalar/`](run_b_scalar/REPORT.md) (`87685dea` on `origin/_temp_cuda_vs_jax_1000ms_agy`)
- Follow-up diagnostics & cuBLAS re-check: [`batched_and_diagnostics.json`](batched_and_diagnostics.json)

---

## 1. Executive Decision

**Retain pure JAX for `v0.5.15`. Do NOT introduce a custom C++/CUDA or `jax.ffi` backend.**

Across both independent benchmark implementations (`run_a_cublas` and `run_b_scalar`), `cuda_persistent` at `B = 1` never reached the `SPEC.md` `>= 3.0x` threshold over the best JAX GPU variant for `N <= 3000`:
- **Run A (`float32`, `binned_spikes`, `N <= 3000`):** `0.43x–1.16x` (`full_v` `N <= 1000`: `0.93x–1.71x`).
- **Run B (`float32`, `binned_spikes`, `N <= 3000`):** `0.33x–0.89x`; **`float64` (`N <= 1000`):** `0.21x–0.42x`.

Prioritizing completion of the Jason-aligned `v0.5.15` release is strictly higher value than further C++/CUDA backend work.

---

## 2. Provenance & Implementation Differences

Two independent sessions executed `SPEC.md` concurrently on `vlix` without modifying `jaxfne/` core code:

| Dimension | Run A (`run_a_cublas`, `18af56c6`) | Run B (`run_b_scalar`, `87685dea`) |
|---|---|---|
| **CUDA `host` / `graph` GEMV/GEMM** | `cublasSgemv`/`cublasDgemv`/`cublasGemmEx` with `CUBLAS_PEDANTIC_MATH` | Custom scalar thread-per-neuron loop (`W_T[j*N + i]`) |
| **CUDA `persistent` kernel** | Warp-cooperative SMEM state + `float4`/`double2` 128-bit coalesced row dot products | Single-block SMEM (`N <= 100`) / cooperative L2 (`N >= 500`) + `skipzero` variant |
| **NVRTC `--fmad` flag** | `--fmad=false` for **both** `float32` and `float64` | `--fmad=false` for `float64` only; default `--fmad=true` for `float32` |
| **Voltage polynomial** | Horner: `(0.04 * v + 5.0) * v + 140.0` | Expanded: `0.04 * v * v + 5.0 * v + 140.0` |
| **Input RNG draw order** | `W` drawn before `(r_e, r_i)` (`N` rounded via `round(0.8*N)`) | `(r_e, r_i)` drawn before `W` (`Ne = int(0.8*N)`) |
| **`jax_scan` `binned_spikes` structure** | Nested `1000 x 10` (`u1, u10`) and `500 x 20` (`u20`) | Nested `1000 x 10` (`u1, u10`) and `500 x 20` (`u20`) |
| **Coverage completed** | `10/10` gates + `B=1 float32` (`N=100..3000` + `N=10000` host/graph); `float64` & `B=16,64` capped at `1092 s` | `10/10` gates + `B=1 float32` (`N=100..10000`) + `B=1 float64` (`N=100..1000`) + `jax_scan_cpu_u1`; `B=16,64` capped at `42.1 min` |

---

## 3. Corrected `N = 1,000` Fastest-JAX Selection & Scan Diagnostics

In `run_b_scalar/REPORT.md` (`B = 1, float32, N = 1,000`), the summary table selected `jax_scan_gpu_u10` (`118.80 ms`) as "Best JAX GPU", even though `jaxfne_default` (`112.14 ms`, non-trajectory-matched) and `full_v` `jax_scan_gpu_u1` (`104.14 ms`) were faster in the same run.

Corrected `B = 1, float32, N = 1,000` rankings:
- **Run B (`run_b_scalar`):**
  - Fastest **trajectory-matched `binned_spikes` JAX GPU:** `jax_scan_gpu_u10` (`118.80 ms`)
  - Fastest **trajectory-matched overall JAX GPU:** `jax_scan_gpu_u1` in `full_v` (`104.14 ms`)
  - Fastest **overall JAX GPU (non-trajectory-matched):** `jaxfne_default` (`112.14 ms`, `record_sources=False, record_fields=False`)
- **Run A (`run_a_cublas`):** `jax_scan_unroll20` (`122.34 ms` `binned_spikes`, `126.54 ms` `full_v`) vs `jaxfne_default` (`215.51 ms` with `record_sources=True, record_fields=False`).
- **Flat vs nested `lax.scan` diagnostic (`batched_and_diagnostics.json`, `B=1, float32, N=1000`):**
  - Flat `10,000`-step `lax.scan` binned after scan: `u1 = 254.08 ms` (`compile = 488.8 ms`), `u10 = 282.77 ms` (`compile = 701.4 ms`), `u20 = 419.52 ms` (`compile = 982.4 ms`), all `136.0 MiB` peak VRAM.
  - Nested `1000 x 10` `binned_spikes` (`118.80–122.34 ms`) is `~2.1x` faster than flat `10,000`-step binning because it avoids materializing `(10000, 1000)` spike history in HBM.

---

## 4. Numerical Discrepancies (Strict Criteria Preserved)

No acceptance threshold is relaxed retrospectively:

1. **Strict `float64` `N = 10,000` failure preserved (`run_b_scalar`):**
   - `run_b_scalar` recorded **`FAIL`** at `N = 10,000, float64` (`max |ΔV| = 1.962e-09 mV > 1e-9 mV`, `spike_delta = 0`), while `N <= 3,000` passed (`0.000e+00` to `9.634e-10 mV`, `spike_delta = 0`).
   - `run_a_cublas` recorded **`PASS`** at `N = 10,000, float64` (`5.555e-10 mV`, `spike_delta = 0`).
   - **Root-cause trace (`batched_and_diagnostics.json`):** In `run_b_scalar`, `max |ΔV|` before the first spike (`3.4 ms`) is **`0.0 mV`**, and first crosses `1e-9 mV` at **`89.2 ms`** with zero spike mismatches (`spike_delta = 0`). The `1.962e-09 mV` drift comes from sequential `j = 0..9999` synaptic accumulation in `run_b_scalar` vs cuBLAS/XLA tree reduction.
2. **`float32` first-divergence investigation (`batched_and_diagnostics.json`):**
   - `run_b_scalar` (`--fmad=true` on `float32`) showed first nonzero `|ΔV|` at **step 2 (`0.2 ms`)**, `max |ΔV| = 3.643e-4 mV` before the first spike (`3.4 ms`), and first `|ΔV| > 1e-3 mV` at **`4.7 ms`** (`N=100, 1000`), reaching `94.98 mV` (`spike_delta = 8`) at `N=1000`.
   - `run_a_cublas` (`--fmad=false` on `float32` + `CUBLAS_PEDANTIC_MATH`) had **zero** divergence (`first_div = none`) for `N = 100..3000` and `7.2 ms` for `N = 10000`.
   - **Controlled `--fmad=false` ablation on `run_b_scalar` (`batched_and_diagnostics.json`):** Enabling `--fmad=false` on `float32` eliminated divergence completely at `N = 100` (**`max_dv_100ms = 0.0`**, `spike_delta = 0`) and delayed `|ΔV| > 1e-3 mV` at `N = 1,000` from `4.7 ms` to `7.9 ms` (`spike_delta = 0`, `max_dv_100ms = 0.160 mV`).

---

## 5. Preserved Coverage & Batched Findings

- **Complete `B = 1` coverage:** `run_a_cublas` (`float32`, `N = 100..3000`), `run_b_scalar` (`float32` `N = 100..10000` + `float64` `N = 100..1000` + `jax_scan_cpu_u1`), and `batched_and_diagnostics.json` (`31` cuBLAS-vs-JAX `B = 1` records, confirming `jax_scan_unroll10`/`20` at `48.0–126.6 ms` for `N = 100..1000` and `2,235.9 ms` for `N = 3000` under shared-GPU load).
- **Incomplete `B = 16, 64` coverage:** Both `run_a_cublas` and `run_b_scalar` hit their wall-time caps before reaching `B = 16, 64`, and the follow-up `batched_and_diagnostics.json` pass hit its `330 s` cap at `B = 1, float64, N = 100` while shared GPU free VRAM was `392–1,102 MiB` (`100%` utilization from a concurrent job). Existing `JaxFNE` batched evidence remains `Model.tune(batch_candidates=True)` in [`docs/reference/api/core/runtime.md`](../../../../docs/reference/api/core/runtime.md) (`19.3–21.8x` GPU speedup at `N = 100`, tapering to `1.23–1.48x` at `N = 1000`).
- **Actionable pure-JAX optimization leads (post-`v0.5.15` todos):**
  1. `lax.scan` unrolling (`unroll=10..20`) cuts small/medium-`N` GPU latency `2–3x` (`122–135 ms -> 28–48 ms` at `N=100`; `161–178 ms -> 74–109 ms` at `N=500`), at higher XLA compile time (`~1.3–2.4 s` vs `~0.7 s`).
  2. Small-`N` CPU vs GPU crossover: `jax_scan_cpu_u1` (`9.26 ms` `float32`, `13.64 ms` `float64` at `N = 100`) beats every GPU variant at `N = 100`, while GPU wins decisively by `N >= 500`.
  3. Memory-aware binning / `record_v=False` avoids `(10000, B, N)` HBM writes.
