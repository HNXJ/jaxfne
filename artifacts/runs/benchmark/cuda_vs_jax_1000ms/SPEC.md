# Benchmark Spec: Native C++/CUDA vs Python JAX (`T = 1000.0 ms`, `dt = 0.1 ms`)

## 1. Goal and Decision Rule

Compare native C++/CUDA vs Python JAX on `10,000` sequential timesteps (`T = 1000.0 ms`, `dt = 0.1 ms`) to separate single-simulation latency (`B = 1`) from batched throughput (`B = 16, 64`), and `jaxfne` wrapper overhead from raw XLA `lax.scan` overhead.

**Decision rule:** If persistent single-kernel CUDA at `B = 1` is at least `3x` faster than the best JAX GPU variant for `N <= 3000` at matched precision, the recommended architectural follow-up is wrapping that persistent CUDA kernel through `jax.ffi` so `jaxfne` keeps Python/JAX ergonomics for `vmap` and outer-loop optimization.

## 2. Benchmark Grid & Execution Order

- **Circuit size (`N`):** `100, 500, 1000, 3000, 10000`
- **Batch size (`B`):** `1, 16, 64`
- **Precision (`dtype`):** `float32`, `float64`
- **JAX variants:** `jaxfne.construct` / `jaxfne.simulate` (default), stripped `jax.lax.scan` (`unroll=1`, `unroll=10`, `unroll=20`), and JAX CPU (`unroll=1`).
- **Native CUDA variants:** standard host loop (baseline), CUDA Graph capture, persistent single-kernel / cooperative-groups loop (only where neuron state fits on-chip; otherwise record `"skipped_reason": "does not fit on-chip"`).

**Quick-pass priority order & caps:**
1. `B = 1`, `float32` across all `N`
2. `B = 1`, `float64` across all `N`
3. `B = 16, 64` (`float32`, then `float64`)
- Hard wall-time cap: **45 minutes**.
- Before running any cell, estimate GPU memory; if it exceeds free GPU memory at start, skip and record `skipped_reason`.

## 3. Matched Deterministic Model

- **Populations:** Izhikevich E/I circuit with `Ne = 0.8 * N` (RS, matching `IZHIKEVICH_CELL_TYPE_DEFAULTS["E"]` in `jaxfne/emitters.py:131`: `a=0.02, b=0.20, c=-65.0, d=8.0`) and `Ni = 0.2 * N` (FS, matching `IZHIKEVICH_CELL_TYPE_DEFAULTS["PV"]` in `jaxfne/emitters.py:132`: `a=0.10, b=0.20, c=-65.0, d=2.0`), using the standard voltage equation `0.04*v^2 + 5*v + 140` (`jaxfne/emitters.py:150-151`).
- **Integration:** Forward Euler at `dt = 0.1 ms` (`10,000` steps):
  - `v' = 0.04*v^2 + 5*v + 140 - u + I_ext + I_syn`
  - `u' = a * (b * v - u)`
  - Spike condition: `v >= 30.0` mV, then reset `v <- c`, `u <- u + d`.
  - Initial state: `v0 = -65.0` mV, `u0 = b * v0`.
- **Connectivity (`W`):** Bernoulli `p = 0.1` with `numpy` seed `0`; E weights `+0.5 / sqrt(p * N)`, I weights `-1.0 / sqrt(p * N)`, stored dense `(N, N)`.
- **Synaptic current & external drive:** Instantaneous `I_syn(t) = W @ spikes(t - 1)`. Constant DC drive with zero noise: `I_ext = 10.0` (E), `4.0` (I) in pA-equivalent units.
- **Parameter heterogeneity (Izhikevich 2003, seed `0`):** `r ~ U[0, 1]`; for RS: `c = -65 + 15*r^2`, `d = 8 - 6*r^2`; for FS: `a = 0.02 + 0.08*r`, `b = 0.25 - 0.05*r`. *(Note: this follows Izhikevich 2003 and differs from `jaxfne`'s homogeneous presets.)*
- **Shared inputs:** `make_inputs.py` generates `W`, `(a, b, c, d)`, and `I_ext` once per `N` into `inputs_N{N}_seed0.npz`; both `bench_jax.py` and `bench_cuda.cu` load identical arrays.
- **`jaxfne` default variant:** Uses the nearest `jaxfne.construct` / `jaxfne.simulate` Izhikevich construction; report it as wrapper-overhead timing (`"not trajectory-matched unless the gate passes"`).

## 4. Output Modes (Report Separately)

1. **`binned_spikes` (default):** Spike counts in `1 ms` bins (`1000` bins × `N` or total), isolating integration speed.
2. **`full_v` (`N <= 1000` only):** Full `(10000, N)` voltage trace at `10 kHz`, testing HBM write bandwidth.

## 5. Timing Protocol

- Log `jit` compilation time and `nvcc -O3` build time separately from steady-state execution.
- Steady-state timing: **10 warm runs**, reporting **median** and **IQR** wall time (`ms`), using `jax.block_until_ready()` in JAX and `cudaEventRecord` / `cudaEventSynchronize` in CUDA.
- Report real-time factor: `rtf = 1000.0 / median_ms`.

## 6. Numerical Equivalence Gate

Before recording timing ratios, for each `(N, dtype)` at `B = 1`, compare stripped `lax.scan(unroll=1)` (GPU) vs CUDA host loop:
- **`float64`:** `max |ΔV| <= 1e-9 mV` over the first `100 ms`, and spike-time sets equal or within `±1` step.
- **`float32`:** Report first divergence time (`ms`) rather than failing, due to chaotic spike-reset sensitivity.

## 7. Environment & Isolation

- Run on `vlix` GPU (`NVIDIA RTX A4000`).
- Create a scratch venv under `/tmp/_temp_cudabench` with `jax[cuda12]` (Python 3.15 if wheels exist, else 3.14); verify `jax.devices()` shows `CudaDevice`.
- Install `nvcc` via `pip install nvidia-cuda-nvcc-cu12` into `/tmp/_temp_cudabench` (if unavailable/unbuildable, mark CUDA variants `BLOCKED` and still deliver JAX results).
- **Never** modify shared `~/.venvs/*` or `/mnt/e/repos/jaxfne`. Work in a fresh clone of `_temp_cuda_vs_jax_1000ms`.
- Log `nvidia-smi` memory and utilization before and after (GPU is shared).

## 8. Deliverables & JSON Schema

Place in `artifacts/benchmarks/cuda_vs_jax_1000ms/`:
- `SPEC.md` (this file)
- `make_inputs.py`
- `bench_jax.py`
- `bench_cuda.cu`
- `run_bench.py` (runs gate, logs hardware/driver/JAX/CUDA versions, writes `results.json` and `REPORT.md`)
- `results.json` — list of records with fields:
  `n`, `b`, `dtype`, `variant`, `output_mode`, `compile_ms`, `median_ms`, `iqr_ms`, `rtf`, `gate_pass`, `max_dv`, `spike_delta`, `skipped_reason`
- `REPORT.md` — compact comparison table + decision-rule verdict.

## 9. Return Path

Commit outputs to `_temp_cuda_vs_jax_1000ms`, push to `origin`, and reply on `jchat` with the commit SHA and headline table. Do not merge to `dev`.
