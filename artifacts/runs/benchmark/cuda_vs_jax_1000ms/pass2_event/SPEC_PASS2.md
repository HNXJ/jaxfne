# Benchmark Spec Pass 2: Clean-GPU Patch & Event-Driven Sparse Kernel

## Scope & Output Isolation

- Same Izhikevich E/I model, `T = 1000.0 ms`, `dt = 0.1 ms` (`10,000` steps), shared `inputs_N{N}_seed0.npz` (reuse existing files), `binned_spikes` default output mode, timing protocol (`10` warm runs, median + IQR `ms`, `rtf = 1000.0 / median_ms`), and JSON schema (`n, b, dtype, variant, output_mode, compile_ms, median_ms, iqr_ms, rtf, gate_pass, max_dv, spike_delta, skipped_reason`) as `SPEC.md`.
- Write new outputs to **`results_pass2.json`** and **`REPORT_PASS2.md`**. **Never** overwrite `results.json` or `REPORT.md`.
- Total wall-time cap: **40 minutes**; per-cell cap: **120 s**. Log `nvidia-smi` utilization and free VRAM at start, before each cell (Part A2), and at end; skip any cell if free VRAM is insufficient.

## Part A: Clean-GPU Patch (<=15 min; omit `N = 10000`)

- **A1 (`B = 1`, `float64`, `N in {100, 500, 1000, 3000}`):** Run all GPU variants (`cuda_persistent`, `cuda_graph`, `cuda_host`, `jax_scan_unroll1`, `jax_scan_unroll10`, `jax_scan_unroll20`, `jaxfne_default`). Cap `cuda_persistent` at `120 s` per cell.
- **A2 (`B = 1`, `float32`, `N in {100, 500, 1000, 3000}`):** Re-time `cuda_persistent`, `cuda_graph`, `jax_scan_unroll20`, and `jaxfne_default`, logging `nvidia-smi` GPU utilization immediately before each cell to separate contention from kernel speed.
- **A3 (CPU crossover, `B = 1`, `float32` & `float64`, `N in {100, 500, 1000}`):** Run `jax_cpu_unroll1` and `jax_cpu_unroll20` in a `JAX_PLATFORMS=cpu` subprocess.
- **A4 (Batched throughput, `B in {16, 64}`, `float32`, `N in {100, 500, 1000}`):** Run `jax_scan_unroll1`, `jax_scan_unroll20` (`jax.vmap`), and `jaxfne_default` (`simulate_batch`). Run CUDA batched variants only where `bench_cuda.cu` already supports `B > 1` (otherwise record `skipped_reason`). Report throughput as `sims_per_s = B * 1000.0 / median_ms`.

## Part B: Event-Driven Sparse Kernel (<=20 min)

1. **`cuda_event` (in `bench_cuda.cu`):**
   - Build CSC outgoing synapse lists per presynaptic neuron from the nonzeros of `W` (`p = 0.1`).
   - Each step: compact active spike indices into a spike list (warp-aggregated atomics), then accumulate `I_syn` by scattering each active neuron's outgoing list (`atomicAdd` or per-target gather). Use a persistent cooperative kernel with grid sync when it fits; otherwise a CUDA Graph of 2 kernels per step.
   - Run at `B = 1`, `float32` and `float64`, `N in {1000, 3000}` (and `N = 10000` only if remaining time > 5 min).
   - **Numerical gate:** Compare `cuda_event` vs `cuda_host`. Because atomic summation order is nondeterministic, in `float64` report `max |ΔV|` and spike-count match (`gate_pass` does not require bitwise equality). Record measured mean and max spikes/step per `N`.
2. **`jax_event_topk` (in `bench_jax.py`):**
   - Per step: `idx = jax.lax.top_k(spikes, K)[1]` with static `K = 2 * max_spikes_per_step` observed in the gate run, then `I_syn = W[:, idx] @ valid_mask` under `lax.scan(unroll=20)`. Tests whether JAX alone recovers the sparse win.
   - Run at `B = 1`, `float32` and `float64`, `N in {1000, 3000}`.

## Pass-2 Decision Rule

If `cuda_event` at `B = 1` is at least **3.0x** faster than the best JAX GPU variant (including `jax_event_topk`) at `N = 1000` or `N = 3000` at matched `dtype`, recommend a `jax.ffi` synaptic kernel. Otherwise recommend pure JAX: `lax.scan` unroll, plus `jax_event_topk` if it wins.
