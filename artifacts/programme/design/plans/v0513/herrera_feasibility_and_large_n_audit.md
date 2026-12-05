# Herrera et al. (2026) Feasibility & Large-`N` Profiling Audit (`dev@a03e2e8b`)

Receipt: `/mnt/f/warehouse/jaxfne/v0513_campaign/large_n_herrera_feasibility_a03e2e8b.json` (`SHA256SUMS.txt` verified; `T = 50.0 ms`, `dt = 0.1 ms`, `500` steps, `seed = 0`, Python `3.14.4`, JAX `0.10.2`, RTX A4000 `16,376 MiB`, `matmul_precision = default` [TF32 on CUDA float32], `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `90 s` per-cell timeout; GPU reclamation verified via `nvidia-smi`: `GPU_CLEAN_NO_JAXFNE_PROCS`).

## 1. Observed Scaling (`CPU` vs `RTX A4000 CUDA`, Binary `MiB`)

| Route | `N` | `n_edges` | CPU `construct` / `compile` / `warm` (s) | CPU RSS (MiB) | CUDA `construct` / `compile` / `warm` (s) | CUDA VRAM (MiB) |
|---|---:|---:|---|---:|---|---:|
| `izhi_connections_nonsparse` | `1,000` | `1,031,197` | `3.62` / `0.52` / `1.87` | `847.1` | `2.49` / `0.32` / `25.91` | `703` |
| `izhi_connections_nonsparse` | `4,000` | `16,508,623` | `6.34` / `8.94` / `24.76` | `2,027.2` | `TIMEOUT_90S` | — |
| `izhi_connections_nonsparse` | `10,000` | `~103M [est.]` | `TIMEOUT_90S` | — | `TIMEOUT_90S` | — |
| `adex_edge_list` | `1,000` | `146,625` | `0.96` / `0.21` / `0.46` | `780.6` | `1.70` / `0.36` / `0.67` | `1,028` |
| `adex_edge_list` | `4,000` | `1,407,600` | `3.44` / `0.20` / `2.00` | `1,019.3` | `4.49` / `0.35` / `1.10` | `1,023` |
| `adex_edge_list` | `10,000` | `3,519,000` | `8.14` / `0.28` / `4.81` | `1,449.1` | `9.55` / `0.29` / `1.93` | `1,022` |
| `adex_edge_list` | `20,000` | `7,038,000` | `17.36` / `0.17` / `8.85` | `1,836.8` | `17.86` / `0.35` / `3.25` | `1,407` |
| `adex_edge_list` | `66,552` | `~24M [est.]` | `TIMEOUT_90S` | — | `TIMEOUT_90S` | — |

## 2. Identified Bottlenecks & Root Causes (`path:line`)
1. **`construct_adex_model` Python & dtype overhead (`jaxfne/_construct_adex.py:862-864, 924-931`):**
   - `rows = [{"neuron_id": i, ...} for i in range(n)]` builds `n` Python dicts, then `compile_connection_rules` (`jaxfne/connectivity.py:380-540`) scans `rows` per rule. At `N = 20,000`, `construct_s = 17.86 s` is **`5.5x` slower than GPU `warm_exec_s` (`3.25 s`)**.
   - `[inferred]` For `adex_edge_list` at `N = 66,552`, linear scaling of `construct_s` (`~0.85 ms/neuron` over `N=4k..20k` -> `~57–60 s`) plus `compile_plus_first_exec_s` + `warm_exec_s` extrapolates to `~116 s` (CPU) and `~82 s` (CUDA), which combined with subprocess Python/JAX/CUDA startup overhead (`~4–6 s`) and mild superlinearity explains the `TIMEOUT_90S` boundary (per-phase timestamps were not split inside the timed child process).
   - `static["adex"]` (`_construct_adex.py:925-931`) casts edge arrays to `int64` / `float64` (`8` B/elem) instead of `int32` / `float32` (`4` B/elem), doubling host RAM & PCIe transfer across the 4 core edge arrays (`pre`, `post`, `weight_nS`, `delay_ms`: `24M * 4 * 8 B = 732.4 MiB` vs `366.2 MiB` binary at `4 B`, or `549.3 MiB` with `int32` indices + `float64` weights/delays when `x64=True`; `receptor` and `rule_id` are additional `int64` -> `int32` arrays). **Dtype policy (`C02`):** `int32` edge indices are lossless up to `2.14e9`; downcast weights/delays to `float32` only when `jax_enable_x64` is `False` (or `float32` is requested), preserving `float64` whenever `jax_enable_x64=True`.
2. **`izhi_connections_nonsparse` `n_edges > N^2` & `13.8x` CUDA Scatter Bottleneck (`jaxfne/_construct_core.py:663-670, 1031-1034`):**
   - **Observed root cause of `n_edges > N^2`:** When `connectivity_mode != "explicit"`, `_construct_build_network` materializes dense all-to-all `W` (`N*(N-1) = 999,000` edges at `N=1,000`), converts it to `EdgeList`, and `_concat_edge_lists` (`_construct_core.py:1032`) **appends** `connections()` edges (`~32,197` at `N=1,000`) on top (`999,000 + 32,197 = 1,031,197 = 1.031*N^2`; `16,508,623 = 1.032*N^2` at `N=4,000`; `2,027.2 MiB` (`1.98 GiB`) CPU RSS at `N=4,000`).
   - **CUDA timeout cause (`warm_exec_s`, NOT `construct()`):** At `N = 1,000`, CUDA `construct_s` (`2.49 s`) is faster than CPU (`3.62 s`), whereas CUDA `warm_exec_s` is `25.91 s` (**`13.8x` slower than CPU `1.87 s`**) due to GPU atomic scatter contention in `segment_sum` over `1.031M` edges across `500` steps. `[inferred]` At `N = 4,000` (`16.51M` edges), CUDA times out in execution, not `construct()`.
3. **XLA compile is NOT the bottleneck on `adex_edge_list`:** `compile_only_est_s` stayed `0.17–0.36 s` across `N = 1,000..20,000` on both CPU and CUDA.
4. **Low-rate caveat & CPU/GPU boundaries:** `adex_edge_list` emitted `7..208` spikes in `50 ms` (`0.14–0.21 Hz`); `C01`/`C02` verification must re-check `warm_exec_s` at physiological rates (`2–10 Hz`) and preserve CPU-scoped release acceptance thresholds alongside bounded RTX A4000 `D`/`HI`/`HF` regimes.

## 3. Herrera et al. (2026) Feasibility Verdict (`N = 66,552`, `~24M` edges)
- **Status:** `adex_edge_list` runs cleanly up to `N = 20,000` (`7.038M` edges, `3.25 s` CUDA warm exec, `1,407 MiB` = `1.37 GiB` total GPU memory), but exceeds `90 s` at `N = 66,552`.
- **Recommendation (feasibility-first, no 66.5k full commitment yet):**
  1. Execute `C01`/`C02` (`construct()` vectorization, `int32`/`float32` `x64`-preserving edge arrays, skip dead all-to-all `W` when `connections()` + `edge_list` is intended).
  2. Prototype a **scaled `N = 4,000–10,000` Herrera column** (`1.10–1.93 s` GPU warm exec), then re-benchmark `N = 66,552` after `C01`/`C02`.
