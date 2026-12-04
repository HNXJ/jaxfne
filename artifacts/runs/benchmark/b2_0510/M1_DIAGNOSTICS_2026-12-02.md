# M1/M2 Reference Diagnostics, `CV_ISI`/Synchrony, Siegert Agreement & LIF Profiling — 2026-12-02

Diagnostic receipt closing `task-reviewfu` `(e)`, `task-m1siegert`, and `task-m1prof` on `/mnt/e/repos/jaxfne` (`dev`, code SHA `54d1e672`, run base `1181ce9b`). Environment: CPU (`JAX_PLATFORMS=cpu`, single-threaded BLAS `OMP=1 OPENBLAS=1 MKL=1`), `~/.venvs/jaxfne` (Python 3.14.4, JAX 0.10.2), `~/.venvs/b3` (Brian2 2.11.0 `numpy` codegen target, NEST 3.10.0 `iaf_psc_delta` / `izhikevich`).

---

## 1. B1 Claim Discipline: Brian2 `numpy` Target, `CV_ISI` & Synchrony (`task-reviewfu (e)`)

- **Claim audit:** `git grep -in "faster than brian" -- docs/ README.md artifacts/runs/benchmark/` returned `0` unqualified claims (`docs/theory/notes/biophysical_model_comparison.md:132` states `(duration, CPU, default settings both sides)`; `docs/theory/notes/brian2_benchmark_receipt.md:58` explicitly forbids generalizing to `"jaxfne is faster than Brian2"`).
- **Declared Brian2 baseline target:** `brian2-numpy` (`brian2.prefs.codegen.target = "numpy"` in `artifacts/runs/benchmark/b1/b1_brian2.py:321,334`).
- **Metrics (`N = 1000`, `1000 ms`, `dt = 0.1 ms`, `seeds 1..5`, `build_seed = 1`):**
  - `cv_isi`: mean across excitatory (`E`, `n_E = 800`) cells with `>= 2` ISIs (`>= 3` spikes) in the window.
  - `FF(1 ms)`, `FF(5 ms)`: Fano factor `Var(C_bin) / Mean(C_bin)` of binned `E` population spike counts.
  - `chi(5 ms)`: Golomb-Rinzel synchrony index `sqrt(Var(pop_mean_rate) / mean(Var(cell_rate_i)))` on `5 ms` bins across all `n_E = 800` cells.

| Model & Window | Tool / Backend | Mean E Rate (Hz) | `CV_ISI` (`n_cells`) | `FF(1 ms)` | `FF(5 ms)` | `chi(5 ms)` |
|---|---|---:|---:|---:|---:|---:|
| M1 `[0, 1000]` ms | `jaxfne` (`f32`) | `3.3540 +- 0.1305` | `0.4314 +- 0.0076` (`576.2`) | `1.3299` | `2.8478` | `0.0601` |
| M1 `[0, 1000]` ms | `brian2-numpy` (`f64`) | `3.5745 +- 0.1613` | `0.4322 +- 0.0058` (`607.2`) | `1.3488` | `3.0091` | `0.0618` |
| M1 `[0, 1000]` ms | `nest 3.10.0` (`f64`) | `3.5495 +- 0.0613` | `0.4384 +- 0.0050` (`605.2`) | `1.4751` | `3.2294` | `0.0642` |
| M1 `[200, 1000]` ms | `jaxfne` (`f32`) | `3.5853 +- 0.1023` | `0.4003 +- 0.0100` (`474.0`) | `1.1550` | `2.0385` | `0.0507` |
| M1 `[200, 1000]` ms | `brian2-numpy` (`f64`) | `3.8094 +- 0.1321` | `0.3963 +- 0.0097` (`515.2`) | `1.1699` | `2.1075` | `0.0517` |
| M1 `[200, 1000]` ms | `nest 3.10.0` (`f64`) | `3.7675 +- 0.0771` | `0.4053 +- 0.0029` (`505.2`) | `1.2778` | `2.2301` | `0.0533` |
| M2 `[0, 1000]` ms | `jaxfne` (`f32`) | `6.4028 +- 0.0547` | `0.4407 +- 0.0048` (`798.2`) | `1.0337` | `1.3404` | `0.0406` |
| M2 `[0, 1000]` ms | `brian2-numpy` (`f64`)* | `6.5062 +- 0.0000` | `0.4521 +- 0.0000` (`799.0`) | `1.0911` | `1.3466` | `0.0405` |
| M2 `[0, 1000]` ms | `nest 3.10.0` (`f64`) | `6.5080 +- 0.0482` | `0.4496 +- 0.0063` (`798.8`) | `1.0478` | `1.4567` | `0.0422` |
| M2 `[200, 1000]` ms | `jaxfne` (`f32`) | `6.3634 +- 0.0657` | `0.4092 +- 0.0055` (`784.6`) | `0.9897` | `1.1922` | `0.0382` |
| M2 `[200, 1000]` ms | `brian2-numpy` (`f64`)* | `6.4625 +- 0.0000` | `0.4257 +- 0.0000` (`786.0`) | `1.0761` | `1.3221` | `0.0401` |
| M2 `[200, 1000]` ms | `nest 3.10.0` (`f64`) | `6.4550 +- 0.0389` | `0.4189 +- 0.0042` (`787.0`) | `1.0156` | `1.2649` | `0.0393` |

\*Note on `brian2-numpy` M2 zero seed variance: `b1_brian2.py:287` seeds its OU-FIR noise generator from `1000000 * int(build_seed) + 7`, so repeated runs at `build_seed = 1` across `seeds = [1..5]` replay identical noise trajectories.

All three simulators agree closely on firing irregularity (`M1 CV_ISI ~ 0.43` full / `0.40` post-burn-in; `M2 ~ 0.44–0.45` full / `0.41–0.43` post-burn-in) and weak/asynchronous population synchrony (`chi ~ 0.05–0.06` in M1; `~ 0.04` in M2).

---

## 2. Analytical / Numerical M1 Rate Agreement (`task-m1siegert`)

Question: why does `jaxfne` B1 M1 (`N = 1000`, `1000 ms` from `V = 0`) sit at `3.354 Hz` vs `brian2-numpy` (`3.575 Hz`), `nest` (`3.550 Hz`), and continuous Brunel Siegert (`3.82 Hz`)?

### 2a. External-Drive-Only (`w = 0`, `N = 1000`, `eta = 0.9`, `Cext = 1000`, `dt = 0.1 ms`, `seeds 1..5`)

| Implementation | Full `[0, 1000]` ms (Hz) | Steady `[200, 1000]` ms (Hz) |
|---|---:|---:|
| NumPy discrete (`Binomial(1000, 9e-4)`) | `3.1302 +- 0.0613` | `3.3653 +- 0.0808` |
| NumPy discrete (`Poisson(0.9)`) | `3.1757 +- 0.0364` | `3.4100 +- 0.0404` |
| `brian2-numpy` (`PoissonInput`, `f64`) | `3.1392 +- 0.0698` | `3.3619 +- 0.0699` |
| `nest 3.10.0` (`iaf_psc_delta`, `f64`) | `3.1360 +- 0.0415` | `3.3609 +- 0.0318` |
| `jaxfne` (`float64`) | `3.0660 +- 0.0462` | `3.2725 +- 0.0612` |
| `jaxfne` (`float32`) | `3.0978 +- 0.0285` | `3.3222 +- 0.0242` |

### 2b. One-Neuron Refractory-Duration Parity (`t_ref = 2.0 ms`, `dt = 0.1 ms`, suprathreshold constant drive)

| Tool | First 5 Spike Steps / Times | Realized ISI (steps) | Realized ISI (ms) |
|---|---|---:|---:|
| `jaxfne` (`float64`) | steps `[1, 21, 41, 61, 81]` | `20` | `2.0 ms` |
| `jaxfne` (`float32`) | steps `[1, 21, 41, 61, 81]` | `20` | `2.0 ms` |
| `brian2-numpy` | `t = [0.1, 2.1, 4.1, 6.1, 8.1]` ms | `20` | `2.0 ms` |
| `nest 3.10.0` (`iaf_psc_delta`) | `t = [0.2, 2.3, 4.4, 6.5, 8.6]` ms | `21` | `2.1 ms` |

Result: **zero refractory bug in `jaxfne`** (`emitters_lif.py:364` matches `brian2-numpy` at `20 steps = 2.0 ms`). NEST adds one `dt = 0.1 ms` step (`2.1 ms`).

### 2c. Matched Exported Edge-List Run (`N = 1000`, `5` build seeds `1..5`, identical `edges_npz`)

| Simulator & Edge Sampling | Full `[0, 1000]` ms (Hz) | Steady `[200, 1000]` ms (Hz) | Replacement Delta (post-burn-in) | Burn-in Delta (`[200,1000] - [0,1000]`) |
|---|---:|---:|---:|---:|
| `jaxfne (f64)` without replacement | `3.2638 +- 0.0987` | `3.4775 +- 0.1141` | — | `+0.2137 Hz` |
| `jaxfne (f64)` with replacement | `3.3665 +- 0.1305` | `3.5753 +- 0.1613` | `+0.0978 Hz` (`+2.8%`) | `+0.2088 Hz` |
| `jaxfne (f32)` without replacement | `3.3943 +- 0.1258` | `3.6609 +- 0.1155` | — | `+0.2666 Hz` |
| `jaxfne (f32)` with replacement | `3.4105 +- 0.0768` | `3.6906 +- 0.0669` | `+0.0297 Hz` (`+0.8%`) | `+0.2801 Hz` |
| `brian2-numpy` without replacement | `3.4635 +- 0.0725` | `3.7144 +- 0.1214` | — | `+0.2509 Hz` |
| `brian2-numpy` with replacement | `3.5197 +- 0.1159` | `3.7444 +- 0.1379` | `+0.0300 Hz` (`+0.8%`) | `+0.2247 Hz` |

### Cause Attribution

The `~0.47 Hz` (`12%`) gap between B1 `jaxfne` (`3.354 Hz`) and continuous Siegert (`3.82 Hz`) is not a refractory or kernel defect; it decomposes cleanly into:
1. **`[0, 200] ms` cold-start burn-in (`~0.21–0.28 Hz`, `~6–8%`):** initializing at `V = 0` pulls down the `[0, 1000] ms` average (`3.354 Hz -> 3.585 Hz` in B1 `jaxfne`; `3.575 Hz -> 3.809 Hz` in B1 `brian2`).
2. **Without- vs with-replacement sampling (`~0.03–0.10 Hz`, `~1–3%`):** allowing duplicate partners (`brian2`, `nest`) raises recurrent input variance and steady-state firing rate across both `jaxfne` and `brian2`.
3. **Discrete `dt = 0.1 ms` / finite-size `N = 1000` / RNG variance (`~0.05–0.15 Hz`):** with `w = 0`, discrete `Binomial(1000, 9e-4)` runs at `3.36 Hz` post-burn-in in NumPy, Brian2, and NEST alike; across `5` finite-size `N = 1000` draws the seed SD is `0.11–0.16 Hz`.

---

## 3. M1 LIF Synaptic-Path Profiling (`task-m1prof`, CPU, `float32`)

### 3a. Falsifier Sweep at Fixed `N = 1000` (`10000` steps, `dt = 0.1 ms`, median across `3` timed seeds after warmup)

Host `_lif_poisson_drive` (NumPy `Binomial` generation) was timed separately from the compiled `jax.jit(lax.scan)` kernel:

| Condition | Edges `E` | Mean E Rate (Hz) | Host Drive (s) | Kernel (s) | Kernel (`us/step`) |
|---|---:|---:|---:|---:|---:|
| `in_degree = (40, 10)` (`0.5x`), `eta = 0.9` | `50,000` | `3.22 Hz` | `2.324 s` | `1.540 s` | `154.0` |
| `in_degree = (80, 20)` (`1.0x`), `eta = 0.9` | `100,000` | `3.39 Hz` | `2.312 s` | `2.665 s` | `266.5` |
| `in_degree = (160, 40)` (`2.0x`), `eta = 0.9` | `200,000` | `3.84 Hz` | `2.404 s` | `3.301 s` | `330.1` |
| `in_degree = (80, 20)`, `eta = 0.5` (silent) | `100,000` | `0.00 Hz` | `2.204 s` | `2.644 s` | `264.4` |
| `in_degree = (80, 20)`, `eta = 1.5` (high rate) | `100,000` | `58.90 Hz` | `2.474 s` | `2.623 s` | `262.3` |

**Falsifier verdict:** Confirmed **O(E) all-edges work** per step. Raising firing rate from `0.00 Hz` to `58.90 Hz` at fixed `E = 100,000` leaves kernel wall time invariant (`2.644 s -> 2.623 s`), whereas doubling edge count from `50k -> 100k -> 200k` at near-constant rate scales kernel time (`1.540 s -> 2.665 s -> 3.301 s`). Host `_lif_poisson_drive` also accounts for `~2.2–2.5 s` (`~47%` of end-to-end simulate time at `N = 1000`).

### 3b. Isolated `lax.scan` Per-Op Breakdown at `N = 1000` and `N = 10,000`

| Compiled Kernel Variant (`emitters_lif.py:3128-3166`) | `N=1000, E=100k, 10k steps` (s / ms/step / %) | `N=10000, E=10M, 1k steps` (s / ms/step / %) |
|---|---|---|
| `full_body` (`ring` gather + `I_net` `_seg_sum` + `n_net` `_seg_sum` + `lif_step` + `ring` write) | `2.644 s` / `0.264` / `100.0%` | `16.960 s` / `16.960` / `100.0%` |
| `no_n_net` (omitting `n_net` `_seg_sum` when `eta_rp_mV == delta_sra_mV == 0`) | `1.205 s` / `0.120` / `45.6%` (`-54.4%`) | `13.387 s` / `13.387` / `78.9%` (`-21.1%`) |
| `ring_Inet` (`ring` gather + `I_net` `_seg_sum` + `ring` write) | `1.135 s` / `0.113` / `42.9%` | `13.854 s` / `13.854` / `81.7%` |
| `ring_nnet` (`ring` gather + `n_net` `_seg_sum` + `ring` write) | `1.175 s` / `0.118` / `44.5%` | `13.119 s` / `13.119` / `77.4%` |
| `lif_only` (`0` edges: `lif_step` + `ring` write only) | `0.023 s` / `0.002` / `0.9%` | `0.019 s` / `0.019` / `0.1%` |

**Dominant ops:** At `N = 1000`, `99.1%` of kernel time sits in the `ring` gather + two `jax.ops.segment_sum` passes (`lif_step` is `0.9%`); omitting the unused `n_net` `_seg_sum` alone saves **`54.4%`** (`2.19x` faster). At `N = 10,000` (`E = 10^7` edges, beyond L3 cache), `99.9%` of kernel time sits in the `E = 10^7` `ring` gather + `_seg_sum` DRAM passes (`lif_step` is `0.1%`), where omitting `n_net` saves **`21.1%`** and memory-bandwidth-bound gathering of all `E = 10^7` edges dominates (`13.854 s` for `ring_Inet` over `1,000` steps).
