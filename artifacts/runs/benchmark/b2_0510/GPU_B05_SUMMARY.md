# B2/B3 GPU Benchmark Summary (`B05`, `task-b2gpu`, 2026-12-04)

Executed on NVIDIA RTX A4000 (`16 GiB`, driver `595.112.07`, `jax 0.10.2`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`) against `artifacts/runs/benchmark/b2_0510/grid/plan.json` (`PREREG_B1_0510.md`). Aggregation receipt: `/mnt/f/warehouse/jaxfne/v0512_campaign/b05_gpu_grid_summary.json`.

**Scope distinction:** `B03`/`B04` closed the `15 R-RESIDUAL_HF` items and `O-GPU (4)` within residual/paired-statistical scope (`dev@00da18aa`). This `B05` summary qualifies the preregistered `132`-cell B2 GPU grid under `Regime D` plus matched `Regime HF`/`HI` comparisons (`G4` Pick A); it does not assert unrestricted full-suite GPU RC equivalence.

---

## 1. Manifest & Cross-Tool Validity Receipts

| Suite / Regime | Receipt Directory | Cells / Receipts | Validity (`--check-validity`) |
|---|---|---:|---|
| **B2 Grid (`Regime D` GPU + CPU)** | `artifacts/runs/benchmark/b2_0510/grid/` | `396` planned (`264` present: `132` CPU + `132` GPU; `132 not_run`; `0` missing; `0` problems) | **`287 VALID`**, `0 INVALID`, `0 UNKNOWN` (with `23` baselines) |
| **Matched `Regime HF` (`--xla_gpu_deterministic_ops=true`, `highest`)** | `/mnt/f/warehouse/jaxfne/v0512_campaign/b2_gpu_hf/` | `26` GPU cells (`M1/M2/M3`, `f32/f64`, `N=100..10000`, `B=1,8`) | **`49 VALID`**, `0 INVALID`, `0 UNKNOWN` |
| **Matched `Regime HI` (`highest`, default ops)** | `/mnt/f/warehouse/jaxfne/v0512_campaign/b2_gpu_hi/` | `3` GPU cells (`M1 N=1000`, `M2 N=1000`, `M3 N=100`, `f32`, `B=1`, `full`) | **`26 VALID`**, `0 INVALID`, `0 UNKNOWN` |

---

## 2. `E1` Throughput, `E2` Compile, `E4` Precision Cost & Transfers (`Regime D`, `B=1`, `full`)

| Cell (`gpu_B1_full`) | GPU `run_s` med (s) | CPU `run_s` med (s) | GPU/CPU Speedup (IQR range) | GPU `compile_s` (s) | GPU `construct_s` (s) | `put_s` / `get_s` (s) | `E4` (`f64/f32` GPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M1_N100_f32` | `0.1045` | `0.2179` | **`2.09x`** (`1.99–2.10`) | `0.925` | `1.408` | `0.0017 / 0.0039` | — |
| `M1_N100_f64` | `0.2638` | `0.2993` | **`1.13x`** (`1.02–1.14`) | `0.677` | `1.543` | `0.0017 / 0.0063` | `0.40x` |
| `M1_N1000_f32` | `0.5034` | `5.2925` | **`10.51x`** (`6.92–20.33`) | `1.331` | `1.653` | `0.0072 / 0.0348` | — |
| `M1_N1000_f64` | `0.2409` | `5.5612` | **`23.09x`** (`22.62–23.14`) | `1.392` | `1.715` | `0.0073 / 0.3213` | `2.09x` |
| `M1_N10000_f32` | `9.1812` | `211.2174` | **`23.01x`** (`22.63–23.31`) | `96.594` | `32.682` | `0.0676 / 0.3866` | — |
| `M1_N10000_f64` | `5.3031` | `311.4867` | **`58.74x`** (`54.59–64.97`) | `97.971` | `32.584` | `0.0736 / 0.7650` | `1.73x` |
| `M2_N100_f32` | `0.2078` | `0.2596` | **`1.25x`** (`0.80–1.27`) | `2.539` | `2.326` | `0.0017 / 0.0038` | — |
| `M2_N100_f64` | `0.2124` | `0.3762` | **`1.77x`** (`1.65–1.81`) | `2.813` | `2.215` | `0.0018 / 0.9857` | `0.98x` |
| `M2_N1000_f32` | `1.3733` | `15.8676` | **`11.55x`** (`9.14–15.65`) | `4.011` | `4.142` | `0.0085 / 0.1418` | — |
| `M2_N1000_f64` | `1.7719` | `20.8952` | **`11.79x`** (`7.30–11.90`) | `4.913` | `3.706` | `0.0072 / 0.0484` | `0.78x` |
| `M3_N1_f32` | `0.5725` | `0.2076` | **`0.36x`** (`0.34–0.37`) | `0.924` | `0.000` | `0.0010 / 0.0002` | — |
| `M3_N10_f32` | `0.5859` | `0.2282` | **`0.39x`** (`0.37–0.40`) | `1.059` | `0.000` | `0.0012 / 0.0002` | — |
| `M3_N100_f32` | `0.5339` | `0.2986` | **`0.56x`** (`0.53–0.56`) | `1.009` | `0.000` | `0.0020 / 0.0039` | — |
| `M3_N100_f64` | `1.8116` | `0.3403` | **`0.19x`** (`0.17–0.24`) | `1.473` | `0.000` | `0.0016 / 0.0066` | `0.29x` |

**Note on `E3` (`B > 1`):** Per `b1_harness.py:593-605`, lane-faithful `M1`/`M2` drives (`poisson`/`gaussian`) are refused by `simulate_batch`, so `B in {8, 32}` cells execute as `sequential_loop` on both CPU and GPU.

---

## 3. Matched Regime Comparison (`D` vs `HI` vs `HF` — Strictly Paired Within Regime)

Speed and accuracy are never mixed across regimes (`G4` Pick A):

| Cell (`float32`, `B=1`, `full`) | CPU Rate (Hz) | `D` Rate / `run_s` | `HI` Rate / `run_s` | `HF` Rate / `run_s` | `HF / D` Slowdown |
|---|---:|---|---|---|---:|
| `M1_N1000` | `3.3548` | `3.3753 Hz` / `0.5034 s` | `3.3753 Hz` / `0.3599 s` | `3.3753 Hz` / `0.8789 s` | `1.75x` |
| `M1_N10000` | `5.5105` | `5.2472 Hz` / `9.1812 s` | — | `5.2134 Hz` / `85.3527 s` (`wall=580.6 s`) | **`9.30x`** |
| `M2_N1000` | `6.4032` | `6.4078 Hz` / `1.3733 s` | `6.4078 Hz` / `0.9163 s` | `6.4078 Hz` / `7.2700 s` | **`5.29x`** |
| `M3_N100` | `67.0000` | `67.0000 Hz` / `0.5339 s` | `67.0000 Hz` / `0.5654 s` | `67.0000 Hz` / `2.1003 s` | **`3.93x`** |

In `Regime HF`, `--xla_gpu_deterministic_ops=true` serializes GPU scatter-add reductions (`M1 N=10000`: `9.18 s -> 85.35 s`; `M2 N=1000`: `1.37 s -> 7.27 s`), whereas `Regime HI` (`highest` matmul precision without deterministic scatter serialization) preserves `0.36–0.92 s` execution with identical seed-mean firing rates on the tested cells.

---

## 4. Hardware Purchase Gate Evaluation (`PREREG_B1_0510.md:62-67`)

1. **Peak VRAM vs 16 GB (`A4000`):** Across all `132` `Regime D` GPU cells, peak `peak_bytes_in_use` is **`6,561.58 MB` (`6.11 GiB`, `38.2%` of `16 GiB`)** at `M1_N10000_float64_gpu_B1_off` (`bytes_reserved = 0` reported by XLA allocator; peak host RSS `4,858.06 MB`). **Not VRAM-bound** — `32–48 GB` GPU is not needed for this workload.
2. **GPU execution dominance:** At `N >= 1000`, `Regime D` GPU delivers **`10.5x–58.7x` speedup** over CPU (`M1_N10000_f64`: `5.30 s` GPU vs `311.49 s` CPU); at small `N` (`M1/M2 N=100`, `M3 N<=100`), GPU launch/kernel latency (`0.10–0.59 s`) is `0.19x–2.09x` CPU. A faster GPU is not needed before optimizing compile/construction.
3. **CPU construction or compilation dominance:** At `M1_N10000`, `construct_s` (`32.6–32.7 s`) + `compile_s_gpu` (`96.6–98.0 s`) = **`~130 s`**, dominating steady-state `run_s` (`5.3–9.2 s`, **`14x–24x`**). At `N=100..1000`, `construct_s + compile_s` (`2.3–8.6 s`) exceeds single-run `run_s` (`0.10–1.77 s`).
4. **Recommendation:** **No material hardware bottleneck; `$0` hardware spend now.** Retain the existing workstation (`RTX A4000 16 GB` + `192 GB RAM`) and target XLA compile/construction overhead in software (`C02`–`C04`, `G03`).

---

## 5. Contract Reconciliation (`G4` Pick A vs Executed Coverage)

- **Original `G4` Pick A obligation (`v0_5_12_owner_decision_packet.md`):** Execute all `132` GPU benchmark cells (`b2_0510/grid/plan.json`) under matched `Regime D` AND matched `Regime HI`/`HF` (`highest` matmul precision, deterministic ops off/on) without mixing speed and accuracy across regimes.
- **Executed coverage:** `132 / 132` GPU cells in `Regime D` + `26` matched GPU cells in `Regime HF` (`M1/M2/M3`, `f32/f64`, `N=100..10000`, `B=1,8`) + `3` matched GPU cells in `Regime HI` (`M1 N=1000`, `M2 N=1000`, `M3 N=100`, `f32`, `B=1`).
- **Why `HF` was bounded at `26` cells (no silent redefinition):** `--xla_gpu_deterministic_ops=true` serializes GPU scatter-add reductions (`5.29x–9.30x` slowdown); `M1_N10000_float64_gpu_B1_full` under `HF` exceeded `17 min` without completing and was aborted (`task-5723`), and `B=32` sequential loops would repeat identical per-seed kernels for hours without changing regime conclusions. Meanwhile `Regime HI` (`highest`, deterministic ops off) has zero scatter penalty (`0.36–0.92 s`) and matches `HF` seed-mean rates on tested cells.
- **Owner ruling queued (`G4-REC`):** Hamm to confirm whether `132 D + 26 HF + 3 HI` closes `G4` (Pick A, recommended) or whether all `132` cells should also be run under fast `Regime HI` (Pick B).

---

## 6. `0.5.13` `D03` Closure: Full `132`-Cell `Regime HI` GPU Grid (`b05_full_hi_receipt.json`)

Executed all `132 / 132` planned GPU cells on `jaxfne@e6d24bff` under `Regime HI` (`JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false`, deterministic ops off) in `/mnt/f/warehouse/jaxfne/v0513_campaign/b2_gpu_hi_full/` (superseding the earlier `3`-cell `HI` / `G4-REC` Pick B note in Sections 1 and 5):

- **Completion & validity:** `132 / 132` `status=MEASURED` (`0 TIMEOUT`, `0 ERROR`); `b1_harness.py --check-validity --receipt-dir .../b2_gpu_hi_full --baseline-dir artifacts/runs/benchmark/b2_0510/baselines` -> **`155 VALID`, `0 INVALID`, `0 UNKNOWN`** (`132` GPU + `23` baselines).
- **Rate parity vs `Regime D`:** `max_rate_diff_vs_D_hz = 0.0` across all `132` cells.
- **Timing & memory (`132` cells):** `median(HI / D run_s) = 0.8357`, `median(CPU / HI run_s) = 1.4675`, peak `peak_bytes_in_use = 6,257.61 MiB` (`M1_N10000_float64_gpu_B1_full`, `38.2%` of `16 GiB`).
- **`G-6` file-budget headroom:** `scripts/check_tree_size.py --check` -> `files=2866 total=75558807` pre-`B02` (`files=2868 total=75570570` post-`B02`), `budget=96400000 over_cap=8 violations=0` (`120–122` files and `~20.8 MB` below `2,988` / `96.4 MB` cap).

| Cell (`gpu_B1_full`) | `HI` `run_s` (s) | `D` `run_s` (s) | `CPU` `run_s` (s) | `HI` / `D` Rate (Hz) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| `M1_N100_f32` | `0.1040` | `0.1045` | `0.2179` | `3.2500 / 3.2500` | `33.06` |
| `M1_N100_f64` | `0.1246` | `0.2638` | `0.2993` | `3.2500 / 3.2500` | `68.44` |
| `M1_N1000_f32` | `0.3576` | `0.5034` | `5.2925` | `3.4912 / 3.4912` | `408.22` |
| `M1_N1000_f64` | `0.2394` | `0.2409` | `5.5612` | `3.1538 / 3.1538` | `663.89` |
| `M1_N10000_f32` | `8.8804` | `9.1812` | `211.2174` | `4.9467 / 4.9467` | `3,261.88` |
| `M1_N10000_f64` | `5.2778` | `5.3031` | `311.4867` | `4.3255 / 4.3255` | `6,257.61` |
| `M2_N100_f32` | `0.2114` | `0.2078` | `0.2596` | `6.0125 / 6.0125` | `69.90` |
| `M2_N100_f64` | `0.2382` | `0.2124` | `0.3762` | `6.1625 / 6.1625` | `83.81` |
| `M2_N1000_f32` | `0.9103` | `1.3733` | `15.8676` | `6.4175 / 6.4175` | `472.06` |
| `M2_N1000_f64` | `1.6151` | `1.7719` | `20.8952` | `6.5287 / 6.5287` | `936.63` |
| `M3_N1_f32` | `0.4969` | `0.5725` | `0.2076` | `67.0000 / 67.0000` | `0.13` |
| `M3_N1_f64` | `0.6696` | `0.9810` | `0.2150` | `67.0000 / 67.0000` | `0.21` |
| `M3_N10_f32` | `0.5375` | `0.5859` | `0.2282` | `67.0000 / 67.0000` | `32.00` |
| `M3_N10_f64` | `0.6393` | `0.9600` | `0.2551` | `67.0000 / 67.0000` | `32.00` |
| `M3_N100_f32` | `0.9278` | `0.5339` | `0.2986` | `67.0000 / 67.0000` | `32.01` |
| `M3_N100_f64` | `0.9669` | `1.8116` | `0.3403` | `67.0000 / 67.0000` | `32.01` |
