# Destexhe (2009), Fig. 8: pre-registration (unsigned draft)

Written 2026-12-30, before any execution of `run_fig8.py`. Unsigned draft: results are scored against these frozen rules and remain marked unsigned until HN signs.

**Question.** In the 500-cell cortical network with 5% LTS cells integrated for 50 s, does the FS-to-LTS population cross-correlation show a positive post-inhibitory rebound peak near `+70 ms` lag that exceeds a circular-shift null control and disappears under the 0% LTS negative control (`K_no_lts`)?

**Source claim (`SOURCE_P1.md:102`).** Destexhe (2009), Fig. 8 (p. 7): `N = 500` cortical network with 5% LTS cells, 50 s run; LTS–FS cross-correlation exhibits a positive peak at approximately `+70 ms` lag reflecting post-inhibitory rebound.

## Prior-findings disclosure

`RESULT_FIG7B.md` already evaluated this exact 500-cell cortical network over 5 s on seeds `201..210` (registered) and `301..340` (follow-up):
- At `dt = 0.1 ms` and 5 s, 29 of 40 LTS networks sustained irregular activity (`CV > 1`, `CC < 0.1` over the last 2 s), 9 of 40 fired regularly, and 2 of 40 went silent; without LTS cells, 0 of 40 were sustained irregular, 6 of 40 fired regularly, and 34 of 40 went silent.
- Median CV (50–5000 ms) of sustained LTS runs was `2.58` (above the paper's `2.07`), median CC was `0.04`.
- No cross-correlation curve and no 50 s integration were computed in `fig7b/`.
- Consequently, the 50 s survival rate, the presence/absence of a `+70 ms` FS→LTS cross-correlation peak, and the negative controls below are all untested prior to this run.

## Network and simulation protocol

Identical network construction and initiation to `artifacts/etudes/papers/destexhe2009/fig7b/run_fig7b.py`:
- Population: `N = 500` (`N_E = 400` excitatory, `N_I = 100` FS inhibitory).
- Wiring: `probability = 0.08`, capped Bernoulli, autapses excluded; `ge = 6.0 nS` (`tau_E = 5.0 ms`, `E_rev = 0 mV`), `gi = 67.0 nS` (`tau_I = 10.0 ms`, `E_rev = -80 mV`), `delay_ms = 0.1 ms`.
- Cell parameters (`destexhe_api.build_spec`):
  - Default RS (`E`): `a = 1.0 nS`, `b = 5.0 pA`.
  - FS (`PV`): `a = 1.0 nS`, `b = 0.0 pA`.
  - LTS (marked `E` cells, probability `P_LTS = 0.05` via `np.random.default_rng([7, seed])`): `a = 20.0 nS`, `b = 0.0 pA`.
- Initiation kick: first `100` excitatory cells receive `20` Poisson sources at `1000 / 70 Hz` (`~14.286 Hz` each), `weight = 6.0 nS` AMPA, `t = [0, 50] ms`; no external input thereafter.
- Integration: `dt_ms = 0.1 ms`, `T_MS = 50000.0 ms` (`500,000` steps, matching `SOURCE_P1.md:102`), CPU or GPU backend (recorded explicitly in receipt), `float32` (recorded explicitly).
- Held-out seeds (disjoint from `201..210`, `301..340`, and smoke seed `901`): **`[401, 402, 403, 404, 405]`** (`n = 5` networks). No seed may be dropped, replaced, or added.

## Cross-correlation estimator and controls

- Analysis window: `[2000.0, 50000.0] ms` (discarding the first 2 s to exclude the initiation kick transient).
- Binning: `BIN_MS = 2.0 ms` (`24,000` bins over 48 s).
  - `r_FS[t]`: total FS population spike count (indices `400..499`) in bin `t`.
  - `r_LTS[t]`: total marked-cell population spike count (`marked_cells(seed)`) in bin `t`.
- Lag range: `[-150.0, +150.0] ms` in steps of `2.0 ms` (`151` lag values).
- Lag sign convention: `C(lag) = corr(r_FS[t], r_LTS[t + lag])` (Pearson correlation across valid overlapping bins after subtracting window means). A positive peak at `lag ≈ +70 ms` means an increase in FS activity is followed `~70 ms` later by an increase in LTS activity (post-inhibitory rebound).
- Target rebound window: **`[+40.0, +100.0] ms`** (`+70 ± 30 ms`).
- Search window for peak lag: `[+20.0, +150.0] ms` (also report full `[-150.0, +150.0] ms` peak lag unconditionally).
- **Negative control 1 (`K_no_lts`, 0% LTS):** Same seed, wiring, kick, and exact same `marked_cells(seed)` index set, but with marked cells left at regular RS parameters (`a = 1.0 nS, b = 5.0 pA`).
- **Null control 2 (`K_circ_shift`, circular shift):** For each active run, circularly shift `r_LTS` by `50` deterministic integer bin offsets drawn uniformly from `[250, 23750]` (`>= 500 ms` from zero) via `np.random.default_rng([8, seed])`. Compute the exact same `C_null(lag)` curve and extract the maximum over `[+40.0, +100.0] ms` for each shift. Define `null_p99` as the 99th percentile (`np.percentile(..., 99)`) and `null_max` as the maximum across the 50 shifts.

## Pre-registered scoring rules

For each seed, define:
- `alive`: at least one spike in the last `200 ms`, and at least `50` spikes in both `FS` and marked (`LTS`) populations within `[2000, 50000] ms`.
- `peak_above_null`: `alive` is True, `max_{lag in [+40, +100]} C(lag) > 0.0`, and `max_{lag in [+40, +100]} C(lag) > null_p99`.

Network-level criteria:
- **`H1_alive`**: At least `3` of `5` LTS runs are `alive`.
- **`H2_peak_lag`**: Among alive LTS runs, the median peak lag in `[+20.0, +150.0] ms` falls inside `[+40.0, +100.0] ms`.
- **`H3_peak_above_null`**: At least `3` of `5` LTS runs satisfy `peak_above_null` (and strictly more than half of alive LTS runs).
- **`H4_k_no_lts`**: In the `K_no_lts` (0% LTS) negative control, at most `1` of `5` seeds satisfies `peak_above_null` (either by going silent or by lacking a rebound peak above its circular-shift null), and fewer `K_no_lts` seeds satisfy `peak_above_null` than LTS seeds.

Overall verdict:
- **`pass`**: `H1_alive`, `H2_peak_lag`, `H3_peak_above_null`, and `H4_k_no_lts` are all True.
- **`partial`**: `H1_alive` is True, `H3_peak_above_null` is True, and `H4_k_no_lts` is True, but `H2_peak_lag` is False (significant peak present outside `+70 ± 30 ms`).
- **`fail`**: Any of `H1_alive`, `H3_peak_above_null`, or `H4_k_no_lts` is False.

## Caveats declared in advance

- `n = 5` networks gives limited precision on the survival fraction and median lag.
- As noted in `RESULT_FIG7B.md`, comparing `lts` (`a = 20 nS, b = 0`) against `none` (`a = 1 nS, b = 5 pA`) differs in both `a` and `b`; `K_no_lts` tests the full LTS cell-type perturbation rather than isolating `a` alone.
- `cv_isi` and `pairwise_cc` over `[2000, 50000] ms` and per-population mean rates are reported descriptively alongside the cross-correlation curve.
