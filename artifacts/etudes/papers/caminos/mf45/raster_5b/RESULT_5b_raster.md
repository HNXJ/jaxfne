# CAMINOS Fig. 5B top — Spiking Raster Result

**Status:** Draft, not owner-signed (`owner_signed: false`).
**Pre-run freeze:** [PREREG_5b_raster.md](PREREG_5b_raster.md) (`a69d8c0a`). The receipt's `code_sha`, `4ed31af12cb36536a861542c8dff15b5ba7dc1c4`, is the same freeze commit before it was rebased onto `dev`; it is not on the remote, and its criteria and runner files are identical to those of `a69d8c0a`. Since then, the runner's import lines were changed on 2026-12-27, after the run, so that it always loads this repository's `jaxfne`; its functions and constants are those of the run.
**Receipt:** [scores/5b_raster_score.json](scores/5b_raster_score.json).
**Runtime:** CPU-only `float32`, `edge_delivery="event"` (`order_exact=True`), `T = 2.0 s` (`0.5 s` burn-in, `1.5 s` analysis window), total `149.8 s`.
Prepared by: HN.

## Verdicts (`T1–T3`, seeds `1, 2, 3`)

| Criterion | Definition | Verdict | Evidence |
|---|---|---|---|
| **T1** | Sustained oscillation in E, PV, SOM (`std_h2 > 0.1 Hz`, `std_h2 >= 0.8 * std_h1`, E peak/median power `>= 5.0`) | **PASS (3/3)** | `std_ratio` `0.92–1.08`; E `peak_power_ratio` `234.8–440.1` |
| **T2** | E-population FFT peak in `[29.75, 40.25] Hz` | **FAIL (0/3)** | **`24.67 Hz`** across all 3 seeds (below `29.75 Hz`; Fig. 5B ref `33.5 Hz`) |
| **T3** | `PV` leads `SOM` (`0 < lag_ms < period_ms / 2`) | **PASS (3/3)** | **`lag_ms = 1.0 ms`** across all 3 seeds (`period_ms = 40.54 ms`) |

## Per-Run Metrics (`[0.5, 2.0) s` analysis window)

| Run | `T1` | `T2` | `T3` | `f` (Hz) | `lag` (ms) | E mean (Hz) | PV mean (Hz) | SOM mean (Hz) | E power ratio | Runtime (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| `seed_1` | True | False | True | 24.67 | 1.0 | 13.74 | 24.91 | 25.33 | 234.8 | 33.4 |
| `seed_2` | True | False | True | 24.67 | 1.0 | 13.74 | 24.94 | 25.33 | 369.1 | 34.7 |
| `seed_3` | True | False | True | 24.67 | 1.0 | 13.75 | 24.88 | 25.33 | 440.1 | 34.4 |
| `drive0_control` | **False** | False | False | 0.00 | `null` | 0.00 | 0.00 | 0.00 | 0.0 | 14.5 |
| `delay0_1step_sensitivity` | True | False | True | 14.00 | 6.0 | 14.05 | 14.00 | 28.00 | 103.1 | 31.3 |

- **Negative control (`drive = 0`):** Passes must-fail check (`T1 = False`, `0` spikes in all populations).
- **Delay sensitivity (`delay = 0.1 ms`, 1-step floor matching `caminos_jax.py:delay_steps` for `tau_d = 0`):** `T1 = True`, `T2 = False` (`14.00 Hz`, slower than `24.67 Hz`), `T3 = True` (`lag = 6.0 ms`, `period = 71.43 ms`).
- **Limits of T1 and T3:** the spectral limit of T1 (`>= 5.0`) does not reject white noise (100 of 100 noise traces pass it), so T1 rests on the ratios themselves (`234.8–440.1`; `8.5` for one noise trace) and on the drive-0 and decay controls. The T3 lag of `1.0 ms` is one rate bin, the resolution limit.

## Population Rate Ranges vs. Fig. 5B Readings (Reported, Non-Scoring)

| Population | Fig. 5B ref (`CRITERIA_MF45_v2.md`) | Spiking `1.0 ms` bins min–max (seeds 1–3) | Spiking `5.0 ms` bins min–max (seeds 1–3) | Mean (Hz) |
|---|---|---|---|---|
| **E** | `0.4–1.6 Hz` | `0.0–643.6` to `0.0–652.6 Hz` | `0.0–199.2` to `0.0–199.4 Hz` | `13.74–13.75` |
| **PV** | `0.3–1.35 Hz` | `0.0–882.7` to `0.0–912.0 Hz` | `0.0–200.0 Hz` | `24.88–24.94` |
| **SOM** | `2.7–9.4 Hz` | `0.0–993.3` to `0.0–996.0 Hz` | `0.0–200.0 Hz` | `25.33` |

## Key Diagnostic Observation

The reduced-system spiking network (`a = b = 0`, `E_L_SOM = -75 mV`, `Q(ext, PV) = 0`, `nu_ext = 1.0 Hz`)
does **not** reproduce the smooth low-rate Fig. 5B oscillation (`33.5 Hz`, `E 0.4–1.6 Hz`,
`PV 0.3–1.35 Hz`, `SOM 2.7–9.4 Hz`). Instead, all three seeds lock into a **hyper-synchronous
population burst** at `~24.7–25.3 Hz`:

- `total_spikes_win["SOM"] = 28,500 = 38 × 750` on all three seeds (every SOM cell fires exactly once
  per burst).
- In `5.0 ms` bins, `PV` and `SOM` saturate the refractory ceiling `1 / T_ref = 200.0 Hz`, while `E`
  reaches `199.2–199.4 Hz` with silent troughs (`0.0 Hz`).
- Under `delay = 0.1 ms` (1-step floor), synchrony intensifies further: `PV` fires `15,750 = 21 × 750`
  spikes (`14.00 Hz`, peak `1000.0 Hz` in `1.0 ms` bins) and `SOM` fires `31,500 = 42 × 750` spikes
  (`28.00 Hz`, two synchronous volleys per cycle).
