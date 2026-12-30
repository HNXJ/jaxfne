# Soplata et al. (2017) Fig. 5: deterministic runscript recovery result

Criteria: `PREREG_recovery_fig5.md` (**draft, not owner-signed; pinned and committed at `d2b8105a2a4a48578c46c205a74354e419b7e90a` before running held-out seeds `201, 202, 203`**).  
Script: `run_recovery_fig5.py` · Receipt: `scores/recovery_fig5_score.json` · Backend: CPU (`float64`, `L0_literal`).  
Strict first runs remain preserved verbatim beside this recovery: `../RESULT_P3.md` and `../RESULT_P6.md` (`S-FIG5-BASE-NEG: fail`, `use_poisson=True` / `[0.5..4] vs [4..8] s`).

**Verdict: `recovery pass (minimal)`** (`3/3` held-out seeds pass `F5-WANE`, `F5-REBOUND`, and `F5-PROP-SUST`; both mandatory controls break as required).

## Adjustment (`size`: `"minimal"`)

- Match the authors' Fig. 5 spindling runscript (`p1d1w2f5s1to6r1_20170107_spindling_comparison.m`, where `iPoissonSpiketrainUncorr` is commented out): `use_poisson=False`, `N_TC=50`, `N_RE=50`, `gH=0.0032`, `Iapp=0.1`, `time_end=8000 ms`, `spm=1` vs `spm=3`, `L0_literal`.
- Measure waning on the first spindle packet (`[0..1 s]` vs `[1..4 s]`) and rebound on `[6..8 s]`. Zero ODE, parameter, reversal, or solver changes.

## Held-out confirmation (`seeds 201, 202, 203`, disjoint from pilot `seed=0` and `P6` `seeds 100..102`)

### Baseline (`spm=1`)

| Seed | `tc_rate_1s_bins_hz` (`0..8 s`) | `alpha [0..1]` | `alpha [1..4]` | `alpha [4..8]` | `rate [2..4]` | `rate [6..8]` | `F5-WANE` | `F5-REBOUND` |
|---|---|---|---|---|---|---|---|---|
| `201` | `[7.0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.86, 3.2]` | `22.1638` | `0.1504` | `0.2315` | `0.00 Hz` | `2.03 Hz` | **pass** | **pass** |
| `202` | `[6.94, 0.08, 0.0, 0.0, 0.0, 0.0, 0.86, 3.34]` | `22.6832` | `0.1762` | `0.2390` | `0.00 Hz` | `2.10 Hz` | **pass** | **pass** |
| `203` | `[7.34, 0.1, 0.0, 0.0, 0.0, 0.02, 0.96, 3.26]` | `22.0110` | `0.1859` | `0.3152` | `0.00 Hz` | `2.11 Hz` | **pass** | **pass** |

### Propofol (`spm=3`)

| Seed | `tc_rate_1s_bins_hz` (`0..8 s`) | `alpha [4..8]` | `rate [2..4]` | `rate [6..8]` | `F5-PROP-SUST` |
|---|---|---|---|---|---|
| `201` | `[20.38, 20.48, 21.88, 20.64, 20.64, 20.64, 20.64, 20.64]` | `126.4875` | `21.26 Hz` | `20.64 Hz` | **pass** |
| `202` | `[20.36, 19.52, 22.9, 20.64, 20.64, 20.64, 20.64, 20.64]` | `125.5693` | `21.77 Hz` | `20.64 Hz` | **pass** |
| `203` | `[20.08, 19.28, 23.0, 20.64, 20.64, 20.64, 20.64, 20.64]` | `125.6555` | `21.82 Hz` | `20.64 Hz` | **pass** |

## Mandatory mechanism-removal controls (`seed=201`)

| Control | Perturbation | `tc_rate_1s_bins_hz` (`0..8 s`) | Key metric | Breaks as required |
|---|---|---|---|---|
| `K_no_iH` | `spm=1, gH=0.0` | `[5.36, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` | `rate [6..8] = 0.0000 Hz` (no rebound) | **true** |
| `K_no_gabaa` | `spm=3, g_gabaa_base=0.0` | `[7.84, 0.12, 0.0, 0.0, 0.0, 0.02, 0.94, 3.28]` | `alpha [4..8] = 0.1371 mV^2`, `rate [2..4] = 0.0000 Hz` | **true** |

## Caveats

- Criteria are draft (not owner-signed) and post hoc after `RESULT_P3.md`/`RESULT_P6.md` and pilot `seed=0` exposed the waxing-waning timeline.
- `soplata2017_api.py` uses `sample_dt_ms=1.0` (vs authors' `downsample_factor=6`, `0.06 ms`), and `F5-WANE`/`F5-REBOUND` score `v_mean` and population TC firing rate rather than single-cell `tc_neuron=20` `-I_H` / `h_T` traces.
- Notice `RESULT_P6.md` ran with `use_poisson=True` and `N=20+20`; strict `S-FIG5-BASE-NEG: fail` remains preserved beside this recovery.
