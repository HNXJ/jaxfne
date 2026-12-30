# Soplata et al. (2017) Fig. 5: Deterministic Runscript Recovery Criteria

**DRAFT, NOT OWNER-SIGNED; criteria frozen before running held-out seeds `201, 202, 203`.**  
Strict first runs remain preserved verbatim in `../RESULT_P3.md` and `../RESULT_P6.md` (`S-FIG5-BASE-NEG: fail`; `dashboard/sources.json` `status: "fail"`).

## Prior exposure (disclosed)

- `../RESULT_P3.md` and `../RESULT_P6.md` reported *"baseline `Iapp=0.1` grows rather than waning"* using `early=[0.5..4.0 s]` vs `late=[4.0..8.0 s]` (`RESULT_P3.md`) and `use_poisson=True`, `N=20+20`, `total_ms=4000`, `early=[0.5..2.0 s]` vs `late=[2.0..4.0 s]` (`RESULT_P6.md`).
- Pilot diagnostic (`seed=0`, `use_poisson=False`, `N=50+50`, `total_ms=8000`, `Iapp=0.1`, `gH=0.0032`, `L0_literal`) matching the authors' actual Fig. 5 runscript (`p1d1w2f5s1to6r1_20170107_spindling_comparison.m`, where `iPoissonSpiketrainUncorr` is commented out) showed:
  - Baseline (`spm=1`): `tc_rate_1s_bins_hz = [7.14, 0.14, 0.0, 0.0, 0.0, 0.0, 0.86, 3.54]`, `v_mean` alpha power `24.28 -> 0.67 -> 0.04 -> 0.03 mV^2` (wanes completely in `1..4 s`, silent `2..6 s`, second spindle waxes at `6..8 s`).
  - Propofol (`spm=3`): `tc_rate_1s_bins_hz = [20.32..22.86]` (sustained all 8 s), `v_mean` alpha power `131.97..146.12 mV^2`.
  - Controls: `K_no_iH` (`gH=0.0, spm=1`) kills the second spindle rebound (`0.0 Hz` in `1..8 s`); `K_no_gabaa` (`g_gabaa_base=0.0, spm=3`) collapses sustained propofol alpha back to waning (`8.26 -> 0.14 -> 0.0 Hz`).

## Recovery adjustment (`size`: `"minimal"`)

- Match the authors' Fig. 5 spindling runscript (`p1d1w2f5s1to6r1_20170107_spindling_comparison.m` / `a5`): `use_poisson=False`, `N_TC=50`, `N_RE=50`, `gH=0.0032`, `Iapp=0.1`, `time_end=8000 ms`, `spm=1` vs `spm=3`, `L0_literal`.
- Measure waning on the **first spindle packet** (`[0..1 s]` vs `[1..4 s]`) and check waxing-waning rebound (`[6..8 s]`) instead of mixing the silent trough and second packet into a single `[4..8 s]` bin.
- No ODE, parameter, reversal, or solver change is made.

## Held-out confirmation (`seeds = [201, 202, 203]`, disjoint from `seed=0` and `P6` `seeds=[100, 101, 102]`)

| Criterion | Definition (checked per seed; must pass on `3/3` seeds) |
|---|---|
| `F5-WANE` | Baseline (`spm=1`): `v_mean` alpha power in `[1..4 s]` `< 0.10 *` alpha power in `[0..1 s]` **AND** mean TC firing rate in `[2..4 s]` `< 0.25 Hz` |
| `F5-REBOUND` | Baseline (`spm=1`): second spindle packet emerges in `[6..8 s]` (`mean TC rate [6..8 s] >= 0.5 Hz`) |
| `F5-PROP-SUST` | Propofol (`spm=3`): `v_mean` alpha power in `[4..8 s]` `>= 50.0 mV^2` **AND** `mean TC rate [2..4 s] >= 5.0 Hz` |
| `K_no_iH` | Mandatory control (`spm=1, gH=0.0`, seed `201`): fails `F5-REBOUND` (`mean TC rate [6..8 s] < 0.1 Hz`, no second spindle) |
| `K_no_gabaa` | Mandatory control (`spm=3, g_gabaa_base=0.0`, seed `201`): fails `F5-PROP-SUST` (`v_mean` alpha power in `[4..8 s] < 5.0 mV^2` and `mean TC rate [2..4 s] < 0.25 Hz`) |

## Verdict rule

`Fig5` earns **`recovery pass (minimal)`** if and only if `F5-WANE`, `F5-REBOUND`, and `F5-PROP-SUST` pass on all `3/3` held-out seeds **and** both mandatory controls (`K_no_iH`, `K_no_gabaa`) break as specified. Strict `RESULT_P3.md` / `RESULT_P6.md` `fail` verdicts remain visible beside it.
