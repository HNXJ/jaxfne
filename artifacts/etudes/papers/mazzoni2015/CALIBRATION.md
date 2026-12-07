# Mazzoni et al. (2015) — B8 Unscored Seed-0 Pilot Calibration

- **Status:** Unscored B8 pilot (`seed 0` only; raw outputs kept outside the repo under `/home/hamm/.cache/claude-tmp/track2_pilots/mazzoni2015`, never under `scored/`).
- **Command:** `/home/hamm/.venvs/jaxfne/bin/python .../run_mazzoni_pilot.py` calling `mazzoni2015_api.run_pilot(...)` on `cpu`, `float32`, `N_E=400`, `N_I=100`, `T=1.0 s`, `dt=0.2 ms` (discarding first `100 ms`), under substitute ground truth **S-GT1** (`kernel_lfp` with `hagen2016_cell("L23E")` apical AMPA `0..280 um` vs somatic/basal GABA `300..max um`).

## Observed Seed-0 Pilot Results

| Thalamic input (spikes/ms) | Regime (`label`, `rate_hz`, `active_fraction`) | `AMPA` `<R^2>` | `neg_GABA` `<R^2>` | `sum_I` `<R^2>` | `sum_abs_I` `<R^2>` | `RWS` `<R^2>` | `Vm` `<R^2>` | `FR` `<R^2>` | `WS_fit` (`<R^2>`, `mean_alpha`) | Wall (`construct` + `simulate` s) |
|---|---|---|---|---|---|---|---|---|---|---|
| `0.5` | `silent`, `0.00 Hz`, `0.00` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000`, `0.5` | `1.55 + 0.69` |
| `1.5` | `irregular`, `30.65 Hz`, `0.80` | `0.962` | `0.000` | `0.962` | `0.962` | `0.028` | `0.401` | `0.128` | `0.108`, `0.5` | `0.074 + 0.55` |
| `3.0` | `saturated`, `156.25 Hz`, `1.00` | `0.908` | `0.554` | `0.752` | `0.838` | `0.564` | `0.461` | `0.263` | `0.531`, `3.0` | `0.072 + 0.56` |

## Diagnostic Findings (for P2 -> P3 Tuning)

1. **Silent floor at `0.5 spikes/ms`:** Matches Mazzoni et al. (2015) L1107–1118 (no usable proxy at `0.5 spikes/ms`).
2. **Poisson drive uniformity (`G2`):** At `1.5 spikes/ms` with uniform `amplitude=0.55` and no cortical OU noise, `E` cells fire (`active_fraction=0.80`) while `I` cells remain silent (`neg_GABA=0.000`). Differentiating `J_AMPA_th` (`0.55` E vs `0.95` I) and adding OU cortical noise (`tau=16 ms, sigma=0.25 mV`) is required before P3 scoring.
3. **S-GT1 lag difference (`G3`):** Under `hagen2016_cell("L23E")` `kernel_lfp`, optimal AMPA lag is `0–1 ms` rather than Mazzoni's `6 ms` dendritic delay, explaining why lag-optimized `AMPA` (`0.962`) and `sum_abs_I` (`0.838` at `3.0 spikes/ms`) outperform fixed-lag `RWS` (`tau_AMPA=6 ms`) on S-GT1. Full P3 evaluation requires either the Dryad/LFPy 3D reference or a dendritic-lag calibration.
