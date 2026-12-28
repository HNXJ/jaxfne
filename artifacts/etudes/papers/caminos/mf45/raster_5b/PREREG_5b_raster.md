# CAMINOS Fig. 5B top — Spiking Raster Pre-run Freeze

**DRAFT, NOT OWNER-SIGNED.** Pre-run criteria frozen before running confirmation (`run_5b_raster.py`).
Prepared by: HN.

## Model & Reduced-System Parameters

Direct `jaxfne.emitters_adex.simulate_adex` implementation of the PLoS Comput Biol 2026
(Tahvili, Vinck, di Volo, doi:10.1371/journal.pcbi.1014378) reduced-system network matching
`artifacts/etudes/papers/caminos/mf45/run_mf45.py:reduced_params` and
`artifacts/etudes/papers/caminos/caminos_jax.py:PARAMS` (no oracle import).

| Parameter | Value | Source |
|---|---|---|
| Population sizes | `N_E = 8000`, `N_PV = 750`, `N_SOM = 750` (`N = 9500`) | Methods / `PARAMS` |
| Connectivity | Bernoulli `p = 0.07`, no autapses (`E->E`, `PV->PV`), no `PV->SOM` or `SOM->SOM` | Methods / `PARAMS` |
| Cell dynamics | AdEx (`C = 200 pF`, `gL = 10 nS`, `VT = -50 mV`, `Vreset = -65 mV`, `Tref = 5 ms`, `tau_w = 500 ms`, `Delta = 2 / 0.5 / 2 mV`) | Table 1 |
| Reduced overrides | `a = 0 nS`, `b = 0 pA` (all types), `E_L_SOM = -75 mV` (`E_L_E = E_L_PV = -65 mV`) | `run_mf45.py:reduced_params` |
| Synapses | Conductance, `decay="euler"`, `E_rev = (0, -80) mV`, `tau = (2, 8) ms`, `delay = 2 ms` (`20` steps) | Table 2 |
| Synaptic weights | `Q_EE = 2`, `Q_EPV = 3`, `Q_ESOM = 3`, `Q_PVE = 5`, `Q_PVPV = 5`, `Q_SOME = 5`, `Q_SOMPV = 5` nS | Table 2 |
| External drive | `Q(ext, PV) = 0`, `Q(ext, SOM) = 0`, `E` only: `560` sources at `nu_ext = 1.0 Hz` (`ext_lambda = 0.056` / step), `Q_ext = 2.5 nS`, `ext_delay = 20` steps | `reduced_params` / `PARAMS` |
| Numerics | `dt = 0.1 ms`, `float32`, CPU-only (`JAX_PLATFORMS=cpu`), `edge_delivery="event"` (`order_exact=True`) | Option 1 timing probe |

## Timing-Based Run Plan (Option 1)

From the `0.5 s` CPU timing probe (`N = 9500`, `6,237,013` edges, `5000` steps):
- `edge_delivery="event"`: `10.10 s` (incl. compile); `order_exact=True`, identical spike rates to `all_edges` (`74.54 s`).
- Extrapolating `T = 4.0 s × 4` runs exceeded the `4 min` CPU guard (`323.3 s`).
- Chosen duration: **`T = 2.0 s`** (`20,000` steps), burn-in **`0.5 s`**, analysis window **`1.5 s`** (`0.5–2.0 s`, ~50 cycles at 33.5 Hz).

Runs:
1. Confirmation seeds: `1, 2, 3` (`nu_ext = 1.0 Hz`, `delay = 2.0 ms`).
2. Negative control: `seed = 1`, `nu_ext = 0.0 Hz` (`drive = 0`), must fail `T1`.
3. Delay sensitivity (reported, non-scoring): `seed = 1`, `nu_ext = 1.0 Hz`, `delay = 0.1 ms` (1-step discrete floor, matching `caminos_jax.py:delay_steps` for `tau_d = 0`).

## Scoring Criteria

Population rates `r_E(t), r_PV(t), r_SOM(t)` are computed in `1.0 ms` bins over the analysis window
`[500, 2000) ms` (split into equal halves `h1 = [500, 1250) ms` and `h2 = [1250, 2000) ms`).

- **T1 (sustained oscillation in E, PV, SOM):** For each population, `std(h2) > 0.1 Hz` and
  `std(h2) >= 0.8 * std(h1)`, AND the E-population FFT power spectrum (mean-removed, DC excluded)
  has `peak_power / median_power >= 5.0`. (Raw `ptp(h1)`, `ptp(h2)`, and `ptp_ratio` are also reported.)
- **T2 (peak frequency):** E-population FFT peak frequency in **`[29.75, 40.25] Hz`**
  (matching `mf45/run_mf45.py:top_criteria`). PV and SOM peak frequencies are also reported.
- **T3 (PV leads SOM):** Cross-correlation of mean-removed `r_PV` and `r_SOM` over
  `[-period/2, +period/2]` (positive lag means `PV` leads `SOM`), passing iff `T1` and
  `0.0 < lag_ms < period_ms / 2.0`.

## Reported (Non-Scoring) Comparisons

- Analysis-window min, max, and mean rates (both `1.0 ms` and `5.0 ms` bins) for `E`, `PV`, `SOM`,
  compared against Fig. 5B readings from `CRITERIA_MF45_v2.md`:
  `E: 0.4–1.6 Hz`, `PV: 0.3–1.35 Hz`, `SOM: 2.7–9.4 Hz`, and frequency `33.5 Hz`.
- Note: A `0.5 s` CPU timing probe (initial transient only) observed mean rates
  `E = 13.020, PV = 23.627, SOM = 24.000 Hz`; whether this reflects initial transient or a
  spiking/mean-field discrepancy will be evaluated by the `2.0 s` confirmation runs.
