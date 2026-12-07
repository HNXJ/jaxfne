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

## Held-Out Nested Current-to-Field Transfer Analysis (`M0 / M1 / M2`)

Evaluated on a strictly disjoint held-out trajectory (`seed=99` after fitting on `seed=0`, `N_E=400, N_I=100`, `T=1.2 s`, `dt=0.2 ms`, `1.5 spikes/ms`, pilot bias `drive_e=0.0, drive_i=0.35 mV` giving `E ~0.03 Hz, I ~74.2 Hz`; `100 ms` burn-in + `50 ms` edge discard) under two **substitute cable benchmarks** (explicitly distinct from Mazzoni's 3D LFPy ground truth):

- **S-GT1a (Standard Hagen `L23E` cable):** `cm=1.0 uF/cm^2`, `ra=150 ohm cm`, apical AMPA `0..280 um` vs somatic/basal GABA `300..max um`.
- **S-GT1b (Distal-filtered cable sensitivity):** `cm=2.0 uF/cm^2`, `ra=600 ohm cm`, distal apical AMPA `0..120 um`.

| Benchmark | Model | Held-out $R^2$ | NRMSE | Latency err (ms) | Gamma phase err (deg) | $\log_{10}$ PSD MAE (dec) | PSD corr |
|---|---|---|---|---|---|---|---|
| `S-GT1a` | `RWS` ($\alpha=1.65, \tau_A=6$) | `0.529` | `0.0369` | `0.233` | `9.78` | `0.416` | `0.961` |
| `S-GT1a` | `M0` (instantaneous sum) | `0.531` | `0.0368` | `0.233` | `9.53` | `0.418` | `0.997` |
| `S-GT1a` | `M1` (receptor amp + delay) | `0.531` | `0.0368` | `0.233` | `11.02` | `0.424` | `0.959` |
| `S-GT1a` | `M2` (causal FIR kernels) | `0.985` | `0.0066` | `0.000` | `6.18` | `0.092` | `0.991` |
| `S-GT1b` | `RWS` ($\alpha=1.65, \tau_A=6$) | `0.125` | `0.0252` | `0.067` | `39.58` | `1.216` | `0.795` |
| `S-GT1b` | `M0` (instantaneous sum) | `0.134` | `0.0250` | `0.067` | `41.38` | `1.170` | `0.813` |
| `S-GT1b` | `M1` (receptor amp + delay) | `0.515` | `0.0186` | `0.000` | `25.12` | `0.765` | `0.776` |
| `S-GT1b` | `M2` (causal FIR kernels) | `0.815` | `0.0111` | `0.000` | `23.35` | `0.298` | `0.865` |

**Scientific takeaway:** `M0` and `M1` can match slow/in-phase amplitude envelopes (`PSD corr = 0.81–0.997`), but because passive-cable transmembrane return currents act as band-pass/high-pass temporal filters of synaptic currents, `M0`/`M1` leave `0.42–1.17` decades of spectral MAE and `25–41 deg` gamma phase error under distal electrotonic filtering (`S-GT1b`). Compartment-specific temporal transfer kernels (`M2`) reduce spectral MAE to `0.09–0.30` decades and raise held-out $R^2$ to `0.815–0.985`.

## Physically Constrained Cable Modal Reduction (`M3`: $H(\omega) = L(G + i\omega C)^{-1} B$)

1. **Exact modal spectrum & Gram-matrix $H_2$ accounting (`cable_modal_decomposition`, `exact_h2_truncation_metrics`):**
   - Uniform charging mode $u_0$ has residue norm `5.28e-18` (`S-GT1a`) and `1.23e-18` (`S-GT1b`), proving zero LFP for uniform synaptic density.
   - Because modal residues are non-orthogonal, exact $H_2$ accounting uses the full Gram matrix $\|H_S\|_{H_2}^2 = \sum_{j,k \in S} \mathrm{tr}(R_j^\top R_k)/(\mu_j + \mu_k)$ (verified `< 1%` against numerical frequency quadrature in `test_exact_h2_gram_matches_frequency_quadrature`):
     - `S-GT1a` ($\tau_{1..3} = 0.477, 0.133, 0.166\text{ ms}$): `K=1` `74.83%` (`diag 72.84%`, $\varepsilon_{H_2}=0.502$), `K=2` `95.23%` (`diag 88.72%`, $\varepsilon_{H_2}=0.219$), `K=3` **`97.81%`** (`diag 98.06%`, $\varepsilon_{H_2}=0.148$).
     - `S-GT1b` ($\tau_{1..3} = 3.563, 1.297, 1.041\text{ ms}$): `K=1` `60.69%` (`diag 82.34%`, destructive cross-terms, $\varepsilon_{H_2}=0.627$), `K=2` `88.71%` (`diag 90.51%`, $\varepsilon_{H_2}=0.336$), `K=3` **`97.44%`** (`diag 98.63%`, $\varepsilon_{H_2}=0.160$).
2. **Multi-seed held-out comparison (`seeds 99, 100, 101`, fit on `seed 0`, mean ± SD):**

| Regime | Benchmark | Model (`params/depth`) | Held-out $R^2$ | Gamma phase err (deg) | $\log_{10}$ PSD MAE | PSD corr |
|---|---|---|---|---|---|---|
| `1.5 spikes/ms` (`drive_i=0.35`) | `S-GT1a` | `M2` (`163`) | `0.984 ± 0.0005` | `6.80 ± 0.49` | `0.092 ± 0.003` | `0.989` |
| `1.5 spikes/ms` (`drive_i=0.35`) | `S-GT1a` | `M3_K2` (`5`) | `0.964 ± 0.0015` | **`1.03 ± 0.12`** | **`0.050 ± 0.0004`** | `0.999` |
| `1.5 spikes/ms` (`drive_i=0.35`) | `S-GT1a` | `M3_K3` (`7`) | `0.982 ± 0.0002` | `2.48 ± 0.60` | `0.099 ± 0.001` | `0.997` |
| `1.5 spikes/ms` (`drive_i=0.35`) | `S-GT1b` | `M2` (`163`) | `0.809 ± 0.0047` | `24.35 ± 0.71` | `0.302 ± 0.003` | `0.874` |
| `1.5 spikes/ms` (`drive_i=0.35`) | `S-GT1b` | `M3_K3` (`7`) | `0.807 ± 0.0024` | **`21.93 ± 0.50`** | **`0.284 ± 0.007`** | `0.896` |
| `3.0 spikes/ms` (`unbiased`) | `S-GT1b` | `M1` / `M2` | `0.622` / `0.856` | `33.13` / `22.81` | `0.706` / `0.299` | `0.692` / `0.703` |
| `3.0 spikes/ms` (`unbiased`) | `S-GT1b` | `M3_K3` (`7`) | **`0.854 ± 0.0062`** | **`21.59 ± 3.37`** | **`0.291 ± 0.028`** | **`0.726`** |

**Conclusion:** Just `K=2–3` physical cable modes (`5–7` parameters/depth vs `163` in `M2`) match or outperform empirical FIR `M2` on both amplitude $R^2$ and gamma phase/spectral fidelity across both dynamical regimes and cable morphologies. Remaining `~22 deg` distal gamma phase error in `S-GT1b` reflects synaptic-current discretization (`TAU_AMPA/GABA` vs exact spike-kernel `expm`), not FIR truncation.
