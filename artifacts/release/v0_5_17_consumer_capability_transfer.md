# JaxFNE `v0.5.17` Consumer Capability Transfer (Fixation GLO & LANSA)

- **Date:** 2026-12-16
- **Source Repository:** `HNXJ/jaxfne` (`dev`, `v0.5.17` release-qualification lineage)
- **Consumed Held-Out Seeds:** `20–24` (do not treat as fresh in future protocols)
- **Boundary:** Scoped P3 v2 passes are **not** complete original-publication reproductions; all blocked/deferred components remain explicitly preserved.

---

## 1. Transfer to Fixation GLO (`HNXJ/jaxfne-research`)

### 1.1 Mejias et al. (2016) — Frequency-Dependent Hierarchical Communication
- **Qualified Entrypoint:** `artifacts/etudes/papers/mejias2016/mejias2016_api.py` (`build_mejias_original_rate_spec`, `var_companion_spectral_radius`, `safe_band_dai`, `FREQS_ALPHA_HZ=(6,9,12,15,18)`, `FREQS_GAMMA_HZ=(30,40,50,60,70)`, `DAI_DENOM_EPS=1e-12`).
- **Held-Out Results (`seeds 20–24`, `score_p3_v2.json`):**
  - `5/5` seeds pass (`MEJ-P3-V2-VAR-STABLE` `True`, `VAR(12)` companion spectral radius `< 1.0` on all 5 seeds).
  - Aggregate: `mean_dai_gamma = +0.356491` (preferentially feedforward), `mean_dai_alpha = -0.471234` (preferentially feedback), `mean_mdai = +0.413863`.
- **Scientific Caveats for Fixation GLO:**
  - Granger directionality (`DAI`) is a statistical measure of predictive dependence, **not** independently sufficient evidence of causal synaptic transmission; mechanistic attribution requires known connectivity and perturbation interventions.
  - The 30-area `core-nets.org` FLN/SLN matrix remains `BLOCKED` (login-walled).

### 1.2 Lee, Pennartz & Mejias (2025) — ReLU Stability & Stimulus-Specific Hebbian Learning
- **Qualified Entrypoints:** `artifacts/etudes/papers/lee2025/lee2025_motif_check.py` (`verify_relu_stability_and_trajectory`, `run_stage1_hebbian_pc_experiment`, `_strict_cross_class_derangement`).
- **Held-Out Results (`seeds 20–24`, `score_p3_v2.json`):**
  - **Track 1 (3-layer ReLU stability):** Fixed-point KKT consistency, linear/delayed spectral stability, and empirical perturbed trajectory outcomes separated cleanly (`n_classification_disagreements = 0`); both continuous-unstable (`W=[[1.5]]`) and delay-unstable (`W=[[-2.5]], delay_steps=10`) negative controls caught.
  - **Track 2 (`CoCoPC` Stage-1 Hebbian PC):** `5/5` seeds pass on frozen unseen `X_test`: `mean_unseen_mse_hebbian = 0.026176` vs `mean_unseen_mse_null_lr0 = 0.034321` (`-23.7%`) and `mean_unseen_mse_shuffled = 0.035992` (`-27.3%`, strict cross-class derangement with `0` collisions); all 4 unseen interneuron ablations (`Control`, `PV_off`, `SST_off`, `VIP_off`) finite.
- **Scientific Caveats for Fixation GLO:**
  - Stimulus-specific reconstruction on static feature patterns does **not** automatically transfer to temporal sequence prediction; Fixation GLO must test sequence-transition learning explicitly rather than assuming static-to-temporal transfer.
  - Stage-0 `173/512` (`[135, 215]`) stimulus amplitudes and full MNIST Stage-1 scale remain `DEFERRED`.

---

## 2. Transfer to LANSA (`HNXJ/jaxfne-research`) & All Spiking Consumers

### 2.1 Mazzoni et al. (2015) — Cable-to-LFP Transfer & ZOH LIF Tonic-Drive Qualification
- **Qualified Entrypoints:** `artifacts/etudes/papers/mazzoni2015/mazzoni2015_api.py` (`zoh_lif_drive_mV`, `build_spec(..., drive_i_mV_per_ms=..., dt_ms=...)`, `build_cable_operators`, `fit_m3_modal_transfer`, `predict_m3_modal_transfer`, `evaluate_complex_cross_spectral_agreement`, `evaluate_timestep_sensitivity_matched_grid`) and `examples/09_lif_timestep_drive_diagnostic.py`.
- **Held-Out Results (`seeds 20–24`, `score_p3_v2.json`):**
  - `5/5` seeds pass on `M3_K3` surrogate cable transfer: `S-GT1a R^2 = 0.982241`, `S-GT1b R^2 = 0.808799`, `M-GT1 R^2 = 0.981888`.
  - Matched-grid `dt` convergence is monotonic (`0.1 ms` >= `0.2 ms` against `0.05 ms` reference).
  - ZOH LIF drive repair (`I_step = u * tau_m * (1 - exp(-dt / tau_m))` + hard `t_ref_ms`) reduced firing-rate timestep variation from `5.79x` (`14.93 -> 86.46 Hz`) to `1.0064x` on held-out seed `20`.
- **Targeted LIF Consumer Audit:**
  - Across all non-test `.py` consumers in `jaxfne/`, `examples/`, and `artifacts/etudes/papers/`, `mazzoni2015` was the sole consumer passing nonzero constant `drive` without ZOH scaling (`brunel2000`, `potjans2014`, `mejias2016`, `pcl/port/run_tuning.py`, `b1_harness.py`, `score_emitter_checks.py` all use `drive=0.0` + event/Poisson drives).
  - **Core Hazard:** `jaxfne/emitters_lif.py:507` (`LIF_DEFAULT_DRIVE_MV = 3.0`) injects `3.0 mV/step` whenever `drive=` is omitted on `emitter="lif"`. Always declare `drive=0.0` or ZOH-scaled `zoh_lif_drive_mV(...)` explicitly.
- **Scientific Caveats for LANSA:**
  - `S-GT1` / `M-GT1` are surrogate cable kernels; Dryad `dryad.j5r51` 3D LFPy physical reference remains `BLOCKED` (`HTTP 401/403`), and the `6 ms` RWS lag mismatch and `S-GT1b` gamma phase residual are preserved without tuning.
