# JaxFNE v0.5.17 — Final P3 v2 Protocols (Owner Decision Packet)

**Status:** `UNSIGNED` (awaiting owner approval before any run on held-out seeds `20–24`).  
**Baseline:** `dev` (`_temp_v0517_p3_prep` from `a5470e64`).  
**Policy:** Seeds `20–24` remain untouched prior to signature. No observed pilot or P6 value is retrospectively preregistered. All historical failures and blocked reference-data criteria remain preserved.

---

## 1. Mejias et al. (2016) — Frozen P3 v2 Protocol (`seeds 20–24`)

### 1.1 Frozen Signal, Spectral, Burn-In, Normalization & DAI Semantics
- **Model & integration:** `build_mejias_original_rate_spec(two_area=True, s=0.05, gw=1.0, i_e=8.0)` (`OpenSourceBrain/MejiasEtAl2016` `fig2/3/5` parameters, `dt=0.2 ms`, `T_total=12.0 s`, `float32` across `20–24` + `float64` check on seed `20`).
- **Burn-in:** Discard first `2.0 s` (`10,000` steps); analyze `10.0 s` (`50,000` steps).
- **Area readout:** `v1_sig = 0.2 * V1_L23E + 0.8 * V1_L56E`, `v4_sig = 0.2 * V4_L23E + 0.8 * V4_L56E` (`eta=0.2`, `trialstat.m`).
- **Spectral estimation (`jaxfne.analysis.rate_welch_psd`):** `win_s=1.0 s` (`df=1.0 Hz`), Hann window, 50% overlap, mean-subtracted; evaluate both raw PSD and normalized band power (`band_power / total_power_1_100Hz`).
- **Granger & DAI semantics (`jaxfne.analysis.granger_spectral`, `var_companion_spectral_radius`, `safe_band_dai`):** Block-mean decimate `v1_sig, v4_sig` by `20x` (`dt_ds=4.0 ms`, `fs=250 Hz`), fit bivariate `VAR(12)` and verify `var_companion_spectral_radius < 1.0`, evaluate at frozen frequency vectors `FREQS_ALPHA_HZ = [6.0, 9.0, 12.0, 15.0, 18.0]` and `FREQS_GAMMA_HZ = [30.0, 40.0, 50.0, 60.0, 70.0]`, and average `DAI(f) = (GC_{V1->V4}(f) - GC_{V4->V1}(f)) / (GC_{V1->V4}(f) + GC_{V4->V1}(f))` over valid bins with denominator `>= DAI_DENOM_EPS = 1e-12` (`mDAI = (DAI_gamma - DAI_alpha) / 2`).

### 1.2 Seed-Level & Aggregate Acceptance Criteria
- `MEJ-P3-V2-FINITE`: `5/5` seeds (`20–24`) finite, non-negative, non-constant; seed `20` `float64` vs `float32` relative mean-rate diff `< 1e-3`.
- `MEJ-P3-V2-VAR-STABLE`: `5/5` seeds (`20–24`) satisfy `var_companion_spectral_radius < 1.0` and `n_valid_bins > 0` in both bands.
- `MEJ-P3-V2-SEED-LEVEL`: On `>= 4/5` individual seeds, normalized `L23` gamma fraction (`30–70 Hz`) > `L56` gamma fraction AND `L56` alpha fraction (`6–18 Hz`) > `L23` alpha fraction, AND `mDAI > 0`.
- `MEJ-P3-V2-AGGREGATE`: Mean across seeds `20–24` satisfies `mean(DAI_gamma) > 0`, `mean(DAI_alpha) < 0`, and `mean(mDAI) > 0`.
- `MEJ-P3-V2-30AREA` (**BLOCKED / PRESERVED FAIL**): 30-area `core-nets.org` FLN/SLN matrix remains login-walled; excluded from pass until owner supplies data.

---

## 2. Mazzoni et al. (2015) — Frozen P3 v2 Protocol (`seeds 20–24`)

### 2.1 Explicit Track Separation & Anti-Selection Rule
- **Track 1 — Surrogate Cable Qualification (`S-GT1a`, `S-GT1b`, `M-GT1`):** `emitter="lif"` + `kernel_lfp` (`Rm=20k/20k/30k`, `Ra=150/600/150`, `Cm=1/2/1`, `M-GT1` Table 4 homogeneous AMPA + perisomatic GABA), fit on seed `0`, evaluated on held-out seeds `20–24` (`T_s=1.2 s`, `dt=0.2 ms`, `burn_ms=100.0`).
- **Track 2 — Original Physical-Reference Reproduction (`BLOCKED`):** Dryad `dryad.j5r51` (`electrode_LFP15.out` `8,242,400` B, `lfp_15.1.out` `18,686,712` B, `20 kHz`) returns `HTTP 401/403` without interactive token. Track 2 stays `BLOCKED` until owner supplies files locally.
- **Identical-Input & Matched-Grid Timestep Sensitivity (`dt = 0.05, 0.1, 0.2 ms`):** Generate single fine (`dt=0.05 ms`) spike realizations (`fit` seed `0`, `test` seeds `20–24`), bin-sum identical spikes onto `0.05, 0.1, 0.2 ms` (equal spike totals verified), fit/predict `M3_K3`, project all LFPs onto the matched `0.2 ms` observation grid, and evaluate `evaluate_complex_cross_spectral_agreement(..., window_ms=204.8)` (`df ~ 4.88 Hz` invariant across `dt`). Also log `lif_network_dt_rate_diagnostic`. **Pre-execution diagnosis (dev seed `100`):** Native `_make_poisson_drive` injects exact physical rate `0.8248 / 0.8234 / 0.8261 mV/ms` (`1.5 * 0.55 = 0.825`). The prior `14.89 -> 38.85 -> 86.45 Hz` explosion (`5.81x`) was caused by `mazzoni2015_api` passing unscaled per-step `drive_i_mV=0.35` into `lif_step`'s per-step `Vd + I_mV` contract and omitting `t_ref_ms=2.0/1.0`. With ZOH-scaled `zoh_lif_drive_mV` + `t_ref_ms=2.0/1.0`, dev seed `100` stabilizes at `14.47 / 14.60 / 14.68 Hz` (`1.0145x` across `0.2 / 0.1 / 0.05 ms`). **Rule:** Never select a coarser `dt` merely for higher agreement.

### 2.2 Acceptance Criteria
- `MAZ-P3-V2-CABLE-SEED`: On `>= 4/5` seeds (`20–24`), `M3_K3` achieves `R^2 >= 0.90` (`S-GT1a`, `M-GT1`) and `>= 0.70` (`S-GT1b`) with `complex_corr_gamma >= 0.85` (using `window_ms=204.8`).
- `MAZ-P3-V2-CABLE-AGG`: Mean across seeds `20–24` satisfies the same thresholds AND matched-grid `lfp_vs_fine_r2` is monotonic (`dt=0.1 >= dt=0.2`).
- `MAZ-P3-V2-PRESERVED`: Report `6 ms` RWS lag mismatch and `S-GT1b` gamma phase residual without tuning; `MAZ-P3-V2-DRYAD` remains `BLOCKED`.

---

## 3. Lee, Pennartz & Mejias (2025) — Frozen P3 v2 Protocol (`seeds 20–24`)

### 3.1 Fixed-Point Consistency vs Predicted Stability vs Trajectory Outcomes
- **Track 1 — ReLU Stability (`verify_relu_stability_and_trajectory`):** On Stage-0 `(BU, TD)` contrasts and two mandatory negative controls (`W=[[1.5]]` continuous-unstable; `W=[[-2.5]], delay_steps=10` delay-unstable), separately record:
  1. Fixed-point KKT consistency (`active_set_consistent`),
  2. Predicted linear/delayed spectral stability (`continuous_max_real_eig`, `discrete_spectral_radius`, `delayed_spectral_radius`, `dynamically_stable`),
  3. Empirical perturbed trajectory outcome (`trajectory_converged` vs `trajectory_diverged_or_oscillated`).
  - Criterion `LEE-P3-V2-RELU`: All **predicted-stable** Stage-0 contrasts pass KKT consistency, Layer-2 stability, and Layer-3 trajectory convergence; both unstable negative controls (`W=[[1.5]]` and `W=[[-2.5]], delay_steps=10`) pass KKT consistency and are caught by Layer-2 and Layer-3; any unstable candidates or Layer-2/Layer-3 classification disagreements are preserved explicitly rather than treated as implementation failures.

### 3.2 Stage-1 Hebbian PC on Frozen Unseen Stimuli + Shuffled Controls
- **Track 2 — Stage-1 (`run_stage1_hebbian_pc_experiment`, seeds `20–24`):**
  - Freeze unseen evaluation set `X_test` per seed (`unseen_test_sha256` logged) from localized block-diagonal basis; train `W` (`rate_hebbian_weight_update`, `80` epochs) on `X_train`.
  - Compare 3 matched arms on frozen `X_test`: `hebbian`, `null_lr0` (`lr=0`), and `shuffled_learning` (strict cross-class derangement verified by `shuffled_same_class_collisions == 0`, `shuffled_fixed_points == 0`, `shuffled_pair_mean_cosine == 0.0`).
  - Run 4 interneuron silencing ablations (`Control`, `PV_off`, `SST_off`, `VIP_off`) on frozen `X_test`.
  - Criterion `LEE-P3-V2-HEBBIAN`: `>= 4/5` individual seeds AND 5-seed mean satisfy `unseen_mse_hebbian < unseen_mse_shuffled` and `unseen_mse_hebbian < unseen_mse_null_lr0`, with all 4 unseen ablations finite.
- **Track 3 — Open/Deferred (`PRESERVED FAIL`):** Exact Fig. 7 `173/512` stimulus amplitudes (`[135, 215]`) and full MNIST Stage-1 scale remain deferred unless authorized.

---

## 4. Capability Inventory & Warning Hygiene

- **Stable declared capability inventory (`jaxfne/public_surface.py`):** `406` declared entries (`PUBLIC_EXPORTS=209`) in **both** `base` (`399/406` available, `7` `viz` entries marked `available=False, optional_extra="viz"`, `viz_available=False`) and `viz` (`406/406` available, `viz_available=True`). Optional `[viz]` remains optional.
- **Warning hygiene (`scripts/export_dashboard_notebook.py`):** Removed blanket `PYTHONWARNINGS` suppression; `_sanitize_local_paths()` strips machine-local paths (`/home/...`, `/Users/...`) into `<venv>/site-packages/`, `<repo>/`, `<home>/` while preserving scientifically meaningful warnings.

---

---

## 5. Executed P3 v2 Held-Out Summary (`seeds 20–24`)

- **Frozen protocol commit:** `e512514e4a99bffea421289cddeaa90f25ae836e` · **Frozen runner commit:** `eb04756c1b66575e7fe027271a666ff38f5336fc`
- **All criteria evaluated as frozen without post hoc tuning or threshold edits.**

| Paper | Verdict | Passed Criteria (Seeds 20–24) | Preserved Blocked / Deferred | Receipt |
|---|---|---|---|---|
| **Mejias (2016)** | `local-two-area PASS; 30-area BLOCKED` | `FINITE` (`float64` diff `0.0`), `VAR-STABLE` (`5/5`), `SEED-LEVEL` (`5/5`), `AGGREGATE` (`DAI_gamma=+0.3565`, `DAI_alpha=-0.4712`, `mDAI=+0.4139`) | `MEJ-P3-V2-30AREA` (`BLOCKED`: `core-nets.org` login-walled) | `artifacts/etudes/papers/mejias2016/p3_v2/score_p3_v2.json` |
| **Mazzoni (2015)** | `surrogate-cable PASS; Dryad physical reference BLOCKED` | `CABLE-SEED` (`5/5`), `CABLE-AGG` (`S_GT1a=0.9822`, `S_GT1b=0.8088`, `M_GT1=0.9819`, `matched_grid_monotonic=True`, `lif_dt_rate_ratio=1.0064`) | `MAZ-P3-V2-DRYAD` (`BLOCKED`: `HTTP 401/403`); `6 ms` RWS lag & `S-GT1b` phase residual preserved | `artifacts/etudes/papers/mazzoni2015/p3_v2/score_p3_v2.json` |
| **Lee (2025)** | `Track1+Track2 PASS; full-scale MNIST/Fig7 DEFERRED` | `RELU` (`disagreements=0`, both unstable controls caught), `HEBBIAN` (`5/5`, `mean_hebbian=0.02618` vs `shuffled=0.03599` & `null=0.03432`) | `LEE-P3-V2-FULLSCALE` (`DEFERRED`: Fig. 7 `173/512` & full MNIST) | `artifacts/etudes/papers/lee2025/p3_v2/score_p3_v2.json` |

**Status:** Held-out `P3 v2` tracks executed under conditional owner authorization (`v0.5.17` main/PyPI release remains owner-held).
