# JaxFNE Multiscale Propofol Programme — Response to Jason Sherfey (Emails 1 & 2)

**Scope & Disclaimers:** This report summarizes the completed JaxFNE v0.5.15+ programme addressing both of Jason Sherfey's emails. All macaque propofol simulations are exploratory computational modeling only; no clinical dosing optimization or monkey-to-human translation is claimed, and no external email or co-authorship commitment is made herein.

---

## 1. Response to Email 1 (Architecture, Extensibility & Researcher-Facing Manuscript)

1. **General-Purpose H-State Multiscale Foundations (`jaxfne.multiscale`):**
   - `ChannelSpec`, `CustomPopulationSpec`, `build_conductance_cell_step`, and `step_kinetic_synapse` enable custom Hodgkin–Huxley channels and kinetic synapses in pure JAX without modifying package internals (`examples/hstate_public_api_extensions.py` + `tests/test_unseen_public_api_model.py`).
   - `CompartmentPKParams` / `step_compartment_pk` and `hill_occupancy` implement modular RK4 pharmacokinetics and Hill pharmacodynamics.
   - `SubsystemNode`, `CouplingEdge`, and `simulate_coupled_system(..., strict_units=True)` enforce unit-label consistency, exact integer multirate substeps, and ring-buffered delayed bidirectional coupling.
   - `conserved_dipole_sources`, `laminar_csd_from_dipole`, `population_dipole_from_psp`, `combine_multiscale_eeg`, and `onesided_psd_and_bandpower` separate multi-compartment dipolar sources from neural-mass dipole proxies with Parseval-exact spectral normalization.
2. **80-Cell Flagship & Three-Cell Motif (`examples/propofol_multiscale_flagship.py`, `examples/propofol_three_cell_motif_tutorial.py`):**
   - Preserves the 3-cell TC–RE–PY motif as a minimal tutorial while qualifying the 80-cell population (20 TC + 20 RE + 40 2-comp PY) <-> 4-region Jansen–Rit flagship across `dt_micro in {0.2, 0.1, 0.05, 0.025} ms` (`12.0 Hz` alpha peak, `274x–1,038x` alpha surge; `392x` at `dt = 0.025 ms`; `202x` separation against firing-restored `+45 uA/cm^2` no-$I_T/I_h$ control at `dt = 0.2 ms`).
3. **Researcher-Facing Manuscript (`JaxFNE_Main.pdf`, `JaxFNE_Supplement.pdf`):**
   - Restructured around Configure -> Construct -> Simulate -> Field Predict -> Infer, removing internal verification jargon and integrating the new literature replications and macaque multiscale results.

---

## 2. Response to Email 2 (Soplata 2017, Liang 2015 PK–NMM & Macaque Empirical Programme)

1. **Independent Replication of Soplata et al. (2017) (`artifacts/etudes/papers/soplata2017/`):**
   - Faithful `L0_literal` (`.mech` + `dt = 0.01 ms` Forward Euler, `N_TC = 50, N_RE = 50`) and `L1_clean` (`F = 96485.3`, `E_AMPA = 0 mV`, no `RE->RE` autapses) lineages.
   - **Fig. 2 & Fig. 6 (`spm = 1..8`):** Silent baseline (`spm=1`, `alpha_power = 1.23e-4 mV^2`) -> sustained alpha (`10.4 -> 11.2 Hz`) -> monotonic slowing (`10.6 -> 9.8 -> 8.6 -> 7.8 -> 7.0 Hz`, within `0.8 Hz` of published `[7, 11, 12, 11, 9, 8, 7.5, 7.0] Hz`, collapsing at `spm >= 7`).
   - **Fig. 3–4 (`9 x 11` `(g_H, I_app)` planes):** `0/99` (`spm=1`) -> `14/99` (`spm=2`) -> `23/99` (`spm=3`, `max g_H = 0.0266 mS/cm^2`).
   - **Fig. 7–8 (`11 s` triple-switch PAC):** Trough-max (`DOWN 8.07 > UP 3.83 mV`, `2.11x`, `MI = 0.1069`) reverses to peak-max (`UP 20.58 > DOWN 3.19 mV`, `6.45x`, `MI = 0.1397`), with `125.6°` drive-referenced circular-mean reversal (modal bin shifts `20°` near the `-pi/2` square-wave edge).
   - Dashboard notebook: `dashboard/notebooks/soplata-2017.html`.

2. **Independent Replication of Liang et al. (2015) PK–NMM (`artifacts/etudes/papers/liang2015_pknmm/`):**
   - Reuses `jaxfne.multiscale.pkpd.CompartmentPKParams` / `step_compartment_pk` across all 9 Table 2–3 covariate sets.
   - Reproduces `C_eff` peaks (`3.92–5.46 ug/mL`), peak-normalized `lambda = 1.49` (by construction), and smooth upper-branch tracking (`h_e^0: -50.28 -> -57.06 mV`).
   - **Preserved Unresolved Failure:** Under literal `S1 Eqs. 11–22` adiabatic elimination (`alpha_noise = 0.01`), white-noise increments keep `sEEG` permutation entropy flat at `0.932 / 0.933 / 0.934` (Conscious / Unconscious / Recovery) rather than dropping to `0.93 / 0.80 / 0.89`.
   - Dashboard notebook: `dashboard/notebooks/liang-2015-pknmm.html`.

3. **Unified H-State Exploratory Macaque Composition (`artifacts/etudes/papers/propofol_macaque_multiscale/`):**
   - **Epistemic Scope (Q1):** Exploratory mechanistic reconstruction (`M1..M5`), nominal-parameter local sensitivity on `NHP1` (not an optimized parameter fit), and out-of-protocol literature benchmark check on `NHP2` (not raw-data validation); PK uses weight-scaled human Schnider constants (`k21 = 1.29/18.9/60.0 s^-1`).
   - Composes `pkpd` (`dt = 1.0 ms`), `soplata_tc` (`dt = 0.01 ms`, 100 substeps/ms), and 4-region macaque `cortical_nmm` (`PFC, FEF, PPC, STG`, `dt = 0.5 ms`) in one `simulate_coupled_system(..., strict_units=True)` graph with `8 ms` bidirectional delays.
   - **5-Model Ablation (`M1..M5`, Awake `C_e = 0` vs Clamped LOC `C_e = 3.4 ug/mL`, Q4 Regime Scope):**
     - `M1_tc_only`: `TC peak = 20.7 Hz`, cortical module absent.
     - `M2_nmm_only` / `M3_pknmm` (identical under clamped `C_e`): `cort_rate 3.98 -> 2.44 Hz`, `tau_ratio = 1.07x`, TC module absent.
     - `M4_unidirectional`: `cort_rate 3.98 -> 2.54 Hz`, `tau_ratio = 1.06x`, `TC peak = 20.7 Hz`.
     - `M5_bidirectional`: `cort_rate 3.98 -> 2.54 Hz`, `tau_ratio = 1.16x` (single seed; `tau_e, tau_i` scale with `1+0.95(lambda-1)` by construction), `TC peak = 11.3 Hz` (`0.67 Hz` bin; `TC rate = 21.3 Hz` unchanged).
     - **Matched-DC Control:** Setting `i_app_tc_base = 0.309 uA/cm^2` in unidirectional `M4` reproduces `TC peak = 11.3 Hz` (`alpha_frac = 0.578`), proving the peak shift is driven by the `~0.06 uA/cm^2` mean depolarizing bias rather than requiring closed-loop oscillatory feedback.
   - **NHP1 Sensitivity & NHP2 Literature Benchmark Errors / Uncertainty (Q5):**
     - Whitened `3 x 4` log-parameter sensitivity at `C_e = 3.4 ug/mL` (excluding quantized FFT bin) has `cond(J_w) = 122.8` (`svals = [57.19, 18.07, 0.466]`, rank `<= 3` for 4 parameters); no observation-noise covariance was fit, so parameter SEs are not reported.
     - `NHP2` (`C_e = 2.6 ug/mL`, 3-seed `mean ± sd`): `cort_rate = 2.759 ± 0.021 Hz` (`+175.9%` vs Xiong 2024 cohort `~1.0 Hz`; awake model `3.98` vs `6–8 Hz`, quasi-static floor `2.25 Hz` at `C_e=12`), `var1_tau_ratio = 1.143 ± 0.063x` (`-42.8%` vs Eisen 2024 DeLASE `~2.0x`), `log10_sw_ratio = 0.078 ± 0.024` (qualitative `>0`), `tc_alpha_peak = 11.3 Hz` (`0.67 Hz` bin; no NHP thalamus recordings).
   - **Continuous IV Compression (Q3), Laminar Dimensions (Q2) & Negative Results:**
     - `450x` rapid-sweep 12 s induction-recovery (`3.98 -> 2.21 -> 3.63 Hz`, LOC at `C_e ~ 8–11.2 ug/mL`, `max_abs_ascending_lag = 0.228 Hz`, `max_abs_descending_lag = 0.381 Hz` vs 5-point quasi-static `M5`) shrinks `tau_PK/tau_neural` by `450x` and is a non-adiabatic visualization, not equivalent to real-time 90-min induction-recovery.
     - `dt_tc` convergence (`0.01` vs `0.005 ms`, `10+10`): `cort_rate 2.526 -> 2.525 Hz`, `tc_rate 20.00 -> 21.14 Hz`, `tc_peak 11.43 -> 11.43 Hz`, `tau 0.0302 -> 0.0300 s`; `laminar_potential_units = "V"`, `laminar_field_units = "V/m"`, `laminar_csd_source_units = "A/m^3"` (TC enters as a balanced proxy dipole; scalp EEG shows no alpha surge `1.03–1.05x`).
     - Oddball `82 -> 40 Hz` high-gamma shift (Xiong 2024) is absent without explicit oddball circuitry.
   - Dashboard notebook: `dashboard/notebooks/propofol-macaque-multiscale.html`.

4. **7-Item Empirical Data Request Gap List (Aligned with `DATA_PROVENANCE.md` for `ekmiller@mit.edu` / André Bastos / Jason Sherfey):**
   1. Raw continuous & trial-level electrophysiology (LFP, MUA, sorted units) across all 21 Eisen/Bastos sessions (256-ch Utah arrays) and 8 Xiong sessions (16-ch laminar U-probes + 64-ch Utah arrays) in NWB/DANDI format (beyond Figshare `26980630.v1` `TFR_all.mat` and Zenodo `11167883`/`11168145`).
   2. Measured plasma/effect-site propofol assays (or NHP-specific PK parameters), since NHP 1 and NHP 2 required 2–4x different mg/kg/min doses (`0.58/0.32` vs `0.285/0.075`) and neither paper measured blood propofol.
   3. Per-session LOC/ROC timestamps, infusion pump logs, and physiological vitals (HR, SpO2, etCO2, BP, pupil/eyelid traces).
   4. Canonical-band baseline PSD tables, LFP–LFP coherence, and spectral Granger causality stratified by area and cortical layer (`L2/3, L4, L5/6`).
   5. Thalamic recordings (if any exist in unpublished sessions) to directly constrain thalamocortical coupling.
   6. Putative E vs I cell-type waveforms/classifications for single units.
   7. Exact numeric summary arrays underlying figure-only plots (per-area DeLASE `Re(lambda)` in `s^-1`, band probability masses, tone-puff decay constants) if raw data transfer is delayed.
