# JaxFNE Multiscale Propofol Programme — Response to Jason Sherfey (Emails 1 & 2)

**Scope & Disclaimers:** This report summarizes the completed JaxFNE v0.5.15+ programme addressing both of Jason Sherfey's emails. All macaque propofol simulations are exploratory computational modeling only; no clinical dosing optimization or monkey-to-human translation is claimed, and no external email or co-authorship commitment is made herein.

---

## 1. Response to Email 1 (Architecture, Extensibility & Researcher-Facing Manuscript)

1. **General-Purpose H-State Multiscale Foundations (`jaxfne.multiscale`):**
   - `ChannelSpec`, `CustomPopulationSpec`, `build_conductance_cell_step`, and `step_kinetic_synapse` enable custom Hodgkin–Huxley channels and kinetic synapses in pure JAX without modifying package internals (`examples/hstate_public_api_extensions.py` + `tests/test_unseen_public_api_model.py`).
   - `CompartmentPKParams` / `step_compartment_pk` and `hill_occupancy` implement modular RK4 pharmacokinetics and Hill pharmacodynamics.
   - `SubsystemNode`, `CouplingEdge`, and `simulate_coupled_system(..., strict_units=True)` enforce dimensional compatibility, exact integer multirate substeps, and ring-buffered delayed bidirectional coupling.
   - `conserved_dipole_sources`, `laminar_csd_from_dipole`, `population_dipole_from_psp`, `combine_multiscale_eeg`, and `onesided_psd_and_bandpower` separate physical dipolar sources from neural-mass dipole proxies with Parseval-exact spectral normalization.
2. **80-Cell Flagship & Three-Cell Motif (`examples/propofol_multiscale_flagship.py`, `examples/propofol_three_cell_motif_tutorial.py`):**
   - Preserves the 3-cell TC–RE–PY motif as a minimal tutorial while qualifying the 80-cell population (20 TC + 20 RE + 40 2-comp PY) <-> 4-region Jansen–Rit flagship across `dt_micro in {0.2, 0.1, 0.05, 0.025} ms` (`12.0 Hz` alpha peak, `202x` separation against rate-matched `+45 uA/cm^2` no-$I_T/I_h$ control).
3. **Researcher-Facing Manuscript (`JaxFNE_Main.pdf`, `JaxFNE_Supplement.pdf`):**
   - Restructured around Configure -> Construct -> Simulate -> Field Predict -> Infer, removing internal verification jargon and integrating the new literature replications and macaque multiscale results.

---

## 2. Response to Email 2 (Soplata 2017, Liang 2015 PK–NMM & Macaque Empirical Programme)

1. **Independent Replication of Soplata et al. (2017) (`artifacts/etudes/papers/soplata2017/`):**
   - Faithful `L0_literal` (`.mech` + `dt = 0.01 ms` Forward Euler, `N_TC = 50, N_RE = 50`) and `L1_clean` (`F = 96485.3`, `E_AMPA = 0 mV`, no `RE->RE` autapses) lineages.
   - **Fig. 2 & Fig. 6 (`spm = 1..8`):** Silent baseline (`spm=1`, `alpha_power = 1.23e-4 mV^2`) -> sustained alpha (`10.4 -> 11.2 Hz`) -> monotonic slowing (`10.6 -> 9.8 -> 8.6 -> 7.8 -> 7.0 Hz`), closely matching published `[7, 11, 12, 11, 9, 8, 7.5, 7.0] Hz`.
   - **Fig. 3–4 (`9 x 11` `(g_H, I_app)` planes):** `0/99` (`spm=1`) -> `14/99` (`spm=2`) -> `23/99` (`spm=3`, `max g_H = 0.0266 mS/cm^2`).
   - **Fig. 7–8 (`11 s` triple-switch PAC):** Trough-max (`DOWN 8.07 > UP 3.83 mV`, `2.11x`, `MI = 0.1069`) reverses to peak-max (`UP 20.58 > DOWN 3.19 mV`, `6.45x`, `MI = 0.1397`), with `125.6°` circular-mean SWO phase reversal.
   - Dashboard notebook: `dashboard/notebooks/soplata-2017.html`.

2. **Independent Replication of Liang et al. (2015) PK–NMM (`artifacts/etudes/papers/liang2015_pknmm/`):**
   - Reuses `jaxfne.multiscale.pkpd.CompartmentPKParams` / `step_compartment_pk` across all 9 Table 2–3 volunteers.
   - Reproduces `C_eff` peaks (`3.92–5.46 ug/mL`), Eq. (4) weight collapse onto `lambda_peak = 1.49` (`0.0` spread across `60–120 kg`), and smooth upper-branch tracking (`h_e^0: -50.28 -> -57.06 mV`).
   - **Preserved Negative Result:** Under literal `S1 Eqs. 11–22` adiabatic elimination (`alpha_noise = 0.01`), white-noise increments keep `sEEG` permutation entropy flat at `0.932 / 0.933 / 0.934` (Conscious / Unconscious / Recovery) rather than dropping to `0.93 / 0.80 / 0.89`, confirming Liang et al.'s noted absence of thalamocortical alpha loops.
   - Dashboard notebook: `dashboard/notebooks/liang-2015-pknmm.html`.

3. **Unified H-State Bidirectional Macaque Composition (`artifacts/etudes/papers/propofol_macaque_multiscale/`):**
   - **Epistemic Scope (Q1):** Exploratory mechanistic reconstruction (`M1..M5`), nominal-parameter local sensitivity on `NHP1` (not an optimized parameter fit), and out-of-protocol literature benchmark check on `NHP2` (not raw-data validation).
   - Composes `pkpd` (`dt = 1.0 ms`), `soplata_tc` (`dt = 0.01 ms`, 100 substeps/ms), and 4-region macaque `cortical_nmm` (`PFC, FEF, PPC, STG`, `dt = 0.5 ms`) in one `simulate_coupled_system(..., strict_units=True)` graph with `8 ms` bidirectional delays.
   - **5-Model Ablation (`M1..M5`, Awake `C_e = 0` vs LOC `C_e = 3.4 ug/mL`, Q4 Regime Scope):**
     - `M1_tc_only`: `TC peak = 20.67 Hz`, no cortical rate.
     - `M2_nmm_only` / `M3_pknmm`: `cort_rate 3.98 -> 2.44 Hz`, `tau_ratio = 1.07x`, no TC alpha (`1.33 Hz`).
     - `M4_unidirectional`: `cort_rate 3.98 -> 2.54 Hz`, `tau_ratio = 1.05x`, `TC peak = 20.67 Hz`.
     - `M5_bidirectional`: `cort_rate 3.98 -> 2.54 Hz`, **`tau_ratio = 1.16x`**, and **`TC peak = 11.33 Hz`**. This alpha shift and slowing increase are specific to this coupled parameter configuration and operating point (`i_app_tc_base=0.25`, `g_h=0.0032`, `C_e=3.4`); standalone Soplata TC–RE (`M1`) independently generates `10.4–11.2 Hz` alpha under direct tonic drive (`I_app=0.30, spm=2–3`).
   - **NHP1 Sensitivity & NHP2 Literature Benchmark Errors / Uncertainty (Q5):**
     - Single-epoch `NHP1` FIM (`cond = 3,574.4`, singular values `[23.07, 1.50, 0.275, 0.0065]`) constrains `nmm_lambda_max_add` (`SE = 0.0435`) while leaving `ec50_ug_ml` (`SE = 32.91`) and `tc_to_cort_gain` (`SE = 151.42`) non-identifiable (linearized parameter-propagated intervals diverge).
     - `NHP2` (`C_e = 2.6 ug/mL`, 3-seed `mean ± sd`): `cort_rate = 2.760 ± 0.022 Hz` (`+1.760 Hz / +176.0%` vs Xiong 2024 cohort `~1.0 Hz`), `var1_tau_ratio = 1.148 ± 0.057x` (`-0.852x / -42.6%` vs Eisen 2024 DeLASE `~2.0x`), `log10_sw_ratio = 0.078 ± 0.023` (qualitative `>0`; numeric ratio unpublished), `tc_alpha_peak = 11.333 ± 0.000 Hz` (Soplata/frontal reference; no thalamic recordings in Xiong/Eisen 2024).
   - **Continuous IV Compression (Q3), Laminar Dimensions (Q2) & Convergence:**
     - `450x` rapid-sweep 12 s induction-recovery (`3.98 -> 2.21 -> 3.88 Hz`, `max_abs_ascending_lag = 0.388 Hz`, `max_abs_descending_lag = 0.166 Hz` vs 5-point quasi-static `M5`) shrinks `tau_PK/tau_neural` by `450x` and is a non-adiabatic visualization, not equivalent to real-time 90-min induction-recovery.
     - `dt_tc` convergence (`0.06%` rate, `0.90%` `tau`), `parseval_rel_err <= 2.68e-16`, `laminar_potential_units = "V"`, `laminar_field_units = "V/m"`, `laminar_csd_source_units = "A/m^3"`.
   - **Preserved Negative Results:** Oddball `82 -> 40 Hz` high-gamma shift (Xiong 2024) is not reproduced without explicit oddball circuitry.
   - Dashboard notebook: `dashboard/notebooks/propofol-macaque-multiscale.html`.

4. **7-Item Empirical Data Request Gap List (for `ekmiller@mit.edu` / Public Archive Follow-Up):**
   1. Raw/trial-level macaque LFP & spike trains for `NHP1` & `NHP2` (Eisen et al. 2024, `ekmiller@mit.edu`) beyond the published `TFR_all.mat` summary.
   2. Exact propofol plasma/effect-site measurements or macaque 3-compartment PK constants (currently approximated by allometric weight scaling of Schnider PK).
   3. Exact laminar electrode geometry & cortical depths (`PFC`, `FEF`, `PPC`, `STG/Tpt`) for volumetric CSD alignment.
   4. Session-aligned behavioral LOC/ROC timestamps at sub-minute resolution.
   5. Single-trial oddball tone timestamps (`Xiong et al. 2024`, Figshare `26980630.v1`) for `82 -> 40 Hz` gamma-shift modeling.
   6. Raw `DeLASE` instability curves `lambda_max(t)` aligned to infusion rate (`Eisen et al. 2024`, Zenodo `11167883` / `11168145`) for direct time-series FIM calibration.
   7. Macaque skull/scalp conductivity & head-surface sensor coordinates for physical EEG forward validation.
