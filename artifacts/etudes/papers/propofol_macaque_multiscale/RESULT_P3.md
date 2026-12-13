# Result Summary: Unified H-State Macaque Propofol Multiscale Programme (B3)

- **Receipt:** `results/propofol_macaque_receipts.json` (`352.3 s` GPU, `strict_units=True`, `delay_ms=8`).
- **Disclaimers:** Exploratory computational modeling only; no clinical dosing optimization or monkey-to-human translation is claimed. Negative results (Xiong 2024 oddball `82 -> 40 Hz` high-gamma shift absent without oddball circuitry; literal Liang 2015 `S1 Eq. 11-22` flat PE `~0.93`) are explicitly preserved.
- **5-Model Ablation (`M1..M5`, Awake `ce=0` vs LOC `ce=3.4 ug/mL`):**
  - `M1_tc_only`: `cort_rate = 0.00 Hz`, `tc_alpha_peak = 20.67 Hz` (no cortical feedback).
  - `M2_nmm_only` & `M3_pknmm`: `cort_rate 3.98 -> 2.44 Hz`, `tau_ratio = 1.07x`, no TC alpha (`1.33 Hz`).
  - `M4_unidirectional`: `cort_rate 3.98 -> 2.54 Hz`, `tau_ratio = 1.05x`, `tc_alpha_peak = 20.67 Hz`.
  - `M5_bidirectional`: `cort_rate 3.98 -> 2.54 Hz`, **`tau_ratio = 1.16x`** (strongest destabilization), and **`tc_alpha_peak = 11.33 Hz`** (alpha emergence requires closed-loop `cort <-> tc` feedback).
- **Identifiability & Held-Out NHP2:**
  - Single-epoch NHP1 FIM (`cond = 3574.4`, `svals = [23.07, 1.50, 0.275, 0.0065]`) shows `nmm_lambda_max_add` (`SE = 0.0435`) is well-identified while `ec50_ug_ml` (`SE = 32.91`) and `tc_to_cort_gain` (`SE = 151.42`) are poorly constrained by a single fixed-dose snapshot.
  - Held-out NHP2 (`ce = 2.6 ug/mL`): predicts `cort_rate = 2.74 Hz`, `tau_ratio = 1.09x`, `tc_alpha_peak = 11.33 Hz`.
- **Continuous IV & Convergence:**
  - Real-time 90-min Eisen PK (`NHP1 ce_30m = 9.69 -> ce_90m = 0.27 ug/mL`; `NHP2 ce_30m = 5.45 -> ce_90m = 0.14 ug/mL`) and time-compressed (`450x`) 12 s micro-macro `M5` induction-recovery (`3.98 -> 2.21 -> 3.88 Hz`).
  - `dt_tc` convergence (`0.01` vs `0.005 ms`): `cort_rate 2.526 vs 2.525 Hz` (`0.06%`), `tau 0.0302 vs 0.0300 s` (`0.90%`); `parseval_rel_err <= 2.68e-16`; `csd_units = "V"`.
- **Figures:** `results/fig_5model_ablation.pdf`, `results/fig_macaque_calibration_identifiability.pdf`, `results/fig_continuous_iv_induction_recovery.pdf`, `results/fig_laminar_csd_eeg_pac.pdf`.
