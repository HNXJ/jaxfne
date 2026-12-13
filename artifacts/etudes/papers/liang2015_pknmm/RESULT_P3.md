# Replication Result: Liang et al. (2015) PK–NMM

- **Receipt:** `results/liang2015_receipts.json` (`489.9 s` GPU, all 9 Table 2–3 volunteers, literal `S1 Eq. 21` noise scale `alpha_noise = 0.01`).
- **Reproduced PK & Steady-State Branches:**
  - All 9 volunteers reach peak $C_{\mathrm{eff}} \in [3.92, 5.46]\,\mu\mathrm{g/mL}$ and collapse onto `lambda_peak = 1.49` via Eq. (4) (`weight_sensitivity_max_lambda_spread = 0.0` across `60–120 kg`, matching Figs. 9–10).
  - Top active steady-state branch $h_e^0(t)$ tracks smoothly from `-50.28 mV` (awake) to `-57.06 mV` (peak propofol) without saddle jumps (`Fig. 5A`).
  - NMM-only sEEG PSD (`Fig. 6`) lacks a sharp frontal alpha bifurcation peak, confirming Liang et al.'s stated limitation that thalamocortical loops are absent.
- **Preserved Negative Result (Literal `S1 Eqs. 11–22` PE & SFS):**
  - Under literal adiabatic elimination (`S1 Eqs. 11–22`, `alpha_noise = 0.01`), white-noise increments dominate `sEEG(t) = h_e(t) - h_e^0(t)` at `100 Hz`, keeping cohort PE medians flat at **`0.932 / 0.933 / 0.934`** (Conscious / Unconscious / Recovery) vs published **`0.93 / 0.80 / 0.89`** (`SFS_lit` also stays flat `~0.55–0.59`). Both `L0_smax11` (`0.930`) and `L0_smax10` (`0.930`) behave identically.
- **Figures:** `results/fig_liang_pk_seeg.pdf`, `results/fig_liang_pe_sfs.pdf`, `results/fig_liang_norm_psd.pdf`.
