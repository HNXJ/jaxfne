# Calibration & Lineage Log: Liang et al. (2015) PK–NMM

- **Lineage `L0_smax11` (literal `S1 File` Table A, `S_max = 1.1 ms^-1`):** Exact Schnider (1998) PK (`k_e0 = 0.456 min^-1`) + Main Eq. (4) `lambda(t) = 0.49 * C_eff / max(C_eff) + 1` + reduced adiabatic Steyn–Ross SDE (`S1 Eqs. 11–22`, Euler–Maruyama `dt = 0.1 ms`), tracking the top active steady-state branch (`-50.28 -> -57.06 mV`).
- **Lineage `L0_smax10` (`S_max = 1.0 ms^-1`):** Candidate Table A typo resolution (`-50.29 -> -57.11 mV`, identical `PE_min = 0.929` to `L0_smax11`).
- **Lineage `L1_synaptic_2nd_order` (diagnostic probe):** Replacing adiabatic elimination with 2nd-order gamma-kernel synaptic ODEs (`(d/dt + gamma_i/lambda)^2 I_ie`) yielded `PE = 0.7495` at `lambda=1.00` rising to `0.9581` at `lambda=1.49`, showing that neither literal `S1 Eqs. 11–22` nor uncalibrated 2nd-order kinetics reproduces the published `0.93 -> 0.80 -> 0.89` PE drop without additional filtering/coupling assumptions.
