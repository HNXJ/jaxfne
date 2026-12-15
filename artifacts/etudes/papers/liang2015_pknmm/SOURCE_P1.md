# Source Provenance: Liang et al. (2015) PK–NMM

- **Citation:** Liang Z, Duan X, Su C, Voss LJ, Sleigh JW, Li X (2015). *A Pharmacokinetics-Neural Mass Model (PK-NMM) for the Simulation of EEG Activity during Propofol Anesthesia*. PLOS ONE 10(12): e0145959. DOI: `10.1371/journal.pone.0145959`, PMCID `PMC4697853`.
- **Primary sources inspected (read-only):** Main article XML (`liang2015_pknmm_PMC4697853.xml`, `159,641` B) and Supporting Information `S1 File` (`pone.0145959.s001`, 6 pages).

## Verified Equations & Provenance Notes

1. **Schnider (1998) 3-compartment PK + effect site (`Eqs. 1–3`, `Table 1`):**
   - Inputs: `age` (yr), `weight` (kg), `height` (cm), `sex` (M/F); James LBM formula.
   - $V_1 = 4.27\ \mathrm{L}$, $V_2 = 18.9 - 0.391(\mathrm{age}-53)\ \mathrm{L}$, $V_3 = 238\ \mathrm{L}$.
   - Clearances (printed as $C_{11}, C_{12}, C_{13}$ with `[1/min]` unit typo in XML Table 1; physically $\mathrm{L/min}$): $C_{l1} = 1.89 + 0.0456(W-77) - 0.0681(\mathrm{lbm}-59) + 0.0264(H-177)$, $C_{l2} = 1.29 - 0.024(\mathrm{age}-53)$, $C_{l3} = 0.836$.
   - $k_{e0}$ is omitted from XML/S1; standard Schnider value $k_{e0} = 0.456\ \mathrm{min}^{-1}$ (`0.0076 s^-1`).
2. **Volunteer Cohort & Infusion Protocol (`Tables 2–3`, `sec009–sec010`):**
   - 9 surgical/volunteer subjects (`#1`–`#9`, age 26–42 yr, weight 68–120 kg, height 165–198 cm, 6M/3F).
   - Constant infusion $u(t) = 1500\ \mathrm{mg/h} = 25\ \mathrm{mg/min}$ from $t=0$ to `t_syringe-drop` (LoC: 202–454 s), then $u(t) = 0$ until `t_command` (RoC: 380–832 s).
3. **Effect-site to $\mathrm{GABA_A}$ mapping (`Eq. 4`):**
   - $\lambda(t) = rC_{\mathrm{eff}}(t) = 0.49 \cdot C_{\mathrm{eff}}(t) / \max_t C_{\mathrm{eff}}(t) + 1 \in [1.0, 1.49]$ (per-subject max-normalized linear rescaling).
4. **Reduced Steyn-Ross Cortical NMM SDE (`S1 Eqs. 1–22`, `Table A`):**
   - Spatial homogeneity ($\nabla^2 = 0$), adiabatic synaptic elimination, Euler–Maruyama $\Delta t = 0.1\ \mathrm{ms}$, $\alpha = 0.01$.
   - **Ambiguity in `S1 Table A`:** `S_e^{max}, S_i^{max}` prints `1.1 ms^-1` (either both `1.1` or typo for `1, 1 ms^-1`). Both `S_max = 1.1` and `1.0` will be tested.
   - **Literal Eq. (9) SFS inversion:** XML defines $\Omega_{\mathrm{fast}} \equiv \{f_1+f_2 \le 47\ \mathrm{Hz}\}$ in numerator and $\Omega_{\mathrm{all}} \equiv \{f_1+f_2 \in [40, 47\ \mathrm{Hz}]\}$ in denominator, causing SFS to *increase* during propofol induction (inverted vs Rampil 1998).
