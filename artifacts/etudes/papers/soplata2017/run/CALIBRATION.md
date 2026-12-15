# Calibration & Lineage Log: Soplata et al. (2017)

- **Lineage `L0_literal`:** Exact `.mech` equations (`asoplata/propofol-coupling-2017-mechanisms`), runscript overrides (`gAMPA=0.08`, `gGABAA_base=0.069`, `g_esyn=0.05`, `prob_cxn=0.5`, `N_TC=50, N_RE=50`, `dt=0.01 ms` Forward Euler), preserving documented bugs (`E_AMPA=E_esyn=1 mV`, `96846`/`96489`, `3.15x` Poisson kernel peak, `RE->RE` autapses, `iHChing2010TCSwapped`).
- **Lineage `L1_clean`:** Exact $F = 96485.3\ \mathrm{C/mol}$, $E_{\mathrm{AMPA}}=E_{\mathrm{esyn}}=0\ \mathrm{mV}$, normalized Poisson kernel peak, and diagonal-free `RE->RE` inhibition.

## Quantitative Comparison (`L0_literal` vs `L1_clean` vs Published Fig. 6)
| `spm` | Published Fig. 6 (Hz) | `L0_literal` Peak (Hz) | `L1_clean` Peak (Hz) | Alpha Power `L0` (mV²) |
|---|---|---|---|---|
| 1 | 7.0 (subthresh) | 1.0 (silent) | 1.0 (silent) | 0.0001 |
| 2 | 11.0 | 10.4 | 10.4 | 195.65 |
| 3 | 12.0 | 11.2 | 11.2 | 187.81 |
| 4 | 11.0 | 10.6 | 10.6 | 160.19 |
| 5 | 9.0 | 9.8 | 9.8 | 127.68 |
| 6 | 8.0 | 8.6 | 8.6 | 98.32 |
| 7 | 7.5 | 7.8 | 15.4 (harmonic) | 6.35 |
| 8 | 7.0 | 7.0 | 7.0 | 1.95 |
