# Port Specification: Soplata et al. (2017)

## Architecture & Lineages
- **Populations:** $N_{\mathrm{TC}} = 50$, $N_{\mathrm{RE}} = 50$ single-compartment HH neurons ($C_m = 1.0\ \mu\mathrm{F/cm}^2$, $V(0) = 0\ \mathrm{mV}$).
- **Connectivity:** All-to-all $1/N_{\mathrm{pre}}$ for $\mathrm{TC}\to\mathrm{RE}$ (AMPA), $\mathrm{RE}\to\mathrm{TC}$ ($\mathrm{GABA_A}, \mathrm{GABA_B}$), and $\mathrm{RE}\to\mathrm{RE}$ ($\mathrm{GABA_A}$, including diagonal autapses in `L0_literal`). Cortical Poisson inputs (`prob_cxn = 0.5`, normalized by `/N_pre`).
- **Units:** $V, E$ in $\mathrm{mV}$; $t, \tau$ in $\mathrm{ms}$; $\bar{g}$ in $\mathrm{mS/cm}^2$; $I$ in $\mu\mathrm{A/cm}^2$; $[\mathrm{Ca}]_i$ in $\mathrm{mM}$.
- **Lineages:**
  - `L0_literal`: Exact `.mech` equations + runscript overrides + `dt = 0.01 ms` Forward Euler (preserving `E_AMPA = 1 mV`, `96846`/`96489`, `3.15x` Poisson kernel peak, `RE->RE` autapses, `iHChing2010TCSwapped`).
  - `L1_clean`: True $F = 96485.3$, $E_{\mathrm{AMPA}} = E_{\mathrm{esyn}} = 0\ \mathrm{mV}$, and step-size qualification with `exponential_midpoint` / Rush–Larsen.

## Equations Summary
- **TC currents:** $I_{\mathrm{Na}}$ ($g=90, E=50, v_{\mathrm{shift}}=35$), $I_{\mathrm{K}}$ ($g=10, E=-100, v_{\mathrm{shift}}=25$), $I_{\mathrm{T}}$ ($g=2, v_{\mathrm{shift}}=2, \phi_H=3.73$, Nernst $E_T([\mathrm{Ca}])$, instantaneous $m_\infty^2 h_T$), `CaBuffer` ($\tau=5\ \mathrm{ms}$, $[\mathrm{Ca}]_\infty = 2.4\times 10^{-4}\ \mathrm{mM}$), $I_{\mathrm{H}}$ (Destexhe 3-state $C_1, P_0, O_1$ with swapped `(1-P_0)/0.01`, $E_H=-43\ \mathrm{mV}$), $I_{\mathrm{Leak}}$ ($0.01, -70$), $I_{\mathrm{KLeak}}$ ($0.0172, -100$).
- **RE currents:** $I_{\mathrm{Na}}$ ($g=200, E=50, v_{\mathrm{shift}}=55$), $I_{\mathrm{K}}$ ($g=20, E=-100, v_{\mathrm{shift}}=55$), $I_{\mathrm{T}}$ ($g=3, E_T=120, v_{\mathrm{shift}}=4, \phi_M=6.81, \phi_H=3.73$, dynamic $m_T^2 h_T$), $I_{\mathrm{Leak}}$ ($0.05, -90$).
- **Synapses:** AMPA ($g=0.08, \tau=2\ \mathrm{ms}$), $\mathrm{GABA_A}$ ($g=0.069\cdot\mathrm{spm}, \tau=5\cdot\mathrm{spm}\ \mathrm{ms}, E=-80$), $\mathrm{GABA_B}$ ($g=0.001, E=-95$, $r, g$ 4th-power Hill).
- **Cortical SWO (`iSquare` + `iPSUSW`):** $0.6\ \mathrm{Hz}$ square wave (`amp=0.5` on `iSquare`, `rate=12 Hz, g_esyn=0.05` on `iPSUSW`).

## Reproduction Targets (Figs. 2–8)
1. **Fig. 2:** `spm=1,2,3` (`gH=0.0032, Iapp=0.3`) — silent depolarized $\to$ sustained alpha (`~11–12 Hz`).
2. **Fig. 3–4:** `(gH, Iapp)` planes at `spm=1,2,3` (0 sustained alpha at `spm=1`, emergence at `spm=2`, expansion at `spm=3`, `gH <= 0.024`) + 4 canonical traces (Fig. 3C–F).
3. **Fig. 5:** `gH=0.0032, Iapp=0.1` (baseline waning spindle vs propofol sustained alpha) & `Iapp=0.3`.
4. **Fig. 6:** `spm=1..8` peak frequency curve vs published `[7, 11, 12, 11, 9, 8, 7.5, 7] Hz`.
5. **Fig. 7–8:** `11 s` triple-switch (`0–1` transient, `1–6` trough-max, `6–11` peak-max), verifying Tort KL MI, UP/DOWN amplitude inversion, and `>90°` circular-mean SWO phase reversal.
