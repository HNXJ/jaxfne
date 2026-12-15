# Port Specification: Liang et al. (2015) PK–NMM

## Implementation Plan (`liang2015_api.py`)
- **PK Module:** Reuse `jaxfne.multiscale.CompartmentPKParams` and `step_compartment_pk` with subject-specific Schnider (1998) parameters (`age, weight, height, sex`, `k_e0 = 0.456 min^-1`).
- **NMM SDE:** Implement `S1 Eqs. 11–22` in pure JAX (`float64`, `jax.lax.scan`, Euler–Maruyama `dt = 0.1 ms`), parameterized by `lambda_t = 0.49 * C_eff(t) / max(C_eff) + 1.0`.
- **Lineages:** `L0_smax11` (`S_max = 1.1 ms^-1` literal Table A) and `L0_smax10` (`S_max = 1.0 ms^-1` candidate typo resolution).
- **Observable & Metrics:**
  - Instantaneous deterministic steady state $(h_e^0(t), h_i^0(t))$ via Newton root-finding of $F_1=0, F_2=0$; $\mathrm{sEEG}(t) = h_e(t) - h_e^0(t)$.
  - Downsample `10 kHz -> 100 Hz` for sliding-window PE ($m=6, \tau=1$, `10 s` window, `2.5 s` step) and bispectral SFS (reporting both literal Eq. 9 and standard Rampil sign).

## Reproduction Targets (Figs. 4–10, 9 Subjects)
1. **Figs. 4–5:** Subject $C_{\mathrm{eff}}(t)$, stationary $(h_e^0, h_i^0)$, and $\mathrm{sEEG}(t)$.
2. **Fig. 6:** Conscious (I), Unconscious (II), Recovery (III) waveforms, spectrograms, and PSDs — verifying broadband slowing AND absence of sharp frontal alpha peak in NMM-only.
3. **Figs. 7–8:** Across 9 subjects, PE drops from Conscious (`0.93` sEEG / `0.88` rEEG) to Unconscious (`0.80` / `0.73`) and rises in Recovery (`0.89` / `0.81`).
4. **Figs. 9–10:** Weight sweep (`60, 80, 100, 120 kg`) collapse under $rC_{\mathrm{eff}}(t)$ and 9-subject time-normalized curve peaking at `1.49`.
