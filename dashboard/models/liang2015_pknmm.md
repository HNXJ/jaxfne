## Question

Does a coupled Schnider (1998) pharmacokinetic and Steyn-Ross cortical neural-mass model (Liang et al. 2015, *PLOS ONE* 10:e0145959) reproduce the 9-volunteer effect-site concentration profiles, `lambda` peak collapse, smooth upper steady-state branch `h_e^0(t)`, absence of a cortical-only frontal alpha peak, and permutation-entropy (PE) drop during propofol unconsciousness?

## Formulation

Schnider 3-compartment + effect-site PK (`CompartmentPKParams` / `step_compartment_pk`) coupled via Eq. (4) (`lambda_peak = 1.49`) to the Steyn-Ross cortical NMM SDE (`S1 Eqs. 1-22`, Euler-Maruyama `dt = 0.1 ms`, `alpha_noise = 0.01`, sampled at `100 Hz`).

## Implementation & Interactive Notebook

- Standalone JAX implementation: `artifacts/etudes/papers/liang2015_pknmm/liang2015_api.py`
- Public-API `P6` qualification: `artifacts/etudes/papers/liang2015_pknmm/p6/run_p6_public_api.py`
- Interactive notebook: [liang-2015-pknmm.html](../notebooks/liang-2015-pknmm.html)

## Status

Class: `mixed`.

- **Prospective `P6` qualification (`v0.5.16`, `RESULT_P6.md`, fresh seeds `100..102`):** `library_verdict = pass` (`4/4` library/PK/NMM criteria pass: `P6-API-PKPD`, `L-PK-LAMBDA` with `C_eff in [3.92, 5.46] ug/mL` and `lambda=1.49`, `L-BRANCH-HE0` `-50.28 -> -57.06 mV`, and `L-PSD-NO-ALPHA` `0.112`).
- **Preserved negative result:** Under literal `S1 Eqs. 11-22` adiabatic elimination, `100 Hz` white-noise increments keep cohort permutation entropy flat at `~0.936` rather than dropping to `0.80` during unconsciousness (`L-PE-ADIABATIC-NEG` = `fail`).
