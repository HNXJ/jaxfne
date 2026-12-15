# Prospective Qualification Protocol (P3/P6 v1): Liang et al. (2015) PK–NMM

**Date:** 2026-12-14 (written prospectively before executing `v0.5.16` P6 runs)
**Target:** `jaxfne` public API (`jaxfne.construct(...)` + `.simulate(...)` + `jaxfne.multiscale`) and `liang2015_api.py`.

## Provenance Separation
- **Historical `v0.5.15` evidence (`RESULT_P3.md`):** Preserved untouched (9 volunteers, `seed=0`).
- **New `v0.5.16` prospective P6 runs:** Executed on fresh held-out noise seeds `seeds = [100, 101, 102]` (disjoint from `seed=0`) plus public-API `jaxfne.construct(...)` + `.simulate(...)` + `jaxfne.multiscale` parity checks.

## Declared Criteria

1. **`P6-API-PKPD` (Library Parity — PK/PD + NMM):** Schnider 3-compartment PK (`CompartmentPKParams` / `step_compartment_pk`), `allosteric_modulation` / `hill_occupancy`, and neural-mass execution via `jaxfne.construct(family="jansen_rit", ...).simulate(...)` produce finite bounded trajectories matching declared PK/NMM invariants (`C_eff > 0`, finite EEG).
2. **`L-PK-LAMBDA` (9 Table 2–3 Volunteers):** All 9 demographic subjects reach peak `C_eff in [3.5, 6.0] ug/mL` and collapse onto `lambda_peak = 1.49` with `weight_sensitivity_max_lambda_spread <= 1e-6`.
3. **`L-BRANCH-HE0` (Fig. 5A Steady-State Branch):** Upper active steady-state branch `h_e^0(t)` tracks smoothly from awake (`~-50.3 mV`) to peak propofol (`~-57.1 mV`) with `h_e^0_min < h_e^0_awake - 4.0 mV` and zero saddle discontinuity.
4. **`L-PSD-NO-ALPHA` (Fig. 6 Cortical NMM PSD):** Cortical NMM-only sEEG lacks a sharp frontal alpha bifurcation peak (`alpha_to_total_ratio < 0.35`), reproducing Liang et al.'s stated absence of thalamocortical loops.
5. **`L-PE-ADIABATIC-NEG` (Preserved Negative Result — Literal `S1 Eqs. 11–22` PE):** Scored on fresh seeds `[100, 101, 102]` against the paper's published drop (`PE_unconscious <= 0.85` from `~0.93` awake); literal adiabatic elimination keeps `PE_unconscious ~ 0.93`, so this criterion is scored honestly as **fail**.

## Library-Path Rule (`P6`)
- `library_verdict = "pass"` iff `P6-API-PKPD`, `L-PK-LAMBDA`, `L-BRANCH-HE0`, and `L-PSD-NO-ALPHA` all pass on the pinned code SHA.
- Overall paper class remains **`mixed`** because `L-PE-ADIABATIC-NEG` fails under literal `S1 Eqs. 11–22`.
