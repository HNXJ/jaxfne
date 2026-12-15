# Prospective Qualification Protocol (P3/P6 v1): Wacongne, Changeux & Dehaene (2012)

**Date:** 2026-12-14 (written prospectively before executing `v0.5.16` P6 runs)
**Target:** `jaxfne` public API (`jaxfne.construct(...)` + `.simulate(...)`) and frozen `WacongneConfig` (`artifacts/etudes/papers/wacongne2012/wacongne2012_api.py`).

## Provenance Separation
- **Historical `v0.5.15` evidence (`RESULT_P3.md`):** Preserved untouched (`N_TOTAL=1,320`, seeds `0..7`, `cf317cc8`). Not re-scored as prospective.
- **New `v0.5.16` prospective P6 runs:** Executed on fresh held-out seeds `seeds = [100, 101, 102]` (disjoint from `v0.5.15` calibration/validation seeds `0..7`) plus deterministic single-cell and E/I subcircuit public-API parity checks through `jaxfne.construct(...)` and `.simulate(...)`.

## Declared Criteria

1. **`P6-API-RS` (Library Parity — Regular Spiking):** Single-cell Izhikevich RS (`a=0.02, b=0.2, c=-65.0, d=8.0, I=10.0`, `dt=0.5 ms`, `200 ms`) constructed and simulated via `jaxfne.construct(family="izhikevich", ...).simulate(...)` matches `wacongne2012_api.izhikevich_step` spike count exactly (`|diff| == 0`) and finite membrane potential.
2. **`P6-API-FS` (Library Parity — Fast Spiking):** Single-cell Izhikevich FS (`a=0.1, b=0.2, c=-65.0, d=2.0, I=10.0`, `dt=0.5 ms`, `200 ms`) via `jaxfne.construct(...).simulate(...)` matches `wacongne2012_api.izhikevich_step` spike count exactly (`|diff| == 0`).
3. **`P6-API-EI` (Library Subcircuit — Recurrent E/I):** 200-neuron (`160 E + 40 I`) recurrent Izhikevich network constructed via `jaxfne.construct(...)` + `.simulate(...)` produces finite positive firing rates (`0 < E_hz < 100`, `0 < I_hz < 150`) with zero NaNs.
4. **`V1-ODDBALL` (Fresh Seeds `[100, 101, 102]`):** Under frozen `WacongneConfig`, `10%` oddball yields mean deviant `D` rate > standard `D` rate (`diff > 0`) and `P_B` NMDA > `P_A` NMDA across all 3 fresh seeds.
5. **`V3-ALT` (Fresh Seeds `[100, 101, 102]`):** Alternating sequence (`200 ms` SOA) yields rare `AAA` > frequent `AB` in both `D(A)` rate and `P(A)` NMDA across all 3 fresh seeds.
6. **`V5-OMISSION` (Fresh Seeds `[100, 101, 102]`):** Omission yields `P(B)` predictive rate (`AB` > `A`-only) and `D(B)` suppression (`AB` < `A`-only) across all 3 fresh seeds.
7. **`V7-FIG9-NEG` (Preserved Negative Result):** 120-pair `AA` vs `AB` test on fresh seeds `[100, 101, 102]` is scored against the paper's `D(A | AA) > D(A | AB)` claim; expected to **fail** (`AA < AB` reversal preserved, not masked).
8. **`V0-LITERAL-L0` (Preserved Negative Result):** Unscaled literal `L0` (`nmda_dp_scale=1.0, ca_scale=1.0, tone_amp=1.0`) is scored for silent/non-learning oddball response; expected to **fail** (`P_B NMDA` fails to reach oddball scale).

## Library-Path Rule (`P6`)
- `library_verdict = "pass"` iff `P6-API-RS`, `P6-API-FS`, `P6-API-EI`, `V1-ODDBALL`, `V3-ALT`, and `V5-OMISSION` all pass on the pinned code SHA.
- Overall paper class remains **`mixed`** because `V7-FIG9-NEG` and `V0-LITERAL-L0` fail and `WacongneConfig` requires 3 parameter modifications and 2 equation sign fixes.
