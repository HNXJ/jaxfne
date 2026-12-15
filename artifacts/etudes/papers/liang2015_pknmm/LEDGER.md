# Liang et al. (2015) PK–NMM Claim Ledger

One row per scored criterion across prospective `P3/P6 v1` (`seeds=[100, 101, 102]`) and preserved `v0.5.15` evidence (`RESULT_P3.md`).

| id | claim (paper / API) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| LIA-P6-API-PKPD | Public API `multiscale` (`hill_occupancy`, `allosteric_modulation`) + `construct(family="homeostatic_ei").simulate()` | P3/P6 v1 | reproduced | `hill_occ=0.5`, `allosteric_mod=1.745`, finite `V_m` | Library parity passes | `p6/score_p6.json` |
| LIA-PK-LAMBDA | All 9 Table 2-3 volunteers reach `C_eff in [3.5, 6.0] ug/mL` and `lambda_peak = 1.49` (`spread <= 1e-6`) | P3/P6 v1 | reproduced | `C_eff in [3.92, 5.46]`, `lambda=1.49`, `spread=0.0` | Exact PK/PD collapse across all 3 fresh seeds | `p6/score_p6.json` |
| LIA-BRANCH-HE0 | Upper steady-state branch `h_e^0(t)` tracks smoothly from awake (`~-50.3`) to peak propofol (`~-57.1 mV`) | P3/P6 v1 | reproduced | `-50.28 -> -57.06 mV`, `branch_smooth=true` | Smooth tracking without saddle jump | `p6/score_p6.json` |
| LIA-PSD-NO-ALPHA | Cortical NMM-only sEEG lacks sharp frontal alpha bifurcation peak (`ratio < 0.35`) | P3/P6 v1 | reproduced | `alpha_to_total_ratio = 0.112` | Reproduces stated absence of thalamocortical loop | `p6/score_p6.json` |
| LIA-PE-ADIABATIC-NEG | Literal `S1 Eqs. 11-22` adiabatic NMM drops permutation entropy during unconsciousness (`<= 0.85`) | P3/P6 v1 | not reproduced | `0.937` (con) -> `0.936` (unc) -> `0.936` (rec) | Preserved negative result: white-noise increments keep PE flat `~0.936` | `p6/score_p6.json` |
