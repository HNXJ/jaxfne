# Liang et al. (2015) PK–NMM P6 Result: Public-API Parity & Fresh-Seed Qualification

Preregistration: `prereg/P3_v1_prospective.md` (prospective `2026-12-14`, disjoint from historical `v0.5.15` `seed=0` in `RESULT_P3.md`).
Receipt: `p6/score_p6.json` and `p6/manifest.json` (`seeds=[100, 101, 102]`, RTX A4000 GPU).

**Verdict: `mixed` (`library_verdict = pass` — 4/4 library & PK/NMM criteria PASS; preserved literal adiabatic PE failure `L-PE-ADIABATIC-NEG` = `fail`).**

## 1. Public-API & Fresh-Seed Results (`p6/score_p6.json`)

| Criterion | Outcome | Observed Value | Notes |
| --- | --- | --- | --- |
| `P6-API-PKPD` | **pass** | `hill_occ=0.5`, `allosteric_mod=1.745`, finite `V_m` | `jaxfne.multiscale` + `jaxfne.construct(family="homeostatic_ei").simulate(...)` |
| `L-PK-LAMBDA` | **pass** | `C_eff in [3.92, 5.46] ug/mL`, `lambda_peak=1.49`, `spread=0.0` | All 9 Table 2-3 volunteers across 3 fresh seeds |
| `L-BRANCH-HE0` | **pass** | `-50.28 -> -57.06 mV`, `branch_smooth=true` | Smooth upper steady-state branch |
| `L-PSD-NO-ALPHA` | **pass** | `alpha_to_total_ratio = 0.112` (`< 0.35`) | Confirms absence of frontal alpha peak without TC loop |
| `L-PE-ADIABATIC-NEG` | **fail** | `0.937` (con) -> `0.936` (unc) -> `0.936` (rec) | Preserved literal `S1 Eqs. 11-22` flat-PE negative result |
