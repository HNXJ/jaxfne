# jansenrit1995 claim ledger

Source: Jansen & Rit (1995), Fig. 3 (`prereg/P3_v1_signed.md`).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| JR-E1 | Regime sequence across `C=[68,128,135,270,675,1350]` (`noise, alpha, alpha, spike-wave, spike-wave, noise`) | P3 v1 | reproduced | 5/5 P3 seeds + 2/2 P6 fresh seeds (`100, 101`) | Conditional on declared `2 ms` hold + `0.1 ms` RK4 | `score_p6.json` |
| JR-E2 | Alpha sharpening (`osc(135) > osc(128)`) | P3 v1 | reproduced | Pass on all P3 + P6 seeds | | `score_p6.json` |
| JR-E3 | Spike-wave slowing (`f(675) < f(270)`) | P3 v1 | reproduced | Pass on all P3 + P6 seeds | | `score_p6.json` |
| JR-E4 | EEG level at `C=135` in `[5, 10] mV` | P3 v1 | reproduced | `~7.60 mV` across all seeds | | `score_p6.json` |
| JR-P6-API-CONFIG | `Configuration.emitter(family='jansen_rit')` -> `construct` -> `simulate` | P6 | reproduced (route registered 2026-12-20) | `construct`/`simulate` run; route metrics equal function-level exactly (seeds `100, 101`, float64) | the earlier `ValueError` GAP (`simulate_jansen_rit` not wired into `Configuration`) is kept in `score_p6.json`; closed in `score_p6_route.json` (`JR-P6-API-CONFIG`, `JR-P6-API-EQUIV`) | `score_p6.json` → `score_p6_route.json` |
