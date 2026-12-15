# vogels2011 claim ledger

Source: Vogels et al. (2011), Fig. 4 (`prereg/P3_v4_signed.md`).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| VOG-CONV | Rate stabilizes over final 100–150 s | P3 v4 | reproduced | 5/5 seeds converged (`\|b\|/se <= 1.90 < 2.101`) | | `RESULT_P3.md` |
| VOG-RE | Excitatory rate settles near `rho0 = 3.0 Hz` | P3 v4 | not reproduced | `4.126 Hz` (`e=0.375 > 0.20`) | Preserved honest failure (`C_IE(u>0) < 0` drift verified in Cycle 3) | `RESULT_P3.md` |
| VOG-ODROP | Initial transient rate >= 2x settled rate | P3 v4 | reproduced | `160.50 / 4.126 = 38.9x` | | `RESULT_P3.md` |
| VOG-P6-API | Public `construct`/`simulate` + `istdp_vogels2011` on fresh seeds | P6 | api-qualified | `N=500`, `5 s`, seeds `100, 101` finite | API qualification (not paper reproduction); `off (R-E)` preserved | `score_p6.json` |
