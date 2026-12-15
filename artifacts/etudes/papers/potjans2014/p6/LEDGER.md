# potjans2014 claim ledger

Source: Potjans & Diesmann (2014), Fig. 6 & Table 5 (`prereg/P3_v2_signed.md`).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| POT-P3-V2 | `0.1`-scale 8-population cortical microcircuit (`7,717` cells) rates, order & CV | P3 v2 | off | `R-L4E`, `R-L6E`, `O-ORD` pass; `R-L23E`, `R-L5E`, `O-IE` L5, `CV` fail | Preserved `P3 v2` verdict | `RESULT_P3.md` |
| POT-P6-API | Public `construct` + `simulate` + `p3v2_estimands` on fresh seeds (`n=800`) | P6 | api-qualified | Seeds `100, 101` finite; `O-ORD` fails (`2/2`), `O-IE` L5 fails (seed `100`), `L5E` `21.6`/`15.7 Hz` | API qualification (not paper reproduction); `off` preserved | `score_p6.json` |
