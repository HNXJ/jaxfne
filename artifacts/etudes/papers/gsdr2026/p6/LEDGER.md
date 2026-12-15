# gsdr2026 claim ledger

Source: Nejat, Sherfey & Bastos (2026), Fig. 6 (`PREREG_P3_fit_signed.md`).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| GSDR-G1 | Evolutionary fit reduces PSD+rate loss | P3 fit | reproduced | Loss falls `5/5` seeds (`2.1–5.8%`) | | `RESULT_P3_fit.md` |
| GSDR-G2-G3 | Asynchronous (`kappa < 0.1`) & rate (`5–50 Hz`) | P3 fit | not reproduced | `kappa ~0.595`, `rate ~69.4 Hz` (`0/5` pass) | Preserved `P3` fit `FAIL` | `RESULT_P3_fit.md` |
| GSDR-P6-API | CPU-qualified public `construct` + `simulate` (`hh`, `N=50`, `1500 ms`) on fresh seeds | P6 | api-qualified | Seeds `100, 101` finite on CPU (`0.6 Hz` start-up; `0` spikes in `[500, 1000] ms`, `kappa` `NaN`) | Undriven API qualification (not paper reproduction); `FAIL` & CPU boundary preserved | `score_p6.json` |
