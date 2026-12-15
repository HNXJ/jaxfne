# RESULT_P6 — Destexhe (2009) Public-API Qualification

**Verdict:** `FAIL` (full-scale `P3 v3` verdict preserved; `DES-P6-API` PASS).

- **Public-API qualification (`RS`/`FS` single-cell + `N=200`, `200 ms`, fresh seeds `100, 101`, CPU `float32`):** `jaxfne.Configuration` -> `jaxfne.construct` -> `model.simulate` (`adex`) executes cleanly with finite trajectories.
- **Preserved `P3 v3` verdict:** Full-scale `P3 v3` (`N=2000`, `10 s` continuous, `RESULT_P3.md`) remains `FAIL` (`0/5` seeds close `E1–E3`; `Fig. 6A` strong-adaptation control holds).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
