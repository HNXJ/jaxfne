# RESULT_P6 — Destexhe (2009) Public-API Qualification

**Verdict:** `FAIL` (`P3 v3` verdict preserved; `DES-P6-API` `api-qualified`).

- **Public-API qualification (`RS`/`FS` single-cell + `N=200`, `200 ms`, fresh seeds `100, 101`, CPU `float32`):** `jaxfne.Configuration` -> `jaxfne.construct` -> `model.simulate` (`adex`) executes finitely, but the compact `N=200` `200 ms` kick network fires in a near-saturated `~217 Hz` regime (`220.60 Hz` seed `100`, `213.20 Hz` seed `101`) rather than an asynchronous-irregular state.
- **Preserved `P3 v3` verdict:** `N=2000`, `10 s` continuous `P3 v3` (`RESULT_P3.md`) remains `FAIL` (`0/5` seeds close `E1–E3`; `Fig. 6A` strong-adaptation control holds).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
