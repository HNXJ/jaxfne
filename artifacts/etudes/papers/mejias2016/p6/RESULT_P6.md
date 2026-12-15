# RESULT_P6 — Mejias et al. (2016) Public-API Qualification

**Verdict:** `in progress` (`MEJ-P6-API` & `MEJ-P6-EIGEN` `api-qualified`; `P3` awaits owner signature on `prereg/P3_v2_draft.md` and `G6` weights).

- **Public-API qualification (`emitter="rate"`, two-area `V1<->V4`, `T_s=4.0 s`, `dt=0.5 ms`, fresh seeds `100, 101`, CPU `float32`):** Executed via `jaxfne.construct` + `model.simulate` + `jaxfne.analysis.{rate_welch_psd, granger_spectral, directionality_index}`.
- **Linearized pole-residue qualification:** Strongly damped noise-driven resonances ($Q < 0.5$) and orthogonal readout $C_\perp$ gamma suppression (`> 1e12x` with identical poles).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
