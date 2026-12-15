# RESULT_P6 — Mejias et al. (2016) Public-API Qualification

**Verdict:** `in progress` (`MEJ-P6-API` & `MEJ-P6-EIGEN` `api-qualified`; `P3` awaits owner signature on `prereg/P3_v2_draft.md` and `G6` weights).

- **Public-API qualification (`emitter="rate"`, two-area `V1<->V4`, `T_s=4.0 s`, `dt=0.5 ms`, fresh seeds `100, 101`, CPU `float32`):** Executed via `jaxfne.construct` + `model.simulate` + `jaxfne.analysis.{rate_welch_psd, granger_spectral, directionality_index}`. Seed `100`: `V1 L23=0.781`, `L56=0.886`, `DAI(10/40 Hz)=+0.0443/+0.0944`; Seed `101`: `V1 L23=0.762`, `L56=0.930`, `DAI(10/40 Hz)=+0.0646/+0.0740` (uncalibrated weights under `G6`).
- **Linearized pole-residue qualification:** Strongly damped noise-driven resonances (`max Q = 0.4760 < 0.5`) and orthogonal readout $C_\perp$ gamma suppression (`5.77e14x` with identical poles).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
