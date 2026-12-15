# RESULT_P6 — GSDR (2026) Public-API Qualification

**Verdict:** `FAIL` (full-scale `P3` fit verdict preserved; `GSDR-P6-API` PASS on CPU).

- **Public-API qualification (`N=50`, `1500 ms`, `CPU float32`, fresh seeds `100, 101`):** `run_gsdr.build_spec` -> `jaxfne.construct` -> `model.simulate` (`hh`) executes directly through the canonical public API on CPU (`JAX_PLATFORMS=cpu`) with verified finite voltages, rates, and `[500, 1000] ms` `kappa_500_1000`.
- **Preserved `P3` fit verdict:** `PREREG_P3_fit_signed.md` (`RESULT_P3_fit.md`, `5` seeds) remains `FAIL`: `G1` loss falls (`5/5`), while `G2` (`kappa ~0.595 > 0.1`) and `G3` (`69.4 Hz > 50 Hz`) fail `0/5`.
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
