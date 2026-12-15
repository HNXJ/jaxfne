# RESULT_P6 — GSDR (2026) Public-API Qualification

**Verdict:** `FAIL` (full-scale `P3` fit verdict preserved; `GSDR-P6-API` PASS on CPU).

- **Public-API qualification (`N=50`, `1500 ms`, `CPU float32`, fresh seeds `100, 101`):** `run_gsdr.build_spec` -> `jaxfne.construct` -> `model.simulate` (`hh`) executes directly through the canonical public API on CPU (`JAX_PLATFORMS=cpu`) with verified finite voltages and rates. This public-API run is **undriven** (no stimulus, OU noise, or initial conductances): both seeds emit `45` start-up spikes (`0.6 Hz` mean over `1500 ms`) and `0` spikes in `[500, 1000] ms`, so `kappa_500_1000` is undefined (`null` / `NaN`, not asynchronous `0.0`).
- **Preserved `P3` fit verdict:** `PREREG_P3_fit_signed.md` (`RESULT_P3_fit.md`, `5` seeds) remains `FAIL`: `G1` loss falls (`5/5`), while `G2` (`kappa ~0.595 > 0.1`) and `G3` (`69.4 Hz > 50 Hz`) fail `0/5`.
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
