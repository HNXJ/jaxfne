# RESULT_P6 — Mazzoni et al. (2015) Public-API Qualification

**Verdict:** `in progress` (`MAZ-P6-API` & `MAZ-P6-M3` `api-qualified`; `P3` awaits owner signature on `v0_5_17_p3_owner_review_packet.md` and Dryad/LFPy 3D oracle).

- **Public-API qualification (`emitter="lif"` + `kernel_lfp` `S-GT1a`/`S-GT1b`/`M-GT1`, fresh seeds `100, 101`, CPU `float32`):** Silent floor at `0.5 spikes/ms` (`0.0 Hz`). Held-out `M3_K3` cable modal transfer (`7` params/depth vs `163` in `M2`) executed via `jaxfne.construct` + `model.simulate`: exact Gram-matrix $H_2$ energy `97.81%` (`S-GT1a`), `97.44%` (`S-GT1b`), `97.82%` (`M-GT1` Table 4 `Rm=30000`, homogeneous AMPA + perisomatic GABA); mean held-out `M3_K3` $R^2 = 0.9790$ (`S-GT1a`), `0.7753` (`S-GT1b`), and `0.9786` (`M-GT1`).
- **Complex cross-spectral & discretization findings (preserved):** Dryad API v2 confirms `electrode_LFP15.out` (`8,242,400` B) and `lfp_15.1.out` (`18,686,712` B) at `20 kHz`, while download endpoints return `HTTP 401/403`. `S-GT1b` `M3_K3` shows `abs_phase_err_gamma_deg = 22.90 deg` (`coherence_gamma = 0.9304`, `complex_corr_gamma = 0.9557`) at `dt=0.2 ms` (`t_s=0.8`), degrading to `R^2 = 0.3485` and `38.95 deg` at `dt=0.05 ms` (`coherence_gamma = 0.5895`). Fixed `6 ms` `RWS` lag mismatch preserved.
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
