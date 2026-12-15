# RESULT_P6 — Mazzoni et al. (2015) Public-API Qualification

**Verdict:** `in progress` (`MAZ-P6-API` & `MAZ-P6-M3` `api-qualified`; `P3` awaits owner signature on `prereg/P3_v2_draft.md` and Dryad/LFPy oracle).

- **Public-API qualification (`emitter="lif"` + `kernel_lfp` `S-GT1a`/`S-GT1b`, fresh seeds `100, 101`, CPU `float32`):** Silent floor at `0.5 spikes/ms` (`0.0 Hz`). Held-out `M3_K3` cable modal transfer (`7` params/depth vs `163` in `M2`) executed via `jaxfne.construct` + `model.simulate`: exact Gram-matrix $H_2$ energy `97.81%` (`S-GT1a`) / `97.44%` (`S-GT1b`); mean held-out `M3_K3` $R^2 = 0.9790$ (`S-GT1a`) and `0.7753` (`S-GT1b`).
- **Preserved qualifications:** `S-GT1` is a substitute 1D cable oracle rather than Mazzoni's 3D LFPy/Dryad dataset, leaving fixed `6 ms` `RWS` lag mismatch and `~22 deg` distal gamma phase error under `S-GT1b`.
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
