# RESULT_P6 — Jansen & Rit (1995) Fig. 3 Qualification & API Gap

**Verdict:** `PASS` on scientific criteria (`JR-E1`–`JR-E4`, fresh seeds `100, 101` via `jaxfne.emitters_jansen_rit.simulate_jansen_rit`), `GAP` on canonical `Configuration` root-API integration (`JR-P6-API-CONFIG`).

- **Scientific qualification (`seeds=[100, 101]`):** Both fresh seeds reproduce all 6 regime classes (`noise, alpha, alpha, spike-wave, spike-wave, noise`), alpha sharpening (`C=135 > C=128`), spike-wave slowing (`C=675 < C=270`), and `C=135` EEG level (`5–10 mV`).
- **Honest P6-API gap:** `jaxfne.Configuration().emitter(family="jansen_rit")` raises `ValueError` because `simulate_jansen_rit` is exposed via `jaxfne.emitters_jansen_rit` rather than registered in `jaxfne.Configuration` / `construct` / `simulate`. Preserving `PUBLIC_EXPORTS == 209`, this gap is recorded honestly rather than masked; dashboard stage remains `P3` (`reproduced (conditional)`).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
