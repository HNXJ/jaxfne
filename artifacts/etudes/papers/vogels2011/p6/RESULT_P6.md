# RESULT_P6 — Vogels et al. (2011) Public-API Qualification

**Verdict:** `off (R-E)` (honest full-scale `P3` failure preserved; `VOG-P6-API` PASS).

- **Public-API qualification (`N=500`, `T=5.0 s`, fresh seeds `100, 101`):** `jaxfne.construct` + `model.simulate` (`adex`) and registered `istdp_vogels2011` (`run_plastic_segment`) execute cleanly with finite `float32` trajectories (`w_ie_final_mean_nS`: `2.85`, `2.89 nS`).
- **Preserved full-scale failure:** Full-scale `P3 v4` (`N=10,000`, `150 s`, `RESULT_P3.md`) remains `off (R-E)`: excitatory rate settles at `4.126 Hz` vs `3.0 Hz` (`e=0.375 > 0.20`).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
