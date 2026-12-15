# RESULT_P6 — Brunel (2000) Fig. 8 Public-API Qualification

**Verdict:** `partial` (`8/9` criteria PASS on fresh seed `100`, `N=12500`, `2.5 s`, `DT_MS=0.5 ms` default, RTX A4000 GPU `float32`, via `jaxfne.construct` + `model.simulate`).

- **Passed (`8/9`):** `BRU-E1` (`56.37 Hz`, `e=0.071 <= 0.08`), `BRU-E3` (`37.36 Hz`, `e=0.009 <= 0.01`), `BRU-E4` (`5.57 Hz`, `e=0.012 <= 0.18`), `BRU-E5` (`27.0 Hz`, `e=0.227 <= 0.32`), `BRU-Q1` (`saturated`, `kappa=1.0`), `BRU-Q2B` (`oscillatory`, `CV=0.537`), `BRU-Q2D` (`oscillatory`, `CV=0.625`), `BRU-Q3` (`excess < 5`, `CV > 0.1`).
- **Preserved failure (`1/9`):** `BRU-E2` (`B` global frequency `200.0 Hz` vs `180.0 Hz`, `e=0.111 > 0.06`) at `DT_MS=0.5 ms` (whereas `P3 v4` scored `182.4 ± 4.4 Hz` at `dt=0.1 ms`).
- **Observed `dt=0.1 ms` execution bounds (`N=12500, 2.5 s`):** On RTX A4000 (16 GB VRAM), recording full `V_m` (`25,000 × 12,500`) hit `RESOURCE_EXHAUSTED` (`3.49 GiB` allocation error); on CPU, the 4-point run timed out at the `420 s` runner limit (not a measured runtime). Thus `P6` preserves the `dt=0.5 ms` GPU receipt (`165.99 s`) beside the `dt=0.1 ms` `P3 v4` CPU receipt (`score_p3.json`).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [../LEDGER.md](../LEDGER.md)
