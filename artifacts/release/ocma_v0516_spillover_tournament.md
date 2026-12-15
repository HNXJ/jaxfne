# OCMA PREE+GDSS Spillover Tournament Ledger (`v0.5.16`)

- **Baseline:** `origin/dev@83c58071a1a3d9a5f95b18dc8c650607196a7324`
- **Branch:** `_temp_v0516_ocma_tourn`
- **Scope:** Replication spillovers (`brunel2000`, `potjans2014`, `destexhe2009`, `gsdr2026`, `mejias2016`), per-paper dashboard notebooks (`6` added -> `13` total), skills (`jaxfne-{core,inspect,fields,science}`), and frontend/midend/backend separation (`docs/reference/project/scope_and_status.md`, `docs/start/replications.md`).

## Round 1 (PREE — Deliverables)

1. **`potjans2014/p6/`, `destexhe2009/p6/`, `gsdr2026/p6/`:** Added public-API `P6` qualification runners, tests, `RESULT_P6.md`, and `LEDGER.md` while preserving all `P3` negative/partial verdicts (`off`, `FAIL`, `FAIL`).
2. **`mejias2016/prereg/P3_v2_draft.md`:** Added signable v2 `P3` draft (pinned in `scripts/record_hashes.json` without altering `PREREG_P3.md`).
3. **Six per-paper dashboard notebooks:** Exported `brunel-2000`, `jansen-rit-1995`, `vogels-2011`, `potjans-2014`, `destexhe-2009`, and `gsdr-2026` to `dashboard/notebooks/*.html` + `dashboard/notebooks/index.json` (`13` total).
4. **Skills & docs:** Updated `jaxfne-{inspect,fields,science}/SKILL.md` and `docs/reference/project/scope_and_status.md` (`Architecture and separation of concerns`).

## Round 2 (GDSS — Cross-Model Adversarial Criticism)

- **Internal Verification Auditor (`e4589513`):** `26 passed`, `0 CRITICAL`, `0 MAJOR`, `2 MINOR` (caught `BRU-Q2D` `CV=0.587` vs `0.625` in `brunel2000/p6/RESULT_P6.md`).
- **External Cross-Model Critic (`claude -p`, `VERDICT: REVISE`):**
  - `[CRITICAL]` #1–#2: `gsdr2026/p6/run_p6_public_api.py` hard-coded `"finite": True` and ran scored seeds via `run_gsdr.run_trial` (private `_construct_hh`/`emitters_hh`) rather than public `J.construct` + `model.simulate`.
  - `[MAJOR]` #3–#8: Potjans `P3 v2` mislabeled as `"full-scale"` instead of `0.1`-scale (`7,717` vs ~77k cells); Potjans `P6` `O-ORD`/`O-IE` L5 failures & Destexhe `P6` `~217 Hz` near-saturated rates under-reported; GSDR notebook kappa axis mislabeled `[500, 1000] ms` on a `500 ms` run; `P6-API` ledger rows used `reproduced` instead of `api-qualified`; `mejias2016/prereg/P3_v2_draft.md` lacked pass rule, time/spectral protocol, consistent `6–18 Hz` alpha band, and `/home/hamm` refactor prerequisite.
  - `[MINOR]` #9–#16: `brunel2000/p6/RESULT_P6.md` `420 s` timeout wording; JSON-only `test_*_p6.py` checks; repo paths & hard-coded `13` count in public notebook/doc pages; `frontend/midend/backend` jargon in `jaxfne-core/SKILL.md`.

## Round 3 (Repairs & Adjudication)

All `2 [CRITICAL]`, `6 [MAJOR]`, and valid `[MINOR]` findings were fixed directly:
- **GSDR (#1, #2, #6):** Rewrote `gsdr2026/p6/run_p6_public_api.py` to execute the 50-cell HH circuit directly via `run_gsdr.build_spec` -> `J.construct` -> `model.simulate` (`1500 ms`, CPU `float32`), check real array/metric finiteness (`1.97 s`, `mean_rate_hz=0.6`, `kappa_500_1000=0.0`), and plot the real `[500, 1000] ms` `kappa_500_1000` in `gsdr2026_replication.ipynb`.
- **Potjans & Destexhe (#3, #4, #5):** Corrected `0.1`-scale (`7,717` cells) wording everywhere; explicitly reported Potjans `P6` `O-ORD` (`2/2`) & `O-IE` L5 (`seed 100`, `L5E` `21.6/15.7 Hz`) failures and Destexhe `P6` near-saturated `220.6/213.2 Hz` rates.
- **Ledger verdict separation (#7):** Changed `POT-`, `DES-`, `GSDR-`, and `VOG-P6-API` ledger verdicts from `reproduced` to `api-qualified`.
- **Mejias draft (#8, #9):** Added `>= 4 of 5` pass rule (`seeds 10..14`), fixed `T_s=20 s` / `dt=0.5 ms` / `burn_in=2 s` / `nperseg=2048` / `6–18 Hz` alpha band, explicit tolerances, and pre-signature `/home/hamm` refactor + blind parameter freeze requirement.
- **Tests, notebooks & docs (#10–#16 + internal `CV=0.625`):** Added live public-API runtime checks to all 6 `p6/test_*_p6.py` suites; stripped repo paths from all 6 new notebooks and re-exported HTMLs; removed hard-coded `13` from `docs/start/replications.md` and `frontend/midend/backend` jargon from `jaxfne-core/SKILL.md`; fixed `BRU-Q2D` `CV=0.625` and `420 s` timeout wording in `brunel2000/p6/RESULT_P6.md`.
