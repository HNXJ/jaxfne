# lee2025 claim ledger

Source: Lee, Pennartz & Mejias (2025), *PLOS Comput Biol* 21(9):e1013469 (`prereg/P3_v2_draft.md`, unsigned).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| LEE-P2-CW | Stage-0 `512`-matrix feasible contrast partition & `256`-pair edge deltas | P2 | api-qualified | `135/76/4/297` (`CoCoPC` `input=1.0, offset=0.5`: `78` universal); `VIP->VIP +59`, `SST->PV -67` | Exact KKT & Euler batch (`CALIBRATION.md`); `173/512` in `[135, 215]` | `CALIBRATION.md`, `score_p6.json` |
| LEE-P6-API-RELU | Native `emitter="rate"` `transfer="relu"` + Layer-1/2/3 stability + Stage-1 unseen Hebbian PC | P6 | api-qualified | KKT err `9.54e-8`; cont+delay unstable controls caught; unseen MSE `0.03731` vs `0.04047` shuffled & `0.04092` `lr=0` + 4 ablations (set to the receipt 2026-12-24, `../notes/NOTE_2026-12-24_result_p6_and_173.md`) | API qualification (full MNIST Stage-1 scale open); `P3` unsigned | `score_p6.json` |
| LEE-P3-V2-TRACK12 | Held-out `seeds 20–24` ReLU stability separation + Stage-1 unseen/deranged Hebbian PC | P3_v2 | pass (Track 1+2); full-scale DEFERRED | `disagreements=0`; `5/5` Stage-1 pass (`mean_hebbian=0.02618` vs `0.03599` shuffled & `0.03432` null) | Track 1+2 pass; Fig. 7 `173/512` & full MNIST `DEFERRED` | `../p3_v2/score_p3_v2.json` |
