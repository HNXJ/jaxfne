# lee2025 claim ledger

Source: Lee, Pennartz & Mejias (2025), *PLOS Comput Biol* 21(9):e1013469 (`prereg/P3_v2_draft.md`, unsigned).

| id | claim (paper) | prereg | verdict | value | reason | evidence |
|---|---|---|---|---|---|---|
| LEE-P2-CW | Stage-0 `512`-matrix feasible contrast partition & `256`-pair edge deltas | P2 | api-qualified | `135/76/4/297` (`CoCoPC` `input=1.0, offset=0.5`: `78` universal); `VIP->VIP +59`, `SST->PV -67` | Exact KKT & Euler batch (`CALIBRATION.md`); `173/512` in `[135, 215]` | `CALIBRATION.md`, `score_p6.json` |
| LEE-P6-API-RELU | Native `emitter="rate"` `transfer="relu"` + Layer-1/2/3 stability + Stage-1 unseen Hebbian PC | P6 | api-qualified | KKT err `9.54e-8`; cont+delay unstable controls caught; unseen MSE `0.03058` vs `0.03825` shuffled & `0.03855` `lr=0` + 4 ablations | API qualification (full MNIST Stage-1 scale open); `P3` unsigned | `score_p6.json` |
