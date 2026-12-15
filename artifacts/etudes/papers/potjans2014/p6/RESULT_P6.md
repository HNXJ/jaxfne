# RESULT_P6 — Potjans & Diesmann (2014) Public-API Qualification

**Verdict:** `off` (`0.1`-scale `P3 v2` verdict preserved; `POT-P6-API` `api-qualified`).

- **Public-API qualification (`n=800`, `1.0 s`, fresh seeds `100, 101`, CPU `float32`):** `jaxfne.construct` + `model.simulate` (`lif`) and `p3v2_estimands` execute with finite 8-population trajectories, but the compact `n=800` regime itself fails ordering and inhibition checks (`O-ORD` fails on both seeds `100, 101`; `O-IE` at layer 5 fails on seed `100`; `L5E` fires at `21.63 Hz` / `15.73 Hz` vs paper `7.59 Hz`).
- **Preserved `P3 v2` verdict:** `0.1`-scale `P3 v2` (`7,717` cells vs ~77k full model, `10 s`, `RESULT_P3.md`) remains `off`: `R-L4E`, `R-L6E`, and `O-ORD` hold, while `R-L23E`, `R-L5E`, `O-IE` (layer 5), and `CV` (`L6E`, `L6PV`) fail.
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)
