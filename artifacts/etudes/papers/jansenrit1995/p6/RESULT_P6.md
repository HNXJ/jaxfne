# RESULT_P6 — Jansen & Rit (1995) Fig. 3 Qualification & API Gap

**Verdict:** `PASS` on scientific criteria (`JR-E1`–`JR-E4`, fresh seeds `100, 101` via `jaxfne.emitters_jansen_rit.simulate_jansen_rit`), `GAP` on canonical `Configuration` root-API integration (`JR-P6-API-CONFIG`).

- **Scientific qualification (`seeds=[100, 101]`):** Both fresh seeds reproduce all 6 regime classes (`noise, alpha, alpha, spike-wave, spike-wave, noise`), alpha sharpening (`C=135 > C=128`), spike-wave slowing (`C=675 < C=270`), and `C=135` EEG level (`5–10 mV`).
- **Honest P6-API gap:** `jaxfne.Configuration().emitter(family="jansen_rit")` raises `ValueError` because `simulate_jansen_rit` is exposed via `jaxfne.emitters_jansen_rit` rather than registered in `jaxfne.Configuration` / `construct` / `simulate`. Preserving `PUBLIC_EXPORTS == 209`, this gap is recorded honestly rather than masked; dashboard stage remains `P3` (`reproduced (conditional)`).
- **Receipts:** [score_p6.json](score_p6.json) · [manifest.json](manifest.json) · [LEDGER.md](LEDGER.md)

## Configuration route continuation (2026-12-20)

**Verdict:** `PASS` on `JR-E1`–`JR-E4`, `JR-P6-API-CONFIG` and `JR-P6-API-EQUIV` through `Configuration.emitter(family="jansen_rit")` → `construct` → `simulate` (seeds `100, 101`, `20 s` at `dt=0.1 ms`, CPU, float64). The gap above is closed by registering the family; the GAP receipt is preserved.

- **Route:** `n` independent columns; `jansen_rit_params` (`A, B, a, b, e0, v0, r, C`, with `C1..C4` = `C, 0.8C, 0.25C, 0.25C` unless given) and `jansen_rit_drive` (uniform `120`–`320` pulses/s, one draw held `2 ms`, seeded by `Simulation.seed`). `V_m` is `y1 − y2` (EEG-like proxy, mV); `spikes` is an all-False placeholder, and spike metrics report `no_spikes`/`None`.
- **Equivalence:** `JR-P6-API-EQUIV` compares the six scalar metrics per `C` and seed (route vs `run_c`), exactly equal. The `V_m` arrays are bit-identical for all six Fig. 3 `C` values (tested in `tests/test_jansen_rit_route.py`; an independent reviewer reproduced 324/324 column comparisons across `C`, seeds, `dt_ms`, hold and `n`).
- **Limits:** a float32 `V_m` store rounds the EEG (up to `4.8e-7`), so exact equality needs the float64 store used here; one run per seed; no inter-column coupling; the scientific criteria are those of `P3` (the route adds no new science claim). The `rate` family shares the all-False spikes convention but keeps its `0` spike metrics (not changed here).
- **Receipts:** [score_p6_route.json](score_p6_route.json) · [manifest_route.json](manifest_route.json)
