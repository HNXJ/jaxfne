# Mejias et al. (2016) — P3 Preregistration (DRAFT v2)

- **Status:** `DRAFT — UNSIGNED; no scored runs authorized until Hamm signs.`
- **Target:** Mejias JF, Murray JD, Kennedy H, Wang X-J (2016), *Feedforward and feedback frequency-dependent interactions in a large-scale laminar network of the primate cortex*, *Sci Adv* 2(11):e1601335 (`doi:10.1126/sciadv.1601335`, PMC5262462), Figs. 2–5.
- **Canonical Route:** `artifacts/etudes/papers/mejias2016/mejias2016_api.py` (`run_rate_pilot`, `emitter="rate"` Wilson–Cowan laminar motif via `jaxfne.construct` + `model.simulate`).
- **Note on `PREREG_P3.md`:** Preserves the original pinned `PREREG_P3.md` untouched (`scripts/record_hashes.json`).

## Proposed Estimands and Criteria (Fresh Seeds `10..14`)

1. **MEJ-R1 (Intralaminar rhythms, Fig. 2A–B):** Under baseline drive (`I_supra=8`, `I_infra=8`), isolated `L2/3` peaks in the gamma band (`30–70 Hz`) and `L5/6` peaks in the alpha/low-beta band (`6–30 Hz`); raising `L2/3` input increases gamma peak power monotonically across the pilot sweep.
2. **MEJ-R2 (Interlaminar modulation, Fig. 3):** Coupling `L2/3 <-> L5/6` (`L2/3E -> L5/6E` and `L5/6E -> L2/3I`) reduces `L2/3` gamma power as `L5/6E` drive increases (`L5/6` drive vs `L2/3` gamma slope `< 0`).
3. **MEJ-R3 (Directional frequency asymmetry, Fig. 5 / `DAI`):** In the bidirectional `V1 <-> V4` laminar motif, spectral Granger causality yields `DAI_{V1->V4}(gamma 30–70 Hz) > 0` (feedforward gamma) and `DAI_{V1->V4}(alpha 6–18 Hz) < 0` (feedback alpha), giving `mDAI = (DAI(gamma) - DAI(alpha)) / 2 > 0`.
4. **MEJ-R4 (Explicit failure bands & negative preservation):** Any regime where `L2/3` gamma collapses below `20 Hz`, `mDAI <= 0`, or `rate` trajectories go non-finite is scored `FAIL` without post-hoc retuning. Because `1601335_SM.pdf` parameters remain unreachable (`SOURCE_P1.md` §4 `G6`), any pass is explicitly tagged `reproduced (conditional)` on the calibrated `mejias2016_api.py` parameter set.
