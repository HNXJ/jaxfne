# Mejias et al. (2016) — P3 Preregistration (DRAFT v2)

- **Status:** `DRAFT — UNSIGNED; no scored runs authorized until Hamm signs.`
- **Target:** Mejias JF, Murray JD, Kennedy H, Wang X-J (2016), *Feedforward and feedback frequency-dependent interactions in a large-scale laminar network of the primate cortex*, *Sci Adv* 2(11):e1601335 (`doi:10.1126/sciadv.1601335`, PMC5262462), Figs. 2–3 and 5–7.
- **Canonical Route:** `artifacts/etudes/papers/mejias2016/mejias2016_api.py` (`emitter="rate"` Wilson–Cowan laminar motif via `jaxfne.construct` + `model.simulate`; pre-signature prerequisite: refactor `run_rate_pilot`'s hard-coded `/home/hamm` default `out_dir` at `:360` to an explicit caller `--out` path and freeze the parameter table by SHA before scoring).
- **Note on `PREREG_P3.md`:** Preserves the original pinned `PREREG_P3.md` (`seeds 0..8` placeholder) untouched (`scripts/record_hashes.json`); this v2 draft sets the held-out evaluation seeds to `10..14` (disjoint from `seed 0` pilot).

## Simulation & Analysis Protocol (Fixed Before Signature)

- **Time grid & noise:** `T_s = 20.0 s`, `dt_ms = 0.5 ms` (`40,000` steps), `burn_in_ms = 2000.0 ms`, `sigma = 0.3` (`float32`, CPU), `N = 2` rate units (`E`, `PV`) per layer (`L23`, `L56`).
- **Spectral & Granger settings:** `rate_welch_psd` (`nperseg = 2048`, 50% overlap, Hann window); `granger_spectral` & `directionality_index` over gamma (`30–70 Hz`) and alpha (`6–18 Hz`, matching Eq. 2 / Fig. 5–6).
- **Pre-signature freeze requirement:** Freeze the exact weight/time-constant table in `PORT_SPEC.md` and confirm calibration independence (no tuning on `seeds 10..14`) prior to Hamm's signature.

## Proposed Estimands and Criteria (Aggregate Pass Rule: `>= 4 of 5` Fresh Seeds `10..14`)

1. **MEJ-R1 (Intralaminar rhythms, Fig. 2A–B):** Under baseline drive (`I_supra=8`, `I_infra=8`), isolated `L2/3` peak frequency lies in `[30, 70] Hz` and `L5/6` peak frequency lies in `[6, 18] Hz` (`alpha`); raising `I_supra` from `6` to `10` increases `L2/3` gamma peak power (`P_10 - P_6 > 0`).
2. **MEJ-R2 (Interlaminar modulation, Fig. 3):** In the coupled `L2/3 <-> L5/6` circuit (`L2/3E -> L5/6E` and `L5/6E -> L2/3I`), raising `I_infra` from `6` to `10` reduces `L2/3` gamma band power (`P_gamma(10) / P_gamma(6) <= 0.90`).
3. **MEJ-R3 (Directional frequency asymmetry, Fig. 5 / `DAI`):** In the bidirectional `V1 <-> V4` laminar motif, `DAI_{V1->V4}(30–70 Hz) >= +0.05` (feedforward gamma) and `DAI_{V1->V4}(6–18 Hz) <= -0.05` (feedback alpha), yielding `mDAI = (DAI(gamma) - DAI(alpha)) / 2 >= 0.05`.
4. **MEJ-R4 (Explicit failure bands & negative preservation):** Any seed where `L2/3` gamma peak `< 20 Hz`, `mDAI <= 0`, or trajectories are non-finite fails without post-hoc retuning. Because `1601335_SM.pdf` parameters remain unreachable (`SOURCE_P1.md` §4 `G6`), any pass is tagged `reproduced (conditional)` on the frozen `mejias2016_api.py` parameter set.
