# Destexhe 2009 Figs. 1D and 6B: recovery protocol (DRAFT, NOT OWNER-SIGNED)

Scope: honest, mechanism-preserving recovery check for `1D` (LTS single-cell) and `6B` (2000-cell cortical network), both currently `"recovery open"` under `artifacts/etudes/meta/VERDICT_SCALE.md`. Destexhe Figs. 3 and 4 (`O-DESTEXHE34`) and `dashboard/sources.json` are not touched.

Strict first runs preserved beside this recovery:
- `1D`: `../RESULT_FIGS1_4.md` (`FAIL`: `29/10` spikes, first `9.8/20.5 ms`, mean ISI `13.69/35.74 ms`, rebound `4/2`, ISI ratio `1.19 < 1.2`).
- `6B`: `../RESULT_P3.md` (`FAIL`: `0/5` seeds `9..13` pass `E1-E3`; 3 died, 2 alive at `46 Hz`, `CV 2.606/2.604`, `e = 0.055/0.054 > 0.05`).

## Prior exposure (disclosed before confirmation)

- **`1D` (deterministic single cell):** Exploratory single-cell sweeps ran outside the repo against `../figs1_4/fig1_digitized.json` (`Vpeak`, `VT`, `EL`, `Vreset`, `a`, `b`, `gL`, `tauw`, `dt`, `amp`).
  - `Vpeak_mV = -40.0` alone recovered the qualitative claim (`r = 1.424 >= 1.2`, `reb = 2`) and `5/7` quantitative checks (failing `D1: 17 vs 10`, `D3: 23.61 vs 35.74 ms`).
  - `Vpeak_mV = -40.0, VT_mV = -48.0, a_nS = 30.0` (keeping `b = 0.0`) passed `7/7` quantitative checks and the qualitative claim (`n = 11`, `D2 = 20.0 ms`, `D3 = 34.3 ms`, `r = 2.376`, `reb = 2`, `H2 = 43.9 ms`).
- **`6B` (pilot seeds `0, 1, 2` only):** Exploratory CPU `float32` runs tested seed `0` at default (`gi = 67`: alive, `CV 2.575, e = 0.0424`), `vpeak = -40` (died), `b = 3, 4` (`e > 0.05`), `ge = 7` (`e = 0.1075`), `gi = 60` (died), `gi = 80` (2/3 died on seeds `0, 1`), and **`gi = 75.0 nS`** (`3/3` pass on seeds `0, 1, 2`: `CV = 2.559, 2.433, 2.513`, `e = 0.036, 0.015, 0.017`, `CC = 0.0035, 0.0055, 0.0054`, all alive at `10 s`). Control `6A` (`RS b = 40 pA`) died at `0.096 s` on seed `0`.
- Held-out `6B` seeds **`20, 21, 22, 23, 24`** have **never** been run before this freeze.

## Recovery settings (frozen)

### `1D` — LTS single cell (`size`: `"considerable"`)
Only three fields differ from `DESTEXHE_CELL_DEFAULTS["LTS"]`:
- `Vpeak_mV`: `-50.0` → `-40.0 mV` (spike-detection threshold unstated in paper; baseline used authors' `VTR = -50 mV`, clipping the exponential upstroke at `VT`; `-40.0 mV` is close to `VT + 5*Delta`).
- `VT_mV`: `-50.0` → `-48.0 mV` (`+2.0 mV`; paper §2.3 indexes `VT_i` by cell type without printing per-type values, gap `G7`).
- `a_nS`: `20.0` → `30.0 nS` (`+50%` over printed `0.02 uS`).
- All other parameters unchanged (`C = 200 pF`, `gL = 10 nS`, `EL = -60 mV`, `Delta = 2.5 mV`, `Vreset = -60 mV`, `tauw = 600 ms`, `b = 0.0 pA`, `Tref = 2.5 ms`, `dt = 0.1 ms`, pulse `±250 pA` for `400 ms` from `200 ms`, total `1000 ms`).
- Sensitivity row reported beside primary (not scored for verdict): `Vpeak_mV = -40.0` only.

### `6B` — 2000-cell cortical network (`size`: `"minimal"`)
Only one parameter differs from `RESULT_P3.md`:
- `gi_nS`: `67.0` → `75.0 nS` (`+11.9%` inhibitory synaptic conductance quantum).
- All other settings identical to `RESULT_P3.md`: `N = 2000` (`1600 RSweak + 400 FS`), `p = 0.02` (`capped_bernoulli`, no autapses), `ge = 6.0 nS`, `tau_E = 5 ms`, `tau_I = 10 ms`, `E_E = 0 mV`, `E_I = -80 mV`, `delay = 0.1 ms`, `RSweak b = 5.0 pA`, `Vpeak = -50.0 mV`, `EL = -60.0 mV`, `dt = 0.1 ms`, `float32` CPU, `50 ms` Poisson kick (`25%` of RS cells, `286 Hz`, `6 nS` AMPA) followed by `10.0 s` continuous free run.
- Held-out confirmation seeds: **`20, 21, 22, 23, 24`**.

## Criteria and mandatory mechanism-removal controls

### `1D`
1. **Qualitative claim:** `ISI_last / ISI_first >= 1.2` AND `>= 1` post-hyperpolarization rebound spike.
2. **Quantitative checks (`D1-D4`, `H1-H3`, identical to `../figs1_4/run_figs1_4.py`):**
   - `D1`: `|n - 10| <= 1`; `D2`: `|first - 20.5| <= 5.0`; `D3`: `|mean_ISI - 35.74| <= 0.15 * 35.74`; `D4`: `|reset - rest| <= 2.0`.
   - `H1`: `|rebound - 2| <= 1`; `H2`: `|reb_lat - 40.1| <= 10.025`; `H3`: `|min_V - (-19.18)| <= 0.15 * 19.18`.
3. **Control `K3` (`a_nS = 0.0`, all else equal to recovery):** must break the qualitative claim (`claim == False`: `r < 1.2` or `rebound == 0`).
4. **Verdict:** `recovery pass (considerable)` iff qualitative claim holds AND `7/7` checks pass AND `K3` fails the claim; else `recovery open`.

### `6B`
1. **Per-seed criteria (identical to `../prereg/P3_v3_signed.md`):**
   - `E1`: at least one spike in the last `1.0 s` of the `10.0 s` free run.
   - `E2`: `e = |CV_ISI - 2.47| / 2.47 <= 0.05`.
   - `E3`: `|CC - 0.005| <= 0.01` (whole-run CC, 5 ms disjoint bins; active-window CC also reported).
2. **Aggregation:** `>= 4 of 5` held-out seeds (`20..24`) pass `E1 & E2 & E3`.
3. **Controls (seeds `20, 21`):**
   - `C1` (`6A` strong adaptation, `RS b = 40.0 pA`, `gi = 75.0 nS`): must fail `E1` (dead by `10 s`) on `2/2` seeds.
   - `K_no_rec` (`ge = 0.0 nS, gi = 0.0 nS`, same kick): must fail `E1` (dead by `10 s`) on `2/2` seeds.
4. **Verdict:** `recovery pass (minimal)` iff `>= 4/5` held-out seeds pass `E1 & E2 & E3` AND `C1` dies on `2/2` seeds AND `K_no_rec` dies on `2/2` seeds; else `recovery open`.
