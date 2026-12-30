# Destexhe 2009 Fig. 6B: recovery protocol v2 (DRAFT, NOT OWNER-SIGNED)

Scope: single-parameter recovery check for `6B` (2000-cell cortical network), currently `"recovery open"` under `artifacts/etudes/meta/VERDICT_SCALE.md`. Destexhe Figs. 3 and 4 (`O-DESTEXHE34`), `1D` (`recovery pass (considerable)`), and strict `RESULT_P3.md` (`FAIL`, `0/5` on seeds `9..13`) are preserved untouched.

## Prior exposure (disclosed before confirmation)

- Strict first run (`../RESULT_P3.md`, `gi = 67.0 nS`, seeds `9..13`): `0/5` pass (`3` died, `2` alive at `46 Hz`, `CV_ISI = 2.606, 2.604`, `e = 0.055, 0.054 > 0.05`).
- Prior recovery v1 (`PREREG_recovery_1d6b.md`, `RESULT_recovery_1d6b.md`, `gi = 75.0 nS`, held-out seeds `20..24`): `4/5` alive, `2/5` pass (`21, 23` overshot `CV_ISI` at `e = 0.068, 0.069`; `20` died at `2.39 s`).
- Pilot sweep on seeds `0, 1, 2` ONLY (6 candidates around `(6.0, 75.0, 5.0)`):
  - **`(ge=6.0, gi=78.0, b=5.0)`**: `alive=3/3`, `pass=3/3`, `CV=[2.5425, 2.5087, 2.4970]` (`max_e=0.02936 <= 0.03`), `CC=[0.00773, 0.00512, 0.00433]` (**selected — single-parameter change `gi: 67.0 -> 78.0 nS`, `+16.4%`**).
  - `(ge=6.0, gi=82.0, b=5.0)`: `alive=2/3`, `pass=2/3` (`CC=0.108` on dead seed 0).
  - `(ge=6.2, gi=75.0, b=5.0)`: `alive=3/3`, `pass=2/3` (`max_e=0.0516`).
  - `(ge=6.5, gi=78.0, b=5.0)`: `alive=3/3`, `pass=2/3` (`max_e=0.0500`).
  - `(ge=6.0, gi=75.0, b=4.0)`: `alive=2/3`, `pass=2/3` (`CC=0.0352` on dead seed 1).
  - `(ge=6.0, gi=75.0, b=6.0)`: `alive=0/3`, `pass=0/3` (`CC=0.101-0.127`).
- Fresh confirmation seeds **`30, 31, 32, 33, 34`** have **never** been run before this freeze.

## Recovery settings (frozen)

- Only one parameter differs from `../RESULT_P3.md`: **`gi_nS: 67.0 -> 78.0 nS`** (`+16.4%`, `size: "minimal"`).
- All other parameters identical to `../RESULT_P3.md` and `PREREG_recovery_1d6b.md`: `N = 2000` (`1600 RSweak + 400 FS`), `p = 0.02` (`capped_bernoulli`, no autapses), `ge = 6.0 nS`, `tau_E = 5 ms`, `tau_I = 10 ms`, `E_E = 0 mV`, `E_I = -80 mV`, `delay = 0.1 ms`, `RSweak b = 5.0 pA`, `Vpeak = -50.0 mV`, `EL = -60.0 mV`, `dt = 0.1 ms`, CPU `float32`, `50 ms` Poisson kick (`25%` of RS cells, `286 Hz`, `6 nS` AMPA) + `10.0 s` free run.
- Held-out confirmation seeds: **`30, 31, 32, 33, 34`**.

## Criteria and mandatory mechanism-removal controls

1. **Per-seed criteria (identical to `../prereg/P3_v3_signed.md`):**
   - `E1`: at least one spike in the last `1.0 s` of the `10.0 s` free run.
   - `E2`: `e = |CV_ISI - 2.47| / 2.47 <= 0.05`.
   - `E3`: `|CC - 0.005| <= 0.01` (whole-run CC, 5 ms disjoint bins; active-window CC also reported).
2. **Aggregation:** `>= 4 of 5` fresh held-out seeds (`30..34`) pass `E1 & E2 & E3`.
3. **Mandatory controls (seeds `30, 31`):**
   - `C1` (`6A` strong adaptation, `RS b = 40.0 pA`, `gi = 78.0 nS`): must fail `E1` (dead by `10 s`) on `2/2` seeds.
   - `K_no_rec` (`ge = 0.0 nS, gi = 0.0 nS`, same kick): must fail `E1` (dead by `10 s`) on `2/2` seeds.
4. **Verdict rule:** `recovery pass (minimal)` **iff** `>= 4/5` held-out seeds `30..34` pass `E1 & E2 & E3` **and** `C1` dies `2/2` **and** `K_no_rec` dies `2/2`. Otherwise `6B` stays `recovery open`.
