# GSDR 2026 Fig. 2 (panels 2A, 2B, 2C): recovery result

Criteria: `PREREG_recovery.md` (**draft, not owner-signed; pinned and committed at `ebaa817128ba1dd2771600f8e4efb27b70debf0f` before any held-out run on seeds `2000..2099`**).
Script: `run_fig2_recovery.py` · Receipt: `scores/fig2_recovery_score.json` · Backend: CPU (`float32`, `N_ITER = 1000`, `START = (-4.0, -3.9)`, `RADIUS = 0.5`).
Strict first run preserved beside this result: `../RESULT_fig2.md` (`P: fail`, `0.20` reach over seeds `1000..1099`, `K1` confounded, hyperparameters unstated).

**Label, 2026-12-28 (HN) — resolved 2026-12-30.** Panels `2A` and `2B` were held as `recovery open` until an independent method review ran. That review (`METHOD_REVIEW_fig2.md`, 2026-12-30) returned `VERDICT: ACCEPT WITH CAVEATS`: `2A` and `2B` read `recovery pass (considerable)` beside strict `fail` with all six caveats listed below; `2C` remains `recovery open`. No number in the receipt changed.

## Adjustment (`size`: `"considerable"`)

Only existing `jaxfne.optim.gsdr.gsdr_mcdp_transform` options were changed relative to `../RESULT_fig2.md`:
- `a_rule`: `"legacy"` → `"authors"` (matches authors' `optimizers.py` mixing-weight update)
- `reset_inner_state`: `False` → `True` (matches authors' inner-state reset on deselection)
- `deselection_threshold` (`C`): `3.0` → `10.0` (unstated in Fig. 2; chosen from pilot seeds `1000..1029`)
- All other options unchanged (`inner=SGD(0.1, momentum=0.4)`, `a_init=0.0`, `a_dynamic=True`, `stochastic_scale=1.0`, `lambda_schedule="constant"`, `lambda_d=1.0`, `checkpoint_n=5`).

## Held-out population outcomes (`seeds 2000..2099`, `n = 100`)

| Arm | Reach (`<= 0.5`) | Stuck (`> 0.5`) | Near origin | Median distance |
|---|---|---|---|---|
| GSDR recovery (`a_rule="authors", reset_inner_state=True, C=10`) | **0.81** | 0.19 | 0.81 | 0.00037 |
| GD (`step=0.01`) | 0.00 | **1.00** | 0.00 | 5.399 |
| SGD (`step=0.01`) | 0.00 | **1.00** | 0.00 | 5.388 |
| `K_nostoch` (`stochastic_scale=0.0`, all else identical) | **0.26** | 0.74 | 0.26 | 1.402 |
| `K_nodesel` (`C=1e9`, diagnostic) | 0.93 | 0.07 | 0.93 | 0.00012 |

Paired exact McNemar (`recovery` vs `K_nostoch`, `n = 100`): `both_reach = 18`, `only_recovery = 63`, `only_nostoch = 8`, `neither = 11`, **`exact two-sided p = 1.03e-11`**.
Positive basin-detector control `K_basin` (GD from `(0.3, 0.3)`): `distance = 0.0`, **`reach = true`**.

Criteria outcomes:
- **`R1` (`PASS`):** recovery reach `0.81 >= 0.80`; GD stuck `1.00 >= 0.80`; SGD stuck `1.00 >= 0.80`.
- **`R3` (`PASS`):** `K_nostoch` reach `0.26 <= 0.30` and exact McNemar `p = 1.03e-11 < 0.001`.
- **`R6` (`PASS`):** `K_basin` reaches `(0, 0)`.

## Panel outcomes (`R2`, seeds `101, 102, 103`)

| Panel (seed) | GSDR recovery dist | GD dist | SGD dist | `K_nostoch` dist | `R2` | Strict status | Derived state |
|---|---|---|---|---|---|---|---|
| `2A` (`101`) | `6.15e-5` (reach) | 5.399 | 5.465 | `9.63e-4` (reach) | pass | `fail` | **`recovery pass (considerable)`** |
| `2B` (`102`) | `4.18e-5` (reach) | 5.399 | 5.341 | 1.415 (stuck) | pass | `fail` | **`recovery pass (considerable)`** |
| `2C` (`103`) | `1.415` (stuck) | 5.399 | 5.368 | 1.411 (stuck) | fail | `fail` | **`recovery open`** |

Note on `2A` (`seed 101`): on that single seed `K_nostoch` also lands in the global basin (`9.63e-4`), whereas across the 100 held-out confirmation seeds `K_nostoch` falls from `0.81` to `0.26` (`p = 1.03e-11`).

## Diagnostics and scientific caveats

- **`R4` (`K_nodesel`, `C = 1e9`):** disabling genetic deselection *increases* held-out reach from `0.81` to `0.93` (median distance `1.16e-4`). On Fig. 2's noisy Rastrigin landscape, stochastic exploration — not deselection — drives the recovery.
- **`R5` (shifted minima, held-out seeds `2000..2029`, `n = 30` each):**
  - Minimum at `(2.0, 2.0)`: reach `0.233`, near origin `0.000`, median distance `1.343`.
  - Minimum at `(-2.0, 2.0)`: reach `0.167`, near origin `0.100`, median distance `1.379`.
  - Because the stochastic term is multiplicative (`noise * params`), reach drops sharply when the global minimum is moved off `(0, 0)`. This caveat stays visible beside the `recovery pass` state.
