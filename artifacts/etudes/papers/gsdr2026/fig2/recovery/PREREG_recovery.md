# GSDR 2026 Fig. 2 (panels 2A, 2B, 2C): recovery criteria

**DRAFT, NOT OWNER-SIGNED; criteria frozen before any run on held-out confirmation seeds `2000..2099`** per HN's `2026-12-25` ruling (`artifacts/etudes/meta/VERDICT_SCALE.md`: *"score with best guess, rescale or adjust to recover ; conditional pass with recovery"*).

## Prior exposure

1. Strict first run (`../RESULT_fig2.md`, `../PREREG_fig2.md`): panels `2A` (seed `101`), `2B` (seed `102`), `2C` (seed `103`), and population seeds `1000..1099` with legacy `gsdr_mcdp_transform` defaults (`a_rule="legacy"`, `reset_inner_state=False`, `deselection_threshold=3.0`). Outcome: `P: fail` (GSDR reach `0.20`, stochastic-removed `0.12`, exact McNemar `p = 0.20`; `K1` confounded).
2. Exploratory pilot on seeds `1000..1029` ONLY (held-out seeds `2000..2099` and panel seeds `101..103` were NEVER run during pilot selection):
   - `legacy_default`: `r@(0,0)=0.167`, `r_nostoch=0.133`, `r@(2,2)=0.433`, `r@(-2,2)=0.267`, `orig@(-2,2)=0.033`.
   - `a_rule="authors", reset_inner_state=True, C=3.0`: `r@(0,0)=0.667`, `r_nostoch=0.167`, `r@(2,2)=0.367`, `r@(-2,2)=0.100`, `orig@(-2,2)=0.167`.
   - `a_rule="authors", reset_inner_state=True, C=10.0`: `r@(0,0)=0.900`, `r_nostoch=0.300`, `r@(2,2)=0.267`, `r@(-2,2)=0.167`, `orig@(-2,2)=0.233` (**selected** — simplest configuration with `r@(0,0) >= 0.85` and highest shifted-minimum reach; avoids the strong origin-drift of `lr=0.03` where `orig@(-2,2)=0.633–0.900` and `a_init=0.5` where `orig@(-2,2)=0.633`).

## Recovery configuration (`size`: `"considerable"`)

Single frozen configuration using ONLY existing `jaxfne.optim.gsdr.gsdr_mcdp_transform` options:

| Parameter | Legacy (`RESULT_fig2.md`) | Recovery | Reason |
|---|---|---|---|
| `a_rule` | `"legacy"` | `"authors"` | Match authors' `optimizers.py` update rule for mixing weight `a` |
| `reset_inner_state` | `False` | `True` | Match authors' reset of inner optimizer state on deselection |
| `deselection_threshold` (`C`) | `3.0` | `10.0` | Unstated in Fig. 2; reduces premature resets during stochastic exploration |
| `inner_optimizer` | `optax.sgd(0.1, momentum=0.4)` | unchanged | Same as `PREREG_fig2.md` |
| `a_init`, `a_dynamic`, `a_step` | `0.0`, `True`, `0.1` | unchanged | Same as `PREREG_fig2.md` |
| `stochastic_scale` | `1.0` | unchanged | Paper's stochastic exploration term kept |
| `lambda_schedule`, `lambda_d`, `checkpoint_n` | `"constant"`, `1.0`, `5` | unchanged | Same as `PREREG_fig2.md` |

Classification: **`considerable`** (changes two algorithm-rule flags plus the unstated deselection threshold `C`, and `RESULT_fig2.md` already showed Fig. 2's hyperparameters are unstated).

## Fixed held-out criteria (`N_ITER = 1000`, `START = (-4.0, -3.9)`, `RADIUS = 0.5`, `L = F + 4`, CPU `float32`)

Confirmation seeds: **`2000..2099` (100 fresh held-out seeds)** plus panel seeds **`101` (`2A`), `102` (`2B`), `103` (`2C`)**.

| Id | Statement |
|---|---|
| `R1` | On held-out seeds `2000..2099`: GSDR recovery reaches `(0, 0)` (`dist <= 0.5`) in `>= 0.80`; matched GD and SGD (`step = 0.01`) stay stuck (`dist > 0.5`) in `>= 0.80` |
| `R2` | Per panel (`2A: 101`, `2B: 102`, `2C: 103`): GSDR recovery reaches `(0, 0)` AND both GD and SGD stay stuck |
| `R3` | Mandatory mechanism-removal control `K_nostoch` (`stochastic_scale = 0.0`, every other recovery parameter identical): reach `<= 0.30` on `2000..2099` AND exact two-sided McNemar `p < 0.001` paired by seed vs recovery arm |
| `R4` | Diagnostic `K_nodesel` (`deselection_threshold = 1e9`, every other recovery parameter identical) on `2000..2099` — reported beside `R3` to separate stochastic exploration from deselection |
| `R5` | Diagnostic shifted minima at `(2.0, 2.0)` and `(-2.0, 2.0)` on held-out seeds `2000..2029` (30 seeds each) — reported transparently (origin-drift caveat) |
| `R6` | Positive basin-detector control `K_basin`: GD started at `(0.3, 0.3)` reaches `(0, 0)` (`dist <= 0.5`) |

## Panel status rule (strict verdict stays readable)

- Strict status of `2A`, `2B`, `2C` stays **`"fail"`** (`../RESULT_fig2.md`, `P: fail` at `0.20` reach).
- A panel receives a `recovery` block (`recovery pass (considerable)`) **if and only if** `R1`, `R3`, and `R6` all pass **and** that panel's seed passes `R2`. Otherwise it stays strict `"fail"` without a `recovery` block (`recovery open`).
