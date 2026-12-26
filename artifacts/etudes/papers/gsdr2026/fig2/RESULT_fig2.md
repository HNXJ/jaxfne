# GSDR 2026 Fig. 2: result

Script and receipt paths are relative to this folder.

Criteria: `PREREG_fig2.md` (**draft, not owner-signed**, committed at 95cffea7 before any optimizer
run). Script `run/run_fig2.py`, receipt `run/fig2_score.json`; jax 0.10.2, CPU float32. The script
was not yet committed when it ran (the receipt's `code_sha` is the criteria commit). The committed
script reproduces the 100 scored GSDR distances of the receipt (post hoc run below).

## Verdicts

| Panel (seed) | GSDR distance | GD distance | SGD distance | Verdict |
|---|---|---|---|---|
| 2A (101) | 0.146 (reach) | 5.399 (stuck) | 5.465 (stuck) | **partial** (capped by P) |
| 2B (102) | 0.130 (reach) | 5.399 (stuck) | 5.341 (stuck) | **partial** (capped by P) |
| 2C (103) | 2.861 (no) | 5.399 (stuck) | 5.368 (stuck) | **partial** |

**P: fail.** Over 100 seeds GSDR reaches in 0.20 (0.81 are within 0.5 of the minimum at some
iteration; median final distance 1.36). GD and SGD are stuck in 1.00.

Controls gave the required outcomes: K1 reaches in 0.00; K2 (GD from (0.3, 0.3)) ends at distance
0.000, so the detector does see the basin. **K1 is confounded and does not show that GSDR's success
comes from exploration**: besides setting the stochastic scale to 0 it lowers the inner step from
0.1 to 0.01 and removes momentum, which leaves close to gradient descent at step 0.01 (median final
distance 5.43; GD 5.40). K1 is kept as written; the arm below is reported beside it.

## Post hoc: only the stochastic term removed

Added after review; not a criterion and it changes no verdict (`run/posthoc_fig2_scale0.py`,
`run/fig2_posthoc_scale0.json`). Stochastic scale 0, everything else as scored (inner SGD 0.1 with
momentum 0.4; `a` still walks and scales the inner step by $1 - a$). Seeds 1000 to 1099.

| Arm | Reach at the end | Within 0.5 at some iteration | Median final distance |
|---|---|---|---|
| GSDR, as scored | 0.20 | 0.81 | 1.36 |
| stochastic term removed | 0.12 | 0.75 | 1.41 |
| K1 (term removed, step 0.01, no momentum) | 0.00 | 0.00 | 5.43 |

Paired by seed: both reach in 1, only the scored arm in 19, only the arm without the term in 11
(exact McNemar, two-sided, p = 0.20). These 100 seeds do not show that the stochastic term raises
the reach share. On the panel seeds the arm without the term ends at 0.878 (101), 1.248 (102) and
2.232 (103): the single runs 2A and 2B reach only with the term.

Also reported: `jaxfne.optim.gsdr_transform` with its defaults reaches in 0.00 (median 3.53).

## What the runs show

- On the panel seeds GD and SGD end near (-3.8, -3.8), on the diagonal $x_1 = x_2$, about 1.5 from
  the figure's end point (-2.85, -2.7). The GD end point is a local minimum of the mean function
  (gradient norm 4e-6, Hessian positive; `run/fig2_posthoc_scale0.json`).
- The GSDR stochastic term is `noise * params` (the same form in the authors' `optimizers.py`). Its
  share $a$ starts at 0 and moves only after an improving step; final $a$ in panels A and B was 0.17
  and 0.27.

## Sensitivity (30 seeds; reach share at the end)

| Change | Reach |
|---|---|
| GD step 0.001 to 0.1 | 0.00 at every step |
| SGD step 0.001, 0.003, 0.02, 0.05, 0.1 | 0.00, 0.00, 0.00, **0.90**, 0.03 |
| GSDR inner step 0.01, 0.03; momentum 0 | 0.30, 0.57, 0.27 |
| GSDR C 1.5, 2, 10 | 0.07, 0.13, 0.57 |
| GSDR checkpoint 10, 50 | 0.23, 0.27 |
| GSDR stochastic scale 0, 0.1, 0.3, 3 | 0.13, 0.10, 0.03, 0.47 |
| GSDR a fixed 0.5, 1; a from 0.5, 1 | **0.87, 0.93, 0.73, 0.97** |
| GSDR loss without offset; eta 0.5 (no noise) | 0.20, 0.53 |
| start (-4.1, -3.7), (-3.8, -4.1), GSDR | 0.30, 0.33 (GD, SGD 0.00) |
| clipped to [-5, 5], GSDR | 0.20 (GD, SGD 0.00) |

## Post hoc diagnostic: moving the minimum off the origin

Added after the scored run; not a criterion and it changes no verdict
(`run/diag_fig2_shift.py`, `run/fig2_diag_shift.json`, 30 seeds). The stochastic term is
multiplicative (`noise * params`), so it can pull toward zero, where the paper's function has its
minimum (inferred). Reach share with the minimum moved:

| Setting | at (0, 0) | at (2, 2) | at (-2, 2) |
|---|---|---|---|
| defaults | 0.17 | 0.33 | 0.33 |
| a fixed 1 | 0.93 | 0.10 | 0.03 |
| a from 1 | 0.97 | 0.00 | 0.03 |
| C 10 | 0.57 | 0.47 | 0.57 |

At the scored settings (defaults) reach does not fall when the minimum is moved (0.17, 0.33,
0.33). At $a = 1$ (fixed, or as start value) it falls from 0.93-0.97 to 0.00-0.10, and with the
minimum at (-2, 2) 0.77 to 0.80 of those runs end at the origin. **The high reach at large $a$
depends on the minimum being at the origin** (drift to zero; tested at $a = 1$ only, so for the 0.5
settings of the sensitivity table it is inferred).

## Which claims depend on the choices

- "Gradient methods stay in local minima": GD does not reach at any step tried; SGD reaches in
  0.90 at step 0.05, 0.03 at 0.1 and 0.00 at the smaller steps. It depends on the SGD step, which the paper does not state.
- "GSDR reaches the global minimum": depends on $a$, $C$ and the stochastic scale; at large $a$ also
  on the minimum being at the origin. At the library defaults it is not reproduced as a typical
  outcome.
- The paper's end point of GD and SGD is not reproduced at the chosen step.

## Proposed statuses (HN decides; `dashboard/sources.json` unchanged)

2A, 2B, 2C: `partial`, evidence this file, note "GSDR reaches in 0.20 of 100 seeds; GD and SGD
stuck at step 0.01 (SGD reaches in 0.90 at 0.05); without the stochastic term GSDR reaches in 0.12;
all hyperparameters unstated; criteria unsigned". `not run` is the alternative if HN does not accept
criteria built on unstated values. 2C is `partial` by the letter of the rule only: GSDR does not
reach, and the credit is for the baselines being stuck at our step.

## Open

- The authors' `optimizers.py` multiplies the step by $t^2 (1 - e^{-t/10})$, $t$ iterations since
  the last best. `gsdr_mcdp_transform` holds `lambda_d` constant and its docstring says no
  functional form is recorded. Not tested here; whether Fig. 2 used that schedule is unknown.
  Note 2026-12-24: the option `lambda_schedule="authors"` now exists and is off by default, and the
  docstring records the form; the Fig. 2 run used the constant. No number or status above changed.
- Steps, $C$, $a$, the SGD noise and the loss are questions for the authors (HN is one).
