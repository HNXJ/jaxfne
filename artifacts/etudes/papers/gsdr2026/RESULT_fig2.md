# GSDR 2026 Fig. 2: result

Criteria: `PREREG_fig2.md` (**draft, not owner-signed**, committed at 95cffea7 before any optimizer
run). Script `run/run_fig2.py`, receipt `run/fig2_score.json`; jax 0.10.2, CPU float32. The script
was not yet committed when it ran; it is committed unchanged with the receipt.

## Verdicts

| Panel (seed) | GSDR distance | GD distance | SGD distance | Verdict |
|---|---|---|---|---|
| 2A (101) | 0.146 (reach) | 5.399 (stuck) | 5.465 (stuck) | **partial** (capped by P) |
| 2B (102) | 0.130 (reach) | 5.399 (stuck) | 5.341 (stuck) | **partial** (capped by P) |
| 2C (103) | 2.861 (no) | 5.399 (stuck) | 5.368 (stuck) | **partial** |

**P: fail.** Over 100 seeds GSDR reaches in 0.20 (0.81 pass within 0.5 of the minimum at some
iteration but do not end there; median final distance 1.36). GD and SGD are stuck in 1.00.

Controls behaved as required: K1 (no stochastic term) reaches in 0.00; K2 (GD from (0.3, 0.3))
ends at distance 0.000, so the detector does see the basin.

Also reported: `jaxfne.optim.gsdr_transform` with its defaults reaches in 0.00 (median 3.53).

## What the runs show

- GD and SGD end near (-3.8, -3.8), about 1.5 from the figure's end point (-2.85, -2.7): at step
  0.01 they stay in the first local minimum from the start. SGD stays on the diagonal
  $x_1 = x_2$, because the gradient of the $\eta$ term is symmetric there. The figure's SGD path
  leaves the diagonal, so the paper's SGD noise is something else (inferred).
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

## Post hoc diagnostic: the minimum sits where the noise drifts

Added after the scored run; not a criterion and it changes no verdict
(`run/diag_fig2_shift.py`, `run/fig2_diag_shift.json`, 30 seeds). A multiplicative walk
`x (1 + noise)` drifts to zero whatever the loss is, and the paper's function has its minimum at
zero. With the minimum moved:

| Setting | at (0, 0) | at (2, 2) | at (-2, 2) |
|---|---|---|---|
| defaults | 0.17 | 0.33 | 0.33 |
| a fixed 1 | 0.93 | 0.10 | 0.03 |
| a from 1 | 0.97 | 0.00 | 0.03 |
| C 10 | 0.57 | 0.47 | 0.57 |

With the minimum at (-2, 2) and $a = 1$, 0.77 to 0.80 of the runs still end at the origin. **The high
success at large $a$ is the drift to zero, not search.** A Fig. 2 success of GSDR on this function
is not by itself evidence that the method finds global minima.

## Which claims depend on the choices

- "Gradient methods stay in local minima": holds for GD at all steps tried and for SGD except at
  step 0.05. It depends on the SGD step, which the paper does not state.
- "GSDR reaches the global minimum": depends on $a$, $C$, the stochastic scale and on the minimum
  being at the origin. At the library defaults it is not reproduced as a typical outcome.
- The paper's end point of GD and SGD is not reproduced at the chosen step.

## Proposed statuses (HN decides; `dashboard/sources.json` unchanged)

2A, 2B, 2C: `partial`, evidence this file, note "GSDR reaches in 0.20 of 100 seeds; GD and SGD
stuck; all hyperparameters unstated; criteria unsigned". `not run` is the alternative if HN does not
accept criteria built on unstated values.

## Open

- The authors' `optimizers.py` multiplies the step by $t^2 (1 - e^{-t/10})$, $t$ iterations since
  the last best. `gsdr_mcdp_transform` holds `lambda_d` constant and its docstring says no
  functional form is recorded. Not tested here; whether Fig. 2 used that schedule is unknown.
- No script for Fig. 2 was found in `HNXJ/GSDR`. Steps, $C$, $a$, the SGD noise and the loss are
  questions for the authors (HN is one).
