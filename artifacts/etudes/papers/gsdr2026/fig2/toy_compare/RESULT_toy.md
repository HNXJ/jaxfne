# Toy comparison of the GSDR-MCDP optimizer: result

Criteria: `PREREG_toy.md` (written before the run, not owner-signed). Script: `run_toy_compare.py`;
numbers: `toy_compare.json`. One run, 100 seeds per function, 150 loss evaluations per run, 154 s on 4 CPU
workers. Code: the working tree of the branch that added the options.

## Primary: corrected against old (rule: median factor 2 and $p < 0.025$)

| Function | Median best loss, old | Median best loss, corrected | Median ratio (corrected / old) | Seeds corrected lower / old lower | Wilcoxon $p$ | Verdict by the rule |
|---|---|---|---|---|---|---|
| Rastrigin 2-D | 4.98 | 3.06 | 0.97 | 73 / 27 | 1e-4 | no difference |
| Quadratic 2-D | 2.8e-18 | 3.4e-3 | 3e9 (old's best floored at 1e-12) | 0 / 100 | 4e-18 | corrected worse |

## All arms

| Function | Arm | Median best (quartiles) | Success, of 100 |
|---|---|---|---|
| Rastrigin 2-D (success: best $\le 1$) | SGD | 16.4 (5.0 to 24.9) | 8 |
| | random search | 4.56 (2.99 to 5.68) | 2 |
| | GSDR old | 4.98 (2.03 to 9.95) | 14 |
| | GSDR corrected | 3.06 (0.99 to 7.96) | 38 |
| Quadratic 2-D (success: best $\le 10^{-3}$) | SGD | 2.1e-12 (4.9e-13 to 6.1e-12) | 100 |
| | random search | 0.27 (0.11 to 0.55) | 0 |
| | GSDR old | 2.8e-18 (4.8e-20 to 1.2e-15) | 100 |
| | GSDR corrected | 3.4e-3 (5.1e-6 to 8.6e-2) | 46 |

Secondary comparisons by the same rule: on Rastrigin, corrected is better than SGD (ratio 0.27) and not
different from random search (0.64); old is not different from SGD or random search. On the quadratic,
corrected is worse than SGD, better than random search; old is better than random search. Old against SGD:
no difference by the rule (median ratio 0.60 after flooring at $10^{-12}$); the floor truncates most old runs
(91 of 100) and 36 SGD runs, so the size of the difference is not resolved.

## Reading

- On Rastrigin the primary rule gives a null: the median paired ratio is 0.97. The corrected arm wins on
  73 of 100 seeds and has 38 runs with best loss $\le 1$ against 14 (both descriptive, not part of the rule), so
  the effect is on the lower tail of the distribution, not the median. That threshold also admits the four
  local minima next to the origin (loss 0.995), so the preregistered phrase "the global well" was wrong for
  it. Post hoc, runs below 0.99 (the global well): corrected 18, old 4, SGD 0, random search 2. Of the
  38 corrected runs, 20 lie in $[0.99, 1]$; all 8 SGD runs do. The options were not run one at a
  time, so which of the three carries it is unknown.
- On the quadratic the corrected arm is clearly worse (median best loss 3.4e-3, upper quartile 8.6e-2).
  The likely cause (inferred, not isolated by a run) is the authors' factor $t^2 (1 - e^{-t/10})$, which
  is about 10 at $t = 5$ and 63 at $t = 10$: with an inner step size chosen for a unit multiplier the steps
  overshoot. That is a mismatch of step size and schedule, not a test of the authors' tuned setting.
- Arm identity: the corrected arm used `a_rule="judged"`, `lambda_schedule="authors"` and
  `reset_inner_state=True`. `"judged"` is the writer's accept/revert variant, not the authors' rule, contrary
  to the wording of `PREREG_toy.md`; `a_rule="authors"` was not run. These results are not a test of the
  authors' algorithm as published.
- Two functions in 2-D and one budget: nothing here supports a claim for the Fig. 2 or Fig. 6 settings.
