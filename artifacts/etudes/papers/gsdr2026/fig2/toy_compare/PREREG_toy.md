# Toy comparison of the GSDR-MCDP optimizer: criteria

Written 2026-12-24, before the comparison was run. Exploratory runs before this file: a 2-seed timing
check of the runner (only the run time was read, no loss values). Not owner-signed.

## Question

On two toy functions, at equal numbers of loss evaluations, does `gsdr_mcdp_transform` with the three
options that follow the authors' code (`a_rule="judged"`, `lambda_schedule="authors"`,
`reset_inner_state=True`; "corrected") reach a lower best loss than the same optimizer with its default
(old) behaviour, plain SGD with momentum, and random search?

## Design

- Functions: Rastrigin 2-D, $f = 20 + \sum_i (x_i^2 - 10\cos 2\pi x_i)$, and the quadratic
  $f = \tfrac12 (x_1^2 + 10 x_2^2)$. Start $x_0 \sim U(-5.12, 5.12)^2$ per seed (same start for every arm).
- Seeds: 100 per function (0..99). The start, the random-search points and the GSDR keys derive from the seed.
- Budget: 150 loss evaluations per run. A `value_and_grad` call counts as one evaluation (this favours
  the gradient arms; a gradient is not free). Random search spends all 150 on points drawn uniformly from the
  start box.
- Arms: `sgd` (optax SGD, momentum 0.4); `random`; `gsdr_old` (defaults of `gsdr_mcdp_transform`, same inner
  SGD); `gsdr_corrected` (the three options above, same inner SGD). Inner learning rate fixed before running:
  0.005 for Rastrigin, 0.05 for the quadratic; no tuning of any arm. Everything else at the function defaults.
- GSDR arms receive the loss $f + 4$ (as in the Fig. 2 run, to keep the ratio rule defined) and the MCDP
  factors are all ones. Metrics use the raw $f$.
- Outcome per run: lowest raw $f$ over the 150 evaluated points ("best loss").

## Criteria

Primary (two comparisons, corrected against old, one per function; $\alpha = 0.025$ each):
paired by seed, $d_s = \log_{10}(\text{best}_{corrected,s}) - \log_{10}(\text{best}_{old,s})$, with best losses
floored at $10^{-12}$.

- **Corrected better**: median $d \le \log_{10} 0.5$ (a factor 2) and Wilcoxon signed-rank $p < 0.025$.
- **Corrected worse**: median $d \ge \log_{10} 2$ and $p < 0.025$.
- Otherwise: no difference by the rule. This is a reportable null, not a failure of the run.

Secondary, descriptive, same rule and thresholds: corrected against SGD and against random search; old against
SGD and against random search. No claim beyond the rule's verdict is made from these.

Also reported: per arm and function the median best loss with quartiles, and the success rate (best loss
$\le 1.0$ on Rastrigin, the global well; $\le 10^{-3}$ on the quadratic) out of 100.

## Limits

Two functions in 2-D, one budget, one inner step size per function, 100 seeds: this tests the option
changes only on these toys and says nothing about the Fig. 2 or Fig. 6 settings. The authors' schedule
$t^2 (1 - e^{-t/10})$ is large for $t \gtrsim 5$ and is applied here with an inner step size not chosen for
it; a poor result for `gsdr_corrected` can come from that mismatch and is reported as it comes.
