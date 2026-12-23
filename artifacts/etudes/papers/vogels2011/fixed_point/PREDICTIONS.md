# vogels2011 fixed-point study: predictions written before the runs

Unscored pilots (seeds >= 20). No prereg, criterion or verdict is touched. Written 2026-12-22 before any run of this study; committed
before the results.

## Derivation (rule as coded, `jaxfne/istdp_vogels2011.py`)

Step t, per edge: `a_x[t]` is the trace before this step's spike; `a_x[t+1] = (1 - dt/tau) a_x[t] + s_x[t]`; `dw[t] = eta (s_pre[t] (a_post[t] - alpha) + s_post[t] a_pre[t])`,
`s_pre` is the delayed arrival (emission + 1 step), same-step pre and post events count in neither term, `alpha = 2 rho0 tau`.
With `sum_{m>=1} (1 - dt/tau)^(m-1) = tau/dt`, an independent post train of rate r gives `E[a_post] = r tau` exactly, so for independent Poisson
trains the drift per unit time is `eta r_pre 2 tau (r_post - rho0)`. With correlated trains
`drift = eta [ 2 tau r_pre r_post - alpha r_pre + I ]`, `I = sum_k C(k dt) (1 - dt/tau)^(|k|-1)` (continuous limit: integral of C_pre,post(s) exp(-|s|/tau) ds).
At a stationary, unclamped synapse the mean drift is 0 whatever the weight fluctuation (the update does not contain w), so
`r_post = rho0 - I / (2 tau r_pre)`.

## P1 (step 1, rule only, independent Poisson, r_pre = 10 Hz, eta 1e-2, tau 20 ms, dt 0.1 ms, float64)

Drift (nS/s) = 0.004 (r_post - 3 Hz). Prediction: slope 0.004 +- 2 %, zero crossing 3.00 +- 0.03 Hz, at r_post = 1, 2, 3, 4, 6 Hz.
A defect in the order of operations or in alpha would move the zero crossing by more than 0.03 Hz.

## P2 (network, K_E = 160 and K_I = 40 per E cell as in the paper, weights unchanged)

Smaller networks keep the in-degree: epsilon = 160 / NE (E to all, I to all), weights 0.3 / 3 nS / plastic I-to-E as in the paper.
Not the paper's wiring statistics: the fraction of shared inputs between two cells grows by epsilon / 0.02.

- Prediction a (bounds): fraction of plastic I-to-E weights at 0 or at 100 nS in the last 5 s is < 1 %; the E mean over cells whose weights are all > 0 differs from the all-cell mean by < 0.05 Hz. If a held, >= 10 % of cells would sit at the floor.
- Prediction b (covariance): the per-synapse estimate `rho0 - I/(2 tau r_pre)` averaged over cells reproduces the measured E mean rate within 0.15 Hz (this is an identity at stationarity; it checks the derivation and the code). The cause is the synaptic suppression if (connected - unconnected) pairs carry >= 70 % of the excess: I_conn - I_unconn < 0 and (I_unconn - I_conn)/(2 tau r_pre) >= 0.7 x (rate - 3 Hz). Shared input would instead put >= 70 % in unconnected pairs.
- Prediction b2 (scaling, no free parameter): one spike changes the target's firing in proportion to its weight w = G / K_I at fixed total inhibition G, so (rate - 3 Hz) x K_I is constant: K_I x 4 (160) gives excess 0.25 x (range 0.15 to 0.40) of the K_I = 40 excess.
- Prediction c (implementation):
  - dt 0.1 -> 0.05 ms changes the excess by < 0.15 Hz;
  - eta 1e-2 -> 2.5e-3 changes it by < 0.15 Hz (the covariance term does not contain eta; a weight-fluctuation (Jensen) cause would shrink it toward 25 %).
- Prediction d (statistic): median over cells minus mean over cells is about -0.1 to -0.2 Hz (pilot: median 4.0, mean 4.15), so the gap stays > 0.8 Hz on either statistic; per-second course over the last 10 s is flat within 0.05 Hz.
- Prediction e (smallest size): the excess is a single-synapse effect, so it appears at every size with K fixed; the 10 000-cell value (1.1 to 1.2 Hz) is reproduced within 0.4 Hz at N = 500, 1000 and 2000, and the scan reports the smallest N tested.

## P3 (10 000 cells, one run, seed 20)

Same as the B8 pilot: converged rate 4.1 to 4.2 Hz; connected-minus-unconnected decomposition as in P2 prediction b with the same 70 % rule.

## Amendment 1 (2026-12-22, after the P1 and first-N scan, before the B, C, D runs)

Observed before this amendment (seed 20, w0 1.8 nS, 100 s, last 20 s): P1 passed (slope 0.00401, zero crossing 3.0000 Hz). N = 500: E mean 3.33 Hz (excess 0.33); N = 1000: 4.09 Hz (excess 1.09).
Prediction e failed at N = 500 (0.33 vs 1.1 +- 0.4): at epsilon 0.4 the shared-input positive covariance of unconnected pairs is larger than at 0.02 and cancels part of the suppression.
Revised expectation: excess rises with N at fixed in-degree as the shared-input term falls; the connected-minus-unconnected part (the causal one) stays about constant.
The per-second E rate wanders by 0.3 to 0.5 Hz at N = 1000, so the tolerances of 0.15 Hz in prediction c cannot be resolved by one run; c is judged against a block bootstrap standard error over the window, and counts as "unchanged" when the difference is within 2 standard errors.
Runs A (baseline), B (K_I 160, w0 = 2.64/4), C (eta / 4), D (dt 0.05 ms) at N = 1000, seed 21, 150 s, last 50 s, all start from w0 near the equilibrium weight 2.64 nS to shorten the transient.
Predictions stand: B excess = 0.25 x A (0.15 to 0.40); C and D within 2 standard errors of A.

## Amendment 2 (2026-12-22, after A, B, C and the 10 000-cell run were read; D still running)

Read before this amendment: n500, n1000, n2000, n10000, A1000, B1000, C1000 analyses and progress logs. D1000 not read.
- B1000 (K_I 160 at N 1000, shared inhibition fraction 0.8): the E rate jumps between 0.05 and 3 Hz (population volleys) and connected and unconnected pairs carry the same covariance. It changes shared input, not single-synapse strength. Prediction b2 is untested, not refuted.
- C1000 (eta / 4): not settled (4 times slower learning needs about 4 times the transient). The eta part of prediction c is not resolved by C.
- Clean b2 test: K_I raised with the shared fraction K_I / N_I held at 0.2. Runs E2000 (N 2000, K_I 40, N_I 400, w0 2.5 nS) and F2000 (N 2000, K_I 80, p_IE 0.2, w0 1.25 nS), seed 22, 150 s, last 50 s.
- Prediction b2' (primary statistic, independent of stationarity): `excess_from_connected_pairs_hz` (F) / (E) = 0.5, accepted range 0.35 to 0.7. Secondary: measured E rate excess ratio 0.5 over the same range, judged only if both runs pass the stationarity check (second minus first half of the window < 0.15 Hz in magnitude and w slope < 0.0005 nS/s).
- Stationarity check added to every analysis (first against second half of the window, per-cell rate correlation between halves, weight slope, measured rate minus the identity).

## Correction (2026-12-22, after all runs; found by a non-writer review)

Amendment 2 says that E2000 and F2000 share one fraction `K_I / N_I` of 0.2. E2000 has 40 / 400 = 0.10. The condition of prediction b2' was not met, so b2' is untested in the form above. The text above is left as committed.
