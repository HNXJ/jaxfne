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
