# vogels2011: why the E rate settles above rho0 (unscored pilots, seeds 20 to 22)

Bound, not a defect. The registered rule `istdp_vogels2011` has its fixed point at rho0 (step 1). The excess is the covariance term of the
rule: an inhibitory spike suppresses its own target, so pre-before-post pairs are rarer than chance and the pairing term of the drift is too small.
Predictions are in `PREDICTIONS.md` (committed before the runs, two amendments committed before the results they concern were read).
No preregistration, criterion, verdict or pinned file is changed; nothing here is scored.

## 1. Fixed point of the rule as coded

Order within step t: `a_x[t]` is the trace before step t's spike; `a_x[t+1] = (1 - dt/tau) a_x[t] + s_x[t]`; `dw[t] = eta (s_pre[t] (a_post[t] - alpha) + s_post[t] a_pre[t])`;
`s_pre` is the arrival (emission + 1 step); `alpha = 2 rho0 tau`. For an independent post train of rate r, `E[a_post] = r tau` exactly, so the drift is
`eta r_pre 2 tau (r_post - rho0)`. In general `drift = eta [2 tau r_pre r_post - alpha r_pre + I]`, `I` = sum over lags of the pre-post cross-covariance weighted by
`(1 - dt/tau)^(|k|-1)` (the integral of C exp(-|s|/tau) in the limit). Same-step pre and post events count in neither term: an error of order dt/tau in the covariance term.
At a stationary synapse, mean drift is 0 whatever the weight fluctuation (the update does not contain w): `r_post = rho0 - I / (2 tau r_pre)`.

Check on the rule's own step function, independent Poisson, r_pre 10 Hz, 100 s, 1000 synapses per rate, float64 (`p1_rule_poisson.py`, `p1_result.json`):
slope 0.00401 nS/s/Hz (predicted 0.004), zero crossing 3.0000 Hz (predicted 3.00 +- 0.03). Drift at 1, 2, 3, 4, 6 Hz: -0.00801, -0.00400, +0.000003, +0.00399, +0.01203 nS/s (predicted -0.008, -0.004, 0, 0.004, 0.012). No order-of-operations, alpha or delay defect.

## 2. Networks (paper in-degree kept: 160 E and 40 I inputs per cell, weights unchanged; `net_run.py`, `net_analyze.py`)

Window = last 20 s (rows n*) or 50 s (A, C, D) of a run started at w0 near the earlier equilibrium weight (not the paper's 1e-10, to shorten the transient). "conn" is the excess
`-sum Cov / (2 tau sum r_pre)` over I-to-E pairs, "unconn" the same over an equal number of random unconnected I-E pairs, "c-u" the difference (the part due to the synapse).
"identity" is the cell-pooled fixed-point rate `rho0 - sum Cov / (2 tau sum r_pre)` from the connected pairs.

| run | N | E mean (se) Hz | median | conn Hz | unconn Hz | c-u Hz | identity Hz | 2nd - 1st half Hz | w slope nS/s |
|---|---|---|---|---|---|---|---|---|---|
| n500 (s20, 100 s) | 500 | 3.33 (0.17) | 3.10 | 0.06 | -0.65 | 0.71 | 3.10 | -0.59 | +0.0002 |
| n1000 (s20, 100 s) | 1000 | 4.09 (0.04) | 3.80 | 0.69 | -0.31 | 1.00 | 3.74 | +0.05 | +0.0007 |
| n2000 (s20, 100 s) | 2000 | 4.23 (0.05) | 3.95 | 0.77 | -0.18 | 0.94 | 3.82 | +0.02 | +0.0007 |
| A1000 (s21, 150 s) | 1000 | 3.74 (0.03) | 3.56 | 0.61 | -0.29 | 0.89 | 3.64 | -0.01 | +0.00005 |
| n10000 (s20, 100 s, GPU) | 10000 | 4.33 (0.01) | 4.05 | 0.90 | -0.03 | 0.93 | 3.96 | -0.05 | +0.0007 |

se: block bootstrap (5 s blocks) of the per-second rate, within one run (not seed to seed).

- The synapse-attributable part (c-u) is 0.7 to 1.0 Hz at every size, from 0.89 to 1.0 for N >= 1000. It is made of pre-before-post suppression (connected pairs, 10 000 cells: -0.267 per s) with nothing in post-before-pre (+0.018 per s).
- The unconnected-pair term (shared input and network correlation) falls with size: -0.65 (N 500, epsilon 0.4), -0.31, -0.18, -0.03 Hz at 10 000 cells (epsilon 0.02). It reduces the excess in small networks; at 10 000 cells it is negligible, so "conn" is the whole effect: 0.90 Hz.
- At 10 000 cells the covariance fixed point is 3.96 Hz (excess 0.96); the B8 pilots converged at 4.11 to 4.13 Hz (fit r_inf 4.11 +- 0.04, 5 scored seeds 4.04 to 4.19). This run (4.33 Hz) was still relaxing (rate 4.8 to 4.3 over 60 s, weights rising 0.0007 nS/s, measured minus identity +0.37 Hz); the identity accounts for 0.96 of the 1.1 to 1.2 Hz converged excess (about 80 to 85 %) and I have no stationary 10 000-cell window of my own to close the remaining 0.15 to 0.25 Hz.
- A1000 and D1000 are stationary within their windows (half difference -0.01 and -0.06 Hz, weight slope 0.00005 and 0.00015 nS/s) and the identity holds: 3.64 against 3.74 measured, 3.66 against 3.79 (difference 0.10 and 0.13 Hz).
- Size: with the in-degree kept, N = 500 (epsilon 0.4) shows 0.33 Hz, N = 1000 shows 0.74 to 1.09 Hz (depending on how settled the run is). The smallest size tested that shows the excess is 1000 cells (epsilon 0.2); the shared-input term makes it smaller than at 10 000 cells for every N < 10 000. Prediction e (size-independent excess) failed at N = 500.

## 3. Explanations

| | verdict | evidence |
|---|---|---|
| a. weights at a bound | ruled out | fraction of I-to-E weights <= 1e-9: 0 in every run; >= 100 nS: 0; cells with any zero weight: 0; the mean over cells with all weights positive equals the all-cell mean (all cells) |
| b. covariance term | supported, accounts for about 80 to 85 % at 10 000 cells (0.96 of 1.1 to 1.2 Hz), and 0.64 of 0.74 Hz in A | the identity matches the stationary runs within 0.10 to 0.13 Hz (prediction: 0.15); the effect is in connected pairs only |
| c. implementation | no defect found | step 1 exact (zero crossing 3.0000 Hz); D (dt 0.05 ms) unchanged from A: difference +0.05 Hz, 95 % interval -0.06 to +0.15, smallest detectable change (80 % power) 0.15 Hz, so unchanged within +-0.25 Hz; single-run block se only, same wiring seed; the eta part is not resolved (C below) |
| d. statistic | ruled out | median is 0.2 to 0.3 Hz below the mean (3.56 vs 3.74, 4.05 vs 4.33); the median still exceeds 3 Hz by 0.6 to 1.05 Hz; clipping at zero is not reached (a) |
| e. the paper | not decidable here | the full text is not readable (`SOURCE_P1.md` section 5, Europe PMC has no copy: `inEPMC` N, `inPMC` N). The 3 Hz is the coded `rho0` in the authors' `isp_brian.py` (observed there); a measured rate is unknown |

## 4. Runs that did not test their prediction

- C1000 (eta 2.5e-3, from A's weights): not settled. Cell rate 10th to 90th percentile spans wider than A, half difference -0.14 Hz, measured minus identity +0.65 Hz (A: +0.10): learning 4 times slower needs about 4 times the transient. The 4.38 against 3.74 Hz difference (95 % interval +0.54 to +0.74) is a transient, not a fixed point; it neither supports nor excludes the weight-fluctuation alternative (which predicts a lower rate at C's fixed point). Resolving it needs about 600 s of simulation at N = 1000 (about 2 h of CPU per run on this board), not more seconds of window. Not run.
- B1000 (K_I 160 at N 1000): the E rate jumps between 0.05, 1 and 3 Hz (population volleys, connected and unconnected pairs carry the same covariance, shared inhibition fraction 0.8). It changed shared input, not single-synapse strength. Prediction b2 is untested, not refuted. The clean version (E2000 with K_I 40, F2000 with K_I 80 at constant shared fraction 0.2, prediction ratio 0.5 in 0.35 to 0.7) was run (section 4a).

### 4a. K_I scaling at constant shared fraction (N 2000, seed 22, 150 s, last 50 s; both stationary)

| run | K_I | E mean (se) Hz | conn Hz | unconn Hz | c-u Hz | identity Hz | 2nd - 1st half | mean I-to-E w nS |
|---|---|---|---|---|---|---|---|---|
| E2000 | 40 | 4.02 (0.02) | 0.80 | -0.15 | 0.95 | 3.85 | +0.003 | 2.83 |
| F2000 | 80 | 3.21 (0.02) | 0.20 | -0.37 | 0.57 | 3.21 | -0.045 | 1.29 |

Prediction b2' (ratio of `excess_from_connected_pairs_hz` F/E = 0.5, range 0.35 to 0.7) is refuted in magnitude: observed 0.197 / 0.803 = 0.25 (measured-rate excess 0.21 / 1.02 = 0.21). The direction holds: halving the single-synapse weight (1.29 / 2.83 = 0.46)
cuts the excess to a quarter, and F's identity is exact (3.207 against 3.211 measured). So the excess depends strongly on the strength of the individual synapse, as the mechanism needs, but not linearly: between these two points it scales like w^1.8
(derived from one pair of runs, one seed). The linear-response argument behind the 0.5 is therefore incomplete; I did not test why (candidates, unchecked: a threshold nonlinearity of the target's response, and K_I also changes the inhibitory conductance noise). F's per-cell rates are not reproducible between halves (correlation -0.06), so the cell-to-cell rate spread in F is below the counting noise of a 25 s half (about 75 spikes per cell).

**Post hoc reading (written after the result, by someone other than the author of the runs).** "conn" adds two things: what the synapse does to its own target, and the
covariance that any I-E pair has through shared input. The unconnected pairs measure the second, and it is not the same in the two runs (-0.15 and -0.37 Hz). The part due to the
synapse, c-u, is 0.95 and 0.57 Hz: a ratio of 0.60 for a weight ratio of 0.46, inside the range predicted for "conn" (0.35 to 0.7). So w^1.8 describes the sum of two
terms of opposite sign, not the synapse. The prediction as committed stays refuted, because it named "conn". A new pair of runs with other seeds, predicted for c-u, would test this reading.

## 5. What stays unknown

- The paper's reported rate (text not readable).
- A stationary 10 000-cell window of this study; the remaining 0.15 to 0.25 Hz of the converged excess.
- The eta dependence (C unresolved), and why the shared-input term grows when K_I doubles at the same shared fraction (4a).
- Whether the weight fluctuation contributes: not separated.

Which replications use the rule: `vogels2011` (lane `vogels2011_api.py`, `p6/run_p6_public_api.py`); `scripts/replications/papers_circuits.py` (`run_r05_vogels_2011`, a small current-based check with its own eta and drive, not the 3 Hz estimand); the plasticity and port-parity check scorers (`scripts/score_plasticity_checks.py`, `scripts/score_port_parity_checks.py`); tests `tests/test_istdp_vogels2011.py`, `tests/test_adex_hdp_segments.py`, `tests/test_adex_vip_and_p056_controls.py`, `tests/test_hdp_discrete_map_dt.py`, `tests/test_hdp_reduction_identity.py`. No other paper replication in the tree registers it. Nothing to change in the code.
