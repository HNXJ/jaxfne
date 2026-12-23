# vogels2011: why the E rate settles above rho0 (unscored pilots, seeds 20 to 22)

Bound, not a defect. The registered rule `istdp_vogels2011` has its fixed point at rho0 (step 1). The excess is the covariance term of the
rule: an inhibitory spike suppresses its own target, so pre-before-post pairs are rarer than chance and the pairing term of the drift is too small.
Predictions are in `PREDICTIONS.md` (committed before the runs, two amendments committed before the results they concern were read).
Revised 2026-12-22 after a non-writer review: the two N = 2000 runs did not have the same shared fraction, three predictions that failed are now marked, and section 2a accounts for the whole rate.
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
- At 10 000 cells the E rate is 4.33 Hz. Of the 1.33 Hz above rho0, 0.90 Hz is the covariance term, 0.25 Hz weights that were still rising, and 0.18 Hz the way the mean
  is taken (section 2a). The B8 pilots, which had converged, gave 4.11 to 4.13 Hz (fit r_inf 4.11 +- 0.04, 5 scored seeds 4.04 to 4.19); without the drift this run gives 4.08 Hz.
- A1000 and D1000 are close to stationary within their windows (half difference -0.01 and -0.06 Hz, weight slope 0.00005 and 0.00015 nS/s): identity 3.64 against 3.74 measured, and 3.66 against 3.79.
- Size: with the in-degree kept, N = 500 (epsilon 0.4) shows 0.33 Hz, N = 1000 shows 0.74 to 1.09 Hz (depending on how settled the run is). The smallest size tested that shows the excess is 1000 cells (epsilon 0.2); the shared-input term makes it smaller than at 10 000 cells for every N < 10 000. Prediction e (size-independent excess) failed at N = 500.

### 2a. The whole rate, accounted for (`drift_account.py`, `drift_account.json`; written after the results)

Summed over a window the rule is an exact account of the weight change, so the rate can be split without a fitted number. With the mean taken over synapses, weighted by
the presynaptic rate, `<r_post> = rho0 + conn + drift`, where `drift = sum dw / (2 tau eta T sum r_pre)` comes from the recorded weights and not from the spikes.
The usual mean over cells is higher, because cells with fewer inhibitory inputs fire more and count less in `<r_post>`.

| run | cell mean Hz | = rho0 | + conn | + drift | + weighting | rest |
|---|---|---|---|---|---|---|
| n500 | 3.327 | 3 | 0.059 | 0.166 | 0.103 | -0.001 |
| n1000 | 4.094 | 3 | 0.689 | 0.251 | 0.154 | 0.001 |
| n2000 | 4.229 | 3 | 0.766 | 0.302 | 0.159 | 0.002 |
| n10000 | 4.328 | 3 | 0.897 | 0.247 | 0.184 | 0.000 |
| A1000 | 3.744 | 3 | 0.606 | 0.047 | 0.090 | 0.001 |
| D1000 | 3.791 | 3 | 0.625 | 0.072 | 0.095 | -0.001 |
| C1000 | 4.384 | 3 | 0.659 | 0.357 | 0.367 | 0.000 |
| E2000 | 4.021 | 3 | 0.803 | 0.097 | 0.121 | 0.000 |
| F2000 | 3.211 | 3 | 0.197 | 0.002 | 0.012 | 0.000 |

B1000 leaves -0.050 Hz: its volleys push up to 2 % of the weights to the floor for a time, where the account does not hold. The zeros check the code of the rule, the recording and the analysis
against each other. The account is an identity, and `weighting` is defined by subtraction, so only a rest other than zero would carry information. The zeros are not evidence
for a cause; that rests on the difference between connected and unconnected pairs.

The shared-input term follows the shared fraction `K_I / N_I` (0.4, 0.2, 0.1, 0.02): `unconn = -1.56 Hz x fraction` fits all eight runs with `K_I` 40 within 0.025 Hz. The slope is fitted to
those same runs, which have four distinct fractions. Outside them it fails: F2000 (`K_I` 80, fraction 0.2) has -0.37 against -0.31 Hz, so `K_I` matters too. The E inputs are shared
in the same proportion in the eight runs, so the two sources are not separated.

## 3. Explanations

| | verdict | evidence |
|---|---|---|
| a. weights at a bound | ruled out | fraction of I-to-E weights <= 1e-9: 0 in every run; >= 100 nS: 0; cells with any zero weight: 0; the mean over cells with all weights positive equals the all-cell mean (all cells) |
| b. covariance term | supported: 0.90 Hz at 10 000 cells and 0.61 of 0.74 Hz in A; the rest is drift and weighting (2a) | the effect is in connected pairs only: c-u is 1.20 (A), 1.15 (D) and 0.93 (E2000) of the excess, 0.77 (n2000) and 0.6999 (n10000: a hair under the committed limit of 0.7, with weights still rising). The committed tolerance for measured against identity was 0.15 Hz: A (0.10), D (0.13) and F2000 (0.00) meet it, **E2000 (0.17) does not**, though it passes the stationarity rule; the four runs that had not settled miss it by more. Section 2a explains the gaps after the fact |
| c. implementation | no defect found | step 1 exact (zero crossing 3.0000 Hz); D (dt 0.05 ms) unchanged from A: difference +0.05 Hz, 95 % interval -0.06 to +0.15, smallest detectable change (80 % power) 0.15 Hz, so unchanged within +-0.25 Hz; single-run block se only, same wiring seed; the eta part is not resolved (C below) |
| d. statistic | not the cause, but **the committed numbers failed** | the median exceeds 3 Hz by 0.56 (A) to 1.05 Hz (n10000), and clipping at zero is not reached (a). Predicted: median 0.1 to 0.2 Hz below the mean, a gap above 0.8 Hz on either statistic, a course flat within 0.05 Hz. Found: 0.17 to 0.29 Hz below at `K_I` 40 (0.45 in C, 0.01 in F), gaps of 0.56 to 0.80 Hz in A, D and E2000, and a per-second spread of 0.13 to 0.50 Hz |
| e. the paper | not decidable here | the full text is not readable (`SOURCE_P1.md` section 5, Europe PMC has no copy: `inEPMC` N, `inPMC` N). The 3 Hz is the coded `rho0` in the authors' `isp_brian.py` (observed there); a measured rate is unknown |

## 4. Runs that did not test their prediction

- C1000 (eta 2.5e-3, from A's weights): not settled. Cell rate 10th to 90th percentile spans wider than A, half difference -0.14 Hz, measured minus identity +0.65 Hz (A: +0.10): learning 4 times slower needs about 4 times the transient. The 4.38 against 3.74 Hz difference (95 % interval +0.54 to +0.74) is a transient, not a fixed point; it neither supports nor excludes the weight-fluctuation alternative (which predicts a lower rate at C's fixed point). Resolving it needs about 600 s of simulation at N = 1000 (about 2 h of CPU per run on this board), not more seconds of window. Not run.
- B1000 (K_I 160 at N 1000): the E rate jumps between 0.05, 1 and 3 Hz (population volleys, connected and unconnected pairs carry the same covariance, shared inhibition fraction 0.8). It changed shared input, not single-synapse strength. Prediction b2 is untested, not refuted. Runs E2000 (K_I 40) and F2000 (K_I 80) were meant to repeat the test at one shared fraction and did not (section 4a).

### 4a. K_I doubled at N 2000 (seed 22, 150 s, last 50 s)

| run | K_I | shared fraction K_I / N_I | E mean (se) Hz | conn Hz | unconn Hz | c-u Hz (se) | identity Hz | 2nd - 1st half | mean I-to-E w nS |
|---|---|---|---|---|---|---|---|---|---|
| E2000 | 40 | 0.10 | 4.02 (0.02) | 0.80 | -0.15 | 0.95 (0.007) | 3.85 | +0.003 | 2.83 |
| F2000 | 80 | 0.20 | 3.21 (0.02) | 0.20 | -0.37 | 0.56 (0.007) | 3.21 | -0.045 | 1.29 |

**The test was not the one announced.** Amendment 2 fixed the shared fraction at 0.2 for both runs, but E2000 has 40 inputs from 400 cells, which is 0.10. So `K_I` and the shared fraction
doubled together. Prediction b2' (ratio of conn F/E = 0.5, range 0.35 to 0.7) is missed (0.197 / 0.803 = 0.25), and it stays untested under the condition it was made for.

What the runs do show, after the fact: the shared-input term went from -0.15 to -0.37 Hz, as a doubled fraction would do (2a predicts -0.31 at 0.2 for `K_I` 40). The synapse's own part, c-u, went from 0.95 to 0.56 Hz:
a ratio of 0.59 (95 % interval 0.58 to 0.61 from blocks of 5 s within one run each) for a weight ratio of 0.46, so weaker than proportional. Against A1000, which has the same shared fraction as F2000 but another size and seed, the ratio is
0.63 (0.62 to 0.65). This reading takes c-u to be the synapse alone, that is, connected and unconnected pairs to share the same background covariance. A pair of runs at one shared fraction with new seeds, predicted for c-u, would test it.

The errors come from 5 s blocks of a single run (`pair_blocks.py`): they contain no variation between wirings or seeds. The blocks are also centred one by one, which gives c-u 0.934 for E2000
against 0.950 over the whole window; the quoted errors do not include that difference.

## 5. What stays unknown

- The paper's reported rate (text not readable).
- The scaling of the synapse's own part with `K_I` at a fixed shared fraction (4a), and its variation between seeds: every configuration was run once.
- The eta dependence (C had not settled).
- Whether the weight fluctuation contributes: not separated.

Which replications use the rule: `vogels2011` (lane `vogels2011_api.py`, `p6/run_p6_public_api.py`); `scripts/replications/papers_circuits.py` (`run_r05_vogels_2011`, a small current-based check with its own eta and drive, not the 3 Hz estimand); the plasticity and port-parity check scorers (`scripts/score_plasticity_checks.py`, `scripts/score_port_parity_checks.py`); tests `tests/test_istdp_vogels2011.py`, `tests/test_adex_hdp_segments.py`, `tests/test_adex_vip_and_p056_controls.py`, `tests/test_hdp_discrete_map_dt.py`, `tests/test_hdp_reduction_identity.py`. No other paper replication in the tree registers it. Nothing to change in the code.
