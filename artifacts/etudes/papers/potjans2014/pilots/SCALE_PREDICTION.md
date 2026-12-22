# potjans2014 scale pilot: prediction, written before any run

Status: unscored pilot. Not a preregistration, not signed, changes no scored verdict (`RESULT_P3.md`, signed v2).
Seeds 20, 21, 22 (not scored seeds 4-8). Driver `pilots/run_scale_pilot.py`; this file is committed before the
driver is first run, and its SHA-256 is recorded in the commit message and in the report.

## Question

The two failed rate rows of the signed v2 run sit at scale 0.1 with the in-degree k held at its full-size value:
L2/3E 1.508 Hz against 0.86 Hz (e 0.754), L5E 9.900 Hz against 7.59 Hz (e 0.304). Is the excess a finite-size effect,
that is, do cells at scale s share a fraction of their input that grows as 1/s?

## Explanation under test (E-FS)

At fixed in-degree k, two cells of a population share about k / N_pre presynaptic partners, and N_pre is proportional
to s. Pairwise input correlation, and with it the spike-count correlation, then scales as 1/s, and the population rate
of a nonlinear (threshold) cell moves with the input variance. To first order:

    z_p(s) = z_inf,p + c_p / s            (mean rate of population p, Hz)

## Predictions (fixed now)

P1. L2/3E and L5E: slope c > 0 (rate falls as s grows), and z_inf lies within the 0.20 band of the paper:
    L2/3E z_inf in [0.688, 1.032] Hz (paper 0.86); L5E z_inf in [6.072, 9.108] Hz (paper 7.59).
P2. L4E and L6E (already within the band at s = 0.1): the 1/s term is small, |c_rel| <= 0.10, where
    c_rel = 10 c / z(0.1) is the share of the s = 0.1 rate carried by the 1/s term. For L2/3E and L5E, if z_inf equals
    the paper value, c_rel would be 0.43 and 0.23.
P3. Mean pairwise spike-count correlation r(s), within populations, falls as a power of s with exponent -1: the 95 %
    interval of the log-log slope lies inside [-1.5, -0.5], in 3 ms bins and in 100 ms bins.
P4. The variance over time of the summed recurrent input to a cell (3 ms bins, delays ignored) decreases with s toward
    a plateau, Var(s) = a + b / s with b > 0.

## Estimators (fixed now)

- Run: scales 0.05, 0.1, 0.2, then 0.3 and 0.5 as far as memory and the 15 minute job limit allow; 3 s of model time,
  first 0.5 s dropped; dt 0.1 ms; in-degree held at every scale (the lane's rule); float32.
- Per population, per run: mean rate over cells, with its standard error across cells; mean pairwise spike-count
  correlation over up to 200 randomly chosen cells with nonzero count variance, within population, bins of 3 ms and
  100 ms; mean CV of the ISI (`potjans2014_api.score`); mean and variance over time of the summed recurrent input
  (synaptic weight times presynaptic spike count in 3 ms bins) on the same sampled cells.
- Fit: ordinary least squares of z on x = 1 / s over all (seed, scale) points; z_inf = intercept; 95 % interval from
  the t distribution with n - 2 degrees of freedom; test against z = constant by the two-sided t test of the slope,
  rejecting constancy at p < 0.05. Correlation exponents: OLS of log r on log s with the same interval.

## Decision rule (fixed now)

- E-FS is REJECTED if, for L2/3E or L5E, the slope is not > 0 at p < 0.05 (flat z(s)), or z_inf (point estimate) lies
  outside the band above.
- E-FS is SUPPORTED FOR THE RATES if both rows pass P1; it is CONFIRMED if P2 also holds for L4E and L6E; it is
  PARTIAL if P1 holds and P2 fails.
- If the interval of z_inf is wider than the band (half-width above 0.20 of the paper value), the verdict on P1 is
  INCONCLUSIVE and stated so.
- P3 and P4 are reported either way; if r(s) does not fall as 1/s, that is said, and the mechanism named in E-FS is
  not supported even when the rates move.
- A new run is a pilot. No pilot value enters a scored verdict.
