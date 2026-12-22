# potjans2014 scale pilot 2: predictions for s = 0.3 and 0.4, written before any run at those scales

Status: unscored pilot, seeds 20-22, 3 s of model time, first 0.5 s dropped. Not a preregistration. Follows
`SCALE_PILOT_RESULT.md` (fits on the 9 points at s = 0.05, 0.1, 0.2).

## Fits and predictions (95 % prediction interval for one run at that scale)

Two laws, each fitted by least squares to the 9 (seed, scale) rates: z = z_inf + c / s, and z = z_inf + c / s^1.5.
The interval is the usual single-observation interval, t with 7 degrees of freedom; the residual sd is pooled over
scales, so it is dominated by the noisy s = 0.05 points and is wide.

| pop | law | z_inf [95 % CI] | s = 0.3 pred [95 % PI] | s = 0.4 pred [95 % PI] | residual sd |
|---|---|---|---|---|---|
| L2/3E | 1/s | 0.751 [0.431, 1.070] | 1.007 [0.490, 1.523] | 0.943 [0.418, 1.468] | 0.191 |
| L2/3E | 1/s^1.5 | 1.008 [0.762, 1.255] | 1.096 [0.598, 1.595] | 1.066 [0.563, 1.568] | 0.188 |
| L4E | 1/s | 4.555 [4.449, 4.662] | 4.532 [4.359, 4.704] | 4.538 [4.363, 4.713] | 0.064 |
| L4E | 1/s^1.5 | 4.532 [4.448, 4.615] | 4.524 [4.355, 4.693] | 4.526 [4.356, 4.696] | 0.064 |
| L5E | 1/s | 6.674 [4.627, 8.721] | 7.766 [4.454, 11.078] | 7.493 [4.129, 10.858] | 1.224 |
| L5E | 1/s^1.5 | 7.770 [6.183, 9.357] | 8.146 [4.939, 11.354] | 8.015 [4.786, 11.243] | 1.210 |
| L6E | 1/s | 0.996 [0.781, 1.212] | 1.042 [0.693, 1.391] | 1.031 [0.676, 1.385] | 0.129 |
| L6E | 1/s^1.5 | 1.039 [0.873, 1.206] | 1.056 [0.720, 1.392] | 1.050 [0.712, 1.388] | 0.127 |

Paper bands (e <= 0.20): L2/3E 0.688-1.032; L4E 3.56-5.34; L5E 6.072-9.108; L6E 0.872-1.308.

## Where the laws separate

The laws differ in z_inf (L2/3E 0.751 against 1.008; L5E 6.674 against 7.770) and the gap grows with s:
at s = 0.3 / 0.4 the predictions differ by 0.09 / 0.12 Hz (L2/3E) and 0.38 / 0.52 Hz (L5E); at s = 0.5 by 0.15 and 0.62 Hz;
L4E and L6E differ by under 0.03 Hz at every s. Against the single-run prediction interval the laws do not separate at
any s up to 1.0 (the difference never exceeds the interval half-width of 0.52 Hz and 3.3 Hz). They separate only on
the mean of 3 seeds, whose between-seed sd at s = 0.2 is 0.031 Hz (L2/3E) and 0.124 Hz (L5E): the gap at s = 0.3 is then
about 5 standard errors of a 3-seed mean (L2/3E: 0.09 against 0.031/sqrt(3) = 0.018; L5E: 0.38 against 0.124/sqrt(3) = 0.072)
if the sd stays at its s = 0.2 value. Rule: at s = 0.3 and 0.4 the law whose 3-seed-mean prediction lies closer to the observed mean is
reported as favoured, if the two predictions are further apart than twice the standard error of the observed mean;
otherwise neither is favoured.

## Rule for the smallest adequate scale (fixed now)

Populations: L2/3E, L4E, L5E, L6E. A scale is adequate when, for every one of them, the 3-seed mean rate is inside the
paper band and its distance to the nearest band edge is at least the between-seed sd (n = 3, ddof 1) at that scale.
The smallest such scale among those run is reported; if none, none. A new run is a pilot and enters no scored verdict.
