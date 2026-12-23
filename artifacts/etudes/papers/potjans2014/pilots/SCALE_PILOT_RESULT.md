# potjans2014 scale pilot: result (unscored)

Prediction `SCALE_PREDICTION.md` (commit 5fa1685c, sha256 048b0fa0b6ff709c8f63e26171a1b5e2de3515aaa6e7204319ac5aa81fb2907e), written before the first run.
Runs: seeds 20-22, scales 0.05, 0.1, 0.2; 3 s of model time, first 0.5 s dropped; dt 0.1 ms; in-degree held; float32;
GPU, segments of 0.5 s (`run_scale_pilot.py`; the committed default is now 0.25 s through `POT_SEG`, used only for the failed 0.3 attempts). Values: `scale_pilot_results.json`;
the fit: `analyze_scale.py`. No scored verdict is touched.

Not run: scales 0.3 and 0.5. Edge counts 8.99e7 and 1.50e8 (0.3 and 0.5; 3.0e7, 6.0e7 at 0.1 and 0.2); the edge arrays
alone are about 1.4 and 2.4 GB at 16 bytes per edge. Three attempts at 0.3 (seeds 22, 21, 20; segments 0.5 s, then 0.25 s)
stopped with `RESOURCE_EXHAUSTED` (343 MiB allocation in `jit_scan`) inside the 6 GB VRAM cap that `suite_lock.py --vram-gb 6`
sets; 0.2 ran inside it (host peak RSS 10.1 GB).

## Rate z(s), Hz, mean over 3 seeds [sd]; paper in the last column

| Pop | s = 0.05 | s = 0.1 | s = 0.2 | paper | band (0.20) |
|---|---|---|---|---|---|
| L2/3E | 2.300 [0.334] | 1.477 [0.106] | 1.162 [0.031] | 0.86 | 0.688-1.032 |
| L4E | 4.414 [0.091] | 4.488 [0.053] | 4.518 [0.056] | 4.45 | 3.56-5.34 |
| L5E | 13.303 [2.195] | 9.721 [0.535] | 8.465 [0.124] | 7.59 | 6.072-9.108 |
| L6E | 1.288 [0.229] | 1.087 [0.018] | 1.097 [0.014] | 1.09 | 0.872-1.308 |
| L5PV | 10.860 [0.322] | 9.637 [0.062] | 9.149 [0.033] | n/a | |

## Fit z = z_inf + c / s, all 9 points, t interval (df 7)

| Pop | z_inf [95 %] | c (p) | c_rel | z_inf vs band | interval half-width / paper |
|---|---|---|---|---|---|
| L2/3E | 0.751 [0.431, 1.070] | 0.0768 (1.4e-4) | 0.52 | in | 0.37 |
| L5E | 6.674 [4.627, 8.721] | 0.3276 (1.6e-3) | 0.34 | in | 0.27 |
| L4E | 4.555 [4.449, 4.662] | -0.0070 (0.078) | -0.02 | in | 0.02 |
| L6E | 0.996 [0.781, 1.212] | 0.0138 (0.085) | 0.13 | in | 0.20 |

Flat z(s) is rejected for L2/3E and L5E (p < 0.002). Not rejected for L4E and L6E at p < 0.05.

## Correlation and input (3 s, 200 sampled cells per population)

Mean pairwise spike-count correlation, 3 ms bins (mean of 3 seeds): L2/3E 0.112, 0.036, 0.013; L5E 0.171, 0.054, 0.022;
L4E 0.020, 0.010, 0.006; L6E 0.012, 0.006, 0.003 at s = 0.05, 0.1, 0.2. Log-log slope against s, 95 %:
L2/3E -1.53 [-2.00, -1.07]; L5E -1.47 [-1.72, -1.21]; L4E -0.86 [-1.04, -0.67]; L6E -1.01 [-1.41, -0.61].
At 100 ms bins the values are near zero and noisy (L2/3E -1.97 [-3.13, -0.81], L5E -1.74 [-2.43, -1.06]; L4 and L6
inhibitory populations have no positive mean). Variance of the summed recurrent input (3 ms bins, mV-native units,
delays ignored), L2/3E: 24.6, 4.5, 1.9; L5E: 6.3, 1.8, 0.9. Fit a + b/s: b > 0 everywhere (p < 5e-4), but a < 0 for
L2/3E (-8.1) and L5E (-1.3): the variance falls faster than 1/s.
CV in this 2.5 s window (0.65-0.75 for E populations) is lower than in the 9.5 s scored window and is not comparable
to the signed CV row; it does not rise with s (L6E 0.694, 0.648, 0.655).

## Verdict on E-FS, by the rule fixed in advance

- P1 (L2/3E, L5E): slope > 0 and z_inf in band, both true on the point estimates; the intervals are wider than 0.20 of the
  paper value (0.37, 0.27), so the verdict on P1 is INCONCLUSIVE by the declared rule.
- P2: L4E holds (c_rel -0.02); L6E gives c_rel 0.13 (limit 0.10; c not significant, p 0.085): marginal failure.
- P3: fails as written. L2/3E and L5E correlations fall faster than 1/s (exponent about -1.5); L4E and L6E fall about as 1/s.
- P4: b > 0 holds, but the intercept is negative, so there is no plateau of that form.
- By the rule fixed in advance the mechanism named in E-FS (shared input falling as 1/s) is **not supported**, because P3 fails, although the rates move toward the paper.
- Reading: the rates of L2/3E and L5E fall with scale, as a finite-size effect would have it (L5E enters its band at s = 0.2,
  e 0.115; L2/3E is at e 0.35 at s = 0.2); the correlations fall faster than 1/s, and the rates do not decide between laws, so the extrapolated
  z_inf and the scale needed are model-dependent. From the 1/s fit, L2/3E needs s of about 0.27 (c / (1.032 - z_inf)), L5E about
  0.14. The 0.3 point followed (`SCALE_PILOT_RESULT_03.md`): L2/3E is still 0.04 Hz above its band, and the law stays undetermined.
- Smallest change to the replication, if the owner wishes: scale 0.3 or larger. Needs about 15 GB host RAM (extrapolated
  from 3.4, 5.6, 10.1 GB at 0.05, 0.1, 0.2), 8 GB of VRAM with segments of 0.125 s (0.25 s did not fit), and a new
  preregistration that changes SCORE_SCALE and the resource budget only; criteria, bands and seeds stay. CV at L6 does
  not improve with scale in this pilot, so that scored failure is not explained by finite size.
