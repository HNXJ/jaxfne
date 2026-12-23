# potjans2014 scale pilot 2: memory at 0.2 and 0.3, and the 0.3 rates (unscored)

Predictions: `SCALE_PREDICTION_03_04.md` (commit afedd9bb, sha256 9098e4a460db58c8bd38556e6e05a2804db5d3936ad01e0faaff221828de0d41), written before any run at 0.3.
Segment length: environment variable `POT_SEG` of `run_scale_pilot.py`. Receipts: `scale_pilot_results.json` (`runs`, `memory_probes_seed20_1p5s`). VRAM budget 8 GB through `suite_lock.py`,
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Seed 22 at 0.3 never left the lock queue within the 3 h limit; 0.3 has seeds 20 and 21 only.

## Peak device memory (`memory_stats()['peak_bytes_in_use']`, seed 20)

| scale | segment | edges | edge arrays | after construct (peak) | peak in run |
|---|---|---|---|---|---|
| 0.1 | 0.5 s | 3.0e7 | 509 MB | 1587 MB | 2902 MB |
| 0.1 | 0.125 s | 3.0e7 | 509 MB | 1587 MB | 2532 MB |
| 0.2 | 0.5 s | 6.0e7 | 1019 MB | 3174 MB | 5472 MB |
| 0.2 | 0.125 s | 6.0e7 | 1019 MB | 3174 MB | 4837 MB |
| 0.3 | 0.5 s | 9.0e7 | 1528 MB | (not recorded) | out of memory at 8 GB (441.6 MiB request in `jit_scan`) |
| 0.3 | 0.125 s | 9.0e7 | 1528 MB | 4494 MB | 7057 MB |

What takes the space (measured, then inferred): edge arrays are pre, post, weight, delay (4 B each) and receptor (1 B),
17 B per edge, about 1.0 GB at 0.2. Construction peaks at 3 times that. The recorded V_m of a segment is 0.04-0.31 GB at 0.2
(0.5 s: 309 MB; 0.125 s: 77 MB). The rest, about 3.5 GB at 0.2 and 5 GB at 0.3 (peak minus resident, inferred), is compile and loop
temporaries of the scanned step, several edge-sized float32 arrays each (the first failed request, 343 MiB at the 6 GB cap, equals 90 M edges at 4 B; the
442 MiB request at 8 GB I could not match to an array). Segment length moves only the V_m part. No package change was made. 0.4 would need about 9.4 GB
(0.3 peak plus one more 0.1 of scale at 2.3 GB per 0.1): over the budget; not run.

Segment length changes the spikes, by design: `Model.simulate` gives every continued segment its own Poisson seed from `(seed, segment
index)`, the same process in another realization (its docstring). At 0.1, seed 20, 1.5 s, segments of 0.5 s and of 0.125 s give different rasters
(sha256 of the kept spikes `3fde8dff...` against `fe84f928...`; L2/3E 1.402 against 1.572 Hz, one seed). The two runs behave as two realizations (the difference is about
1.6 seed sd of L2/3E at 0.1). The 0.3 runs use 0.125 s, the 0.05-0.2 runs 0.5 s.

## Rates at 0.3 against the predictions (Hz; seeds 20, 21)

| pop | observed | mean [sd] | 1/s law (95 % PI) | 1/s^1.5 law (95 % PI) | paper band | margin to band |
|---|---|---|---|---|---|---|
| L2/3E | 1.070, 1.078 | 1.074 [0.006] | 1.007 (0.490-1.523) | 1.096 (0.598-1.595) | 0.688-1.032 | outside by 0.042 |
| L4E | 4.552, 4.559 | 4.555 [0.005] | 4.532 | 4.524 | 3.56-5.34 | 0.785 |
| L5E | 7.998, 8.195 | 8.096 [0.140] | 7.766 (4.454-11.078) | 8.146 (4.939-11.354) | 6.072-9.108 | 1.012 (7.2 sd) |
| L6E | 1.107, 1.067 | 1.087 [0.028] | 1.042 | 1.056 | 0.872-1.308 | 0.215 (7.7 sd) |

Every observed mean lies inside both prediction intervals. Against the standard error of the 2-seed mean the 1/s^1.5 law is
closer for L2/3E (5.5 against 16.6 se), L5E (0.5 against 3.3) and L6E (1.6 against 2.3); L4E is flat under both. By the rule
of the prediction file the steeper law is favoured for L2/3E and L5E, with 2 seeds where the rule names 3. **The pilots do not tell the laws apart.** Those standard errors leave out the uncertainty of the fitted
law. With it (`refit_scale.py`, written after a review), the 1/s law misses the L2/3E mean by t = 0.63 (p = 0.55) and the 1/s^1.5 law by t = -0.24; even 1/s^2 stays at t = -0.97. A free
exponent over all 11 points is 1.4 +- 0.6 (standard error) for L2/3E and 1.5 +- 1.0 for L5E. Other: L5 PV 9.0 Hz above L5E 8.0-8.2 (the O-IE order holds
at 0.3 in both seeds); 3 ms spike-count correlation L2/3E 0.007-0.011, L5E 0.012-0.013.

## Smallest adequate scale

None among 0.05, 0.1, 0.2, 0.3. At 0.3, L4E, L5E and L6E are inside their bands with margins above one sd; L2/3E is 0.042 Hz above
its band edge, so the rule fails. Where L2/3E would enter depends on the law, which is not determined: fitted to all 11 points, s = 0.30 (1/s), 0.59 (1/s^1.5), never (1/s^2, z_inf 1.10).
The largest scale that fits in 8 GB is 0.3 (0.4 is estimated at 9.4 GB; not run). No preregistration draft for a rescore was written, since the condition for it (an adequate scale that fits) is not met.

## Limits of the comparison

- In-degrees keep their full-size values at every scale, with fixed weights and no compensating current. For L2/3E to L2/3E the in-degree is 2.1, 1.06, 0.53 and 0.36 times
  the number of source cells at s = 0.05, 0.1, 0.2 and 0.3. At the two smallest a cell therefore receives several synapses from one partner, the mean recurrent input changes with scale, and the points that dominate the fits are the least like the full network.
- The 0.3 runs use segments of 0.125 s, all others 0.5 s. One seed at 0.1 gave 1.40 Hz with the long and 1.57 Hz with the short segments. Different realizations can explain that, but
  with one seed a systematic effect is not excluded, and the difference (0.17 Hz) exceeds the 0.067 Hz between the 1/s law and the observation.
