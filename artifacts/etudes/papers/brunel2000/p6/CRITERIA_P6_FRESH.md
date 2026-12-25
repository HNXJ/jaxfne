# brunel2000 P6 public-API run on fresh seeds: criteria

**DRAFT, NOT OWNER-SIGNED** as a protocol. The estimands and bands are those of the signed `PREREG_P3_v4.md`,
unchanged; only the seeds, the route host and the analysis-choice checks are new here.

- Route: `jaxfne.construct` + `model.simulate` through `build_spec` / `build_sim` / `score` of
  `brunel2000_api.py`, as `p6/run_p6_public_api.py` does. Runner: `p6/run_p6_fresh.py`.
- Seeds: 101, 102, 103, 104. Not used before (0 pilots, 4-8 scored P3, 100 P6; 1-3 declared unused in v4).
- N = 12500, dt 0.1 ms, 2500 ms, first 500 ms dropped, float32, **CPU** backend (as v4; the seed-100 P6 receipt
  used the GPU).
- Score: the four-seed mean for E1-E5 and every seed for Q1-Q3 (v4). Each seed alone is also reported.

| Id | Criterion (paper value, band on e = abs(z - y)/y) |
|---|---|
| E1 | B rate 60.7 Hz, 0.08 |
| E2 | B global frequency 180 Hz, 0.06 |
| E3 | C rate 37.7 Hz, 0.01 |
| E4 | D rate 5.5 Hz, 0.18 |
| E5 | D global frequency 22 Hz, 0.32 |
| Q1 | A: label saturated or oscillatory, kappa >= 0.5, CV_ISI <= 0.1 |
| Q2B, Q2D | B, D: label oscillatory, CV_ISI > 0.1 |
| Q3 | C: spectral peak excess < 5, CV_ISI > 0.1 |

Reported beside the score, never scoring: the two alternatives declined at signature, band e <= 0.05 on every E,
and Q3 as the classifier label `asynchronous`.

Must fail (same runs): Q1 applied to B; Q2 applied to C; Q3 applied to B; E3 applied to the B rate.
Harness check: the runner's scoring function applied to the stored `score_p6_dt0p1.json` rows returns its stored
criteria.

Sensitivity (never scores). Unstated by the paper and filled by us: the analysis choices are re-read from the
saved rasters (burn-in 250, 1000 ms; frequency grid 0.5, 2 Hz; label window 64, 256 ms); dt 0.05 ms on seed 101.
Finite size, window length and float64 are v4's S1, S2 and float64 check (`RESULT_P3.md`), not repeated. V0,
autapses, external-drive delay, strict threshold and the integrator are not exposed by the lane and are not run.

Exploratory runs on seeds 101-104 before this file: none.
