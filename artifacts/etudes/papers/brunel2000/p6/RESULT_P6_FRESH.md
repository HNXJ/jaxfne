# Brunel (2000) Fig. 8: public-API runs on fresh seeds 101-104

Protocol: `../CRITERIA_P6_FRESH.md` (**draft, not owner-signed**); estimands and bands of the signed
`../PREREG_P3_v4.md`, unchanged. Nothing here rescored a registry entry.

**Result: all 9 criteria pass** (E1-E5 on the four-seed mean, Q1-Q3 on every seed), with the same conditions
as before. One seed alone misses E3 (seed 103, e 0.01003 against 0.01).

## Runs and provenance

- 16 runs (seeds 101-104, points A-D) at dt 0.1 ms, and 4 runs (seed 101, A-D) at dt 0.05 ms. N 12500,
  2500 ms, first 500 ms dropped, float32, CPU backend, jax 0.10.2.
- Runner: `run_p6_fresh.py`. Seed 101 points A and B at dt 0.1 ms were simulated by the runner as of
  `58072ba5`, the rest by `fd1bc2e9`, which adds point-wise resume and atomic raster writes and leaves the
  simulation and scoring calls unchanged. `git_sha` in the two JSON files (`ddd19f10`) is the HEAD at scoring.
- Check: all 20 saved rasters, rescored at the default settings, against their stored rows: see
  "Raster check" below.
- Receipts: `runs_fresh/score.json`, `runs_fresh/sensitivity.json`. Rasters are outside the repository;
  their sha256 values are in `runs_fresh/raster_sha256.txt`.
- Harness check (the runner's scoring function returns the stored criteria of `score_p6_dt0p1.json`): passed.
- Must-fail controls, all failed as required: Q1 on B, Q2 on C, Q3 on B, E3 on the B rate.

## Score (four-seed mean; dt 0.1 ms)

| Id | Quantity | Seeds 101, 102, 103, 104 | Mean | Paper | e | Band | Pass | Seeds 4-8 (P3) e |
|---|---|---|---|---|---|---|---|---|
| E1 | B rate, Hz | 59.69, 59.32, 59.49, 59.44 | 59.49 | 60.7 | 0.0200 | 0.08 | yes | 0.023 |
| E2 | B global frequency, Hz | 178, 187, 186, 183 | 183.5 | ~180 | 0.0194 | 0.06 | yes | 0.013 |
| E3 | C rate, Hz | 37.91, 37.78, 38.08, 37.52 | 37.82 | 37.7 | 0.0032 | 0.01 | yes | 0.0044 |
| E4 | D rate, Hz | 5.51, 5.88, 5.37, 5.26 | 5.501 | 5.5 | 0.0002 | 0.18 | yes | 0.024 |
| E5 | D global frequency, Hz | 23, 20, 22, 26 | 22.75 | 22 | 0.0341 | 0.32 | yes | 0.064 |

| Id | Criterion | Seeds 101-104 | Pass |
|---|---|---|---|
| Q1 | A: saturated or oscillatory, kappa >= 0.5, CV <= 0.1 | `saturated`, kappa 1.000, CV 0.0006-0.0007, rate 333.24-333.27 Hz | yes |
| Q2 | B: `oscillatory`, CV > 0.1 | excess 92.1-129.1, CV 0.754-0.832, kappa 0.302-0.305 | yes |
| Q2 | D: `oscillatory`, CV > 0.1 | excess 5.19-6.10, CV 0.618-0.644, kappa 0.088-0.107 | yes |
| Q3 | C: excess < 5, CV > 0.1 | excess 2.37-4.00, CV 0.404-0.407, kappa 0.201-0.204 (label `irregular`) | yes |

Per seed, e for E1-E5: 101: 0.0166, 0.0111, 0.0055, 0.0010, 0.0455. 102: 0.0228, 0.0389, 0.0022, 0.0684,
0.0909. 103: 0.0199, 0.0333, **0.0100 (fail)**, 0.0242, 0.0000. 104: 0.0207, 0.0167, 0.0048, 0.0444, 0.1818.

Declined alternatives, never scoring: at e <= 0.05 all of E1-E5 pass on this mean (on seeds 4-8, E5 does
not); Q3 as the label `asynchronous` fails on every seed.

## What the conditional verdict rests on

The sources disagree, and both are quoted as they stand:

- Registry note (`dashboard/sources.json`, `verdict_note`) and the header of `../CALIBRATION.md`: the
  condition is **Q3** read in the paper's wording.
- `../RESULT_P3.md`, sensitivity paragraph: "the conditional rests on the **E5 band**, stated above".
- `../PREREG_P3_v4.md` (signed) names no condition. It records both choices made at signature, band (b) and
  Q3 reading (ii), and discloses that (ii) was offered after C had failed (i).

On seeds 4-8 each choice is necessary for 9/9: the declined Q3 reading fails at C, and the declined band
fails E5 (0.064). On seeds 101-104 only the Q3 choice is: E5 passes the 0.05 band (0.034), while Q3 as a
label still fails on every seed. The E5 result under 0.05 also depends on unstated analysis choices (table
below). Reading of this evidence: the verdict rests on the **Q3 wording**; the E5 band is a second
dependence that holds for seeds 4-8 and not for seeds 101-104. Proposal (HN decides): keep the registry
note and correct the sentence in `RESULT_P3.md`.

## Conditions that depart from, or are not stated by, the paper

### Scoring choices

Thresholds, evaluated on the stored values (no new runs):

- Q3 excess floor: Q3 passes for any floor above the largest C excess (4.00 here, 3.27 on seeds 4-8). Q2 at D
  needs a floor no higher than the smallest D excess (5.19 here, about 5.1 on seeds 4-8). Both hold only for
  a floor in (4.00, 5.19] on these seeds; the classifier's value is 5. **This margin is narrow on both sides.**
- Q3 CV floor: passes for any floor below 0.404.
- Q3 as the `asynchronous` label: would need the kappa bound above 0.204 (classifier 0.1) and the CV lower
  bound below 0.404 (classifier 0.7).
- E bands: each E passes for any band at or above its e in the score table.

### Analysis choices (rasters of seeds 101-104 reread)

| Variant | E1 Hz | E2 Hz | E3 Hz | E4 Hz | E5 Hz (e) | Criteria that fail |
|---|---|---|---|---|---|---|
| scored: burn-in 500 ms, grid 1 Hz, window 128 ms | 59.49 | 183.5 | 37.82 | 5.501 | 22.75 (0.034) | none |
| burn-in 250 ms | 59.44 | 183.5 | 37.84 | 5.458 | 20.75 (0.057) | none |
| burn-in 1000 ms | 59.58 | 183.5 | 37.85 | 5.640 | 28.75 (0.307) | Q2 at D (seed 101 excess 4.89) |
| grid 0.5 Hz | 59.49 | 183.1 | 37.82 | 5.501 | 28.25 (0.284) | none |
| grid 2 Hz | 59.49 | 182.5 | 37.82 | 5.501 | 20.5 (0.068) | none |
| window 64 ms | 59.49 | 183.5 | 37.82 | 5.501 | 22.75 (0.034) | Q2 at D (all four seeds, excess 3.57-4.04) |
| window 256 ms | 59.49 | 183.5 | 37.82 | 5.501 | 22.75 (0.034) | none |

- Q3 (excess form) passes in every variant; C never reads `asynchronous`. C excess reaches 4.81 at 256 ms.
- E5 moves between 20.5 and 28.75 Hz: the D spectrum has no sharp peak. Single seeds read 47 Hz (seed 103,
  burn-in 1000 ms and grid 0.5 Hz). E5 stays inside the 0.32 band, by 0.013 at burn-in 1000 ms.
- Q2 at D is sensitive to the window and burn-in. With the finite-size result of `RESULT_P3.md` (S1: D
  irregular at N 6250), D's `oscillatory` label is the weakest of the nine.

### Time step (seed 101)

| dt | E1 Hz | E2 Hz | E3 Hz (e) | E4 Hz | E5 Hz (e) | Q1-Q3 |
|---|---|---|---|---|---|---|
| 0.1 ms | 59.69 | 178 | 37.91 (0.0055) | 5.506 | 23 (0.045) | pass |
| 0.05 ms | 60.69 | 179 | 38.08 (0.0102, fail) | 5.606 | 19 (0.136) | pass |

E3's 1% band is about the size of the seed and step variation at C. `RESULT_P3.md` S3 (seeds 4-5) found C
seed 4 reading `oscillatory` (excess 5.46) at dt 0.05 ms; here seed 101 reads 3.83. Over seeds 4, 5 and
101, Q3 therefore fails on one of three at the halved step.

### Cited from `RESULT_P3.md`, not repeated

Finite size (S1: N 6250), run length (S2: 5000 ms) and float64 (C, seed 4). N 12500 is the paper's.

### Not run

| Condition | Reason |
|---|---|
| Initial voltage V0 = 0 (paper silent) | Not exposed by the lane (`CRITERIA_P6_FRESH.md`). Needs a lane change, then about 1.4 h of CPU per value per seed (four points at 1000-1450 s each, observed). Burn-in 250-1000 ms covers part of the transient question (inferred). |
| Autapses excluded (paper silent) | Same lane change and cost. One input in 1250, so a small effect is expected (inferred, untested). |
| External drive not delayed by D | Equal in law for stationary independent trains (`PORT_SPEC.md` row 10). |
| Strict threshold V > theta | Measure-zero difference (inferred, `PORT_SPEC.md` row 4). |
| Integrator (paper silent) | The lane has one exact-decay step; the dt check above is the only probe. |

## Panel inventory (proposal; HN decides; `dashboard/sources.json` unchanged)

Source: `../SOURCE_P1.md`, read from the author's copy on 2026-10-19. The article could not be fetched again
for this file (publisher copy closed, repository copy behind a login, web archive offline), so no panel was
compared with the printed figure, and figures that the source record does not describe are not listed.

### Fig. 8 (each point: a raster of 50 cells and global activity in 0.1 ms bins)

| Panel | Content | Proposed status | Evidence and limit |
|---|---|---|---|
| 8A | SR, (g, nuext/nuthr) = (3, 2): synchronized, regular, high rate | pass | Q1 (seeds 4-8, 101-104). The paper states no rate. Raster not drawn against the figure. |
| 8B | SI fast, (6, 4): about 180 Hz global, 60.7 Hz cells | pass | E1, E2, Q2. Raster not drawn against the figure. |
| 8C | AI, (5, 2): stationary global, 37.7 Hz cells | partial | E3 passes; Q3 passes only in the paper's-wording reading; cells are more regular than the `asynchronous` label allows. |
| 8D | SI slow, (4.5, 0.9): 22 Hz global, 5.5 Hz cells | partial | E4, E5, Q2 pass as scored; the Q2 label depends on window, burn-in and N. |

### Whole paper

| Item | Content as recorded | Proposed status |
|---|---|---|
| Fig. 1 | Stationary branches: rate and CV against g (CE 4000, J 0.2 mV) | not run |
| Fig. 2 | Phase diagrams and stability boundaries (theory) | not run |
| Fig. 3 | Oscillation frequencies against delay and g | not run |
| Fig. 8 | Four states, simulation | see above |
| All other figures and panels | Not described in the source record; number and content unknown | unknown: needs the article |

Before these become registry rows, someone with access to the article should list every figure and panel.
Figs. 1-3 need the mean-field and linear-stability theory, which the lane does not implement; Model B
(distinct E and I parameters) is also not implemented.

## Raster check

All 20 saved rasters (16 at dt 0.1 ms, 4 at dt 0.05 ms) were rescored at the default settings in a separate
script: rate, CV, kappa, excess and peak frequency match the stored rows exactly (largest relative difference
0.0), and every label matches.
