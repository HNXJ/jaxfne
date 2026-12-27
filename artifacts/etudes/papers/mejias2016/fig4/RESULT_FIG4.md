# Mejias et al. (2016), Fig. 4: result, 2026-12-24

**All four criteria of `CRITERIA_FIG4.md` pass on both routes.** The criteria are unsigned, so this supports the paper's
main lesson and is not a signed verdict. Criteria and code were committed before the run (`0dc84b85`); receipts in `run/`.

Ratio of peak spectral power, stimulation over rest, 30 trials of 40 s, 95 % bootstrap interval, paired t:

| Contrast | jaxfne | Authors' loop in NumPy | Areas disconnected (jaxfne) |
|---|---|---|---|
| Drive V1: gamma in V4 L2/3 | 3.53 [3.15, 3.93], p 1e-17 | 3.58 [3.35, 3.82], p 1e-21 | 0.94 [0.85, 1.04], p 0.24 |
| Drive V4: gamma in V1 L2/3 | 0.35 [0.32, 0.38], p 7e-19 | 0.58 [0.53, 0.63], p 8e-11 | 0.98 [0.91, 1.06], p 0.54 |
| Drive V4: alpha in V1 L5/6 | 1.63 [1.46, 1.83], p 3e-8 | 1.32 [1.18, 1.48], p 6e-5 | 0.98 [0.91, 1.08], p 0.70 |
| Drive V1: alpha in V4 L5/6 (reported only) | 0.86 [0.76, 0.98], p 0.03 | 0.94 [0.86, 1.03], p 0.20 | 0.96 [0.85, 1.09], p 0.56 |

The paper finds a large gamma rise, a gamma drop, an alpha rise, and a small alpha decrease that is not significant.

## Why the two routes differ in size

jaxfne holds rates at or above 0; the authors' code does not, and the driven V1 superficial cells sit near 0. The
prediction was that a floor at 0 moves the authors' loop to the jaxfne value. It does: the V1 gamma ratio goes from 0.58
to 0.33 [0.30, 0.36], the alpha ratio from 1.32 to 1.56, and the mean V1 superficial rate from 0.114 to 0.200 (jaxfne 0.200).
Post hoc, `checks/check_floor.py`.

## Mean input or synchrony?

The paper replaces the other area by a constant input of the same mean and reports that this gives most of the gamma
rise and most of the alpha rise, and that synchrony between the areas adds a substantial part of the gamma rise.
Criteria and code were committed before this run (`c2b26c30`), in `checks/mean_input.py`, but after a reviewer's trial on
the NumPy loop had shown that a constant input raises V4 gamma, lowers V1 gamma and raises V1 alpha. Share of each effect that the
constant input gives, with a 95 % bootstrap interval over trials (the intervals are post hoc):

| Effect | jaxfne | Authors' loop | Authors' loop, floor at 0 (post hoc) |
|---|---|---|---|
| V4 gamma rise | 0.41 [0.36, 0.45] | 0.44 [0.37, 0.51] | 0.44 [0.38, 0.51] |
| V1 gamma drop | 1.00 [1.00, 1.01] | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] |
| V1 alpha rise | 0.82 [0.65, 1.00] | 0.25 [-0.09, 0.44] | 0.49 [0.36, 0.61] |

- **V4 gamma, synchrony part: passes on both routes** (p 5e-14 and 1e-12). The point
  estimates put more than half of the rise on the rhythmic input; the interval of the authors' loop reaches one half.
- **V4 gamma, constant part: fails on both routes.** The constant input doubles gamma (x2.02 and x2.13), but its share is
  below the 0.5 set here for the paper's "major part". That number is this lane's reading, not the paper's.
- **V1 alpha, constant part: unresolved.** It passes in jaxfne and fails in the authors' loop (p 0.14). The floor on
  rates explains part of the gap, not all of it.
- **V1 gamma drop:** entirely mean input. It is evidence for feedback inhibition, not for a rhythm that travels.

## Direction index without connections

The scored P3 v2 run gives the frequency asymmetry index (mDAI) only for connected areas. On seeds 30-39 it is
0.39 (SD 0.13; 10 of 10 above 0.05) with the connections and -0.03 (SD 0.12; p 0.37 against 0) without them; Welch
p 3e-7. Unsigned, `checks/granger_null.py`, criteria in its header.

## Limits

- The 30-area hierarchy, the other half of the lesson, is not run.
- That gamma is superficial and alpha deep follows from the chosen time constants; the test here is the direction of influence.
- The authors' `periodogram` pads each trial with zeros to a power of two; this scorer does not. A reviewer's trial with
  padding on the NumPy loop gave 3.25, 0.57 and 1.38 for the three gated ratios, with the same conclusions.
- `run/trials_jaxfne.json` lists trials in worker order (0, 4, 8, ..., 1, 5, ...). Rest and stimulation stay paired.
- `checks/run/check_floor.json` and `checks/run/granger_null.json` were made from scripts first committed together with their output, so
  git cannot show that their predictions came first.
