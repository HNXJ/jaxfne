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
Post hoc, `check_floor.py`.

## Direction index without connections

The scored P3 v2 run gives the frequency asymmetry index (mDAI) only for connected areas. On seeds 30-39 it is
0.39 (SD 0.13; 10 of 10 above 0.05) with the connections and -0.03 (SD 0.12; p 0.37 against 0) without them; Welch
p 3e-7. Unsigned, `granger_null.py`, criteria in its header.

## Limits

- The 30-area hierarchy, the other half of the lesson, is not run.
- That gamma is superficial and alpha deep follows from the chosen time constants; the test here is the direction of influence.
- The paper also attributes part of the gamma rise to synchrony beyond the mean input (its constant-input control). Not run.
- `run/check_floor.json` and `run/granger_null.json` were made from scripts committed with this file, after `0dc84b85`.
