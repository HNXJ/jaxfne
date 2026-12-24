# CAMINOS mean-field criteria, version 3, for PLoS CB Fig. 5A only

**DRAFT, NOT OWNER-SIGNED, POST HOC.** It replaces the "5A" section of version 2 (`CRITERIA_MF45_v2.md`); versions 1
and 2 stay unchanged with their own verdicts, and version 2 still holds for Figs. 4B and 5B. Scored by
`run_mf45_v3.py` from the committed sweep receipts (`../scores/mf45/`); no new simulation.

## Why a new version, and what was already known

Versions 1 and 2 scored Fig. 5A on its end points only. Its panels also plot the frequency, the fixed point r_E*
and the limit-cycle maximum and minimum against each coupling.

Known before this file was written, so nothing here is a blind test: the sweep receipts, their end points, and a
review's comparison with the figure by eye (code T_v matches at 0 and 3 nS; printed T_v does not, for example
r_E* 1.39 against 1.04 Hz at 0 nS). The readings and tolerances below were fixed with that result known.

## Figure readings

Source: the `size=large` PNG of figure g005 of 10.1371/journal.pcbi.1014378 (1198 x 2480, sha256 7d6238c0...).
Method: the value at coupling g is read at the pixel column of g (linear in the x tick columns). Line pixels are
selected by colour (black: frequency and fixed point; orange: maximum and minimum), their centroid row is taken per
column, a straight line is fitted over the columns within a few pixels of the target column (the dashed fixed-point
line has gaps), and its row is converted with the y tick rows.

| Panel | x ticks, column = nS | y ticks, row = value |
|---|---|---|
| frequency, PV->SOM | 166 = 0, 359 = 2 | 75 = 45, 181 = 30, 287 = 15, 392 = 0 Hz |
| frequency, SOM->SOM | 766 = 0, 959.5 = 2 | 162 = 40, 277 = 20, 392 = 0 Hz |
| r_E, PV->SOM | 163 = 0, 313 = 1.5, 463 = 3 | 619 = 1.6, 732 = 1.2, 844.5 = 0.8 Hz |
| r_E, SOM->SOM | 765 = 0, 915 = 1.5, 1064.5 = 3 | 618 = 1.6, 731 = 1.2, 844 = 0.8 Hz |

Reading error (our estimate, not a statistic): r_E 0.02 Hz (about 6 pixels, more than the line width); frequency
0.5 Hz (the plotted line is stepped and about 6 pixels, 0.9 Hz, wide).

### Fixed point r_E* (Hz)

| g (nS) | 0 | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|
| PV->SOM | 1.04 | 1.19 | 1.36 | 1.48 | 1.50 | 1.50 |
| SOM->SOM | 1.04 | 1.10 | 1.15 | 1.18 | 1.21 | 1.24 |

### Limit-cycle maximum and minimum of r_E (Hz), and frequency (Hz)

| Coupling | g (nS) | maximum | minimum | frequency |
|---|---|---|---|---|
| PV->SOM | 0 | 1.82 | 0.80 | 35.1 |
| PV->SOM | 0.3 | 1.67 | 0.88 | 37.3 |
| PV->SOM | 0.5 | 1.54 | 0.96 | 38.9 |
| SOM->SOM | 0 | 1.82 | 0.80 | 35.1 |
| SOM->SOM | 0.5 | 1.62 | 0.90 | 40.5 |
| SOM->SOM | 1.0 | 1.46 | 0.98 | 45.1 |
| SOM->SOM | 1.5 | 1.30 | 1.07 | 49.1 |

The magenta amplitude of the top panels (about 0.35 at 0 nS, where half the plotted maximum minus minimum is 0.51)
has no stated definition and is not compared.

## Criteria (per coupling, each T_v form scored on its own)

PV->SOM is 5A left, SOM->SOM is 5A right.

| Id | Criterion |
|---|---|
| A1, A2, A3 | as in version 1: amplitude never rises along g; one transition to non-oscillating; PV->SOM ends first |
| G | first stable g within 0.1 nS of the version 2 reading (PV->SOM 0.75, SOM->SOM 1.72 nS) |
| H | `fixed_E_hz` within 0.05 Hz of the r_E* reading at all six g, each with solver residual below 1e-6 |
| E | `max_E_hz` and `min_E_hz` each within 0.05 Hz of the reading at every envelope g, the point oscillating |
| F | `freq_hz` within 1 Hz of the frequency reading at every frequency g, the point oscillating |

Verdict per panel: `fail` if any of A1, A2, A3 or G fails; else `pass` if H, E and F all hold; else `partial` (the
text's trends and end point hold, the plotted curves do not).

Must fail: each form's sweep of one coupling scored against the other panel's readings fails H.

The tolerances of G, H, E and F were chosen after the data above were seen. Each verdict is reported with the largest
deviation per criterion, so that the effect of another tolerance can be read off.
