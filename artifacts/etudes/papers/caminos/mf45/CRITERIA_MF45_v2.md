# CAMINOS mean-field criteria, version 2, for PLoS CB Figs. 4B, 5A, 5B

**DRAFT, NOT OWNER-SIGNED, POST HOC.** Version 1 (`CRITERIA_MF45.md`) stays unchanged with its own verdicts.
Runner: `run_mf45_v2.py`. Deterministic ODEs, so there are no seeds.

## Why a new version, and what was already known

Version 1 called the Fig. 4B transient unstated and said no end point is printed for Figs. 5A and 5B. Both miss
what the figures plot: Fig. 4B's top panel plots the pulse, and Fig. 5 plots the end points and traces.

Known before this file was written, so nothing here is a blind test: the version 1 receipts (`../scores/mf45/`,
including the code-T_v frequency 33.5 Hz and end points 3.0 and 0.3 nS of Fig. 5B), the Fig. 5A sweep receipts, and
a reviewer's port runs with the plotted pulse amplitude (printed T_v: ratio 4 peaks at 20-42 Hz; code T_v: ratio 4
reaches about 483 Hz at some onset phases, ratio 1 at most 11 Hz, the high state gone by the last second of a 4 s
run). No run of the criteria below was made before this file was committed.

## Figure readings

Source: the `size=large` PNG of figures g004 (1395 x 875, sha256 4cb6b886...) and g005 (1198 x 2480, sha256
7d6238c0...) of 10.1371/journal.pcbi.1014378. Method: pixel rows and columns of the axis ticks, and of the plotted
lines selected by colour. Errors are our estimate of the reading, not a statistic.

| Quantity | Value | How read | Reading error |
|---|---|---|---|
| Pulse levels, G_EE | 2.0 to 2.8 nS (A = 0.40) | ticks 2.0 and 2.5 at rows 152.5 and 98.5; pulse top at row 66.5 | 0.015 nS (A 0.01) |
| Time scale | 0.648 px/ms | no bar is drawn by the "100ms" label; pre-pulse peak spacing (18.47 px at ratio 1, 51.0 px at ratio 4) times the Fig. 4A curve frequency (34.8 and 12.8 Hz) | 2 % |
| Pulse width | 40 ms | edges at columns 921.5 and 947.0 | 5 ms |
| Trace shown after the pulse | 460 ms | traces end at column 1245 | 10 ms |
| Onset phase, ratio 1 | 0.51 of a cycle after the last E peak | that peak at column 912.0 | 0.11 |
| Onset phase, ratio 4 | 0.82 of a cycle after the last E peak | that peak at column 879.5 | 0.04 |
| 4B middle (ratio 1) peaks | E 4.9, PV 15, SOM 54 Hz | ticks 30 and 0 Hz | 0.5 Hz |
| 4B bottom (ratio 4) end state | E 481, PV 168, SOM 472 Hz | ticks 300 and 0 Hz | 4 Hz |
| 5A, oscillation amplitude reaches 0 | PV->SOM 0.75, SOM->SOM 1.72 nS | magenta line meets its floor | 0.05 nS |
| 5B frequency at 0 nS | 33.5 Hz | first point of both black curves | 0.3 Hz |
| 5B amplitude reaches 0 | PV->SOM 3.01, SOM->SOM 0.31 nS | magenta line meets its floor | 0.05 and 0.02 nS |
| 5B rate traces, min-max | E 0.4-1.6, PV 0.3-1.35, SOM 2.7-9.4 Hz | ticks 6 and 0 Hz | 0.1 Hz |

Two things in the source disagree and are recorded, not resolved: (a) the text makes the seizure-like E rate the
inverse of the refractory period, 1/T_ref = 200 Hz with T_ref = 5 ms, while Fig. 4B plots 481 Hz (the mean field has
no refractory cap); (b) if the 100 ms bar of Fig. 5B also scales the rate traces below the raster, their period gives
about 37 Hz against 33.5 Hz in the sweep panels. Which panels the bar scales is not stated.

## 4B: the plotted pulse (both T_v forms, each scored on its own)

Model as version 1 (Euler dt 0.1 ms, `DEFAULT_START`, w = 0, delay 2 ms). Q_EE is multiplied by 1.4 for 40 ms. The
period is the mean interval of the E peaks between 1.0 and 2.2 s of the run without pulse; the onset is the first E
peak at or after 2.0 s plus phase x period. The window ends 460 ms after the pulse.

**Seizure-like** (from the text: "maximum firing rate of the excitatory population, equal to the inverse of the
refractory period", a "phase transition" to a fixed point): the E rate is at least 200 Hz at every step of the last
100 ms of the window.

| Id | Panel | Criterion |
|---|---|---|
| P1 | 4B bottom | ratio 4 is seizure-like |
| P2 | 4B middle | the E rate of ratio 1 stays below 200 Hz from onset to the end of the window |

Verdict rule, per T_v form. 4B bottom: `pass` if P1 holds at the read phase and at the read phase +- its error;
`partial` if it holds at the read phase only; else `fail`. 4B middle: `fail` if P2 fails at any of its three phases;
else `pass` if 4B bottom is `pass` in the same form, else `partial` (the pulse then does not separate the ratios).

Must fail to be seizure-like or to reach 200 Hz: A = 0 and A = -0.4, both ratios, both forms. Harness check: at A = 0
the pulse integrator equals `simulate_meanfield` (largest absolute difference below 1e-9 Hz).

Reported, never scoring: onset phases 0, 0.05, ..., 0.95 (how many are seizure-like); peaks and end rates beside the
readings above; the mean E rate over the last 1 s of a run lasting 4 s after the pulse (the figure shows 460 ms
only); widths 35 and 45 ms; A 0.39 and 0.41; dt 0.05 ms.

## 5B: reduced system (both T_v forms, each scored on its own)

Version 1's T1-T3, L1-L3 and R1-R3, with the same settings and full 0-5 nS sweeps in both forms, and:

| Id | Figure reading | Criterion |
|---|---|---|
| F1 | frequency at 0 nS | E frequency within 33.5 +- 1 Hz |
| F2 | PV->SOM end point | first non-oscillating g within 3.0 +- 0.1 nS |
| F3 | SOM->SOM end point | first non-oscillating g within 0.3 +- 0.1 nS |
| F4 | rate traces | min and max of E, PV, SOM over the last 4 s at 0 nS each within 0.3 Hz of the reading |

A form reproduces the printed figure only if F1-F4 all pass. Must fail T1: drive 0 Hz, both forms. The spiking raster
of the top panel is not run.

## 5A: figure end points (committed sweep receipts; results already known)

| Id | Criterion, per T_v form |
|---|---|
| G1 | PV->SOM first stable g within 0.1 nS of 0.75 nS |
| G2 | SOM->SOM first stable g within 0.1 nS of 1.72 nS |

The tolerances of P1, P2, F1-F4, G1 and G2 were chosen after the data above were seen.
