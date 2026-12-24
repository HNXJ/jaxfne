# CAMINOS mean-field verdicts (PLoS CB 2026, Figs 1D and 6)

Code: `caminos_meanfield.py` (tests `test_caminos_meanfield.py`, 32 pass). Reproduce with
`python caminos_meanfield.py`. Paper text: PMC13286281, Results (Eqs. 1, 10-14) and Methods (Eqs. 19-20,
Tables 1-4). Tolerances, set after the data (no preregistration): frequency within 15%, and the sign and order of every
lead.

## Linear model (Fig 6), A = Q - I, tau = 20 ms

| Panel | Paper | Port | Verdict |
|---|---|---|---|
| 6A | about 40 Hz; PV leads SOM by 4 ms | 37.33 Hz; PV leads SOM by 4.06 ms, E by 5.80 ms | pass |
| 6B | on the red line Q_SOM->PV = 0.6 Q_SOM->E - 0.35: pure oscillation; above: damped; below: growing | the same three regimes at Q_SOM->E 2, 4, 6 (offset 0.5) | pass |
| 6C left | det(Y) = (59 Q_PV->SOM - 220)/5; damped below 220/59, a positive real eigenvalue above | damped at 3.719, positive real at 3.739 | pass |
| 6C right | damping grows with Q_SOM->SOM | Re -9.00, -17.70, -33.88, -58.29 1/s at 0.5, 1, 2, 4 | pass |

## Nonlinear AdEx mean field (Fig 1D)

The paper reports 35 Hz and a PV-SOM delay near 7 ms, with mean rates close to the network's (PV > SOM > E).

Oracle: the authors' notebook `E_PV_SOM_Meanfield.ipynb`, Zenodo 10.5281/zenodo.20391405 (CC-BY 4.0, zip md5
5717b20c10902a629bb7da999b4b4d53, local copy `F:\warehouse\caminos\zenodo_20391405`, read 2026-10-31). It was
read and transcribed, not executed.

Finding: Table 3 prints its quadratic columns as mu2, sigma2, tau2, mu_sigma, mu_tau, sigma_tau. The code
applies the same ten values in the order mu2, mu_sigma, mu_tau, sigma2, sigma_tau, tau2. The first port
followed the printed headers and gave 12.50 Hz with SOM 29.21 Hz above PV 7.28 Hz. The port now follows the
code's order.

| Model, mean over 2-4 s of a 4 s run | E | PV | SOM | E peak | PV leads SOM |
|---|---|---|---|---|---|
| Port, code term order | 1.56 Hz | 8.78 Hz | 7.98 Hz | 33.50 Hz | 7.76 ms |
| Port, Table 3 header order (before) | 4.08 Hz | 7.28 Hz | 29.21 Hz | 12.50 Hz | |
| Transcription of the authors' code | 1.25 Hz | 9.17 Hz | 6.73 Hz | 35.00 Hz | |

Fixed point (Eq. 20), code order: E 1.387, PV 8.872, SOM 6.363 Hz.
Verdict: pass (frequency 4% low; PV > SOM > E; delay 7.8 ms against about 7). `test_fig1d_*` holds it and
fails on the header order.

The code confirms three readings the text leaves open:

- The adaptation term divides a (mu_V - E_L) by tau_w (Eq. 16), where Eqs. 1 and 20 print it without.
- Table 4 is in volts.
- E's D mu_V0 is 0.05.

One remaining difference: the code weights inhibitory inputs in T_v by (Q_I U_I)^2 against the printed
(U_I tau_I)^2. The port defaults to the printed form; `tv_form="code"` gives 35.0 Hz, as the transcription above.

Observed properties of the fitted polynomial (pinned by tests): the PV transfer rises with nu_PV at low rates
(72.73 to 74.15 Hz as nu_PV goes 0.5 to 2 Hz at nu_E = nu_SOM = 0.5 Hz). With weak inhibition the E transfer
rises with nu_PV (39.71 to 45.43 Hz over the same range); near the operating point it falls.

## Nonlinear mean field, added couplings (Fig 5A)

The paper adds PV->SOM and SOM->SOM (p 0.07, inhibitory, 2 ms delay) and sweeps each on 0-3 nS with the other at
0; oscillation ends near 0.7 nS for PV->SOM and near 1.7 nS for SOM->SOM (figure readings). Port: `fig5a_sweep`,
31 points per coupling, oscillation = a sustained cycle after a +5% perturbation of the fixed point (receipt
`F:/warehouse/caminos/plos_text/fig5a_sweep_8516c721.json`, `_meta` holds the SHA, the `fig5a_point` defaults and
the two thresholds; its dirty flag records docstring-only edits made during the run). No tolerance was declared
before the run.

Both T_v forms are reported (Hamm 2026-11-07): `tv_form="printed"` (default, line 204) and `tv_form="code"`
(the authors' notebook, inhibitory inputs weighted by (Q_I U_I)^2; see "One remaining difference" above). Code-form
receipt: `F:/warehouse/caminos/plos_text/fig5a_sweep_tvcode_8a6ccfc4.json` (clean tree at 8a6ccfc4, same grid and
thresholds).

| Coupling | Paper, oscillation ends | Printed T_v: last oscillating / first stable | Code T_v | Frequency at 0 nS, printed / code |
|---|---|---|---|---|
| PV->SOM | about 0.7 nS | 0.7 / 0.8 nS | 0.7 / 0.8 nS (0.7 borderline: peak-to-peak 1.25 mHz against the 1 mHz floor) | 33.5 / 35.0 Hz (paper about 35) |
| SOM->SOM | about 1.7 nS | 1.3 / 1.4 nS (Hopf near 1.33) | 1.6 / 1.7 nS | 33.5 / 35.0 Hz |

PV->SOM agrees with the figure reading in both forms. SOM->SOM ends about 0.35 nS early with the printed form and
within one grid step of the figure reading with the code form, which also removes the 4% frequency offset (one grid,
no tolerance declared). The code form is dimensionally inconsistent (A^2/s terms beside V^2 s terms), so the
printed form stays the default; `test_tv_form_*` pin both.

## Nonlinear mean field, SOM/PV density ratio (Fig 4A bottom)

The paper's claims (caption, no numbers): higher SOM/PV lowers the oscillation frequency and raises its amplitude.
Port: `fig4a_sweep`, N_PV + N_SOM held at 1500 and split as the network sweep (N_PV = round(1500 / (1 + r))), ratios
0.5-4 in steps of 0.25, the Fig 5A stability definition (`sweep_point_metrics`). Receipt
`F:/warehouse/caminos/plos_text/fig4a_sweep_b0ea3f66.json` (clean tree at b0ea3f66, both T_v forms; sha256 7edb56f6...).

| Ratio | 0.5 | 0.75 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| Frequency, printed / code (Hz) | stable / stable | 38.5 / 39.0 | 33.5 / 35.0 | 19.5 / 20.5 | 14.5 / 15.0 | 12.5 / 12.5 |
| E amplitude, printed / code (Hz) | 0.001 / 0.001 | 0.31 / 0.30 | 0.60 / 0.51 | 2.50 / 2.37 | 5.74 / 6.49 | 9.54 / 10.15 |

Both claims hold in both forms: the frequency falls and the amplitude rises monotonically from 0.75 to 4. At 0.5 the
mean field sits at a stable fixed point, where the network still oscillates (39.4 Hz, `RESULT_PLOS_FIGS.md` 4A). Code
form: the fixed-point solver did not converge at ratios 2.5, 2.75, 3 and 4 (residual 7.8-9.3), so `fixed_E_hz` is not
valid there; frequency and amplitude come from the main run and do not use the fixed point.

## Figs. 4B, 5A, 5B (criteria drafts in `mf45/`, not owner-signed; every verdict here is post hoc for version 2)

**In short.** With the printed T_v weighting the port fails Fig. 4B bottom and Fig. 5B. With the T_v weighting of the
authors' code it reproduces Fig. 5B as printed and passes Fig. 4B. "Printed" means the printed T_v line only: both
forms take the Table 3 coefficient order from the code (Fig 1D section). The code form stays dimensionally
inconsistent, and which form the paper should have used is not decided here.

Version 1 (`mf45/CRITERIA_MF45.md`, `mf45/run_mf45.py`, run at 58072ba5; receipts
`scores/mf45/{score_4b,score_5,sensitivity_5b}.json`) is kept as scored. Two of its statements are wrong: Fig. 4B's
top panel plots the transient, and Fig. 5 plots the end points and traces. Version 2 (`mf45/CRITERIA_MF45_v2.md`,
committed at 99542ce0 before its run; `mf45/run_mf45_v2.py`, run at bd0cd387; receipts
`scores/mf45/score_v2_{4b,5}.json`) uses them. CPU, deterministic, no seeds. It lists the figure readings, how each
was made and its error, and what was already known when it was written.

### Fig. 4B: the plotted pulse (G_EE 2.0 to 2.8 nS, 40 ms)

Harness: the pulse integrator equals `simulate_meanfield` (difference 0.0 Hz). No control (A = 0 or -0.4) reaches
200 Hz in either form.

| At the read onset phase | Figure | Printed T_v | Code T_v |
|---|---|---|---|
| ratio 4, E / PV / SOM 460 ms after the pulse (Hz) | 481 / 168 / 472 | 0.8 / 5.9 / 4.8 | 480 / 167 / 471 |
| ratio 4, E peak (Hz) | 483 | 41 | 483 |
| ratio 1, E / PV / SOM peaks (Hz) | 4.9 / 15 / 54 | 5.2 / 13 / 58 | 4.6 / 15 / 54 |
| P1: ratio 4 seizure-like (read phase, and +- its error) | yes | no, no, no | yes, yes, yes |
| P2: ratio 1 below 200 Hz (read phase, and +- its error) | yes | yes, yes, yes | yes, yes, yes |
| 4B bottom | | **fail** | pass |
| 4B middle | | partial (the pulse does not separate the ratios) | pass |

- Onset phase matters. Code T_v: ratio 4 is seizure-like at 9 of 20 phases (0.55 to 0.95 of the cycle, the read phase
  0.82 among them); ratio 1 at none. Printed T_v: neither ratio at any of the 20 phases, ratio 4 peaks at 19-41 Hz.
- Widths 35 and 45 ms, A 0.39 and 0.41 and dt 0.05 ms change no outcome in either form.
- The high state does not last. Code T_v, read phase: the last second of a 4 s run averages 3.6 Hz, and no scanned
  phase is still high then. E stays above 200 Hz until about 1.1 s after the pulse (one extra run, in no receipt). The
  figure shows 460 ms, so it neither supports nor contradicts this.
- The text's 1/T_ref is 200 Hz; the figure and the code form reach about 480 Hz.
- Seen after the run, not scored: before the pulse the figure's ratio-4 cycle peaks at E 19.7, PV 87, SOM 117 Hz. The
  A = 0 runs give 20.8, 86, 117 Hz (code T_v) and 19.5, 54, 114 Hz (printed T_v).

Version 1's `partial` for 4B bottom is withdrawn under the printed T_v. Its pass was a 50 Hz crossing (peak 50.3 Hz,
back to baseline) under a pulse of our choosing, which is not the printed panel.

### Fig. 5B: reduced system

| | Figure | Printed T_v | Code T_v |
|---|---|---|---|
| state at 0 nS | oscillates, 33.5 Hz | stable (E 0.50, PV 3.28, SOM 0.015 Hz) | 33.5 Hz, SOM 3.0 ms behind PV |
| E, PV, SOM min-max (Hz) | 0.4-1.6, 0.3-1.35, 2.7-9.4 | no cycle | 0.47-1.57, 0.28-1.33, 2.70-9.44 |
| PV->SOM, oscillation ends (nS) | 3.01 | no cycle | 3.0 |
| SOM->SOM, oscillation ends (nS) | 0.31 | no cycle | 0.3 |
| T1-T3, L1-L3, R1-R3, F1-F4 | | all 13 fail | all 13 pass |

The drive-0 control does not oscillate in either form. The printed-form sweep points are identical to version 1's.
Under the printed T_v none of version 1's variants oscillates either (tau_d 2 ms, dt 0.05 ms, a kept, start at 1 Hz,
drive 0.75 and 1.5 Hz, SOM E_L -70 and -80 mV). The spiking raster of 5B top is not run. The height of the sweep
panels' amplitude axis (about 0.35 at 0 nS, by eye) is not our half peak-to-peak (0.55); its definition is not stated
and it is not compared.

### Fig. 5A

Version 1's A1-A3 (post hoc; the runner now reads the sweep receipts from `scores/mf45/`) pass for both couplings in
both forms: the amplitude falls at every step, first stable g is 0.8 nS for PV->SOM and 1.4 (printed) or 1.7 nS
(code) for SOM->SOM, and the A1 control on the Fig. 4A ratio sweep fails as it must. Against the figure end points
(version 2): PV->SOM 0.75 nS matches in both forms; SOM->SOM 1.72 nS matches the code form only, and **the printed
form ends 0.3 nS early**.

### Proposed to HN (`dashboard/sources.json` unchanged)

| Panel | Proposed | Note |
|---|---|---|
| 5A left | pass, post hoc | both forms |
| 5A right | pass, post hoc | text criteria; the plotted end point is met by the code form only |
| 4B middle | partial | printed T_v; pass with the code form |
| 4B bottom | fail, printed T_v | pass with the code form (post hoc) |
| 5B bottom left, right | fail, printed T_v | pass with the code form (post hoc) |
| 5B top | fail, printed T_v | code form: mean field passes, raster not run, at most partial |

For HN: whether a code-form pass counts for a panel's status, or is recorded only as a declared variant.
