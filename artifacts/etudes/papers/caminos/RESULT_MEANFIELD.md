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

## Figs. 4B, 5A, 5B against `CRITERIA_MF45.md` (draft, not owner-signed)

`run_mf45.py` at 58072ba5, CPU. Receipts `scores/mf45/{score_4b,score_5,sensitivity_5b}.json`. Deterministic ODEs, no
seeds. Harness check: the pulse integrator equals `simulate_meanfield` exactly (difference 0.0 Hz).

### Fig. 5A: POST HOC

The criteria were written after the data existed and were read, so these verdicts can only be proposed as post hoc.
Column order checked against the receipts and the Fig. 5 caption: left is PV->SOM, right is SOM->SOM; the table above
(printed T_v before code T_v) matches its receipts.

| Panel | A1 amplitude not rising | A2 first stable g, printed / code | A3 PV->SOM ends first | Verdict (post hoc) |
|---|---|---|---|---|
| 5A left | pass, falls at every step | 0.8 / 0.8 nS | pass (0.8 < 1.4; 0.8 < 1.7) | pass |
| 5A right | pass, falls at every step | 1.4 / 1.7 nS | pass | pass |

Must-fail check: A1 on the Fig. 4A ratio sweep fails (rises by up to 0.97 Hz between points). The end points are not
scored, since the paper prints none.

### Fig. 4B: transient E-E increase (square pulse of our choosing)

| Run | A* ratio 4 | A* ratio 1 | B1 | B2 |
|---|---|---|---|---|
| primary (D 200 ms, 50 Hz) | 0.5 (peak 50.3 Hz) | 0.7 | pass | pass (ratio 1 peaks at 17.2 Hz at A 0.5) |
| D 100 / 500 / 1000 ms | 0.6 / 0.5 / 0.5 | 0.9 / 0.6 / 0.6 | pass | pass |
| onset + 7 / 14 / 21 ms | 0.5 each | 0.7 each | pass | pass |
| threshold 30 Hz | 0.2 | 0.6 | pass | pass |
| **threshold 100 Hz** | 0.9 | 0.8 | pass | **fail** |
| code T_v | 0.2 | 0.6 | pass | pass |
| dt 0.05 ms | 0.6 | 0.7 | pass | pass |

Must-fail controls hold: at A = 0 and -0.5 neither ratio passes 50 Hz (ratio 1 peaks 2.2 and 2.4 Hz, ratio 4 19.6 and
20.2 Hz).

Panels: 4B middle pass and 4B bottom pass on the drafted criteria; proposed `partial` for both, and the evidence is weak:

- The ordering depends on the runaway threshold: it reverses at 100 Hz.
- Ratio 4 starts from a larger cycle (peak 19.6 against 2.2 Hz). At A = 0.5 its peak grows 2.6-fold and ratio 1's
  7.8-fold, so a relative threshold could order them the other way (observation after the run, not scored).
- Printed T_v (all its variants): no persistent transition. At A*, and at every amplitude scanned, the mean E rate over
  the last 1 s is near its baseline (ratio 4 5.1-5.5 Hz, ratio 1 about 1.55 Hz).
- Code T_v: **ratio 1**, not ratio 4, ends in a persistent high state (A = 0.6: peak 482 Hz, last 1 s 461 Hz). Ratio 4
  passes 100 Hz at A = 0.3 (peak 485 Hz) and returns (4.5 Hz). This is against the paper's direction. B1 and B2 still
  pass there because they score only the 50 Hz crossing.
- Each scan stops at the first 100 Hz peak, so larger pulses were not tried. The paper's "phase transition" at ratio 4
  is not reproduced here.
- Not varied: the pulse shape (square only).

### Fig. 5B: reduced system

| Panel | Criterion | Result (printed T_v, the drafted choice) | Verdict |
|---|---|---|---|
| 5B top | T1 oscillates; T2 35 Hz +- 15 %; T3 PV leads SOM | stable point, E 0.50, PV 3.28, SOM 0.015 Hz; all three fail | fail |
| 5B bottom left | L1-L3 | no oscillation at 0 nS; L1 fails, L2 and L3 have nothing to test | fail |
| 5B bottom right | R1-R3 | same | fail |

Must-fail control holds (drive 0 Hz does not oscillate), though with the primary run also stable it discriminates
nothing.

Sensitivity: **the verdict depends on the T_v form.** With the code T_v (the authors' notebook weighting) the reduced
system oscillates at 33.5 Hz with SOM 3.0 ms behind PV, so T1-T3 would pass; mean rates are E 0.86, PV 0.68, SOM 5.96 Hz
(SOM above PV), and oscillation ends at 3.0 nS for PV->SOM and 0.3 nS for SOM->SOM (bisection; monotonicity of the
amplitude not checked). No other variant oscillates under printed T_v: tau_d 2 ms, dt 0.05 ms, a kept, start at 1 Hz,
drive 0.75 and 1.5 Hz, SOM E_L -70 and -80 mV. The paper's figure may well come from the code form; scoring it would
need a new criteria version, and it would be post hoc (no fresh seeds exist for a deterministic model).

Proposed to HN, `dashboard/sources.json` unchanged: 5A left, 5A right `pass` labelled post hoc; 4B middle, 4B bottom
`partial`; 5B top, 5B bottom left, 5B bottom right `fail` (printed T_v; the spiking raster of 5B top not run).
