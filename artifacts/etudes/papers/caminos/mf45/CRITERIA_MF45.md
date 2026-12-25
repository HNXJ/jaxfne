# CAMINOS mean-field criteria for PLoS CB Figs. 4B, 5A, 5B

**DRAFT, NOT OWNER-SIGNED.** Source: PMC13286281 (Results text and captions of Figs. 4 and 5) and the authors'
notebook (Zenodo 10.5281/zenodo.20391405), which covers Fig. 1D only: it has no transient and no reduced model.
Runner: `run_mf45.py`. Deterministic ODEs, so there are no seeds. A criterion changed after a result needs a new
version of this file.

## 1. Fig. 5A left and right: POST HOC

Written after the data exist and after they were read (`RESULT_MEANFIELD.md`; receipts `fig5a_sweep_8516c721.json`
and `fig5a_sweep_tvcode_8a6ccfc4.json`). The result can only be proposed as post hoc.

Left is PV->SOM, right is SOM->SOM (Fig. 5 caption). Grid 0-3 nS in 0.1 nS steps, both T_v forms. The paper prints
no number for either end point; the "about 0.7 nS" and "about 1.7 nS" of `RESULT_MEANFIELD.md` are figure readings
and are not criteria.

| Id | Paper claim (text) | Criterion |
|---|---|---|
| A1 | amplitude reduces progressively | E amplitude never rises by more than 1 % of its 0 nS value between neighbouring oscillating points |
| A2 | a transition to a non-oscillatory stable regime | a first stable point exists in the grid and every higher point is stable |
| A3 | PV->SOM ends oscillation at lower strength than SOM->SOM | first stable g (PV->SOM) < first stable g (SOM->SOM) |

Must-fail check (existing data): A1 applied to the Fig. 4A ratio sweep (amplitude rises with ratio) fails.

## 2. Fig. 4B: transient increase of E-to-E coupling (not run before this file)

Printed: SOM/PV = 1 (middle) and 4 (bottom), N_PV + N_SOM = 1500; ratio 4 becomes seizure-like, ratio 1 stays
stable. **Unstated** (text, caption, notebook): size, shape, duration and onset of the increase, and any number for
"seizure-like". The paper's transient therefore cannot be reproduced; only the ordering of the two ratios is tested.

Our choices: square pulse, Q_EE multiplied by (1 + A); onset t0 = 2.0 s from `DEFAULT_START`, w = 0; duration
D = 200 ms; 4 s simulated after the pulse; runaway = E rate above 50 Hz at any time from onset to the end;
A* = smallest A in 0.1, 0.2, ..., 4.0 with runaway. Printed T_v, dt 0.1 ms. Persistence (mean E over the last 1 s
above 50 Hz) is reported, not scored.

| Id | Panel | Criterion |
|---|---|---|
| B1 | 4B bottom | A*(ratio 4) exists |
| B2 | 4B middle | ratio 1 has no runaway at A = A*(ratio 4); fails if B1 fails |

Must fail to produce runaway: A = 0 and A = -0.5, both ratios. Harness check: at A = 0 the pulse integrator equals
`simulate_meanfield` (largest absolute difference below 1e-9 Hz).

Sensitivity (never changes the score): D 100, 500, 1000 ms; onset + 7, 14, 21 ms; threshold 30, 100 Hz; code T_v;
dt 0.05 ms. A ratio-ordering claim "depends on" a choice when B1 or B2 flips under it.

A passing panel is proposed no higher than `partial`, because the transient is ours.

## 3. Fig. 5B: reduced system (not run before this file)

Printed: no synaptic delay, no adaptation, SOM E_L = -75 mV, external input to E only at 1 Hz, gamma around 35 Hz,
PV leads SOM; adding PV->SOM or SOM->SOM lowers the amplitude until a non-oscillatory stable regime.
**Unstated:** how "synaptic timescales" are removed inside the transfer function, the sweep range, any end-point
value, initial state, oscillation definition. No end-point value is printed, so none is scored, and the paper does
not say which coupling ends first in the reduced system.

Our choices: a = b = 0 and w = 0; tau_d = 0; the fitted transfer function and its tau_E, tau_I unchanged; printed
T_v; Euler dt 0.1 ms; start `DEFAULT_START`; 8 s runs; oscillating = E peak-to-peak in the last quarter above
1 mHz and at least 0.9 of the third quarter's; frequency and amplitude from the last 4 s; sweep 0-5 nS in 0.1 nS.

| Id | Panel | Criterion |
|---|---|---|
| T1 | 5B top | oscillating |
| T2 | 5B top | frequency within 35 Hz +- 15 % (29.75-40.25 Hz) |
| T3 | 5B top | PV leads SOM: the cross-correlation lag of SOM behind PV is positive and below half a period |
| L1, R1 | 5B bottom left, right | oscillating at 0 nS |
| L2, R2 | 5B bottom left, right | as A1 |
| L3, R3 | 5B bottom left, right | as A2 |

Must fail T1: drive 0 Hz. The top panel's spiking raster is not run, so 5B top is proposed no higher than `partial`.

Sensitivity (never changes the score), top and both sweeps' end points: code T_v; tau_d 2 ms; dt 0.05 ms; a kept
(b = 0); start at (1, 1, 1) Hz; drive 0.75 and 1.5 Hz; SOM E_L -70 and -80 mV (the last two pairs vary printed
values, to show how much the claims lean on them).

## Exploratory runs before this file

None for 4B or 5B. For 5A, only reading the two stored receipts.
