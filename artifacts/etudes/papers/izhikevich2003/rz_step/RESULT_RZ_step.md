# Izhikevich 2003, Fig. 2 RZ under a step-plus-pulse input with the drawn times: result

Criteria: `PREREG_RZ_step.md`, **draft, not owner-signed**, so every status here is a proposal.
Receipt: `rz_step_receipt.json` (code `dcd2f15d`, float32, CPU). After the run the runner's clean-tree
guard was rewritten (replication audit) and a repo-root import guard added (also in the float64 check); no
numerical line changed.

**The old test keeps its verdict.** IZH-C8 (one brief pulse from rest, signed v7) is not reproduced; the
post hoc v8 pass stays partial. That input is not the one the figure draws: a sustained step, a small
pulse on it, and the step again. The run here has that shape and the drawn times, **not the drawn pulse
height**.

## Verdicts

| Id | Statement | Verdict |
|---|---|---|
| Z1 | damped subthreshold oscillation after the step | pass, f = 0.4 to 0.7 |
| Z2 | a brief pulse switches rest to repetitive spiking (bistability) | pass, f = 0.6 and 0.7 |
| Z3 | pulse timing matters | pass, in one row only: f = 0.7, g = 1 |
| Z4 | a brief pulse switches spiking back to rest | pass, 56 of 512 cells at both steps |
| figure behaviour (Z1 and Z2) | | **pass, as existence on the declared grid** |

**Pulse height.** The drawn pulse is about half as tall as its step (25 and 51.5 px at 600 ppi). On the grid,
switching needed a pulse at least 1.43 times the step (f = 0.7, g = 1), and no pulse smaller than its step
switched. The criteria do not record the drawn ratio.

**Z3 is marginal.** It rests on one row, which shrinks to 2 of 16 onsets at dt 0.01 and 0.005. With u updated
from the new v, as in the paper's listing, that row is all N at dt 0.1 and 0.05 and no row mixes S and N, so
Z3 would not pass there (Z2 and Z4 behaviour remains).

## First pulse (step $I_0 = f I_H$, pulse $g I_H$, 16 onsets)

| f | $I_0$ | no pulse | g ≤ 0.5 | g = 1 | g ≥ 2 |
|---|---|---|---|---|---|
| 0.1 to 0.5 | 0.026 to 0.131 | quiet | quiet | quiet | spikes, then rest |
| 0.6 | 0.158 | quiet | quiet | quiet | switched, all onsets |
| 0.7 | 0.184 | quiet | quiet | switched at 4 of 16 (dt 0.1), 3 (dt 0.05) | switched, all onsets |
| 0.8 to 0.95 | 0.210 to 0.249 | **spikes** | step alone already fires | same | same |

The bistable window seen here is narrow: two of ten step amplitudes. From f = 0.8 the abrupt step itself
starts the spiking, so those rows say nothing about a pulse. The window's edges were not located.

Classes agree between dt 0.1 and 0.05 in 1279 of 1280 cells with or without a step; second-pulse cells
agree in 508 of 512.

## Second pulse (spiking to rest)

At f = 0.6 and 0.7, positive pulses stop the firing at some of the first five phases of the interval, and
negative pulses at some of the phases from the eighth on. Other phases leave it firing.

## Controls and reported values

- No pulse: quiet at every f that switches.
- No step ($I_0 = 0$): 0 of 128 switch. g ≤ 2 gives no spike, g ≥ 4 gives spikes that stop.
- Sustained subthreshold oscillation: none found. The text says "damped or sustained".
- Spikes in the drawn 98.7 ms window, switched cells at dt 0.1: two in 84, three in 64 (the figure draws
  three), four in 16.
- The caption read literally (step I = 10): 220 spikes, the first 2.3 ms after the step. No subthreshold
  oscillation.

## Unscored checks, run after the verdict

`diag_rz_step.py`, output `diag_rz_step.json`: an own float64 Euler loop. It replaces the integrator only and
shares the runner's schedule and classification code.

- At dt 0.1 it gives the receipt's class in all 1280 first-pulse cells.
- At dt 0.01 two marginal cells turn quiet (f = 0.7, g = 1, onsets 11 and 14), one of them the second-pulse
  anchor at f = 0.7, so switching back was checked there only at f = 0.6. No verdict input is lost.
- No quiet cell keeps oscillating: peak to peak over the last 200 ms is below $10^{-6}$ mV.
- **Detector defect.** `izh_analysis.c8_maxima` gives a crest of two equal samples zero prominence, so it
  drops peaks in float32. At f = 0.7 the receipt's "second maximum" (−61.36 mV) is a later one; float64
  gives −60.99 mV. Inferred from the same cause, not traced peak by peak: the receipt's low maxima counts,
  and its "not damped" at f = 0.2 and 0.3, where float64 finds damped. The detector is left as signed.

## Probes after an outside review (unscored, post hoc)

`review/probe_rz_step.py`, output `review/probe_rz_step.json`: float64, with its own schedule and classes. In the
kernel's update order at dt 0.1 it gives the receipt's class in all 1280 first-pulse cells.

- Drawn ratio (pulse = 0.5 step), f = 0.50 to 0.80 in steps of 0.01: only f = 0.78 switches, at 5 of 16 onsets
  including the drawn one (dt 0.1), at 2 of 16 (dt 0.05) and at none (dt 0.01). The step alone fires from
  f = 0.79. The declared grid (0.7, then 0.8) steps over this sliver.
- Switching back at f = 0.7 from a first pulse that stays switched at fine dt (g = 2, k = 0 or g = 1, k = 12):
  21 of 256 second pulses stop the firing, at dt 0.01 and 0.005. The gap above comes from the anchor choice.

A test at the drawn ratio needs a new criteria version that declares these probes as prior exposure.

## Limits

- The amplitudes are not printed, so this shows that the behaviour exists, not which values the author used,
  and it does not match the drawn trace.
- The passes use pulses larger than the step, unlike the drawn input (above).
