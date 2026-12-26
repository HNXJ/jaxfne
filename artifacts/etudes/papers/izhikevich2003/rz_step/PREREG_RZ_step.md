# Izhikevich 2003, Fig. 2 RZ: step-plus-pulse criteria

**DRAFT, NOT OWNER-SIGNED.** Written 2026-12-24, before any simulation of this protocol. It adds a test
and changes none: IZH-C8 keeps its signed v7 FAIL, and the post hoc v8 pass stays as recorded.

## Why

C8 (v7 and v8) drives the resonator with one brief pulse from rest at I = 0. The paper does not draw that.
Fig. 2 RZ (author's `spikes.pdf`, p. 1570; sha256
`896710f3a25d3f5307a57d4cf13992514c87cd646b2e509ede6285f8724eb21d`) draws I(t) as a sustained step, a
short small pulse on top of it, and the step level again to the end. The voltage trace shows a small
damped oscillation after the step (enlarged in an inset) and repetitive spikes after the pulse. The text
(p. 1571): RZ neurons "have damped or sustained subthreshold oscillations"; "there is a bistability of
resting and repetitive spiking states: The neuron can be switched between the states by an appropriately
timed brief stimuli." `SOURCE_P1.md` records the RZ drive as a "brief pulse", which leaves out the step.

## Not printed

The step amplitude, the pulse amplitude, and every time. The caption says each trace answers a step of
I = 10. That cannot hold for RZ: with a = 0.1 and b = 0.26 the model has no rest state above
I = 0.4225, so no subthreshold oscillation exists at I = 10. The drawn RZ step is as tall as the I = 10
steps of RS, FS and LTS, so the drawn heights are not to scale and give no amplitude.

## How the values are chosen

**Times: read from the drawn I(t)** (pixels of the figure's 600 ppi raster; the 40 ms bar is 140 px).

| Quantity | Value |
|---|---|
| lead-in at I = 0 before the step (baseline 0 assumed) | 18.7 ms |
| step onset to pulse onset, $t_p$ | 111.0 ms |
| pulse width $w$ (also used for the second pulse) | 5.1 ms |

**Amplitudes: units of the model's own Hopf current**, computed from the printed a and b alone. The rest
state loses stability where $0.08v+5-a=0$: $v_H=-61.25$ mV, $I_H=0.2625$.

- Step: $I_0 = f I_H$, $f \in \{0.1, 0.2, \dots, 0.9, 0.95\}$. Above $I_H$ there is no stable rest to be
  bistable with.
- Pulse, added to the step: $\Delta I = g I_H$, $g \in \{0.25, 0.5, 1, 2, 4, 8, 16, 32\}$.

The whole grid is run and reported. No value is added, removed or refined after a run.

**Timing scan.** "Appropriately timed" is scanned, not fitted: pulse onset $= t_p + kT/16$,
$k = 0..15$, where $T$ is the damped period of the rest state at $I_0$ (from its Jacobian).

## Run

`jaxfne.emitters.simulate_eig_izhikevich`, float32, CPU, no noise, W = 0, (a, b, c, d) = (0.1, 0.26, −65, 2),
start at the I = 0 rest state. Everything is run at dt 0.1 ms (the paper's) and again at dt 0.05 ms.
Total length 1200 ms from the start of the lead-in.

Classes of a first-pulse cell, from the spike rows:

- `pre`: any spike before the pulse onset.
- `quiet` (N): no spike at all.
- `switched` (S): no spike before the pulse, at least 3 spikes from the pulse onset, and at least one in
  the last 200 ms.
- `transient` (T): spikes after the pulse that satisfy neither.

**Second pulse (spiking back to rest).** For each $I_0$ with an S cell, take the first S cell in the order
g ascending, then k ascending. Anchor: its first spike at or after first-pulse onset + 500 ms. ISI: the
median interval of its spikes from first-pulse onset + 300 ms. Second pulse onset = anchor +
$k_2$ ISI/16, $k_2 = 0..15$, amplitude $\pm g I_H$ for every g above. Run to 1000 ms past the last
second pulse. The cell is `off` when no spike falls later than 200 ms after the second onset.

## Criteria

Existence is judged on the declared grid. A cell counts only when it has the same class at both steps.

| Id | Statement | Pass |
|---|---|---|
| Z1 | damped subthreshold oscillation after the step | at some $I_0$, with no pulse: no spike, at least 2 maxima after step onset (prominence 0.05 mV, the C8 detector), the second lower than the first |
| Z2 | a brief pulse switches rest to repetitive spiking (bistability) | some (f, g, k) is S and the no-pulse run at that f is quiet |
| Z3 | the timing of the pulse matters | some (f, g) has both S and N among its 16 phases |
| Z4 | a brief pulse switches spiking back to rest | some (f, ±g, $k_2$) is `off` |

**Verdict for the figure's behaviour:** pass when Z1 and Z2 pass. Z3 and Z4 are the rest of the sentence
in the text and are reported each on its own.

Reported only: sustained subthreshold oscillation (no spike, and at least 2 maxima in the last 200 ms of
a no-pulse run); the number of grid cells in each class; spikes within 98.7 ms of the pulse onset (the
drawn window); the literal caption reading, a step of I = 10 with no pulse.

## Controls

| Control | Run | What it shows |
|---|---|---|
| no pulse | each $I_0$ for 1200 ms | the spiking of an S cell is caused by the pulse; required by Z2 |
| no step | every g and k with $I_0 = 0$ ($T$ at 0) | whether the pulse alone switches, so whether the step is needed |
| wrong size | every g in the grid, smallest 0.25 | which pulse sizes fail |
| wrong phase | every k; the N cells beside S cells | Z3 |
| dt halved | the whole protocol at 0.05 ms | the classes do not depend on the step |

## Prior exposure

Seen before this file was written: the figure, including its voltage trace; `DIAGNOSTIC_P3.md` (pulses
from rest at I = 0); the analytic bifurcation values above. The writer also recalls, unverified, that a
later program by the same author holds a current near 0.24 for a bistability example; it was not read and
is not used, and it lies inside the grid. No simulation of a step protocol was run.

## Limits

A pass says the behaviour exists for some amplitudes and times on this grid. It does not say which values
the author used, and it is not a match of the drawn trace.
