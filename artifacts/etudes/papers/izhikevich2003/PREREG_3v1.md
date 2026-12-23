# Izhikevich 2003 panel "3 v1(t)": criteria

**DRAFT, NOT OWNER-SIGNED.** Written 2026-12-23, before any voltage trace of the network was
looked at. The network statistics of the P6 and v7 runs (N1 to N4) were known. Exploratory runs
before this file: none.

## What the paper gives

Fig. 3 bottom and its caption (author's `spikes.pdf`, p. 1571): $v_1(t)$, "typical spiking activity
of an excitatory neuron", 0 to 1000 ms, spikes equalized at +30 mV. The text of the same page: mean
firing rates "around 8 Hz", Poisson spike trains. The trace has **no voltage axis**. Read from the
figure (not printed): 10 spikes.

Not stated, so **not scorable**: the subthreshold voltage levels, the noise amplitude of the trace,
the reset value $c$ of cell 1 (it depends on the unrecorded draw $r_1$), the seed.

## Run

The library route of the P6 run (`core/run_izh_core.py`: `build_core_model`, `Model.simulate`),
seeds 2 to 6, T = 10.2 s, dt 0.5 ms, float32, CPU. The stored P6 run kept scores only, no voltage and
no raster, so the run is repeated from the repository. Cell 1 is column 0. Panel window
[0, 1000) ms, nothing discarded (the figure starts at 0). For plotting, spike samples are set to
+30 mV, as the caption says.

## Criteria

| Id | Statement, per seed | Source and choice |
|---|---|---|
| G0 (gate) | mean network rate after 200 ms within 0.29 Hz of the stored P6 value of the seed | margin of P6 Q1; a miss stops the scoring |
| V1 (gate) | cell 1 is excitatory | caption |
| V2 | cell 1 has 4 to 16 spikes in the window | "around 8 Hz", factor two either way, the band of N1 in the signed v7; applying a network mean to one cell is our choice |

Panel verdict on V2: **pass** in 5 of 5 seeds, **partial** in 3 or 4, **fail** in 2 or fewer. A pass
says the spike count of cell 1 fits the text; it says nothing about the voltage shape.

Reported, not scored: ISI CV of cell 1 (the paper says Poisson; N2 already fails for the network),
the count against the figure's 10, the range of the subthreshold $v$.

## Controls that must fail V2 in every seed

- K1: thalamic noise off (std 0). Expected: cell 1 silent.
- K2: inhibitory weights 0. Expected: cell 1 far above 16 spikes.

## Departures and sensitivity (reported only)

| Departure or gap | Check |
|---|---|
| which cell is "v1" (random parameters) | share of the 800 excitatory cells with 4 to 16 spikes in the window, per seed |
| which 1000 ms | cell 1 count in each window [k, k+1) s, k = 0 to 9 |
| library update order (0.5 ms for v and u, noise drawn per half step, float32, our generator) | `net_reference.py` (the paper's `net.m` order, 1 ms, float64), seeds 2 to 6, cell 1 count and the share above |
