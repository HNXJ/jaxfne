# Izhikevich 2003 panel "3 v1(t)": result

Script, receipt and log paths are relative to the paper folder (`../`). The receipt's reference arm is
reproduced by `run/gate_ref_3v1.py`; the scoring script no longer imports the reference.

Criteria: `PREREG_3v1.md` (**draft, not owner-signed**, committed at 95cffea7 before any voltage
trace was looked at). Script `run/score_3v1.py`, receipt `panel_3v1/scores/3v1_score.json` (code f7428b80,
jax 0.10.2, CPU). The voltage traces of cell 1 are not committed (`.npz` is ignored by the
repository); the script writes them again, and the receipt holds every spike time of the window.

Earlier runs of the script, before it was committed, did not finish; their logs are
`run/receipts/3v1_run{1,2,3}.log` (run 1 stopped at a 900 s cap, run 2 crashed in K2 on the weight
range (0, 0), run 3 has the seed lines only). The K2 range was changed to (0, 1e-9) after run 2. The
V1 assertion was added to the script before it was committed; when, relative to these runs, is not
recorded. The receipt comes from a later run of the committed script; the five cell-1 counts are the same in all
four.

## Criterion outcome: V2 pass in 5 of 5 seeds; proposed panel status `partial`

A pass says the spike count of cell 1 fits "around 8 Hz". It says nothing about the voltage shape:
the figure has no voltage axis.

| Seed | G0: rate, stored P6 (Hz) | V2: cell 1 spikes in 0-1 s (4 to 16) | ISI CV | non-spike v (mV) | share of E cells in band | reference arm: cell 1, share |
|---|---|---|---|---|---|---|
| 2 | 8.5648, 8.5648 | 9 pass | 0.51 | -87.3 to 27.1 | 0.976 | 7, 0.999 |
| 3 | 8.7807, 8.7807 | 7 pass | 0.49 | -87.8 to 29.1 | 0.966 | 7, 0.999 |
| 4 | 8.7952, 8.7952 | 8 pass | 0.09 | -89.0 to 25.0 | 0.970 | 12, 0.996 |
| 5 | 8.6617, 8.6617 | 8 pass | 0.32 | -86.9 to 25.2 | 0.975 | 9, 0.999 |
| 6 | 8.7072, 8.7072 | 10 pass | 0.50 | -86.0 to 24.0 | 0.969 | 6, 1.000 |

Gates: G0 pass in every seed (equal to the stored value at four decimals); V1 pass (cell 1 is
excitatory). The non-spike range includes the spike upstroke, so its upper end is not a threshold.

Controls behaved as required: K1 (no thalamic noise) gives 0 spikes in every seed; K2 (inhibitory
weights below 1e-9, because the builder refuses a zero range) gives 149 to 160 spikes. Both fail V2.

Reported, not scored: the figure's trace shows 10 spikes (read from the image); ours 7 to 10. The
paper says the trains are Poisson; the ISI CV of cell 1 (0.09 to 0.51, from 6 to 9 intervals) is
below 1, in line with the failed network criterion N2.

## Sensitivity: which claims depend on the choices

| Departure or gap | Result | Does the pass depend on it |
|---|---|---|
| which cell is "v1" | 0.966 to 0.976 of the 800 E cells are in band | no, for a typical cell; 2.4 to 3.4 % of cells would not pass |
| which 1000 ms | all 50 windows (10 per seed) of cell 1 are in band, 5 to 11 spikes | no |
| update order, dt and precision (`net.m` order, 1 ms, float64) | 6 to 12 spikes, pass in 5 of 5; share 0.996 to 1.000 | no |
| band width (factor two is ours) | derived from the counts: any band containing 7 to 10 gives the same verdict | no |

The voltage levels, the trace's noise amplitude, $r_1$ (hence $c$ of cell 1) and the seed are not
stated: the voltage shape of the panel is **not scorable**.

## Proposed status (HN decides; `dashboard/sources.json` unchanged)

`3 v1(t)`: `partial`, evidence this file, note "spike count of cell 1 only (V2, 5 of 5 seeds);
voltage shape not scorable; criteria unsigned". With the current inventory the Izhikevich score would
go from 58 to 62.

The criteria give `pass` on V2. We propose less because the panel shows a trace, its shape is not
scored, and the count is nearly implied by the network rate already scored (96.6 to 97.6 % of E cells
are in the band, so almost any choice of "cell 1" passes). `pass` (score 65) needs HN's word that a
count alone passes a trace panel.

The `LEDGER.md` row is not written: it waits for signed criteria.
