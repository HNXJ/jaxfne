# Results

Rules, predictions and amendments: `SPEC.md`. Raw numbers: `data/`. Nothing here is a model of a brain.

## Stage 1: why recall fails with size (2026-12-23, commit `4756bbbb`)

**Decision by the rule fixed before the runs: H1 is supported.** The common 4 Hz rhythm of the large network depends on the learned E→E input a cell gets from its own group. That input is number times weight (halving the bytes also stops the rhythm); the weight per synapse does not grow with depth, so the number is what changes with size. Account R5 is not refuted by its rule, but a direct test added afterwards speaks against it.

No spike was lost, every matched leg is valid, the published depth 4 numbers are reproduced exactly.

### Copies of one trained network (d 12, 331,776 cells)

sd = standard deviation of a group's E rate over 60 windows of 50 ms, mean of four groups, without cues.

| Copy | sd, seed 1 (Hz) | sd, seed 2 (Hz) | Predicted (Hz) |
|---|---|---|---|
| untouched, 11 in-group levels | 4.94 | 4.92 | about 5 |
| 9 levels kept | 3.21 | 3.18 | about 3.9 |
| 7 levels kept | 0.63 | 0.63 | about 1.6 |
| 5 levels kept | 0.17 | 0.18 | about 1.0 |
| 3 levels kept | 0.14 | 0.14 | about 0.7 |
| 5 levels, E rate restored (+15 pA) | 0.13 | 0.12 | as 5 levels |
| 3 levels, E rate restored (+18 pA) | 0.10 | 0.10 | as 3 levels |
| all bytes halved | 0.39 | 0.39 | ≤ 1.5 |
| PV currents spread by ±10 % | 0.48 | 0.51 | lower than untouched, not quiet |
| all PV currents shifted by -0.94 pA | 5.04 | 5.03 | near untouched |
| bytes shuffled inside each block | 6.51 | 6.51 | near untouched |
| A-B level zeroed | 4.63 | 4.58 | none |

The untouched copies peak at 3.67 Hz. The two seeds agree this closely because a network of this size averages out its random differences; they show that the result repeats for this genome, not that it holds for others.

### Separate networks

| Network | sd for seeds 1, 2, 3 (Hz) | B (Hz) | D (Hz) | t |
|---|---|---|---|---|
| G274, d 4 | 0.98, 1.00, 0.78 | 9.9, 9.6, 6.6 | 1.3, 1.6, 1.7 | 27.9, 12.3, 6.6 |
| d 4, two inputs per level (`k0` 2) | 2.75, 2.58, 2.52 | 16.0, 17.3, 15.0 | 5.7, 1.8, 4.7 | 8.6, 14.7, 6.2 |
| d 4, three inputs per level (`k0` 3) | 5.76, 5.12, 5.83 | 27.5, 29.9, 24.5 | 12.2, 1.0, 8.1 | 11.0, 24.7, 6.0 |
| G274, d 8 | 1.23, 2.21, 2.07 | 5.9, 6.2, 5.7 | 0.2, 0.2, 0.5 | 11.5, 7.7, 7.3 |
| K2: d 12, only 3 in-group levels learn | 0.24, 0.25, 0.24 | 4.6, 4.6, 4.8 | 1.2, 1.1, 1.2 | 18.5, 16.2, 18.0 |
| G274, d 12, no learning | 0.89, 0.89, 0.89 | 0.0, 0.0, 0.0 | 0.1, 0.1, 0.1 | -0.1, -0.2, -0.1 |

K2 has 331,776 cells, is quiet, and passes the recall limits of the contest score in all three seeds. Its first learned level (8) is tied to d 12, so it is not a genome for all sizes.

### Accounts

| Account | Result | Verdict |
|---|---|---|
| H1: number of learned in-group inputs | sd 4.9 → 0.14 Hz with 3 levels, also at the old rate; peak at 3.67 Hz; K1 rises to 5.1-5.8 Hz at 1,296 cells | supported |
| R1: weights run away with depth | mean in-group byte is lower at d 12 than at d 4 | refuted |
| R2: size or delay alone | K2: 0.24 Hz | refuted |
| R3: the common 20 Hz clock is sufficient | 3 levels kept: quiet with the clock intact | refuted as sufficient |
| R4: slow static runaway | share of power below 1 Hz: 0.0005; 3-6 Hz: 0.42 | refuted |
| R5: a few strong synapses | shuffling changes the sd by +32 %; the limit was 30 % | not refuted by the rule. The test is weak: shuffling keeps the strong synapses and moves only their places |
| R6: the cue sequence itself | without learning: 0.89 Hz | refuted |

### Phase test (d 14, 1,327,104 cells, seed 1)

| Test of the same trained state | B (Hz) | D (Hz) | t |
|---|---|---|---|
| rest of 20 units (contest) | 9.4 | -3.3 | 5.7 |
| rest of 22 units | 12.9 | 9.3 | 7.3 |
| rest of 24 units | 14.7 | 10.6 | 10.4 |

D in the eight trials of the contest order, from the same state (Hz):

| C cue | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| given | -7.6 | -5.0 | -3.5 | -2.9 | -2.4 | -2.1 | -1.7 | -1.6 |
| left out | -7.8 | -4.0 | -0.9 | 0.1 | 0.3 | 0.3 | 0.4 | 0.3 |

- D, the group that was never paired, moves by 14 Hz when the test starts 200 ms later. Section 14 gives this no verdict; a rhythm is an interpretation.
- The large negative answers at the start occur without the C cue as well, so they are not an answer to C. About -2 Hz of the settled answer goes with C, in this order and at this phase only.
- Cues repeat every 300 ms (3.33 Hz) and the free rhythm peaks at 3.33 Hz. The answers settle to a nearly constant value from trial to trial, so the eight trials are not independent and t is inflated.
- With random gaps and sham cues: B minus sham -1.0 Hz (95 % interval -6.3 to 4.2, 20 trials), D minus sham 1.2 Hz (-0.7 to 3.1, 110 trials). Recall is not detectable in this network, and the pre-registered verdict on D is **undetermined**.
- Therefore the 3 of 3 passes of G274 at d 14 in the contest records are not evidence of learning at that size.

### Added controls (d 12, commit `a69f0939`, declared in SPEC.md section 15 after stage 1)

| Frozen copy | sd, seeds 1 and 2 (Hz) | sd of the PV rate in 5 ms bins (Hz) |
|---|---|---|
| untouched | 4.94, 4.92 | 15.0, 15.1 |
| PV cells out of step, equal currents | 5.08, 5.04 | 0.6, 0.5 |
| every byte at the mean of its block | 7.24, 7.03 | 15.0, 15.1 |

- The rhythm does not need PV cells in step. The spread of the PV currents therefore acts through something else, most likely the unequal PV rates and with them unequal inhibition of the E cells; that was not tested.
- Without any strong synapse the rhythm grows. A few strong synapses are not its cause (R5).

### What was not predicted

- Seven levels are already quiet; the linear theory put the sd at 1.6 Hz.
- The spread of the PV currents removes almost all of the rhythm. The linear gain falls only from 1.13 to 0.93, so linear theory does not explain the size of the effect.
- The spread does two things at once: PV cells get out of step, and they get unequal rates. A reviewer separated the two on smaller, more strongly coupled networks (frozen, on the CPU): PV cells put out of step at equal currents left the rhythm unchanged (d 4 with `k0` 3: 5.68 → 5.78 Hz; d 6 with `k0` 2: 5.38 → 5.34 Hz), the spread lowered it (2.93 and 1.93 Hz). So unequal PV rates, not lost synchrony, seem to do it. "Added controls" shows the same for G274 at d 12.
- `k0` 2 (gain 1.31) gives 2.5-2.8 Hz at d 4, while G274 at d 12 (gain 1.13) gives 4.9 Hz: the gain alone does not set the sd.

### Limits

One genome, one benchmark, seeds that also shaped the diagnosis. The copies are frozen: that a spread copy is quiet does not show that a network with spread currents learns. The phase test has one seed.

## Check of the strict score on G274 (2026-12-23, commit `a69f0939`)

Limit 4 was set on other cue schedules of the same genome (SPEC.md, section 15). Three seeds per depth.

| d | cells | strict passes | B (Hz) | d' | sd (Hz) | contest passes |
|---|---|---|---|---|---|---|
| 4 | 1,296 | 3 of 3 | 6.8, 9.0, 5.6 | 2.48, 2.80, 1.64 | 1.0, 1.0, 0.8 | 3 of 3 |
| 8 | 20,736 | 0 of 3 | 4.0, 4.8, 2.3 | 0.74, 0.36, 0.31 | 1.2, 2.2, 2.1 | 3 of 3 |
| 10 | 82,944 | 0 of 3 | 6.5, 4.8, 7.1 | 0.35, 0.65, 0.77 | 3.9, 3.9, 3.9 | 1 of 3 |
| 12 | 331,776 | 0 of 3 | -0.4, 2.6, 2.1 | -0.19, 0.03, 0.14 | 4.9, 4.9, 4.9 | 0 of 3 |

The check is passed: 3 of 3 at d 4, none at d 10 and d 12. At d 8, which carried no condition, the contest score passes all three networks and the strict score none: with random gaps the recall of G274 is already unreliable at 20,736 cells.
