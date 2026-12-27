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

## Stage 2: screen of the candidates (2026-12-23, commit `cbb05654`)

**No genome is eligible. By the rule of SPEC.md section 5, stage 3 is not run and no held-out seed is used.** V came closest: it needed 3 of 3 strict passes at d 10 and has 2; seed 2 missed d' ≥ 1.0 with 0.986.

Seeds 1, 2, 3 in this order; N on two seeds.

| Genome | d | strict | contest | B (Hz) | D (Hz) | d' | sd (Hz) |
|---|---|---|---|---|---|---|---|
| V | 4 | 2 of 3 | 3 of 3 | 3.2, 3.7, 2.9 | 1.3, 0.1, 0.3 | 1.135, 1.513, 1.351 | 0.84, 0.97, 0.85 |
| W | 4 | 1 of 3 | 2 of 3 | 4.0, 4.0, 2.9 | 1.6, 0.4, 0.6 | 0.997, 1.312, 0.955 | 0.75, 0.93, 0.73 |
| C | 4 | 0 of 3 | 1 of 3 | 2.4, 2.9, 2.3 | 0.9, 1.3, 0.6 | 1.00, 0.76, 0.83 | 0.93, 0.92, 0.90 |
| J | 4 | 0 of 3 | 1 of 3 | 1.5, 3.0, 1.5 | 0.5, 0.7, 0.9 | 0.66, 1.07, 0.27 | 1.07, 1.01, 0.99 |
| T | 4 | 0 of 3 | 0 of 3 | 1.6, 0.6, 1.5 | -0.3, 0.6, -0.7 | 1.11, 0.01, 1.02 | 0.82, 0.78, 0.87 |
| L | 4 | 0 of 3 | 0 of 3 | 1.6, 0.6, 1.6 | 1.1, 1.1, 0.6 | 0.41, -0.38, 0.61 | 0.86, 0.84, 0.85 |
| Llow | 4 | 0 of 3 | 0 of 3 | 1.0, 1.2, 1.7 | 0.7, 0.7, 1.1 | 0.17, 0.27, 0.45 | 0.85, 0.89, 0.81 |
| N | 4 | 0 of 2 | 0 of 2 | -0.8, -2.0 | -2.2, -0.6 | 0.70, -0.58 | 1.03, 1.01 |
| V | 10 | 2 of 3 | 3 of 3 | 3.0, 2.3, 2.1 | 1.0, 0.7, 0.5 | 1.534, 0.986, 1.177 | 0.31, 0.31, 0.30 |
| C | 10 | 0 of 3 | 3 of 3 | 3.7, 3.5, 3.1 | 1.3, 1.5, 1.1 | 2.04, 1.78, 1.73 | 0.20, 0.18, 0.17 |
| C | 12 | 1 of 3 | 3 of 3 | 3.4, 3.9, 3.7 | 0.9, 2.7, 1.1 | 0.95, 0.63, 1.28 | 0.14, 0.13, 0.13 |
| G274, for comparison, cue schedule 5000 | 10 | 0 of 3 | 1 of 3 | 6.5, 4.8, 7.1 | 3.9, -0.2, 1.6 | 0.35, 0.65, 0.77 | 3.90, 3.86, 3.88 |
| G274, for comparison | 12 | 0 of 3 | 0 of 3 | -0.4, 2.6, 2.1 | 1.5, 2.3, 0.5 | -0.19, 0.03, 0.14 | 4.94, 4.92, 4.85 |

What the runs show:

- **The rhythm that runs without cues can be removed.** C has an sd of 0.13-0.14 Hz at d 12 and passes the contest score there in 3 of 3; G274 has 4.9 Hz and passes in 0 of 3. V has 0.31 Hz at d 10 against 3.9 Hz. The pre-registered prediction that C bursts at d 12 is wrong. The free sd does not measure how well an answer dies away, see below.
- **The spread of the PV currents weakens learning in the small network.** J is G274 with this spread and nothing else changed; its strict B at d 4 is 1.5-3.0 Hz against 5.2-8.5 Hz with the same cue schedule, and its learned A-B byte is 2.9-3.1 against 4.7-5.9. A reviewer crossed weights and networks (frozen, CPU): most of the loss comes from the weaker weights, a smaller part from a weaker answer to the same weights. C, T, L and Llow have the spread too and fail at d 4, but they differ from G274 in other ways as well.
- **Why they fail.** At d 4 the genomes with the spread have too small a B: 14 of their 15 networks miss sd ≤ B/3 and 12 miss the recall limit. At d 10 and 12 no network of V or C misses the sd limit; there specificity and d' fail. C at d 10 fails by specificity alone (D/B 0.35, 0.43, 0.37; the limit is 0.33).
- V and W differ by less than the measurement error of d', which is 0.24 to 0.43 for one network with 20 cues (bootstrap, reviewer). V at d 10 missed the limit with 0.986. W at d 4 had 0.997 and 0.955; its first network also missed specificity. The rule was kept; it does not show that V is better than W.

Exploratory, not pre-registered:

- **In C a cue leaves an echo that later answers pick up.** Sham answers have an sd of 1.1-1.9 Hz at d 12, against about 0.2 Hz expected from the fluctuation without cues. Linear models of the earlier cues, fitted by two reviewers and tested on left-out data, explain about 60 to 80 % of the variance of B and D at d 12. The effect of an earlier cue swings with a period of 200 to 250 ms and is larger at d 12 than at d 10. It looks like the rhythm of G274 in a damped form, set off by cues; that it is the same resonance was not tested.
- In V at d 10 earlier cues explain only about 20 to 45 % of that variance. What limits V is not settled.

### Limits

Three development seeds per genome and depth. Six candidates and one fallback of one grammar were tried; the null does not exclude others. The limit d' ≥ 1.0 was set on G274, whose noise is spontaneous, not on a quiet network with echoes of cues.

## Test of H2: three in-group levels that learn (2026-12-24, commit `d237bb9a`)

**H2 is supported on development seeds by the rule of SPEC.md section 16.** With "first learned level = d - 4" and full weight, all six networks pass the strict score and the contest score. G274 passes the strict score in 0 of 3 at each of these depths.

| d | cells | strict | B (Hz) | D (Hz) | D/B (limit 0.333) | d' (limit 1.0) | sd (Hz) |
|---|---|---|---|---|---|---|---|
| 10 | 82,944 | 3 of 3 | 4.0, 3.7, 3.5 | 1.2, 1.0, 0.8 | 0.299, 0.282, 0.238 | 1.96, 1.54, 1.97 | 0.28, 0.25, 0.25 |
| 12 | 331,776 | 3 of 3 | 3.6, 3.5, 3.1 | 1.2, 1.0, 0.7 | 0.330, 0.299, 0.225 | 1.85, 1.44, 1.94 | 0.24, 0.25, 0.24 |

- **These are about three independent observations, not six.** d 10 and d 12 used the same three cue schedules, and their single answers correlate at 0.92 to 0.99.
- Predicted for d 12: B 3.5 to 5 Hz and d' 1.5 to 3. Seed 3 missed B (3.13 Hz), seed 2 missed d' (1.44).
- **The rule is not reliable at d 4,** where it gives G274 itself. Seeds 1 to 3 pass on a new cue schedule, but of six other seeds only 2 pass (reviewer, CPU). With 100 cues 3 of these 6 meet the limits for B, D/B and d'. Seeds 1 to 3 are unusually good.
- **Three in-group levels are not shown to be needed.** With the A-B link alone, seeds 1 to 3 pass at d 4, and at d 6 with the delays of d 12 two of two (reviewer, CPU). What the data support: few learned in-group inputs do no harm, many do.
- **Size adds nothing here.** One network of 5,184 cells with the delays of d 12 gives nearly the same answers cue by cue (r 0.84 to 0.93, reviewer, CPU).

**How safe the passes are** (bootstrap over the 20 answers of each kind, exploratory). The error of D/B for one network is 0.04 to 0.06, and the group that was never paired answers with 0.23 to 0.33 of B. New cues would let a network of d 10 or 12 pass with a probability of 0.53 to 0.95, 0.78 on average. Seed 1 at d 12 (D/B 0.330) is a coin toss. The recall itself is not in doubt: the lower bound of the gain is 1.7 to 2.2 Hz in all six.

**Consequence for a confirmation.** If the true pass rates are like these, the rule of SPEC.md section 7 (30 networks, at most two failures, none at d 14) would be met with a probability of about 0.03 with 20 cues. With 80 cues the large sizes alone would give between 0.2 and 0.9, depending on the true D/B, which these runs do not fix; d 4 fails too often for any number of cues. **No confirmation is run**, because a pass at d 14 would add little to what 5,184 cells already show.

**What this does not show.** The genome is not one genome for all sizes yet: the present grammar counts levels from the bottom, so each depth needs its own number. The circuit is not nested either, because the lower levels carry no learned synapse and a new level changes which synapses learn. d 14 was not run. Seeds 1 to 3 also shaped the hypothesis. K2 has five learned synapses per E cell at every depth, so it does not lead to 10⁹ plastic synapses: at d 16 it has 24 million.

## Balanced learning and two controls (2026-12-24, commit `8202d601`)

Rules: SPEC.md section 17. No spike was lost.

| Test | Verdict by the fixed rule |
|---|---|
| 1. The A-B link alone learns, d 12 | **undetermined**, 2 of 3 strict passes |
| 2. No loop (F9), d 12 and d 14 | **passed**, 3 of 3 at both depths |
| 3. Local E→PV→E inhibition added to frozen copies, d 12 | **undetermined** |

### Tests 1 and 2

| Genome | d | cells | rule of test 2 | strict | B before (Hz) | B (Hz) | D/B (limit 0.333) | d' (limit 1.0) | sd (Hz) |
|---|---|---|---|---|---|---|---|---|---|
| LinkOnly_d12 | 12 | 331,776 | not its rule | 2 of 3 | 0.11, 0.32, 0.16 | 3.35, 3.15, 3.29 | 0.369, 0.288, 0.115 | 1.55, 1.48, 2.32 | 0.57, 0.58, 0.58 |
| F9 | 12 | 331,776 | 3 of 3 | 2 of 3 | 0.35, 0.63, 0.42 | 4.20, 3.95, 3.63 | 0.275, 0.181, 0.343 | 2.33, 2.61, 2.33 | 0.39, 0.38, 0.38 |
| F9 | 14 | 1,327,104 | 3 of 3 | 3 of 3 | 0.44, 0.11, 0.59 | 3.81, 3.65, 3.76 | 0.117, 0.179, 0.166 | 2.52, 2.15, 2.13 | 0.44, 0.44, 0.44 |

- **Test 1.** Seed 1 misses specificity alone. Recall is not in doubt, specificity is: with new cues seed 1 would pass with a probability of 0.3, seed 2 with 0.7 (bootstrap). Neither "one learned link is enough" nor "in-group levels are needed" may be concluded. The prediction (3 of 3) was missed.
- **Test 2.** F9 learns on every level and recalls in networks of 331,776 and 1,327,104 cells (42 million synapses) with an sd of 0.4 Hz.
- **F9 is quiet because it has no loop, not because it is balanced.** Learned synapses run from S to R, and R sends nothing. Nothing cancels the learned input. It grows with depth: from d 12 to d 14 the inputs per R cell rise by 15 %, the mean learned byte by 15 % (3.96 to 4.6), so the learned conductance by about a third. "Weight per synapse does not grow with depth" (stage 1, G274) does not hold for F9.
- The price: a cue recalls one step. Chains (A→B→C) are impossible, because R has no output.
- The rule of test 2 is loose. K2 and C at d 12 would meet it too, so the test does not show that the missing loop is the reason; that rests on the wiring. The two depths used different cue schedules, so a difference between them is not an effect of size.
- F9 is not reliable at d 4 (1 of 6 strict passes on other seeds, before these tests). Of the predictions, "no peak of 3-6 Hz" holds in substance only: there is a peak at 5.7 Hz with under 1 % of the power (3-6 Hz together: 2 to 3 %).
- A reviewer who had seen seeds 21 and 22 at d 14 forecast seed 23 before it was finished: B 3.7 ± 0.3 Hz, D/B 0.17, sd 0.44 Hz. Result: 3.76 Hz, 0.166, 0.44 Hz.

### Test 3

Seed 1, seed 2. The PV rate without cues is matched within 0.3 %.

| E→PV (nS) | sd (Hz) | B (Hz) | D/B | d' | E rate (Hz) | PV current (pA) |
|---|---|---|---|---|---|---|
| 0.001 | 4.75, 4.77 | 4.82, 2.46 | -0.25, 0.99 | 0.75, 0.00 | 4.99, 5.01 | 0 |
| 0.1 | 0.22, 0.18 | 2.36, 2.01 | -0.03, 0.40 | 1.39, 0.66 | 6.26, 6.26 | -3.3, -3.3 |
| 0.3 | 0.06, 0.07 | 1.70, 1.77 | 0.31, 0.38 | 3.56, 2.43 | 6.24, 6.24 | -11.3, -11.3 |
| 0.6 | 0.06, 0.05 | 1.23, 1.23 | 0.34, 0.38 | 4.68, 3.81 | 6.09, 6.09 | -23.2, -23.3 |

- Not supported: no weight meets all limits in both seeds. At 0.1 nS seed 2 fails |D| ≤ B/3. Not refuted: at 0.1 nS B stays above 2 Hz in both seeds, in seed 2 by 0.007 Hz with a standard error of 0.44 Hz.
- **The bursts vanish at every weight, and recall falls as the inhibition grows.** The second part contradicts the linear model of section 17, by which local inhibition leaves the link alone. At 0.3 and 0.6 nS the loss is far outside the error (B 1.70 ± 0.08 and 1.77 ± 0.11; 1.23 ± 0.04 twice).
- At 0.3 and 0.6 nS the answers vary much less from cue to cue: d' rises to 2.4-4.7.
- At 0.1 nS the network is quiet without cues (sd 0.2 Hz) but its sham answers have an sd of 1.3-1.7 Hz. The sd without cues does not measure how well an answer dies away.
- The arms differ in more than inhibition: the E rate rises from 5.0 to 6.1-6.3 Hz, and in the 50 ms before a cue the PV rate is 3 to 4 % too low at 0.3 and 0.6 nS.
- These copies learned without the inhibition. Whether a network learns with it is open.

**Why it calms and why recall falls** (reviewers, exploratory).

- In a small bursting network (K1_3 with the E→PV synapse, d 4, 1,296 cells, CPU, seeds 1 and 2) the inhibition has to follow the E cells. Live it gives an sd of 0.8-1.6 Hz. The same conductance of the PV cells replayed from another time gives 4.9-6.0 Hz, a constant one 4.3-5.2 Hz. This control was not run at d 12.
- The model had been misread: local inhibition also lowers a module's answer to the link (SPEC.md section 18). Measured B/A at d 12 is 0.10 for the link alone, 0.05 at 0.3 nS and 0.04 at 0.6 nS.
- D/B near 0.3 starts from the learned bytes: the C-D link, never paired, ends at about 0.17 of the A-B link (0.12 in F9). Inhibition that is equal in both halves cannot change that ratio in the linear model.

## Test 4: learning with local inhibition present (2026-12-25, commit `9bb3b0ff`)

**Refuted in this form by the rule of SPEC.md section 18: H passes in 0 of 3 networks at d 12.** The route of a fixed inhibition ends, d 14 was not run. The control is valid: H0 bursts in both networks, and the PV rates before learning differ by 1.3 % at most. No spike was lost.

| Genome | d | seeds | passes | sd (Hz, limit 1) | B before (Hz) | B (Hz, limit 2) | gain at least (Hz) | d' (limit 1) | D/B | contest |
|---|---|---|---|---|---|---|---|---|---|---|
| H | 12 | 21, 22, 23 | 0 of 3 | 0.09, 0.10, 0.09 | 0.54, 0.31, 0.77 | 3.79, 3.28, 3.22 | 1.12, 1.57, -0.51 | 0.93, 0.93, 0.41 | 0.37, 0.23, 0.62 | 3 of 3 |
| H0 | 12 | 21, 22 | 0 of 2 | 6.34, 6.31 | 1.30, 1.27 | 6.04, 3.36 | -2.33, -6.31 | 0.26, -0.03 | 0.44, 1.09 | 1 of 2 |
| H | 4 | 21 | 1 of 1 | 0.64 | 0.94 | 4.10 | 2.58 | 1.51 | 0.24 | 1 of 1 |

- **The circuit learns on every level and does not burst.** The sd falls from 6.3 Hz in H0 to 0.1 Hz, and all three networks recall with 3.2 to 3.8 Hz. As predicted.
- **The answers vary too much from cue to cue.** d' misses its limit in all three, twice by little (0.93). In seed 23 the gain is not above noise either. Section 18 gave 3 of 3 a probability of 0.6 and did not name this failure.
- The variation is there without a cue of its own. Sham answers have an sd of 1.1-3.8 Hz after learning. Before learning it is 2.2-3.6 Hz in the groups that are cued (A, C) and 0.7-1.0 Hz in the others. The link alone and F9 have 0.3-1.2 Hz throughout. So the activity after a cue seems to disturb the next answers; the sd without cues does not show it.
- The single d 4 network was a test of the code and is no evidence about size.
- This refutes one inhibition (0.3 nS, 9 nS, one PV type) at one weight limit, not balance in general.

**Why the answers vary** (reviewers, exploratory; the cue times were rebuilt from the schedule).

- **Earlier cues disturb later answers.** At d 12 they predict 65 % of the variance of A and C and 54 % of that of B and D on left-out blocks; for the link alone and F9 it is 2 to 3 % in B and D.
- **A cued group is silent, then comes back together.** Without a new cue its answer is 0.0 Hz 150-250 ms after its last cue and about 8 Hz after 340-360 ms. After learning B does the same, because it has answered.
- **Adaptation is the likely origin.** In networks of 2,592 cells (one or two seeds), taking away the adaptation gained during the cue removes a quarter to a half of the ring, and adding it without a cue makes the group ring. PV cells set in step by the cue sharpen it. This was not tried at d 12.
- **The 50 ms window is not the cause.** Windows as long as the PV period (45 ms) give the same variation.
- The first cue of its kind in a block is answered with d' 2.97 (pooled). This was picked after seeing the data; it gives a question for a new test, not a pass.

## Test 5: the same network with long and short gaps (2026-12-25, commit `cf727992`)

**By the rule of SPEC.md section 19: recall with long gaps is supported, the cause of the failure of test 4 stays open.** All three H networks pass with gaps of 1.5 s, but they pass with gaps of 100-300 ms too, so the failure was not reproduced. Test 4 stays refuted. No spike was lost.

| Network (d 12) | seed | gaps | limits of section 18 | B (Hz) | D (Hz) | D/B | d' (limit 1) | sd (Hz, limit 1) |
|---|---|---|---|---|---|---|---|---|
| H | 1 | 1.5 s | pass | 3.14 | 1.20 | 0.38 | 11.70 | 0.09 |
| H | 1 | 100-300 ms | pass | 3.26 | 0.82 | 0.25 | 1.73 | 0.09 |
| H | 2 | 1.5 s | pass | 3.18 | 1.23 | 0.39 | 9.60 | 0.08 |
| H | 2 | 100-300 ms | pass | 3.35 | 1.20 | 0.36 | 1.44 | 0.08 |
| H | 3 | 1.5 s | pass | 3.37 | 1.17 | 0.35 | 13.44 | 0.08 |
| H | 3 | 100-300 ms | pass | 3.18 | 1.04 | 0.33 | 1.44 | 0.08 |
| unpaired | 1 | 1.5 s | fail | 4.13 | 2.55 | 0.62 | 0.17 | 6.02 |
| unpaired | 1 | 100-300 ms | fail | 0.95 | -1.58 | -1.67 | 0.41 | 6.02 |
| unpaired | 2 | 1.5 s | fail | 6.04 | 0.59 | 0.10 | 0.53 | 6.42 |
| unpaired | 2 | 100-300 ms | fail | 3.75 | 1.81 | 0.48 | 0.26 | 6.42 |

- **From a settled state the recall is almost the same every time.** d' is 10 to 13, far above the prediction (1.5 to 3.5): the sd per cue of B and D together is 0.16-0.20 Hz. Answers without a cue vary as much, so this is the noise of the resting network. It should fall with the number of cells (not tested), so d' should not be compared between depths, and at d 12 with long gaps almost every quiet network meets d' ≥ 1. There B, the sd and the reported D/B say more.
- **Specificity fails the strict limit, and here not by noise.** With long gaps D/B is 0.35 to 0.39 in all three networks (limit 0.33). H does not meet the strict score with long gaps.
- Why short gaps worked here and not in test 4 is not known. Three things differ: the weights were frozen during the probe, the run went on without fresh copies, and the seeds. The leading explanation, not tested at d 12, is the first: with plasticity on, B climbs from 2.7-3.4 to 8.3-9.3 Hz within the 8 cues of the contest test in all six H networks.
- **The control did not do its job.** Both unpaired networks miss d' ≥ 1, so the gate is met by the letter. They miss it because they burst (sd 6.0 and 6.4 Hz), which was not expected; a quiet network that learned the cues unpaired was not seen. That H learned the pairing rests on H itself: the A-B link has a mean byte of 4.1, the C-D link of 1.1, and B answers three times as strongly as D.

**The control bursts, for a reason not known (exploratory; corrected after review).** Its genome and its inhibition are those of H. Its mean in-group byte is 4.98 and 5.03 against 4.30 to 4.31 in H, 16 % more. It differs from H in three ways at once: the pairing, the length of a round (400 against 300 ms) and the total time (8 against 6 s). The bytes were read when the bursts may have begun, so part of the 16 % may be their result. In networks on the CPU with the in-group input of d 12 (5,184 to 82,944 cells, one to three seeds), 16 % more on the same bytes stays quiet, and paired training with rounds of 400 ms bursts like the unpaired one. None of this was run at d 12, and no forecast for d 14 follows.

**"H is quiet" describes one moment, 1 s after training (exploratory).** The learning rule has no resting point near the trained bytes: its step does not depend on the weight. In networks of 5,184 cells (seeds 1 and 2), 8 s more with plasticity on and without a cue take the in-group byte from 4.3 to 6.7-7.0 and the sd from 0.7 to 10-11 Hz. The A-B link grows from 4.2 to 6.1, the C-D link, never paired, from 1.1 to 3.0. So the network not only bursts, it also loses the difference between the pairs. Not run at d 12.

## Test 6: 8 s more of plasticity against three fixed inhibitions (2026-12-25, commit `47432607`)

**By the rule of SPEC.md section 20: undetermined.** The labels are B, D, D, so they are not the same in all three networks, and no weight passes everywhere. The test is not extended. All validity points are met: E passes at 0.3 nS 3 of 3, the training of test 4 is reproduced, the PV currents are matched, no spike was lost.

E is the network after training, L the same after 8 s more with plasticity on and without cues; both frozen.

| E→PV (nS) | copy | passes | sd before the cues (Hz, limit 1) | B (Hz, limit 2) | D/B (limit 0.5) |
|---|---|---|---|---|---|
| 0.3 | E | 3 of 3 | 0.08, 0.08, 0.08 | 3.59, 3.14, 3.12 | 0.37, 0.43, 0.39 |
| 0.3 | L | 0 of 3 | 10.89, 10.89, 10.77 | no cues, it bursts |  |
| 0.6 | E | 3 of 3 | 0.07, 0.06, 0.07 | 2.70, 2.47, 2.37 | 0.34, 0.38, 0.41 |
| 0.6 | L | 1 of 3 | 0.14, 0.14, 0.12 | 5.36, 5.13, 4.73 | 0.49, 0.51, 0.57 |
| 0.9 | E | 1 of 3 | 0.07, 0.07, 0.06 | 2.00, 1.81, 1.65 | 0.33, 0.40, 0.41 |
| 0.9 | L | 1 of 3 | 0.09, 0.09, 0.10 | 4.02, 3.70, 3.53 | 0.49, 0.52, 0.55 |

- **At 0.3 nS, where H was trained, every network bursts after 8 s more of plasticity.** H does not stay as it was trained.
- **At 0.6 nS both frozen copies are quiet in all three networks.** For quiet alone, with 8 s of growth, one fixed value is enough.
- **What differs between the labels is small.** L at 0.6 nS has D/B 0.49, 0.51, 0.57, on both sides of the limit of 0.5, with an error of about 0.03 per network (estimated in section 20). The direction is the same in all three: D/B rises from E to L at 0.6 and at 0.9 nS.
- **The weights go the same way.** In-group byte 4.30, 4.30, 4.31 in E and 6.57, 6.59, 6.59 in L; A-B link 4.11, 4.12, 4.11 and 5.94, 5.99, 5.92; C-D link, never paired, 1.11, 1.11, 1.10 and 2.89, 2.92, 2.92. C-D over A-B goes from 0.27 to 0.49. All of this happens without a cue.
- L was grown at 0.3 nS, partly during bursts. Whether the pair fades as fast under 0.6 nS from the start was not tested here.

## Test 7: an E→E rule with a resting weight, in the small model (2026-12-25, commit `92408682`)

**By the rule of SPEC.md section 21: undetermined.** 4 of 6 paired networks pass. Both validity points are met: the six unpaired networks are quiet, have no A-B link and do not recall, and the present rule bursts in 6 of 6. The model has 5,184 cells and carries the learned input of d 12; nothing here is evidence about size.

| Seed | verdict | in-group / A-B / C-D byte at 32 s | largest sd (Hz, limit 1) | B, mean of four times (Hz, limit 2) | B before (Hz) | B, unpaired network (Hz) | D (Hz) |
|---|---|---|---|---|---|---|---|
| 31 | pass | 3.31 / 3.28 / 0.04 | 0.60 | 2.46 | -0.20 ± 0.40 | 0.17 | 0.16 |
| 32 | fail: B < 3 x B before | 3.28 / 3.19 / 0.04 | 0.56 | 3.11 | 1.06 ± 0.43 | 0.42 | 0.08 |
| 33 | pass | 3.30 / 3.17 / 0.05 | 0.59 | 2.04 | -0.12 ± 0.32 | 0.09 | 0.22 |
| 34 | pass | 3.30 / 3.30 / 0.04 | 0.59 | 3.39 | -0.06 ± 0.42 | 0.09 | 0.09 |
| 35 | pass | 3.30 / 3.22 / 0.03 | 0.61 | 2.25 | 0.19 ± 0.37 | 0.20 | 0.11 |
| 36 | fail: B < 3 x B before | 3.32 / 3.30 / 0.03 | 0.58 | 2.58 | 0.99 ± 0.58 | 0.06 | 0.01 |

- **Both failures are at the limit against the baseline, probably because that baseline is noisy (inferred).** B is 3.11 and 2.58 Hz, above its limit, but the one readout before learning gave 1.06 ± 0.43 and 0.99 ± 0.58 Hz. At that time every learned byte is 0 or 1 (mean below 0.01), so there is nothing to recall; the untrained network has a slow rhythm (sd about 2 Hz). The two values lie 2.4 and 1.7 standard errors from 0, and all six together fit noise around 0 (chi-square 9.5, 6 df). A real answer of these two untrained networks is not excluded; they were not probed again. The limit was fixed with this noise unnoticed. The verdict stands.
- **Under the new rule the weights stay where training left them.** In the paired and unpaired networks no in-group, A-B or C-D mean changed by 0.001 byte or more between 1 and 32 s, and no cue-free spike passed the gate during the readouts.
- **The present rule after the same 60 rounds** has an in-group byte of 10.4 to 11.0 at 1 s and 14.6 to 15.1 at 32 s; its sd is 2.0 to 2.4 Hz at 1 s and 23 to 33 Hz from 8 s on.
- **A stronger fixed inhibition does not replace the rule (reported only).** The present rule with 0.6 nS and 20 rounds is quiet at 1 s in 6 of 6, passes 1 Hz by 8 s in 5 of 6 and bursts at 16 s in 6 of 6 (sd 12 to 19 Hz). C-D over A-B rises from 0.33 at 1 s to 0.48 at 8 s, before the large bursts.
- **"together" did not do its job.** Cueing all four groups at once left a mean byte of 0.3 everywhere, so the worst case, all links learned, was not reached.
- **Known price, seen.** 20 cues to B alone take the A→B byte from 2.8-3.6 to 1.0-1.1 and B to 0.5-1.1 Hz. 60 cues to A alone leave A→B as it was but erase most of B→A: the mean of both directions falls from 3.2-3.3 to 1.8-2.3.

## Test 8: the rule with a resting weight on 12 new networks (2026-12-25, commit `9272cc34`)

**By the rule of SPEC.md section 22: supported.** 12 of 12 paired networks pass, none is near the sd limit, and all 12 unpaired networks meet their limits. 12 of 12 shows a pass rate above 0.78 (one-sided 95 %) for networks of this small model: 5,184 cells with the learned input of d 12. It is a reason to test the rule at size, no evidence about size.

**This is a repeat with a changed baseline.** Test 7 stays undetermined: 4 of 6, because two networks missed B ≥ 3 times B before, where B before was one noisy readout. After that failure the baseline was changed to the untrained network averaged over the same four times, and the test was run on new seeds. The change did not make the result: with the old single readout (-0.65 to 0.71 Hz) all 12 networks also pass. With the new one (at most 0.21 Hz) the limit that decides is B ≥ 2 Hz.

| Over 12 networks | paired | unpaired | untrained |
|---|---|---|---|
| B, mean of four times (Hz) | 2.95 (sd 0.48, 2.20 to 3.84; limit 2) | -0.07 to 0.26 | -0.49 to 0.21 |
| D, mean of four times (Hz) | -0.06 to 0.25 | -0.05 to 0.21 | -0.43 to 0.30 |
| largest sd of a network (Hz) | 0.55 to 0.62 (limit 1) | 0.61 to 0.73 (limit 1) | 1.94 to 2.26 |
| in-group byte at 32 s | 3.29 to 3.33 | 3.41 to 3.43 | below 0.01 |
| A-B byte at 32 s | 3.20 to 3.33 | 0.08 to 0.09 | below 0.01 |
| C-D byte at 32 s | 0.03 to 0.05 | 0.08 to 0.10 | below 0.01 |

- **The weights hold.** From 1 to 32 s with plasticity on, no in-group, A-B or C-D mean of a trained network moved by as much as 0.0005 byte. In the frozen readouts, over 3 s without cues, fewer than 0.000013 of the E spikes passed the gate; it was not counted during the 32 s themselves.
- **The resting weight is where the derivation puts it:** about 3.3 bytes for links whose partner fired just before. The two directions of the pair differ from network to network: A→B 2.78 to 3.61, B→A 2.86 to 3.62. Links that were never paired have 0.03 to 0.13; the highest is A→B of the unpaired networks (0.10 to 0.13), where A was cued just before B.
- **The price stays.** Cues to a receiver without its partner erase the link into it. After 20 cues to B alone the A→B byte is 0.93-1.11 (before: 2.78-3.61) and B is 0.46-1.34 Hz. After 60 cues to A alone B is still 2.18 to 3.61 Hz, but most of B→A is gone.
- Not tested: other depths, all links learned at once, noise at every cell, and any larger network. The numbers of the rule were chosen on other seeds of this same model, the margin above 3.3 bytes is small (networks with 4 to 5 bytes everywhere burst), and a constant c needs inhibition that grows with depth (SPEC.md, section 21). The model is a C program of its own that was checked against the kernel's cells and bytes; the rule was not in the kernel at that time.

## Test 9: the rule with a resting weight at 331,776 cells (2026-12-26, commit `9986258b`)

**By the rule of SPEC.md section 23: supported.** None of the five networks fails, the unpaired networks do not learn the pair, no spike was lost. At this size and after 60 rounds the learned weights stay where training left them for 32 s with plasticity on and without cues, and the network stays quiet, recalls the pair and keeps it specific, with fixed inhibition. It also stays quiet after 60 s of single cues.

| Network | largest sd, 1 to 32 s (Hz, limit 1) | B, mean of three (Hz, limit 2) | B before (Hz) | D, mean of three (Hz) | in-group / A-B / C-D byte at 32 s | sd after single cues (Hz, limit 1) | B / D after single cues (Hz) |
|---|---|---|---|---|---|---|---|
| paired 62 | 0.07 | 2.65 | 0.86 ± 0.82 | 0.10 | 3.26 / 3.23 / 0.04 | 0.08 | 0.49 / 0.47 |
| paired 63 | 0.07 | 2.87 | -1.05 ± 1.13 | 0.04 | 3.26 / 3.22 / 0.04 | 0.08 | 0.61 / 0.63 |
| paired 64 | 0.07 | 2.93 | -0.77 ± 1.23 | 0.07 | 3.26 / 3.24 / 0.04 | 0.07 | 0.67 / 0.49 |
| unpaired 62 | 0.07 | 0.07 | 0.86 ± 0.82 | 0.11 | 3.42 / 0.08 / 0.09 | not done | not done |
| unpaired 63 | 0.08 | 0.08 | -1.05 ± 1.13 | 0.11 | 3.42 / 0.09 / 0.09 | not done | not done |

- **The weights hold.** From 1 to 32 s no in-group, A-B, C-D, A→B or cross mean moved by more than 5.4e-05 byte. They are held because the gate stays shut without cues, not because something pulls them back.
- **The small model came close.** In-group byte 3.26 here, 3.29 to 3.33 in test 8; B 2.65 to 2.93 Hz here, 2.95 Hz (sd 0.48) there. The sd is much lower here (0.06 to 0.08 against about 0.6 Hz).
- **The price is the pair itself.** 100 single cues in 60 s leave the A-B byte at 0.74-0.76 (before: 3.22-3.24) and B at 0.49-0.67 Hz. The never paired C-D link rises from 0.04 to 0.64-0.65 and the cross level to 0.63, so paired and unpaired links end up nearly alike. B hardly exceeds D any more: B - D is 0.02 ± 0.09, -0.02 ± 0.07, 0.18 ± 0.10 Hz in networks 62, 63 and 64. The recall is no longer specific, although every network stays quiet. The spec named this price beforehand and set no limit on it.
- **B before learning is noise.** Its error is 0.82 to 1.23 Hz, because the untrained networks have a rhythm near 5 Hz (sd 1.97 to 1.98 Hz). The section wrongly took one readout to be enough (note in section 23, written after two readouts of network 62). The trial at d 4 had already shown an untrained sd of 2.17 Hz before the rules were committed; it was put down to the small size. The unpaired rows repeat the value of the same untrained network and are no second measurement. Network 62 meets "B ≥ 3 times B before" by 0.07 Hz only; its gain at 32 s is at least 0.21 Hz. With a B before one standard error higher it would fail, and the verdict would be undetermined. For 63 and 64 the first limit asks for nothing, because B before is negative, and the bound of the gain (2.05 and 2.70 Hz) is raised by the same noise. The secondary reading below replaces this one readout by three. B ≥ 2 Hz is met in all three (error of one readout 0.19 to 0.25 Hz).
- **The secondary reading agrees: no network misses a limit** (commit `370fb980`). B before is here the mean of three readouts of the same network left untrained:

  | Network | untrained B at 1, 8, 32 s (Hz) | mean (Hz) | limit for B (Hz) | B (Hz) | gain at 32 s at least (Hz) |
  |---|---|---|---|---|---|
  | 62 | 0.96, 0.97, 0.07 | 0.67 | 2.00 | 2.65 | 1.76 |
  | 63 | -1.05, -1.03, -0.03 | -0.70 | 2 | 2.87 | 2.69 |
  | 64 | -0.80, -0.50, 0.14 | -0.39 | 2 | 2.93 | 3.06 |

  The three readouts are not independent: those at 1 and 8 s nearly repeat the one before learning, with the same cue times and the rhythm still running (sd 1.67 to 1.90 Hz). At 32 s the rhythm has faded (sd 0.61 to 0.65 Hz) and B is within 0.14 Hz of 0. The margin of network 62 rests on that readout: with 0.96 or 0.97 Hz alone it would miss "3 times B before". The bounds of the gain take the readouts as independent and are raised where B before is negative; with fully correlated readouts they are 1.43, 2.30 and 2.73 Hz. Untrained 63 is a repeat with a limit of 8 h; its first attempt reached 4 h after the readout at 8 s and gave the same answers up to there.
- **Paired 64 is a repeat.** Its first attempt reached the limit of 4 h during the single cues, on a GPU shared with a job of another study (seen on the job board, not in these logs). Section 23 allows one repeat, with a larger `--share` only after lost spikes or a voltage that is not finite; there were none, so it stayed 0.25. Its readouts (before, 1, 8, 32 s) have the same rates, answers and mean bytes in the repeat; only the sd of the bytes differs in the last digit, probably from the order of a sum on the GPU (inferred).
- **Against the present rule.** In test 6 three networks of this size burst after 8 s of plasticity without cues, after 20 rounds. That is a contrast between tests with a different dose, not a control within this one.
- Not tested: another depth, where the learned input grows as d - 1 while inhibition is fixed; more than 32 s; noisy input; several stored pairs; another genome. 3 of 3 paired networks shows a pass rate above 0.37 (one-sided 95 %), and networks of this size are nearly alike.
