# Pre-registered spec: one JDNA genome that learns as reliably at 1.3 million cells as at 1,296

Status: fixed on 2026-12-23, before any spiking run for it. The contest is `docs/subprojects/jdna-contest/` in `HNXJ/jaxfne-research`. Sources: **[R]** read from data or code; **[C]** computed (linear theory, compiler or synthetic data; no network); **[A]** assumed. The genomes are in `genomes/`. Nothing here is a model of a brain.

## 1. Question and estimand

**Question.** Is there one genome, with only `d` changed, whose circuit learns the A-B pairing at every depth d = 4, 6, 8, 10, 12, 14 (1,296 to 1,327,104 cells)?

- **Unit of inference:** the network (one seed), never the cue.
- **Primary:** share of held-out networks that pass the strict score (section 6) at each depth.
- **Secondary:** d' = mean(B-D)/sd(B-D) per cue; its change with depth; sd of a group's E rate without cues, after learning.
- **Claim allowed at most:** "d 4 to 14, this benchmark". Not "every size": the A-B link of depth d is an in-group level of depth d+1, so a constant positive net gain per level ends at some depth.

## 2. What is known about the base genome G274

| d | B (Hz) [R] | D (Hz) [R] | d' per cue = t/√8 [C] | group sd after learning (Hz) [R, 1 seed] | contest score [R] |
|---|---|---|---|---|---|
| 4 | 6.6-9.9 | 1.3-1.7 | 2.3-9.9 | 0.8-1.1 | 3/3 |
| 6 | 6.1-7.0 | 1.0-1.5 | 3.1-5.4 | 0.5-0.7 | 3/3 |
| 8 | 5.7-6.2 | 0.2-0.5 | 2.6-4.1 | 1.1-1.8 | 3/3 |
| 10 | 7.7-8.1 | 0.3-2.2 | 1.1-1.6 | 3.8-4.5 | 1/3 |
| 12 | 9.9-10.4 | 2.1-3.7 | 1.2-1.3 | 5.0-5.3 | 0/3 |
| 14 | 9.4-10.0 | -3.3 to -3.2 | 1.9-2.0 | not measured | 3/3, not evidence |

B does not shrink with size; the cue-to-cue noise grows. All plastic weights start at byte 0 and PV→E is local, so at t = 0 the modules are uncoupled [C].

## 3. Diagnosis and rivals

**Diagnosis H1.** The number of learned E→E synapses inside a group grows as d-1. Together with the E cells' own resonance near 4 Hz this turns into a common 4-5 Hz rhythm. One learned synapse is 1.49 nS (0.41 pA/Hz) with the weight measured at d 4 [R/C]. Worst linear loop gain of G274 (1 or more is unstable): 0.66, 0.84, 0.94, 1.07, 1.13, 1.31 at d 4, 6, 8, 10, 12, 14 [C]. With slopes 15 % higher it crosses 1 just above d 6, with weights 15 % lower at about d 12-13. **The crossing is therefore "d 6 to 14", not "d 9-10".** The learned weight at d ≥ 8 was never measured.

| Account | Refuted if (stage 1) |
|---|---|
| H1: number of learned in-group synapses, 4-5 Hz rhythm | the sd at d 12 stays ≥ 3.5 Hz with only 3 in-group levels left; or there is no 3-6 Hz peak in the untouched copy |
| R1: weights run away at depth | mean in-group byte at d 12 is ≤ 1.7 times that at d 4 (≥ 3 times supports R1; between: both) |
| R2: size or delay alone | K2 (331,776 cells, 3 in-group synapses) has sd ≤ 1.5 Hz |
| R3: common 20 Hz clock of identical PV cells is sufficient | the copy with cut levels is quiet although the clock is intact |
| R4: slow static runaway | the power peaks at 3-6 Hz, not below 1 Hz |
| R5: a few strong synapses | shuffling bytes within each level changes the sd by less than 30 % |
| R6: the cue sequence itself | the same sequence without learning leaves sd ≤ 1.5 Hz |

**Fluctuation of 0.5 Hz before learning.** Most likely the common onset of identical E cells: an unconnected ensemble gives 0.69 Hz with clocked PV phases and still 0.45 Hz with uniform ones [C]. Two proposals blamed the PV clock; the physics critic considers that unlikely. Not needed for the main claim.

## 4. Stage 1: mechanism test on G274

Seeds 1 and 2 for 1a; seeds 1-3 for 1b. Record group E and PV rates in 5 ms bins, mean byte per tree level, spectrum, lost spikes.

**1a. One trained network at d 12, then copies.** Train as in the contest and freeze the copies. Let each settle 1 s, watch 3 s without cues.

| Copy | Linear gain [C] | Predicted sd (Hz) [A, from sd = 0.5/(1-0.097m)] |
|---|---|---|
| all 11 in-group levels | 1.13 | about 5 |
| m = 9 kept (lowest levels zeroed) | 0.94 | about 3.9 |
| m = 7 | 0.75 | about 1.6 |
| m = 5 | 0.57 | about 1.0 |
| m = 3 | 0.38 | about 0.7 |
| m = 3 and 5, E rate restored by a uniform current | - | as without the restoring current |
| all bytes halved | 0.57 | ≤ 1.5 |
| PV currents spread by ±10 % | 0.93 | lower than untouched, not quiet |
| all PV currents shifted, to match the PV and E rates of the spread copy | - | near untouched |
| bytes shuffled within each level | 1.13 | near untouched |
| A-B level alone zeroed | - | reported, no prediction |

**1b. Separate networks.**
- K1: G274 at d 4 with E→E `k0` 2 and 3 (gain 1.31 and 1.97 [C]). H1 predicts a clear rise of the group sd above the 1 Hz of G274, to ≥ 3 Hz at `k0` 3.
- K2: G274 at d 12 with E→E `first_level` 8 (3 in-group synapses, 1 on the A-B link; gain 0.38 [C]). H1 predicts sd ≤ 1.5 Hz.
- G274 at d 12 with `a_plus` = `a_minus` = 0 throughout, same cues (R6).

**1c. Phase test at d 14**, one seed, one trained state: contest test after a rest of 20, 22 and 24 units of 50 ms. A rhythm moves D by more than 2 Hz; a fixed inhibitory answer leaves it near -3 Hz.

**Decision.** H1 is supported if, in both seeds, the sd is ≥ 3.5 Hz untouched and ≤ 1.5 Hz at m = 3 (also with the rate restored), and K2 is quiet in at least 2 of 3 seeds. If not, stop and rewrite the diagnosis. The arms below assume H1.

**Traps in the code [R].**
- `bench.Lab.run` rewrites `i_ext` from `lab.base` in every unit: change `lab.base`, not the state.
- `SimConfig(plasticity="off")` uses the initial weights, not the learned bytes. Freeze with a second simulator, `a_plus = a_minus = 0`, byte mode; first check that the bytes stay identical.
- Plasticity is on during warm-up and tests.

## 5. Stage 2: screen

**New element (from the physics critic):** `first_level: 3` on E→E. Levels 0-2 get no learned synapse and the A-B link (level d-1) exists for every d ≥ 4. A group then has d-4 learned inputs instead of d-1. This moves the limit by three levels; it does not remove it. Below d 4 the genome has no A-B link.

**Candidates (three):** L = balance inside the module. T = weak balance on every tree level (0.04 nS, about 0.37 of full cancellation). W = only weaker learning.
**Controls, never eligible:** G274; C = L without E→PV, PV current trimmed to the same rate; N = full balance on every level.

All start at byte 0. L, T, C, N and G274 were compiled in the merge step, W in the proposal; all pass the contest shape check at d 4-5 [C].

```json
{"name":"L","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":355},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":169,"i_jitter":0.1}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":120,"first_level":3},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9},{"src":"E","dst":"PV","k0":24,"rho":0,"weight_nS":0.3}]}
{"name":"T","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":355},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177,"i_jitter":0.1}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":120,"first_level":3},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9},{"src":"E","dst":"PV","k0":8,"weight_nS":0.04}]}
{"name":"W","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.06,"plastic":true,"w_max_nS":50},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9}]}
{"name":"C","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":355},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177,"i_jitter":0.1}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":120,"first_level":3},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9}]}
{"name":"N","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":355},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":169,"i_jitter":0.1}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":80},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9},{"src":"E","dst":"PV","k0":8,"weight_nS":0.1}]}
{"name":"G274","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":80},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9}]}
```

| Arm | bytes | synapses at d 14 | gain at d 4, 10, 12, 14 | gain at d 14, weights +25 % | linear recall at d 4, 14 (G274 at d 4 = 1) |
|---|---|---|---|---|---|
| L | 356 | 23,592,960 | 0.59, 0.48, 0.45, 0.59 | 0.93 | 0.59, 0.77 |
| T | 348 | 37,748,736 | 0.10, 0.53, 0.68, 0.85 | 1.16 | 0.57, 0.60 |
| W | 275 | 23,592,960 | 0.41, 0.67, 0.71, 0.82 | 1.03 | 0.57, 0.38 |
| C | 306 | 20,054,016 | 0.16, 0.86, 1.06, 1.29 | 1.61 | 0.90, unstable |
| N | 330 | 41,287,680 | 0.27, 0.53, 0.61, 0.71 | 0.66 | -0.14, -0.11 |

All values [C], linear, using the d 4 learned weight. L's gain at small d sits near 23 Hz and reaches 0.78 at d 4 if all slopes are 15 % higher.

**Predictions.**
- L: B about 2.5-4.6 Hz at d 4 (rough, includes that A's own PV cells brake the cue to about 0.8 of its rate), somewhat larger at d 14; sd ≤ 1 Hz.
- T: B about 3-6 Hz, sd rising with d. W: B falls with d, to about 2.5-3.8 Hz at d 14.
- C: quiet at d 4, bursts at d 12. If C stays quiet at d 12, the local loop is not the cause of L's success.
- N: B between -1 and +1 Hz already at d 4.

**Order.** Strict score, development seeds 1, 2, 3 (already seen: 1-3 and 21-23).
1. d 4: L, T, W, C, G274; N on seeds 1 and 2 only. A candidate that passes in fewer than 2 of 3 is dropped.
2. d 10: the remaining candidates, C and G274.
3. d 12: the best two candidates and C.

**One declared fallback.** Only if L at d 4 has B < 2 Hz or a 20-25 Hz peak that takes the sd above B/3: replace L once by **Llow** = L with `w_max_nS` 100, E→PV `weight_nS` 0.2, PV `i_ext_pA` 171 (356 bytes; gain 0.40, 0.32, 0.42, 0.62; recall 0.57 to 0.66 [C]; the 171 pA is interpolated [A]). No other tuning.

**Choice of ONE genome.** Eligible: strict passes in 3 of 3 at d 10 and at d 12, and at least 2 of 3 at d 4. Among these take the largest worst-case d', that is the minimum over d 4, 10, 12 of the median over seeds. If two differ by less than 10 %, take fewer bytes. No d 14 run before the choice. Commit genome, code, limits and this spec, then draw the held-out seeds.

**Stop.** No eligible genome: stop, report the null, no held-out seeds. Any lost spike or non-finite voltage: raise the spike limit and repeat that run once, with the same seed.

## 6. Scores

**Contest score, unchanged.** `bench.py` as committed (d 4 and d 5); at larger depths `judge()` through `grow.py`.

**Strict score**, one value per network. Before and after learning, on copies: 20 cues to A, 20 to C, 20 sham (same windows, no current), 50 ms each, in random order, gaps of 100-300 ms in 10 ms steps, 5 blocks each starting from a fresh copy after a random 100-600 ms. The schedule has its own seed. Answers are rate during minus rate 50 ms before, minus the mean of the sham trials. After learning also 3 s without cues. All must hold:

1. B ≥ 2 Hz and B ≥ 3 times B before learning.
2. |D| ≤ B/3 (a negative D counts like a positive one).
3. One-sided 95 % lower bound of (B-D) after minus (B-D) before is above 0.
4. d' = mean(B-D)/√(var B + var D) ≥ 2.0. More cues do not raise it.
5. sd of the group E rate (50 ms windows, no cues, mean of the four groups) ≤ B/3.
6. The contest limits "alive" and "calm".

Limits 4 and 5 were set on known G274 data: d' is ≥ 2.3 in all nine networks at d 4-8 and ≤ 1.6 in all six at d 10-12. At d 14 one of three G274 networks (B 9.98, D -3.15, d' 2.01) would pass 1, 2 and 4 in the contest schedule, so sham cues, random gaps and limit 5 are all needed.

Pass rates on 3,000 synthetic networks each, common 4 Hz rhythm of unknown phase [C; the rhythm's form is assumed; trials independent of blocks]:

| Synthetic case | contest score (its recall part) | strict |
|---|---|---|
| learned, B 7, D 1, sd 0.5 / 1.0 / 1.5 Hz | 1.00 / 0.99 / 0.87 | 1.00 / 1.00 / 0.83 |
| learned weakly, B 4, D 0.5, sd 0.5 / 0.8 / 1.0 Hz | 0.99 / 0.89 / 0.66 | 1.00 / 0.85 / 0.40 |
| B 3, D 0.3, sd 0.5 Hz | 0.96 | 0.93 |
| like G274 at d 10 / d 12 | 0.10 / 0.08 | 0 / 0 |
| nothing learned, sd 5 Hz | 0.02 | 0 |
| D suppressed to -4 Hz, quiet | 1.00 | 0 |

So a genome with B near 4 Hz has to keep its sd below about 0.8 Hz. **Before stage 2, check the score on G274:** it should pass at d 4 and fail at d 10. If not, revise the score openly before any candidate is run.

## 7. Stage 3: confirmation

- **Seeds:** five, from SHA-256 of the committed spec and genome, at least two odd and two even (parity swaps the halves). Excluded: 1-3, 21-23, 401-405, 411, 1377 and every seed in the contest records. Each is used once per depth.
- **Runs:** d 4, 6, 8, 10, 12, 14, all five seeds, both scores: 30 networks. Plus the full `bench.py` at d 4 (five seeds) with growth to d 5 (first two seeds).

**Confirmed for d 4 to 14** only if all hold:
1. `bench.py` passes completely.
2. Contest score at d 6 to 14: at most one failure per depth and at most two in all.
3. Strict score: at most one failure per depth, at most two of 30, and **5 of 5 at d 14**.
4. The unpaired controls (section 8) all fail.

**"As reliable at 1.3 million"** is a separate, stronger claim. It needs in addition the one-sided 95 % lower bound of the ratio d'(d 14)/d'(d 4), from the regression of ln d' on d over the 30 networks, to be ≥ 0.8. Otherwise write "learns at all six sizes; equal reliability not shown". Five of five alone only shows a pass rate above 55 % (one-sided 95 %).

Report every network, raw B, D, d', sd, E and PV rates, bytes per level, and all arms tried.

## 8. Controls

| Control | Where | Expected |
|---|---|---|
| Unpaired: same number of cues, A and B never together | chosen genome, d 4, 10, 12, two development seeds | strict score fails |
| No learning (`a_plus` = `a_minus` = 0) | chosen genome, d 4 and 12, one seed | fails (weak control: B is near 0 anyway) |
| Loop removed (C) | stage 2, d 4, 10, 12 | bursts at d 12 |
| Full balance (N) | stage 2, d 4 only | no recall |
| All four groups read for both cues | every strict run | a burst "everywhere" is seen as such |
| Longer learning, 40 rounds instead of 20 | chosen genome, d 12, one seed | reported; weights keep growing, so margins may vanish |

## 9. GPU budget

From logged G274 wall times per contest run (12.4 s simulated), on a shared GPU: d 4 85-282 s, d 6 43-118, d 8 33-197, d 10 50-149, d 12 142-326, d 14 499-1,202 [R]. A strict run simulates about 47 s, 3.8 times as much [C]; scaling everything is an upper estimate, because compile time is fixed.

| Stage | GPU hours, for 24M synapses at d 14 |
|---|---|
| 1 | 1 to 2.5 |
| 2 | 4 to 11 |
| 3 with controls | 7 to 18 |
| **Total** | **12 to 32** |

T would cost up to 1.6 times more in stage 3 (synapse count, [A]). Peak memory of G274 is 2.0 GB at d 14 [R]. One job at a time. Hard cap 35 h; if it is reached, report the runs made and claim nothing for missing sizes.

## 10. What a null would mean

- **Stage 1 fails:** the bursts do not come from the number of learned in-group synapses, and the arms have no basis.
- **No arm passes d 4:** what keeps large networks quiet also removes recall in small ones.
- **Arms quiet at d 12 but B < 2 Hz:** stability was bought with less learning; not a success.
- **L and C both quiet:** `first_level` and the current spread suffice; the loop is superfluous.
- **L and W equal at equal measured sd:** only the net gain counts, inhibition is nothing special.
- **Stage 3 fails only at d 14:** a finite working depth, as the theory allows. Report that depth.
- No null excludes other genomes of this grammar; only three were tried.

## 11. Where the critics disagree

- **Weak balance on every level with a common PV clock (0.04 nS):** the physics critic calls it refuted (rough 20 Hz loop gain of 2.6-3.3 at d 12-14); the logic critic keeps it as an arm. T uses it only with spread PV currents.
- **0.08 nS on every level and learned E→PV:** the physics critic rejects both. The logic critic also rejects the first, and allows learned E→PV only after a fixed balance works. Left out.
- **Stage 1 at d 10 or d 12:** d 12 was chosen because the bursts are saturated there and give a longer dose curve.
- **Start weights of W:** the physics critic says 0.1 nS starts at byte 0. The kernel rounds to the nearest byte, so with `w_max` 50 some start at byte 1 [R/C]; W therefore uses 0.06 nS.

## 12. Limits

- All gains are linear, use single-cell responses and the d 4 learned weight; B in Hz is a scaling with about ±40 % error. No arm has been simulated.
- The margin at d 14 is small: with 25 % larger weights L reaches 0.93, W 1.03 and T 1.16.
- L differs from G274 in several numbers; only C isolates its local loop, and L and C also differ in PV current (169 against 177 pA).
- `first_level` 3 is tied to the smallest tree used (d 4).
- Development seeds 1-3 also shaped the diagnosis; only stage 3 is independent.
- The strict score punishes weak but real learning: B 4 Hz with sd 1 Hz passes only 40 % of the time.
- Every arm but W is longer than 274 bytes by 32 to 82; none is a contest entry on size.

## 13. Points fixed before the runs that the sections above leave open

- **Kept levels (1a).** "m kept" zeroes the bytes of the lowest in-group levels and keeps the m highest ones, next to the A-B level.
- **Restored rate (1a).** One uniform current for all E cells, found by at most four secant steps of 2 s each, until the E rate without cues is within 5 % of the untouched copy. The current and the reached rate are reported.
- **Shifted PV currents (1a).** The shift matches the PV rate of the spread copy by the same method. The E rate is reported, not matched, because one number cannot match two rates.
- **Frozen copies.** Byte mode with `a_plus = a_minus = 0`. The run stops if one byte changes.
- **Group sd.** Standard deviation over 60 windows of 50 ms of a group's E rate, mean of the four groups. "In both seeds" means this mean, per seed.
- **Peak.** Largest value above 0.5 Hz of the mean periodogram of the four group rates (5 ms bins, 3 s, mean removed; resolution 0.33 Hz).
- **R1.** The learned in-group byte is the mean over the levels 0 to d-2 of the A and B halves, at d 4, 8 and 12.
- **Known positive.** The training and contest test in the new code must reproduce the published G274 numbers (`grown.json` of the contest) at d 4 for seeds 1 and 2 before any stage 1 result is read.
- **Lost spikes.** At most a quarter of the cells of a type may spike in one step, as in the contest runs; a lost spike triggers the rule of section 5.

## 14. Amendments from the code review (2026-12-23, before any run above depth 5)

Seen before these changes: the known positive at d 4 (it reproduces the published numbers of seeds 1 and 2) and small test runs at d 4 and 5, all with a group sd of 0.6 to 1.1 Hz. The sd limits of section 4 are unchanged. Two changes touch the decision: it gains a criterion (the peak), and the 12 Hz limit of the peak search removes one way to refute H1 (a spectrum led by the 20 Hz line).

- **Peak.** Largest value from 0.33 to 12 Hz instead of "above 0.5 Hz": the 20 Hz line of the PV clock can be the largest one, and a slow runaway would sit at 0.33 Hz. The share of power at 15-25 Hz is reported as the clock. R4 holds if the share below 1 Hz exceeds the share at 3-6 Hz. The decision needs, besides the sd, a peak at 3-6 Hz in the untouched copy of both seeds. The peak as defined in section 13, without an upper limit, is reported next to it.
- **Clock (R3).** The PV rate is stored in 5 ms bins as well. No synapse of G274 ends on a PV cell, so a change of bytes cannot touch the clock.
- **Shuffled bytes (R5).** Permuted inside each block of target modules, not over the whole level: the A-B and the C-D link share one level, and mixing them would change the coupling.
- **Halved bytes.** Odd bytes are rounded up or down at random; rounding down leaves 0.46 of the weight, not 0.5.
- **Shifted PV currents.** Matched to 0.2 % of the rate over 3 s with at least one step, because the ±10 % spread changes the rate by about 1 % only. The leg counts only if the match succeeded and the PV rate differs from that of the untouched copy (the rate is a staircase in the current, so a small shift can do nothing). The shifts are small: 0.3 to 1.2 pA out of 177 pA in the test runs.
- **Restored rate.** Valid only if the E rate of the recording itself is within 5 % of the target; otherwise that seed is undetermined for this leg, and H1 is not supported until the leg is repeated with a valid match.
- **Phase test (1c).** With cues every 300 ms the mean over eight trials cancels a rhythm of 3.75 or 5 Hz, so an unmoved D gives no verdict. The same trained state therefore also gets the random schedule of section 6. After the five blocks, blocks with six C and six sham cues follow until the 95 % interval of D minus sham is at most ±1.5 Hz wide, at most 15 such blocks; the stop depends on the width only, never on the mean. Verdict: the whole interval inside ±2 Hz means the contest's -3 Hz depends on the test schedule; a mean of -2 Hz or less with an interval below 0 means C suppresses D; anything else is undetermined, which is a likely outcome if the group sd is 5 Hz. "Depends on the schedule" does not mean phase: in the contest every C cue follows an A cue by 100 ms, so an after-effect of A gives the same result. Therefore the contest test is also run from the same state with the C cue left out: a D near -3 Hz in these empty slots means after-effect or timing, not an answer to C. A frozen copy is watched without cues at d 14 as in 1a. The rests of 20, 22 and 24 units are reported without a verdict. 1c does not enter the decision on H1.
- **Known positive.** Same genome (`winner_with_local_inhibition` in `grown.json`), B before, B after and D after within 0.5 Hz, t at least 4.
- **Seed 1.** Its untouched copy at d 12 repeats a published recording. New evidence are the cut levels, K1, K2 and seed 2.

## 15. Amendments after stage 1 and before any stage 2 run (2026-12-23)

**Seen before these changes.** All of stage 1 (`RESULTS.md`). The strict score of G274 at d 4 and d 10, seeds 1 to 3. From a reviewer, on the CPU: candidate J at d 4, seeds 1 and 2 (contest B 2.6 and 0.8 Hz, strict d' 0.6), and small frozen networks with spread PV currents. No other candidate has been run.

**H1 is supported, so stage 2 goes ahead.**

### The strict score, revised once

The check of section 6 failed. G274 at d 4 missed limit 4 (d' ≥ 2.0) in 3 of 3 seeds and no other limit. Two causes:
- The limit was set with d' = t/√8 of the contest schedule, but limit 4 uses √(var B + var D). With that formula the contest data give 1.6 to 2.4 at d 8, not ≥ 2.3. The random gaps lower d' further.
- The code did not subtract the sham trials from B-D. Fixed; the sham trials now also enter the lower bound of limit 3.

Corrected d' of G274: 1.41, 1.95, 1.56 at d 4; 0.59, 0.14, 0.33 at d 10.

- **New limit 4: d' ≥ 1.0**, the midpoint between the lowest value at d 4 and the highest at d 10. Only G274 was used. All other limits stay.
- **Check on data not used for the limit:** G274 with new cue schedules (seed 5000 plus network seed) at d 4 and d 10, and at d 12 with the normal schedule. It must pass in at least 2 of 3 seeds at d 4 and fail in at least 2 of 3 at d 10 and at d 12. d 8 is run and reported without a condition.
- **If this check fails, stage 2 stops.** There is no second revision.
- **Meaning:** d' ≥ 1 says that the mean answer to a cue is at least one standard deviation; single cues are often misjudged. Confirmed genomes learn, they do not answer every cue.
- d' is noisy: one trained network gave 1.6, 2.3 and 2.4 with three schedules (reviewer, CPU, old formula).

### Candidates

- **J** = G274 with a spread of ±10 % on the PV currents. Added because this spread took the sd of a frozen copy at d 12 from 4.9 to 0.5 Hz. The reviewer's runs suggest that J hardly learns at d 4, so it will probably be dropped there. It is run as declared.
- **V** = W with `first_level` 3. Added because halved bytes were quiet at d 12 (0.39 Hz) and 7 levels at full weight too (0.63 Hz), while 9 were not (3.2 Hz). At d 14 V has 10 learned in-group levels at 0.63 of the weight, about 6 levels at full weight; W has 13, about 8, which lies between the quiet and the restless copy. V has no spread of PV currents.

```json
{"name":"J","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177,"i_jitter":0.1}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":80},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9}]}
{"name":"V","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.06,"plastic":true,"w_max_nS":50,"first_level":3},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9}]}
```

- **Concern noted beforehand:** L, T and C have the same PV spread as J. If the spread is what stops learning, they fail at d 4 too.
- **Prediction for V:** strict B 2 to 5 Hz at d 4, sd ≤ 1 Hz up to d 14. **For W:** sd rises at d 14 to 1 to 3 Hz. For J the prediction before the reviewer's runs was B 6 to 10 Hz at d 4.
- **C becomes eligible** and stays a control: it runs at d 10 and d 12 in any case. Its bursts at d 12 are in doubt because of the spread; the prediction of section 5 is left as it stands.
- Eligible: J, L, T, W, V, C. More candidates raise the chance of a lucky pass on the development seeds; the held-out seeds decide.
- **Llow** replaces L if the median strict B of L at d 4 over seeds 1 to 3 is below 2 Hz. It then runs d 4 on the same seeds. The clause on a 20-25 Hz peak is dropped, because the sd over 50 ms windows cannot see such a peak.

### Order and choice

1. d 4: J, L, T, W, V, C on seeds 1 to 3, N on 1 and 2. Two or more strict passes of 3 are needed to go on.
2. d 10: the candidates left, and C. Three of 3 are needed to go on.
3. d 12: the candidates left, at most three, and C. If more than three are left, those with the largest worst-case d' over d 4 and 10. Three of 3 are needed.
4. Worst-case d' = minimum over the depths of the median over seeds. **Choice:** among all eligible genomes whose worst-case d' is within 20 % of the largest, the one with the fewest bytes; if equal, the larger d'.

### Details left open before

- The schedule seed is 3000 plus the network seed, the same before and after learning. sd is measured on a frozen copy (1 s to settle, 3 s). "Alive" and "calm" come from the contest test of the same network.
- The contest cues repeat every 300 ms and seem to entrain a rhythm near 3.3 Hz, so in a bursting network the eight trials are not independent and t is inflated. The contest score is reported; the choice uses the strict score only.
- **Held-out seeds (section 7).** SHA-256 over the bytes of `SPEC.md` followed by the bytes of the chosen genome's file, at the commit that names the choice. The hex digest is read in groups of four digits; each gives 1000 + (value mod 9000). Skip excluded seeds, repeats, and a parity that already has three. If the digest runs out, hash the hex digest and go on. Take the first five.
- **Added controls for stage 1 (d 12, seeds 1 and 2, frozen):** PV cells put out of step at equal currents, and every byte at the mean of its block (a real test of R5). They do not change the decision on H1.
- **Budget.** Stage 1 took about two hours of wall time on a shared GPU. The cap of 35 hours stays.

## 16. After the null of stage 2: one cheap test (fixed 2026-12-24, before its runs)

Stage 2 stays a null and V, W and C are not scored again.

**Why no more seeds for V or W.** Every learned level adds about the same coupling w (relative to G274), whatever the depth. Quiet needs the sum over the in-group levels, w(d-1-L) with L the first learned level, to stay below about 5 to 7; recall through the single A-B level needs w of about 0.5 to 0.6 or more. So each genome of this grammar with equal levels works in a limited window of depths. V reaches 6.25 at d 14 and W 8.1. This is a linear argument from few points, with an error of perhaps two levels. (Added 2026-12-24 after the runs: it assumes that the learned synapses form a loop; see section 17.)

**Hypothesis H2.** Recall is reliable at any size if a fixed number of in-group levels learns at full weight. The rule "first learned level = d - 4" keeps three such levels: it is G274 itself at d 4 and K2 at d 12.

**Seen before this test.** K2 at d 12, seeds 1 to 3, in stage 1: sd 0.24-0.25 Hz, contest B 4.6-4.8 Hz, D 1.1-1.2 Hz. From a reviewer on the CPU: the member at d 6, seeds 1 and 2, passes the strict score. K2 was picked after these results, so only held-out seeds could confirm it.

**Test.** The strict score of section 15, unchanged, schedule 3000, seeds 1 to 3.
1. `K2_d12` at d 12.
2. Only after 3 of 3: `K2_d10` (first learned level 6) at d 10.

**Decision.**
- Two or three failures in one step: H2 is refuted at that depth. The line of work ends with the null.
- Exactly one failure in a step: undetermined. The three networks of that step are run again with 80 cues of each kind instead of 20, with the limits unchanged, and that run decides: 3 of 3 or refuted.
- 3 of 3 in both: H2 is supported on development seeds. The next step would be a genome that counts levels from the top, a new spec and held-out seeds.

**Prediction.** 3 of 3 at d 12 with probability 0.65. B 3.5 to 5 Hz, d' 1.5 to 3. The most likely failure is specificity (contest D/B 0.24-0.25).

**What success would not show.** Such a genome is no longer nested: adding a level changes which synapses learn, and the lower levels carry no learned synapse. The claim would be "this learning motif works at any size tested", not "a self-similar circuit keeps learning as it grows". That is a change of the question in section 1 and would be stated with every result.

## 17. Balanced learning and two controls (fixed 2026-12-24, before their runs)

HN, 2026-12-24: connections should be balanced in learning; do what is mathematically justified.

**The argument.** In a nested circuit every level is first the link that recalls and later an in-group level. So every level needs the full coupling w, and the learned in-group input (d-1)w grows without limit. A linear tree model (`balance.py model`) then leaves few ways out:

| Balance | Stable at every depth | Recall kept | Nested |
|---|---|---|---|
| fixed local inhibition, or a fixed amount per level | no, or recall is lost | no | yes |
| learned input per cell held constant | yes | falls as 1/d | yes |
| few in-group levels learn (H2) | yes | yes | no |
| **local inhibition that grows with the learned in-group input** | yes | yes | yes |
| **no loop: learned synapses only from senders to receivers** | yes | yes | yes |

Local inhibition acts on a module's own activity, so it cancels the loop and leaves the link alone. The model has no delays and no spikes; inhibition that follows E cells can start a fast rhythm of its own.

**Seen before these tests.** Everything above; F9 and the link alone on the CPU up to d 6 (seeds 1 to 3; F9 also at d 4 on six other seeds, 1 of 6 strict passes).

```json
{"name":"LinkOnly_d12","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":80,"first_level":11},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9}]}
{"name":"F9","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"S","adex":"E","count":24,"excitatory":true,"i_ext_pA":300},{"name":"R","adex":"E","count":48,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177}],"conns":[{"src":"S","dst":"R","k0":3,"weight_nS":0.1,"plastic":true,"w_max_nS":80},{"src":"PV","dst":"S","k0":5,"rho":0,"weight_nS":9},{"src":"PV","dst":"R","k0":5,"rho":0,"weight_nS":9}]}
{"name":"G274P","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":80},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9},{"src":"E","dst":"PV","k0":24,"rho":0,"weight_nS":0.001}]}
```

**Test 1, link alone.** `LinkOnly_d12` at d 12, strict score, seeds 1 to 3, schedule 3000. 3 of 3: "three in-group levels" is dropped from H2, one learned link is enough. Two or more failures: in-group levels are needed at size. One failure: undetermined. Prediction: 3 of 3.

**Test 2, no loop.** F9, unchanged, at d 12, seeds 21 to 23, schedule 11000 plus the network seed. A network passes with sd ≤ 1 Hz, "alive" and "calm", B ≥ 2 Hz and B ≥ 3 times B before learning. D/B and d' are reported and do not decide, because F9 already fails them at d 4 on new seeds. Only after 3 of 3: d 14 with schedule 12000. Two or more failures in a step end this route; one is undetermined. No tuning. Prediction: no peak of 3-6 Hz in the rate, B 3 to 4 Hz.

**Test 3, balance.** G274P is G274 with 24 local E→PV inputs of 0.001 nS per PV cell. It is trained at d 12 (seeds 1 and 2), frozen, and only this weight is raised to 0.1, 0.3 and 0.6 nS; the PV current is lowered until the PV rate is within 2 % of the first copy. sd over 3 s, then the 20 cues of each kind of the strict schedule.
- **The idea is supported** if one and the same weight gives, in both seeds, sd ≤ 1.5 Hz, B ≥ 2 Hz and |D| ≤ B/3, and the first copy bursts (sd ≥ 3.5 Hz). Then a learning rule for the inhibition is worth writing.
- **It is refuted in this form** if no weight takes the sd to 1.5 Hz in either seed, or if every weight that does leaves B below 2 Hz.
- Anything else is undetermined. d' and the peak above 12 Hz are reported.
- An arm whose PV rate is not matched does not count.
- Prediction: 0.3 nS is enough for the sd; B falls to 2 to 4 Hz. The most likely failure is specificity.

A frozen copy shows what matched inhibition does to weights learned without it. It does not show that a network learns with it.

## 18. Test 4: learning with local inhibition present (fixed 2026-12-24, before its runs)

**Correction of section 17.** "Local inhibition cancels the loop and leaves the link alone" is wrong as written. In the linear model a module with local inhibition of gain g answers a link w with w/(1 + g - (d-1)w). That is w only if g = (d-1)w; any inhibition above that costs recall. "No loop" is stable without being balanced: nothing cancels its learned input, which grows with depth.

**Question.** Does a circuit that learns on every level recall the pair without bursts when local E→PV→E inhibition is present from the first step? If so, is a fixed inhibition enough up to d 14, or must it grow with the learned input?

**Argument.** Let S be the slow gain of a module and P its gain for a 50 ms cue, both with inhibition g. Stability needs (d-1) w S < 1, recall is w P. So a fixed inhibition can move the depth limit, by raising P/S, but not remove it. An inhibitory learning rule is needed only where the fixed one fails by bursts. Vogels' rule on PV→E alone would not help G274: its PV cells get no input, so they cannot follow the E cells.

**Seen before.** Section 17, and a pilot on the CPU: d 5 with 7 more learned inputs inside each module, so 11 learned in-group inputs as at d 12, schedule 3000. "Load" = learned in-group inputs per E cell times w_max/80.

| E→PV (nS) | w_max | load | seeds | sd (Hz) | B (Hz) | d' |
|---|---|---|---|---|---|---|
| 0.3 | 120 | 16.5 | 1, 2, 3 | 1.04, 1.15, 1.08 | 5.4, 11.1, 9.2 | 1.39, 1.40, 0.94 |
| 0.3 | 160 | 22 | 1 | 5.0 | 6.5 | 0.14 |
| 0.3 | 120 | 25.5 | 1 | 5.0 | 9.5 | 0.37 |
| none | 120 | 16.5 | 1 | 6.8 | 16.6 | 0.75 |
| none | 50 | 6.9 | 1 | 1.8 | 6.3 | 1.02 |

w_max 120 and 173 pA come from this pilot and from untrained d 4 networks (matched PV rate). Nothing is tuned further, and the PV current is the same at all depths.

```json
{"name":"H","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":173}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":120},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9},{"src":"E","dst":"PV","k0":24,"rho":0,"weight_nS":0.3}]}
{"name":"H0","seed":1,"b":2,"d":4,"rho":1,"module":[{"name":"E","adex":"E","count":72,"excitatory":true,"i_ext_pA":345},{"name":"PV","adex":"PV","count":9,"excitatory":false,"i_ext_pA":177}],"conns":[{"src":"E","dst":"E","k0":1,"weight_nS":0.1,"plastic":true,"w_max_nS":120},{"src":"PV","dst":"E","k0":5,"rho":0,"weight_nS":9},{"src":"E","dst":"PV","k0":24,"rho":0,"weight_nS":0.001}]}
```

W (section 5, w_max 50, no inhibition) is the rival "weaker weights do the same".

**Runs.** `strict.py` unchanged, network seeds 21 to 23.
1. d 12, schedule 13000: H on three seeds, H0 on seeds 21 and 22.
2. Only if H passes 3 of 3 and the control is valid: d 14, schedule 14000: H, then W, three seeds each.

**A network passes** with sd ≤ 1 Hz, B ≥ 2 Hz and ≥ 3 times B before learning, a lower bound of the gain above 0, d' ≥ 1, "alive" and "calm". D/B and the strict score are reported beside every pass and do not decide: inhibition that is equal in both halves cannot change D/B in the linear model, and D/B lies near its limit in most quiet genomes. A pass means "recalls and tells the pair apart", not "meets the strict score".

**Validity.** H0 has sd ≥ 3.5 Hz in both seeds; else step 1 is undetermined and step 2 is not run. The PV rate before learning (contest score) of H is within 5 % of H0 at the same seed; else H against H0 gets no verdict. Lost spikes: that run once more with a larger `--share`.

**Decision, step 1.**
- H 3 of 3: supported at d 12.
- Two or more failures: refuted in this form, and the route of a fixed inhibition ends. No other weight is tried under this section.
- One failure: undetermined, no step 2.

**Decision, step 2.**
- H 3 of 3: fixed inhibition is enough up to d 14, no learning rule is written for these sizes.
- H fails in two or more networks by sd > 1 Hz (whatever else fails): the inhibition has to grow with the learned input. Only this justifies a change of the kernel.
- Two or more failures of another kind: refuted at d 14, without a case for growing inhibition. One failure: undetermined.
- W is read only if H passes 3 of 3. W fails in two or more: inhibition buys depth that weaker weights do not. W 3 of 3: inhibition is nothing special up to d 14. One failure: undetermined.

**Predictions.** H at d 12: sd 0.1 to 0.5 Hz, B 2.5 to 4 Hz, D/B 0.25 to 0.4; 3 of 3 with a probability of 0.6. H0: sd 5 to 9 Hz, peak at 3 to 4 Hz. H at d 14 (load 19.5, between quiet and bursting in the pilot): 3 of 3 with 0.45; a failure would be by sd. W at d 14: at least two failures with 0.65.

**Limits.** Three development networks per point: 3 of 3 gives a lower 95 % bound of 0.37 for the pass rate. The pilot is small and overstates B. A pass at d 14 does not show "every size"; the argument itself predicts a limit.

## 19. Test 5: is the pair stored but masked by earlier cues? (fixed 2026-12-25, before its runs)

**Standing.** Test 4 stays refuted, whatever comes out here. No weight, current or limit changes. The schedule is slower, so a pass is a weaker claim than test 4 asked for, and every report says so. This is the last test of H: no second rescue.

**Missing in section 18.** Its argument has a slow gain and a cue gain but no resonance. After a cue the E cells are silent for about 200 ms, because their adaptation has grown, and return together after about 350 ms (RESULTS.md, test 4). "sd without cues" does not show this.

**Question.** Does the same frozen network that recalls unreliably with gaps of 100-300 ms recall reliably when at least 1.5 s lie between the cues?

**Seen before.** All of test 4. In it the first cue of its kind in a block is answered cleanly (pooled d' 2.97, chosen after seeing the data), but sham answers still have an sd of 1.1-1.5 Hz 0.9-1.2 s after the last cue of their own group. A pilot on the CPU (2,592 cells with the learned in-group load of d 12, seeds 21, 22, 23, 1) gave with long gaps d' 1.26, 2.79, 0.94, 1.81, with short gaps 1.29, 1.23, 1.54, 0.91, and for networks that learned the same cues with A and B never together -0.12, -0.25, -0.37, 0.72. B was 3-5 Hz in those too, so B ≥ 2 Hz alone does not show that the pair was learned.

**Networks**, all at d 12: H with seeds 1, 2, 3 (H was not run at d 12 with these), and the unpaired control, seeds 1 and 2: H trained for 20 rounds of A, B, C, D, each cue alone with 50 ms between.

**Procedure** (`spacing.py`). Train, freeze, settle for 2 s. Record the sd without cues. Then two continuous runs from that same state, without fresh copies: 20 cues to A, 20 to C and 20 sham, five permuted blocks of 12, the same order in both.
- Long arm: 1500 to 1700 ms from the end of a window to the next onset.
- Short arm: 100 to 300 ms.
- The short arm also on the frozen network from before learning, as the baseline of both arms. The unpaired networks use the baseline of H with the same seed.
- Reported only: the ring, with minus without one cue from the same state. Two runs of a spiking network part for good after any kick, so it gives no settling time.

**An arm of a network passes** by the limits of section 18, unchanged: sd ≤ 1 Hz, B ≥ 2 Hz and ≥ 3 times B before, lower bound of the gain above 0, d' ≥ 1, "alive" and "calm". D/B is reported beside every pass and does not decide.

**Validity.**
- Both unpaired networks have d' < 1 in the long arm. Otherwise the score does not measure the pairing: no verdict. A→B and C→D have the same timing in this control, so its expected d' is 0: the gate catches a faulty score, it is no hard test. Its B and D are reported beside those of H.
- The short arm has d' < 1 in at least two of the three H networks. Otherwise the failure was not reproduced, and nothing is said about its cause. The short arm is not test 4 itself: here the network is frozen, runs on without fresh copies, and has other seeds.
- Lost spikes: that run once more with a larger `--share`.

**Decision.**
- H 3 of 3 in the long arm, both validity points met, d' larger in the long than in the short arm in all three: at d 12 H stores the pair and recalls it from a settled state; in this frozen, continuous protocol, what earlier cues leave behind causes the failure at short gaps. This permits a new section on d 14 with this schedule. It does not permit an inhibitory learning rule.
- H 3 of 3, but the failure is not reproduced or d' does not rise in all three: recall with long gaps is supported, the cause stays open.
- Two or three failures: refuted. Work on learned loops with fixed inhibition ends in this grammar. No other gap is tried.
- One failure: undetermined, no extension.

**Power.** Three independent networks and two controls; the cues are repeats within a network. The standard error of one d' is about 0.25 at 1 and 0.28 at 1.5. The chance of 3 of 3 is about 0.003, 0.13, 0.89 and 0.99 for a true d' of 0.75, 1, 1.5 and 2. A rise in all three by chance has a probability of 1/8. 3 of 3 shows a pass rate above 0.37 (one-sided 95 %).

**Prediction.** 3 of 3 with a probability of 0.6; B 3 to 4 Hz, d' 1.5 to 3.5 in the long and 0.4 to 1.0 in the short arm, D/B 0.25 to 0.45. The most likely failure is a ring that outlasts 1.5 s.

**Cost.** 3 to 4 h on the GPU, cap 6 h; at the cap the finished networks are reported without a verdict.

## 20. Test 6: must inhibition grow while plasticity stays on? (fixed 2026-12-25, before its runs)

**Relation to sections 18 and 19.** Tests 4 and 5 stand. This is no rescue of H, and no outcome is reported as "H passes". No rule and no kernel code changes. Section 18 barred other weights under its own question; here two stronger fixed weights serve only to ask whether a fixed value can do the work of a growing one. The reason is HN's ruling that connections should be balanced in learning, and the finding that the weights are not at rest.

**Question.** One network is read out soon after training (E) and after 8 s more with plasticity on and without cues (L). Does one fixed E→PV weight keep both quiet, recalling and specific? Does L need more inhibition than E can bear? Or does no inhibition bring the pair back in L?

**Seen before.** All results at d 12. On the CPU (5,184 cells, seeds 1 and 2, 6 cues per point): L bursts at 0.3 nS (sd 10-11 Hz), is quiet at 0.9 nS (0.9, 0.8 Hz) with B 2.6 and 4.2 Hz and D/B 0.94 and 0.70; E at 0.9 nS has B 1.2 and 2.0 Hz.

**Networks.** H at d 12, seeds 21, 22, 23, trained as in test 4. L is E plus 8 s with plasticity on and without cues.

**Frozen copies** (`drift.py`), E and L at E→PV 0.3, 0.6 and 0.9 nS.
- For 0.6 and 0.9 nS the PV current is matched once per network, on the untrained network, to its PV rate at 0.3 nS (within 2 %), and used for E and L alike.
- Every copy starts from the untrained state settled for 2 s at its own weight. Only the bytes of E or L are put in, so L does not inherit a burst.
- 2 s to settle, sd over 3 s (after 1 s more, on a copy; the trials start from the state after the 2 s), 24 trials (8 cues to A, 8 to C, 8 sham, two permuted blocks, gaps of 1500 to 1700 ms, schedule seed 17000 + network seed), 1 s without cues, sd over 3 s again. With a first sd above 1 Hz the copy has failed and the cues are skipped.
- Baseline of B: the untrained network at 0.3 nS, same trials.
- One more weight, fixed now: if no weight passes both, and the largest that passes E and the smallest that passes L are neighbours, their geometric mean (0.42 or 0.73 nS) is run on both. No other weight is tried.

**A copy passes** with sd ≤ 1 Hz before and after the cues, B ≥ 2 Hz and ≥ 3 times B before, lower bound of the gain above 0, d' ≥ 1, rates between 0.5 and 30 Hz, an E rate within a factor of 1.5 of the untrained network, and D ≤ B/2. The last limit is new, because d' is almost empty at this size; it is looser than the strict 1/3, which H misses anyway and which is reported beside it.

**Validity.**
- E at 0.3 nS passes in all three networks (test 5 on other seeds). Otherwise no verdict.
- The mean bytes per level of E equal those of test 4 within 0.01. Otherwise no verdict.
- D is the control for the pairing, inside the same quiet network: C and D were cued as often as A and B, never together.
- An unmatched PV current voids that weight, and the network gets no label. Lost spikes: that network once more with a larger `--share`.

**Label of a network.** A: 0.3 nS passes E and L. B: another single weight passes both. C: none passes both, but some weight passes L. D: no weight passes L, and at a weight that E passes L is steady (both sd ≤ 1 Hz, rates in range) but has lost the pair (D > B/2). W: no weight passes L, and it is steady only where E fails too or where it misses another limit. N: L is steady at no weight.

**Decision:** the same label in 3 of 3. For A and B: one weight that passes E and L in all three networks, the smallest if there are several. Anything else is undetermined and not extended.
- **A:** 8 s of plasticity do not break H, no growth is needed at this dose. Next: longer time, not depth.
- **B:** a stronger fixed value does the same work, no growing inhibition. Next, in a new section: a genome with that weight from the first step, on unused seeds.
- **C:** inhibition has to be stronger later than it may be at the start. Next: inhibition that follows the learned input, driven from outside the kernel, against the best fixed weight, with plasticity left on.
- **D:** inhibition can keep the network quiet but not the pair. Work on inhibitory rules stops; the next section is about an E→E rule with a resting point.
- **W:** the inhibition that calms L costs the recall in any case. Nothing follows for the pair or for growing inhibition.
- **N:** local inhibition up to 0.9 nS does not calm L; the E→E rule has to be bounded first.

No outcome alone justifies a change of the kernel.

**Limit.** The weights of L were learned at 0.3 nS, partly during bursts if there are any, so L is harder than what a stronger inhibition from the start would face. This favours C, D and N over B. C is a reason to test growth in a learning network, no proof of it.

**Power.** Three networks: a label in 3 of 3 has a true rate above 0.37 (one-sided 95 %). Within a quiet network the error of B is about 0.05 Hz and that of D/B about 0.03.

**Prediction.** L at 0.3 nS bursts with a probability of 0.8. E has B 3.2, 2.3 and 1.7 Hz at the three weights. Labels: D 0.35, C 0.15, W 0.10, B 0.08, A 0.07, N 0.05, no common label or no verdict 0.20.

**Cost.** 3 to 4 h on the GPU, cap 6 h; at the cap the finished networks are reported without a verdict.

## 21. Test 7: an E→E rule with a resting weight, on the CPU (fixed 2026-12-25, before its runs)

**Relation to test 6.** Independent of it: this section asks whether a rule does what it was derived for, in a small model. When it was written one of the three networks of test 6 was partly read (seed 21: 0.3 nS fails L, 0.6 nS passes E and L). Test 6 keeps its own rules and consequences.

**Why the present rule cannot balance.** Potentiation and depression happen at different events. At rest the in-group trace sum is about 1.4 times larger for potentiation than for depression, in cues 1.02 to 1.04 times. A step below one byte is a step of a whole byte with that probability, and depression at byte 0 is lost, so even without any excess the mean byte grows as the square root of the number of steps. Both links grow, and the unpaired one catches up. Rules in which every spontaneous spike pair moves the weight (depression proportional to the weight, soft bounds) have a resting weight, but the same one for paired and unpaired links.

**Rule.** At a spike of an E cell whose own 20 ms trace, before that spike, is at least 0.2 (one earlier spike at most 32 ms ago, or several a little earlier): dW = h (c min(x_pre, 1) - W), in bytes, with the byte step of the kernel. Nothing happens at presynaptic spikes. h = 0.1, c = 5.
- Both terms belong to the same event, so they cancel at W* = c E[min(x_pre, 1)], whatever the rate: about 3.3 bytes for a partner that fired just before, about 0.05 for one that did not.
- 0 ≤ W ≤ 5 for every history, so no sign change.
- Without cues the gate stays shut. The weight is then held, not pulled back.
- Known price: cues to a group without its partner erase the link into it.

**Seen before.** The rule, the gate, c, the clip and the 60 rounds were chosen on seeds 1, 2, 3, 21, 22 and 23 of the same small model. There, after 60 or more rounds (seeds 1, 3 and 23), the in-group byte was 3.3, sd 0.5-0.7 Hz, B 1.96-3.1 Hz, D/B at most 0.28. Only seed 1 was followed to 32 s; its B there was 1.96 Hz. With frozen uniform bytes: in-group and paired links at 4 give sd 0.85 and 1.09 Hz, at 5 a burst; with the unpaired links raised as well, 3 is quiet and 4 bursts. The margin above 3.3 is therefore small, and smaller if all groups are linked.

**Networks** (`surrogate.py`, `surrogate.c`): 5,184 cells with the learned input of d 12, new seeds 31 to 36, no lane on the GPU. Bytes, voltages and spikes of both rules agree with the code of the study before the first run.

| Arm | Rule | Cues | Rounds | E→PV, PV current | Use |
|---|---|---|---|---|---|
| paired | gated | A+B, C, D | 60 | 0.3 nS, 173 pA | decides |
| unpaired | gated | A, B, C, D | 60 | 0.3 nS, 173 pA | validity |
| additive | present | A+B, C, D | 60 | 0.3 nS, 173 pA | validity |
| stronger | present | A+B, C, D | 20 | 0.6 nS, 161 pA | reported |
| together | gated | all four at once | 60 | 0.3 nS, 173 pA | reported |

A cue is 200 pA for 50 ms, with 50 ms between the cues of a round. A round of the unpaired arm takes 400 ms instead of 300 ms; each group gets the same number of cues.

**Procedure.** Train, then 32 s with plasticity on and without cues. At 1, 8, 16 and 32 s a frozen copy settles for 2 s; sd over 3 s; then 24 cues to A, 24 to C and 24 without current, 1.5 s apart. The same before learning. Reported only, for the paired arm: 60 cues to A alone and 20 to B alone, 0.6 s apart, with plasticity on.

**A paired network passes** if all of these hold:
- sd ≤ 1 Hz at each of the four times;
- in-group byte within a factor of 1.3 of 3.3 at each time;
- in-group, A-B and C-D bytes change by no more than 5 % of the A-B byte after the first readout;
- B, averaged over the four times, ≥ 2 Hz and ≥ 3 times B before; at 32 s its lower bound (one-sided 95 %, 1.65 standard errors) is above 0;
- D ≤ B/2, both averaged over the four times.

B and D are averaged because one readout is noisy (errors of 0.22 to 0.68 Hz with 12 cues, so about 0.15 to 0.5 Hz with 24) and the frozen weights are nearly the same at all four times, which the third limit checks.

**Validity.** Every unpaired network keeps sd ≤ 1 Hz, at each time has an A-B byte and an A→B byte of at most a quarter of the paired network's A-B byte, and its B, averaged over the four times, is at most half that of the paired network with the same seed. In this arm A always comes just before B, which works against the control. The present rule breaks (sd > 1 Hz, or an in-group byte that grows by more than a factor of 1.3 between 1 and 32 s) in at least 5 of 6 networks; otherwise the model does not show the fault that the rule is meant to remove.

**Decision.** Supported: 6 of 6, or 5 of 6 if no paired network fails by its sd. Refuted in this form: 3 or fewer. Else undetermined. Without all six seeds in the three deciding arms there is no verdict. No second set of numbers is tried on these seeds.
- Supported: the rule may be written into the kernel, off by default, old genomes bit-identical, its tests first, reviewed by someone else; then one test at d 12 in a new section. This is a reason to test it at size, no evidence about size.
- Otherwise the kernel is not touched.

**Limits.** One depth. The learned in-group input is W* (d - 1), so with fixed inhibition c would have to fall as 1/(d - 1), and recall with it; constant c needs inhibition that grows with d. That question comes after size. "stronger" is the rival of the rule: if it stays quiet, recalls and keeps C-D low for 32 s, a fixed stronger inhibition does the work without a new rule, and this is said beside the result. It has a third of the cues of the gated arm, because the present rule grows with every cue, so the two arms differ in dose as well as in inhibition.

**Prediction.** Supported 0.6, undetermined 0.2, refuted 0.1, no verdict 0.1. The most likely miss is B below 2 Hz. "stronger": C-D above half of A-B at 32 s, 0.8.

**Cost.** 30 runs of 10 to 25 min on one CPU each.

## 22. Test 8: test 7 again with a baseline that can be measured (fixed 2026-12-25, before its runs)

**Standing.** Test 7 stays undetermined. Its two failures were at the limit B ≥ 3 times B before, where "before" was one readout with an error of 0.3 to 0.6 Hz in a network with a slow rhythm. This section repairs that measurement after seeing it fail, so it is a repeat on new networks, not a second reading of the old ones. The rule, its three numbers, the dose, the inhibition and every other limit are those of section 21. After this test there is no third.

**Networks.** Seeds 41 to 52, not used before. Arms "paired" and "unpaired" of section 21, and "untrained": the same network and rule with 0 rounds. The present rule is not run again; it broke in 6 of 6 networks.

**Two changes.** The present rule and its validity point are dropped, as said above. And "B before" is B of the untrained network with the same seed, averaged over the same four times (1, 8, 16, 32 s) as B after learning. Its error is about 0.2 Hz. The slow rhythm of the untrained network decays over these 32 s, so the average mixes a rhythmic and a calmer state, at the same times as after learning. The limit now binds only if B before exceeds 0.67 Hz, so B ≥ 2 Hz will decide in most networks.

**Decision.** Every network is judged by the limits of section 21 with this baseline. Validity: all 12 unpaired networks meet their limits of section 21, and all 36 runs are there. Supported: at least 10 of 12 pass and no paired network fails by its sd. Refuted in this form: 6 or fewer. Else undetermined. The consequences are those of section 21.

**Power.** In test 7 B had a mean of 2.64 and a sd of 0.51 Hz between networks, so about 0.89 of them lie above 2 Hz. With 0.88 per network, 10 of 12 is reached with a probability of 0.83; with 0.80 it is 0.56 and with 0.75 0.39, and the rate is known from six networks only. 10 of 12 shows a pass rate above 0.56 (one-sided 95 %).

**Prediction.** Supported 0.75, undetermined 0.2, refuted or no verdict 0.05. The most likely miss is B below 2 Hz.

**Cost.** 36 runs of 10 to 25 min on one CPU each.

## 23. Test 9: the rule with a resting weight at 331,776 cells (fixed 2026-12-25, before its runs)

**Standing.** Section 22 allowed the rule into the kernel, off by default, and one test at d 12. This is that test. The small model carried the learned input of d 12 on 5,184 cells; here every level is built.

**Genome.** HG (`genomes/HG.json`): H with `instar_rate` 0.1, `instar_gate` 0.2 and `a_plus` 0.1 * 5 / 255. These are the rule and the numbers of sections 21 and 22 (h 0.1, c 5 bytes, gate 0.2). Inhibition is fixed at 0.3 nS and 173 pA, as in H.

**Networks** (`resting.py`), d 12. Seeds 62, 63, 64 paired (A+B, C, D) and seeds 62, 63 unpaired (A, B, C, D alone), 60 rounds each. None of them was used before in this study. No other run of HG at d 12 comes first. The program was tried at d 4 with seed 61, for errors; that seed is left out here, because part of its wiring returns at d 12.

**Procedure.** 0.6 s to settle, a readout, 60 rounds, then 32 s with plasticity on and without cues, with a readout at 1, 8 and 32 s. A readout is a frozen copy: 2 s to settle, sd over 3 s after 1 s more, then the 24 trials of section 20 (8 cues to A, 8 to C, 8 sham, gaps of 1500 to 1700 ms, schedule seed 17000 + network seed). After the last readout the paired networks get 100 single cues with plasticity on, 25 to each of A, B, C and D in random order, one every 600 ms, 1 s without cues, and one more readout.

**A paired network passes** if all of these hold:
- sd ≤ 1 Hz at 1, 8 and 32 s, and again after the single cues;
- E and PV rates between 0.5 and 30 Hz in all readouts after learning, and the E rate within a factor of 1.5 of that before learning;
- in-group, A-B and C-D bytes at 8 and 32 s within 5 % of the A-B byte of their values at 1 s;
- B, averaged over the three times, ≥ 2 Hz and ≥ 3 times B before learning;
- the lower bound of the gain (section 6) at 32 s above 0;
- |D| ≤ B/2, both averaged over the three times.

One readout before learning is enough here: in test 6 B before was 0.31 to 0.35 Hz in the three networks, with an error of 0.03 to 0.04 Hz, so B ≥ 2 Hz is the limit that decides. "Quiet" refers to the frozen copies; the learning network itself is not recorded between readouts.

**Failures.** A paired network fails if it misses a limit. An unpaired network fails if its sd exceeds 1 Hz in a readout after learning: it carries the same rule and in the small model the same in-group byte, so a burst there counts against the rule and is no broken control.

**Decision**, in this order. Runs of another depth, commit or genome, or with uncommitted code, are not part of the test and are run again.
1. Two or more of the five networks fail: refuted in this form, even if other runs are missing or the control fails.
2. A run is missing or invalid: no verdict.
3. An unpaired network has an A-B byte or an A→B byte above 0.8 (a quarter of 3.3), or a B above 1 Hz: no verdict, because the pairing is then not what is measured.
4. One network fails: undetermined. None fails: supported.

The test is not extended, and no number of the rule is tuned on these networks.

**Runs.** All five from one commit, in a clone of its own, with nothing uncommitted. Each has 4 h. A run that ends early for any reason, the 4 h included, that lost spikes, or that has a voltage that is not finite, is repeated once from the start; after the last two with `--share` 0.5. The files of the first attempt are kept, and the verdict reads the repeat, whatever the first attempt showed. If the repeat has one of these faults too, the network counts as failed if a readout after learning saved by the repeat has an sd above 1 Hz, otherwise as missing.

**What the outcomes mean.**
- Supported: at this size and after this dose, the learned weights stay where training left them for 32 s without cues, and the network stays quiet, recalls the pair and keeps it specific, with fixed inhibition; it also stays quiet after 60 s of single cues. The weights are held because the gate stays shut without cues, not because something pulls them back. The present rule with a smaller dose (20 rounds) burst after 8 s (test 6); it is not run here, so this is a contrast between tests, not within one. The next question is depth, in a new section.
- Refuted, with any failure by sd, rates or drifting weights: the learned excitation is not balanced at this size.
- Refuted only by B, the gain or D: balanced, but too weak or not specific.
- In both cases the rule stays in the kernel as an option that failed here, and the record says so.

**Reported only.** The in-group byte against 3.3, the value in the small model; the A→B byte and the byte of the cross level at each readout; bytes and B after the single cues. Those cues erase links whose receiver is cued without its partner, so B is expected to fall there; that price is known and is no limit.

**What it cannot show.** Another depth: the learned input grows as d - 1 while inhibition is fixed. Longer times than 32 s, noisy input, or many stored pairs. Three networks of one genome: 3 of 3 shows a pass rate above 0.37 (one-sided 95 %).

**Prediction.** Supported 0.65, undetermined 0.1, refuted 0.2, no verdict 0.05. The most likely misses are B below 2 Hz, and a burst after the single cues. H had B 3.1 to 3.6 Hz with bytes of 4.1 to 4.3, so about 2.3 to 2.6 Hz is expected at 3.3. The networks are nearly alike at this size, so they will probably pass or fail together.

**Cost.** About 1.5 h per paired and 1 h per unpaired network on the GPU, 5 GiB of its memory.

### Note during the runs (2026-12-25, after the first two readouts of paired network 62; no rule above is changed)

**What was seen.** Network 62 before learning: sd 1.97 Hz, B 0.86 with an error of 0.82 Hz. At 1 s: sd 0.07 Hz, in-group byte 3.26, B 2.60 with an error of 0.24 Hz, D 0.13 Hz. Nothing else.

**The flaw.** The section says that one readout before learning is enough, from the 0.31 to 0.35 Hz of test 6. That does not carry over. In test 6 the untrained networks were quiet (sd 0.13 to 0.15 Hz); this one has a rhythm near 5 Hz, as the untrained networks of the small model had under this rule. The likely cause, not tested, is that the present rule already moves bytes in the first 0.6 s and the gated rule hardly does (mean byte 0.004). So the limits "B ≥ 3 times B before" and "gain above 0" rest on a noisy number, as in test 7. For network 62 the first of them asks for 2.58 Hz.

**What follows.** The five runs go on, and the verdict is taken by the rules above, whatever this flaw does to it. It can make a network fail by chance, and with a low reading before learning it makes the limit weaker.

**Secondary reading, fixed now.** After the five runs the same networks (seeds 62, 63, 64) are run with 0 rounds, with readouts at 1, 8 and 32 s. B before is then the mean of these three, as in section 22, for both limits; everything else stays. The result is given beside the verdict and called secondary. It does not replace the verdict: if the two differ, a new test on new seeds is needed.

**Longer limit for a repeat of an untrained run (2026-12-26, before any repeat).** Untrained 63 reached the limit of 4 h after its readout at 8 s, on a GPU shared with other jobs. B was -1.05, -1.05 and -1.03 Hz before learning, at 1 s and at 8 s; untrained 62 is finished (0.96, 0.97 and 0.07 Hz). An untrained run that reaches 4 h is repeated once from the start with a limit of 8 h. Only the time limit changes; the first attempt is kept, and the reading uses the repeat.
