# Destexhe (2009), Fig. 7B: result

**Do 5 % rebound-bursting (LTS) cells keep a cortical network of 500 cells active? Yes for its irregular activity over
the 5 s that were run, on 29 of 40 new seeds against 0 of 40 without them; the CV is above the paper's. The first design,
which scored any firing, failed (S1 by one seed, S2 by two, and S4), and the second was written after seeing it.**

Overall reading for the lesson on small networks (Figs. 7 and 9): partly. The registered survival rule failed, the
follow-up holds with a condition, and Figs. 7A and 9 are not run.

Both designs are unsigned. Criteria: `CRITERIA_FIG7B.md` and `CRITERIA_FIG7B_FOLLOWUP.md`, each committed before its run.
Rows and scores: `fig7b.json` (code `a3931236`) and `fig7b_followup.json` (code `c5c16461`).

## Follow-up: holds with a condition

Sustained: firing at 5 s, and over the last 2 s a CV above 1 and a correlation below 0.1 (the paper's limits). 40 seeds.
The kick is a new random draw at 0.05 ms.

| Network | Step | Sustained | Firing regularly at 5 s | Silent by 5 s |
|---|---|---|---|---|
| No LTS | 0.1 ms | 0 | 6 | 34 |
| 5 % that only lose spike-triggered adaptation | 0.1 ms | 0 | 6 | 34 |
| 5 % LTS | 0.1 ms | 29 | 9 | 2 |
| No LTS | 0.05 ms | 0 | 5 | 35 |
| 5 % LTS | 0.05 ms | 26 | 9 | 5 |

| Rule | Got | |
|---|---|---|
| F1 LTS against no LTS | 29 seeds gained, 0 lost, p = 2e-9 | pass |
| F2 LTS against cells that only lose adaptation | 29 gained, 0 lost, p = 2e-9 | pass |
| F3 F1 at a step of 0.05 ms | 26 gained, 0 lost, p = 1.5e-8 | pass |
| F4 more than half with LTS, fewer than half without | 29 and 0 of 40 | pass |
| F5 CV within 10 % of 2.07; correlation 0 to 0.1; 50 to 5000 ms | median CV 2.58; correlation 0.04 | fail |

- F5 is the condition. The sustained networks have a CV from 1.97 to 3.80 (middle half 2.31 to 2.79). The paper's 2.07
  comes from one network and lies inside this range, near its low end. This window includes the start of the activity.
  Over the last 2 s, not scored, the same networks have a median CV of 2.32 (1.75 to 2.73), still above the limit of 2.28.
  Over all 38 LTS networks firing at 5 s the two medians are 2.45 and 2.18. Neither the script nor the source record
  gives a window for the paper's value, so the window is a possible cause, not a shown one.
- The kick reaches 100 of the 500 cells (20 %), as in the authors' script; the paper's text says 2 to 10 %. No other kick
  was scored. The paper also says (section 2.3) that other kicks were tried where activity was unstable, so its one network
  is not a success rate to compare with 29 of 40.
- Survival time on these seeds, not scored: at 0.1 ms LTS networks outlast those without in 34 of 40 seeds, with 6 ties
  (85 %, under the 90 % the first design asked for). At 0.05 ms it is 33 longer, 2 ties and 5 shorter; in four of the 5
  (seeds 302, 309, 336, 337) the LTS network dies first, by 0.3 to 1.9 s, and in seed 321 both are still firing.
- F1 to F4 were expected to pass from the first run (see the criteria).
- Without LTS cells the median network goes silent 1.0 s after the start.
- 9 of 40 LTS networks settle into regular firing, as do 6 networks without LTS cells. This state is
  not among the claims recorded for the figure (`SOURCE_P1.md`).
- In the sustained networks excitatory cells fire at a median of 36 Hz and inhibitory cells at 41 Hz.
- F2 does not show that rebound is the cause: the two arms differ in a, and a larger a also strengthens adaptation below
  threshold.

## First design: fails

| Rule | Needed | Got | |
|---|---|---|---|
| S1 LTS outlives no LTS | 9 of 10 seeds | 8, with 2 ties | fail |
| S2 LTS outlives cells that only lose adaptation | 9 of 10 | 7, 1 shorter, 2 ties | fail |
| S3 alive at 5 s | LTS at least 8, no LTS at most 2 | 8 and 2 | pass |
| S4 CV within 10 % of 2.07; correlation 0 to 0.1 | 1.86 to 2.28 | CV 2.30; correlation 0.03 | fail |

Survival time in ms (5000 is the end of the run):

| Seed | 201 | 202 | 203 | 204 | 205 | 206 | 207 | 208 | 209 | 210 |
|---|---|---|---|---|---|---|---|---|---|---|
| No LTS | 461 | 2020 | 1734 | 5000 | 1258 | 5000 | 746 | 178 | 887 | 950 |
| 5 % LTS | 5000 | 5000 | 5000 | 5000 | 5000 | 5000 | 5000 | 453 | 5000 | 1121 |
| 5 % without adaptation | 285 | 4861 | 2309 | 569 | 2198 | 5000 | 1578 | 496 | 5000 | 628 |

- No seed survived for less time with LTS cells than without.
- S1 fails through the two ties, where both networks reach the end of the run. In both, the network without LTS
  cells fires regularly (CV 0.17 in seed 204 and 0.12 in seed 206), which is not the state the paper describes. The rule
  scored any firing.
- In seed 206 the LTS network is regular as well (CV 0.12).
- At a step of 0.05 ms, LTS outlives no LTS in 8 of 10 seeds, again with 2 ties. LTS
  networks are alive at 5 s in 10 of 10 seeds there, against 8 of 10. Single networks change: without LTS cells, seeds
  204 and 206 die within 1 s and seeds 202 and 209 last to the end. The kick is a new random draw at that step, so
  these changes cannot be put down to the step alone.
- Marked cells per seed: 22, 22, 19, 24, 23, 18, 20, 18, 19, 16. In the LTS networks alive at 5 s, excitatory cells fire
  at 24 to 64 Hz and inhibitory cells at 32 to 62 Hz.
- The third arm differs from the LTS arm in one parameter, a (1 against 20 nS). A larger a gives rebound bursts and also
  stronger adaptation below threshold, so this comparison cannot show which of the two matters.

## Differences from the authors' script

- Refractory period 2.5 ms (script 2.6 ms) and explicit Euler steps (its NEURON backend is implicit). The random draws
  differ, so no single network is the authors'.
- A reviewer's separate NumPy version, on 40 other networks at 0.1 ms, gave 28 sustained with LTS cells and 0 without; with
  a kick inside the paper's 2 to 10 % it gave 27 and 0, and with the script's refractory period or an implicit step 26 to
  28 and 0. These are unscored checks and that code was not kept.
