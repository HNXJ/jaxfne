# Destexhe (2009), Fig. 7B: result

Unsigned; criteria in `CRITERIA_FIG7B.md` (committed before the run). Rows and score: `fig7b.json`; code `a3931236`.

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
