# Mejias et al. (2016), Fig. 4: criteria, written before any run

- **Status:** draft, unsigned. Written 2026-12-24, before the first simulation of this figure in the tree. A pass is
  evidence for the paper's main lesson, not a signed replication verdict. The unsigned draft `prereg/P3_v2_draft.md`
  and its seeds 10-14 are not used.
- **Question:** does driving the lower area raise gamma in the higher one, and does driving the higher area lower
  gamma and raise alpha in the lower one? This is the causal form of "feedforward in gamma, feedback in alpha".
- **Source:** Fig. 4 and its caption (doi:10.1126/sciadv.1601335); the authors' code `Matlab/fig4/{a,b}` in
  `OpenSourceBrain/MejiasEtAl2016`, commit `06ff50f06f152aec759bd04beb9afbc2984baa42`.

## Protocol (the authors' values)

- Two areas (V1, V4), each with an E and an I rate unit in L2/3 and in L5/6. Local and interlaminar weights and time
  constants as in `mejias2016_api.build_mejias_original_rate_spec`. Noise 0.3 (L2/3) and 0.45 (L5/6).
- Interareal weights of Fig. 4, which differ from the Fig. 5 builder: V1 L2/3E to V4 L2/3E 1; V4 L5/6E to V1 L2/3E 0.1,
  L5/6E 0.9, L2/3I 0.5, L5/6I 0.5.
- **FF** (Fig. 4A-C): E background 2 (L2/3) and 4 (L5/6) in both areas; stimulation adds 15 to both E units of V1; read V4.
- **FB** (Fig. 4D-F): E background 1 everywhere; stimulation adds 15 to both E units of V4; read V1.
- 40 s per trial, dt 0.2 ms, first 5 s dropped, 30 trials per condition, independent noise in rest and stimulation
  (seeds 1000-1029 and 2000-2029).
- Statistic per trial: the highest local peak of the periodogram of the E rate, above 30 Hz in L2/3 (gamma) and above
  3 Hz in L5/6 (alpha). Test: paired t over the 30 trials, two-sided, as in the authors' script.

## Criteria (jaxfne route)

| Id | Passes when |
|---|---|
| FF-GAMMA | V4 L2/3 gamma peak power is higher under stimulation, p < 0.001 |
| FB-GAMMA | V1 L2/3 gamma peak power is lower under stimulation, p < 0.001 |
| FB-ALPHA | V1 L5/6 alpha peak power is higher under stimulation, p < 0.001 |
| NULL | with the interareal weights set to 0 and everything else unchanged, none of the three contrasts reaches p < 0.001 |

The lesson test holds when all four pass. NULL is needed: without it, a difference could come from the seeds or the
analysis. Effect sizes (ratio of means, with a 95 % bootstrap interval) are reported whatever the outcome.

Reported, not gated: V4 L5/6 alpha under FF (the paper finds a small decrease, not significant).

## Independent check

`authors_port.py` is a plain NumPy transcription of the authors' `trial.m`, sharing no code with jaxfne. The same four
criteria are scored on it. If the two routes disagree on any criterion, the result is "unresolved", not a pass.

## Known departures of the jaxfne route

Rates are floored at 0 (the authors' code has no floor); random numbers differ; the interareal delay is one step of
0.2 ms, equal to the authors' use of the previous step.
