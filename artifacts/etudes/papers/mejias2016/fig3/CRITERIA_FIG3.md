# Mejias et al. (2016), Fig. 3: criteria, written before any run of this figure

- **Status:** draft, unsigned. Written 2026-12-24. A pass is evidence for the paper's main lesson, not a signed verdict.
- **Question:** in one cortical area, does stronger drive to the deep layer lower superficial gamma and firing and raise
  deep alpha, and does the deep alpha phase set the strength of superficial gamma?
- **Source:** Fig. 3B and 3C, their caption and text (doi:10.1126/sciadv.1601335); the authors' `Matlab/fig3`
  (`main.m`, `parameters.m`, `trial.m`, `analysis.m`, `pacdata.m`) in `OpenSourceBrain/MejiasEtAl2016`, commit
  `06ff50f06f152aec759bd04beb9afbc2984baa42`.

## Setup

- One area: an E and an I rate unit in L2/3 and in L5/6, with the authors' local weights, time constants and noise. Between
  the layers: L2/3E to L5/6E 1, L5/6E to L2/3I 0.75.
- Input to L2/3E is 6 (the authors' `main.m`). Input to L5/6E is 6 or 10 for Fig. 3C and 8 for Fig. 3B. The paper does not
  print the inputs of Fig. 3C; 6 to 10 is the step of the older unsigned draft `prereg/P3_v2_draft.md` (MEJ-R2).
- 30 trials per condition of 40 s, dt 0.2 ms, first 5 s dropped. Low, high and coupling conditions have independent noise.
- Gamma and alpha: the highest local peak of the periodogram of the E rate, above 30 Hz in L2/3 and above 3 Hz in L5/6.
- Coupling index: phase of L5/6E between 7 and 12 Hz (the authors' band), amplitude of L2/3E between 30 and 60 Hz, both by
  zero-phase third-order Butterworth filters and the Hilbert transform; the normalized Kullback-Leibler distance of mean
  amplitude over 18 phase bins from uniform (Tort et al. 2010). The null of a trial is the mean index over 20 circular shifts
  of the phase by 2 s to T - 2 s.

## Criteria (scored on each route)

| Id | Passes when |
|---|---|
| DEEP-GAMMA | L2/3 gamma peak power is lower at deep input 10 than at 6, paired t, p < 0.001 |
| DEEP-RATE | mean L2/3E rate is lower at 10 than at 6, p < 0.001 |
| DEEP-ALPHA | L5/6 alpha peak power is higher at 10 than at 6, p < 0.001 |
| PAC | the coupling index exceeds its shifted null at deep input 8, paired t, p < 0.001 |
| NULL | with the weights between the layers set to 0, L2/3 gamma power, L2/3E rate and the coupling index show no such difference (each p >= 0.001) |

DEEP-ALPHA can hold without the connections, because the input drives L5/6 directly; it is reported for both.

The lesson test holds when all five pass on jaxfne and on the NumPy transcription (`fig4/authors_port.py`, no shared code
with jaxfne). If the routes disagree on a criterion, that criterion is unresolved. Ratios with 95 % bootstrap intervals are
reported whatever the outcome. The authors show coupling as a spectrogram locked to alpha peaks, not as an index.

## Known departures of the jaxfne route

Rates are held at or above 0 (the authors' code has no floor); random numbers differ.
