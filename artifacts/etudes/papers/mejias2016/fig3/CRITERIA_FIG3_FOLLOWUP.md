# Mejias et al. (2016), Fig. 3: follow-up criteria, written after the first result and before this run

- **Status:** draft, unsigned. Written 2026-12-24, with the result of `CRITERIA_FIG3.md` known.
- **Why:** in the first run DEEP-ALPHA failed on both routes and PAC was unresolved (p 0.0007 on jaxfne, 0.0012 on the
  NumPy transcription, with the same effect size). The transcription of the authors' equations fails in the same places, so
  the setup is the first suspect, not jaxfne. Two choices of the first run depart from the authors' `main.m`.

| Choice | First run | This run | Ground |
|---|---|---|---|
| Deep input, low and high | 6 and 10 | 4 and 10 | the comment `%4,10` on the input line of `main.m`; that it refers to Fig. 3C is an inference |
| Trial length | 40 s | 160 s | the authors simulate 6000 s |

Everything else is as in `CRITERIA_FIG3.md`: 30 trials, the same estimators, tests, threshold (p < 0.001), arms and five
criteria. Seeds are fresh. The deep input for coupling stays 8.

## Reading

- The five criteria pass on both routes: the lesson test holds with the condition that it needs the input step 4 to 10 and
  longer trials. The first result stays beside it.
- DEEP-ALPHA fails again: the paper's rise of deep alpha is not shown by this circuit at these inputs.
- DEEP-ALPHA passes without the interlayer weights too: the rise comes from the drive itself, not from the interaction.
- There is no third choice of inputs or length for these criteria.
