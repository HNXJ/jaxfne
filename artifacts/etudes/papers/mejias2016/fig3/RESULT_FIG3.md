# Mejias et al. (2016), Fig. 3: result, 2026-12-24

**The lesson test does not hold as registered.** Three of the five criteria of `CRITERIA_FIG3.md` pass on both routes, one
fails on both, and one is unresolved. Criteria and code were committed before the run (`e3ba4fc9`); receipts in `run/`.

30 trials of 40 s; ratio with a 95 % bootstrap interval; t test:

| Criterion | jaxfne | Authors' equations in NumPy | Outcome |
|---|---|---|---|
| DEEP-GAMMA: L2/3 gamma, deep input 10 over 6 | 0.83 [0.75, 0.92], p 8e-4 | 0.74 [0.66, 0.82], p 5e-6 | passes |
| DEEP-RATE: L2/3E rate, 10 over 6 | 0.825 [0.824, 0.826], p 2e-53 | 0.825 [0.824, 0.826], p 4e-51 | passes |
| DEEP-ALPHA: L5/6 alpha, 10 over 6 | 1.07 [0.96, 1.19], p 0.21 | 1.02 [0.89, 1.17], p 0.73 | **fails** |
| PAC: coupling index over its shifted null, deep input 8 | 1.78 [1.38, 2.16], p 7e-4 | 1.81 [1.42, 2.30], p 1.2e-3 | **unresolved** |
| NULL: gamma, rate and coupling without the interlayer weights | 1.02, 1.00, 1.02 | 1.00, 1.00, 1.10 | passes |

- Deep drive lowers superficial gamma and firing, and only through the connections between the layers.
- The coupling effect has the same size on both routes, and p falls on either side of the 0.001 line. The preferred phase is
  consistent across trials (locking 0.76 and 0.74) and near pi on both; without the connections locking is 0.18 and 0.08.
- The authors' equations fail in the same places as jaxfne, so the failure does not come from the jaxfne engine.

## Notes from review

- Low and high conditions have independent noise, so the pairing in the t test carries no information. It costs degrees of
  freedom and does not bias the test. The coupling index against its own null is a true pair.
- The authors run one trial of 6000 s and invert the deep trace before finding its phase, so their preferred phase is
  shifted by pi against ours. The index is the same.
- jaxfne starts all rates at 1, the authors at random values; the first 5 s are dropped.

`CRITERIA_FIG3_FOLLOWUP.md` changes the input step and the trial length and is scored on fresh seeds.
