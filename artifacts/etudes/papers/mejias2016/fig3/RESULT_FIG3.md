# Mejias et al. (2016), Fig. 3: results, 2026-12-24

**Summary.** Stronger deep drive lowers superficial gamma and firing, and superficial gamma follows the phase of deep alpha,
only when the layers are connected. Both routes show this in the follow-up run. The rise of deep alpha is unresolved, and it
does not come from the connections. The lesson test, which needs all five criteria on both routes, does not hold in either run.

## First run (`CRITERIA_FIG3.md`)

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

## Follow-up run (`CRITERIA_FIG3_FOLLOWUP.md`)

Written with the first result known: deep input 4 to 10 instead of 6 to 10, 160 s trials instead of 40 s, fresh seeds,
everything else unchanged. Criteria and code were committed before the run (`a8c32396`); receipts in `run_followup/`.

| Criterion | jaxfne | Authors' equations in NumPy | Outcome |
|---|---|---|---|
| DEEP-GAMMA, 10 over 4 | 0.73 [0.67, 0.79], p 1.3e-7 | 0.76 [0.70, 0.82], p 3.3e-7 | passes |
| DEEP-RATE, 10 over 4 | 0.757 [0.756, 0.757], p 1e-67 | 0.757 [0.756, 0.757], p 3e-68 | passes |
| DEEP-ALPHA, 10 over 4 | 1.32 [1.19, 1.46], p 3.5e-5 | 1.14 [1.05, 1.23], p 3.2e-3 | **unresolved** |
| PAC, deep input 8 | 5.32 [4.49, 6.17], p 5e-11 | 4.99 [4.13, 5.89], p 2e-10 | passes |
| NULL: gamma, rate and coupling without the interlayer weights | 1.04, 1.00, 1.06 | 1.02, 1.00, 1.06 | passes |

- Deep alpha rises on both routes, but only jaxfne passes the 0.001 line.
- Without the interlayer weights deep alpha rises more: 1.58 [1.41, 1.76] in jaxfne and 1.53 [1.43, 1.64] in NumPy, p below
  1e-7 on both. The rise comes from the drive itself, and the connections weaken it. It is no evidence of interaction.
- Preferred phases agree across trials (locking 0.94 and 0.95; 0.12 and 0.31 without the connections).
- The inputs and the length were changed after seeing the first result, so the follow-up stands beside it and does not
  replace it. There is no third choice of inputs or length. The 0.001 line was not adjusted for the second look.
- The follow-up criteria list the readings foreseen before the run. A split between the routes on DEEP-ALPHA was not among
  them; it is unresolved under the rule in `CRITERIA_FIG3.md` for routes that disagree.
