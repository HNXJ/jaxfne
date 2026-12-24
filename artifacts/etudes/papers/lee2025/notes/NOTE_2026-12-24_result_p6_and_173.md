# Note 2026-12-24: RESULT_P6 page corrected to its receipt; the 173 count

Status: correction. `p6/score_p6.json` is the receipt and is unchanged.

**1. The page did not match the receipt.** `p6/RESULT_P6.md` (and the P6 row of `p6/LEDGER.md`) quoted the
Stage-1 numbers of a different run. Both are now set to `score_p6.json` (`stage1_hebbian_pc`, seed 0,
80 epochs, lr 0.02, unseen test set):

| Quantity | Page before | Receipt |
|---|---|---|
| Unseen MSE, Hebbian | 0.03058 | 0.03731 |
| Unseen MSE, shuffled | 0.03825 | 0.04047 |
| Unseen MSE, null (lr 0) | 0.03855 | 0.04092 |
| PV off, change from control | +4.26e-7 | +0.00121 (MSE 0.03852) |
| SST off, change from control | +0.00681 (MSE 0.03739) | +0.01025 (MSE 0.04757) |
| VIP off, change from control | +0.01372 (MSE 0.04429) | +0.01227 (MSE 0.04959) |

The ordering the page stated (Hebbian below shuffled below null; VIP and SST off worse than PV off) holds in the
receipt as well. The earlier numbers match no receipt in the tree (they come from some other run).

**2. 173 of 512 is a misreading of the paper's count.** The paper (`paper_lines.txt` lines 634-635) varies 512
connectivities and 64 input patterns, 32,768 combinations. It then says (lines 636-640): "This search yielded
173 successful combinations, each consisting of a within-circuit connectivity pattern and two input patterns for
positive and negative prediction errors (Fig 7C)." The 173 is a count of (connectivity, pattern pair) triples out
of 32,768 combinations, not of connectivities out of 512. This tree counts 141 or 132 connectivities out of 512
that admit both error signs, and 1,836 or 2,494 triples (`CALIBRATION.md`, "Observed Stage-0 Motif Search"),
about ten times 173; the exact search at the authors' settings gives 78 universal circuits (`score_p6.json`,
`cocopc_exact_stage0`). Falling inside the range [135, 215] therefore does not show a match, and "173/512"
in `RESULT_P6.md`, `LEDGER.md` and `CALIBRATION.md` is to be read as the paper's count of triples.
