# B1 preregistration, amendment 6 (during the scored run, before any N = 1e4 cell)

Status: ruled by Hamm 2026-11-30 (O-B2COST, option "Drop M2 1e4 + E3 1e4"), recorded by the jaxfne agent. The scored
run at 28c8f4d1 holds 91 MEASURED receipts, all at N <= 1e3, plus one stopped receipt kept outside the scored set
(O-B2STOP); no N = 1e4 cell has a scored receipt.

Amends `PREREG_B1_0510.md` (signed 2026-11-06, pinned) together with amendments 1-5 and their errata (pinned, left as
written).

Declared after outcomes were seen: two unscored 100 ms cells at N = 1e4 (28c8f4d1, f32, B 1, full, seed 1; receipts
in `/mnt/e/benchmarks/jaxfne_b2_0510_diag_28c8f4d1/`), taken to cost the run. They are not scored and enter no
ratio.

| Signed or amended text | Amended text |
|---|---|
| "N: 1e2, 1e3, 1e4, 1e5 for M1 and M2" (with amendment 4: N = 1e5 not run) | M2 at N = 1e4 is not run, in jaxfne and in the baselines (Brian2, NEST): every M2 N = 1e4 cell stays in the plan, marked not run with the reason below, and is reported as not run, never as a loss or a result. |
| "Ensemble B: 1, 8, 32 (jaxfne only)" with E3 as amended by amendment 2 (a sequential per-seed loop of `Model.simulate`) | At N = 1e4, B 8 and B 32 are not run (marked as above). E3 at N = 1e4 is not measured; it is not imputed from E1. E3 at N <= 1e3 is unchanged. |

Reasons (observed in the two 100 ms cells unless marked):
- M2 at N = 1e4 leaves the declared regime: mean E rate 1428 Hz in 100 ms, against 6.0 Hz (N = 1e2) and 6.4 Hz
  (N = 1e3) in Stage 1. The lane draws all-to-all weights without N normalization
  (`artifacts/etudes/papers/izhikevich2003/net_reference.py`, `build_network`: S = 0.5 U[0, 1] from E columns,
  -U[0, 1] from I columns), so the summed input grows with N (inferred cause). Its rows would time a saturated
  network.
- E3 under amendment 2 is a sequential loop, so its cost is B runs of E1. Per (model, dtype, recording) at N = 1e4 the
  three batch cells take 6, 14 and 38 runs (warm-up and 5 timed, plus the B-run loop); the E3 loops are 40 of those
  58 run units, and the B 8 and B 32 cells together 52 of 58 (derived from the plan).
- Cost: a 1 s run took about 224 s (M1) and 1700 s (M2) per the 100 ms cells (assumed linear in steps); the plan as
  declared was about 216 h of jaxfne CPU cells plus 64.5 h of baselines (sum of the baseline entries of the run's
  `estimates.json`, sha256 76565ddc; `todo_stack.md` T-87 carries an earlier ~56 h), against about 7 h under this
  amendment.

Unchanged: every N <= 1e3 cell, M1 at N = 1e4 with B 1 (both dtypes, every recording), M3, metrics E1, E2, E4,
seeds, the validity check and its 20% tolerance, the stopping rules, the 72 h cell timeout and the stop threshold.

Receipts: the 91 receipts at 28c8f4d1 stand (O-B2STOP ruling, Hamm 2026-11-30: resume at the stopped cell). The run
resumes at the SHA that carries this amendment; it changes `b1/b1_harness.py` only (`GRID_NOT_RUN`), and the package
`jaxfne/` is the same at both SHAs, checked by `git diff --stat 28c8f4d1 <resume SHA> -- jaxfne/` being empty. The
driver rewrites `grid/plan.json` on resume (72 not-run cells become 132), so the 91 receipts were measured under the
earlier plan; none of them is a cell this amendment marks not run.

`b1/b1_harness.py`: `GRID_NOT_RUN` marks M2 N = 1e4, and `GRID_NOT_RUN_BATCH` marks B > 1 at N = 1e4, in `plan.json`
(`not_run`); the driver skips them, the manifest lists them under `not_run`, and the cell CLI refuses them.
