# B1 preregistration, amendment 4 (before any scored run)

Status: ruled by Hamm 2026-11-29 ("B2 ruling: option 1"), recorded by the jaxfne agent. No scored B1 or B2 run exists.

Amends `PREREG_B1_0510.md` (signed 2026-11-06, pinned) together with amendments 1-3 and their errata (pinned, left as
written).

| Signed text | Amended text |
|---|---|
| "N: 1e2, 1e3, 1e4, 1e5 for M1 and M2" | N = 1e5 for M1 and M2 is not run: every dtype, device, batch and recording cell at that N stays in the plan, marked not run with the reason below, and is reported as not run, never as a loss or a result. Every other cell (M1 and M2 at N <= 1e4, M3 at 1, 10, 100) is unchanged. |

Reason (inferred from one timing sample per cell, 100 ms smokes on vlix CPU at harness aed1343e, 2026-11-29; not run
at N = 1e5): from N 1e3 to 1e4, M2 peak RSS grew 1.0 to 16.1 GB and run time ~N², so N = 1e5 needs ~1.6 TB RSS
against 184 GB on the host; M1 run time grew 48x, so an N = 1e5 cell takes 17 h (B 1) to 225 h (B 32).

`b1/b1_harness.py`: `GRID_NOT_RUN` marks those cells in `plan.json` (`not_run`); the driver skips them and the
manifest lists them under `not_run`, not `missing`; a receipt for one is refused.
