# zhang2025_spatial_predictive: PREREG v3 (PROPOSED, not approved, not pinned)

Supersedes `PREREG_P3_v2.md` only where listed below. Everything else in v2 stands. Scored execution must not start until Hamm approves this document and it is pinned as `PREREG_P3_v3.md`.

## Changes from v2 (each is a deviation from the standard that the owner must accept or reject)

1. **Network size.** N = 400 (320 E, 80 I) per model mouse instead of N = 4,000 (v2 §6). Reason: the full size makes the lane runs too slow for the 8-mouse, 5-mechanism design within the session budget. Expected effect: smaller population statistics per class; class sizes are about 1/10 of the paper's per-class counts.
2. **Four-value region lists.** Each four-value list (Figures 1E, 1H, 1K, 2B, 2E, 2H, 5B, 5E, 5H; S2C) is scored with the first value as V1, the only region the single-sheet model represents. Values for medial, lateral and anterior are recorded as `unmodeled` and count as not satisfied, exactly as v2 §3 requires for an S rule. A second, diagnostic score that scores only the V1 comparisons is reported beside the verdict, labelled diagnostic and not the replica score.
3. **Effect-size tolerance (E).** v2 §3 requires read-off paper effect sizes that were never recorded in SOURCE_P1. E is not applied; panels use S, Q, N or T only. This removes E from every panel's pass rule.
4. **Panel list.** The 31 panels of v2 §3 are unchanged. Panel 1H compares ctl C-window with ctl D-window (D3 vs D4 responses); panels 2A-2B, 2D-2E, 2G-2H, 3F, 4E, 5A, 5D, 5G use the window mappings listed in `run_scoring.py` (`panel_specs`). These mappings are operationalizations of the paper's text and are declared here.
5. **Anesthesia (S2A, S2B).** The anesthesia condition is the trained network with input gain halved. S2A and S2B use the N rule (no mismatch). S2C is blocked: its six printed p-values have no stated class or region order, so the panel scores 0 (repository rule: fail or not run = 0).
6. **Calibration rule.** Mechanism strengths are chosen by the outcome-blind rule in `run_scoring.py calibrate`: population spontaneous rate in the gray window at most 3 Hz and evoked C-window rate between 3 and 15 Hz on seeds 0-2, choosing the setting closest to 8 Hz. M4 takes the chosen M2 gain and M3 strength. No panel statistic enters calibration.
7. **Trials.** 40 training trials and 6 test trials per condition (unchanged from v2 §5); the smoke criterion in v2 §5 (C3 response change < 10% over the last 10 training trials) is checked on seeds 0-2 before the scored run.

## What is not changed

Held-out scoring seeds 100-107; calibration seeds 0-2; p < 0.05 threshold; paired two-sided t-tests across model mice with n equal to the paper's panel n; no multiple-comparison correction; pass = 1, partial = 0.5, fail = 0; replica = mean over the 31 panels.

## Open for owner decision

- Accept or reject changes 1-3. Change 1 and change 2 each change which comparisons can be satisfied; reject either and the run waits for resources or a region-resolved model.
- Approve pinning of v3 as `PREREG_P3_v3.md`.
