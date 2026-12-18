# zhang2025_spatial_predictive: result (P3), status: NOT SCORED

Prereg: `PREREG_P3_v2.md` (pinned). v1 (`PREREG_P3.md`) approved by Hamm 2026-12-18; v2 (1E transcription correction, four values per class) approved by Hamm 2026-12-18 ("approve v2 and run it").

## Status

- Model: `run_zhang2025.py` (lane AdEx sheet; mechanisms M0-M4; ephaptic term from `jaxfne.hdp_rules_ephaptic`). Runs.
- Runner: `run_scoring.py`. Implemented: VR paradigm simulation, naive controls, smoke mode. Not implemented: static paradigm training on ABACG, calibration grid, the per-panel scorer (`score_panels` raises NotImplementedError), calcium proxy, scored output.
- Smoke (seed 0, M3, alpha 0.05, 10 training trials, 2 test trials per condition): evoked C-window population rate 9.0 Hz; wall time 30 s. Spontaneous rate and the other conditions were not yet checked.
- Full-size configuration: N = 400 (320 E, 80 I), 30 presynaptic inputs per neuron, 40 training trials, 6 test trials per condition, seeds 0-2 for calibration, 100-107 for scoring. This is smaller than the PREREG_P3 §6 bound of N = 4,000. The change is a deviation and needs an explicit PREREG v3 before any scored run.
- Scored panels: 0 of 31. Verdicts, replica score and the dashboard row do not exist yet.

## Deviations already known (must be declared before scoring)

1. N = 400 instead of 4,000 (PREREG_P3 §6). Requires PREREG v3.
2. Lane-local AdEx instead of a jaxfne AdEx route (PORT_SPEC §1 expects jaxfne where a route exists).
3. Synaptic depression (M1) and the H state (M2) are implemented in the lane, not through a verified jaxfne route (GAP-1, GAP-2 in PORT_SPEC §5).
4. Regions: the model has one sheet, so the medial, lateral and anterior p-values in the four-value lists cannot be modeled. Under PREREG_P3_v2 §3 each listed p must be satisfied, so those comparisons count as unsatisfied.
5. Figure 2D-type naive controls and the anesthesia condition (S2) are not yet run.

## Not started

Calibration grid (seeds 0-2, rate-range targets only), scored run (seeds 100-107), per-panel scoring, replica score, dashboard row.
