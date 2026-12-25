# Note 2026-12-24: the float64 control in the P3 v2 receipt ran in float32

Status: correction of reading. `score_p3_v2.json` and its criteria are unchanged.

`p3_v2/score_p3_v2.json` records `float64_seed20` with `dtype: "float32"` and `float64_rel_diff: 0.0`. The
runner switched on `jax.enable_x64()` but left both dtype settings at their float32 default, so the control compared
float32 with float32, and the criterion `MEJ-P3-V2-FINITE` passed on a vacuous zero. A true float64 run
(`float64_audit_addendum.json`, `jax.enable_x64()` plus `dtype="float64"`) gives a relative difference in the
seed 20 `v1_l23_mean` of 3.07e-9 (3.28e-9 on seed 100). The criterion would still pass, since it asks for less
than 1e-3.

Where the old number is quoted: `p6/LEDGER.md` row `MEJ-P3-V2-LOCAL` (corrected there with a pointer to this
note), `dashboard/models/mejias2016.md` (corrected), and `p3_v2/RESULT_P3_V2.md` (written by the runner; left
as recorded, read it with this note).

Runner fix: `run_p3_v2.py` now runs the float64 control with `dtype="float64"` on both the model and the
`Simulation` runtime (the simulation's setting decides the realized dtype of the recorded array; the model's alone
does not) and computes the difference through `float64_rel_diff`, which refuses a row whose realized array dtype is
not float64. The receipts were not regenerated.

`artifacts/etudes/meta/REPLICATIONS.md` listed this paper as stage P2 in the queue; it now names the P3 v2
local result (unsigned preregistration; 30-area part open).
