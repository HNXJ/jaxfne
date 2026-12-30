# RESULT_P3_V2 — Mazzoni et al. (2015) Held-Out Evaluation (Seeds 20–24)

**Verdict:** `surrogate-cable PASS; Dryad physical reference BLOCKED` · **Git SHA:** `55e4d2c3d858cc2249fa12a5a1d9e50f74bf8545` · **Elapsed:** `40.04 s`

- `MAZ-P3-V2-CABLE-SEED`: `True` (`5/5`)
- `MAZ-P3-V2-CABLE-AGG`: `True` (`R^2`: `S_GT1a=0.9822`, `S_GT1b=0.8088`, `M_GT1=0.9819`; `lif_dt_ratio=1.0064`)
- `MAZ-P3-V2-DRYAD`: `BLOCKED` (Dryad `dryad.j5r51` HTTP `401/403`)

**Provenance:** Held-out seeds `20–24` are **consumed** (do not treat as fresh in future protocol revisions). Original `eb04756c` receipt preserved at `3cb3e2596870d72b2964b308334a1efbd1347298`; `eb04756c..55e4d2c3` changed execution mechanics only. Note: `float64_seed20` in `score_p3_v2.json` ran in `float32` (`RuntimeConfiguration` default); post-hoc true `float64` verification (`float64_audit_addendum.json`, `dtype="float64"`) confirms `rate_rel_diff = 1.748e-03` and `lfp_std_rel_diff = 2.380e-03` (seed 20). Note: `prereg/P3_v2_draft.md` named seeds `10–14`, while the executed and retrospectively signed runs used seeds `20–24`.
