# RESULT_P3_V2 — Mejias et al. (2016) Held-Out Evaluation (Seeds 20–24)

**Verdict:** `local-two-area PASS; 30-area BLOCKED` · **Git SHA:** `55e4d2c3d858cc2249fa12a5a1d9e50f74bf8545` · **Elapsed:** `12.31 s`

- `MEJ-P3-V2-FINITE`: `True` (`float64` rel diff `0.000e+00`)
- `MEJ-P3-V2-VAR-STABLE`: `True`
- `MEJ-P3-V2-SEED-LEVEL`: `True` (`5/5`)
- `MEJ-P3-V2-AGGREGATE`: `True` (`mean_dai_gamma=0.3565`, `mean_dai_alpha=-0.4712`, `mean_mdai=0.4139`)
- `MEJ-P3-V2-30AREA`: `BLOCKED` (30-area `core-nets.org` remains login-walled)

**Provenance:** Held-out seeds `20–24` are **consumed** (do not treat as fresh in future protocol revisions). Original `eb04756c` receipt preserved at `3cb3e2596870d72b2964b308334a1efbd1347298`; `eb04756c..55e4d2c3` changed execution mechanics only. Note: `float64_seed20` in `score_p3_v2.json` ran in `float32` (`RuntimeConfiguration` default); post-hoc true `float64` verification (`float64_audit_addendum.json`, `dtype="float64"`) confirms `v1_l23_mean` rel diff `3.068e-09` (seed 20) and `3.278e-09` (seed 100). Note: `prereg/P3_v2_draft.md` named seeds `10–14`, while the executed and retrospectively signed runs used seeds `20–24`.
