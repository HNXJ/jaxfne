# Mazzoni et al. (2015) — P3 Preregistration v2 (signed, method check)

Status: **signed v2 (retrospective, method check)** (HN, `2026-12-25`, recorded in `artifacts/etudes/meta/VERDICT_SCALE.md`), from `prereg/P3_v2_draft.md` (pinned, untouched in `scripts/record_hashes.json`). Original `PREREG_P3.md` stays untouched and pinned.

## Ruling and scope

- **Signed scope:** signed after the runs (`p3_v2/RESULT_P3_V2.md`, `p3_v2/score_p3_v2.json`; held-out seeds `20–24` are consumed) **as a check of our method, not as a replication**.
- **Blocked reference:** Dryad `dryad.j5r51` 3D LFPy ground truth remains `BLOCKED` (`HTTP 401/403`).
- **Preserved residuals:** the `6 ms` RWS lag mismatch and `S-GT1b` distal gamma phase residual stay preserved.
- **Float64 audit:** the recorded `float64_seed20` in `score_p3_v2.json` ran in `float32`; post-hoc `float64` verification (`p3_v2/float64_audit_addendum.json`) gives `rate_rel_diff = 1.748e-03` and `lfp_std_rel_diff = 2.380e-03` (seed `20`).

## Reference

- Draft specification: `artifacts/etudes/papers/mazzoni2015/prereg/P3_v2_draft.md`
- Scored results: `artifacts/etudes/papers/mazzoni2015/p3_v2/RESULT_P3_V2.md`, `artifacts/etudes/papers/mazzoni2015/p3_v2/score_p3_v2.json`
- Verdict ruling: `artifacts/etudes/meta/VERDICT_SCALE.md`
