# Mejias et al. (2016) — P3 Preregistration v2 (signed, scoped)

Status: **signed v2 (retrospective, scoped)** (HN, `2026-12-25`, recorded in `artifacts/etudes/meta/VERDICT_SCALE.md`), from `prereg/P3_v2_draft.md` (pinned, untouched in `scripts/record_hashes.json`). Original `PREREG_P3.md` stays untouched and pinned.

## Ruling and scope

- **Signed scope:** two-area model only, signed after the runs (`p3_v2/RESULT_P3_V2.md`, `p3_v2/score_p3_v2.json`; held-out seeds `20–24` are consumed).
- **Out of scope:** the 30-area model stays not run (inter-area distances missing; `core-nets.org` login-walled).
- **Known weak point:** gamma effect `-0.0443` at seed `101`.
- **Float64 audit:** the recorded `0.0` in `score_p3_v2.json` was vacuous (ran in `float32`); post-hoc `float64` verification (`p3_v2/float64_audit_addendum.json`) gives `v1_l23_mean` relative differences of `3.068e-09` (seed `20`) and `3.278e-09` (seed `100`).

## Reference

- Draft specification: `artifacts/etudes/papers/mejias2016/prereg/P3_v2_draft.md`
- Scored results: `artifacts/etudes/papers/mejias2016/p3_v2/RESULT_P3_V2.md`, `artifacts/etudes/papers/mejias2016/p3_v2/score_p3_v2.json`
- Verdict ruling: `artifacts/etudes/meta/VERDICT_SCALE.md`
