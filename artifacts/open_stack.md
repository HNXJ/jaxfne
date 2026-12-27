# open stack

Anything open right now. Read first at session start, before `todo_stack.md`. One line per item:
`O-n <what is open> | owner | since YYYY-MM-DD | closes when <check>`. Add when it opens, delete when
it closes; at most 30 lines; a line older than 3 days moves to todo or the issue log, or is dropped.
Each line has its todo row, named in the line.

## Owner-Held / Blocked Decisions

- O-ARXIV arXiv preprint upload & 100/100 acceptance for `paper/source_to_field/main.pdf` + `supplement.pdf` (*JaxFNE: A Differentiable Toolbox for Multiscale Neural Modeling and Extracellular Field Simulation*, `v0.5.15` clean-checkout baseline; private-review circulation independent) | Hamm | since 2026-12-10 | closes when Hamm declares 100/100 and approves/uploads to arXiv
- O-DESTEXHE34 (`task-0520-replication-rulings`) Destexhe 2009 Figs. 3 and 4: does the run with two choices the paper leaves open, `counts` wiring (2 and 8 afferents per cell) and a 30 nS start kick (scored: 6 nS), count as a recovery? With both, 18 of 20 networks stay active and 3 of 20 meet the full criteria, so both panels are partial (`etudes/papers/destexhe2009/RESULT_FIGS1_4.md`). HN ruled "fail" until code of the panels is found; this reading was not part of that question. Proposed: keep "fail" and report the partial result beside it | HN | since 2026-12-25, asked 2026-12-27 | closes when HN answers and `etudes/meta/VERDICT_SCALE.md` records it

## Consumer-Ranked Active (0.5.18 — LANSA / LANSA-SCZ / SCZ / Fixation)

*(None — `O-0518-FIELD` closed on `dev`; `LANSA-SCZ`/`SCZ` blocked on Mulvey 2025 `media-2.xlsx`, `Fixation-GLO` has 0 active `jaxfne` blocker.)*

## Deferred (0.5.18 — No Active Consumer Blocker)

- O-0518-AGSDR [Deferred] `agsdr_optax_transform` landed (`185181ad`); optional `aux_updates` wiring in `Model.tune()` deferred until consumer request (`task-0518-agsdr`) | agent | since 2026-12-17 | closes when requested & verified
- O-0518-OPTAX [Deferred] `optax_adamw` & raw `GradientTransformation` landed (`185181ad`); `v0.0.8` handle stubs (`_model_tune.py:483`, `handles.py:526`) & `core.py` slimming deferred (`task-0518-optax`) | agent | since 2026-12-17 | closes when consumer needs `Model.tune()` JIT `lax.scan`
- O-0518-PERF [Deferred] `lax.scan` unroll/batch defaults deferred pending consumer bottleneck (`O1-04`, compiles counted per `Model`, done in `02496d1e`) (`task-0518-perf`) | agent | since 2026-12-17 | closes when equivalence & `G-5` cache tests pass
