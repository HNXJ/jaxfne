# open stack

Anything open right now. Read first at session start, before `todo_stack.md`. One line per item:
`O-n <what is open> | owner | since YYYY-MM-DD | closes when <check>`. Add when it opens, delete when
it closes; at most 30 lines; a line older than 3 days moves to todo or the issue log, or is dropped.
Each line has its todo row, named in the line.

## Owner-Held / Blocked Decisions

- O-FIG05 equivalence-gate fig05 frozen PNG stale after disclosed noise-stream change (865e74bb, 2026-09-24); CI Linux informational; G-0 arXiv proceeds under Linux-CI qualification (2026-12-06 D-G0-2) while darwin re-freeze remains open | agent; blocked on Mac access | since 2026-11-15 | closes when `tests/test_equivalence_gate_v20260815.py` passes on darwin after re-freeze (`task-fig05-macos`, `task-mac-validation`)
- O-ARXIV arXiv preprint upload & 100/100 acceptance for `paper/source_to_field/main.pdf` + `supplement.pdf` (*JaxFNE: A Differentiable Toolbox for Multiscale Neural Modeling and Extracellular Field Simulation*, `v0.5.15` clean-checkout baseline; private-review circulation independent) | Hamm | since 2026-12-10 | closes when Hamm declares 100/100 and approves/uploads to arXiv
- O-0518-DOC0510 `G-6` (`<= 2,828`) met at `2,774` files (`40` docs, `7` scripts, `297` unpinned `b2_0510` receipts relocated to `jaxfne-research`); remaining pinned Wave 2 (`32` `artifacts/legacy/`, `26` `artifacts/archive/`, `73` `artifacts/e2/preregistration/`) awaits owner record-relocation policy in `scripts/record_hashes.json` (`72` `artifacts/protocol_*` frozen-cited `KEEP_PINNED`) | Hamm | since 2026-12-17 | closes when owner rules on pinned relocation policy (`task-0518-doc0510`, `G-7`)
- O-0518-JNWB `pyproject.toml:64-67` optional `jnwb>=0.2.20` extra floor decision (`XFER-08`/`XFER-11`) | Hamm | since 2026-12-17 | closes when Hamm approves floor bump (`task-0518-reps`)

## Consumer-Ranked Active (0.5.18 — LANSA / LANSA-SCZ / SCZ / Fixation)

- O-0518-LANSA-ADEX [Rank 1 — LANSA blocker] `jomission/laminar/allen_v1_replica.py:187-217` bypasses `model.simulate` (`53 GB` full-`V` recording at `66,552` cells × `20 s`) via private `jaxfne._construct_adex` + dummy `synthetic_presyn_gain` HDP rule; needs public `record_v=False` / chunked resumable AdEx carry surface | agent | since 2026-12-18 | closes when public chunked/no-`V` AdEx route passes parity & memory tests (`task-0518-perf`)
- O-0518-FIELD [Rank 2 — LANSA E0/E1] Remaining LANSA delta beyond `v0.5.16` `field_spectral`/`ephaptic`: unified self-vs-cross spectral power (`M_L(b)`) & calibrated finite-coherence coupling (`LANSA-SCZ`/`SCZ` has 0 `jaxfne` blocker, blocked on Mulvey 2025 `media-2.xlsx`; `Fixation-GLO` has 0 active `jaxfne` blocker) | agent | since 2026-12-17 | closes when self/cross spectral & calibrated coupling helpers pass conservation/reciprocity/PSD tests (`task-0518-field`)

## Deferred (0.5.18 — No Active Consumer Blocker)

- O-0518-AGSDR [Deferred] `agsdr_optax_transform` landed (`185181ad`); optional `aux_updates` wiring in `Model.tune()` deferred until consumer request (`task-0518-agsdr`) | agent | since 2026-12-17 | closes when requested & verified
- O-0518-OPTAX [Deferred] `optax_adamw` & raw `GradientTransformation` landed (`185181ad`); `v0.0.8` handle stubs (`_model_tune.py:445`, `handles.py:526`) & `core.py` slimming deferred (`task-0518-optax`) | agent | since 2026-12-17 | closes when consumer needs `Model.tune()` JIT `lax.scan`
- O-0518-PERF [Deferred] `lax.scan` unroll/batch defaults & global `compilation_registry` key (`O1-04`, `validation.py:1405`) deferred pending consumer bottleneck (`task-0518-perf`) | agent | since 2026-12-17 | closes when equivalence & `G-5` cache tests pass
- O-0518-REPS [Deferred] `v0.5.18` adaptive replication promotion (`brunel2000` `dt=0.1 ms` `BRU-E2`, `jansenrit1995` `Configuration`, `vogels2011` `4.13 Hz`) (`task-0518-reps`) | agent | since 2026-12-17 | closes when all 3 P6/P3 gaps are resolved/bounded
