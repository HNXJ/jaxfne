# open stack

Anything open right now. Read first at session start, before `todo_stack.md`. One line per item:
`O-n <what is open> | owner | since YYYY-MM-DD | closes when <check>`. Add when it opens, delete when
it closes; at most 30 lines; a line older than 3 days moves to todo or the issue log, or is dropped.
Each line has its todo row, named in the line.

## Owner-Held / Blocked Decisions

- O-FIG05 equivalence-gate fig05 frozen PNG stale after disclosed noise-stream change (865e74bb, 2026-09-24); CI Linux informational; G-0 arXiv proceeds under Linux-CI qualification (2026-12-06 D-G0-2) while darwin re-freeze remains open | agent; blocked on Mac access | since 2026-11-15 | closes when `tests/test_equivalence_gate_v20260815.py` passes on darwin after re-freeze (`task-fig05-macos`, `task-mac-validation`)
- O-ARXIV arXiv preprint upload & 100/100 acceptance for `paper/source_to_field/main.pdf` + `supplement.pdf` (*JaxFNE: A Differentiable Toolbox for Multiscale Neural Modeling and Extracellular Field Simulation*, `v0.5.15` clean-checkout baseline; private-review circulation independent) | Hamm | since 2026-12-10 | closes when Hamm declares 100/100 and approves/uploads to arXiv
- O-0518-DOC0510 `G-6` (`<= 2,828`) met at `2,774` files (2026-12-18: `40` pre-`0.5.10` docs, `7` dead scripts, `297` unpinned `b2_0510` receipts relocated to `jaxfne-research`); remaining pinned Wave 2 (`32` `artifacts/legacy/` incl. `2+1` legacy skills, `26` `artifacts/archive/`, `73` `artifacts/e2/preregistration/`) requires owner record-relocation policy in `scripts/record_hashes.json` (`72` `artifacts/protocol_*` frozen-cited `KEEP_PINNED`) | Hamm | since 2026-12-17 | closes when owner rules on pinned relocation policy (`task-0518-doc0510`, `G-7`)
- O-0518-JNWB `pyproject.toml:64-67` optional `jnwb>=0.2.20` extra floor decision (`XFER-08`/`XFER-11`) | Hamm | since 2026-12-17 | closes when Hamm approves floor bump (`task-0518-reps`)

## Active Agent-Actionable (0.5.18)

- O-0518-OPTAX `optax_adamw` & raw `optax.GradientTransformation` dispatch landed (`185181ad`); `v0.0.8` no-loop handle stubs (`_model_tune.py:445`, `handles.py:526`) and `core.py` slimming remain | agent | since 2026-12-17 | closes when `Model.tune()` JIT `lax.scan` loop replaces no-loop stubs & parity tests pass (`task-0518-optax`)
- O-0518-AGSDR `agsdr_optax_transform` & `AGSDRStatsState` (`AGSDR-V/MV/C/B/H/W/X`, `adaptive_kr`, `alpha=1` identity) landed (`185181ad`); optional `aux_updates` wiring in `Model.tune()` remains | agent | since 2026-12-17 | closes when `aux_updates` wiring (if needed) and Optax/AGSDR tests pass (`task-0518-agsdr`)
- O-0518-PERF Pure-JAX `lax.scan` unroll/nested-binning & batched-workload (`B=16,64`, small-`N` CPU/GPU crossover) ergonomics + global `compilation_registry` key gap (`O1-04`, `jaxfne/validation.py:1405`) exposed by `jaxfne-research` & `1000 ms` benchmarks | agent | since 2026-12-17 | closes when `compilation_registry` key & scan/batch defaults pass equivalence & `G-5` cache tests (`task-0518-perf`)
- O-0518-FIELD Remaining LANSA/SCZ delta beyond `v0.5.16` `field_spectral`/`ephaptic`: unified self-vs-cross spectral power (`M_L(b)`), calibrated finite-coherence coupling, and biological-density population-conservation helpers | agent | since 2026-12-17 | closes when self/cross spectral & calibrated coupling helpers pass conservation/reciprocity/PSD tests (`task-0518-field`)
- O-0518-REPS `v0.5.18` adaptive replication promotion (`brunel2000` `dt=0.1 ms` `BRU-E2`, `jansenrit1995` `Configuration` registration, `vogels2011` `4.13 Hz` full-scale check) | agent | since 2026-12-17 | closes when all 3 P6/P3 gaps are resolved/bounded (`task-0518-reps`)
