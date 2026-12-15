# open stack

Anything open right now. Read first at session start, before `todo_stack.md`. One line per item:
`O-n <what is open> | owner | since YYYY-MM-DD | closes when <check>`. Add when it opens, delete when
it closes; at most 30 lines; a line older than 3 days moves to todo or the issue log, or is dropped.
Each line has its todo row, named in the line.

## 0.5.13 (Paper/Mac-blocked)

- O-FIG05 equivalence-gate fig05 frozen PNG stale after disclosed noise-stream change (865e74bb, 2026-09-24); CI Linux informational; G-0 arXiv proceeds under Linux-CI qualification (2026-12-06 D-G0-2) while darwin re-freeze remains open | agent; blocked on Mac access | since 2026-11-15 | closes when `tests/test_equivalence_gate_v20260815.py` passes on darwin after re-freeze (T-FIG05, T-MAC)

## Release & Preprint (owner decisions)

- O-V0515 `v0.5.15` Stage B release authorization (tag `v0.5.15`, `main` promotion, PyPI publish; qualified on `dev`, decision packet `artifacts/release/v0_5_15_owner_decision_packet.md`) | Hamm | since 2026-12-11 | closes when Hamm authorizes Stage B SHA and release completes
- O-ARXIV arXiv preprint upload & 100/100 acceptance for `paper/source_to_field/main.pdf` + `supplement.pdf` (*JaxFNE: A Differentiable Toolbox for Multiscale Neural Modeling and Extracellular Field Simulation*, `v0.5.15` clean-checkout baseline; private-review circulation independent) | Hamm | since 2026-12-10 | closes when Hamm declares 100/100 and approves/uploads to arXiv
