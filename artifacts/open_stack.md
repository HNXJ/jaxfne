# open stack

Anything open right now. Read first at session start, before `todo_stack.md`. One line per item:
`O-n <what is open> | owner | since YYYY-MM-DD | closes when <check>`. Add when it opens, delete when
it closes; at most 30 lines; a line older than 3 days moves to todo or the issue log, or is dropped.
Each line has its todo row, named in the line.

## 0.5.11 (active / ruling follow-up)

- O-0511 the 0.5.11 proposal (`etudes/meta/plans/release_plan_0.5.9-0.6.0.md`, "0.5.11 packages"). Ruled 2026-12-01 (one coordinated decision, no release authorization): scope split (option 1), cuts 1-3 within reviewed scope, transfer of 24 jomission todo rows and O-1 to O-9 (confirm destination ownership first), unknown selector keys refused on both compilers. Left open: (b) goal-stack edits pending Hamm ratification; cut 2's two preconditions (`lfp.html` time-axis audit, reversing O-66); `Net`/`Config` deprecation text | Hamm | since 2026-12-01 | closes when Hamm ratifies goal text and rules left items (task-0511plan, task-filebudget)

## 0.5.12 (GPU qualification)

- O-GPU three GPU-acceptance calls from residual-36 matrix (`/mnt/e/repos/_wt/jaxfne/_temp_gpu_out/decision_matrix.md`): (1) ruled 2026-11-25 (`recorded_on("cpu")` pins + live check); (2) taken 2026-11-28 (ulp-bounded check on GPU, not a 0.5.10 gate); (3) Poisson P-073 closed 2026-11-29; (4) Izh2003 on GPU: peak metrics shift up to 2.46 seed-SD, N3 flips in 2/80 pairs — accept as backend-scoped oracle or require distributional check | Hamm | since 2026-11-25 | closes when Hamm rules (4) and live-check bound (task-gpunondet)

## 0.5.13 (paper & Mac-blocked)

- O-AIDOC two T-AI-DOC calls: (a) keep OCMA reference-audit table on `docs/start/replications.md` (taken 2026-11-28); (b) positioning text for README and `scope_and_status.md` — agent drafts, Hamm approves before landing (taken 2026-11-28) | agent (draft); Hamm (approve) | since 2026-11-23 | closes when Hamm approves or rejects the (b) draft (T-AI-DOC)
- O-FIG05 equivalence-gate fig05 frozen PNG stale after disclosed noise-stream change (865e74bb, 2026-09-24); CI Linux informational; re-freeze under change control ruled 2026-11-23 (plan §10.3 item 10) | agent; blocked on Mac access | since 2026-11-15 | closes when `tests/test_equivalence_gate_v20260815.py` passes on darwin after re-freeze (T-FIG05, T-MAC)

## Staged transfer (11H — jomission `_temp_plasticity_boat`)

- O-1 Stage-1 title and provisional abstract ("Fixation Boat") not frozen: mismatches implemented 10-neuron LIF model and dense −Δe reward | Hamm | since 2026-11-19 | closes when Hamm picks wording (EX-21)
- O-2 §13.7 critic round (Agent C): VERDICT REVISE, 9 findings; open: F2b and F4 rows of §13.3, the dev-start draw call, the decoder sweep (EX-19) | agent; gates Hamm | since 2026-11-19 | closes when §13.7a resolves each finding and fresh reviewer re-reads (EX-22)
- O-3 Fixture defect: −x motor has no distance drive, so F1 pushes +x at every distance | Hamm | since 2026-11-19 | closes when Hamm keeps fixture or approves labelled separate scenario (EX-11)
- O-4 Primary metric is K-dependent for F1 (tail 526 at K=600, 4114 at K=3000) | Hamm | since 2026-11-19 | closes when a K-independent metric is frozen (EX-20)
- O-6 Plasticity Boat: eight-strategy list and primary metric not frozen | Hamm | since 2026-11-19 | closes when jomission `protocol_v0.md` §3–§5 are frozen (EX-26)
- O-8 Plasticity Boat dev-100: R4 fails at all 7 criteria-v2 g_s tested; R2 passes only at g_s ≤ 4.5 (jomission `O8_decision_packet.md`) | Hamm | since 2026-11-19 | closes when Hamm decides criteria v3 / stop / drop (EX-25)
- O-9 Plasticity Boat dev-100: decoder group count is sum vs mean over each 5-neuron motor group | Hamm | since 2026-11-19 | closes when Hamm confirms sum or mean (EX-25)
