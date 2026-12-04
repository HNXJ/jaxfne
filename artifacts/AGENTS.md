# jaxfne — minimal persistent context

## Harness

- **Integrity.** `scripts/harness/HARNESS_MANIFEST.json` hashes kernel, this router, canonical skills, mirrors, gates and schemas. Change flow: edit canonical `artifacts/control/skills/` or this file → `python scripts/harness/sync_skills.py --update --manifest` → verify. Tool-local mirrors are generated, never hand-edited.
- **Frozen evidence.** `artifacts/publication/frozen_manifest.json` enumerates immutable publication artifacts. Release authorities: `artifacts/release/current_release_authorities.json`. `artifacts/_temp/CURRENT_TASK.md` (local, gitignored; absent means CODE) supplies the active `mode:` for Gate 0. <!-- optional -->

- **Routing.** mode ∈ {READ, CODE, SCIENCE, RELEASE, PUBLICATION}; facets ⊆ {CODE, REPO, SCIENCE, EVIDENCE_AUDIT, RELEASE}. Skills load compositionally from both.

## Purpose

jaxfne expresses neural biophysics as modular Tensor-Field Neural Equations (TFNE): a **containment and composition model** for neural models of different resolution, not a single prescribed biophysical equation. Nested biological semantics and geometry are preserved while numerical tensors may be computationally flattened.

Scientific grammar:

```text
Emitter -> Source -> Field -> Probe -> Objective -> Optimizer -> Manifest
```

Execution grammar:

```text
CircuitSpec -> construct -> Model -> simulate -> Signals
```

`CircuitSpec` includes supported Configuration and NeuronalTensor forms.

Paradigm, Objective, optimization/training utilities, visualization, and export are optional downstream workflow components where they exist; not stages of either invariant grammar.

## Mathematical invariants

- Internal quantities may remain relative. Absolute units arise through explicit calibration transformations at semantic boundaries.
- **RBS (Relative Biophysical State):** `H` is a finite-dimensional dependency-state container: not intrinsically homeostasis and not one scalar controlling all operators. Coordinates may be ions, traces, modulators, or reduced \(\mathcal R(\mathbf z)\); influence on \(E,S,F,P\) requires **typed coupling maps**. **RBD** is \(\dot H=F_H(\ldots)\); **HDP** is \(\dot W=F_W(H,\ldots)\). Authority: `docs/theory/doctrine/tfne_containment_architecture.md`, `docs/theory/doctrine/rbs_rbd_hdp.md`, `artifacts/project_sources/4_tfne_theory_and_neural_tensor.md`.
- General adaptive dynamics are conceptually `dX/dt = F_X`, `dH/dt = F_H`, `dTheta/dt = F_Theta`. RBD with fixed `W` is valid; plasticity rules are realizations of this grammar, not separate subsystems by default.
- Preserve biological identity, topology, signs, receptor/mechanism identity, geometry, locality, and declared parameter ownership through compilation and optimization.
- Source, field, probe, objective, and calibration semantics remain explicit. A projection, proxy, PDE solve, calibration, and validation status are distinct concepts.
- A public parameter either changes the realized object or is refused; stored-but-unconsumed parameters are defects (P-014, P-015).

## Authority and evidence

- Mathematical specification: the project-source set (`artifacts/project_sources/`). Implemented behavior: live `jaxfne/` code and tests. Public explanation: README/docs. Repository state: generated state/audit scripts.
- Keep distinct: SPECIFIED · IMPLEMENTED · TESTED · OBSERVED. Preserve failed prospective receipts; never tune a frozen protocol after seeing its outcome unless a new protocol is declared.
- Do not store SHAs, versions, timings, test counts, bug lists or line numbers in persistent rules.

## Repository behavior

- Read `artifacts/memory.md` (project brief) and the smallest relevant skill under `artifacts/control/skills/` (router: `artifacts/context.md`).
- Verify unfamiliar public symbols against live code. Prefer package-native operators; reusable plotting lives in the visualization layer.
- Targeted tests while iterating; `python scripts/run_test_gate.py broad` before pushing code.
- Quick status: `python scripts/run_test_gate.py report` (all audit checks, no pytest); docs edits: `python scripts/run_test_gate.py docs` (the documentation subset). Both record the same check families as the broad gate and reuse its audit list.
- Routine non-force `git push origin dev` is part of step completion under an authorized task; tags, main, releases, force push need separate authorization.
- Public docs are compact positive mathematical descriptions; agent governance stays out of them.
- Plans live under `artifacts/`; temporary files (drafts, logs, scratch scripts, gate renders) under the gitignored `artifacts/_temp/` (Hamm 2026-10-26). Keep every file thin. <!-- optional -->

## Project control

| File | Role |
|------|------|
| `artifacts/fact_stack.md` | Stable, human-authorized facts. Read, use, test, challenge; **do not edit without explicit human authorization.** Not evidence. |
| `artifacts/todo_stack.md` | Remaining work only; done items are deleted (git and receipts keep history). Sealed stacks are archived byte-for-byte under `artifacts/archive/`. |
| `artifacts/assurance/issue_log/ISSUE_LOG.md` | Open issues (P-NNN). |

Work loop `P (R G)^N S`: prepare from the todo stack → review the last result → do the next item → test → commit + push `dev` → repeat; stop only for a human decision that blocks all remaining work. After each feature, run an adversarial review with a separate agent (opencode muse, `review` tier; packet template `artifacts/control/harness/review_packet_template.md`) and fix or record every finding.

Full rules (work loop, H1–H14 review and evidence discipline, step completion): `artifacts/control/harness/evidence_and_workflow_rules.md`.

## Default workflow: PREE+GDSS (Hamm 2026-12-01)

Use it: all goal-directed work on jaxfne runs in adaptive blocks unless Hamm explicitly excludes a task; no `formation` command is needed, and this section holds whichever jarness branch is installed. `PREE` (Plan -> Review -> Execute -> Evaluate) advances a goal; `GDSS` (Ground -> Diagnose -> Simplify -> Strengthen) corrects how the work is done. Homes, read at session start and not restated here: the definitions, the block transition contract, the receipt fields and the GDSS triggers in `hnxj/ocma` `formations/README.md`, `formations/ocma-pree/README.md` and `formations/ocma-gdss/README.md` (on its `dev` branch where `main` lacks a file); roles and integration in `hnxj/jarness` `rules/commands.md`, `## formation`. After the check-in, open a block. jaxfne specifics:

- **Block.** `(formation, effort, focus)` with a baseline SHA and closing checks; its rows live in `todo_stack.md`, never in a second tracker. Trivial work is one block with no decomposition.
- **Review and Evaluate** belong to a non-writer. Evaluate is the work loop's adversarial review after each feature: one separate agent with the packet template (the `reviewer` agent or the opencode `review` tier); Review is the same kind of agent on the plan; a trivial block may skip it and says so in its receipt. At a checkpoint (a feature closed, a release gate, a plan milestone) a second model family gives the deep review through `delegate-cli`. Scientific and statistical verdicts stay with the lead; release, tag, `main` and acceptance changes stay with Hamm.
- **Execute.** Bounded packets, at most 3 lanes including reviewers, one writer per file set in its own clone; inside a block the commit loop is `P (R G)^N S` above.
- **Block boundary.** The reviewer checks the verified progress; the keeper reconciles the stacks and writes the block receipt (fields: the OCMA home); the orchestrator picks the next formation, the lowest sufficient effort and the focus with its reason, or a terminal state (`COMPLETE`, `BLOCKED`, `DEFERRED_TO_OWNER`); a terminal state ends a block, and the work loop goes on while any todo row is ready. One session may hold the three roles in turn; the reviewer is never the writer. `state.md` holds the latest receipt only, earlier ones are in its git history. Score only independently verified criteria of the existing checklist.
- **GDSS** starts from an evidenced nomination recorded on its open or todo row (any agent may nominate; triggers: the OCMA home) and ends with a no-op receipt when no material correction remains, then `PREE` or a terminal state.
- **Unchanged:** the gates (`scripts/run_test_gate.py`), frozen evidence, H1–H14 and Hamm's reserved acts.
