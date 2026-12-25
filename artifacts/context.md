# jaxfne — repository context

Entry point for working in this repository. Automated assistants: read
`artifacts/AGENTS.md` first.

This file is a **router**, not a specification. It names the invariants, the authoritative
sources, and the commands that settle a question. Depth lives in the files it points to, so
nothing here has to be kept in step with them by hand.

## One import

```python
import jaxfne as jtfne
```

`jaxfne` is the only supported public entry point, and `construct()` is the single dispatch
point — extend it rather than bypassing it. What counts as public is decided by
`jaxfne.public_surface` together with `jaxfne.__all__`, not by any list written in prose.

## Two grammars, kept distinct

```text
Scientific/operator:  Emitter -> Source -> Field -> Probe -> Objective -> Optimizer -> Manifest
Software execution:   CircuitSpec -> construct -> Model -> simulate -> Signals
```

Paradigm, Objective and Trainer are optional downstream workflow components, not stages of
either grammar.

## Where authority lives

| Question | Authoritative source |
|----------|----------------------|
| What is public, and in which tier? | `jaxfne.public_surface` |
| What does a function actually do? | the implementation and `tests/` |
| How is it meant to be used? | `docs/`, published as the documentation site |
| Repository policy and work queue | `artifacts/AGENTS.md`, `artifacts/todo_stack.md` |
| Human-authorized stable facts | `artifacts/fact_stack.md` (agents read only; human edit) |
| Canonical prose vocabulary | `artifacts/control/vocabulary/JAXFNE_VOCABULARY.md` |
| Reusable agent workflows | `artifacts/control/skills/` — 10 consumer skills are bundled in both wheel and sdist via `pyproject.toml`; maintainer skills live in a repository checkout only |
| Which checks block a release? | `scripts/run_test_gate.py` |
| CI, branch and documentation policy | `docs/reference/project/ci_policy.md` |

Resolve a path, symbol or flag against the repository before relying on it. Any file that
points at other files can name something that no longer exists without erroring, so treat a
recalled detail as a hypothesis until it is re-checked.

## Task router (canonical)

This file is the **only** first-contact router. Deeper policy lives in
`artifacts/AGENTS.md`.

| Task | Active skill |
|------|----------------|
| Unfamiliar work / ordinary modeling | `artifacts/control/skills/jaxfne-core/SKILL.md` |
| Bounded code change, tests, API work | `artifacts/control/skills/jaxfne-repo/SKILL.md` |
| Scientific experiment / falsification | `artifacts/control/skills/jaxfne-science/SKILL.md` |
| Independent audit / measurement | `artifacts/control/skills/jaxfne-audit/SKILL.md` |
| Release candidate preparation | `artifacts/control/skills/jaxfne-release/SKILL.md` |
| Independent seal verification | `artifacts/control/skills/jaxfne-seal/SKILL.md` |
| Vocabulary / terminology review | `artifacts/control/skills/vocabulary-audit/SKILL.md` |
| Neuron model, emitter, cell types | `artifacts/control/skills/jaxfne-model/SKILL.md` |
| Network specification (TFNE) and realization | `artifacts/control/skills/jaxfne-network/SKILL.md` |
| Hidden state H (RBS/RBD) | `artifacts/control/skills/jaxfne-state/SKILL.md` |
| Plasticity (HDP), masks, frozen controls | `artifacts/control/skills/jaxfne-plasticity/SKILL.md` |
| Fields, probes, LFP/CSD readouts | `artifacts/control/skills/jaxfne-fields/SKILL.md` |
| Running a model | `artifacts/control/skills/jaxfne-simulate/SKILL.md` |
| Configured/realized/executed identity | `artifacts/control/skills/jaxfne-verify/SKILL.md` |
| Reading what a model or run contains | `artifacts/control/skills/jaxfne-inspect/SKILL.md` |
| End-to-end scientific task | `artifacts/control/skills/jaxfne-workflow/SKILL.md` |
| Lane dashboard refresh after a push | `artifacts/control/skills/jaxfne-dashboard/SKILL.md` |

Version-specific release targets (receipt path, acceptance goal list, candidate SHA)
live in `artifacts/release/current_release_authorities.json`, not in generic skills.

**Project control (two files, distinct roles):**

- `artifacts/fact_stack.md`: small set of stable, human-authorized facts that
  guide work. Not evidence. Agents must not edit without explicit human
  authorization.
- `artifacts/todo_stack.md`: remaining work only; see **TODO stack** in
  `artifacts/AGENTS.md`. Git, tests, and receipts are evidence.

## Settling a claim

Run a gate rather than asserting a result. The gate vocabulary is defined once, in
`scripts/run_test_gate.py`:

| Gate | Scope |
|------|-------|
| `dev` | curated architectural checks |
| `broad` | repository-wide, excluding slow markers |
| `release` | broad, plus slow markers and release example/docs checks |
| `rc` | full release-candidate verification |
| `publication` | frozen scientific experiments and artifact validation |

```bash
python scripts/run_test_gate.py broad
make test-rc
```

A command that exits zero is evidence for exactly what it ran, and for nothing wider. Give the
command and its output together, or say the claim is unverified.

## Public entry pages

README, `docs/index.md`, and other front doors: **minimum words**. State what
JaxFNE is, why its flexibility matters, and what users can change and measure.
Do not use named-tool comparisons, competitive positioning, defensive "not X"
language, or long novelty lists on entry pages. Dedicated interoperability pages
may discuss specific external tools where technically relevant.

## Working conventions

- Make the smallest change that reaches a passing gate, and leave unrelated invariants alone.
- Array shapes, units, coordinate frames, sample rates and index bases are part of the
  specification. State an intentional break at the site of the change.
- Relative and proxy readouts are distinct from calibrated physical quantities. Hold that
  distinction in code, docstrings and prose alike.
- Generated artifacts have generators. Regenerate them instead of editing them by hand.
- Surface a contradiction rather than resolving it by choosing: two sources disagreeing on one
  quantity, a declared path that does not exist, or a gate whose inputs contradict its outputs.
