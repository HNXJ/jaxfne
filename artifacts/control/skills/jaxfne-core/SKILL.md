---
name: jaxfne-core
description: Route jaxfne work to live mathematical and executable authority with minimal context.
metadata:
  audience: agents
---
# jaxfne core

## WHEN
Unfamiliar jaxfne tasks, or establishing governing authority before acting.

## AUTHORITIES
- **Consumer mode (installed `jaxfne` package — LANSA, Fixation, external users):** `jaxfne.public_surface.discover_capabilities()` and `jaxfne.public_surface.capability_catalog_diagnostics()` (self-contained in the installed wheel; no repository checkout, Gate 0, or `artifacts/` prerequisite).
- **Maintainer mode (JaxFNE repository development):**
  1. Gate 0: `scripts/harness/gate0_git_reality.py`.
  2. Repository `artifacts/AGENTS.md`.
  3. Authoritative project-source sections under `docs/theory/doctrine/`.

## RULES
- Symbols must be verified against live code before use (no invented names); discover native operations via `jaxfne.public_surface.discover_capabilities()` before implementing custom code.
- Maintainers reference `fact_stack.md` and `AGENTS.md` rather than duplicating invariants.
- Pin the canonical lifecycle entry (`CircuitSpec -> construct -> Model -> simulate -> Signals`); name chosen entry when parallel paths exist. Never silently use a legacy/parallel engine.
- Maintain strict layer separation: frontend (public API, researcher docs, dashboard notebooks), midend (discovery contracts, verification surfaces, skills, ledgers), and backend (scored receipts, pinned preregistrations, scratch runs).

## STEPS
1. **Consumer tasks:** Query `jaxfne.public_surface.discover_capabilities(query)` and route directly to task skills over `jaxfne.agent`: `jaxfne-model`, `jaxfne-network`, `jaxfne-state`, `jaxfne-plasticity`, `jaxfne-fields`, `jaxfne-simulate`, `jaxfne-inspect`, `jaxfne-verify`.
2. **Maintainer tasks:** Run Gate 0 (`scripts/harness/gate0_git_reality.py`), identify the relevant TFNE stage (dynamics, source, field, probe, objective, evidence), and route implementation to `jaxfne-repo`, scientific experiments to `jaxfne-science`, release to `jaxfne-release`, audit to `jaxfne-audit`, seal to `jaxfne-seal`, vocabulary review to `vocabulary-audit`.
3. Inspect live code and tests before naming helpers or claiming capability.

## STOP
- Unverified symbol or binding; ambiguous stage mapping; contradiction between authority and live code.

## VERIFY
- Live-code existence check for any named symbol; relevant receipt when claiming capability.

## DONE
- Task routed to the matching skill with a stated invariant and stop condition.
