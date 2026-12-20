---
name: jaxfne-workflow
description: Route a scientific modeling task through the canonical intent-to-evidence workflow. Use when executing or guiding any end-to-end JaxFNE question.
metadata:
  audience: agents
---
# jaxfne canonical workflow

## WHEN
Any end-to-end scientific task: intent → TFNE/JDNA specification →
canonical JaxFNE path → realization → execution → observation → claim →
V(claim) → evidence. This skill routes and gates; it implements nothing.

## AUTHORITIES
1. **Consumer mode (wheel-only, no checkout):** `jaxfne.public_surface.discover_capabilities()`, `list_bundled_skills()`, `read_bundled_skill(name)`, and `jaxfne.agent`.
2. **Maintainer mode (repo checkout):** `artifacts/AGENTS.md`, `docs/theory/doctrine/tfne_algebra.md`, `docs/theory/doctrine/tfne_jdna_boundary.md`.
3. Specialized skills below (invoked, never copied).

## CONSUMER QUICK PIPELINE (end-to-end, wheel-safe)
1. **Discover:** `jaxfne.public_surface.discover_capabilities(query)` (check `available=False` for `[viz]`/`[jnwb]` extras).
2. **Construct:** `NeuronalTensor` / `build_laminar_column` / `PseudoGenome` + `develop` (custom channels via `ChannelSpec`, PK/PD via `multiscale.pkpd` + `hdp_rule_to_subsystem_node`).
3. **Execute:** `simulate(..., dt_ms=..., duration_ms=..., seed=..., dtype="float64")` or `simulate_adex_chunks(...)` for long AdEx runs.
4. **Observe & Verify:** `jaxfne.agent.observe(...)` (check units/level), `analysis.{spectral,field_spectral,granger}`, `jaxfne.agent.verify(run, "finite")` + null control.
5. **Optimize / Export:** `Model.tune()` (`optax_adamw` / `optax_adam`; `agsdr_optax_transform` direct loop) -> `vis` (`[viz]`) / `jnwb_view.to_jnwb` (`[jnwb]`).

## ROUTING (invoke, do not reimplement)
| Stage | Skill | Gate before advancing |
|---|---|---|
| Intent & canonical entry | `jaxfne-core`, `jaxfne-workflow` | question stated; `CircuitSpec -> construct -> Model -> simulate -> Signals` |
| Model & connectivity | `jaxfne-model`, `jaxfne-network`, `jaxfne-state`, `jaxfne-plasticity` | emitters, delays, RBS/HDP rules verified |
| Fields, execution & inspect | `jaxfne-fields`, `jaxfne-simulate`, `jaxfne-inspect` | probes & readout level verified |
| Implementation & verification | `jaxfne-repo`, `jaxfne-verify`, `jaxfne-science` | symbols live-verified; properties + nulls PASS |
| Audit, dashboard & vocab | `jaxfne-audit`, `jaxfne-dashboard`, `vocabulary-audit` | claim strength matches evidence & glossary |
| Release & seal | `jaxfne-release`, `jaxfne-seal` | authorities + gates green |

## RULES
- One canonical path per capability (see jaxfne-core pinning rule).
- TFNE/JDNA → JaxFNE handoff preserves semantic boundaries: no second
  simulator, no silent flattening, no invented defaults at boundaries.
- `configured → realized → executed → effective` stay distinct; compare
  across stages, never collapse them.
- Verification is selected from the actual claim (V=V(claim)).
- Unsupported routes, ambiguous intent, or insufficient evidence →
  STOP/ask, never improvise a parallel implementation.

## STOP
- Ambiguous scientific intent; unresolvable entry selection; refused
  capability needed by the task; evidence weaker than the claim.

## VERIFY
- Each stage's gate recorded (chosen entry, claim, evidence strength).

## DONE
- Evidence bundle traceable intent→claim with per-stage gates logged.
