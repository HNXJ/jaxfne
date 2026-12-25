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
```python
import jaxfne
caps = jaxfne.public_surface.discover_capabilities("simulate")  # check available=False for extras
spec = jaxfne.NeuronalTensor(n=20, cell_types={"E": 0.8, "PV": 0.2})
model = jaxfne.construct(spec)
run = jaxfne.agent.simulate(model, duration_ms=50.0, dt_ms=0.1, seed=0)  # dtype per protocol
obs = jaxfne.agent.observe(run, "spikes")
assert jaxfne.agent.verify(run, "finite")["status"] == "PASS"
```
Declare `dtype` explicitly per protocol (`float32` default; `float64` when protocol requires x64). For optimization, use `Model.tune()` (`optax_adamw` / `optax_adam`; non-`supervised` `agsdr_optax_transform` requires a direct loop); export via `vis` (`[viz]`) or `jnwb_view.to_jnwb` (`[jnwb]`).

## UNIFIED MICROSCALE + MACROSCALE AUTONOMOUS WORKFLOW
1. Compose microscale (`NeuronalTensor` spiking/compartmental populations or optional `jaxley` morphologies) with macroscale (`jansen_rit`, `rate`, `multiscale.{pkpd,mechanisms,coupling}`) nodes and physical readouts (`SphereForward` EEG/MEG, `experimental_poisson_1d`, `line_source_lfp`, `kernel_lfp`, ephaptic disc/planar operators) in one canonical lifecycle (`CircuitSpec -> construct -> Model -> simulate -> Signals`).
2. Route specialized contribution, simulation, and research roles to the predefined subagent specs in `artifacts/control/subagents/pool.md`.

## ROUTING (invoke, do not reimplement)
**Consumer skills (wheel-bundled, 10):**
| Stage | Skill | Gate before advancing |
|---|---|---|
| Intent & canonical entry | `jaxfne-core`, `jaxfne-workflow` | question stated; `CircuitSpec -> construct -> Model -> simulate -> Signals` |
| Model & connectivity | `jaxfne-model`, `jaxfne-network`, `jaxfne-state`, `jaxfne-plasticity` | emitters, delays, RBS/HDP rules verified |
| Fields, execution & inspect | `jaxfne-fields`, `jaxfne-simulate`, `jaxfne-inspect` | probes & readout level verified |
| Verification | `jaxfne-verify` | properties + gradient/null checks PASS |

**Maintainer skills (repo checkout only, 7 — `read_bundled_skill` raises `FileNotFoundError` in wheel-only installs):**
| Stage | Skill | Gate before advancing |
|---|---|---|
| Implementation & science | `jaxfne-repo`, `jaxfne-science` | symbols live-verified; properties + nulls PASS |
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
