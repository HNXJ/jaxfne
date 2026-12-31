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

## ESCALATION LADDER (downstream scientific work)
`Analytical/Reduced Oracle → Mechanism-Removal Controls → Identifiability (Fisher + Profile Loss + Multistart) → Spiking/Multiscale Verification → Empirical Comparison`
- Start from the cheapest exact/reduced check (`zoh_lif_drive_step`, `solve_steady_states`, `jansen_rit`), then run matched mechanism-removal/shuffle/disconnected nulls before fitting.
- Check identifiability before interpreting parameters: `jaxfne.analysis.fisher_design` (`whitened_jacobian`, `fisher_report`, `protocol_gain`) plus `jaxfne.analysis.cluster_profile_ci` (`profile_likelihood_ci`, `hessian_conditioning`, `cluster_bootstrap_ci`) and multistart sweeps.
- Promote only passing hypotheses to spiking/multiscale runs (`adex`, `adex2comp`, `hh`, `multiscale.coupling`) and held-out empirical comparison. Treat unexpected residuals or negative results as primary diagnostic signals before retuning or changing model class.

## REPLICATION-TO-RESEARCH BRIDGE (verified repo presets & APIs)
| Reference | Verified preset / API | Reuse for |
|---|---|---|
| Soplata 2017 | `artifacts/etudes/papers/soplata2017/soplata2017_api.py` (`SoplataConfig`, `simulate_soplata_network`, `compute_peak_alpha_metrics`, `compute_swo_drive_pac`); `jaxfne.multiscale` (`allosteric_modulation`, `ChannelSpec`) | Thalamocortical HH propofol alpha & PAC |
| Liang 2015 | `artifacts/etudes/papers/liang2015_pknmm/liang2015_api.py` (`LiangConfig`, `schnider_subject_pk_params`, `simulate_liang_cohort_batch`, `solve_steady_states`); `jaxfne.multiscale` (`hill_occupancy`) | Schnider PK + Steyn-Ross cortical NMM |
| Brunel 2000 | `artifacts/etudes/papers/brunel2000/brunel2000_api.py` (`build_spec`, `build_sim`, `score`); `jaxfne.analysis` (`activity_regime`, `wang_buzsaki_kappa`) | Sparse LIF AI/SI/SR phase diagram |
| Potjans 2014 | `artifacts/etudes/papers/potjans2014/potjans2014_api.py` (`build_spec`, `build_drive`, `build_sim`, `score_by_population`, `p3v2_estimands`); `jaxfne.analysis` (`fano_factor`) | 8-pop laminar cortical microcircuit |
| Vogels 2011 | `artifacts/etudes/papers/vogels2011/vogels2011_api.py` (`build_spec`, `build_sim`); `jaxfne.istdp_vogels2011` (`istdp_alpha`, `resolve_istdp_params`, `istdp_plasticity_mask`) | Inhibitory STDP homeostatic balance |
| Caminos 2025/2026 | `artifacts/etudes/papers/caminos/caminos_api.py` (`build_spec`, `build_sim`, `build_cellrep_spec`, `build_cellrep_sim`); `jaxfne.analysis` (`ref42_lfp`, `ref42_phase_delay`) | E–PV–SOM AdEx gamma & lag perturbations |
| Destexhe 2009 | `artifacts/etudes/papers/destexhe2009/destexhe_api.py` (`build_spec`, `run`, `run_continuous`); `jaxfne.adex_destexhe` (`destexhe_overrides`, `apply_destexhe_params`, `subset_drive_kwargs`) | Self-sustained AI state in AdEx |
| Wacongne 2012 | `artifacts/etudes/papers/wacongne2012/wacongne2012_api.py` (`WacongneConfig`, `build_network`, `make_tone_schedule`, `simulate_protocol`) | Predictive-coding MMN & omission |
| Billeh 2020 | `jaxfne.billeh2020` (`peak_probability`, `connection_probability`) | Distance-dependent V1 connectivity |
| Chen 2023 | `jaxfne.anatomy_chen2023` (`CHEN2023_PRESET_HIERARCHIES`, `chen2023_population_spec`, `chen2023_macaque_configuration`, `chen2023_hierarchy_specs`) | Macaque laminar & hierarchy anatomy |
| Jansen-Rit 1995 | `jaxfne.emitters_jansen_rit` (`JansenRitParams`, `simulate_jansen_rit`); `Configuration.emitter(family="jansen_rit", ...)` | Cortical column macroscale regimes |
| Izhikevich 2003 | `jaxfne.emitters` (`IzhikevichParams`, `simulate_eig_izhikevich`, `simulate_edge_recurrent_izhikevich`); `artifacts/etudes/papers/izhikevich2003/` | Single-cell patterns & 1,000-cell column |
| Mazzoni 2015 | `artifacts/etudes/papers/mazzoni2015/mazzoni2015_api.py` (`build_spec`, `build_sim`, `compute_rws_proxies`, `build_cable_operators`); `jaxfne.emitters_lif` (`zoh_lif_drive_step`, `phi_step_avg`); `jaxfne.fields.hagen2016_cells` (`hagen2016_cell`) | LIF ZOH drive & LFP proxy calibration |
| Lee 2025 | `artifacts/etudes/papers/lee2025/lee2025_motif_check.py` (`build_microcircuit_spec`, `solve_active_set_steady_state`, `verify_relu_stability_and_trajectory`); `jaxfne.emitters_rate` (`rate_hebbian_weight_update`) | Predictive-coding motifs & stability |
| GSDR 2026 | `jaxfne.optim.gsdr` (`gsdr_mcdp_transform`, `mcdp_factors`, `mcdp_hdp_step`); `jaxfne.optim.agsdr` (`agsdr_optax_transform`) | MCDP-gated stochastic circuit fitting |
| Mejias 2016 | `artifacts/etudes/papers/mejias2016/mejias2016_api.py` (`build_spec`, `build_two_area`, `build_rate_spec`) | Laminar multi-area alpha/gamma routing |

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
