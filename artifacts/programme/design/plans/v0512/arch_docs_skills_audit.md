# API/Architecture (`E01–E05`), Documentation (`F01–F05` / `T-AI-DOC`), and Skills/Harness (`G01–G05`) Audit

Audited on `dev@236ef997` (`0` edits inside `jaxfne/`).

---

## 1. Architecture & API Consolidation Backlog (`E01–E05`, `10` pts)

### `E01` — Verified Duplicate Computational Pathways (`jaxfne/`)
1. **Triplicated soft-rate Optax differentiation loops (`jaxfne/optim/`):**
   - `jaxfne/optim/core.py:2051-2203` (`_tune_scalar_soft_rate_optax`), `jaxfne/optim/handles.py:394-527` (`_tune_handles_soft_rate_optax`), and `jaxfne/optim/core.py:1727-1790` (inner `value_and_grad` loop inside `_tune_matrix_agsdr_optax`) duplicate `optax.adam`/`sgd` setup, `jax.value_and_grad`, fallback handling, `jnp.clip`, and calls to `_evaluate_soft_rate_targets` (`jaxfne/_model_evaluate.py:446-505`). Consolidate onto one shared soft-rate Optax step driver.
2. **Parallel Izhikevich edge-recurrent `lax.scan` kernels (`jaxfne/emitters.py`):**
   - `_simulate_edge_recurrent_izhikevich_delayed` (`:1347-1521`) vs `simulate_edge_recurrent_izhikevich` (`:1524-1739`, itself duplicating `step` at `:1663-1698` vs `:1701-1725` for trace recording), plus overlapping `h_k` and plasticity loops (`:1742-1870`, `:1881-2023`, `:2025-2255`, `:2278-2459`, `:2643-2976`, `:2978-3307`, `:3407-4550`, `:4660-4786`). Extract shared step primitives (preserving bit-exact trajectories) and retire copy-pasted scan closures where numerically invariant.
3. **Duplicated seed-batch runners (`jaxfne/_model_simulate.py`):**
   - `simulate_batch` (`:3624-3924`), `simulate_adex_seed_batch` (`:3972-4082`), and `simulate_lif_seed_batch` (`:4085-4249`) duplicate cache-key assembly, metadata packing, and `cfg.metadata` mismatch checks (`:4018-4024`) outside shared `_checked_batch_seeds` / `_refuse_seed_batch_runtime` (`:3926-3970`).
4. **Multiple edge-delay ms-to-steps converters:**
   - `jaxfne/connectivity.py:47-77` (`delay_steps_from_ms`), `jaxfne/emitters.py:785-806` (`edge_delay_steps_from_ms`), `jaxfne/_construct_adex.py:962-1003` (`_rule_delay_steps` / `_rule_delay_steps_allow_zero`), and `jaxfne/tfne.py:2667-2681` (`_tfne_delay_steps`).
5. **Duplicated scalar predicates & standalone Izhikevich loops:**
   - `is_real_scalar` (`jaxfne/_runtime_config.py:427-429`) is re-wrapped identically as `_finite_real` in `jaxfne/_construct_adex.py:132-133` and `jaxfne/_construct_hh.py:58-59`; standalone Euler `lax.scan` loops in `jaxfne/streaming.py:22-192` and `jaxfne/sanity_runtime.py:115-210` should be reconciled against `emitters.py:605-782`.

### `E02` — Stored-but-Unconsumed Parameters & Gate Gaps
Current `tests/test_consumption_gate_055.py` checks `dataclasses.fields` only for `Simulation` (`16` fields), `RuntimeConfig` (`18` fields), and `RuntimeConfiguration` (`15` fields) on minimal **Izhikevich** fixtures, leaving the following gaps:
1. **`RuntimeConfig.x64_enabled` (`jaxfne/_runtime_config.py:129,196-200,350`):** Skipped in `test_consumption_gate_055.py:169-170` whenever x64 is already active; `runtime_report()` (`:350`) reads `jax.config.read("jax_enable_x64")` directly, ignoring `self.x64_enabled`.
2. **`StaticParams.reversal_potentials_mV` (`jaxfne/neuronal_tensor.py:3111-3118`):** Stored in Izhikevich `cfg.metadata` with comment *"Declared metadata only ... never consumed by simulate()"* (consumed only on `adex`/`hh`).
3. **`Configuration.plasticity(relative_baseline=1.0)` (`jaxfne/_config.py:896-912`):** Provenance-only at `1.0` (only `!= 1.0` refuses at `:378`).
4. **Dead-by-design carry `prev_spikes` (`jaxfne/emitters.py:1573-1576`):** Carried in the state tuple but unread by the kernel update.
5. **No `dataclasses.fields`-exhaustive gate** for `Configuration` subkeys (`_config.py:435-439`) or `NeuronalTensor` dataclasses (`Area`, `Layer`, `NeuronType`, `AreaConnection`, `InterConnection`, `StaticParams`, `PlasticParams`, `BackgroundNoise`, `Pose3D`, `Geometry3D`), nor cross-family parametrization across `adex`, `lif`, `hh`, `rate`, and `homeostatic_ei`.
6. **Refusal-only placeholder fields:** `RuntimeConfig.precision` (`_runtime_config.py:87,176-180`) accepts `"default"` only; `RuntimeConfiguration.{vmap,solver,probes,outputs,optimizer}` (`neuronal_tensor.py:1961-1986`) exist only to refuse non-defaults.

### `E03` — Runtime & Configuration Inconsistencies
1. **`dt_ms` default split:** `Simulation.dt_ms = 0.05` (`_signals.py:421`) vs `RuntimeConfiguration.dt_ms = 0.1` (`neuronal_tensor.py:1955`), silently shifting `dt_ms` if omitted at `simulate()` when `runtime=` is supplied (`_construct_core.py:126-145`).
2. **`jit` default split:** `RuntimeConfig.jit = "auto"` (`_runtime_config.py:85`) vs `RuntimeConfiguration.jit = False` (`neuronal_tensor.py:1960`).
3. **Disjoint policy schemas & naming collision:** `RuntimeConfig` uses `backend`/`device_type` + holds HDP/homeostasis/surrogate/cache knobs absent from `RuntimeConfiguration`; `RuntimeConfiguration` uses `device` + holds `emitter`/`n_contacts`/`adex_*` absent from `RuntimeConfig`.
4. **Silent legacy alias override & `runtime=` inheritance bypass:** `_runtime_config.py:228,233` (`device_type or backend`, `dtype_primary or dtype`) lets legacy aliases win silently on conflicting pairs instead of refusing; `_construct_core.py:126` skips `cfg.metadata` (`duration_ms`, `dt_ms`, `seed`) inheritance whenever `"runtime" in kwargs`.

### `E04` & `E05` — Refusal Messages & Verified Dead/Placeholder Code
- **`E04` missing field/value/fix diagnostics (`fact_stack.md:64`):** `objectives.py:275` (`Unknown synchrony method`), `solvers.py:157` (`Unknown solver method`), `emitters.py:5088` (`n must be positive`), `_model_simulate.py:649` / `emitters.py:798` (`edge delay_steps must be >= 0`), `_config.py:134,139,141,144` (`_counts_from_fractions`), `fields/proxy.py:1220,1257,1593,1612`, `optim/core.py:463-487` (`_resolve_optimizer` silently creating `not_checked` blackbox specs on unknown names), and `emitters.py:5146-5173` (`GLIFEmitter`/`LIFEmitter` omitting pointer to `NeuronalTensor(emitter="lif")`).
- **`E05` verified unreferenced modules/placeholders & `B9` disposition:**
  - `jaxfne/pynwb_compat.py:1-97`: **Owner-gated (`fact_stack.md:43`) — preserved untouched.** Absent from `jaxfne.__all__` (`test_public_surface_contract_v0413.py:264-279`), exposed via `from jaxfne import pynwb_compat`, `pyproject.toml:66-68` (`[jnwb]` Python 3.11 extra), `docs/reference/references.md:107`, `tests/test_pynwb_compat.py`, and `tests/test_jnwb_view.py`.
  - `jaxfne/solvers.py:186-196` (`solve_volume_conductor_experimental`): **Preserved** (`test_v0341_kernels.py:135`); upgraded `NotImplementedError` with `Fix:` pointer to `jaxfne.fields.proxy` / `jaxfne.compute_fields`.
  - `jaxfne/experimental_hpc/physical_field_solver_v040.py:1-67` (`PhysicalFieldSolverSpec`): **Preserved** (referenced by `docs/theory/tensor_electromagnetics_scope.md:20,44` and `docs/reference/api/readout/fields.md:463`).
  - `jaxfne/emitters.py:5146-5173` (`GLIFEmitter`/`LIFEmitter`): **Preserved** (`E04` added pointer to `NeuronalTensor(..., RuntimeConfiguration(emitter="lif"))`).
  - `jaxfne/emitters_jansen_rit.py`: **Preserved** (active consumer `artifacts/etudes/papers/jansenrit1995/`).

---

## 2. Documentation & Usability Audit (`F01–F05` / `T-AI-DOC`, `10` pts)

### `F01` — Proposed `T-AI-DOC` Positioning Text (Awaiting Owner Approval `S4`)
Satisfies every constraint in `artifacts/todo_stack.md:112-118`, `test_agent_context_hygiene.py:177-196` (zero agent governance on public pages), and `artifacts/fact_stack.md:139` (preserves source-field identity & `JDNA` reduction semantics; makes tested chain explicit; claims no working autonomous research agent; names `Jomission` as external):

- **Proposed `README.md` addition (lines 14–25):**
  > JaxFNE is a Python package for biophysical source-field modeling. It supports researcher-directed and AI-assisted or automated model construction, simulation, falsifiable comparison with neural data, and iterative revision by coupling neural activity and biophysical state ($H$) with plasticity, geometry, and population- and field-scale dynamics in one model.
  >
  > **Tested modeling chain:** explicit model assumptions and units $\rightarrow$ simulation (`construct` $\rightarrow$ `simulate`) $\rightarrow$ observable spikes, population activity, and field proxies $\rightarrow$ data comparison, uncertainty, and residual structure $\rightarrow$ constrained mechanistic revision. JaxFNE is a simulation and modeling substrate: it does not independently validate an empirical hypothesis or operate as an autonomous research agent, and downstream scientific projects (such as `Jomission`) are external to the package.

- **Proposed `docs/reference/project/scope_and_status.md` addition (under `## What jaxfne is`):**
  > **Modeling scope (researcher-directed and AI-assisted workflows):** JaxFNE provides the execution, readout, objective, and manifest substrate for researcher-directed and automated or AI-assisted model construction, falsifiable data comparison, and constrained mechanistic revision along the tested chain:
  >
  > $$
  > \text{assumptions \& units} \longrightarrow \text{simulate} \longrightarrow \text{spikes / population / field proxies} \longrightarrow \text{data comparison, uncertainty \& residuals} \longrightarrow \text{constrained revision}
  > $$
  >
  > JaxFNE does not independently validate an empirical hypothesis and does not ship an autonomous research agent. Downstream scientific applications (such as `Jomission`) are external projects rather than built-in package workflows.

### `F02–F05` — Verified Parity Gaps
- **`F02` API parity:** `docs/reference/api/core/core.md:36-40` omits `Configuration` methods and cites nonexistent internal skill names (`jaxfne-config`, `jaxfne-modeling-optimization-schema`); `docs/reference/api/core/runtime.md:14-21,32` misstates `jit=False` default (actual `"auto"`), omits `bfloat16` and `SurrogateConfig`; `docs/reference/api/model/emitters.md:22-24` omits `"adex"`, `"hh"`, `"lif"`, `"rate"`; `tune_handles` / `_param_handles` / `SurrogateConfig` lack API reference pages.
- **`F03` Units & equations:** `emitters.md:40-41` omits Izhikevich class-1 `VIP`/`I` (`4.1*v + 108`) and equation/unit tables for `AdEx`/`LIF`/`HH`/`Rate`; `runtime.md` omits `SurrogateConfig.beta` unit (`1/mV`).
- **`F04` Tutorials & notebooks:** `docs/tutorials/index.md:89` points to non-existent root `tutorials/` (`docs/tutorials/{construct,extend}/*.md` and `examples/*.py` exist instead); `examples/` mixes `v031`–`v033` legacy `Configuration` scripts with `01`–`08` `NeuronalTensor` tutorials.
- **`F05` GPU, performance & troubleshooting:** `runtime.md:178-181` omits CPU/GPU crossover (`N >= 800`), `bfloat16` storage-only semantics, surrogate `+16%` temp / `T >= 1000` norm growth (`precision_058.md`), and `faq.md:50-57` lacks troubleshooting for `enable_x64`, `recompilation_guard`, `dt_ms` grid alignment, and `Simulation` vs `Configuration` defaults.

---

## 3. Project Skills & Harness Audit (`G01–G05`, `10` pts)

### Inventory (`artifacts/control/skills/*/SKILL.md`: `17` skills, `670` lines, `28,606` bytes)
`scripts/harness/sync_skills.py --check` PASS (`17` canonical skills match `HARNESS_MANIFEST.json`, `0` mirrors); `scripts/harness/check_agent_refs.py` PASS (`19` files checked).

| Skill | Lines | Bytes | Key Finding |
|---|---:|---:|---|
| `jaxfne-audit` | 37 | 1,266 | Clean (`publication_evidence_index.json` verified) |
| `jaxfne-core` | 43 | 1,900 | **Grammar drift (`:21-22`)**: states `(TFNE -> JDNA -> Model -> Simulation -> Observation)`, conflicting with `artifacts/AGENTS.md:16-24` (`CircuitSpec -> construct -> Model -> simulate -> Signals`) |
| `jaxfne-dashboard` | 39 | 2,423 | `:27` says `"Artifact publish"` without naming local trigger/host |
| `jaxfne-fields` | 36 | 1,457 | Duplicates `RELATIVE_PROXY` wording from `fact_stack.md:54-56` |
| `jaxfne-inspect` | 33 | 1,235 | Clean |
| `jaxfne-model` | 38 | 1,502 | `:15,20,25` uses legacy `Configuration()` instead of `NeuronalTensor` |
| `jaxfne-network` | 38 | 1,615 | `:19` states `"Specify in TFNE"`, conflicting with `public_surface.py:351` (`tfne` is `ADVANCED`) & `quickstart.md:9` |
| `jaxfne-plasticity` | 39 | 1,605 | `:30` cross-couples to `jaxfne-state` diagnostics rule |
| `jaxfne-release` | 53 | 2,581 | **Stale version literal (`:24`)**: `"from 0.4.25 on"` and duplicates `AGENTS.md` / `release_plan` rules |
| `jaxfne-repo` | 35 | 1,334 | Duplicates `dev == origin/dev` from `AGENTS.md:51` |
| `jaxfne-science` | 40 | 1,779 | Duplicates `float32`/`H != homeostasis` from `fact_stack.md` |
| `jaxfne-seal` | 44 | 1,941 | Duplicates stacks-empty precondition from `jaxfne-release:33-35` |
| `jaxfne-simulate` | 39 | 1,505 | Clean |
| `jaxfne-state` | 37 | 1,504 | Duplicates `H != homeostasis` |
| `jaxfne-verify` | 36 | 1,446 | Duplicates adversarial review wording from `AGENTS.md:63` |
| `jaxfne-workflow` | 48 | 2,195 | **Incomplete router (`:20-29`)**: omits 8 `jaxfne.agent` task skills, `jaxfne-dashboard`, `vocabulary-audit` |
| `vocabulary-audit` | 35 | 1,318 | Clean |

**Harness & GDSS (`G01–G05`) findings:**
- `sync_skills.py:31` (`MIRRORS = []`) validates SHA-256 of canonical `SKILL.md` files against `HARNESS_MANIFEST.json`, and `test_sync_skills_check.py` covers manifest/hygiene/operator-inventory checks, but **no automated check guards skill routing completeness (`jaxfne-workflow`), grammar parity (`jaxfne-core`), or stale version literals (`0.4.25`)**.
- **Concrete GDSS improvements queued for `0.5.12`:** align `jaxfne-core` grammar + `jaxfne-workflow` routing + `jaxfne-release` version-agnostic wording (`G01`); prune duplicate rule prose from skills where `fact_stack.md` / `AGENTS.md` owns it (`G05`); target test-time & compile-cache hotspots quantified in `perf_gdss_baseline.md` (`G02–G03`).
