---
name: jaxfne-simulate
description: Run a realization, Configuration or Model with explicit duration, dt and seed; continue across chunks.
metadata:
  audience: agents
---
# jaxfne simulate

## WHEN
Executing any model.

## AUTHORITIES
1. Live capability discovery: `jaxfne.public_surface.discover_capabilities("simulate")`.
2. Long-horizon chunked AdEx: `jaxfne.emitters_adex.simulate_adex_chunks(...)` and `simulate_adex(..., state=..., return_state=True)` (eagerly refuses unsupported interventions/events/HDP/drive schedules).
3. Protocols & interventions: `Paradigm`, `StimulusSchedule`, `TrialBatch`, `run_trials`, `jaxfne.intervene`, and explicit `dtype="float64"` when x64 precision matters.
4. Live code: `jaxfne.agent.simulate`, `jaxfne.simulate` (`continuation=`,
   `return_state=True`), `Model.simulate_batch`.

## RULES
- `duration_ms`, `dt_ms` and `seed` are always explicit; never rely on defaults.
- A realization is compiled at the run's `dt_ms` (delay steps depend on it).
- Nonzero delays need the edge_list backend; the dense backend rejects them.
- Chunked runs pass the full returned state (including `delay_state`) as `continuation`.
- **Numerics & precision:** Pass `dtype` explicitly and assert realized `sig.V_m.dtype`. On GPU, `float32` matmul defaults to TF32 (`~1e-1` error vs `float64`); JaxFNE guards its internal contractions, so set `JAX_DEFAULT_MATMUL_PRECISION=highest` for precision-sensitive user-side contractions.
- **Pre-simulation `dt` & drive checks:** Verify (i) ZOH vs per-step tonic drive (`zoh_lif_drive_step`, `phi_step_avg`), (ii) Poisson scaling (`p = lambda * dt` and impulse vs current units), (iii) exact fan-out accounting (`count_outgoing_synaptic_events`), and (iv) refractory discretization (`round(Tref_ms / dt_ms)` steps). Route emitter stiffness/integrators to `jaxfne-model`.
- **Multirate `simulate_coupled_system` contract:** Each node's `dt` must divide `dt_macro`; slow inputs are held constant across substeps; default reducer is `mean` (use `sum` for extensive quantities such as spike counts); zero-delay cycles are refused; delay buffers start at zero; unit checks compare strings.

## v0.5.20 ROUTE-SELECTION & PERFORMANCE COOKBOOK
- **Event-driven delivery (`RuntimeConfig(edge_delivery="event")`):** Off by default (`"all_edges"` keeps baseline bit-identical). Runs on serial `adex` (`simulate_adex`) and plain `izhikevich` edge-list (`recurrent_backend="edge_list"`, `synaptic_kernel="exponential"`, `<= 16` distinct time constants); records tier/out-degree/source/tau info in run metadata `edge_delivery`. Refused (naming route) on `dense`, homeostasis, HDP, `receptor_exponential`, continuation/`return_state`, `simulate_batch`, `simulate_adex_chunks`, and per-edge traces (`record_edge_current`). Concrete host arrays/emitter params required (a `jit` closing over them works except `ablation="disconnected_null"`; traced args or mismatched `dt_ms`/dtype plans refused). Floating-point sum order differs from `"all_edges"` (float32 diverges after 200–320 steps on the canonical 1,000-neuron column; float64 after 760–1,040 steps on the two canonical 1,000-neuron columns); compare rates/statistics over long runs.
- **Compilation cache & scan unroll:** Call `jaxfne.enable_compilation_cache(cache_dir=None, *, max_size_bytes=..., min_compile_time_secs=0.0)` before first compile to reuse programs across processes (mode `0700` dir; refuses foreign-owned or group/world-writable dirs; requires `filelock` for size limit). Tune `RuntimeConfig.scan_unroll: int = 1` (`>= 1`; default `1` preserves compiled graphs) across noise blocks, emitters, simulation, and pipeline scans.
- **Block-wise noise & continuation LRU:** Runs with `>= 100` steps and `> 4_000_000` steps×cells draw unit noise inside the scan in ~50-step blocks (`NoiseChain`; forward values bit-identical, reverse-mode grads can differ in last bits, measured `<= 4e-5` relative in float32; HDP recording every `n`-th step keeps the dense array when `n` divides step count). Continuation (`return_state=True`/`continuation=`) and forced-spike segments reuse a 32-entry LRU cache (`simulate_adex_chunks` compiles once per chunk length); traced settings under `grad`/`vmap`/`jit` use the uncached route.
- **Field-coupling & optimizer options:** `jaxfne.fields` provides `disc_averaged_potential_v`, `disc_averaged_potential_matrix`, `density_conservation_scale`, and `finite_coherence_ephaptic_calibration`. `jaxfne.optim.gsdr.gsdr_mcdp_transform` adds default-off `a_rule` (`"legacy"` | `"judged"` | `"authors"`), `lambda_schedule="authors"` (`lambda_tau=10.0`), and `reset_inner_state=True`.
- **Known `v0.5.20` footguns (`task-0520-compiled-entry-captures`):** Verify concrete `event_plan` matches current weights, `dt_ms`, and dtype; do not mutate captured dicts/arrays in place before retrace under `simulate_batch` (check `simulate_lif_seed_batch` too); do not let a first `jit` call capture tracers for `ablation="disconnected_null"` (homeostasis/HDP/registered-rule routes) or initial `H0` (HDP/registered-rule routes).

## STEPS
1. `run = jaxfne.agent.simulate(obj, duration_ms=..., dt_ms=..., seed=...)`.
2. Chunks: `sig, state = jaxfne.simulate(model, ..., return_state=True)`, then
   `jaxfne.simulate(model, continuation=state, ..., return_state=True)`.
3. Hand the `Run` to `jaxfne-inspect` / `jaxfne-verify`.

## STOP
- `TypeError` from `agent.simulate` (unsupported object or a non-number time);
  `ValueError` for a non-positive time or a duration that is not a whole number
  of steps; non-finite state.

## VERIFY
- `jaxfne.agent.verify(run, "time_identity")` and `"finite"` PASS; segmented equals
  continuous bit-exactly when chunking.

## DONE
- A `Run` with its request (duration, dt, seed) and its source objects.
