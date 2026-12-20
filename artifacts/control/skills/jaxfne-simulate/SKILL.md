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
2. Live code: `jaxfne.agent.simulate`, `jaxfne.simulate` (`continuation=`,
   `return_state=True`), `Model.simulate_batch`.

## RULES
- `duration_ms`, `dt_ms` and `seed` are always explicit; never rely on defaults.
- A realization is compiled at the run's `dt_ms` (delay steps depend on it).
- Nonzero delays need the edge_list backend; the dense backend rejects them.
- Chunked runs pass the full returned state (including `delay_state`) as `continuation`.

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
