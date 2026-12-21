---
name: jaxfne-verify
description: Check configured vs realized vs executed identity and named properties before any claim.
metadata:
  audience: agents
---
# jaxfne verify

## WHEN
Before reporting a result, and after any change to a spec, builder or runner.

## AUTHORITIES
1. Live capability discovery: `jaxfne.public_surface.discover_capabilities("verify")` and `jaxfne.agent.PROPERTIES`.
2. Live code: `jaxfne.agent.compare`, `jaxfne.agent.verify`, `jaxfne.agent.observe` (values, units, epistemic levels, calibration provenance).

## RULES
- Identity is checked per semantic class (time, weight, mechanism, delay); a count match is not identity.
- A property not in `PROPERTIES` is refused; do not substitute a nearby check.
- A verification needs a counterexample that fails it (swap a realization, perturb a value).
- SPECIFIED, IMPLEMENTED, TESTED and OBSERVED are distinct evidence levels.

## STEPS
1. `jaxfne.agent.compare(run)`: read each class verdict and its missing/extra samples.
2. `jaxfne.agent.verify(run, p)` for every property the claim relies on.
3. Build one counterexample run and confirm the property FAILs on it.
4. For field or calibrated claims: inspect `obs = jaxfne.agent.observe(run, qty)` jointly for finite `obs.values`, `obs.units`, `obs.level`, and `obs.calibration` provenance, and check `jaxfne.public_surface.capability_catalog_diagnostics()` when optional `[viz]` extras matter.
5. For differentiable/gradient claims: check `jax.jvp` against finite differences on the claim's readout. Note: `"finite"` does NOT catch `int32(-1)` overflow sentinels returned under JIT by `count_outgoing_synaptic_events` (check `< 0` or pass `return_overflow=True`). Distinguish `spike_sigmoid_beta` (`beta` in `1/mV`) from `multiscale.mechanisms` `surrogate_beta` (width in `mV`), and choose `hill_occupancy(..., grad_mode={"exact", "regularized", "surrogate_zero"})` explicitly when `hill_n < 1`.

## STOP
- Any FAIL; `NOT_APPLICABLE` where the claim needs the configured side.

## VERIFY
- PASS on the run, FAIL on the counterexample, both recorded.

## DONE
- Claim tied to property verdicts with evidence, plus the counterexample that fails.
