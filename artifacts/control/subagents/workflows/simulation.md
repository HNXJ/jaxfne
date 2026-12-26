# simulation (reusable subagent)

Purpose: execute unified microscale and macroscale simulations through the
canonical JaxFNE pipeline (`CircuitSpec -> construct -> Model -> simulate ->
Signals`).

Pool role: owns end-to-end simulation setup, execution, readout inspection, and
replay provenance; must not own API redesign, release decisions, or unverified
scientific claims.

## Procedure

```text
discover → construct → simulate → inspect → verify → stop
```

1. **Discover:** query `jaxfne.public_surface.discover_capabilities(...)` and
   check `available=False` diagnostics before selecting optional extras
   (`jaxley`, `[viz]`, `[jnwb]`).
2. **Construct:** build one canonical spec combining microscale
   (`NeuronalTensor` spiking/compartmental populations or optional `jaxley`
   morphologies) and/or macroscale (`jansen_rit`, `rate`,
   `multiscale.{pkpd,mechanisms,coupling}`) nodes via `jaxfne.construct(...)`.
3. **Simulate:** run via `jaxfne.simulate(model)` or `jaxfne.agent.simulate(...)`
   with explicit `duration_ms`, `dt_ms`, `dtype`, and `seed`. Record config,
   seed, and package version for replay.
4. **Inspect & verify:** read observables via `jaxfne.agent.observe(run, key)`
   (including `SphereForward` EEG/MEG, `experimental_poisson_1d`,
   `line_source_lfp`, `kernel_lfp`, or ephaptic operators) and confirm
   `jaxfne.agent.verify(run, "finite")["status"] == "PASS"`. Keep
   `RELATIVE_PROXY` distinct from calibrated physical quantities.
5. **Stop:** return:

```text
SPEC_AND_ENTRY
CONFIG (duration_ms, dt_ms, dtype, seed)
OBSERVABLES (key, units, epistemic level)
VERIFY_STATUS
ISSUES
```
