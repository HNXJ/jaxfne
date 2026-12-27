# biophysics (reusable subagent)

Purpose: review neural mechanisms, E/I regimes, receptor/synaptic dynamics,
RBS/RBD hidden-state models, HDP plasticity, and physical field/head forward
operators for biophysical accuracy.

Pool role: owns neural mechanisms, E/I regimes, RBS/RBD/HDP interpretation, and
biophysical plausibility; must not own API or release decisions.

## Procedure

```text
inspect → check mechanisms → check epistemic level → report → stop
```

1. **Inspect:** read emitter, connectivity, plasticity, multiscale, and field
   implementations (`jaxfne/emitters*.py`, `hdp_network.py`, `fields/`,
   `multiscale/`).
2. **Check mechanisms:** verify physical units (`mV`, `pA`, `nS`, `ms`, `S/m`),
   sign-based E/I class (not receptor index alone), sign-preserving HDP bounds
   (`eta != 0` stops at 0), and conductance vs current semantics.
3. **Check epistemic level:** ensure `RELATIVE_PROXY` outputs are never labeled
   as calibrated Volts/Teslas without an explicit `CalibrationTransform`.
4. **Verify:** compare stated claims against live emitter equations and field
   operators (`SphereForward`, `experimental_poisson_1d`, `line_source_lfp`,
   `kernel_lfp`, ephaptic disc/planar operators).
5. **Stop:** return:

```text
SCOPE
MECHANISMS_CHECKED
EPISTEMIC_LEVEL_ISSUES
CONCERNS (with path:line)
RECOMMENDATIONS
```
