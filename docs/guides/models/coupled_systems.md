# Couple models across scales

A drug changes over seconds, a neuron within a tenth of a millisecond. `simulate_coupled_system`
runs such models together, each at its own time step, in one compiled and differentiable loop.

- A **node** (`SubsystemNode`) is a model with a state, a step function and a time step.
- An **edge** (`CouplingEdge`) sends one output of a node to one input of another, with an optional
  delay in macro steps.

## Example: a drug node drives a rate node

```python
import jax.numpy as jnp
from jaxfne.multiscale import (
    CompartmentPKParams, CouplingEdge, SubsystemNode, make_pkpd_node, simulate_coupled_system,
)

drug = make_pkpd_node(
    "drug",
    CompartmentPKParams(jnp.array([[-0.5]]), 1.0, 0.5, jnp.array([1.0])),
    {"g_inh_scale": {"base": 1.0, "ec50": 1.0, "gain": 0.5}},
    dt_ms=10.0,
)


def rate_step(rate, inputs, dt_ms, params):
    target = params["drive"] - params["inhibition"] * inputs.get("g_inh_scale", 1.0)
    rate = rate + dt_ms / params["tau_ms"] * (target - rate)
    return rate, {"rate_hz": rate}


cells = SubsystemNode("cells", rate_step, dt_ms=1.0, init_state=jnp.asarray(0.0),
                      input_units={"g_inh_scale": "dimensionless"}, output_units={"rate_hz": "Hz"})
edge = CouplingEdge("drug", "cells", "g_inh_scale", "g_inh_scale", lambda x, p: x,
                    units_src="dimensionless", units_dst="dimensionless")

n = 3000  # macro steps of 10 ms: 30 s
_, history = simulate_coupled_system(
    [drug, cells], [edge],
    params={"cells": {"drive": 20.0, "inhibition": 10.0, "tau_ms": 20.0}},
    external_inputs={"drug": {"infusion": jnp.ones(n)}},
    n_macro_steps=n, dt_macro_ms=10.0,
)
rate = history["cells"]["rate_hz"]
print(float(rate[50]), float(rate[-1]))  # falls from near 10 Hz to 6.67 Hz
```

The drug raises the inhibition by a third, from 10 to 13.3, so the rate falls from 10 to 6.7 Hz.

## Rules

- **Inputs.** Read an input that comes from an edge with a default, as above: the engine first calls each
  step function once with the external inputs alone, to learn the shapes of its outputs.
- **Time steps.** Each node's `dt_ms` must divide `dt_macro_ms`. Outputs of a node that takes several
  steps per macro step are averaged; `output_reducers` can ask for `"sum"` or `"last"`.
- **Units.** Every edge names the unit at both ends, and a mismatch is refused
  (`strict_units=True`).
- **Delays.** Until a delay of `n` macro steps has passed, the edge delivers `transform_fn(0, params)`. An
  input that multiplies, such as a conductance scale, therefore starts at 0; send the occupancy and
  build the scale in the receiving node, or let `transform_fn` add the baseline.
- **Loops.** A loop needs at least one edge with `delay_steps >= 1`.
- **Accuracy.** `coupling_order=2` uses a symmetric split step in place of the sequential one.

## Try a column

The `jansen_rit` family (see [Choose a neuron model](neuron_models.md)) is one cortical column of
three populations. Move the connectivity C, the synaptic gains A and B and the input p, and watch
the rhythm. The page runs 20 s from rest and reads the last 8 s, so a slow start-up transient does not
count as a rhythm; where the column settles to a steady level it says so.

<div data-live="jansen_rit">This widget needs JavaScript. It solves the column equations in the browser and gives no replication evidence.</div>

## See also

- [Drug effects](pharmacology.md)
- [Pharmacology and multiscale API](../../reference/api/model/multiscale.md)
- [Jaxley interoperability](../interop/jaxley_interop.md)
