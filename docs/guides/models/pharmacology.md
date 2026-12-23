# Drug effects

`jaxfne.multiscale` turns an infusion into a change of a circuit parameter in three steps:

1. **Concentration.** Linear compartments give the plasma concentration, and an effect site
   follows it with its own delay (pharmacokinetics).
2. **Occupancy.** A Hill curve gives the fraction of receptors bound (pharmacodynamics).
3. **Effect.** The occupancy scales a conductance or shifts a drive.

The operators hold for any drug. The numbers on this page are illustrative and describe no
particular one; take real values from a published model of the drug.

## Equations

The compartments \(C\) and the effect site \(c_e\) follow

$$\frac{dC}{dt} = A\,C + \frac{s\,I(t)}{V_1}\,e_1, \qquad \frac{dc_e}{dt} = k_{e0}\,(C_1 - c_e),$$

with the rate matrix \(A\) (1/s), infusion \(I\), input scale \(s\) and central volume \(V_1\) (L).
The occupancy and the effect are

$$o = \frac{E_{\max}\,c_e^{\,n}}{EC_{50}^{\,n} + c_e^{\,n}}, \qquad
g = g_0\,(1 + \gamma\,o) \quad\text{or}\quad g = g_0 + \gamma\,o .$$

A positive gain \(\gamma\) strengthens the target and a negative one weakens it.

## Infusion and washout

One compartment, infused for 30 s and then left to wash out:

```python
import jax
import jax.numpy as jnp
from jaxfne.multiscale import (
    CompartmentPKParams, allosteric_modulation, hill_occupancy, step_compartment_pk,
)

pk = CompartmentPKParams(
    rate_matrix_per_s=jnp.array([[-0.5]]),  # elimination, 1/s
    input_scale=1.0,
    k_e0_per_s=0.5,                         # effect-site rate, 1/s
    volumes_L=jnp.array([1.0]),
)
dt_s = 0.1
infusion = jnp.where(jnp.arange(600) < 300, 1.0, 0.0)


def step(state, rate):
    return step_compartment_pk(state, rate, dt_s, pk, integrator="exp")


_, c_effect = jax.lax.scan(step, jnp.zeros(2), infusion)
occupancy = hill_occupancy(c_effect, ec50=1.0)
g_scale = allosteric_modulation(1.0, occupancy, gain=0.5)
print(float(c_effect[299]), float(occupancy[299]), float(g_scale[299]))  # near 2, 2/3 and 4/3
```

With elimination rate \(k\), the concentration settles at \(s\,I/(V_1 k)=2\). An \(EC_{50}\) of 1 then gives an
occupancy of 2/3, and a gain of 0.5 raises the conductance by a third.

`integrator="exp"` uses the matrix exponential, which is exact for a constant infusion up to
rounding. In float32 it overflows to NaN at extreme steps (seen at `dt_s=1e6`). The default `"rk4"` needs a step that is short against the fastest rate.

## In a network

The rule `pkpd_modulation` runs the same three steps inside a simulation. It scales the inhibitory
synapses (those of negative weight) by default; `target_edge_mask` picks other synapses, and
`gain_bias` with `target_neuron_mask` shifts the drive of chosen neurons.

```python
import jaxfne as jtfne
import jaxfne.hdp_rules_pkpd  # registers pkpd_modulation


def run(infusion_rate):
    drug = {"infusion_rate": infusion_rate, "ec50": 0.01, "gain_w": 2.0, "k_e0_per_s": 50.0}
    cfg = (
        jtfne.build_laminar_column(n=40, ei_profile="canonical")
        .runtime(enable_hdp=True,
                 hdp_params={"hdp_rule": "pkpd_modulation", "hdp_rule_params": drug})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"], n_contacts=4)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    return jtfne.simulate(jtfne.construct(cfg), duration_ms=100.0, dt_ms=0.5, seed=0)


control, drug = run(0.0), run(50.0)
print(float(abs(control.V_m - drug.V_m).max()))  # above 0: the drug changes the voltages
```

Compare against the run with `infusion_rate=0.0` and the same seed. The rates here are fast so
that the effect appears within 100 ms.

**Limits.** The rule keeps the scale factor at or above `min_w_scale` (default `1e-4`), so a full block
and a change of sign are outside its range. Once the rule is on, the magnitude of every synapse is clipped to
`[1e-4, 50]`, at any dose and for synapses outside the target too: a weight of 0 becomes `1e-4` and one of 80
becomes 50. Keep the weights inside that range, because the control run is clipped in the same way. See
[the lower-bound constraint](../state/hdp.md#pkpd_modulation-lower-bound-constraint).

### On AdEx cells

`construct` refuses `enable_hdp` for the `adex` and `adex2comp` families. Pass the rule at run time, in the
`RuntimeConfig` of the simulation. These families store every weight as a positive conductance, so the default
target is empty and `target_edge_mask` has to name the synapses:

```python
import numpy as np

adex = jtfne.construct(
    jtfne.Configuration()
    .network(name="pair", n=20, cell_types={"E": 0.8, "PV": 0.2})
    .emitter(family="adex", adex_decay="exp", adex_step_order="default")
    .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
    .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": -80.0})
    .connections(name="e_pv", source={"cell_type": "E"}, target={"cell_type": "PV"},
                 probability=0.5, weight=1.0, mechanism="ampa", delay_ms=1.0, sampling="bernoulli")
    .connections(name="pv_e", source={"cell_type": "PV"}, target={"cell_type": "E"},
                 probability=0.5, weight=2.0, mechanism="gaba", delay_ms=1.0, sampling="bernoulli")
    .connectivity(edge_seed=1)
)
is_gaba = np.asarray(adex.static["adex"]["receptor"]) == 1  # second mechanism declared
rule = {"infusion_rate": 50.0, "ec50": 0.01, "gain_w": 2.0, "k_e0_per_s": 50.0,
        "target_edge_mask": is_gaba}
runtime = jtfne.RuntimeConfig(
    enable_hdp=True, hdp_params={"hdp_rule": "pkpd_modulation", "hdp_rule_params": rule})
adex.simulate(jtfne.Simulation(duration_ms=100.0, dt_ms=0.1, runtime=runtime))
g_final = np.asarray(adex.last_hdp_diagnostics()["w_final"])
print(g_final[is_gaba].mean(), g_final[~is_gaba].mean())  # GABA rises from 2 to near 6 nS; AMPA stays 1
```

## Fit a dose

All operators are differentiable. For a Hill exponent below 1 the slope at zero concentration is
infinite; `hill_occupancy(..., grad_mode="regularized", c_eps=1e-3)` gives a finite one, and
`grad_mode="surrogate_zero"` replaces it by 0.

## See also

- [Couple models across scales](coupled_systems.md): a slow drug model joined to a fast neuron model
- [Pharmacology and multiscale API](../../reference/api/model/multiscale.md)
- Examples: [three-cell motif](https://github.com/HNXJ/jaxfne/blob/main/examples/propofol_three_cell_motif_tutorial.py)
  and [80-cell circuit](https://github.com/HNXJ/jaxfne/blob/main/examples/propofol_multiscale_flagship.py)
