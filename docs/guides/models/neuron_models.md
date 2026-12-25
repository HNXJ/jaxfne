# Choose a neuron model

A model family sets the equations of one unit: a point neuron, a two-compartment neuron, a rate
unit or a whole cortical column. The wiring, the stimulus and the readouts keep the same grammar.

## Families

| Family | One unit is | Choose it for | Declare it with |
|---|---|---|---|
| `izhikevich` | a point neuron with a recovery variable | large laminar circuits; the default | `Configuration`, `NeuronalTensor` |
| `lif` | a leaky integrate-and-fire neuron with refractory and adaptation terms | event-driven learning models | `NeuronalTensor` |
| `adex` | a conductance-based adaptive exponential neuron | receptor time constants and reversal potentials | `Configuration`, `NeuronalTensor` |
| `adex2comp` | an `adex` soma joined to a dendrite | dendritic input and a current dipole per cell | `Configuration`, `NeuronalTensor` |
| `hh` | a Hodgkin-Huxley neuron with graded synapses | sodium and potassium currents, spike shape | `Configuration` |
| `rate` | a firing-rate population | large-scale models with a few populations per layer | `NeuronalTensor` |
| `jansen_rit` | a cortical column of three populations | EEG-like rhythms from a neural mass | `Configuration` |
| `homeostatic_ei` | a minimal excitatory-inhibitory pair with a hidden state | checks of homeostasis rules | `Configuration` |

`construct` refuses a family that has no route for the way it was declared, and names it in the
error.

## Try a neuron

Pick a preset or move a slider. The presets are the classes of Izhikevich (2003): RS regular
spiking, IB intrinsically bursting, CH chattering, FS fast spiking, LTS low-threshold spiking and
RZ resonator.

<div data-live="neuron">This widget needs JavaScript. It solves the neuron equations in the browser and gives no replication evidence.</div>

## Declare a family

With a `Configuration`, name the family in `emitter`:

```python
import jaxfne as jtfne

cfg = (
    jtfne.Configuration()
    .network(name="adex_pair", n=20, cell_types={"E": 0.8, "PV": 0.2})
    .emitter(family="adex", adex_decay="exp", adex_step_order="default")
    .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
    .connections(name="e_pv", source={"cell_type": "E"}, target={"cell_type": "PV"},
                 probability=0.5, weight=1.0, mechanism="ampa", delay_ms=1.0,
                 sampling="bernoulli")
    .connectivity(edge_seed=1)
)
signals = jtfne.construct(cfg).simulate(jtfne.Simulation(duration_ms=20.0, dt_ms=0.1))
print(signals.V_m.shape)  # (200, 20)
```

With a `NeuronalTensor`, name it per neuron type in `NeuronType.emitter`
(see [NeuronalTensor](../../reference/api/model/neuronal_tensor.md)).

## Build your own cell

`ChannelSpec` and `build_conductance_cell_step` make a one- or two-compartment cell from ion
channels that you write: see
[Pharmacology and multiscale API](../../reference/api/model/multiscale.md#cells-from-ion-channels).

## See also

- [Emitters API](../../reference/api/model/emitters.md): parameters, units and kernels per family
- [Couple models across scales](coupled_systems.md): join families that run at different time steps
- [Drug effects](pharmacology.md): change receptors and excitability with a concentration
