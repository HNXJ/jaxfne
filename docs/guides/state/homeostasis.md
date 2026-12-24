# Homeostasis

jaxfne includes a **homeostatic excitability controller**: a minimal computational
control that moves each neuron's firing rate toward a set-point by adapting an
intrinsic excitability bias. One extra parameter per emitter; switching
it on does three things at once:

- **Counters hyperactivity**: pulls runaway/saturated units back down.
- **Counters hypoactivity**: nudges silent units into working range. This applies where the rate trace can fall
  below its target: the Jaxley emitter below, or a built-in run resumed from such a state. In a fresh built-in run
  with default settings the bias is zero or negative, so the controller acts as a damper of firing above the target.
- **Models short-term adaptation**: the slow rate trace yields spike-frequency
  adaptation.

It is a *control method*, rather than a claim of a biological plasticity mechanism; a
restoring controller on excitability, useful as stabilizer and as adaptation
proxy. jaxfne is the mathematical backend; the configuration sets the
controller's role in a model.

## The control law

Per neuron, a slow activity trace `r` tracks recent firing; a restoring bias `g`
adds to the input current:

```
r ← clip(r_star + decay · (r − r_star) + alpha · spike, 0, r_max)   # built-in kernel, starts at r_star
r ← decay · r + (1 − decay) · window_rate                           # Jaxley emitter
g  = clip(k_gain · (r_star − r), g_min, g_max)   # over-active → g < 0, under-active → g > 0
I  ← I + g                                        # built-in; Jaxley adds a scaled g and clips the current
```

`k_gain` is the single dial. **`k_gain = 0` disables the controller; a clean
null control** for ablation runs. The default `k_gain = 1.0` is a gentle
in-band nudge.

## Built-in emitter (per-step kernel)

Enable it on the runtime. The built-in Izhikevich kernel applies the bias each
step. After simulation, read controller diagnostics from the model.

```python
import jaxfne as jtfne
jtfne.enable_x64()

cfg = (
    jtfne.build_laminar_column(n=1000)
      .set_emitter("izhikevich", "cortical_eig")
      .probes(["spikes", "V_m"])
      .field(domain="laminar_column", conductivity="proxy")
      .runtime(
          duration_ms=1000.0, dt_ms=0.5, seed=0,
          enable_homeostasis=True,
          homeostasis_params={"k_gain": 1.0, "r_star": 0.01},
      )
)
model   = jtfne.construct(cfg)
signals = jtfne.simulate(model)

diag = model.last_homeostasis_diagnostics()   # {"g_bias": ..., "r_trace": ...}
```

`homeostasis_params` keys:

| Key | Meaning |
|-----|---------|
| `r_star` | Target of the activity trace; firing above it is damped, and the trace rests at it in a silent cell |
| `k_gain` | Restoring gain (`0` = disabled / null; default `1.0`) |
| `tau_r_ms` | Time constant of the slow rate trace |
| `alpha` | Jump of the rate trace at each spike (default `1.0`) |
| `g_min`, `g_max` | Clamp on the excitability bias |
| `r_max` | Activity-trace ceiling |
| `eta` | Rate of synaptic scaling, `dw/dt = eta (r_star - r_post) x_pre` (default `0`: weights stay fixed) |
| `tau_x_ms` | Time constant of the presynaptic trace `x_pre` (default `100`) |
| `w_min`, `w_max` | Weight bounds when `eta` is on (default `-10`, `10`). A weight stops at zero and keeps its sign: excitatory weights use the part of `[w_min, w_max]` above zero, inhibitory weights the part below. `w_min > 0` therefore sets all inhibitory weights to 0, and `w_max < 0` all excitatory ones |

With `eta > 0`, `alpha >= 0` and `r_star <= r_max`, the rule itself lowers weights in a fresh run. The rate trace starts at `r_star`, each spike raises it, and it decays back to `r_star`, so `r_star - r_post` is zero or negative: excitatory weights shrink toward zero and inhibitory weights grow stronger. The rule raises weights while the trace is below `r_star`: a run resumed from such a state, `r_star > r_max`, or `alpha < 0`. Each step clips the weights to their bounds, so a weight that starts outside moves inside at the first step.

`model.last_homeostasis_diagnostics()` returns per-neuron `g_bias` and
`r_trace` from the latest `enable_homeostasis=True` run (or `None` if the
last run had it off).

## Jaxley emitter (outer-loop windowed)

The same control law wraps a [Jaxley](../interop/jaxley_interop.md) emitter, so you keep
Jaxley's channel/morphology toolset and gain the homeostasis. Because Jaxley's
`integrate` is a closed scan, the feedback runs at **window cadence** rather than
per step, and the controller is parameterized by firing rate in **Hz** (which is
dt-independent):

```python
net = ...  # a Jaxley HH Network with recordings on the controlled compartments
bridge = jtfne.JaxleyBridge(model=net)

signals, diag = bridge.simulate_homeostatic(
    duration_ms=400.0,
    base_current_nA=0.01,
    target_rate_hz=40.0,    # set-point in Hz
    k_gain=0.2,             # 0 = null
    window_ms=20.0,
    return_diagnostics=True,
)
# diag["g_bias"], diag["r_trace"], diag["rate_hz"] -> [n_windows, n_cells]
```

The injected current is hard-bounded (`current_clip_nA`) and finiteness is
verified (`strict_finite=True` raises rather than masking). The controller holds
the implicit solver in a finite regime under heterogeneous drive. See
`JaxleyBridge.simulate_homeostatic` in the Bridges API (`docs/reference/api/model/bridges.md`: repository-internal reference, excluded from the built site).

!!! warning "Stay in the monotonic f-I band (Jaxley path)"
    Jaxley single-compartment HH has a non-monotonic f-I curve (high current →
    depolarization block). Keep `base_current_nA` and the bias range inside the
    monotonic band (roughly 0.002–0.02 nA for the default compartment), so the
    controller operates where firing rate increases with current.

## Stability

Both paths are float32-safe: the built-in kernel hard-bounds its state
(`v`/`u`/synaptic variables) so dynamics stay finite under extreme drive,
and the Jaxley path hard-bounds injected current and checks finiteness. The
controller thus also keeps the numerics finite.

## Using it as evidence

Because `k_gain = 0` is a true null, comparisons stay clean: run with `k_gain = 0` and `k_gain > 0`, hold everything else fixed,
and attribute the difference (damped hyperactive units; with the Jaxley emitter also silent units recovering) to the controller. Report the null alongside the result.

## Interactive atlas (dark)

Dark-theme Plotly panels from the 1000-neuron homeostasis run above (1000 ms, dt 0.5 ms, seed 0): [Circuit schematic](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/schema.html) · [Network 3D](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/network_3d.html) · [Spike raster](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/raster.html) · [LFP proxy](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/lfp.html) · [H dynamics](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/h_dynamics.html) · [Oscillatory response](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/oscillatory.html)

Regenerate: `python scripts/generate_doc_page_atlases.py --slug homeostasis_1000`.

## See also

- Bridges API (`docs/reference/api/model/bridges.md`: repository-internal reference, excluded from the built site): `simulate_homeostatic` parameters in full.
- [Configuration Grammar](../grammar/configuration_grammar.md): where the runtime and emitter fit in the chain.
- [Jaxley Interoperability](../interop/jaxley_interop.md): real channels/morphology as emitters.
- [HDP](hdp.md): the more structured per-neuron `H_i` controller (also works tensor-first, on a `NeuronalTensor`-built `Model`) if a single `k_gain` dial here isn't enough.
