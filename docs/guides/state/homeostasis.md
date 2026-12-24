# Homeostasis

jaxfne includes a **homeostatic excitability controller**: a minimal computational
control that adapts an intrinsic excitability bias of each neuron to its recent
firing, relative to a target (`r_star`, or `target_rate_hz` on the Jaxley emitter). One gain, `k_gain`, sets its
strength. Its effects:

- **Counters hyperactivity**: lowers the input of units above the target. In the built-in kernel any spike puts a unit
  above it, and with default settings the bias is at most 0.95 in magnitude (`k_gain * (r_max - r_star)`), so strongly
  driven units stay fast.
- **Counters hypoactivity** (Jaxley emitter): nudges silent units into working range. In the built-in kernel the trace
  of a silent cell rests at `r_star`, where the bias is zero. In a fresh built-in run with default settings the bias is
  zero or negative: any spike lifts the trace above `r_star`, so the controller damps firing at any rate, and fast
  cells most.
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

`k_gain` sets the strength of the bias. **With `eta = 0` (the default), `k_gain = 0` disables the controller; a clean
null control** for ablation runs. With `eta != 0` the weights still change at `k_gain = 0`. The default is `1.0` for the
built-in kernel and `0.2` for the Jaxley emitter.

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
| `r_star` | Level the activity trace starts at and relaxes to; the bias is negative while the trace is above it |
| `k_gain` | Restoring gain (`0` = zero bias; default `1.0`). The weight rule set by `eta` acts at any `k_gain` |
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
    k_gain=0.2,             # 0 = null (this route has fixed weights)
    window_ms=20.0,
    return_diagnostics=True,
)
# diag["g_bias"], diag["r_trace"], diag["rate_hz"] -> [n_windows, n_cells]
```

The injected current is hard-bounded (`current_clip_nA`) and finiteness is
verified (`strict_finite=True` raises rather than masking). The current clip
bounds the drive to the implicit solver, at any `k_gain`. See
`JaxleyBridge.simulate_homeostatic` in the Bridges API (`docs/reference/api/model/bridges.md`: repository-internal reference, excluded from the built site).

!!! warning "Stay in the monotonic f-I band (Jaxley path)"
    Jaxley single-compartment HH has a non-monotonic f-I curve (high current →
    depolarization block). Keep `base_current_nA` and the bias range inside the
    monotonic band (roughly 0.002–0.02 nA for the default compartment), so the
    controller operates where firing rate increases with current.

## Stability

Both paths are float32-safe: the built-in kernel hard-bounds its state
(`v`/`u`/synaptic variables) so dynamics stay finite under extreme drive,
and the Jaxley path hard-bounds injected current and checks finiteness. These
bounds act at any `k_gain`, including 0.

## Using it as evidence

With `eta = 0`, `k_gain = 0` is a true null, so comparisons stay clean: run with `k_gain = 0` and `k_gain > 0`, hold everything else fixed,
and attribute the difference (damped firing; with the Jaxley emitter also silent units recovering) to the controller. Report the null alongside the result.

## Interactive atlas (dark)

Dark-theme Plotly panels from the 1000-neuron homeostasis run above (1000 ms, dt 0.5 ms, seed 0): [Circuit schematic](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/schema.html) · [Network 3D](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/network_3d.html) · [Spike raster](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/raster.html) · [LFP proxy](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/lfp.html) · [H dynamics](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/h_dynamics.html) · [Oscillatory response](https://hnxj.github.io/jaxfne/figures/homeostasis_1000/oscillatory.html)

Regenerate: `python scripts/generate_doc_page_atlases.py --slug homeostasis_1000`.

## See also

- Bridges API (`docs/reference/api/model/bridges.md`: repository-internal reference, excluded from the built site): `simulate_homeostatic` parameters in full.
- [Configuration Grammar](../grammar/configuration_grammar.md): where the runtime and emitter fit in the chain.
- [Jaxley Interoperability](../interop/jaxley_interop.md): real channels/morphology as emitters.
- [HDP](hdp.md): the more structured per-neuron `H_i` controller (also works tensor-first, on a `NeuronalTensor`-built `Model`) if a single `k_gain` dial here isn't enough.
