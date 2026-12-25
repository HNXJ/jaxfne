# RBS, RBD, and HDP

See [RBS/RBD/HDP doctrine](../../theory/doctrine/rbs_rbd_hdp.md) for the canonical RBS container definition (\(\mathbf H_i(t)\in\mathbb R^{d_H}\), finite-dimensional dependency-state, typed gain maps) and the coupled dynamics \(\dot{\mathbf x}=F_x,\ \dot{\mathbf H}=F_H,\ \dot{\mathbf W}=F_W\) (HDP only, \(\dot W=0\) remains RBD). Coordinates may be \(H_k=z_k/z_k^\star\) or reduced \(H_k=\mathcal R_k(\mathbf z)\); RBD covers adaptation, memory and delayed coupling without requiring plasticity. RBS is relative: its variables need not be normalized physical quantities; homeostasis is a regime of selected \(F_H\); the definition of RBS does not depend on it.

### Canonical Definitions

- **RBS is the relative biophysical state $H$**.
- **RBD defines $H$ dynamics**: Relative Biophysical Dynamics governs the evolution of $H$ ($\dot{H} = F_H$).
- **HDP defines parameter dynamics such as $W$ and may depend on $H$**: Hidden-state Dependent Plasticity governs parameter updates ($\dot{W} = F_W(x, H, W)$).
- **$H$ may exist and evolve while parameter plasticity is absent**: When $\dot{W} = 0$, $H$ still provides state memory, recovery, and dynamic excitability control under pure RBD.

Implemented: `H` has dynamics only on the HDP route (`enable_hdp=True`), through its controller gains. With `K_HDP=K_w_ctrl=0` and `K_ctrl=5` it evolves and the weights stay fixed. `H` is frozen only when all controller gains are 0 (the `RuntimeConfig` default); the `DEFAULT_HDP` preset (`K_ctrl=5`) moves it ([tutorial 06](../../tutorials/extend/06_add_state.md)).

Full Markov continuation requires the complete dynamical state
\(\mathcal X_t=(\mathbf x_t,\mathbf H_t,\mathbf W_t,\mathcal B_t,\ldots)\),
including delay history \(\mathcal B_t\) when finite edge delays are enabled
(Protocol D). See `artifacts/project_sources/4_tfne_theory_and_neural_tensor.md`
§2.3 and `docs/theory/doctrine/rbs_rbd_hdp.md`.

Public API names (`enable_hdp`, `hdp_params`, `DEFAULT_HDP`, `h_state_*`) are
compatibility surfaces; the acronym **HDP** denotes Hidden-state Dependent
Plasticity.

`enable_homeostasis` and `enable_hdp` are mutually exclusive `RuntimeConfig`
fields.

For the principal executable generalized-\(H\) demonstration, see the
[controllability / reachability étude](../../etudes/hdp_controllability_reachability.md).

## Locality and shape

| locality | RBS \(H\) shape | role |
|----------|-----------------|------|
| `node` | \((N, d_H)\) or \((N,)\) when \(d_H=1\) | per-neuron RBS on the edge-list kernel |
| `population` | \((d_H,)\) for a single population summary | population-local RBS (supported \(d_H=2\) in current release) |

Public population semantics: set `h_state_locality="population"` with the
adaptive-parameter coefficients (`controller_*`, channel masks, bounds).
The runtime resolves the internal dispatch; callers do not supply MVC-specific
rule identifiers.

### Population-branch parameter scope

The population-restoring branch (`h_state_locality="population"`) is a
**two-coordinate signed controller** and does **not** consume the node-branch
gain parameters. The following `hdp_params` keys are accepted for API
compatibility but are **inert on the population branch by design** (they have
no effect there, and are not silently reinterpreted): `alpha`, `beta`,
`gamma`, `delta`, `C_spike`, `rho_passive`, `K_ctrl`, `K_HDP`, `K_w_ctrl`,
`H_boost_gain`, `h_state_readout`, `h_state_coupling`, `H_min`, `H_max`. The
population branch uses `controller_*` coefficients, the channel masks
(`m_ei_edge_mask`, `e_neuron_mask`), and channel bounds
(`theta_m_EI_bounds`, `theta_eta_a_bounds`) instead. This is a documented
inert-by-design surface, rather than a hidden behavior change.

## Continuation scope

| function | status |
|------------|--------|
| Node-local RBS continuation (`DynamicState`, `return_state=True`) | supported for scalar and vector \(d_H\) on the edge-list HDP kernel |
| Population-local RBS continuation | not supported in 0.4.13+ (explicit error) |
| Continuation with nonzero edge delays | supported when complete required delay/history state \(\mathcal B_t\) (`delay_state`) is carried; continuation lacking required delay state is rejected explicitly |

## Scalar node HDP kernel (compatibility form)

The scalar node form uses one RBS coordinate per neuron, \(d_H=1\), and
couples activity, synaptic budget, and weight adaptation in one loop. The
general rule supports \(d_H>1\) with optional readout and coupling.

## Node control law

```
tau_i * dH_i/dt = alpha*I_syn_i + beta - gamma*H_i*r_i - delta*W_i
                  + rho_passive/H_i**2 + K_ctrl*(1 - H_i) - dC/dH_i
```

`tau_i = tau_0_ms * size_i**3` (cube law; size depends on
cell type via `size_scale_by_cell_type`, or an explicit `size_scale_override`:
default E `relative_size=5.0` integrates `H` exactly $5^3/1^3 = 125$ times slower
than `relative_size=1.0`). The terms are synaptic income (`alpha`), a constant
bias (`beta`), an H-taxed activity drain (`gamma`), a weight-budget drain
(`delta`), passive income (`rho_passive`), and a linear restoring control
(`K_ctrl`), plus an optional barrier term.

```
Delta_H_ij = H_post - H_pre
w_ij = q_ij * m_ij,  q_ij in {-1, +1}

dm_ij/dt = q_ij * K_HDP * phi(Delta_H_ij) * m_ij
           + K_w_ctrl * (m0_ij - m_ij)
```

For the difference family, `phi(x) = x` for `signed_linear` and
`phi(x) = x*abs(x)` for `signed_quadratic`. `hebbian_product` is a separate
product modulation with `phi = H_pre*H_post`. Pre/post
RBS coordinates are not compared.

Use explicit null names (see `4_tfne_theory_and_neural_tensor.md` §8.4):

```
N_W^HDP       K_HDP * phi(Delta_H_ij) * m_ij = 0
N_H           dH_i/dt = 0 and C_spike * spike_i = 0   (RBS-dynamics null)
N_system      full X_t, W match baseline under matched PRNG/inputs
```

`K_HDP=0` nulls the difference/product weight term, but does not disable the
RBS equation or `K_w_ctrl`. `K_ctrl` and `K_w_ctrl` are independent controls:
the former restores `H` toward 1, while the latter restores edge magnitude
`m_ij` toward its declared baseline `m0_ij`.

### `disconnected_null` under HDP — floor-constrained adaptive null

`ablation="disconnected_null"` zeroes every edge weight before the HDP kernel
entry (`_model_simulate.py`). It is **not** a literal disconnection on the HDP
path: the HDP weight dynamics still run and re-clip each edge to the adaptive
floor `|w| ≈ w_floor` (kernel default `1e-3`; the shipped `DEFAULT_HDP` preset
ships `0.01`: see `jaxfne/hdp_network.py`), so a floor-strength recurrent
current contribution remains.

**Guaranteed property (default/standard HDP gain regimes, including the
shipped `K_HDP=0.01`, `K_ctrl=5.0` acceptance runtime):** weights stay at the
floor scale. They never grow beyond ≈ a few × `w_floor`. This is the causal
property the null is designed to test.

**Boundary:** the guarantee holds for the gain regimes exercised by the
acceptance suite. With explicitly elevated HDP gains (`C_spike > 0`,
`K_HDP > 1`, `alpha/beta/gamma/delta > 0`), the weight ODEs are no longer
null and can drive `|w|` above the floor (up to the hard `w_ceiling` clip) even
with zeroed initial weights. `disconnected_null` zeroes the *initial* weights;
it does not freeze the adaptive dynamics. For a strictly zero-current control,
use `disconnected_null` with `enable_hdp=False` (the non-HDP kernel keeps the
zeroed weights, giving no recurrent contribution), or silence the population
directly.

### Generalized RBS

The general RBS associated with entity `i` is:

$$H_i(t)\in\mathbb{R}^{d_H}.$$

The canonical sparse edge-list execution propagates it with:

$$H_{t+1}=F_H(H_t,X_t,U_t,\Theta_t).$$

Adaptation rules may consume the full state:

$$\dot{\Theta}=G_\Theta(H_{\mathrm{pre}},H_{\mathrm{post}},X,\Theta).$$

`h_state_dim=1` preserves the external legacy shape `(n_neurons)`. For
`h_state_dim>1`, `H` has shape `(n_neurons, h_state_dim)` and its coordinates
follow componentwise dynamics by default. An optional `h_state_coupling`
matrix supplies the initial supported coupling mechanism; omitting it means
zero coupling.

### Per-coordinate H inventory

Each H coordinate is declared by its `(meaning, domain, R_k, Gamma_k)` tuple
(see [relative-quantity grammar](../../theory/doctrine/relative_quantity_grammar.md)). The
shipped kernels declare:

| Coordinate | Meaning | Admissible domain | Reference | Update rule `R_k` | Gain mapping `Gamma_k` |
|---|---|---|---|---|---|
| Node `H_i` (default `d_H=1`, shape `(N,)` or `(N, d_H)`) | relative hidden biophysical state (availability for the difference/product weight families) | `[H_min, H_max] = [0.1, 10.0]` via explicit clamp; per-coordinate arrays allowed | `H* = 1` (multiplicative availability; init `1.0`) | `τ_i·dH/dt = α·I_syn + β − γ·H·r − δ·W_i + ρ/H_i² + K_ctrl·(1−H_i) − dC/dH_i + H@coupling.T`; spike drain `H ← H − C_spike`; `τ_i = τ_0_ms·size_i³` | `h = H@readout` → `basis(H_post−H_pre)` (signed_linear), `(H_post−H_pre)·\|·\|` (signed_quadratic), `H_pre·H_post` (hebbian_product) → `dm = ±K_HDP·basis·m`; `H_boost` scales drive |
| Population `H_pop ∈ R²` (`h_state_locality="population"`, `h_state_dim` must be exactly 2) | signed deviation controller state (E/I rate-error channels) | **unbounded**: no `[H_min, H_max]` clamp on this branch; equilibrium `H* = −e/λ` (Hz-scale magnitude) | `H* = 0` deviation convention (init `0`) | `dH = (−e_vec − λ·H)/τ_H` with `τ_H` in seconds; `e_vec` = E/I rate error in Hz | `dθ = (B@H)/τ_θ` → `θ_0` edge channel and `θ_1` intrinsic channel (below) |
| `θ_0` edge channel | relative edge-magnitude gain | `[0.1, 5.0]` (`theta_m_EI_bounds`) via clip | `1.0` | `dθ = (B@H)/τ_θ` | `w_eff = sign(w_baseline)·θ_0`: **magnitude-replacing** (base magnitude not recovered at θ=1; documented limitation) |
| `θ_1` intrinsic channel | relative intrinsic-gain modulator | `[0.25, 4.0]` (`theta_eta_a_bounds`) via clip | `1.0` | `dθ = (B@H)/τ_θ` | `a_eff = a_base·θ_1` (multiplicative; θ=1 ⇒ `a_eff = a_base`) |

The current scalar HDP weight rule uses one supported adaptation-specific
readout:

$$h_i=R_H(H_i).$$

The initial implementation supports the linear form `r^T H_i`, configured with
`h_state_readout`; when omitted, the first coordinate is selected.

```python
runtime_hdp = jtfne.RuntimeConfig(
    enable_hdp=True,
    hdp_params={
        "h_state_dim": 2,
        "h_state_readout": [0.5, 0.5],
        "h_state_coupling": [[-0.02, 0.01], [0.01, -0.02]],
        "noise_scale": 0.0,
    },
)
signals, state = jtfne.simulate(
    model, duration_ms=10.0, dt_ms=0.5, runtime=runtime_hdp,
    return_state=True,
)
```

The continuation state carries vector `H` without a second state
representation. Ordinary and continuation HDP dispatch share the same
deterministic per-step PRNG rule, so matched scalar runs stay identical.
Readout and coupling dimensions are validated explicitly.

## Built-in emitter (per-step kernel)

Enable it on the runtime. The built-in Izhikevich kernel applies the weight
ODEs each step. After simulation, read the controller diagnostics from the
model.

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
          enable_hdp=True,
          hdp_params={"K_HDP": 0.01, "tau_0_ms": 200.0, "K_ctrl": 5.0,
                      "barrier_c": 0.01, "barrier_d": 0.01},
      )
)
model   = jtfne.construct(cfg)
signals = jtfne.simulate(model)

diag = model.last_hdp_diagnostics()   # {"H_trace": ..., "w_trace": ..., ...}
```

`hdp_params` keys:

| Key | Meaning |
|-----|---------|
| `K_HDP` | Gain on the selected difference/product weight term (`0` = `N_W^HDP`; does not disable RBS dynamics or `K_w_ctrl`) |
| `tau_0_ms` | Base time constant multiplying `size_i**3` (cube law) |
| `size_scale_by_cell_type`, `size_scale_override` | Per-cell-type (or per-neuron) `size_i` for the cube-law `tau_i`; must be forwarded explicitly; see note below |
| `alpha`, `beta`, `gamma`, `delta`, `C_spike` | RBS income/spending terms; `C_spike` is the discrete spike drain |
| `rho_passive` | Passive RBS income term, stronger at low positive H |
| `K_ctrl` | RBS restoring control gain pulling `H_i` back toward 1.0 |
| `K_w_ctrl` | Independent edge-magnitude restoring gain toward `abs(edges.weight)` |
| `barrier_c`, `barrier_d` | Barrier-term coefficients near the `H_min`/`H_max` clamps |
| `h_state_dim` | RBS dimensionality; `1` keeps legacy `(n_neurons)`, larger values use `(n_neurons, h_state_dim)` |
| `h_state_readout` | Linear readout vector for the current scalar HDP weight rule; defaults to the first coordinate |
| `h_state_coupling` | Optional square component-coupling matrix; omitted means zero coupling |
| `record_weight_trace` | Default `True`. Set `False` to skip stacking the per-step, per-edge weight trace (`w_trace`) -- see below |

`model.last_hdp_diagnostics()` returns `H_final`/`H_trace` (shape
`(n_steps, n_neurons)` for scalar H or `(n_steps, n_neurons, h_state_dim)` for
vector H) and `w_final`/`w_trace` (shape `(n_steps, n_edges)`)
from the most recent `enable_hdp=True` run, or `None` if the last run had it
off.

**Memory at scale:** `w_trace` is `(n_steps, n_edges)`, which dominates
memory for large networks run over many steps (e.g. 10,000 steps x
2,000,000 edges x 4 bytes = 80GB -- a real reproduced OOM). Scalar `H_trace`
and spike/voltage traces use `(n_steps, n_neurons)`; vector `H_trace` uses
`(n_steps, n_neurons, h_state_dim)`. These remain ~100x smaller at a typical
`max_in_degree`, so `w_trace` sets this memory cost. If you don't need the
full per-step weight history, set `hdp_params={"record_weight_trace": False, ...}`
-- `w_final` (the terminal weights) and HDP's actual dynamics are
unaffected either way; only `w_trace` becomes `None`.

## Barrier equilibrium (a numerical-methods result, independent of biology)

The barrier term contributes an asymmetric double-barrier potential

$$C(H) = \frac{\text{barrier\_c}}{H - H_{min}} + \frac{\text{barrier\_d}}{H_{max} - H}$$

to `dH/dt` (as `-dC/dH`), repelling `H` from both clamp boundaries. Setting
`dC/dH = 0` gives the potential's minimum:

$$\frac{\text{barrier\_d}}{\text{barrier\_c}} = \left(\frac{H_{max}-1}{1-H_{min}}\right)^2$$

Solving for the minimum to sit exactly at the target equilibrium `H* = 1`
requires ratio \(100\) at canonical `H_min=0.1`, `H_max=10.0`. See
`tests/test_hdp_barrier_equilibrium.py`.

### Forward invariance, discrete clamping, stability, and scope

- **Continuous-time forward invariance:** In the continuous-time ODE (with unfloored denominators and `barrier_c > 0`, `barrier_d > 0`), the barrier term `-dC/dH = barrier_c/(H - H_min)**2 - barrier_d/(H_max - H)**2` diverges at `H_min` and `H_max`, making the open interval `(H_min, H_max)` forward-invariant (`tests/test_hdp_barrier_equilibrium.py`).
- **Discrete explicit-Euler clamping:** The simulator integrates `dH/dt` with explicit forward Euler and floors barrier denominators at `barrier_eps = 1e-3`, so a finite step can overshoot `(H_min, H_max)`. The per-step `[H_min, H_max]` clamp (`jnp.clip` in `jaxfne/emitters.py`) guards explicit-Euler overshoot and is distinct from continuous-time forward invariance.
- **Boundedness vs stability:** Boundedness under the `[H_min, H_max]` clamp and dynamical stability are separate claims. On the frozen W3b parameter-domain lattice (`2187` cells), `243` cells classify `D` (dormant), `0` classify `S` (robustly stable active HDP), `0` classify `C`, `0` classify `U`, and `1944` classify `X` (active, stability-unresolved), leaving HDP stability unresolved.
- **Scope:** Hidden-state `H` coordinates are outside the core claim.

## Tensor-first: enabling HDP on a NeuronalTensor-built Model

The recipe above builds the `Model` via `Configuration`. HDP works identically
on a `Model` built from a `NeuronalTensor`. Pass an explicit
`runtime=RuntimeConfig(enable_hdp=True, ...)` override to `simulate()`:

```python
import jaxfne as jtfne
jtfne.enable_x64()

E, PV = jtfne.NeuronType.make("E", fraction=0.9), jtfne.NeuronType.make("PV", fraction=0.1)
tensor = jtfne.NeuronalTensor(areas=[
    jtfne.Area(name="V1", layers=[jtfne.Layer(name="L4", n_neurons=100, neuron_types=[E, PV])])
])
model = jtfne.construct(tensor, jtfne.RuntimeConfiguration(seed=0, duration_ms=1000.0, dt_ms=0.5))

runtime_hdp = jtfne.RuntimeConfig(enable_hdp=True, hdp_params={
    "K_HDP": 0.01, "tau_0_ms": 200.0, "K_ctrl": 5.0,
    "size_scale_by_cell_type": {"E": 2.0, "PV": 1.0},
})
signals = jtfne.simulate(model, duration_ms=1000.0, dt_ms=0.5, seed=0, runtime=runtime_hdp)
diag = model.last_hdp_diagnostics()
```

## Fluent verb

`Configuration.hdp(relative_baseline=1.0, **kwargs)` mirrors
`Configuration.homeostasis(...)`: `relative_baseline=1.0` is the identity
baseline (`enable_hdp=False`); deviating activates the HDP controller. The spec
is visible in `manifest()["hdp"]` from the first call.

## Tuned presets

`jaxfne.hdp_network.DEFAULT_HDP` and `DEFAULT_HDP_DESYNC` are frozen,
verified starting points: see `jaxfne/hdp_network.py` docstrings.

## Registering a custom rule (ADVANCED)

`jaxfne.register_hdp_rule` (with `HDPRuleDescriptor`, `HDPRuleUpdate`,
`HDPRuleContext` from `jaxfne.hdp_rule`) registers a finite-state
plasticity rule by name without touching simulation dispatch. The
descriptor declares coordinates (`h_coords`, `h_shape`), plastic targets
(subset of `edge_weight`, `drive_bias`), auxiliary layout (`none`,
`scalar`, `per_neuron`, `per_edge`, widened for multiple coordinates),
bounds, and defaults; the step function maps per-step context
(`H`, `aux`, spikes, delayed arrivals, rule key) to an `HDPRuleUpdate`. Its rates
`dH`, `d_aux`, `d_theta` are added as `dt * d`; since 0.5.9 its per-event jumps
`jH`, `j_aux`, `j_theta` are added once, with no `dt` factor, after the rate term
and before the clip (0.5.8 has only the rates, where a jump `j` is written as the
rate `j / dt`). On the Izhikevich route the input current
`drive + schedule + drive_bias + syn + noise` enters $\dot v$ directly, so
`drive_bias` is in mV/ms (the Izhikevich equation's current unit) and
`edge_weight` is that current per unit of the edge's synaptic trace.
The AdEx `construct()` route refuses `enable_hdp` in the `Configuration`; pass a registered rule at run time with `Simulation(runtime=RuntimeConfig(enable_hdp=True, hdp_params=...))` ([example](../models/pharmacology.md#on-adex-cells)).
Select it with `hdp_params={"hdp_rule": name, "hdp_rule_params": {...}}`.
Registration and run-time checks reject bad input:

- at registration: unknown layouts, targets, and inverted bounds;
- at run time: undeclared update keys.

### Discrete-map semantics and consistency order

Every registered rule executes a discrete step map `(h_t, x_t; s) -> (h_{t+1}, y_t)` at step size `dt`: continuous rate terms integrate by explicit forward Euler `x + dt * dx`, while exact-exponential and per-event jump rules evaluate discrete factors `exp(-dt / tau)` and unscaled jump increments `jx`. The 8 core registered rules fall into two consistency classes (`tests/test_hdp_discrete_map_dt.py`):

| Core rule | Consistency order | Discrete-map mechanism | Verified limit / invariant |
|---|---|---|---|
| `synthetic_presyn_gain` | `euler_O_dt` | Forward-Euler `dH = -gamma * (H - 1)` plus per-event jumps `jH`, `jw` | `O(dt)` convergence of `H(T)` to `1 + (H0 - 1) * exp(-gamma * T)` |
| `eligibility_trace_gain` | `euler_O_dt` | Forward-Euler `dH`, `dE = -E / tau_e`, `dw = k_w * H * E * \|w\|` plus `jH`, `jE` | `O(dt)` convergence of `E(T)` and `w(T)` to analytic exponentials |
| `trace_ltp` | `exact_discrete_exp_jump` | Jump-then-decay `H <- exp(-dt / tau_plus) * (H + spikes)` and `dw = A_plus * H_pre * sp_post / dt` | `dt`-invariant `A_plus * exp(-Delta_t / tau_plus)` on aligned grids |
| `trace_ltd` | `exact_discrete_exp_jump` | Jump-then-decay `H <- exp(-dt / tau_minus) * (H + spikes)` and `dw = -A_minus * H_post * pre_sp / dt` | `dt`-invariant `-A_minus * exp(-Delta_t / tau_minus)` on aligned grids |
| `trace_stdp` | `exact_discrete_exp_jump` | Joint two-coordinate exact exponential jump-then-decay traces and `dw` | `dt`-invariant combined LTP and LTD sum on aligned grids |
| `pcl_stdp` | `exact_discrete_exp_jump` | Exact `exp(-dt / tau)` traces `(ltp, ltd, ypost)` plus discrete post-spike update and L1 group norm | `dt`-invariant match to N'dri et al. (2025) Eqs. 4-11 (`norm=0` and `norm=1`) |
| `istdp_vogels2011` | `euler_O_dt` | Forward-Euler trace decay `dA/dt = -A / tau` (`A <- A * (1 - dt / tau) + sp`) on AdEx route | `O(dt)` convergence to `eta * (exp(-Delta_t / tau) - alpha)` |
| `ephaptic_field` | `euler_O_dt` | One-step `drive_bias` lag (`phi(v_t)` applied at `t + 1`) plus forward-Euler Izhikevich step (`1/ms` `alpha`) | `O(dt)` convergence under fixed `alpha` (`1/ms`) on Izhikevich route |

## Ephaptic lateral voltage coupling (`ephaptic_field`)

`ephaptic_field` (module `jaxfne.hdp_rules_ephaptic`; the registry name is historical) is a
distance-weighted lateral voltage coupling. It uses the HDP registry as a carrier only: it is
neither RBD nor HDP dynamics and is not derived from the source-field chain. Each neuron
receives a coupling term from its neighbours' membrane potentials:

$$\Phi_i=\alpha\sum_j M_{ij}\,(v_j-v_{\mathrm{rest}}).$$

\(\Phi\) enters the membrane through `drive_bias` (AdEx, two-compartment AdEx, Izhikevich and
LIF routes): the coupling set during step \(t\) is computed from the voltages after step \(t\)
on all four routes and applied at step \(t+1\). \(\alpha\) carries the route's input unit per
mV: `1/ms` on Izhikevich, and physical rate (`mV/ms` per mV = `1/ms`) on LIF via exact
zero-order-hold (ZOH) injection; on AdEx the input is the capacitance-scaled current
`C_pF * drive_bias` (pA; `Cs_pF * drive_bias` on the soma of two-compartment AdEx;
`jaxfne/hdp_rules_ephaptic.py`). `v_rest` has no
default. `alpha` and `v_rest` must be finite real numbers (a traced value passes, and so does a
number that converts to a finite float, such as `Fraction`); in a params dict written by hand,
`alpha` may be per neuron and `v_rest` per pair. A kernel built for another number of positions
than the model has neurons is refused: `ephaptic_kernel` returns that number as `n`, and a kernel
for a block of a larger model needs `n` set to the model's neuron count. Non-integer or negative
ids, unequal array lengths (one scalar `weight` serves every pair), complex weights and
non-finite weights are refused as well. \(M\) is sparse: `ephaptic_kernel(positions, sigma=..., cutoff=...)` gives
\(M_{ij}=e^{-d_{ij}^2/2\sigma^2}\) for \(0<d_{ij}\le\) cutoff (coincident positions give no
pair), rows normalized to 1 by default (a row whose weights all underflow stays 0;
`normalize="none"` keeps the raw Gaussian). \(\alpha=0\) leaves `drive_bias` at 0 and
reproduces the rule-free run on the same backend: through `simulate()`, the rule-free run with
`recurrent_backend="edge_list"`, since an engaged rule always runs the edge-list kernel. An imposed (exogenous) field enters as a drive schedule.

```python
from jaxfne.hdp_rules_ephaptic import ephaptic_kernel, ephaptic_rule_params

k = ephaptic_kernel(positions, sigma=15.0, cutoff=40.0)
hdp_params = {"hdp_rule": "ephaptic_field",
              "hdp_rule_params": ephaptic_rule_params(k, alpha=0.02, v_rest=0.0)}
```

### `pkpd_modulation` lower-bound constraint

`pkpd_modulation` applies incremental multiplicative edge-weight updates
`(w_scale_next / w_scale_prev) - 1`, which require strictly positive scaling
factors for reversible washout and recovery. `w_scale_next` is therefore
clamped from below at `min_w_scale > 0` (default `1e-4`, aligned with
`w_bounds = (1e-4, 50.0)`), and concrete `min_w_scale <= 0` raises `ValueError`.
As a modeling constraint, this rule cannot represent exact zero conductance
(`w_eff == 0`) or sign inversion (`gain_w * occ <= -1`); strong inhibition
saturates at `min_w_scale * |w_base|`.

## Stability

The built-in kernel hard-bounds its state so trajectories remain numerically
finite under extreme drive; verified in
`tests/test_homeostatic_stability_v042.py`. Bounded is not synonymous with
locally stable, asymptotically stable, or empirically stable over a specified
horizon.

## Using it as evidence

The RBS-dynamics null (`N_H`) and HDP weight-term null (`N_W^HDP`) are separate
controls; neither is full-system null equivalence.
`scripts/ed9_hdp_evidence.py` runs a 3-way ablation grid over repeated seeds.

## Interactive atlas (dark)

Dark-theme Plotly panels from a short 200 ms HDP run (dt 0.5 ms, seed 0, weight-trace recording off) of the builder-path 1000-neuron column: [Circuit schematic](https://hnxj.github.io/jaxfne/figures/hdp_1000/schema.html) · [Network 3D](https://hnxj.github.io/jaxfne/figures/hdp_1000/network_3d.html) · [Spike raster](https://hnxj.github.io/jaxfne/figures/hdp_1000/raster.html) · [LFP proxy](https://hnxj.github.io/jaxfne/figures/hdp_1000/lfp.html) · [H dynamics](https://hnxj.github.io/jaxfne/figures/hdp_1000/h_dynamics.html) · [Oscillatory response](https://hnxj.github.io/jaxfne/figures/hdp_1000/oscillatory.html)

Regenerate: `python scripts/generate_doc_page_atlases.py --slug hdp_1000`.

## See also

- [Doctrine: RBS/RBD/HDP](../../theory/doctrine/rbs_rbd_hdp.md)
- [Homeostasis](homeostasis.md): kernel-specific homeostatic excitability controller (distinct from generic RBS)
- [Configuration Grammar](../grammar/configuration_grammar.md)
- [HDP controllability / reachability étude](../../etudes/hdp_controllability_reachability.md)
