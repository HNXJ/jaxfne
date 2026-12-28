# Runtime API

Runtime configuration and execution helpers for neural simulations.

## Overview

The runtime module provides configuration objects for controlling JAX execution backend, device selection, numerical precision, and simulation parameters.

---

## RuntimeConfig

```python
jaxfne.RuntimeConfig(
    backend="auto", dtype="float32", jit="auto", vmap=False,
    precision="default", seed=0, n_steps=0, recurrent_backend="auto",
    edge_delivery="all_edges", synaptic_kernel="exponential", recompilation_guard="warning",
    enable_homeostasis=False, homeostasis_params={...},
    enable_hdp=False, hdp_params={...},
    surrogate=None,
    device_type=None, dtype_primary=None, x64_enabled=None,
)
```

A plain frozen-by-convention dataclass (no fluent `with_*` methods) holding
JAX execution/backend/dtype policy and emitter control. `dtype='float64'` is
honored only when JAX x64 is enabled globally; the manifest reports both the
requested and actual dtype policy.

### Fields

- `backend` (str): `"auto"` | `"cpu"` | `"gpu"` | `"tpu"`
- `dtype` (str): `"float32"` | `"float64"` | `"bfloat16"` (`"bfloat16"` is storage-only: dynamics integrate in `"float32"` while `actual_dtype` and stored outputs report `"bfloat16"`)
- `jit` (bool | str): `"auto"` (default: enables JIT when `n_steps * n_units * batch > 50000`) | `True` | `False`
- `vmap` (bool | str): `True`/`False`/`"auto"`; read by `simulate_batch`
- `precision` (str): `"default"` only; any other value raises
- `seed` (int): default `0`. `Simulation` owns the seed: a runtime nested in a
  `Simulation` must carry `0` or the Simulation's seed, otherwise it raises.
  `Simulation.with_seed(s)` reseeds both.
- `n_steps` (int): default `0`; nested in a `Simulation`, `0` or the
  Simulation's step count, otherwise it raises
- `recurrent_backend` (str): `"auto"` (default) | `"dense"` | `"edge_list"`; any other value
  raises. `"auto"` runs edge_list under homeostasis, an engaged HDP rule, edges held only in
  `params["edge_list"]`, the receptor kernel, `connections()` rule edges, finite edge delays and
  full-state continuation, and dense otherwise; an explicit value the run cannot honour raises.
  An explicit `"auto"` is the default: it defers to a model-level
  `runtime(recurrent_backend="dense")`, which raises under homeostasis or an HDP rule; request
  `"edge_list"` to override that model-level choice.
  Run metadata `recurrent_backend` records the backend that ran; the runtime report keeps the
  requested value.
- `edge_delivery` (str): `"all_edges"` (default) | `"event"`; realized on the AdEx `Model.simulate`
  route and on the plain Izhikevich edge-list route (`recurrent_backend="edge_list"`, exponential
  synaptic kernel), refused on every other route. `"event"` sums each step's delayed-edge arrivals
  over the out-edges of the cells that spiked one delay earlier (capacity tiers, the all-edges sum
  when a step overflows them, so a burst drops no spike), so a step costs about (spiking sources) x
  (max out-degree) instead of the edge count.
  - AdEx: when the edge list is sorted by presynaptic cell within each target
    (`metadata["edge_delivery"]["order_exact"]`), the run is bit-identical to `"all_edges"` on CPU;
    otherwise per-target sums may differ by rounding.
  - Izhikevich: the synaptic state is kept once per target neuron and distinct time constant instead
    of once per edge (at most 16 time constants; more are refused). The current is the same linear
    filter of the same weighted spikes, so the spikes are equal in exact arithmetic, but the
    floating-point sums differ in rounding from the per-edge sums: a float32 run parts from the
    default after some steps (200 to 320 on the canonical 1,000-neuron column), and a float64 run
    follows it longer, until rounding differences of about 1e-16 have grown with the network's own
    dynamics (760 to 1,040 steps on the two canonical 1,000-neuron columns; no difference within
    3,000 steps on most of the smaller networks tried). Compare rates and statistics over long runs; single spikes can differ. Uneven fan-out, mixed delays and several receptor time constants are handled;
    plastic routes (homeostasis, HDP), the `receptor_exponential` kernel, the dense backend,
    continuation (`return_state`, `continuation`), `simulate_batch` and per-edge traces are refused.
    The edge arrays and emitter parameters must be concrete (the tables are built on the host), so
    `Model.simulate` refuses edges or emitter parameters that are `jit`, `vmap` or `grad` arguments
    with this option (a `jit` that closes over a concrete model works, except with `ablation="disconnected_null"`); run metadata
    `edge_delivery` records `tiers`, `max_out_degree`, `n_sources` and `n_time_constants`. The
    model keeps its delivery tables and compiled function for repeated calls.
- `synaptic_kernel` (str): `"exponential"` | `"receptor_exponential"`
  (`"receptor_exponential"` runs on edge_list; an explicit `"dense"` with it raises)
- `recompilation_guard` (str): `"warning"` | `"exception"` | `"off"`
- `enable_homeostasis` (bool): per-neuron activity-trace feedback, default `False`
- `homeostasis_params` (dict): `{r_star, tau_r_ms, alpha, k_gain, g_min, g_max, r_max}`; `k_gain=0` disables
- `enable_hdp` (bool): H-state-mediated adaptive dynamics within the HDP family, default `False`; mutually exclusive with `enable_homeostasis`
- `hdp_params` (dict): compatibility transport for grouped H-state / H-dynamics / Theta-adaptation keys (see [Public surface contract](../../public_surface_contract.md) and `jaxfne.public_surface`). `K_HDP` nulls the weight-modulation term; `K_ctrl` restores H toward 1; population locality uses `h_state_locality="population"` (not MVC dispatch names).

- `surrogate` (`SurrogateConfig | None`): default `None` (hard spike, zero off-diagonal gradient). Set `SurrogateConfig(method="sigmoid_beta", beta=...)` (`beta > 0` in `1/mV`) on the dense default-order Izhikevich route to route gradients through `W @ spikes` (forward trajectories remain bit-identical). Adds `W^T` in the backward graph (`+16%` compiled temporaries) and exhibits `10x–1000x` gradient norm growth for `T >= 1000` steps unless clipped.
- `device_type`, `dtype_primary`, `x64_enabled`: compatibility names.
  Conflicting pairs (`device_type != backend` when `backend != "auto"`, or `dtype_primary != dtype` when `dtype != "float32"`) raise `ValueError`. `x64_enabled=True` raises unless x64 is already on (enable it with `jaxfne.enable_x64()`), and `False`/`None` are accepted without effect.

To change a setting, construct a new `RuntimeConfig(...)` with the desired
fields; there is no `with_dtype`/`with_device` mutator API.

### `Simulation` vs `RuntimeConfiguration` Defaults

| Class | `dt_ms` default | `jit` default | Primary use |
|---|---:|---|---|
| `Simulation` + `RuntimeConfig` | `0.05` | `"auto"` | Legacy `Configuration` / `simulate(model, ...)` |
| `RuntimeConfiguration` | `0.1` | `False` | `NeuronalTensor` + `construct(tensor, runtime)` |

**Example:**
```python
runtime_cfg = jtfne.RuntimeConfig(dtype="float32")
```

---

## Configuring via Configuration

The preferred way to set runtime parameters is via the chainable Configuration API:

```python
import jaxfne as jtfne

cfg = jtfne.Configuration()
cfg = cfg.runtime(
    seed=7,
    dtype='float32',
    duration_ms=1000.0,
    dt_ms=0.1
)
```

This stores runtime metadata in the configuration's metadata dictionary, which is available when constructing and simulating.

---

## Numerical Precision

### float32 (Default)

```python
cfg = cfg.runtime(dtype='float32')
```

**Pros:**
- Faster computation
- Lower memory usage
- JAX default for most operations

**Cons:**
- Limited precision for long simulations
- May accumulate numerical error

**Use when:**
- Running tutorials or quick prototypes
- Training with large networks
- Comparing relative dynamics

### float64

```python
cfg = cfg.runtime(dtype='float64')
# or
jtfne.enable_x64()  # Global flag
```

**Pros:**
- High numerical precision
- Suitable for long simulations (>10s)
- Better for conservation checks

**Cons:**
- Slower computation (~2-4× slower)
- Higher memory usage

**Use when:**
- Validating conservation properties
- Long-duration simulations
- Requiring maximum numerical accuracy

---

## Random Seed & Reproducibility

### Setting the Seed

```python
cfg = cfg.runtime(seed=7)
# or
model = jtfne.construct(cfg)
signals = jtfne.simulate(model, seed=7)
```

**Property (CPU, the 0.5.19 acceptance backend):** With same seed and configuration, simulations produce identical outputs, bitwise, on the same hardware and JAX version. Bounded GPU qualification on RTX A4000 (`D`, `HI`, `HF` regimes) is documented below; unrestricted GPU bit-for-bit reproducibility is outside the release guarantee.

### Deterministic Simulation

```python
import jaxfne as jtfne

# Build config
cfg = jtfne.Configuration()
cfg = cfg.runtime(seed=42, dtype='float32', duration_ms=1000.0, dt_ms=0.1)
# ... configure network ...

# Construct model
model = jtfne.construct(cfg)

# Run simulation (multiple runs with same seed give identical results)
signals_1 = jtfne.simulate(model, duration_ms=1000.0, dt_ms=0.1, seed=42)
signals_2 = jtfne.simulate(model, duration_ms=1000.0, dt_ms=0.1, seed=42)

assert (signals_1.V_m == signals_2.V_m).all()  # Bitwise identical
```

### GPU regimes & performance crossover

- **Supported GPU qualification scope:** Residual/statistical GPU qualification (`B03`/`B04` on RTX A4000) and the `132`-cell B2 benchmark grid (`B05`) qualify the tested regimes below, scoped to those benchmarks and residual/statistical checks.
- **Measured GPU regimes (RTX A4000, JAX 0.10.2):**
  - **Regime `D` (default):** TF32 matmul, non-deterministic scatter-add (`float32` `sources` vary ~`1.2e-6` across processes; `V_m` and spikes bitwise equal in measured runs). Delivers **`10.5x–58.7x` speedup** over CPU at `N >= 1000` (`M1_N10000_f64`: `5.30 s` GPU vs `311.49 s` CPU); at `N <= 100`, kernel launch latency (`0.10–0.59 s`) makes CPU comparable or faster (`0.19x–2.09x`).
  - **Regime `HI` (`JAX_DEFAULT_MATMUL_PRECISION=highest`, default ops):** Preserves `0.36–0.92 s` execution on tested `N=100..1000` cells without scatter serialization.
  - **Regime `HF` (`highest` + `XLA_FLAGS=--xla_gpu_deterministic_ops=true`):** Removes scatter-add nondeterminism at **`9.30x` slowdown** on `M1 N=10000 f32` (`9.18 s -> 85.35 s`) and **`5.29x`** on `M2 N=1000 f32` (`1.37 s -> 7.27 s`).
- **`Model.tune(batch_candidates=True)` crossover:** `23.4–26.0x` CPU and `19.3–21.8x` GPU speedup at `N=100`, tapering to `1.63–2.99x` CPU and `1.23–1.48x` GPU at `N=1000`.
- **`1000 ms` C++/CUDA vs JAX Izhikevich receipt (`2026-12-13`, RTX A4000, recorded receipt, `artifacts/runs/benchmark/cuda_vs_jax_1000ms/CONSOLIDATED_REPORT.md`):** At `B=1` (`N <= 3000`, `dt=0.1 ms`), persistent single-kernel CUDA achieved `0.21x–1.16x` vs best JAX GPU (below the `3.0x` threshold), so pure JAX is retained. Unrolling `jax.lax.scan` (`unroll=10..20`) reduced small/medium-`N` GPU latency `2–3x` (`122–135 ms -> 28–48 ms` at `N=100`, `161–178 ms -> 74–109 ms` at `N=500`, trading higher XLA compile time), while CPU `unroll=1` remained fastest at `N=100` (`9.26 ms` `float32`). Batched `B=16, 64` cells hit wall-time and shared-VRAM caps (`392–1102 MiB` free) and remain queued for uncontended follow-up.

### Varying Trials with Different Seeds

```python
for trial_idx in range(10):
    signals = jtfne.simulate(model, duration_ms=1000.0, dt_ms=0.1, seed=trial_idx)
    # ... process signals ...
```

---

## Full-state continuation

For recurrent edge-list and HDP simulations, request the computational
continuation state explicitly:

```python
signals_a, state_a = jtfne.simulate(
    model, duration_ms=50.0, dt_ms=0.5, seed=7, return_state=True
)
signals_b, state_b = jtfne.simulate(
    model, duration_ms=50.0, dt_ms=0.5,
    continuation=state_a, return_state=True,
)
```

The returned `ContinuationState` carries the complete recurrent dynamic state
and the next explicit PRNG key. The same model, timestep, runtime kernel, and
segment drive schedule must be used for exact continuation. This is a runtime
state object, and manifest or archive formats do not apply to it.

The continuation path currently supports the exponential edge-list kernel only.
Unsupported synaptic kernels and ablation modes are rejected explicitly.

`Model.with_hdp_initial_state(H0=..., w0=...)` remains partial initialization
of homeostatic/plastic variables. It does not restore membrane, previous-spike,
or synaptic state. No exact recurrent continuation contract is provided.

### `compile_step_fn(model, *, dt_ms, kernel="hdp", ...) -> (step_fn, state)`

```python
step_fn, state = jtfne.compile_step_fn(model, dt_ms=0.5)
```

`jaxfne/_pipeline.py`. Builds a JIT-compiled single-step function over the
edge-list carry for one model and timestep, returning the step function with
its initial `ContinuationState`. `kernel="hdp"` runs the adaptive HDP kernel;
`kernel="baseline"` runs the recurrent Izhikevich kernel while carrying the H
and weight slots unchanged. HDP hyperparameters arrive as keyword arguments
captured at compile time; per-step drive and PRNG keys enter through
`scan_network`.

### `scan_network(step_fn, init, drive_schedule, keys, noise_rows=None) -> (final_state, outputs)`

```python
final_state, outputs = jtfne.scan_network(step_fn, state, drive_schedule, keys)
```

`jaxfne/_pipeline.py`. Advances a compiled step function over a full drive
schedule with `jax.lax.scan`, threading one per-step PRNG key through each
step. The carry accepts a `DynamicState` or a `ContinuationState`; the return
pairs the final state with the stacked per-step outputs.

### `run_continuation(step_fn, state, drive_schedule, noise_rows=None) -> (state, outputs)`

```python
state, outputs = jtfne.run_continuation(step_fn, state, drive_schedule)
```

`jaxfne/_pipeline.py`. Runs one continuation segment from a
`ContinuationState`, deriving the segment PRNG sequence from the carried key
and advancing the step index past the segment. An optional `noise_rows` array
carries precomputed per-step unit noise for ensemble member streams.

---

## Device Selection

The `RuntimeConfig`/`cfg.runtime(...)` field is **`backend`** (with
`device_type`). `cfg.runtime(device=...)` raises, because nothing reads a
`device` key.

### CPU (Default)

```python
cfg = cfg.runtime(backend='cpu')
```

**Use when:**
- Prototyping small networks
- No GPU available
- Running on personal machines

### GPU

```python
cfg = cfg.runtime(backend='gpu')
```

**Requirements:**
- CUDA-capable GPU
- CUDA Toolkit and CuDNN installed
- JAX compiled with GPU support

**Performance:** Typically 10-100× faster for large networks

### TPU (Google Cloud)

```python
cfg = cfg.runtime(backend='tpu')
```

**Available on:** Google Colab, Google Cloud TPU pods

### Apple Silicon (Metal) and parallel CPU

Neither needs jaxfne code: Apple Metal support comes from the external
`jax-metal` plugin; install it and stock JAX exposes the device through
`jax.devices()`; jaxfne's `backend` selection and honest-downgrade rule
apply unchanged. Parallel CPU execution likewise rides on stock JAX
(threading, `jax.devices()`, `vmap`); jaxfne keeps no device pool of its
own. Confirm what the machine actually offers with
`get_jax_backend_report()`.

---

## Runtime Report

```python
jaxfne.runtime_report(runtime_config=None)
```

Get runtime environment information.

**Returns:** Dictionary with runtime details

**Contents (actual keys returned by `RuntimeConfig.runtime_report()`):**
- `jax_version` (str), `jaxlib_version` (str)
- `default_backend` (str): JAX's own default backend
- `available_devices` (list[str]): Available compute devices
- `selected_backend` / `backend` / `requested_backend` / `actual_backend` (str), `backend_enforced` (bool), `backend_warning` (str | None): if a non-`"auto"` backend is requested but unavailable on this machine, `runtime_report()` performs an "honest downgrade": `actual_backend` falls back to JAX's real default, `backend_enforced=False`, and `backend_warning` is set to `requested_backend_unavailable:requested=...`  rather than falsely claiming the requested device is in use
- `requested_dtype` / `actual_dtype` / `dtype` (str), `x64_enabled` (bool)
- `jit` (bool | None): the jit decision the kernel used; a report made outside a run gives the policy when it is a bool and None under `"auto"`
- `jit_policy` (bool | `"auto"`): the requested policy
- `vmap` (bool), `precision` (str), `seed` (int), `n_steps` (int)
- `recurrent_backend` / `synaptic_kernel` (str)
- `enable_homeostasis` / `homeostasis_params`, `enable_hdp` / `hdp_params`

For a smaller, standalone device/dtype probe that doesn't require a `RuntimeConfig`, use
`get_jax_backend_report()` instead: keys `available_devices`, `default_backend`,
`x64_enabled`, `dtype_default` (it does NOT return jaxfne/numpy/python version or platform
info; no jaxfne helper currently reports those). See "jaxfne.runtime Module Helpers" below
for the access path, which is `importlib.import_module("jaxfne.runtime")`; the attribute form
`jaxfne.runtime.get_jax_backend_report()` (that expression resolves to a different function
due to a name collision, see below).

**Example:**
```python
report = jtfne.runtime_report()
print(f"JAX version: {report['jax_version']}")
print(f"Available devices: {report['available_devices']}")
```

---

## jaxfne.runtime Module Helpers

`jaxfne/runtime.py` re-exports `RuntimeConfig`/`Configuration.runtime`/`runtime_report`
from `jaxfne/core.py` (see above) and additionally defines three standalone helpers
(`__all__` in `jaxfne/runtime.py`), independent of `RuntimeConfig`.

**Name-collision landmine:** `jaxfne.runtime` (attribute access on the `jaxfne` package)
resolves to the `runtime()` *function* (re-exported from `core.py`); the `runtime.py`
*module* is shadowed. This is deliberate, see the `_RuntimeModuleWrapper` in `jaxfne/__init__.py`.
Neither `jtfne.runtime.get_jax_backend_report()` nor `import jaxfne.runtime as jtfne_runtime`
reaches the module (both resolve `runtime` to the function via the same `__getattr__`
interception, so `jtfne_runtime.get_jax_backend_report()` raises `AttributeError`). The only
way to reach these helpers is an explicit `importlib.import_module`:

```python
import importlib
jtfne_runtime = importlib.import_module("jaxfne.runtime")
```

### `get_jax_backend_report()`

```python
report = jtfne_runtime.get_jax_backend_report()
```

Lightweight environment/device probe. Returns a dict with `available_devices` (list[str]),
`default_backend` (str), `x64_enabled` (bool), `dtype_default` (str). Does not require a
`RuntimeConfig`/`Configuration`. Call it standalone to check the environment before
building anything.

### `set_precision_policy(dtype="float32", enable_x64=False)`

```python
result = jtfne_runtime.set_precision_policy(dtype="float64", enable_x64=True)
```

Sets JAX's *global* `jax_enable_x64` flag (process-wide; it applies to every `RuntimeConfig`). Returns
`{requested_dtype, actual_dtype, x64_enabled, status}`. If `dtype="float64"` is requested
without `enable_x64=True`, it warns (or raises under `JAXFNE_STRICT=1`) and falls back to
float32 rather than silently claiming float64. Call this once at startup, matching the
project-wide rule that x64 is set at startup. Do not call it after arrays
have already been built.

### `enable_compilation_cache(cache_dir=None, *, max_size_bytes=2 * 1024**3, min_compile_time_secs=0.0)`

```python
jtfne.enable_compilation_cache("~/.cache/jaxfne/jax_compilation_cache")
```

Turns on JAX's persistent compilation cache for the process. Compiled programs are stored in
`cache_dir` and reused by later processes that run the same code on the same JAX version and
hardware, which removes most of the compile time of a repeated construction. The cache is off
until this is called. Call it before the first computation; a later call, or a cache already set
through `JAX_COMPILATION_CACHE_DIR`, moves the cache to the new folder and limit. `cache_dir=None` selects
`jaxfne/jax_compilation_cache` under `$XDG_CACHE_HOME` (default `~/.cache`). `min_compile_time_secs`
defaults to `0.0` (every program is stored) and `max_size_bytes` is the folder size limit, which
JAX enforces with the `filelock` package; `jaxfne` does not install it, so the call raises
`ImportError` until you run `pip install filelock` (the `dev` extra includes it). Returns `{cache_dir, max_size_bytes,
min_compile_time_secs, status}`. It is an ADVANCED-tier root attribute.

Cached entries are compiled executables that JAX loads and runs as they are, so anyone who can
write to the folder can make your process run code. A new folder, and any missing parent folder,
is created with mode `0700`; an existing folder owned by another user or writable by group or
others raises `PermissionError`. An existing parent folder that group or others can write to
(without the sticky bit) gives a `UserWarning`, because its writers can replace the cache folder;
the parents of the path with its links resolved are checked as well.

### `safe_jit(fn, strict=False, **jit_kwargs)` / `safe_vmap(fn, in_axes=0, strict=False, **vmap_kwargs)`

```python
fast_fn = jtfne_runtime.safe_jit(my_fn)
batched_fn = jtfne_runtime.safe_vmap(my_fn, in_axes=0)
```

Wrap a function with `jax.jit`/`jax.vmap`; on compilation/vectorization failure, they warn
and return the original (eager/unbatched) function instead of raising; an honest fallback,
not a silent one, since a `RuntimeWarning` is always emitted. Pass `strict=True` (or set
`JAXFNE_STRICT=1`) to raise instead of falling back.

---

## Best Practices

1. **Set seed at configuration time:** Ensures reproducibility
2. **Use float32 by default:** Unless precision is critical
3. **Match precision across workflow:** Use consistent dtype throughout
4. **Check runtime report:** Verify JAX/device setup before long runs
5. **Document runtime choices:** Include seed and dtype in published results

**Example: Full Runtime Setup**

```python
import jaxfne as jtfne

# Configuration
cfg = jtfne.Configuration()
cfg = cfg.runtime(
    seed=42,
    dtype='float32',
    duration_ms=1000.0,
    dt_ms=0.1,
    backend='gpu'
)
cfg = cfg.column("V1", layers=["L2/3"], n=100)
cfg = cfg.cell_types({"E": 0.8, "PV": 0.2})
cfg = cfg.connectivity()
cfg = cfg.set_emitter("izhikevich", "cortical_eig")
cfg = cfg.field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
cfg = cfg.probe(name="full_example_probe", modes=["spikes", "V_m", "LFP"])

# Build model
model = jtfne.construct(cfg)

# Run simulation
signals = jtfne.simulate(model, duration_ms=1000.0, dt_ms=0.1, seed=42)

# Verify runtime environment
report = jtfne.runtime_report()
print(f"JAX {report['jax_version']}, backend={report['actual_backend']}")

# For a standalone device/dtype probe (see "jaxfne.runtime Module Helpers" above):
import importlib
jtfne_runtime = importlib.import_module("jaxfne.runtime")
backend_report = jtfne_runtime.get_jax_backend_report()
print(f"Devices: {backend_report['available_devices']}")
```

---

## See also

- [Core API](core.md): Configuration and Model
- [Quickstart](../../../start/quickstart.md): Getting started
- [API reference](../index.md)
