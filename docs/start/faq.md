# Frequently Asked Questions

Installing jaxfne, running simulations, readouts, extending the package.
Hands-on examples: [Quickstart](quickstart.md); API detail: [API reference](../reference/api/index.md).

## Installation and setup

**Q: What Python version does jaxfne require?**

A: jaxfne requires Python 3.11 or later (supports 3.11-3.15). Blocking CI validates the supported range at its 3.11 and 3.15 endpoints; 3.12-3.14 are supported but not independently exercised by the full CI matrix.

**Q: Can I run jaxfne on GPU?**

A: JAX can place jaxfne computations on a GPU through its device configuration. Examples are CPU-first, and 0.5.18 was accepted on the CPU. On an RTX A4000 the test files of its changed parts were run: one test asks for closer agreement than two GPU runs of the same model have, and fails in some runs; the others pass. Equality with the CPU and repeatability bit for bit are not promised on a GPU; see the GPU findings in the runtime reference.

**Q: How do I install JAX with GPU support?**

A: See the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html). Install `jax` with `[cuda]` or `[tpu]` extras if using accelerators.

## Basic usage

**Q: What's the simplest way to use jaxfne?**

A: See [Quickstart](quickstart.md). A 100-neuron network takes ~5 lines to configure, build, and simulate.

**Q: Can I use jaxfne with Jaxley models?**

A: Yes. See [Jaxley interoperability](../guides/interop/jaxley_interop.md) for how to mount Jaxley-style outputs as source tensors.

**Q: What readout operators are available?**

A: Eight operators: SPK (spikes), Vm (voltage), source, LFP-proxy, CSD-proxy, EEG-proxy, MEG-proxy, EMM-proxy. See [Probe operators](../guides/readout/probe_operators.md).

## Advanced workflows

**Q: How do I calibrate outputs to physical units?**

A: Default readouts are computational proxies. Calibration needs empirical data, geometry, and solver validation. See [Calibration](../guides/state/calibration.md) and the declared field regimes in [Limitations and future plans](../reference/project/limitations_and_future_plans.md).

**Q: What metadata does jaxfne attach to outputs?**

A: All outputs include JSON-safe manifests with operator status, units, assumptions, and validation metadata. See [Output bundles](../guides/readout/output_bundles.md).

**Q: Can I use custom emitter models?**

A: Yes. Implement the emitter interface and pass outputs as JAX arrays. See [Emitters](../reference/api/model/emitters.md) for details.

## Troubleshooting

**Q: I get a JAX device error. What's wrong?**

A: Check JAX device availability with `jax.devices()`. jaxfne is CPU-safe by default. If using GPU, verify CUDA/GPU setup via JAX documentation.

**Q: How do I enable `float64` without hitting an `x64` error?**

A: Call `jtfne.enable_x64()` (or set `JAX_ENABLE_X64=1`) **before** creating any JAX arrays, then pass `dtype="float64"`. Setting `x64_enabled=True` on `RuntimeConfig` alone does not enable `x64` and raises if `jax_enable_x64` is `False`.

**Q: Why does `recompilation_guard` warn or raise?**

A: `RuntimeConfig(recompilation_guard="warning" | "exception" | "off")` flags repeated JIT compilations: the same key compiled twice by one Model (raises in `"exception"` mode), a new shape in the process, and, as a warning only, a Model compiling a key another Model already compiled (every Model compiles for itself, so reuse one Model across runs where its parameters allow). Keep `(n_steps, n_units, batch)` fixed across repeated calls or pass `jit=True` with `Model.simulate_batch` / `Model.tune(..., batch_candidates=True)`.

**Q: Why did `delay_ms` fail grid alignment?**

A: Edge delays must align to integer multiples of `dt_ms` (`delay_steps = round(delay_ms / dt_ms)`). Ensure `delay_ms` is an integer multiple of `dt_ms` (and note `Simulation().dt_ms` defaults to `0.05` while `RuntimeConfiguration().dt_ms` defaults to `0.1`).

**Q: Which GPU regimes are qualified?**

A: On RTX A4000 (JAX 0.10.2), Regime `D` (default TF32) gives `10.5x–58.7x` speedup at `N >= 1000`; Regime `HI` (`JAX_DEFAULT_MATMUL_PRECISION=highest`) preserves `0.36–0.92 s` speed; Regime `HF` (`highest` + `--xla_gpu_deterministic_ops=true`) removes scatter-add nondeterminism at `5.3x–9.3x` slowdown. See [Runtime API](../reference/api/core/runtime.md#gpu-regimes-performance-crossover).

**Q: How do I reproduce results?**

A: Use explicit PRNG seeds in simulations. jaxfne uses deterministic JAX operations; same seed → same trajectory.

**Q: Where can I ask more questions?**

A: Open an issue or discussion on [GitHub](https://github.com/HNXJ/jaxfne).
