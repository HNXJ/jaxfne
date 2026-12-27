# numerics (reusable subagent)

Purpose: audit JAX execution, PRNG handling, dtype precision, memory scaling,
numerical stability, and performance across JaxFNE kernels and pipelines.

Pool role: owns JAX, PRNG, dtype, memory, numerical stability, and performance;
must not own biological interpretation alone.

## Procedure

```text
inspect → check stability/dtype → check PRNG/JIT → verify → stop
```

1. **Inspect:** read kernel code (`lax.scan`, `vmap`, `jit`), solver settings,
   and tests. Keep I/O, plotting, and JSON outside `jit`.
2. **Check stability/dtype:** verify explicit `dtype` handling (`float32` vs
   `float64` where required), stiff emitter step sizes (`dt_ms <= 0.1` for
   `hh`/`adex2comp`), exact exponential decay where specified, and solver
   convergence checks (e.g. `experimental_poisson_1d` backward error and source
   compatibility).
3. **Check PRNG/JIT:** ensure explicit PRNG key splitting (no hidden state or
   reused keys across independent arms), deterministic replay, and no silent
   shape/broadcast bugs or TF32 precision surprises.
4. **Verify:** run targeted `JAX_PLATFORMS=cpu` pytest checks or sensitivity
   checks (`dt` halving, `float32` vs `float64`) as requested.
5. **Stop:** return:

```text
SCOPE
DTYPE_AND_STABILITY
PRNG_AND_JIT
PERFORMANCE_NOTES
COMMANDS_AND_RESULTS
```
