"""Parameter bounds and clipping operators for jaxfne.optim.

Enforces trace-safe parameter space constraints via element-wise matrix broadcasting
to eliminate python looping overhead inside hot paths.
"""
from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np


def enforce_parameter_bounds(proposals: jnp.ndarray, lows: jnp.ndarray, highs: jnp.ndarray) -> jnp.ndarray:
    """Clip parameter proposals to ``[lows, highs]`` using JAX broadcasting.

    When ``proposals`` is 2-D ``(N, D)`` and a bound is 1-D ``(D,)``, a leading
    broadcast axis is added so bounds apply across population rows. 1-D
    proposals ``(D,)`` with 1-D bounds ``(D,)`` keep shape ``(D,)``. Concrete
    (non-traced) bounds are validated for NaN and ``lows <= highs``; traced
    bounds under ``jax.jit`` skip host-side validation.
    """
    proposals_arr = jnp.asarray(proposals)
    target_dtype = proposals_arr.dtype
    l_bound = jnp.asarray(lows, dtype=target_dtype)
    h_bound = jnp.asarray(highs, dtype=target_dtype)
    if (
        not isinstance(lows, jax.core.Tracer)
        and not isinstance(highs, jax.core.Tracer)
        and not isinstance(l_bound, jax.core.Tracer)
        and not isinstance(h_bound, jax.core.Tracer)
    ):
        l_host = np.asarray(lows)
        h_host = np.asarray(highs)
        if np.any(np.isnan(l_host)) or np.any(np.isnan(h_host)):
            raise ValueError("enforce_parameter_bounds bounds must not contain NaN")
        if np.any(l_host > h_host):
            raise ValueError("enforce_parameter_bounds requires lows <= highs")
    if proposals_arr.ndim == 2 and l_bound.ndim == 1:
        l_bound = l_bound[None, :]
    if proposals_arr.ndim == 2 and h_bound.ndim == 1:
        h_bound = h_bound[None, :]
    return jnp.clip(proposals_arr, l_bound, h_bound)


def apply_parameter_constraints(proposals: jnp.ndarray, lows: jnp.ndarray, highs: jnp.ndarray) -> jnp.ndarray:
    """Alias of :func:`enforce_parameter_bounds`, kept for public API compatibility.

    Both names were previously independent implementations with byte-identical
    bodies; this delegates rather than duplicates so there is a single source
    of truth for the clipping logic.
    """
    return enforce_parameter_bounds(proposals, lows, highs)
