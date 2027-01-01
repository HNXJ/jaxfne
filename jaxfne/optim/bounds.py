"""Parameter bounds and clipping operators for jaxfne.optim.

Enforces trace-safe parameter space constraints via element-wise matrix broadcasting
to eliminate python looping overhead inside hot paths.
"""
from __future__ import annotations


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def _validate_real_input(value: Any, name: str) -> None:
    """Reject booleans, complex, text/bytes, and object-dtype values before array conversion."""
    if isinstance(value, jax.core.Tracer):
        dtype = value.dtype
        if not (jnp.issubdtype(dtype, jnp.floating) or jnp.issubdtype(dtype, jnp.integer)):
            raise ValueError(
                f"enforce_parameter_bounds requires real numeric {name}; got dtype {dtype}"
            )
        return
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"enforce_parameter_bounds requires real numeric {name}, not bool; got {value!r}"
        )
    if isinstance(value, (str, bytes, bytearray, complex)):
        raise ValueError(
            f"enforce_parameter_bounds requires real numeric {name}; got {value!r}"
        )
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _validate_real_input(item, f"{name}[{idx}]")
        return
    if isinstance(value, (np.ndarray, jax.Array)):
        if value.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"enforce_parameter_bounds requires real numeric {name}; got dtype {value.dtype}"
            )
        return
    if isinstance(value, np.generic):
        if value.dtype.kind not in ("i", "u", "f"):
            raise ValueError(
                f"enforce_parameter_bounds requires real numeric {name}; got dtype {value.dtype}"
            )
        return
    if isinstance(value, (int, float)):
        return
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        if getattr(dtype, "kind", None) not in ("i", "u", "f"):
            raise ValueError(
                f"enforce_parameter_bounds requires real numeric {name}; got dtype {dtype}"
            )
        return
    raise ValueError(
        f"enforce_parameter_bounds requires real numeric {name}; got {value!r}"
    )


def enforce_parameter_bounds(proposals: jnp.ndarray, lows: jnp.ndarray, highs: jnp.ndarray) -> jnp.ndarray:
    """Clip parameter proposals to ``[lows, highs]`` using JAX broadcasting.

    When ``proposals`` is 2-D ``(N, D)`` and a bound is 1-D ``(D,)``, a leading
    broadcast axis is added so bounds apply across population rows. 1-D
    proposals ``(D,)`` with 1-D bounds ``(D,)`` keep shape ``(D,)``; higher-rank
    bounds cannot promote 1-D proposals. Concrete (non-traced) bounds are
    validated for NaN, ``lows <= highs``, and target-dtype overflow; traced
    bounds under ``jax.jit`` skip host-side validation.
    """
    _validate_real_input(proposals, "proposals")
    _validate_real_input(lows, "lows")
    _validate_real_input(highs, "highs")
    try:
        proposals_arr = jnp.asarray(proposals)
        target_dtype = proposals_arr.dtype
        l_bound = jnp.asarray(lows, dtype=target_dtype)
        h_bound = jnp.asarray(highs, dtype=target_dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"enforce_parameter_bounds failed to convert inputs to real array: {exc}"
        ) from exc
    if (
        not isinstance(lows, jax.core.Tracer)
        and not isinstance(highs, jax.core.Tracer)
        and not isinstance(l_bound, jax.core.Tracer)
        and not isinstance(h_bound, jax.core.Tracer)
    ):
        l_host = np.asarray(lows)
        h_host = np.asarray(highs)
        if l_host.dtype.kind == "O" or h_host.dtype.kind == "O":
            raise ValueError(
                "enforce_parameter_bounds bounds overflow or contain non-numeric objects"
            )
        if np.any(np.isnan(l_host)) or np.any(np.isnan(h_host)):
            raise ValueError("enforce_parameter_bounds bounds must not contain NaN")
        if np.any(l_host > h_host):
            raise ValueError("enforce_parameter_bounds requires lows <= highs")
        l_cast = np.asarray(l_bound)
        h_cast = np.asarray(h_bound)
        if np.any(np.isnan(l_cast)) or np.any(np.isnan(h_cast)):
            raise ValueError("enforce_parameter_bounds bounds must not contain NaN")
        if np.any(np.isfinite(l_host) & ~np.isfinite(l_cast)) or np.any(
            np.isfinite(h_host) & ~np.isfinite(h_cast)
        ):
            raise ValueError(
                f"enforce_parameter_bounds bounds overflow target dtype {target_dtype}"
            )
        if np.any(l_cast > h_cast):
            raise ValueError("enforce_parameter_bounds requires lows <= highs")
    if proposals_arr.ndim == 1 and (l_bound.ndim > 1 or h_bound.ndim > 1):
        raise ValueError(
            "enforce_parameter_bounds cannot broadcast higher-rank bounds "
            f"{l_bound.shape}, {h_bound.shape} onto 1-D proposals {proposals_arr.shape}"
        )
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
