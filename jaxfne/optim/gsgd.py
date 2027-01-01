"""Generalized Stochastic Gradient Descent (GSGD) optimization kernel for jaxfne.optim.

Evaluated as an uncalibrated computational scaffold.
Outputs are handled as a structured simulation proxy (amplitude_claim_allowed=False).
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple
import jax
import jax.numpy as jnp


class GSGDState(NamedTuple):
    """State for GSGD optimization step."""
    count: jnp.ndarray
    step_size: jnp.ndarray


def step_gsgd_transform(
    u_t: jnp.ndarray,
    grad_l: jnp.ndarray,
    state: Any,
    hyperparams: dict,
) -> tuple[jnp.ndarray, Any]:
    """Plain gradient-descent step: ``u_t - eta * grad_l``.

    Despite the "adaptive step scaling" claimed in earlier revisions of this
    docstring, ``state`` (including ``GSGDState.step_size``) is passed
    through unchanged, never read or updated -- there is no adaptive
    behavior here. Also NOT currently on ``Model.tune()``'s real call path:
    the differentiable-optimizer branch of ``tune()`` (``optax_guarded_path``)
    is a metadata-only guard that returns without ever entering a gradient
    loop, so this function is not invoked by production tuning as of this
    writing even though ``jaxfne.optim.core.gsgd()`` declares "GSGD" as a
    differentiable ``OptimizerSpec`` and its docstring names this function.
    Kept for direct/manual use via the lower-level ``step(u_t, grad_l,
    state, hyperparams)`` signature.
    """
    unknown = sorted(str(k) for k in set(hyperparams) - {"eta"})
    if unknown:
        raise ValueError(
            f"step_gsgd_transform: unknown hyperparameter(s) {unknown}; this kernel reads only ['eta']"
        )
    if u_t.shape != grad_l.shape:
        raise ValueError(
            f"step_gsgd_transform: u_t shape {tuple(u_t.shape)} does not match grad_l shape {tuple(grad_l.shape)}"
        )
    if not jnp.issubdtype(u_t.dtype, jnp.floating):
        raise ValueError(f"step_gsgd_transform: u_t must have a floating dtype, got {u_t.dtype}")
    target_dtype = u_t.dtype
    eta_raw = hyperparams.get("eta", 0.01)
    if isinstance(eta_raw, jax.core.Tracer):
        eta = jnp.asarray(eta_raw, dtype=target_dtype)
    else:
        if isinstance(eta_raw, (bool, complex, str, bytes, bytearray)):
            raise ValueError(f"eta must be a finite real float, got {eta_raw!r}")
        if hasattr(eta_raw, "dtype") and getattr(eta_raw.dtype, "kind", None) not in ("i", "u", "f"):
            raise ValueError(f"eta must be a finite real float, got dtype {eta_raw.dtype}")
        if hasattr(eta_raw, "ndim") and eta_raw.ndim != 0:
            raise ValueError(f"eta must be a scalar finite float, got shape {tuple(eta_raw.shape)}")
        try:
            eta_f = float(eta_raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"eta must be a finite real float, got {eta_raw!r}") from exc
        if not math.isfinite(eta_f) or eta_f < 0.0:
            raise ValueError(f"eta must be finite and >= 0, got {eta_raw!r}")
        eta = jnp.asarray(eta_f, dtype=target_dtype)
    u_next = u_t - eta * grad_l
    return u_next, state
