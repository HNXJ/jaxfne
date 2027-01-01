"""Stochastic Delta Rule (SDR) optimization kernel for jaxfne.optim.

Evaluated as an uncalibrated computational scaffold.
Outputs are handled as a structured simulation proxy (amplitude_claim_allowed=False).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
import jax
import jax.numpy as jnp

from .base import BaseSDRState


@dataclass(frozen=True)
class SDRState(BaseSDRState):
    """Stochastic Delta Rule optimizer state.

    Holds best-loss tracking, reset counter, and EMA variance estimates
    for adaptive alpha computation.
    """


def step_sdr_transform(u_t: jnp.ndarray, grad_l: jnp.ndarray, state: Any, hyperparams: dict) -> tuple[jnp.ndarray, Any]:
    """Plain gradient-descent step: ``u_t - eta * grad_l``.

    Despite the ``SDRState``/``SDR`` naming, this does NOT implement a
    stochastic delta term, EMA variance tracking, or any other behavior
    beyond ``state``/``hyperparams`` plumbing -- ``state`` is passed through
    unchanged. A separate, more elaborate Stochastic Delta Rule implementation
    (stochastic delta term, adaptive alpha, Optax-integrated) exists at
    :func:`jaxfne.optim.core.sdr_transform` -- but ``Model.tune(optimizer="SDR", ...)``
    raises ``ValueError`` (``"SDR"`` is not accepted by ``_resolve_optimizer``).
    Passing a raw ``optax.GradientTransformation`` (any object with callable
    ``init`` and ``update``) to ``_resolve_optimizer`` wraps it as
    ``OptimizerSpec(optimizer="optax_custom", optimizer_class="differentiable",
    differentiability_status="not_checked", surrogate_status="not_applicable",
    optax_transform=optimizer)`` after calling ``_reject_unwired_agsdr_transform``;
    because ``differentiability_status`` defaults to ``"not_checked"``, a bare
    transform passed to ``Model.tune(optimizer=tx)`` is blocked until wrapped
    in an ``OptimizerSpec`` that declares ``"differentiable"`` or
    ``"declared_surrogate"``. ``sdr_transform`` is exercised directly by tests
    (such as ``tests/test_optim_tune.py``,
    ``tests/test_optim_transform_leaf_noise.py``, and
    ``tests/test_optim_transforms_guards.py``), not by any confirmed production
    call path. Kept for backward compatibility
    with any caller using the lower-level
    ``step(u_t, grad_l, state, hyperparams)`` signature.
    """
    unknown = sorted(str(k) for k in set(hyperparams) - {"eta"})
    if unknown:
        raise ValueError(
            f"step_sdr_transform: unknown hyperparameter(s) {unknown}; this kernel reads only ['eta']"
        )
    if u_t.shape != grad_l.shape:
        raise ValueError(
            f"step_sdr_transform: u_t shape {tuple(u_t.shape)} does not match grad_l shape {tuple(grad_l.shape)}"
        )
    if not jnp.issubdtype(u_t.dtype, jnp.floating):
        raise ValueError(f"step_sdr_transform: u_t must have a floating dtype, got {u_t.dtype}")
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
