"""Genetic Stochastic Delta Rule (GSDR) optimization kernel for jaxfne.optim.

Evaluated as an uncalibrated computational scaffold.
Outputs are handled as a structured simulation proxy (amplitude_claim_allowed=False).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional
import jax
import jax.numpy as jnp
import numpy as np

from .base import BaseSDRState
from .core import _leafwise_normal


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, bool) or (
        hasattr(value, "dtype") and str(value.dtype) == "bool"
    )


def _is_disallowed_scalar(value: Any) -> bool:
    if _is_bool_scalar(value) or isinstance(value, (str, bytes, bytearray, complex)):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", None) in ("b", "c", "U", "S", "O"):
        return True
    return False


def _validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: Optional[float] = None,
    min_exclusive: bool = False,
    max_value: Optional[float] = None,
    max_exclusive: bool = False,
) -> float:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a finite real number, not bool")
    if _is_disallowed_scalar(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    if hasattr(value, "ndim") and value.ndim != 0:
        raise ValueError(f"{name} must be a scalar finite real number, got shape {tuple(value.shape)}")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and (fv <= min_value if min_exclusive else fv < min_value):
        op = ">" if min_exclusive else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    if max_value is not None and (fv >= max_value if max_exclusive else fv > max_value):
        op = "<" if max_exclusive else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {value!r}")
    return fv


def _validate_pos_int(name: str, value: Any) -> int:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a positive int, not bool")
    if _is_disallowed_scalar(value):
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    if hasattr(value, "ndim") and value.ndim != 0:
        raise ValueError(f"{name} must be a scalar positive int, got shape {tuple(value.shape)}")
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive int, got {value!r}") from exc
    if iv < 1 or iv != value:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return iv


@dataclass(frozen=True)
class GSDRState(BaseSDRState):
    """Genetic Stochastic Delta Rule optimizer state.

    Similar to SDRState, with additional tracking for genetic deselection.
    """
    deselection_counter: int = 0


@dataclass(frozen=True)
class GSDRMCDPState(BaseSDRState):
    """GSDR-with-MCDP optimizer state (module-local, not exported).

    Extends the shared SDR-family state with the stagnation count for the
    ``checkpoint_n`` reset and the dynamic mixing weight ``a``.
    """

    stagnant: int = 0
    a: float = 0.0
    a_proposed: float = 0.0
    last_improve_step: int = 0
    best_inner_state: Any = None


def mcdp_factors(v_traces, pre, post, shift_steps, smooth_k=None):
    """Per-edge MCDP factors: squared Pearson pre/post correlation, z-scored.

    JAX port of the Fig. 6 lane oracle (``run_gsdr.mcdp_factors``, read as
    text): pre voltages against post voltages shifted forward by
    ``shift_steps``, squared Pearson correlation per edge, averaged over the
    batch when ``v_traces`` is (batch, time, cells), then z-scored as
    ``(c - mean) / (std + 1e-6)``. The oracle z-scores each conductance
    group separately (gAMPA, gGABAa), so call once per group as the oracle
    does; one joint call over both groups z-scores a different vector. The
    oracle match holds on non-degenerate edges: edges with no pre or post
    variance read 1.0 here, following the paper Methods (R is 1 where
    undefined), while the oracle has no such branch. With ``smooth_k``
    given, a normalized 1-D Gaussian (sigma ``smooth_k / 2``, taps
    ``-smooth_k..smooth_k``, edge-padded) smooths the per-edge squared
    correlations in edge order before z-scoring (the trainer-side
    restoration noted in the oracle); that kernel shape is this port's
    choice -- the lane records name only ``k = int(sqrt(N))``.

    ``v_traces`` is (time, cells) or (batch, time, cells); ``pre``/``post``
    are int edge-index arrays of equal length.
    """
    shift = _validate_pos_int("shift_steps", shift_steps)
    v = jnp.asarray(v_traces)
    if jnp.issubdtype(v.dtype, jnp.complexfloating) or jnp.issubdtype(v.dtype, jnp.bool_):
        raise ValueError("v_traces must have real numeric dtype, got %s" % v.dtype)
    if v.ndim not in (2, 3):
        raise ValueError(
            "v_traces must be (time, cells) or (batch, time, cells), got ndim %d"
            % v.ndim
        )
    n_time = v.shape[-2]
    if shift >= n_time:
        raise ValueError(
            "shift_steps %d leaves no overlap on %d time steps" % (shift, n_time)
        )
    n_cells = v.shape[-1]
    if n_cells == 0:
        raise ValueError("v_traces must have at least one cell (shape[-1] > 0)")
    pre_idx = jnp.asarray(pre)
    post_idx = jnp.asarray(post)
    if pre_idx.ndim != 1 or post_idx.ndim != 1:
        raise ValueError(
            "pre and post must be 1-D integer arrays, got shapes %s and %s"
            % (tuple(pre_idx.shape), tuple(post_idx.shape))
        )
    if not (
        jnp.issubdtype(pre_idx.dtype, jnp.integer)
        and jnp.issubdtype(post_idx.dtype, jnp.integer)
    ):
        raise ValueError(
            "pre and post must have integer dtype, got %s and %s"
            % (pre_idx.dtype, post_idx.dtype)
        )
    if pre_idx.shape != post_idx.shape:
        raise ValueError(
            "pre and post must have equal length, got %s vs %s"
            % (tuple(pre_idx.shape), tuple(post_idx.shape))
        )
    if pre_idx.size == 0:
        raise ValueError("pre and post must be non-empty")
    if not isinstance(pre_idx, jax.core.Tracer):
        pre_np = np.asarray(pre_idx)
        pre_min, pre_max = int(pre_np.min()), int(pre_np.max())
        if pre_min < 0 or pre_max >= n_cells:
            raise ValueError(
                "pre indices must lie in [0, %d), got range [%d, %d]"
                % (n_cells, pre_min, pre_max)
            )
    if not isinstance(post_idx, jax.core.Tracer):
        post_np = np.asarray(post_idx)
        post_min, post_max = int(post_np.min()), int(post_np.max())
        if post_min < 0 or post_max >= n_cells:
            raise ValueError(
                "post indices must lie in [0, %d), got range [%d, %d]"
                % (n_cells, post_min, post_max)
            )
    if smooth_k is not None:
        k = _validate_pos_int("smooth_k", smooth_k)

    if v.ndim == 3:
        pv = v[:, :-shift][:, :, pre_idx]
        qv = v[:, shift:][:, :, post_idx]
    else:
        pv = v[:-shift, pre_idx]
        qv = v[shift:, post_idx]
    # No-variance edges read 1.0 below. Peak-to-peak on the raw slices
    # detects them exactly; the demeaned sums of squares carry float
    # reduction rounding (~1e-12 on constants), so `== 0` on them misses.
    # Non-finite traces are masked to 0 before reductions so they do not
    # poison finite edges or AD gradients.
    pv_finite = jnp.isfinite(pv)
    qv_finite = jnp.isfinite(qv)
    nonfinite_raw = (~jnp.all(pv_finite, axis=-2)) | (~jnp.all(qv_finite, axis=-2))
    safe_pv = jnp.where(pv_finite, pv, jnp.asarray(0.0, dtype=pv.dtype))
    safe_qv = jnp.where(qv_finite, qv, jnp.asarray(0.0, dtype=qv.dtype))
    undefined_raw = (jnp.ptp(safe_pv, axis=-2) == 0) | (jnp.ptp(safe_qv, axis=-2) == 0) | nonfinite_raw
    pv = safe_pv - safe_pv.mean(axis=-2, keepdims=True)
    qv = safe_qv - safe_qv.mean(axis=-2, keepdims=True)
    pre_ss = (pv ** 2).sum(axis=-2)
    post_ss = (qv ** 2).sum(axis=-2)
    num = (pv * qv).sum(axis=-2)
    overflow_raw = (~jnp.isfinite(pre_ss)) | (~jnp.isfinite(post_ss)) | (~jnp.isfinite(num))
    undefined_raw = undefined_raw | overflow_raw
    active_ss = (pre_ss > 0.0) & (post_ss > 0.0) & (~overflow_raw)
    safe_pre = jnp.where(active_ss, pre_ss, jnp.asarray(1.0, dtype=pre_ss.dtype))
    safe_post = jnp.where(active_ss, post_ss, jnp.asarray(1.0, dtype=post_ss.dtype))
    safe_num = jnp.where(active_ss, num, jnp.asarray(0.0, dtype=num.dtype))
    den = jnp.where(active_ss, jnp.sqrt(safe_pre) * jnp.sqrt(safe_post), jnp.asarray(0.0, dtype=pre_ss.dtype)) + 1e-6
    corr = (safe_num / den) ** 2
    if corr.ndim == 2:
        undefined = undefined_raw.any(axis=0)
        corr = corr.mean(axis=0)
    else:
        undefined = undefined_raw
    undefined = undefined | (~jnp.isfinite(corr))

    valid = ~undefined
    if smooth_k is not None:
        taps = jnp.arange(-k, k + 1, dtype=corr.dtype)
        weights = jnp.exp(-(taps**2) / (2.0 * (k / 2.0) ** 2))
        weights = weights / weights.sum()
        v_mask = valid.astype(corr.dtype)
        num_c = jnp.convolve(jnp.pad(jnp.where(valid, corr, jnp.asarray(0.0, dtype=corr.dtype)), k, mode="edge"), weights, mode="valid")
        den_c = jnp.convolve(jnp.pad(v_mask, k, mode="edge"), weights, mode="valid")
        floor = (
            max(1e-12, float(jnp.finfo(corr.dtype).tiny))
            if jnp.issubdtype(corr.dtype, jnp.floating)
            else 1e-12
        )
        corr = jnp.where(
            den_c > 0.0,
            num_c / jnp.maximum(den_c, jnp.asarray(floor, dtype=corr.dtype)),
            corr,
        )
    n_valid = jnp.maximum(jnp.sum(valid.astype(corr.dtype)), jnp.asarray(1.0, dtype=corr.dtype))
    corr_mean = jnp.sum(jnp.where(valid, corr, jnp.asarray(0.0, dtype=corr.dtype))) / n_valid
    diff = jnp.where(valid, corr - corr_mean, jnp.asarray(0.0, dtype=corr.dtype))
    corr_var = jnp.sum(diff * diff) / n_valid
    safe_var = jnp.where(corr_var > 0.0, corr_var, jnp.asarray(1.0, dtype=corr.dtype))
    corr_std = jnp.where(corr_var > 0.0, jnp.sqrt(safe_var), jnp.asarray(0.0, dtype=corr.dtype))
    z = (corr - corr_mean) / (corr_std + 1e-6)
    return jnp.where(undefined, jnp.asarray(1.0, dtype=z.dtype), z)


def mcdp_hdp_step(weights, mcdp, key, eta, w_max=None):
    """One GSDR generation update as an outer-loop HDP step, simple MCDP form.

    HDP grammar ``dW = F_W(H)`` at the generation timescale, with ``H`` the
    per-edge MCDP factors ``m`` (:func:`mcdp_factors` of the batch traces)::

        W' = clip(W + eta * xi * W * m, 0, w_max),   xi ~ N(0, 1) per edge

    This is the stochastic delta of :func:`gsdr_mcdp_transform` alone (Hamm
    2026-10-20, P-039): no ``a`` walk, no inner SDR step and no ``lambda``
    schedule. Selection (keep the best, revert) stays with the caller.
    ``w_max=None`` clips at 0 only.
    """
    eta_f = _validate_finite_float("eta", eta, min_value=0.0)
    w_max_f = (
        None
        if w_max is None
        else _validate_finite_float("w_max", w_max, min_value=0.0, min_exclusive=True)
    )
    w = jnp.asarray(weights)
    if not jnp.issubdtype(w.dtype, jnp.floating):
        raise ValueError("weights must have floating dtype, got %s" % w.dtype)
    m = jnp.asarray(mcdp)
    if jnp.issubdtype(m.dtype, jnp.complexfloating) or jnp.issubdtype(m.dtype, jnp.bool_):
        raise ValueError("mcdp must have real numeric dtype, got %s" % m.dtype)
    m = m.astype(w.dtype)
    if m.shape != w.shape:
        raise ValueError(
            "mcdp shape %s differs from weights shape %s" % (tuple(m.shape), tuple(w.shape))
        )
    if eta_f == 0.0:
        return jnp.clip(w, 0.0, w_max_f)
    xi = jax.random.normal(key, w.shape, dtype=w.dtype)
    return jnp.clip(w + jnp.asarray(eta_f, dtype=w.dtype) * xi * w * m, 0.0, w_max_f)


def step_gsdr_transform(
    u_t: jnp.ndarray,
    grad_l: jnp.ndarray,
    state: Any,
    hyperparams: dict,
) -> tuple[jnp.ndarray, Any]:
    """Plain gradient-descent step: ``u_t - eta * grad_l``.

    Despite the ``GSDRState``/``GSDR`` naming and ``deselection_counter``
    field, this does NOT implement genetic deselection or any behavior
    beyond ``state``/``hyperparams`` plumbing -- ``state``
    (including ``deselection_counter``) is passed through unchanged, never
    read or updated. A separate, more elaborate Genetic SDR implementation
    exists at :func:`jaxfne.optim.core.gsdr_transform` -- but it is NOT what
    ``Model.tune(optimizer="GSDR", ...)`` calls either (that string dispatches
    through ``_resolve_optimizer`` to the blackbox candidate-proposal path,
    ``propose_blackbox_candidates``, which never references
    ``gsdr_transform``). Passing a raw ``optax.GradientTransformation`` (any
    object with callable ``init`` and ``update``) to ``_resolve_optimizer``
    wraps it as ``OptimizerSpec(optimizer="optax_custom",
    optimizer_class="differentiable", differentiability_status="not_checked",
    surrogate_status="not_applicable", optax_transform=optimizer)`` after
    calling ``_reject_unwired_agsdr_transform``; because
    ``differentiability_status`` defaults to ``"not_checked"``, a bare
    transform passed to ``Model.tune(optimizer=tx)`` is blocked until wrapped
    in an ``OptimizerSpec`` that declares ``"differentiable"`` or
    ``"declared_surrogate"``. ``gsdr_transform`` is exercised directly by
    tests (such as ``tests/test_optim_tune.py`` and
    ``tests/test_optim_transform_leaf_noise.py``), not by any confirmed
    production call path. Kept for backward
    compatibility with any caller using the lower-level
    ``step(u_t, grad_l, state, hyperparams)`` signature.
    """
    unknown = sorted(str(k) for k in set(hyperparams) - {"eta"})
    if unknown:
        raise ValueError(
            f"step_gsdr_transform: unknown hyperparameter(s) {unknown}; this kernel reads only ['eta']"
        )
    if not jnp.issubdtype(u_t.dtype, jnp.floating):
        raise ValueError(
            f"step_gsdr_transform: u_t must have floating dtype, got {u_t.dtype}"
        )
    if u_t.shape != grad_l.shape:
        raise ValueError(
            f"step_gsdr_transform: u_t shape {tuple(u_t.shape)} != grad_l shape {tuple(grad_l.shape)}"
        )
    target_dtype = u_t.dtype
    raw_eta = hyperparams.get("eta", 0.01)
    if isinstance(raw_eta, jax.core.Tracer):
        if jnp.issubdtype(raw_eta.dtype, jnp.complexfloating) or jnp.issubdtype(
            raw_eta.dtype, jnp.bool_
        ):
            raise ValueError(f"eta must be a finite real number, got dtype {raw_eta.dtype}")
        eta = jnp.asarray(raw_eta, dtype=target_dtype)
    else:
        eta_f = _validate_finite_float("eta", raw_eta, min_value=0.0)
        eta = jnp.asarray(eta_f, dtype=target_dtype)
    u_next = u_t - eta * grad_l
    return u_next, state


def gsdr_mcdp_transform(
    inner_optimizer: Optional[Any] = None,
    stochastic_scale: float = 1.0,
    deselection_threshold: float = 3.0,
    a_init: float = 0.0,
    a_dynamic: bool = True,
    a_step: float = 0.1,
    lambda_d: float = 1.0,
    checkpoint_n: int = 5,
    w_max: Optional[float] = None,
    a_rule: str = "legacy",
    lambda_schedule: str = "constant",
    lambda_tau: float = 10.0,
    reset_inner_state: bool = False,
) -> Any:
    """Return an Optax-compatible GradientTransformation for GSDR with MCDP.

    Fig. 6 lane port (settings observed in the authors' run: inner SDR
    ``learning_rate=0.1, momentum=0.4``, ``deselection_threshold=3.0`` (the
    paper's C), ``a_init=0.0`` dynamic, ``lambda_d=1.0``,
    ``checkpoint_n=5``, ``mcdp=True``; PORT_SPEC section 10). Each update
    combines the inner gradient step with an MCDP-gated stochastic delta
    ``noise * params * mcdp`` mixed by the weight ``a``::

        update = lambda_d * (a * delta + (1 - a) * inner)

    ``lambda_d`` is a constant multiplier by default. The authors' code
    (``gsdr/optimizers.py``, ``GSDR``) instead multiplies the step by
    ``t**2 * (1 - exp(-t / 10))``, with ``t`` the number of steps since the
    last best loss (0 right after an improvement or a reset), and does not
    use ``lambda_d``; ``lambda_schedule="authors"`` applies that factor
    (with ``lambda_tau`` in place of the 10) on top of ``lambda_d``, so the
    two agree at ``lambda_d=1``. ``stochastic_scale`` scales the stochastic delta term only
    (the lane's exploration-magnitude knob: 1.0 keeps the oracle-matched
    delta, 0.0 reduces the update to the scaled inner step); it exists so a
    caller can shrink or grow exploration without touching the inner step.
    ``a`` starts at ``a_init`` and, when ``a_dynamic``, takes a uniform
    ``±a_step`` random walk per update clipped to ``[0, 1]`` (the walk draws
    from the update key, so updates stay deterministic in key). The walked
    ``a`` is kept only when the step improved: state carries the accepted
    ``a`` and the proposed ``a``; at each update with a loss, the proposal
    is accepted when the loss improves on the previous best loss and
    otherwise the accepted ``a`` is kept; then a new proposal is drawn.
    By default (``a_rule="legacy"``) the step uses the accepted ``a``, so a
    proposal is judged on a step that did not use it. Two options change
    that: ``a_rule="judged"`` uses the new proposal in the step that draws
    it, and at the next update keeps it only if that step improved the
    loss, else reverts to the accepted ``a``; ``a_rule="authors"`` follows
    the authors' code, which uses the walked ``a`` in the same step and
    always keeps it (no revert; their ``a_opt`` is stored but never read).
    With either option a proposal is not judged when the step was a reset.
    ``w_max`` clamps the update so ``params + update`` lies in ``[0, w_max]``
    (``None`` means no clamp). Selection tracks the best loss and
    parameters: a C-threshold revert
    (``loss > best_loss * deselection_threshold``), a stagnation reset
    (``checkpoint_n`` updates without improvement) and a non-finite-loss
    revert each return ``best_params - params`` deltas, mirroring
    :func:`jaxfne.optim.core.gsdr_transform`. The C-threshold comparison is
    ``>`` (the authors' code); the paper text says ``>=`` -- the sources
    differ and the code follows the authors' code. On a reset the authors'
    code also restores the inner optimizer state to the one held at the
    best; by default only the parameters return and the inner state (for
    example momentum) is kept; ``reset_inner_state=True`` restores it as
    the authors do. Defaults reproduce the earlier numbers bit for bit;
    the defaults depart from the authors' code on ``a_rule``, ``lambda_schedule``
    and ``reset_inner_state``; ``a_rule="authors"``, ``lambda_schedule="authors"``
    and ``reset_inner_state=True`` follow it, while ``a_rule="judged"`` is a
    variant that is not in their code.
    ``mcdp=None`` voids the
    epoch
    (the NaN-batch case in the lane): zero updates, state unchanged.
    ``update`` requires an explicit ``key``. Like
    :func:`jaxfne.optim.core.gsdr_transform`, ``update`` runs host-side
    (Python control flow on the loss) and is not ``jax.jit``-compatible.
    """
    from .core import require_optax

    optax = require_optax()

    deselection_threshold = _validate_finite_float(
        "deselection_threshold", deselection_threshold, min_value=1.0
    )
    n_stagnant = _validate_pos_int("checkpoint_n", checkpoint_n)
    a_init = _validate_finite_float("a_init", a_init, min_value=0.0, max_value=1.0)
    lambda_d = _validate_finite_float(
        "lambda_d", lambda_d, min_value=0.0, min_exclusive=True
    )
    stochastic_scale = _validate_finite_float(
        "stochastic_scale", stochastic_scale, min_value=0.0
    )
    a_step = _validate_finite_float("a_step", a_step, min_value=0.0, max_value=1.0)
    if w_max is not None:
        w_max = _validate_finite_float("w_max", w_max, min_value=0.0, min_exclusive=True)
    if a_rule not in ("legacy", "judged", "authors"):
        raise ValueError(
            "a_rule must be 'legacy', 'judged' or 'authors', got %r" % (a_rule,)
        )
    if lambda_schedule not in ("constant", "authors"):
        raise ValueError(
            "lambda_schedule must be 'constant' or 'authors', got %r" % (lambda_schedule,)
        )
    lambda_tau = _validate_finite_float(
        "lambda_tau", lambda_tau, min_value=0.0, min_exclusive=True
    )

    if inner_optimizer is None:
        inner_optimizer = optax.sgd(learning_rate=0.1, momentum=0.4)

    def init(params: Any) -> tuple[GSDRMCDPState, Any]:
        inner_state = inner_optimizer.init(params)
        return GSDRMCDPState(
            step=0,
            best_param=params,
            a=float(a_init),
            a_proposed=float(a_init),
            best_inner_state=inner_state if reset_inner_state else None,
        ), inner_state

    def _broadcast_mcdp(template: Any, mcdp: Any) -> Any:
        factors = jnp.asarray(mcdp)

        def _one(leaf: Any) -> Any:
            if not hasattr(leaf, "shape"):
                return leaf
            try:
                full = jnp.broadcast_to(
                    factors.astype(leaf.dtype) if hasattr(leaf, "dtype") else factors,
                    leaf.shape,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "mcdp factors shape %s do not broadcast to leaf shape %s"
                    % (tuple(factors.shape), tuple(leaf.shape))
                ) from exc
            return full

        return jax.tree_util.tree_map(_one, template)

    def update(
        grads: Any,
        state: tuple[GSDRMCDPState, Any],
        params: Optional[Any] = None,
        *,
        loss: Optional[float] = None,
        key: Optional[Any] = None,
        mcdp: Optional[Any] = None,
    ) -> tuple[Any, tuple[GSDRMCDPState, Any]]:
        if key is None:
            raise ValueError("GSDR-MCDP transform requires explicit PRNG key")

        gsdr_state, inner_state = state
        template = params if params is not None else grads
        if mcdp is None:
            return (
                jax.tree_util.tree_map(
                    lambda x: jnp.zeros_like(x) if hasattr(x, "dtype") else x,
                    template,
                ),
                state,
            )

        inner_state_before = inner_state
        inner_updates, inner_state = inner_optimizer.update(grads, inner_state, params)

        key_delta, key_walk = jax.random.split(key)
        # One split key per leaf, as in the source (HNXJ/GSDR gsdr/optimizers.py:194-196; P-060).
        noise = _leafwise_normal(key_delta, inner_updates)
        if params is not None:
            scaled = jax.tree_util.tree_map(
                lambda n, p: n * p if hasattr(n, "dtype") else n, noise, params
            )
        else:
            scaled = noise
        factors = _broadcast_mcdp(inner_updates, mcdp)
        delta = jax.tree_util.tree_map(
            lambda s, f: (
                jnp.where(stochastic_scale == 0.0, jnp.zeros_like(s), stochastic_scale * s * f)
                if hasattr(s, "dtype")
                else s
            ),
            scaled,
            factors,
        )

        loss_f: Optional[float] = None
        if loss is not None:
            if _is_disallowed_scalar(loss):
                raise ValueError("loss must be a real scalar or None, got %r" % (loss,))
            if hasattr(loss, "ndim") and loss.ndim != 0:
                raise ValueError(
                    "loss must be a real scalar or None, got shape %s" % (tuple(loss.shape),)
                )
            try:
                loss_f = float(loss)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("loss must be a real scalar or None, got %r" % (loss,)) from exc
            finite = math.isfinite(loss_f)
        else:
            finite = False
        improves = finite and (loss_f < gsdr_state.best_loss)
        accepted = gsdr_state.a
        if a_dynamic and finite:
            # Keep the walked `a` only when the step improved: accept the
            # previously proposed `a` on improvement, else revert to the
            # accepted one; then propose a new walk step. a_rule "authors"
            # always keeps it; "judged" and "authors" use the new proposal
            # in this step (the proposal kept above was used in the last).
            if a_rule == "authors":
                accepted = gsdr_state.a_proposed
            else:
                accepted = gsdr_state.a_proposed if improves else gsdr_state.a
            step_walk = jax.random.uniform(
                key_walk, shape=(), minval=-a_step, maxval=a_step
            )
            proposed = float(jnp.clip(accepted + step_walk, 0.0, 1.0))
            used_a = accepted if a_rule == "legacy" else proposed
        else:
            proposed = gsdr_state.a_proposed
            used_a = accepted

        current_step = gsdr_state.step + 1
        last_improve = (
            current_step
            if improves and params is not None
            else gsdr_state.last_improve_step
        )
        step_scale = lambda_d
        if lambda_schedule == "authors":
            since_best = current_step - last_improve
            step_scale = (
                0.0
                if since_best == 0
                else lambda_d * (since_best**2 * (-math.expm1(-since_best / lambda_tau)))
            )
            if not math.isfinite(step_scale):
                raise ValueError(
                    "lambda_schedule='authors' step_scale overflowed "
                    "(lambda_d=%r, since_best=%r, lambda_tau=%r)"
                    % (lambda_d, since_best, lambda_tau)
                )

        def _mix_gsdr_leaf(d: Any, u: Any) -> Any:
            if not hasattr(u, "dtype"):
                return u
            d_term = jnp.where(used_a == 0.0, jnp.zeros_like(u), used_a * d)
            u_term = jnp.where((1.0 - used_a) == 0.0, jnp.zeros_like(u), (1.0 - used_a) * u)
            return jnp.where(step_scale == 0.0, jnp.zeros_like(u), step_scale * (d_term + u_term))

        combined = jax.tree_util.tree_map(_mix_gsdr_leaf, delta, inner_updates)
        best_inner = gsdr_state.best_inner_state
        if reset_inner_state and improves and params is not None:
            best_inner = inner_state_before

        new_best_loss = gsdr_state.best_loss
        new_best_param = gsdr_state.best_param
        stagnant = gsdr_state.stagnant
        reset_counter = gsdr_state.reset_counter
        if loss_f is not None and params is not None:
            new_best_loss = loss_f if improves else gsdr_state.best_loss
            new_best_param = params if improves else gsdr_state.best_param
            stagnant = 0 if improves else gsdr_state.stagnant + 1
            best_l = float(gsdr_state.best_loss)
            thresh = float(deselection_threshold)
            if best_l > 0.0:
                if math.isfinite(best_l):
                    limit = best_l * thresh
                    exceeded = (
                        loss_f > limit
                        if math.isfinite(limit)
                        else (loss_f / thresh) > best_l
                    )
                else:
                    exceeded = False
            elif best_l < 0.0:
                exceeded = loss_f > best_l / thresh
            else:
                exceeded = loss_f > 0.0
            deselect = (not finite) or (finite and exceeded)
            should_reset = deselect or stagnant >= n_stagnant
            if should_reset:
                combined = jax.tree_util.tree_map(
                    lambda p_use, p: p_use - p if hasattr(p, "dtype") else p,
                    new_best_param,
                    params,
                )
                stagnant = 0
                last_improve = current_step
                if a_rule != "legacy":
                    proposed = accepted  # the proposal was not used by a step
                if reset_inner_state and best_inner is not None:
                    inner_state = best_inner
            reset_counter = gsdr_state.reset_counter + (1 if should_reset else 0)
        if w_max is not None and params is not None:
            cap = float(w_max)
            combined = jax.tree_util.tree_map(
                lambda u, p: jnp.clip(p + u, 0.0, cap) - p
                if hasattr(u, "dtype")
                else u,
                combined,
                params,
            )
        new_state = GSDRMCDPState(
            step=gsdr_state.step + 1,
            best_loss=float(new_best_loss),
            best_param=new_best_param,
            stagnant=int(stagnant),
            reset_counter=reset_counter,
            a=accepted,
            a_proposed=proposed,
            var_sup_ema=gsdr_state.var_sup_ema,
            var_unsup_ema=gsdr_state.var_unsup_ema,
            ema_decay=gsdr_state.ema_decay,
            last_improve_step=last_improve,
            best_inner_state=best_inner,
        )

        return combined, (new_state, inner_state)

    @dataclass(frozen=True)
    class GradientTransformation:
        init: Callable[[Any], Any]
        update: Callable[..., Any]

    return GradientTransformation(init=init, update=update)
