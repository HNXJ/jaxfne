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

from .base import BaseSDRState
from .core import _leafwise_normal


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
    if isinstance(shift_steps, bool) or (
        hasattr(shift_steps, "dtype") and str(shift_steps.dtype) == "bool"
    ):
        raise ValueError("shift_steps must be a positive int, not bool")
    try:
        shift = int(shift_steps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("shift_steps must be a positive int, got %r" % (shift_steps,)) from exc
    if shift < 1 or shift != shift_steps:
        raise ValueError("shift_steps must be a positive int, got %r" % (shift_steps,))
    v = jnp.asarray(v_traces)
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
    if smooth_k is not None:
        if isinstance(smooth_k, bool):
            raise ValueError("smooth_k must be a positive int, not bool")
        k = int(smooth_k)
        if k < 1 or k != smooth_k:
            raise ValueError("smooth_k must be a positive int, got %r" % (smooth_k,))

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
        corr = jnp.where(den_c > 0.0, num_c / jnp.maximum(den_c, jnp.asarray(1e-12, dtype=corr.dtype)), corr)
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
    if not math.isfinite(float(eta)) or eta < 0:
        raise ValueError("eta must be finite and >= 0, got %r" % (eta,))
    if w_max is not None and not (math.isfinite(float(w_max)) and float(w_max) > 0):
        raise ValueError("w_max must be finite and positive, got %r" % (w_max,))
    w = jnp.asarray(weights)
    m = jnp.asarray(mcdp, dtype=w.dtype)
    if m.shape != w.shape:
        raise ValueError(
            "mcdp shape %s differs from weights shape %s" % (tuple(m.shape), tuple(w.shape))
        )
    xi = jax.random.normal(key, w.shape, dtype=w.dtype)
    return jnp.clip(w + eta * xi * w * m, 0.0, w_max)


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
    target_dtype = u_t.dtype
    eta = jnp.array(hyperparams.get("eta", 0.01), dtype=target_dtype)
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

    if isinstance(deselection_threshold, bool) or not (
        math.isfinite(float(deselection_threshold)) and float(deselection_threshold) >= 1.0
    ):
        raise ValueError(
            "deselection_threshold must be finite and >= 1, got %r" % (deselection_threshold,)
        )
    if isinstance(checkpoint_n, bool) or (
        hasattr(checkpoint_n, "dtype") and str(checkpoint_n.dtype) == "bool"
    ):
        raise ValueError("checkpoint_n must be a positive int, not bool")
    try:
        n_stagnant = int(checkpoint_n)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("checkpoint_n must be a positive int, got %r" % (checkpoint_n,)) from exc
    if n_stagnant < 1 or n_stagnant != checkpoint_n:
        raise ValueError("checkpoint_n must be a positive int, got %r" % (checkpoint_n,))
    if isinstance(a_init, bool) or not (math.isfinite(float(a_init)) and 0.0 <= float(a_init) <= 1.0):
        raise ValueError("a_init must be finite and lie in [0, 1], got %r" % (a_init,))
    if isinstance(lambda_d, bool) or not (math.isfinite(float(lambda_d)) and float(lambda_d) > 0.0):
        raise ValueError("lambda_d must be finite and positive, got %r" % (lambda_d,))
    if isinstance(stochastic_scale, bool) or not (
        math.isfinite(float(stochastic_scale)) and float(stochastic_scale) >= 0.0
    ):
        raise ValueError("stochastic_scale must be finite and >= 0, got %r" % (stochastic_scale,))

    if isinstance(a_step, bool) or not (math.isfinite(float(a_step)) and 0.0 <= float(a_step) <= 1.0):
        raise ValueError("a_step must be finite and lie in [0, 1], got %r" % (a_step,))
    if w_max is not None and (
        isinstance(w_max, bool) or not (math.isfinite(float(w_max)) and float(w_max) > 0.0)
    ):
        raise ValueError("w_max must be finite and positive, got %r" % (w_max,))
    if a_rule not in ("legacy", "judged", "authors"):
        raise ValueError(
            "a_rule must be 'legacy', 'judged' or 'authors', got %r" % (a_rule,)
        )
    if lambda_schedule not in ("constant", "authors"):
        raise ValueError(
            "lambda_schedule must be 'constant' or 'authors', got %r" % (lambda_schedule,)
        )
    if isinstance(lambda_tau, bool) or not (math.isfinite(float(lambda_tau)) and float(lambda_tau) > 0.0):
        raise ValueError("lambda_tau must be finite and positive, got %r" % (lambda_tau,))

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
            return jax.tree_util.tree_map(jnp.zeros_like, template), state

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
            lambda s, f: stochastic_scale * s * f if hasattr(s, "dtype") else s,
            scaled,
            factors,
        )

        finite = loss is not None and bool(
            jnp.all(jnp.isfinite(jnp.asarray(float(loss))))
        )
        improves = finite and (loss < gsdr_state.best_loss)
        accepted = gsdr_state.a
        if a_dynamic and loss is not None:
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
            proposed = accepted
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
            step_scale = lambda_d * since_best**2 * (
                1.0 - math.exp(-since_best / lambda_tau)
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
        if loss is not None and params is not None:
            new_best_loss = loss if improves else gsdr_state.best_loss
            new_best_param = params if improves else gsdr_state.best_param
            stagnant = 0 if improves else gsdr_state.stagnant + 1
            best_l = float(gsdr_state.best_loss)
            loss_f = float(loss)
            thresh = float(deselection_threshold)
            if best_l > 0.0:
                exceeded = loss_f > best_l * thresh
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
