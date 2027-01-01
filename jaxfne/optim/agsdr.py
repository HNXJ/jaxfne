"""Adaptive Genetic Stochastic Delta Rule (AGSDR) optimization kernel for jaxfne.optim.

Evaluated as an uncalibrated computational scaffold.
Outputs are handled as a structured simulation proxy (amplitude_claim_allowed=False).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .base import BaseSDRState
from .core import require_optax


@dataclass(frozen=True)
class AGSDRState(BaseSDRState):
    """Adaptive Genetic Stochastic Delta Rule optimizer state.

    COMPATIBILITY surface -- see ``step_agsdr_transform``: despite the name,
    this class backs a plain gradient-descent step and does NOT implement
    canonical AGSDR (genetic deselection / adaptive two-phase search). The
    canonical AGSDR engines are ``_run_agsdr_optimization_loop`` and
    ``propose_blackbox_candidates`` in ``jaxfne.optim.core``.
    """
    deselection_counter: int = 0
    alpha_adaptive: float = 0.7  # Adaptive alpha, updated via variance ratio


def step_agsdr_transform(
    u_t: jnp.ndarray,
    grad_l: jnp.ndarray,
    state: Any,
    hyperparams: dict,
) -> tuple[jnp.ndarray, Any]:
    """Plain gradient-descent step: ``u_t - eta * grad_l``.

    COMPATIBILITY surface (documented misnomer). Despite the
    ``AGSDRState``/``AGSDR`` naming and ``deselection_counter``/
    ``alpha_adaptive`` fields, this does NOT implement genetic deselection or
    adaptive two-phase search -- ``state`` is passed through unchanged, none
    of its extra fields are read or updated. For canonical Optax-compliant
    nested AGSDR use :func:`agsdr_optax_transform` (``Model.tune(optimizer=...)``
    takes it only with ``mode="supervised"``; see that function).
    Kept for backward compatibility with any caller
    using the lower-level ``step(u_t, grad_l, state, hyperparams)``
    signature.
    """
    unknown = sorted(str(k) for k in set(hyperparams) - {"eta"})
    if unknown:
        raise ValueError(
            f"step_agsdr_transform: unknown hyperparameter(s) {unknown}; this kernel reads only ['eta']"
        )
    target_dtype = u_t.dtype
    eta = jnp.array(hyperparams.get("eta", 0.01), dtype=target_dtype)
    u_next = u_t - eta * grad_l
    return u_next, state


VALID_AGSDR_MODES = frozenset({
    "supervised",
    "unsupervised",
    "static_gsdr",
    "AGSDR-V",
    "AGSDR-MV",
    "AGSDR-C",
    "AGSDR-B",
    "AGSDR-H",
    "AGSDR-W",
    "AGSDR-X",
})


class AGSDRStatsState(NamedTuple):
    """Pure-JAX pytree state for Optax-compliant nested AGSDR."""

    step: jax.Array
    inner_state: Any
    mu_s: Any
    mu_r: Any
    v_s_raw: jax.Array
    v_r_raw: jax.Array
    c_sr_raw: jax.Array
    v_s: jax.Array
    v_r: jax.Array
    c_sr: jax.Array
    alpha_hist: jax.Array
    has_alpha_hist: jax.Array
    cached_r: Any
    has_cached_r: jax.Array
    cached_alpha: jax.Array
    steps_since_aux: jax.Array
    aux_evals: jax.Array
    accum_w_drift: jax.Array
    w_prev: Any
    s_anchor: Any
    has_anchor: jax.Array
    ema_step: jax.Array


def _params_float_dtype(params: Any) -> Any:
    leaves = jax.tree_util.tree_leaves(params)
    for x in leaves:
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating):
            return x.dtype
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def _tree_dot(a: Any, b: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda x, y: jnp.sum(x * y), a, b))
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
    return sum(leaves[1:], leaves[0])


def _tree_l2_norm(a: Any) -> jax.Array:
    return jnp.sqrt(jnp.maximum(_tree_dot(a, a), 0.0))


def _tree_all_finite(tree: Any) -> jax.Array:
    flags = [
        jnp.all(jnp.isfinite(x))
        for x in jax.tree_util.tree_leaves(tree)
        if hasattr(x, "dtype")
        and (
            jnp.issubdtype(x.dtype, jnp.floating)
            or jnp.issubdtype(x.dtype, jnp.complexfloating)
        )
    ]
    if not flags:
        return jnp.asarray(True)
    return jnp.all(jnp.stack(flags))


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, bool) or (
        hasattr(value, "dtype") and str(value.dtype) == "bool"
    )


def _validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a finite float, not bool")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite float, got {value!r}") from exc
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
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive int, got {value!r}") from exc
    if iv < 1 or iv != value:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return iv


def _alpha_var_opt_jax(v_s: jax.Array, v_r: jax.Array, c_sr: jax.Array, eps: float = 1e-12) -> jax.Array:
    eps_f = _validate_finite_float("eps", eps, min_value=0.0, min_exclusive=True)
    denom = v_s + v_r - 2.0 * c_sr
    fallback = jnp.where(v_s <= v_r, 1.0, 0.0)
    raw = jnp.clip((v_r - c_sr) / jnp.maximum(denom, eps_f), 0.0, 1.0)
    out = jnp.where(denom <= eps_f, fallback, raw)
    return jnp.where(jnp.isfinite(out), out, jnp.asarray(0.5, dtype=out.dtype))


def _alpha_mse_opt_jax(
    v_s: jax.Array,
    v_r: jax.Array,
    bias_sq: jax.Array,
    c_sr: jax.Array,
    eps: float = 1e-12,
) -> jax.Array:
    eps_f = _validate_finite_float("eps", eps, min_value=0.0, min_exclusive=True)
    denom = v_s + v_r + bias_sq - 2.0 * c_sr
    fallback = jnp.where(v_s <= (v_r + bias_sq), 1.0, 0.0)
    raw = jnp.clip((v_r + bias_sq - c_sr) / jnp.maximum(denom, eps_f), 0.0, 1.0)
    out = jnp.where(denom <= eps_f, fallback, raw)
    return jnp.where(jnp.isfinite(out), out, jnp.asarray(0.5, dtype=out.dtype))


def agsdr_optax_transform(
    inner_optimizer: Any = None,
    *,
    mode: str = "AGSDR-H",
    static_alpha: float = 0.5,
    ema_decay: float = 0.9,
    alpha_ema_decay: float = 0.85,
    k_aux: int = 1,
    k_alpha: int = 1,
    adaptive_kr: bool = False,
    eps_budget: float = 0.25,
    drift_scale: float = 1.0,
    transition_thresh: float = 1.25,
    k_min: int = 1,
    k_max: int = 12,
    weight_scale: float = 1.0,
    activity_scale: float = 0.5,
) -> Any:
    """Create a CANONICAL pure-JAX Optax ``GradientTransformationExtraArgs`` for nested AGSDR.

    Outside ``mode="supervised"`` the transform mixes the gradient with ``aux_updates``, which
    you pass in ``tx.update(updates, state, params, aux_updates=...)``. Called without
    ``aux_updates``, ``tx.update`` applies the plain update of ``inner_optimizer`` in every mode.

    ``Model.tune(optimizer=tx)`` does not pass ``aux_updates``: it accepts the transform only
    with ``mode="supervised"`` (a plain update of ``inner_optimizer``) and raises ``ValueError``
    for any other mode; for those, call ``tx.update`` yourself. Even in ``"supervised"`` mode
    ``Model.tune`` resolves a bare transform to ``differentiability_status="not_checked"``
    and returns a blocked result without tuning. To run it, pass
    ``OptimizerSpec(optimizer="optax_custom", optimizer_class="differentiable",
    differentiability_status="differentiable", surrogate_status="not_applicable",
    optax_transform=tx)``.
    """
    if mode not in VALID_AGSDR_MODES:
        raise ValueError(f"Unknown AGSDR mode {mode!r}; expected one of {sorted(VALID_AGSDR_MODES)}")
    k_aux = _validate_pos_int("k_aux", k_aux)
    k_alpha = _validate_pos_int("k_alpha", k_alpha)
    k_min = _validate_pos_int("k_min", k_min)
    k_max = _validate_pos_int("k_max", k_max)
    if k_max < k_min:
        raise ValueError(f"Invalid k_min/k_max: {k_min}/{k_max}")

    d = _validate_finite_float("ema_decay", ema_decay, min_value=0.0, max_value=1.0, max_exclusive=True)
    g = _validate_finite_float(
        "alpha_ema_decay", alpha_ema_decay, min_value=0.0, max_value=1.0, max_exclusive=True
    )
    a_static = _validate_finite_float("static_alpha", static_alpha, min_value=0.0, max_value=1.0)
    eps_budget = _validate_finite_float("eps_budget", eps_budget, min_value=0.0)
    drift_scale = _validate_finite_float("drift_scale", drift_scale, min_value=0.0)
    transition_thresh = _validate_finite_float("transition_thresh", transition_thresh, min_value=0.0)
    weight_scale = _validate_finite_float("weight_scale", weight_scale, min_value=0.0)
    activity_scale = _validate_finite_float("activity_scale", activity_scale, min_value=0.0)

    optax = require_optax()
    inner = optax.adam(1e-3) if inner_optimizer is None else inner_optimizer

    def init_fn(params: Any) -> AGSDRStatsState:
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        sdtype = _params_float_dtype(params)
        f0 = jnp.asarray(0.0, dtype=sdtype)
        return AGSDRStatsState(
            step=jnp.asarray(0, dtype=jnp.int32),
            inner_state=inner.init(params),
            mu_s=zeros,
            mu_r=zeros,
            v_s_raw=f0,
            v_r_raw=f0,
            c_sr_raw=f0,
            v_s=f0,
            v_r=f0,
            c_sr=f0,
            alpha_hist=jnp.asarray(a_static, dtype=sdtype),
            has_alpha_hist=jnp.asarray(False),
            cached_r=zeros,
            has_cached_r=jnp.asarray(False),
            cached_alpha=jnp.asarray(
                1.0 if mode == "supervised" else (0.0 if mode == "unsupervised" else a_static),
                dtype=sdtype,
            ),
            steps_since_aux=jnp.asarray(0, dtype=jnp.int32),
            aux_evals=jnp.asarray(0, dtype=jnp.int32),
            accum_w_drift=f0,
            w_prev=zeros if params is not None else None,
            s_anchor=zeros,
            has_anchor=jnp.asarray(False),
            ema_step=jnp.asarray(0, dtype=jnp.int32),
        )

    def update_fn(
        updates: Any,
        state: AGSDRStatsState,
        params: Any = None,
        *,
        aux_updates: Any = None,
        w_drift_ratio: jax.Array | float | None = None,
        act_dev: jax.Array | float | None = None,
        **extra_args: Any,
    ) -> tuple[Any, AGSDRStatsState]:
        sdtype = state.cached_alpha.dtype
        if mode == "supervised" or aux_updates is None:
            inner_updates, next_inner_state = inner.update(updates, state.inner_state, params)
            next_state = state._replace(
                step=state.step + 1,
                inner_state=next_inner_state,
                cached_alpha=jnp.asarray(1.0, dtype=sdtype),
            )
            return inner_updates, next_state

        step_next = state.step + 1
        is_first = ~state.has_cached_r

        if params is not None:
            step_drift = jnp.where(
                state.has_cached_r,
                _tree_l2_norm(jax.tree_util.tree_map(lambda a, b: a - b, params, state.w_prev)),
                0.0,
            )
            step_drift_safe = jnp.where(jnp.isfinite(step_drift), step_drift, 0.0)
            cand_accum_drift = state.accum_w_drift + step_drift_safe
            accum_drift = jnp.where(
                jnp.isfinite(cand_accum_drift), cand_accum_drift, state.accum_w_drift
            )
            params_finite = _tree_all_finite(params)
            w_prev_next = jax.tree_util.tree_map(
                lambda nw, old: jnp.where(params_finite, nw, old), params, state.w_prev
            )
        else:
            accum_drift = state.accum_w_drift
            w_prev_next = state.w_prev

        if adaptive_kr:
            anchor_norm = jnp.maximum(_tree_l2_norm(state.s_anchor), 1e-8)
            delta_s = _tree_l2_norm(jax.tree_util.tree_map(lambda a, b: a - b, updates, state.s_anchor)) / anchor_norm
            override = ((1.0 - state.cached_alpha) > 0.05) & (delta_s > transition_thresh)
            budget_trig = ((1.0 - state.cached_alpha) * drift_scale * (accum_drift + 0.35 * delta_s)) > eps_budget
            recompute_aux = is_first | (state.steps_since_aux >= k_max) | (
                (state.steps_since_aux >= k_min) & (override | budget_trig)
            )
        else:
            recompute_aux = is_first | ((state.step % k_aux) == 0)

        aux_finite = _tree_all_finite(aux_updates)
        update_r_cache = recompute_aux & aux_finite
        cached_r_next = jax.tree_util.tree_map(
            lambda fresh, old: jnp.where(update_r_cache, fresh, old),
            aux_updates,
            state.cached_r,
        )
        r_hat = cached_r_next
        s_finite = _tree_all_finite(updates)
        r_finite = _tree_all_finite(r_hat)
        all_finite = s_finite & (~recompute_aux | aux_finite) & r_finite
        update_anchor = update_r_cache & s_finite
        s_anchor_next = jax.tree_util.tree_map(
            lambda fresh, old: jnp.where(update_anchor, fresh, old),
            updates,
            state.s_anchor,
        )
        accum_drift_next = jnp.where(update_anchor, 0.0, accum_drift)
        steps_since_aux_next = jnp.where(
            update_r_cache, jnp.asarray(1, dtype=jnp.int32), state.steps_since_aux + 1
        )
        aux_evals_next = state.aux_evals + jnp.where(
            recompute_aux, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        )

        do_alpha_update = is_first | ((state.step % k_alpha) == 0)

        mu_s_next = jax.tree_util.tree_map(
            lambda s, m: jnp.where(is_first, s, d * m + (1.0 - d) * s),
            updates,
            state.mu_s,
        )
        mu_r_next = jax.tree_util.tree_map(
            lambda r, m: jnp.where(is_first, r, d * m + (1.0 - d) * r),
            r_hat,
            state.mu_r,
        )
        ds = jax.tree_util.tree_map(lambda s, m: s - m, updates, state.mu_s)
        dr = jax.tree_util.tree_map(lambda r, m: r - m, r_hat, state.mu_r)
        v_s_raw_cand = jnp.where(is_first, 0.0, d * state.v_s_raw + (1.0 - d) * _tree_dot(ds, ds))
        v_r_raw_cand = jnp.where(is_first, 0.0, d * state.v_r_raw + (1.0 - d) * _tree_dot(dr, dr))
        c_sr_raw_cand = jnp.where(is_first, 0.0, d * state.c_sr_raw + (1.0 - d) * _tree_dot(ds, dr))

        ema_step_cand = jnp.where(is_first, jnp.asarray(0, dtype=jnp.int32), state.ema_step + jnp.asarray(1, dtype=jnp.int32))
        debias = jnp.maximum(1.0 - jnp.power(jnp.asarray(d, dtype=sdtype), jnp.maximum(ema_step_cand, 1)), 1e-12)
        v_s_cand = jnp.where(is_first, jnp.asarray(0.0, dtype=sdtype), v_s_raw_cand / debias)
        v_r_cand = jnp.where(is_first, jnp.asarray(0.0, dtype=sdtype), v_r_raw_cand / debias)
        c_sr_cand = jnp.where(is_first, jnp.asarray(0.0, dtype=sdtype), c_sr_raw_cand / debias)

        moments_finite = (
            jnp.isfinite(v_s_raw_cand)
            & jnp.isfinite(v_r_raw_cand)
            & jnp.isfinite(c_sr_raw_cand)
            & jnp.isfinite(v_s_cand)
            & jnp.isfinite(v_r_cand)
            & jnp.isfinite(c_sr_cand)
        )
        mu_finite = _tree_all_finite(mu_s_next) & _tree_all_finite(mu_r_next)
        stats_valid = all_finite & moments_finite & mu_finite
        update_stats = do_alpha_update & stats_valid

        mu_s_out = jax.tree_util.tree_map(lambda nw, old: jnp.where(update_stats, nw, old), mu_s_next, state.mu_s)
        mu_r_out = jax.tree_util.tree_map(lambda nw, old: jnp.where(update_stats, nw, old), mu_r_next, state.mu_r)
        v_s_raw_out = jnp.where(update_stats, v_s_raw_cand, state.v_s_raw).astype(sdtype)
        v_r_raw_out = jnp.where(update_stats, v_r_raw_cand, state.v_r_raw).astype(sdtype)
        c_sr_raw_out = jnp.where(update_stats, c_sr_raw_cand, state.c_sr_raw).astype(sdtype)
        v_s_out = jnp.where(update_stats, v_s_cand, state.v_s).astype(sdtype)
        v_r_out = jnp.where(update_stats, v_r_cand, state.v_r).astype(sdtype)
        c_sr_out = jnp.where(update_stats, c_sr_cand, state.c_sr).astype(sdtype)
        ema_step_out = jnp.where(update_stats, ema_step_cand, state.ema_step)

        bias_vec = jax.tree_util.tree_map(lambda mr, ms: mr - ms, mu_r_out, mu_s_out)
        bias_sq = _tree_dot(bias_vec, bias_vec)
        norm_prod = jnp.maximum(_tree_l2_norm(mu_s_out) * _tree_l2_norm(mu_r_out), 1e-12)
        cos_align = _tree_dot(mu_s_out, mu_r_out) / norm_prod

        if mode == "unsupervised":
            alpha_cand = jnp.asarray(0.0, dtype=sdtype)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.asarray(0.0, dtype=sdtype)
        elif mode == "static_gsdr":
            alpha_cand = jnp.asarray(a_static, dtype=sdtype)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.asarray(a_static, dtype=sdtype)
        elif mode == "AGSDR-V":
            alpha_cand = _alpha_var_opt_jax(v_s_out, v_r_out, jnp.asarray(0.0, dtype=sdtype))
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-MV":
            alpha_cand = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, jnp.asarray(0.0, dtype=sdtype))
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-C":
            a_var = _alpha_var_opt_jax(v_s_out, v_r_out, c_sr_out)
            alpha_cand = jnp.where(cos_align < 0.0, 1.0, a_var)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-B":
            alpha_cand = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-H":
            a_raw = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            smoothed = jnp.where(state.has_alpha_hist, g * state.alpha_hist + (1.0 - g) * a_raw, a_raw)
            alpha_cand = jnp.clip(smoothed, 0.0, 1.0)
            alpha_ok = update_stats & jnp.isfinite(alpha_cand)
            alpha_hist_out = jnp.where(alpha_ok, alpha_cand, state.alpha_hist)
            has_hist_out = state.has_alpha_hist | alpha_ok
            alpha_t = jnp.where(alpha_ok, alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-W":
            a_b = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            ratio = jnp.asarray(0.0, dtype=sdtype) if w_drift_ratio is None else jnp.maximum(jnp.asarray(w_drift_ratio, dtype=sdtype), 0.0)
            alpha_cand = jnp.clip(a_b / (1.0 + weight_scale * ratio), 0.0, 1.0)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-X":
            a_b = _alpha_mse_opt_jax(v_s_out, v_r_out, bias_sq, c_sr_out)
            dev = jnp.asarray(0.0, dtype=sdtype) if act_dev is None else jnp.maximum(jnp.asarray(act_dev, dtype=sdtype), 0.0)
            alpha_cand = jnp.clip(a_b / (1.0 + activity_scale * dev), 0.0, 1.0)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        else:
            alpha_cand = jnp.asarray(a_static, dtype=sdtype)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)

        def _mix_leaf(s: Any, r: Any) -> Any:
            if not hasattr(s, "dtype"):
                return s
            a = alpha_t.astype(s.dtype)
            one_minus_a = jnp.asarray(1.0, dtype=s.dtype) - a
            safe_s = jnp.where(a == 0.0, jnp.zeros_like(s), s)
            safe_r = jnp.where(one_minus_a == 0.0, jnp.zeros_like(r), r)
            return a * safe_s + one_minus_a * safe_r

        mixed_grad = jax.tree_util.tree_map(_mix_leaf, updates, r_hat)
        inner_updates, next_inner_state = inner.update(mixed_grad, state.inner_state, params)
        next_state = AGSDRStatsState(
            step=step_next,
            inner_state=next_inner_state,
            mu_s=mu_s_out,
            mu_r=mu_r_out,
            v_s_raw=v_s_raw_out,
            v_r_raw=v_r_raw_out,
            c_sr_raw=c_sr_raw_out,
            v_s=v_s_out,
            v_r=v_r_out,
            c_sr=c_sr_out,
            alpha_hist=alpha_hist_out.astype(sdtype),
            has_alpha_hist=has_hist_out,
            cached_r=cached_r_next,
            has_cached_r=state.has_cached_r | stats_valid,
            cached_alpha=alpha_t,
            steps_since_aux=steps_since_aux_next,
            aux_evals=aux_evals_next,
            accum_w_drift=accum_drift_next.astype(sdtype),
            w_prev=w_prev_next,
            s_anchor=s_anchor_next,
            has_anchor=state.has_anchor | update_anchor,
            ema_step=ema_step_out,
        )
        return inner_updates, next_state

    update_fn._is_jaxfne_agsdr = True  # type: ignore[attr-defined]
    update_fn._agsdr_mode = mode  # type: ignore[attr-defined]
    return optax.GradientTransformationExtraArgs(init_fn, update_fn)
