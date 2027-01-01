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
import numpy as np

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
    if u_t.shape != grad_l.shape:
        raise ValueError(
            f"step_agsdr_transform: u_t shape {tuple(u_t.shape)} does not match grad_l shape {tuple(grad_l.shape)}"
        )
    if not jnp.issubdtype(u_t.dtype, jnp.floating):
        raise ValueError(f"step_agsdr_transform: u_t must have a floating dtype, got {u_t.dtype}")
    target_dtype = u_t.dtype
    eta_raw = hyperparams.get("eta", 0.01)
    if isinstance(eta_raw, jax.core.Tracer):
        eta = jnp.asarray(eta_raw, dtype=target_dtype)
    else:
        eta_f = _validate_finite_float("eta", eta_raw, min_value=0.0)
        eta = jnp.asarray(eta_f, dtype=target_dtype)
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


def _is_float_or_complex(x: Any) -> bool:
    return hasattr(x, "dtype") and (
        jnp.issubdtype(x.dtype, jnp.floating)
        or jnp.issubdtype(x.dtype, jnp.complexfloating)
    )


def _safe_floor(dtype: Any, value: float) -> jax.Array:
    if jnp.issubdtype(dtype, jnp.floating):
        return jnp.asarray(max(value, float(jnp.finfo(dtype).tiny)), dtype=dtype)
    return jnp.asarray(value, dtype=dtype)


def _params_float_dtype(params: Any) -> Any:
    min_dtype = jnp.float32
    default_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    has_float = False
    best = min_dtype
    for x in jax.tree_util.tree_leaves(params):
        if not hasattr(x, "dtype"):
            continue
        if jnp.issubdtype(x.dtype, jnp.floating):
            dt = jnp.promote_types(x.dtype, min_dtype)
            best = dt if not has_float else jnp.promote_types(best, dt)
            has_float = True
        elif jnp.issubdtype(x.dtype, jnp.complexfloating):
            real_dt = jnp.finfo(x.dtype).dtype
            dt = jnp.promote_types(real_dt, min_dtype)
            best = dt if not has_float else jnp.promote_types(best, dt)
            has_float = True
    return best if has_float else default_dtype


def _tree_max_abs(tree: Any, dtype: Any) -> jax.Array:
    vals = [
        jnp.max(jnp.abs(x)).astype(dtype)
        for x in jax.tree_util.tree_leaves(tree)
        if _is_float_or_complex(x) and x.size > 0
    ]
    if not vals:
        return jnp.asarray(0.0, dtype=dtype)
    return jnp.max(jnp.stack(vals))


def _scale_leaf(x: Any, scale: jax.Array, dtype: Any) -> Any:
    if not _is_float_or_complex(x):
        return x
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
        return x.astype(cdtype) / scale
    return x.astype(dtype) / scale


def _tree_dot(a: Any, b: Any, dtype: Any = None) -> jax.Array:
    leaves_a, treedef_a = jax.tree_util.tree_flatten(a)
    leaves_b, treedef_b = jax.tree_util.tree_flatten(b)
    if treedef_a != treedef_b:
        raise ValueError("Pytree structure mismatch in _tree_dot")
    default_dtype = (
        (jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)
        if dtype is None
        else dtype
    )
    terms = []
    for x, y in zip(leaves_a, leaves_b):
        if not _is_float_or_complex(x) or not _is_float_or_complex(y):
            continue
        if dtype is not None:
            if jnp.issubdtype(x.dtype, jnp.complexfloating) or jnp.issubdtype(
                y.dtype, jnp.complexfloating
            ):
                cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
                term = jnp.real(jnp.sum(jnp.conj(x.astype(cdtype)) * y.astype(cdtype))).astype(dtype)
            else:
                term = jnp.sum(x.astype(dtype) * y.astype(dtype)).astype(dtype)
        else:
            term = jnp.real(jnp.sum(jnp.conj(x) * y))
        terms.append(term)
    if not terms:
        return jnp.asarray(0.0, dtype=default_dtype)
    return sum(terms[1:], terms[0])


def _tree_l2_norm(a: Any, dtype: Any = None) -> jax.Array:
    dt = _params_float_dtype(a) if dtype is None else dtype
    scale = _tree_max_abs(a, dt)
    safe_scale = jnp.where(scale > 0.0, scale, jnp.asarray(1.0, dtype=dt))
    a_scaled = jax.tree_util.tree_map(lambda x: _scale_leaf(x, safe_scale, dt), a)
    dot_s = _tree_dot(a_scaled, a_scaled, dtype=dt)
    safe_dot = jnp.where(scale > 0.0, dot_s, jnp.asarray(1.0, dtype=dt))
    norm_s = jnp.sqrt(jnp.maximum(safe_dot, jnp.asarray(0.0, dtype=dt)))
    return jnp.where(scale > 0.0, scale * norm_s, jnp.asarray(0.0, dtype=dt))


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
    if isinstance(value, (complex, str, bytes, bytearray)):
        raise ValueError(f"{name} must be a finite real float, got {value!r}")
    if hasattr(value, "dtype") and getattr(value.dtype, "kind", None) not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a finite real float, got dtype {value.dtype}")
    if hasattr(value, "ndim") and value.ndim != 0:
        raise ValueError(f"{name} must be a scalar finite float, got shape {tuple(value.shape)}")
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
    out_dtype = jnp.result_type(v_s, v_r, c_sr)
    if not jnp.issubdtype(out_dtype, jnp.floating):
        out_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    calc_dtype = jnp.promote_types(out_dtype, jnp.float32)
    vs = jnp.asarray(v_s, dtype=calc_dtype)
    vr = jnp.asarray(v_r, dtype=calc_dtype)
    csr = jnp.asarray(c_sr, dtype=calc_dtype)
    eps_arr = _safe_floor(calc_dtype, eps_f)
    denom = vs + vr - 2.0 * csr
    fallback = jnp.where(
        vs <= vr, jnp.asarray(1.0, dtype=calc_dtype), jnp.asarray(0.0, dtype=calc_dtype)
    )
    raw = jnp.clip((vr - csr) / jnp.maximum(denom, eps_arr), 0.0, 1.0)
    out = jnp.where(denom <= eps_arr, fallback, raw)
    return jnp.where(jnp.isfinite(out), out, jnp.asarray(0.5, dtype=calc_dtype)).astype(out_dtype)


def _alpha_mse_opt_jax(
    v_s: jax.Array,
    v_r: jax.Array,
    bias_sq: jax.Array,
    c_sr: jax.Array,
    eps: float = 1e-12,
) -> jax.Array:
    eps_f = _validate_finite_float("eps", eps, min_value=0.0, min_exclusive=True)
    out_dtype = jnp.result_type(v_s, v_r, bias_sq, c_sr)
    if not jnp.issubdtype(out_dtype, jnp.floating):
        out_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    calc_dtype = jnp.promote_types(out_dtype, jnp.float32)
    vs = jnp.asarray(v_s, dtype=calc_dtype)
    vr = jnp.asarray(v_r, dtype=calc_dtype)
    bsq = jnp.asarray(bias_sq, dtype=calc_dtype)
    csr = jnp.asarray(c_sr, dtype=calc_dtype)
    eps_arr = _safe_floor(calc_dtype, eps_f)
    bsq_posinf = jnp.isposinf(bsq)
    safe_bsq = jnp.where(bsq_posinf, jnp.asarray(0.0, dtype=calc_dtype), bsq)
    denom = vs + vr + safe_bsq - 2.0 * csr
    fallback = jnp.where(
        vs <= (vr + safe_bsq),
        jnp.asarray(1.0, dtype=calc_dtype),
        jnp.asarray(0.0, dtype=calc_dtype),
    )
    raw = jnp.clip((vr + safe_bsq - csr) / jnp.maximum(denom, eps_arr), 0.0, 1.0)
    out = jnp.where(denom <= eps_arr, fallback, raw)
    finite_stats = jnp.isfinite(vs) & jnp.isfinite(vr) & jnp.isfinite(csr)
    out = jnp.where(finite_stats & bsq_posinf, jnp.asarray(1.0, dtype=calc_dtype), out)
    return jnp.where(jnp.isfinite(out), out, jnp.asarray(0.5, dtype=calc_dtype)).astype(out_dtype)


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
        if not (float(np.dtype(sdtype).type(d)) < 1.0):
            raise ValueError(
                f"ema_decay={ema_decay!r} rounds to 1.0 in dtype {sdtype}; "
                "reduce ema_decay or use float64 params with x64 enabled"
            )
        if not (float(np.dtype(sdtype).type(g)) < 1.0):
            raise ValueError(
                f"alpha_ema_decay={alpha_ema_decay!r} rounds to 1.0 in dtype {sdtype}; "
                "reduce alpha_ema_decay or use float64 params with x64 enabled"
            )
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
                cached_alpha=(
                    jnp.asarray(1.0, dtype=sdtype) if mode == "supervised" else state.cached_alpha
                ),
            )
            return inner_updates, next_state

        step_next = state.step + 1
        is_first = ~state.has_cached_r

        if params is not None:
            step_drift = jnp.where(
                state.has_cached_r,
                _tree_l2_norm(
                    jax.tree_util.tree_map(
                        lambda a, b: a - b if _is_float_or_complex(a) and _is_float_or_complex(b) else a,
                        params,
                        state.w_prev,
                    ),
                    sdtype,
                ),
                jnp.asarray(0.0, dtype=sdtype),
            )
            step_drift_safe = jnp.where(
                jnp.isfinite(step_drift), step_drift, jnp.asarray(0.0, dtype=sdtype)
            )
            cand_accum_drift = state.accum_w_drift + step_drift_safe
            accum_drift = jnp.where(
                jnp.isfinite(cand_accum_drift), cand_accum_drift, state.accum_w_drift
            )
            params_finite = _tree_all_finite(params)
            w_prev_next = jax.tree_util.tree_map(
                lambda nw, old: jnp.where(params_finite, nw, old) if _is_float_or_complex(nw) else old,
                params,
                state.w_prev,
            )
        else:
            accum_drift = state.accum_w_drift
            w_prev_next = state.w_prev

        if adaptive_kr:
            anchor_norm = jnp.maximum(
                _tree_l2_norm(state.s_anchor, sdtype), _safe_floor(sdtype, 1e-8)
            )
            delta_s = (
                _tree_l2_norm(
                    jax.tree_util.tree_map(
                        lambda a, b: a - b if _is_float_or_complex(a) and _is_float_or_complex(b) else a,
                        updates,
                        state.s_anchor,
                    ),
                    sdtype,
                )
                / anchor_norm
            )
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
            lambda fresh, old: jnp.where(update_r_cache, fresh, old) if _is_float_or_complex(fresh) else old,
            aux_updates,
            state.cached_r,
        )
        r_hat = cached_r_next
        s_finite = _tree_all_finite(updates)
        r_finite = _tree_all_finite(r_hat)
        all_finite = s_finite & (~recompute_aux | aux_finite) & r_finite
        update_anchor = update_r_cache & s_finite
        s_anchor_next = jax.tree_util.tree_map(
            lambda fresh, old: jnp.where(update_anchor, fresh, old) if _is_float_or_complex(fresh) else old,
            updates,
            state.s_anchor,
        )
        accum_drift_next = jnp.where(update_anchor, jnp.asarray(0.0, dtype=sdtype), accum_drift)
        steps_since_aux_next = jnp.where(
            update_r_cache, jnp.asarray(1, dtype=jnp.int32), state.steps_since_aux + 1
        )
        aux_evals_next = state.aux_evals + jnp.where(
            recompute_aux, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        )

        do_alpha_update = is_first | ((state.step % k_alpha) == 0)

        d_arr = jnp.asarray(d, dtype=sdtype)
        one_minus_d = jnp.asarray(1.0, dtype=sdtype) - d_arr

        def _ema_leaf(x: Any, m: Any) -> Any:
            if not _is_float_or_complex(x):
                return m
            if jnp.issubdtype(x.dtype, jnp.complexfloating):
                cdtype = jnp.complex128 if sdtype == jnp.float64 else jnp.complex64
                xc = x.astype(cdtype)
                mc = m.astype(cdtype)
                return jnp.where(is_first, x, (d_arr * mc + one_minus_d * xc).astype(x.dtype))
            xs = x.astype(sdtype)
            ms = m.astype(sdtype)
            return jnp.where(is_first, x, (d_arr * ms + one_minus_d * xs).astype(x.dtype))

        mu_s_next = jax.tree_util.tree_map(_ema_leaf, updates, state.mu_s)
        mu_r_next = jax.tree_util.tree_map(_ema_leaf, r_hat, state.mu_r)
        ds = jax.tree_util.tree_map(
            lambda s, m: s - m if _is_float_or_complex(s) and _is_float_or_complex(m) else s,
            updates,
            state.mu_s,
        )
        dr = jax.tree_util.tree_map(
            lambda r, m: r - m if _is_float_or_complex(r) and _is_float_or_complex(m) else r,
            r_hat,
            state.mu_r,
        )
        f0_s = jnp.asarray(0.0, dtype=sdtype)
        v_s_raw_cand = jnp.where(is_first, f0_s, d_arr * state.v_s_raw + one_minus_d * _tree_dot(ds, ds, dtype=sdtype))
        v_r_raw_cand = jnp.where(is_first, f0_s, d_arr * state.v_r_raw + one_minus_d * _tree_dot(dr, dr, dtype=sdtype))
        c_sr_raw_cand = jnp.where(is_first, f0_s, d_arr * state.c_sr_raw + one_minus_d * _tree_dot(ds, dr, dtype=sdtype))

        ema_step_cand = jnp.where(
            is_first,
            jnp.asarray(0, dtype=jnp.int32),
            state.ema_step + jnp.asarray(1, dtype=jnp.int32),
        )
        debias = jnp.maximum(
            jnp.asarray(1.0, dtype=sdtype) - jnp.power(d_arr, jnp.maximum(ema_step_cand, 1)),
            _safe_floor(sdtype, 1e-12),
        )
        v_s_cand = jnp.where(is_first, f0_s, v_s_raw_cand / debias)
        v_r_cand = jnp.where(is_first, f0_s, v_r_raw_cand / debias)
        c_sr_cand = jnp.where(is_first, f0_s, c_sr_raw_cand / debias)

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

        mu_s_out = jax.tree_util.tree_map(
            lambda nw, old: jnp.where(update_stats, nw, old) if _is_float_or_complex(nw) else old,
            mu_s_next,
            state.mu_s,
        )
        mu_r_out = jax.tree_util.tree_map(
            lambda nw, old: jnp.where(update_stats, nw, old) if _is_float_or_complex(nw) else old,
            mu_r_next,
            state.mu_r,
        )
        v_s_raw_out = jnp.where(update_stats, v_s_raw_cand, state.v_s_raw).astype(sdtype)
        v_r_raw_out = jnp.where(update_stats, v_r_raw_cand, state.v_r_raw).astype(sdtype)
        c_sr_raw_out = jnp.where(update_stats, c_sr_raw_cand, state.c_sr_raw).astype(sdtype)
        v_s_out = jnp.where(update_stats, v_s_cand, state.v_s).astype(sdtype)
        v_r_out = jnp.where(update_stats, v_r_cand, state.v_r).astype(sdtype)
        c_sr_out = jnp.where(update_stats, c_sr_cand, state.c_sr).astype(sdtype)
        ema_step_out = jnp.where(update_stats, ema_step_cand, state.ema_step)

        scale_s = _tree_max_abs(mu_s_out, sdtype)
        scale_r = _tree_max_abs(mu_r_out, sdtype)
        scale_b = jnp.maximum(scale_s, scale_r)
        safe_scale_b = jnp.where(scale_b > 0.0, scale_b, jnp.asarray(1.0, dtype=sdtype))
        bias_scaled = jax.tree_util.tree_map(
            lambda mr, ms: _scale_leaf(mr, safe_scale_b, sdtype) - _scale_leaf(ms, safe_scale_b, sdtype)
            if _is_float_or_complex(mr) and _is_float_or_complex(ms)
            else mr,
            mu_r_out,
            mu_s_out,
        )
        bias_sq_scaled = _tree_dot(bias_scaled, bias_scaled, dtype=sdtype)
        max_scale_sq = jnp.asarray(
            math.sqrt(float(jnp.finfo(sdtype).max)) * 0.5, dtype=sdtype
        )
        scale_b_finite_sq = scale_b <= max_scale_sq
        safe_scale_for_sq = jnp.where(scale_b_finite_sq, scale_b, jnp.asarray(1.0, dtype=sdtype))
        bias_sq_raw = bias_sq_scaled * (safe_scale_for_sq * safe_scale_for_sq)
        bias_ov = ((~scale_b_finite_sq) | (~jnp.isfinite(bias_sq_raw))) & jnp.isfinite(bias_sq_scaled)
        safe_bias_sq_raw = jnp.where(bias_ov, jnp.asarray(0.0, dtype=sdtype), bias_sq_raw)
        safe_scale_ov = jnp.maximum(scale_b, jnp.asarray(1.0, dtype=sdtype))

        def _alpha_mse(c_val: jax.Array) -> jax.Array:
            a_unscaled = _alpha_mse_opt_jax(v_s_out, v_r_out, safe_bias_sq_raw, c_val)
            a_scaled = _alpha_mse_opt_jax(
                (v_s_out / safe_scale_ov) / safe_scale_ov,
                (v_r_out / safe_scale_ov) / safe_scale_ov,
                bias_sq_scaled,
                (c_val / safe_scale_ov) / safe_scale_ov,
            )
            return jnp.where(bias_ov, a_scaled, a_unscaled)

        safe_scale_s = jnp.where(scale_s > 0.0, scale_s, jnp.asarray(1.0, dtype=sdtype))
        safe_scale_r = jnp.where(scale_r > 0.0, scale_r, jnp.asarray(1.0, dtype=sdtype))
        ms_scaled = jax.tree_util.tree_map(lambda x: _scale_leaf(x, safe_scale_s, sdtype), mu_s_out)
        mr_scaled = jax.tree_util.tree_map(lambda x: _scale_leaf(x, safe_scale_r, sdtype), mu_r_out)
        norm_prod = jnp.maximum(
            _tree_l2_norm(ms_scaled, sdtype) * _tree_l2_norm(mr_scaled, sdtype),
            _safe_floor(sdtype, 1e-12),
        )
        cos_raw = _tree_dot(ms_scaled, mr_scaled, dtype=sdtype) / norm_prod
        both_nonzero = (scale_s > 0.0) & (scale_r > 0.0)
        cos_align = jnp.where(
            both_nonzero & jnp.isfinite(cos_raw),
            cos_raw,
            jnp.asarray(0.0, dtype=sdtype),
        )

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
            alpha_cand = _alpha_mse(jnp.asarray(0.0, dtype=sdtype))
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-C":
            a_var = _alpha_var_opt_jax(v_s_out, v_r_out, c_sr_out)
            alpha_cand = jnp.where(cos_align < 0.0, jnp.asarray(1.0, dtype=sdtype), a_var)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-B":
            alpha_cand = _alpha_mse(c_sr_out)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-H":
            a_raw = _alpha_mse(c_sr_out)
            g_arr = jnp.asarray(g, dtype=sdtype)
            one_minus_g = jnp.asarray(1.0, dtype=sdtype) - g_arr
            smoothed = jnp.where(state.has_alpha_hist, g_arr * state.alpha_hist + one_minus_g * a_raw, a_raw)
            alpha_cand = jnp.clip(smoothed, 0.0, 1.0)
            alpha_ok = update_stats & jnp.isfinite(alpha_cand)
            alpha_hist_out = jnp.where(alpha_ok, alpha_cand, state.alpha_hist)
            has_hist_out = state.has_alpha_hist | alpha_ok
            alpha_t = jnp.where(alpha_ok, alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-W":
            a_b = _alpha_mse(c_sr_out)
            ratio = jnp.asarray(0.0, dtype=sdtype) if w_drift_ratio is None else jnp.maximum(jnp.asarray(w_drift_ratio, dtype=sdtype), 0.0)
            alpha_cand = jnp.clip(a_b / (1.0 + weight_scale * ratio), 0.0, 1.0)
            alpha_hist_out = state.alpha_hist
            has_hist_out = state.has_alpha_hist
            alpha_t = jnp.where(update_stats & jnp.isfinite(alpha_cand), alpha_cand.astype(sdtype), state.cached_alpha).astype(sdtype)
        elif mode == "AGSDR-X":
            a_b = _alpha_mse(c_sr_out)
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
            if not _is_float_or_complex(s) or not _is_float_or_complex(r):
                return s
            a_dtype = jnp.finfo(s.dtype).dtype if jnp.issubdtype(s.dtype, jnp.complexfloating) else s.dtype
            a = alpha_t.astype(a_dtype)
            one_minus_a = jnp.asarray(1.0, dtype=a_dtype) - a
            safe_s = jnp.where(a == 0.0, jnp.zeros_like(s), s)
            safe_r = jnp.where(one_minus_a == 0.0, jnp.zeros_like(r), r)
            return (a * safe_s + one_minus_a * safe_r).astype(s.dtype)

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
