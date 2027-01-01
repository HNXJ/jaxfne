"""Optax-compatible SDR, GSDR, and AGSDR GradientTransformation factories.

NAMING COLLISION WARNING: ``_TransformSDRState``/``_TransformGSDRState``/
``_TransformAGSDRState`` defined here are UNRELATED to the similarly-named
``SDRState``/``GSDRState``/``AGSDRState`` classes exported from
``optim/sdr.py``/``gsdr.py``/``agsdr.py`` (the public ``jaxfne.optim.SDRState``
etc.). These classes back the parallel ``sdr_transform``/``gsdr_transform``/
``agsdr_transform`` entry points below, not ``step_sdr_transform``/
``step_gsdr_transform``/``step_agsdr_transform``.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class _TransformSDRState:
    """Stochastic Delta Rule optimizer state.

    Holds best-loss tracking, reset counter, and EMA variance estimates
    for adaptive alpha computation.
    """

    step: int = 0
    best_loss: float = float("inf")
    best_param: Optional[Any] = None
    reset_counter: int = 0
    var_sup_ema: float = 0.0  # EMA of supervised (inner) update variance
    var_unsup_ema: float = 0.0  # EMA of unsupervised (stochastic delta) variance
    ema_decay: float = 0.99


@dataclass(frozen=True)
class _TransformGSDRState:
    """Genetic Stochastic Delta Rule optimizer state.

    Similar to _TransformSDRState, with additional tracking for genetic deselection.
    """

    step: int = 0
    best_loss: float = float("inf")
    best_param: Optional[Any] = None
    reset_counter: int = 0
    deselection_counter: int = 0
    var_sup_ema: float = 0.0
    var_unsup_ema: float = 0.0
    ema_decay: float = 0.99


@dataclass(frozen=True)
class _TransformAGSDRState:
    """Adaptive Genetic Stochastic Delta Rule optimizer state.

    Combines genetic deselection with adaptive alpha for two-phase search.
    """

    step: int = 0
    best_loss: float = float("inf")
    best_param: Optional[Any] = None
    reset_counter: int = 0
    deselection_counter: int = 0
    var_sup_ema: float = 0.0
    var_unsup_ema: float = 0.0
    ema_decay: float = 0.99
    alpha_adaptive: float = 0.7  # Default field value; agsdr_transform.init clamps 0.5 to [alpha_min, alpha_max]


def _is_bool_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    dtype = getattr(value, "dtype", None)
    return dtype is not None and getattr(dtype, "kind", None) == "b"


def _is_disallowed_scalar(value: Any) -> bool:
    if _is_bool_scalar(value) or isinstance(value, (str, bytes, bytearray, complex)):
        return True
    dtype = getattr(value, "dtype", None)
    return dtype is not None and getattr(dtype, "kind", None) not in ("i", "u", "f")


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
        raise ValueError(f"{name} must be a finite float, not bool")
    if _is_disallowed_scalar(value):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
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
    if isinstance(value, (float, complex, str, bytes, bytearray)):
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", None) not in ("i", "u"):
        raise ValueError(f"{name} must be a positive int, got dtype {dtype}")
    if hasattr(value, "ndim") and value.ndim != 0:
        raise ValueError(f"{name} must be a scalar positive int, got shape {tuple(value.shape)}")
    if not isinstance(value, numbers.Integral) and dtype is None:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive int, got {value!r}") from exc
    if iv < 1 or iv != value:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return iv


def _check_unused_default(fn_name: str, name: str, value: Any, default: int | float) -> None:
    if _is_bool_scalar(value) or _is_disallowed_scalar(value):
        raise ValueError(
            f"{fn_name}: {name}={value!r} is not consumed by this transform; "
            f"only the default {default!r} is accepted"
        )
    if hasattr(value, "ndim") and value.ndim != 0:
        raise ValueError(
            f"{fn_name}: {name}={value!r} is not consumed by this transform; "
            f"only the default {default!r} is accepted"
        )
    if isinstance(default, int) and (
        isinstance(value, float)
        or (hasattr(value, "dtype") and getattr(value.dtype, "kind", None) == "f")
    ):
        raise ValueError(
            f"{fn_name}: {name}={value!r} is not consumed by this transform; "
            f"only the default {default!r} is accepted"
        )
    if value != default:
        raise ValueError(
            f"{fn_name}: {name}={value!r} is not consumed by this transform; "
            f"only the default {default!r} is accepted"
        )


def _coerce_loss(loss: Any) -> float:
    if isinstance(loss, jax.core.Tracer):
        raise TypeError(
            "loss must be a concrete real scalar; traced JAX values are not supported "
            "by eager transform state updates"
        )
    if _is_disallowed_scalar(loss):
        raise ValueError(f"loss must be a real scalar or None, got {loss!r}")
    if hasattr(loss, "ndim") and loss.ndim != 0:
        raise ValueError(f"loss must be a real scalar or None, got shape {tuple(loss.shape)}")
    try:
        return float(loss)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"loss must be a real scalar or None, got {loss!r}") from exc


def _safe_scale_leaf(scale: float, x: Any) -> Any:
    """Scale an array leaf by a finite Python float, avoiding 0 * inf -> NaN on dtype overflow."""
    if not hasattr(x, "dtype"):
        return x
    if scale == 0.0:
        return jnp.zeros_like(x)
    if not jnp.issubdtype(x.dtype, jnp.floating):
        return jnp.asarray(scale, dtype=x.dtype) * x
    calc_dtype = jnp.promote_types(x.dtype, jnp.float32)
    scale_calc = jnp.asarray(scale, dtype=calc_dtype)
    x_calc = jnp.asarray(x, dtype=calc_dtype)
    if bool(jnp.isfinite(scale_calc)):
        prod = (scale_calc * x_calc).astype(x.dtype)
    else:
        scale_safe = jnp.where(x_calc == 0, jnp.zeros_like(scale_calc), scale_calc)
        prod = jnp.where(x_calc == 0, jnp.zeros_like(x_calc), scale_safe * x_calc).astype(x.dtype)
    return jnp.where(x == 0, jnp.zeros_like(x), prod)


def _combine_leaf_add(u: Any, d: Any) -> Any:
    if hasattr(u, "dtype") and jnp.issubdtype(u.dtype, jnp.floating):
        return u + d
    return u


def _reset_delta_leaf(p_use: Any, p: Any) -> Any:
    """Compute reset update delta without subtracting non-numeric leaves or doubling scalars."""
    dtype = getattr(p, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", None) in ("f", "i", "u", "c"):
        return p_use - p
    if isinstance(p, (int, float, complex)) and not isinstance(p, bool):
        return p_use - p
    return p


def _update_ema_pair(
    ema_decay: float,
    var_sup_ema: float,
    var_unsup_ema: float,
    var_sup: Any,
    var_unsup: Any,
) -> tuple[float, float, bool]:
    """Update variance EMAs only when both inputs and candidates are finite."""
    if isinstance(var_sup, jax.core.Tracer) or isinstance(var_unsup, jax.core.Tracer):
        raise TypeError(
            "transform variance EMA update requires concrete values; "
            "traced JAX arrays are not supported by eager optimizer state"
        )
    if not bool(jnp.isfinite(var_sup) & jnp.isfinite(var_unsup)):
        return var_sup_ema, var_unsup_ema, False
    cand_sup = ema_decay * var_sup_ema + (1.0 - ema_decay) * float(var_sup)
    cand_unsup = ema_decay * var_unsup_ema + (1.0 - ema_decay) * float(var_unsup)
    if math.isfinite(cand_sup) and math.isfinite(cand_unsup):
        return cand_sup, cand_unsup, True
    return var_sup_ema, var_unsup_ema, False


def _safe_mean_abs_tree(tree: Any) -> jax.Array:
    vals = [
        jnp.mean(jnp.abs(x))
        for x in jax.tree_util.tree_leaves(tree)
        if hasattr(x, "dtype") and hasattr(x, "shape") and jnp.issubdtype(x.dtype, jnp.floating) and x.size > 0
    ]
    if not vals:
        return jnp.asarray(0.0, dtype=jnp.float32)
    return jnp.mean(jnp.asarray(vals))


def _leafwise_normal(key: Any, tree: Any) -> Any:
    """Standard-normal draws shaped like each array leaf of ``tree``, one split key per leaf.

    Non-array leaves pass through. Independent keys keep equal-shape leaves from drawing identical
    noise (ISSUE_LOG P-059). A single-leaf tree draws from ``key`` itself, so single-array callers
    (the GSDR 2026 fit passes one parameter vector) replay their pre-fix draws bit for bit (tested in
    float32).
    """
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    keys = [key] if len(leaves) == 1 else jax.random.split(key, max(len(leaves), 1))
    drawn = [
        jax.random.normal(k, leaf.shape, dtype=leaf.dtype)
        if (hasattr(leaf, "shape") and hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating))
        else leaf
        for k, leaf in zip(keys, leaves)
    ]
    return jax.tree_util.tree_unflatten(treedef, drawn)


def sdr_transform(
    inner_optimizer: Optional[Any] = None,
    stochastic_scale: float = 0.1,
    checkpoint_n_steps: int = 50,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> Any:
    """Return an Optax-compatible GradientTransformation for Stochastic Delta Rule.

    This transform combines a standard gradient-based inner optimizer (default: Adam)
    with a stochastic delta term. The state is PyTree-compatible (no global RNG).
    Explicit PRNG keys must be passed to init and update.

    Parameters
    ----------
    inner_optimizer : Optional[Any]
        Optional inner gradient optimizer (e.g., optax.adam). If None, defaults to
        optax.adam(learning_rate=1e-3).
    stochastic_scale : float
        Scale of the stochastic perturbation term.
    checkpoint_n_steps : int
        Reset to best_param if no improvement for this many steps.
    alpha_min, alpha_max : float
        Bounds for adaptive alpha (variance ratio weighting).

    Returns
    -------
    optax.GradientTransformation-compatible object
        init(params) -> _TransformSDRState
        update(updates, state, params=None, key=None) -> (updates, new_state)

    Notes
    -----
    ``params`` must be treated as immutable (standard JAX PyTree contract);
    ``best_param`` retains a reference without deep-copying array buffers.
    """
    from .core import require_optax

    for name, value, default in (("alpha_min", alpha_min, 0.0), ("alpha_max", alpha_max, 1.0)):
        _check_unused_default("sdr_transform", name, value, default)
    stochastic_scale = _validate_finite_float("stochastic_scale", stochastic_scale, min_value=0.0)
    checkpoint_n_steps = _validate_pos_int("checkpoint_n_steps", checkpoint_n_steps)
    optax = require_optax()

    if inner_optimizer is None:
        inner_optimizer = optax.adam(learning_rate=1e-3)

    def init(params: Any) -> tuple[_TransformSDRState, Any]:
        """Initialize SDR state and inner optimizer state."""
        inner_state = inner_optimizer.init(params)
        sdr_state = _TransformSDRState(
            step=0,
            best_loss=float("inf"),
            best_param=params,
            reset_counter=0,
            var_sup_ema=0.0,
            var_unsup_ema=0.0,
            ema_decay=0.99,
        )
        return sdr_state, inner_state

    def update(
        updates: Any,
        state: tuple[_TransformSDRState, Any],
        params: Optional[Any] = None,
        key: Optional[Any] = None,
        loss: Optional[float] = None,
    ) -> tuple[Any, tuple[_TransformSDRState, Any]]:
        """Apply SDR update step.

        Requires explicit PRNG key for stochastic delta term.
        If loss is provided, updates best-loss tracking and EMA variance.
        """
        if key is None:
            raise ValueError("SDR transform requires explicit PRNG key (key=jax.random.PRNGKey(...))")

        sdr_state, inner_state = state

        inner_updates, inner_state = inner_optimizer.update(updates, inner_state, params)

        # Add stochastic delta term using the explicit PRNG key
        key_delta = jax.random.fold_in(key, sdr_state.step)
        stochastic_delta = jax.tree_util.tree_map(
            lambda r: _safe_scale_leaf(stochastic_scale, r)
            if (hasattr(r, "shape") and hasattr(r, "dtype") and jnp.issubdtype(r.dtype, jnp.floating))
            else r,
            _leafwise_normal(key_delta, inner_updates),
        )
        combined_updates = jax.tree_util.tree_map(
            _combine_leaf_add,
            inner_updates,
            stochastic_delta,
        )

        # Update best-loss tracking and EMA variance if loss provided
        # The step counter keys the noise (fold_in above), so it advances on every update.
        new_sdr_state = replace(sdr_state, step=sdr_state.step + 1)
        if loss is not None and params is not None:
            loss_f = _coerce_loss(loss)
            loss_finite = math.isfinite(loss_f)
            is_improvement = loss_finite and (loss_f < sdr_state.best_loss)
            new_best_loss = min(sdr_state.best_loss, loss_f) if loss_finite else sdr_state.best_loss
            new_best_param = params if is_improvement else sdr_state.best_param

            # Estimate variances for adaptive alpha
            new_reset_counter = 0 if is_improvement else sdr_state.reset_counter + 1
            should_checkpoint = new_reset_counter >= checkpoint_n_steps
            params_to_use = new_best_param if should_checkpoint else params

            if should_checkpoint:
                # Convert the checkpoint target into an update delta -- update()
                # returns *updates* (added to params by the caller), not params
                # directly, so reverting to best_param requires the delta that
                # gets us there, not best_param itself.
                combined_updates = jax.tree_util.tree_map(
                    _reset_delta_leaf,
                    params_to_use,
                    params,
                )
                new_reset_counter = 0

            # Simple EMA update of variance estimates (skip non-finite updates).
            var_sup = _safe_mean_abs_tree(inner_updates)
            var_unsup = _safe_mean_abs_tree(stochastic_delta)
            new_var_sup_ema, new_var_unsup_ema, _ = _update_ema_pair(
                sdr_state.ema_decay,
                sdr_state.var_sup_ema,
                sdr_state.var_unsup_ema,
                var_sup,
                var_unsup,
            )

            new_sdr_state = _TransformSDRState(
                step=sdr_state.step + 1,
                best_loss=float(new_best_loss),
                best_param=new_best_param,
                reset_counter=int(new_reset_counter),
                var_sup_ema=float(new_var_sup_ema),
                var_unsup_ema=float(new_var_unsup_ema),
                ema_decay=sdr_state.ema_decay,
            )

        return combined_updates, (new_sdr_state, inner_state)

    # Return a simple object with init/update methods
    @dataclass(frozen=True)
    class GradientTransformation:
        """Documented public class `GradientTransformation`."""
        init: Callable[[Any], Any]
        update: Callable[[Any, Any], Any]

    return GradientTransformation(init=init, update=update)


def gsdr_transform(
    inner_optimizer: Optional[Any] = None,
    stochastic_scale: float = 0.1,
    checkpoint_n_steps: int = 50,
    deselection_threshold: int = 10,
) -> Any:
    """Return an Optax-compatible GradientTransformation for Genetic SDR.

    Extends SDR with genetic deselection: resets to best_param after
    deselection_threshold steps without improvement.

    Parameters
    ----------
    inner_optimizer : Optional[Any]
        Inner gradient optimizer (default: optax.adam).
    stochastic_scale : float
        Scale of stochastic perturbation.
    checkpoint_n_steps : int
        Checkpoint interval.
    deselection_threshold : int
        Steps without improvement before genetic reset.

    Returns
    -------
    optax.GradientTransformation-compatible object

    Notes
    -----
    ``params`` must be treated as immutable (standard JAX PyTree contract);
    ``best_param`` retains a reference without deep-copying array buffers.
    """
    from .core import require_optax

    _check_unused_default("gsdr_transform", "checkpoint_n_steps", checkpoint_n_steps, 50)
    stochastic_scale = _validate_finite_float("stochastic_scale", stochastic_scale, min_value=0.0)
    deselection_threshold = _validate_pos_int("deselection_threshold", deselection_threshold)
    optax = require_optax()

    if inner_optimizer is None:
        inner_optimizer = optax.adam(learning_rate=1e-3)

    def init(params: Any) -> tuple[_TransformGSDRState, Any]:
        """Documented public function `init`."""
        inner_state = inner_optimizer.init(params)
        gsdr_state = _TransformGSDRState(
            step=0,
            best_loss=float("inf"),
            best_param=params,
            reset_counter=0,
            deselection_counter=0,
            var_sup_ema=0.0,
            var_unsup_ema=0.0,
            ema_decay=0.99,
        )
        return gsdr_state, inner_state

    def update(
        updates: Any,
        state: tuple[_TransformGSDRState, Any],
        params: Optional[Any] = None,
        key: Optional[Any] = None,
        loss: Optional[float] = None,
    ) -> tuple[Any, tuple[_TransformGSDRState, Any]]:
        """Documented public function `update`."""
        if key is None:
            raise ValueError("GSDR transform requires explicit PRNG key")

        gsdr_state, inner_state = state

        inner_updates, inner_state = inner_optimizer.update(updates, inner_state, params)

        key_delta = jax.random.fold_in(key, gsdr_state.step)
        stochastic_delta = jax.tree_util.tree_map(
            lambda r: _safe_scale_leaf(stochastic_scale, r)
            if (hasattr(r, "shape") and hasattr(r, "dtype") and jnp.issubdtype(r.dtype, jnp.floating))
            else r,
            _leafwise_normal(key_delta, inner_updates),
        )
        combined_updates = jax.tree_util.tree_map(
            _combine_leaf_add,
            inner_updates,
            stochastic_delta,
        )

        new_gsdr_state = replace(gsdr_state, step=gsdr_state.step + 1)
        if loss is not None and params is not None:
            loss_f = _coerce_loss(loss)
            loss_finite = math.isfinite(loss_f)
            is_improvement = loss_finite and (loss_f < gsdr_state.best_loss)
            new_best_loss = min(gsdr_state.best_loss, loss_f) if loss_finite else gsdr_state.best_loss
            new_best_param = params if is_improvement else gsdr_state.best_param

            new_desel_counter = 0 if is_improvement else gsdr_state.deselection_counter + 1
            should_reset = new_desel_counter >= deselection_threshold
            params_to_use = new_best_param if should_reset else params

            if should_reset:
                # Same gap as sdr_transform: update() returns a delta, not raw
                # params, so the genetic reset must be expressed as the delta
                # that carries params back to params_to_use (best_param).
                combined_updates = jax.tree_util.tree_map(
                    _reset_delta_leaf,
                    params_to_use,
                    params,
                )
                new_desel_counter = 0

            var_sup = _safe_mean_abs_tree(inner_updates)
            var_unsup = _safe_mean_abs_tree(stochastic_delta)
            new_var_sup_ema, new_var_unsup_ema, _ = _update_ema_pair(
                gsdr_state.ema_decay,
                gsdr_state.var_sup_ema,
                gsdr_state.var_unsup_ema,
                var_sup,
                var_unsup,
            )

            new_gsdr_state = _TransformGSDRState(
                step=gsdr_state.step + 1,
                best_loss=float(new_best_loss),
                best_param=new_best_param,
                reset_counter=gsdr_state.reset_counter + (1 if should_reset else 0),
                deselection_counter=int(new_desel_counter),
                var_sup_ema=float(new_var_sup_ema),
                var_unsup_ema=float(new_var_unsup_ema),
                ema_decay=gsdr_state.ema_decay,
            )

        return combined_updates, (new_gsdr_state, inner_state)

    @dataclass(frozen=True)
    class GradientTransformation:
        """Documented public class `GradientTransformation`."""
        init: Callable[[Any], Any]
        update: Callable[[Any, Any], Any]

    return GradientTransformation(init=init, update=update)


def agsdr_transform(
    inner_optimizer: Optional[Any] = None,
    stochastic_scale: float = 0.1,
    global_scale: float = 1.0,
    checkpoint_n_steps: int = 50,
    deselection_threshold: int = 10,
    epsilon: float = 1e-6,
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
) -> Any:
    """Return an Optax-compatible GradientTransformation for the AGSDR transform variant.

    EXPERIMENTAL: this is NOT the canonical AGSDR algorithm. It is an
    Optax-integrated GradientTransformation (adaptive variance-ratio mixing of
    a supervised inner update ``D_t`` and a stochastic base representation
    ``R_t``) that is NOT on ``Model.tune(optimizer="AGSDR", ...)``'s call path
    (``_resolve_optimizer`` has no branch for a raw GradientTransformation) and
    is exercised only by tests. The canonical AGSDR engine is
    ``_run_agsdr_optimization_loop`` / ``propose_blackbox_candidates``.

    Mathematically implements:
    U_{t+1} = U_t + λ * [ α_t * (σ * R_t) + (1 - α_t) * D_t ]
    where α_t = (Var(σ * R_t) + ε) / (Var(σ * R_t) + Var(D_t) + 2ε)
    and ``alpha_adaptive`` initializes to ``clamp(0.5, alpha_min, alpha_max)``.

    Parameters
    ----------
    inner_optimizer : Optional[Any]
        Inner gradient optimizer (default: optax.adam).
    stochastic_scale : float
        Scale σ of stochastic perturbation.
    global_scale : float
        Global scale λ applied to combined updates.
    checkpoint_n_steps : int
        Checkpoint interval.
    deselection_threshold : int
        Steps without improvement before genetic reset.
    epsilon : float
        Numerical stability term ε.
    alpha_min, alpha_max : float
        Bounds for adaptive alpha.

    Returns
    -------
    optax.GradientTransformation-compatible object

    Notes
    -----
    ``params`` must be treated as immutable (standard JAX PyTree contract);
    ``best_param`` retains a reference without deep-copying array buffers.
    """
    from .core import require_optax

    _check_unused_default("agsdr_transform", "checkpoint_n_steps", checkpoint_n_steps, 50)
    stochastic_scale = _validate_finite_float("stochastic_scale", stochastic_scale, min_value=0.0)
    global_scale = _validate_finite_float("global_scale", global_scale)
    deselection_threshold = _validate_pos_int("deselection_threshold", deselection_threshold)
    epsilon = _validate_finite_float("epsilon", epsilon, min_value=0.0, min_exclusive=True)
    alpha_min = _validate_finite_float("alpha_min", alpha_min, min_value=0.0, max_value=1.0)
    alpha_max = _validate_finite_float("alpha_max", alpha_max, min_value=0.0, max_value=1.0)
    if alpha_min > alpha_max:
        raise ValueError(f"alpha_min ({alpha_min}) must be <= alpha_max ({alpha_max})")
    optax = require_optax()

    if inner_optimizer is None:
        inner_optimizer = optax.adam(learning_rate=1e-3)

    def init(params: Any) -> tuple[_TransformAGSDRState, Any]:
        """Documented public function `init`."""
        inner_state = inner_optimizer.init(params)
        agsdr_state = _TransformAGSDRState(
            step=0,
            best_loss=float("inf"),
            best_param=params,
            reset_counter=0,
            deselection_counter=0,
            var_sup_ema=0.0,
            var_unsup_ema=0.0,
            ema_decay=0.99,
            alpha_adaptive=float(min(max(0.5, alpha_min), alpha_max)),
        )
        return agsdr_state, inner_state

    def _calc_tree_variance(tree: Any) -> jax.Array:
        """Compute true L2 variance of a PyTree."""
        leaves = [
            jnp.ravel(leaf)
            for leaf in jax.tree_util.tree_leaves(tree)
            if hasattr(leaf, "shape") and hasattr(leaf, "dtype") and leaf.size > 0
        ]
        if not leaves:
            return jnp.asarray(0.0, dtype=jnp.float32)
        flat_concat = jnp.concatenate(leaves)
        if flat_concat.size == 0:
            return jnp.asarray(0.0, dtype=jnp.float32)
        return jnp.var(flat_concat)

    def update(
        updates: Any,
        state: tuple[_TransformAGSDRState, Any],
        params: Optional[Any] = None,
        key: Optional[Any] = None,
        loss: Optional[float] = None,
    ) -> tuple[Any, tuple[_TransformAGSDRState, Any]]:
        """Documented public function `update`."""
        if key is None:
            raise ValueError("AGSDR transform requires explicit PRNG key")

        agsdr_state, inner_state = state

        # 1. Compute D_t (Supervised Update Vector from Inner Optimizer)
        inner_updates, inner_state = inner_optimizer.update(updates, inner_state, params)

        # 2. Compute R_t (Stochastic Base Representation Vector)
        key_delta = jax.random.fold_in(key, agsdr_state.step)
        base_representation = _leafwise_normal(key_delta, inner_updates)

        # 3. Calculate True Mathematical Variances
        var_d = _calc_tree_variance(inner_updates)
        var_base = _calc_tree_variance(base_representation)
        scale_sq = stochastic_scale * stochastic_scale
        if stochastic_scale == 0.0:
            var_r = jnp.zeros_like(var_base)
        elif math.isfinite(scale_sq):
            var_r = jnp.where(
                var_base == 0.0,
                jnp.zeros_like(var_base),
                var_base * jnp.asarray(scale_sq, dtype=var_base.dtype),
            )
        else:
            var_r = jnp.where(
                var_base == 0.0,
                jnp.zeros_like(var_base),
                jnp.asarray(jnp.inf, dtype=var_base.dtype),
            )

        # 4. Synthesize Combined Updates via Damped Convex Combination
        # U_{t+1} = U_t + λ * [ α_t * (σ * R_t) + (1 - α_t) * D_t ]
        alpha = agsdr_state.alpha_adaptive

        def _combine_leaf(d: Any, r: Any) -> Any:
            if not (hasattr(d, "dtype") and jnp.issubdtype(d.dtype, jnp.floating)):
                return d
            alpha_r = jnp.asarray(alpha, dtype=r.dtype)
            alpha_d = jnp.asarray(alpha, dtype=d.dtype)
            one_minus_alpha = jnp.asarray(1.0, dtype=d.dtype) - alpha_d
            r_scaled = _safe_scale_leaf(stochastic_scale, r)
            r_safe = jnp.where(alpha_r == 0.0, jnp.zeros_like(r_scaled), r_scaled)
            r_term = jnp.where(alpha_r == 0.0, jnp.zeros_like(r), alpha_r * r_safe)
            d_safe = jnp.where(one_minus_alpha == 0.0, jnp.zeros_like(d), d)
            d_term = jnp.where(one_minus_alpha == 0.0, jnp.zeros_like(d), one_minus_alpha * d_safe)
            total = r_term + d_term
            return _safe_scale_leaf(global_scale, total)

        combined_updates = jax.tree_util.tree_map(
            _combine_leaf, inner_updates, base_representation
        )

        new_agsdr_state = replace(agsdr_state, step=agsdr_state.step + 1)
        if loss is not None and params is not None:
            loss_f = _coerce_loss(loss)
            loss_finite = math.isfinite(loss_f)
            is_improvement = loss_finite and (loss_f < agsdr_state.best_loss)
            new_best_loss = min(agsdr_state.best_loss, loss_f) if loss_finite else agsdr_state.best_loss
            new_best_param = params if is_improvement else agsdr_state.best_param

            new_desel_counter = 0 if is_improvement else agsdr_state.deselection_counter + 1
            should_reset = new_desel_counter >= deselection_threshold
            params_to_use = new_best_param if should_reset else params

            if should_reset:
                # Same gap already fixed in sdr_transform/gsdr_transform: update()
                # returns a delta, not raw params, so the genetic reset must be
                # expressed as the delta that carries params back to
                # params_to_use (best_param).
                combined_updates = jax.tree_util.tree_map(
                    _reset_delta_leaf,
                    params_to_use,
                    params,
                )
                new_desel_counter = 0

            # Apply Exponential Moving Average (EMA) to tracked variances only when finite.
            new_var_sup_ema, new_var_unsup_ema, updated_ema = _update_ema_pair(
                agsdr_state.ema_decay,
                agsdr_state.var_sup_ema,
                agsdr_state.var_unsup_ema,
                var_d,
                var_r,
            )
            if updated_ema:
                # Mathematical Formula: α_t = (Var(σ * R_t) + ε) / (Var(σ * R_t) + Var(D_t) + 2ε)
                var_total_stable = new_var_unsup_ema + new_var_sup_ema + 2.0 * epsilon
                alpha_cand = (new_var_unsup_ema + epsilon) / var_total_stable
                new_alpha = (
                    float(min(max(alpha_cand, alpha_min), alpha_max))
                    if math.isfinite(alpha_cand)
                    else agsdr_state.alpha_adaptive
                )
            else:
                new_alpha = agsdr_state.alpha_adaptive

            new_agsdr_state = _TransformAGSDRState(
                step=agsdr_state.step + 1,
                best_loss=float(new_best_loss),
                best_param=new_best_param,
                reset_counter=agsdr_state.reset_counter + (1 if should_reset else 0),
                deselection_counter=int(new_desel_counter),
                var_sup_ema=float(new_var_sup_ema),
                var_unsup_ema=float(new_var_unsup_ema),
                ema_decay=agsdr_state.ema_decay,
                alpha_adaptive=new_alpha,
            )

        return combined_updates, (new_agsdr_state, inner_state)

    @dataclass(frozen=True)
    class GradientTransformation:
        """Documented public class `GradientTransformation`."""
        init: Callable[[Any], Any]
        update: Callable[[Any, Any], Any]

    return GradientTransformation(init=init, update=update)
