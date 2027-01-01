"""Optimizer specifications and execution helpers for :mod:`jaxfne`.

The public tutorial grammar constructs optimizer specs, for example
``jtfne.agsdr(parameters=...)``, and passes them into ``Model.tune``. This
module owns the implementation details: candidate proposal, AGSDR bookkeeping,
optional Optax guards, and small JAX-native helper functions used by black-box
or differentiable paths.

Optimizer grammar:
  optimizer_class: differentiable | blackbox | hybrid | multiparameter_blackbox
  optimizer:       GSDR | AGSDR | random_search | optax_adam | optax_sgd
  differentiability_status: differentiable | declared_surrogate |
                            non_differentiable | not_checked
  surrogate_status: none | declared | required_but_missing | not_applicable
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp

from .._runtime_config import _serialize_bound

_BLACKBOX_OPTIMIZERS: frozenset[str] = frozenset({"GSDR", "AGSDR", "random_search"})
_DIFFERENTIABLE_OPTIMIZERS: frozenset[str] = frozenset({"optax_adam", "optax_adamw", "optax_sgd", "optax_custom", "GSGD"})
_ALL_KNOWN_OPTIMIZERS: frozenset[str] = _BLACKBOX_OPTIMIZERS | _DIFFERENTIABLE_OPTIMIZERS

_VALID_DIFFERENTIABILITY: frozenset[str] = frozenset({
    "differentiable", "declared_surrogate", "non_differentiable", "not_checked",
})
_VALID_SURROGATE: frozenset[str] = frozenset({
    "none", "declared", "required_but_missing", "not_applicable",
})
_VALID_OPTIMIZER_CLASS: frozenset[str] = frozenset({"differentiable", "blackbox", "hybrid"})

# A failing optimizer candidate (divergence, a refused configuration, a JAX runtime error such
# as XlaRuntimeError) is counted and scored inf; any other exception is a bug and propagates.
_CANDIDATE_FAILURES: tuple[type[BaseException], ...] = (ArithmeticError, ValueError, RuntimeError)


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, bool) or (
        hasattr(value, "dtype") and str(value.dtype) == "bool"
    )


def _validate_finite_float(name: str, value: Any) -> float:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a finite real number, not bool; got {value!r}")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number; got {value!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return fv


def _validate_pos_int(name: str, value: Any) -> int:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be a positive int, not bool; got {value!r}")
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive int; got {value!r}") from exc
    if iv < 1 or iv != value:
        raise ValueError(f"{name} must be a positive int; got {value!r}")
    return iv


@jax.jit
def _quadratic_target_loss(
    achieved: jax.Array,
    target: jax.Array,
    weights: jax.Array,
) -> jax.Array:
    """JAX-native weighted squared-relative-error loss.

    This helper is intentionally small so it can be inspected with
    ``jax.make_jaxpr`` and differentiated by tests or downstream optimizers.
    The AGSDR black-box path does not rely on the gradient, but exposing this
    pure function keeps objective arithmetic compatible with ``jax.grad``.
    """
    # Infer dtype from inputs; default to float32 if inputs are Python scalars
    dtype = jnp.result_type(achieved, target, weights)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float32
    achieved = jnp.asarray(achieved, dtype=dtype)
    target = jnp.asarray(target, dtype=dtype)
    weights = jnp.asarray(weights, dtype=dtype)
    denom = jnp.maximum(jnp.abs(target), jnp.asarray(1e-6, dtype=dtype))
    rel = (achieved - target) / denom
    return jnp.sum(weights * rel * rel)


quadratic_target_loss_grad = jax.jit(jax.grad(_quadratic_target_loss, argnums=0))


@jax.jit
def _agsdr_candidates_from_noise(
    center: jax.Array,
    lows: jax.Array,
    highs: jax.Array,
    exploration: float,
    noise: jax.Array,
) -> jax.Array:
    """Return a vectorized AGSDR candidate population from standard-normal noise.

    ``evaluate_fn`` remains a Python black-box callback, but candidate proposal is
    JAX-native: one ``jit``-compiled function and one ``vmap`` over population
    rows.  Shapes are fixed by ``noise`` and parameter arrays.
    """
    # Infer dtype from inputs; default to float32 if inputs are Python scalars
    dtype = jnp.result_type(center, lows, highs, noise)
    if not jnp.issubdtype(dtype, jnp.floating):
        dtype = jnp.float32
    center = jnp.asarray(center, dtype=dtype)
    lows = jnp.asarray(lows, dtype=dtype)
    highs = jnp.asarray(highs, dtype=dtype)
    exploration_val = jnp.asarray(exploration, dtype=dtype)
    raw_span = highs - lows
    span = jnp.maximum(raw_span, jnp.asarray(0.0, dtype=dtype))
    finite_proposals = center[None, :] + exploration_val * span[None, :] * noise.astype(dtype)
    # Fall back to half_span when highs - lows overflows opposite-sign extremes (avoids inf * 0 -> NaN).
    half_span = jnp.maximum(0.5 * highs - 0.5 * lows, jnp.asarray(0.0, dtype=dtype))
    half_step = (exploration_val * noise.astype(dtype)) * half_span[None, :]
    overflow = ~jnp.isfinite(raw_span) & jnp.isfinite(lows) & jnp.isfinite(highs)
    proposals = jnp.where(
        overflow[None, :],
        (center[None, :] + half_step) + half_step,
        finite_proposals,
    )

    candidates = jnp.clip(proposals, lows[None, :], highs[None, :])
    # Fuse center boundary comparison: Candidate 0 remains locked exactly to the clipped center array
    return candidates.at[0].set(jnp.clip(center, lows, highs))


@dataclass(frozen=True)
class OptimizerSpec:
    """Declarative optimizer specification with differentiability metadata.

    All fields are plain JSON-safe scalars so the spec can be serialized
    directly into a manifest without any callable objects.
    """

    optimizer: str
    optimizer_class: str
    differentiability_status: str
    surrogate_status: str
    # GSDR / AGSDR tuning knobs (unused in P3 but documented for P4+).
    alpha: float = 0.7
    exploration: float = 0.05
    deselect_factor: float = 2.0
    # Optax knobs (unused in P3 but documented for P4+).
    learning_rate: Optional[float] = None
    # Free-form metadata (JSON-safe values only).
    metadata: dict[str, Any] = field(default_factory=dict)
    # Optional live Optax GradientTransformation (not serialized into to_dict()).
    optax_transform: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Documented public function `to_dict`."""
        return {
            "optimizer": self.optimizer,
            "optimizer_class": self.optimizer_class,
            "differentiability_status": self.differentiability_status,
            "surrogate_status": self.surrogate_status,
            "alpha": self.alpha,
            "exploration": self.exploration,
            "deselect_factor": self.deselect_factor,
            "learning_rate": self.learning_rate,
            "metadata": self.metadata,
        }

    def is_blackbox(self) -> bool:
        """Documented public function `is_blackbox`."""
        return self.optimizer in _BLACKBOX_OPTIMIZERS

    def is_differentiable_path(self) -> bool:
        """Documented public function `is_differentiable_path`."""
        return self.optimizer in _DIFFERENTIABLE_OPTIMIZERS

    def gradient_path_safe(self) -> bool:
        """Return True only if the spec explicitly declares gradient validity."""
        return self.differentiability_status in {"differentiable", "declared_surrogate"}

    def status(self) -> dict[str, Any]:
        """Documented public function `status`."""
        return {
            "optimizer_class": self.optimizer_class,
            "optimizer": self.optimizer,
            "differentiability_status": self.differentiability_status,
            "surrogate_status": self.surrogate_status,
            "status": "optimizer_spec",
            "alpha": self.alpha,
            "exploration": self.exploration,
            "deselect_factor": self.deselect_factor,
            "learning_rate": self.learning_rate,
        }


def gsdr(
    alpha: float = 0.7,
    exploration: float = 0.05,
    deselect_factor: float = 2.0,
    metadata: Optional[dict[str, Any]] = None,
) -> OptimizerSpec:
    """Return an OptimizerSpec for the GSDR (Genetic Stochastic Delta Rule) optimizer."""
    return OptimizerSpec(
        optimizer="GSDR",
        optimizer_class="blackbox",
        differentiability_status="non_differentiable",
        surrogate_status="not_applicable",
        alpha=alpha,
        exploration=exploration,
        deselect_factor=deselect_factor,
        metadata=dict(metadata) if metadata else {},
    )


@dataclass(frozen=True)
class AGSDROptimizerSpec:
    """Multi-parameter AGSDR optimizer specification with execution parameters.

    This spec defines both the AGSDR algorithm parameters (alpha, exploration)
    and the execution context (parameters, generations, population_size, seed).
    When passed to Model.tune(), it triggers multi-parameter optimization.

    CANONICAL ``alpha`` semantic: ``alpha`` is the delta-rule step size in
    the center update ``theta_c <- clip(theta_c + alpha * (theta*_g - theta_c))``.
    It is NOT an exploration-phase fraction; the legacy scalar path that
    reinterprets ``alpha`` as a phase-1 fraction is classified COMPATIBILITY.
    """

    parameters: dict  # {"param_name": (lower, upper) or MatrixParameterSpec, ...}
    generations: int = 8
    population_size: int = 6
    alpha: float = 0.65
    exploration: float = 0.18
    deselect_factor: float = 2.0
    seed: int = 0
    # Two-level optimization extensions (Suite No. 4)
    inner_optimizer: Any = None
    inner_steps: int = 0
    inner_objective: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-safe dictionary.

        Optax objects in inner_optimizer are replaced with metadata strings
        so the result is always JSON-safe.
        """
        # Serialize parameters: MatrixParameterSpec -> metadata dict, tuples -> lists
        params_serial: dict[str, Any] = {}
        for k, v in self.parameters.items():
            try:
                # Check if it is a MatrixParameterSpec-like object
                if hasattr(v, "mask") and hasattr(v, "bounds"):
                    params_serial[k] = {
                        "type": "MatrixParameterSpec",
                        "mask": str(v.mask),
                        "bounds": _serialize_bound(v.bounds),
                        "init": str(v.init),
                        "trainable": bool(v.trainable),
                    }
                else:
                    params_serial[k] = _serialize_bound(v)
            except (AttributeError, IndexError, TypeError, ValueError):
                params_serial[k] = str(v)

        # Serialize inner_optimizer: only store metadata, never the Optax object
        inner_opt_meta: Any = None
        if self.inner_optimizer is not None:
            inner_opt_meta = "optax_optimizer_object_not_serialized"

        return {
            "optimizer": "AGSDR",
            "optimizer_class": "multiparameter_blackbox",
            "parameters": params_serial,
            "generations": int(self.generations),
            "population_size": int(self.population_size),
            "alpha": float(self.alpha),
            "exploration": float(self.exploration),
            "deselect_factor": float(self.deselect_factor),
            "seed": int(self.seed),
            "inner_optimizer": inner_opt_meta,
            "inner_steps": int(self.inner_steps),
            "inner_objective": self.inner_objective,
        }


def agsdr(
    alpha: Optional[float] = None,
    exploration: Optional[float] = None,
    deselect_factor: float = 2.0,
    metadata: Optional[dict[str, Any]] = None,
    # Multi-parameter path
    parameters: Optional[dict] = None,
    generations: Optional[int] = None,
    population_size: Optional[int] = None,
    seed: int = 0,
    # Two-level optimization: inner Adam refinement (Suite No. 4)
    inner_optimizer: Any = None,
    inner_steps: int = 0,
    inner_objective: Optional[str] = None,
) -> Any:
    """Return an optimizer spec for AGSDR.

    Two paths:
    1. Single-parameter (legacy): returns OptimizerSpec for scalar parameter tuning
    2. Multi-parameter (new): returns AGSDROptimizerSpec for multi-param optimization

    Parameters
    ----------
    alpha : float, optional
        Step size for delta-rule center update (defaults to 0.7 for legacy, 0.65 for multi-param).
    exploration : float, optional
        Standard deviation scale for proposal distribution (defaults to 0.05 for legacy, 0.18 for multi-param).
    deselect_factor : float
        Deselection factor for genetic algorithm (default 2.0). Accepted for
        API compatibility and carried in the spec, but currently has NO
        effect on the canonical multi-parameter engine (classified:
        compatibility-only, ignored-by-design). It is consumed only by the
        legacy scalar path ``propose_blackbox_candidates``.
    metadata : dict, optional
        Custom metadata (legacy path only).
    parameters : dict, optional
        Multi-parameter bounds: {"param_name": (lower, upper) or MatrixParameterSpec, ...}.
        If provided, returns AGSDROptimizerSpec.
    generations : int, optional
        Number of generations for multi-parameter optimization (default 8).
    population_size : int, optional
        Population per generation for multi-parameter optimization (default 6).
    seed : int
        Random seed (default 0).
    inner_optimizer : Any, optional
        Optax optimizer instance for the inner Adam refinement loop
        (e.g. optax.adam(learning_rate=1e-2)).  Requires Optax installed.
        Only used when parameters contains :class: entries.
    inner_steps : int
        Number of gradient steps in the inner Adam loop per AGSDR candidate.
    inner_objective : str, optional
        Name of the inner surrogate objective; None uses soft-rate MSE.

    Returns
    -------
    OptimizerSpec or AGSDROptimizerSpec
        OptimizerSpec for single-parameter path, AGSDROptimizerSpec for multi-parameter path.
    """
    # Multi-parameter path
    if parameters is not None:
        return AGSDROptimizerSpec(
            parameters=parameters,
            generations=_validate_pos_int("generations", generations) if generations is not None else 8,
            population_size=_validate_pos_int("population_size", population_size) if population_size is not None else 6,
            alpha=float(alpha) if alpha is not None else 0.65,
            exploration=float(exploration) if exploration is not None else 0.18,
            deselect_factor=float(deselect_factor),
            seed=int(seed),
            inner_optimizer=inner_optimizer,
            inner_steps=int(inner_steps),
            inner_objective=inner_objective,
        )

    # Single-parameter path (legacy)
    return OptimizerSpec(
        optimizer="AGSDR",
        optimizer_class="blackbox",
        differentiability_status="non_differentiable",
        surrogate_status="not_applicable",
        alpha=0.7 if alpha is None else alpha,
        exploration=0.05 if exploration is None else exploration,
        deselect_factor=deselect_factor,
        metadata=dict(metadata) if metadata else {},
    )


def random_search(metadata: Optional[dict[str, Any]] = None) -> OptimizerSpec:
    """Return an OptimizerSpec for random search."""
    return OptimizerSpec(
        optimizer="random_search",
        optimizer_class="blackbox",
        differentiability_status="non_differentiable",
        surrogate_status="not_applicable",
        metadata=dict(metadata) if metadata else {},
    )


def optax_adam(
    learning_rate: float = 1e-3,
    differentiability_status: str = "not_checked",
    surrogate_status: str = "none",
    metadata: Optional[dict[str, Any]] = None,
) -> OptimizerSpec:
    """Return an OptimizerSpec for Optax Adam.

    ``differentiability_status`` must be set to ``"differentiable"`` or
    ``"declared_surrogate"`` before Model.tune() will allow the Optax path.
    The default ``"not_checked"`` is intentionally conservative: spiking
    networks are not differentiable through spike resets without a surrogate.
    """
    return OptimizerSpec(
        optimizer="optax_adam",
        optimizer_class="differentiable",
        differentiability_status=differentiability_status,
        surrogate_status=surrogate_status,
        learning_rate=learning_rate,
        metadata=dict(metadata) if metadata else {},
    )


def optax_adamw(
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    differentiability_status: str = "not_checked",
    surrogate_status: str = "none",
    metadata: Optional[dict[str, Any]] = None,
) -> OptimizerSpec:
    """Return an OptimizerSpec for Optax AdamW (decoupled weight decay)."""
    meta = dict(metadata or {})
    meta.setdefault("weight_decay", float(weight_decay))
    return OptimizerSpec(
        optimizer="optax_adamw",
        optimizer_class="differentiable",
        differentiability_status=differentiability_status,
        surrogate_status=surrogate_status,
        learning_rate=learning_rate,
        metadata=meta,
    )


def optax_sgd(
    learning_rate: float = 1e-3,
    differentiability_status: str = "not_checked",
    surrogate_status: str = "none",
    metadata: Optional[dict[str, Any]] = None,
) -> OptimizerSpec:
    """Return an OptimizerSpec for Optax SGD.

    Same differentiability warning as optax_adam.
    """
    return OptimizerSpec(
        optimizer="optax_sgd",
        optimizer_class="differentiable",
        differentiability_status=differentiability_status,
        surrogate_status=surrogate_status,
        learning_rate=learning_rate,
        metadata=dict(metadata) if metadata else {},
    )


def gsgd(
    learning_rate: float = 0.01,
    differentiability_status: str = "not_checked",
    surrogate_status: str = "none",
    metadata: Optional[dict[str, Any]] = None,
) -> OptimizerSpec:
    """Return an OptimizerSpec for GSGD (jaxfne's built-in gradient descent kernel).

    Unlike GSDR/AGSDR (black-box, gradient-free), GSGD consumes an explicit
    gradient via :func:`jaxfne.optim.gsgd.step_gsgd_transform` and is declared
    on the differentiable path. Same differentiability warning as optax_adam:
    ``differentiability_status`` must be set to ``"differentiable"`` or
    ``"declared_surrogate"`` before Model.tune() will allow the gradient path.
    """
    return OptimizerSpec(
        optimizer="GSGD",
        optimizer_class="differentiable",
        differentiability_status=differentiability_status,
        surrogate_status=surrogate_status,
        learning_rate=learning_rate,
        metadata=dict(metadata) if metadata else {},
    )


def _resolve_optimizer(optimizer: Any) -> OptimizerSpec:
    """Convert string shorthand or optimizer-spec objects into OptimizerSpec."""
    if isinstance(optimizer, OptimizerSpec):
        _reject_unwired_agsdr_transform(optimizer.optax_transform)
        return optimizer
    if isinstance(optimizer, AGSDROptimizerSpec):
        _reject_unwired_agsdr_transform(optimizer.inner_optimizer)
        inner_opt_meta: Any = (
            "optax_optimizer_object_not_serialized"
            if optimizer.inner_optimizer is not None
            else None
        )
        return OptimizerSpec(
            optimizer="AGSDR",
            optimizer_class="multiparameter_blackbox",
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            alpha=float(optimizer.alpha),
            exploration=float(optimizer.exploration),
            deselect_factor=float(optimizer.deselect_factor),
            metadata={
                "parameters": {
                    k: (
                        v.to_dict()
                        if hasattr(v, "to_dict")
                        else (
                            {"type": "MatrixParameterSpec", "mask": str(v.mask), "bounds": _serialize_bound(v.bounds)}
                            if hasattr(v, "mask")
                            else _serialize_bound(v)
                        )
                    )
                    for k, v in optimizer.parameters.items()
                },
                "generations": int(optimizer.generations),
                "population_size": int(optimizer.population_size),
                "seed": int(optimizer.seed),
                "inner_optimizer": inner_opt_meta,
                "inner_steps": int(optimizer.inner_steps),
                "inner_objective": optimizer.inner_objective,
            },
        )
    if isinstance(optimizer, str):
        name = optimizer.upper()
        if name in {"GSDR"}:
            return gsdr()
        if name in {"AGSDR"}:
            return agsdr()
        if name in {"RANDOM_SEARCH", "RANDOM"}:
            return random_search()
        if name in {"ADAM", "OPTAX_ADAM"}:
            return optax_adam()
        if name in {"ADAMW", "OPTAX_ADAMW"}:
            return optax_adamw()
        if name in {"SGD", "OPTAX_SGD"}:
            return optax_sgd()
        if name in {"GSGD"}:
            return gsgd()
        raise ValueError(
            f"Unknown optimizer={optimizer!r}; expected one of "
            "'AGSDR', 'GSDR', 'RANDOM_SEARCH', 'OPTAX_ADAM', 'OPTAX_ADAMW', 'OPTAX_SGD', 'GSGD', "
            "or an OptimizerSpec/AGSDROptimizerSpec/optax.GradientTransformation instance"
        )
    # Raw optax.GradientTransformation / GradientTransformationExtraArgs duck-type
    if callable(getattr(optimizer, "init", None)) and callable(getattr(optimizer, "update", None)):
        _reject_unwired_agsdr_transform(optimizer)
        return OptimizerSpec(
            optimizer="optax_custom",
            optimizer_class="differentiable",
            differentiability_status="not_checked",
            surrogate_status="not_applicable",
            learning_rate=None,
            metadata={"optax_transform": type(optimizer).__name__},
            optax_transform=optimizer,
        )
    # Legacy: AGSDR dataclass from v0.0.4
    if hasattr(optimizer, "status"):
        s = optimizer.status()
        return OptimizerSpec(
            optimizer=s.get("optimizer", "unknown"),
            optimizer_class=s.get("optimizer_class", "blackbox"),
            differentiability_status="non_differentiable",
            surrogate_status="not_applicable",
            alpha=getattr(optimizer, "alpha", 0.7),
            exploration=getattr(optimizer, "exploration", 0.05),
            deselect_factor=getattr(optimizer, "deselect_factor", 2.0),
        )
    return OptimizerSpec(
        optimizer="unknown",
        optimizer_class="blackbox",
        differentiability_status="not_checked",
        surrogate_status="none",
    )


_OPTAX_WRAPPER_FREEVARS: frozenset[str] = frozenset({
    "update_fns",
    "tx",
    "transforms",
    "inner",
    "fast_optimizer",
    "measures",
    "base_optimizer",
    "optimizer",
    "adv_optimizer",
    "hessian_diagonal_fn",
    "other_hps",
})


def _reject_unwired_agsdr_transform(tx: Any) -> None:
    """Refuse non-'supervised' agsdr_optax_transform on Model.tune paths.

    Inspects ``tx`` directly and traverses transforms nested inside Optax
    wrapper combinators (``chain``, ``named_chain``, ``partition``,
    ``multi_transform``, ``selective_transform``, ``masked``, ``flatten``,
    ``apply_if_finite``, ``conditionally_transform``, ``conditionally_mask``,
    ``lookahead``, ``MultiSteps``, ``monitor``, ``with_extra_args_support``,
    ``inject_hyperparams`` / ``inject_stateful_hyperparams`` closures and
    direct factory calls, ``contrib.schedule_free``, ``contrib.mechanize``,
    ``contrib.sam``, ``contrib.split_real_and_imaginary``, ``contrib.galore``,
    ``contrib.scale_by_galore``, ``contrib.sophia``, and ``agsdr_optax_transform``)
    using cycle detection and bounded depth/node limits. Does not execute
    arbitrary ``inject_hyperparams`` factory callables; a lazy factory that
    calls ``agsdr_optax_transform`` without capturing a built transform or
    passing ``agsdr_optax_transform`` directly cannot be seen statically.
    """
    if tx is None:
        return

    def _raise_unwired() -> None:
        raise ValueError(
            "agsdr_optax_transform requires aux_updates which Model.tune() does not wire; "
            "call tx.update(updates, state, params, aux_updates=...) directly or use mode='supervised'."
        )

    max_depth = 16
    max_nodes = 256
    seen: set[int] = set()
    keepalive: list[Any] = []
    stack: list[tuple[Any, int]] = [(tx, 0)]
    visited = 0

    while stack and visited < max_nodes:
        node, depth = stack.pop()
        if node is None or depth > max_depth or isinstance(node, (int, float, complex, bool, str, bytes)):
            continue
        node_id = id(node)
        if node_id in seen:
            continue
        seen.add(node_id)
        keepalive.append(node)
        visited += 1

        if callable(node):
            if getattr(node, "_is_jaxfne_agsdr", False) and getattr(node, "_agsdr_mode", "") != "supervised":
                _raise_unwired()
            self_obj = getattr(node, "__self__", None)
            if self_obj is not None and not isinstance(self_obj, (dict, list, tuple, type)):
                for attr in ("inner_opt", "_opt"):
                    wrapped = getattr(self_obj, attr, None)
                    if wrapped is not None:
                        stack.append((wrapped, depth + 1))
            closure = getattr(node, "__closure__", None)
            code = getattr(node, "__code__", None)
            if closure and code is not None:
                freevars = dict(zip(code.co_freevars, closure))
                for name in _OPTAX_WRAPPER_FREEVARS:
                    cell = freevars.get(name)
                    if cell is None:
                        continue
                    try:
                        stack.append((cell.cell_contents, depth + 1))
                    except ValueError:
                        continue
                if "inner_factory" in freevars:
                    try:
                        factory = freevars["inner_factory"].cell_contents
                    except ValueError:
                        factory = None
                    if factory is not None:
                        from .agsdr import agsdr_optax_transform

                        if factory is agsdr_optax_transform:
                            other_hps: Any = {}
                            if "other_hps" in freevars:
                                try:
                                    other_hps = freevars["other_hps"].cell_contents
                                except ValueError:
                                    other_hps = {}
                            mode = other_hps.get("mode", "AGSDR-H") if isinstance(other_hps, dict) else "AGSDR-H"
                            if mode != "supervised":
                                _raise_unwired()
                        f_closure = getattr(factory, "__closure__", None)
                        if f_closure:
                            for cell in f_closure:
                                try:
                                    stack.append((cell.cell_contents, depth + 1))
                                except ValueError:
                                    continue

        if isinstance(node, dict):
            for item in node.values():
                stack.append((item, depth + 1))
            continue

        upd = getattr(node, "update", None)
        if callable(upd):
            stack.append((upd, depth + 1))
            continue

        if isinstance(node, (tuple, list)):
            for item in node:
                stack.append((item, depth + 1))


# Legacy AGSDR class preserved from v0.0.4 for backward compatibility.
@dataclass(frozen=True)
class AGSDR:
    """Legacy AGSDR adapter retained for old notebooks and tests.

    COMPATIBILITY surface: NOT the canonical AGSDR implementation. This class
    only exposes metadata (``status()``) and does not execute optimization
    directly; ``Model.tune()`` accepts it via ``_resolve_optimizer``'s
    ``hasattr(optimizer, "status")`` branch. Prefer ``jtfne.agsdr(...)``, which
    returns the canonical ``OptimizerSpec`` / ``AGSDROptimizerSpec``.
    """

    alpha: float = 0.7
    exploration: float = 0.05
    deselect_factor: float = 2.0

    def status(self) -> dict[str, Any]:
        """Documented public function `status`."""
        return {
            "optimizer_class": "blackbox",
            "optimizer": "AGSDR",
            "status": "legacy_adapter",
            "alpha": self.alpha,
            "exploration": self.exploration,
            "deselect_factor": self.deselect_factor,
        }


def require_optax() -> Any:
    """Import Optax lazily with an informative error.

    Never import Optax at module top-level.  Always call this guard inside the
    Optax-specific code path so that the rest of jaxfne remains importable
    without Optax installed.
    """
    try:
        import optax  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "This feature requires optional dependency 'optax'. "
            "Install with: pip install -e '.[opt]'"
        ) from exc
    return optax


def propose_blackbox_candidates(
    optimizer: OptimizerSpec,
    n_steps: int,
    seed: int,
    bounds: tuple[float, float],
) -> list[float]:
    """Return deterministic scalar candidates for black-box tuning.

    COMPATIBILITY classification: this is the legacy single-parameter
    two-phase shrinking-radius search, retained for the legacy
    ``tune(parameter=..., bounds=...)`` API and old notebooks. It is
    related to but NOT equivalent to the canonical multi-parameter AGSDR
    engine ``_run_agsdr_optimization_loop``; do not cite the two as
    interchangeable.

    This utility is deliberately small and dependency-free.  It is suitable for
    v0.0.x smoke tuning, but the returned candidates are computational proposals
    only and do not carry biological meaning.

    AGSDR relationship: the ``"AGSDR"`` branch implements the SCALAR
    single-parameter AGSDR path -- a two-phase stochastic search (Phase 1:
    uniform proposals across the full bounds; Phase 2: shrinking-radius
    refinement around the fixed bounds-midpoint center). It is related to but
    NOT equivalent to the canonical multi-parameter algorithm
    ``_run_agsdr_optimization_loop``: the scalar path keeps the center fixed at
    the bounds midpoint and has no population, no elitist anchor, and no
    delta-rule center update. Do not cite the two as interchangeable; the
    multi-parameter loop is the canonical AGSDR engine used by
    ``Model.tune(optimizer="AGSDR", parameters={...})``.
    """
    import random

    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"bounds must be finite; got {bounds!r}")
    if hi < lo:
        lo, hi = hi, lo
    if not math.isfinite(hi - lo):
        raise ValueError(f"bounds span must be finite; got {bounds!r}")
    exploration = float(optimizer.exploration)
    if not (math.isfinite(exploration) and exploration >= 0.0):
        raise ValueError(f"exploration must be finite and >= 0; got {optimizer.exploration!r}")
    n = max(0, int(n_steps))
    if n == 0:
        return []
    rng = random.Random(int(seed))
    if optimizer.optimizer == "random_search":
        return [lo + (hi - lo) * rng.random() for _ in range(n)]
    if optimizer.optimizer == "AGSDR":
        # Adaptive Genetic Stochastic Delta Rule (improved two-phase scope).
        # Phase 1: Broad exploration across full bounds.
        # Phase 2: Focused exploitation around promising regions.
        alpha = _validate_finite_float("alpha", optimizer.alpha)
        deselect_factor = _validate_finite_float("deselect_factor", optimizer.deselect_factor)
        center = lo + 0.5 * (hi - lo)
        span = max(0.0, hi - lo)

        # Two-phase allocation: exploration_fraction for phase 1, rest for phase 2
        exploration_fraction = max(0.3, min(0.7, alpha))
        phase_1_steps = max(1, int(n * exploration_fraction))
        phase_2_steps = n - phase_1_steps

        out: list[float] = []

        # Phase 1: Broad exploration across full span
        for step in range(phase_1_steps):
            # Uniform random across entire range (high exploration)
            proposal = lo + span * rng.random()
            out.append(proposal)

        # Phase 2: Adaptive refinement around center with shrinking radius
        for step in range(phase_2_steps):
            # Radius shrinks over phase 2 iterations
            step_in_phase = step / max(1.0, phase_2_steps - 1)
            radius_scale = (1.0 - step_in_phase) * (1.0 - exploration) + exploration
            radius = span * radius_scale * (1.0 / (1.0 + step / max(1.0, deselect_factor)))
            proposal = center + radius * (2.0 * rng.random() - 1.0)
            out.append(min(hi, max(lo, proposal)))

        return out
    # GSDR and unknown black-box specs use a deterministic sweep with small jitter.
    if n == 1:
        return [lo + 0.5 * (hi - lo)]
    out = []
    for step in range(n):
        frac = step / max(1, n - 1)
        jitter = (rng.random() - 0.5) * exploration * (hi - lo)
        out.append(min(hi, max(lo, lo + frac * (hi - lo) + jitter)))
    return out


def _run_agsdr_optimization_loop(
    evaluate_fn: Callable[[dict[str, float]], float],
    parameter_bounds: dict[str, tuple],
    n_generations: int,
    n_population: int,
    alpha: float = 0.65,
    exploration: float = 0.18,
    seed: int = 0,
    rejections_map: Optional[dict] = None,
    initial_parameters: Optional[dict[str, float]] = None,
    evaluate_batch_fn: Optional[Callable[[list[dict[str, float]]], list[float]]] = None,
) -> dict[str, Any]:
    """Run a stateful multi-parameter AGSDR (Adaptive Genetic Stochastic Delta Rule) loop.

    This function encapsulates the full AGSDR optimization workflow for black-box
    tuning of multiple scalar parameters. It is designed for notebook-style usage
    where you have a callable that evaluates candidate parameter dicts and returns
    a scalar loss/score. The function manages PRNG, parameter center tracking, and
    best-result history internally.

    Each bound is ``(lo, hi)`` for a linear-scale parameter or ``(lo, hi, "log")``
    for a log-scale one, which the loop optimizes in ``u = ln(theta)`` (center at
    ``ln(sqrt(lo*hi))``, proposals scaled by ``ln(hi/lo)``) while reporting theta units.

    Parameters
    ----------
    evaluate_fn : Callable[[dict[str, float]], float]
        User-supplied scoring function. Takes a dict mapping parameter names to
        float values and returns a scalar loss (lower is better).
    parameter_bounds : dict[str, tuple]
        Bounds for each parameter: {"param_name": (lower, upper), ...} for a
        linear-scale parameter, or {"param_name": (lower, upper, "log"), ...}
        for a log-scale one (optimized in ``u = ln(theta)``, reported in theta
        units; ``"log"`` requires finite ``0 < lo < hi``). All parameters are
        scalar floats.
    n_generations : int
        Number of optimization generations to run.
    n_population : int
        Number of candidates to evaluate per generation.
    alpha : float
        Step size for delta-rule center update (default 0.65).
        After each generation, theta_center is updated as:
            theta_center += alpha * (best_theta - theta_center)
    exploration : float
        Standard deviation scale for normal-distribution proposals (default 0.18).
        Candidates are sampled from normal(theta_center, exploration * span) and clipped.
    seed : int
        Random seed for reproducibility (default 0).
    rejections_map : dict, optional
        Thread-local or context dictionary mapping candidate tuple-keys to lists of rejection reasons.
    evaluate_batch_fn : Callable[[list[dict[str, float]]], list[float]], optional
        Optional vectorized scoring callback receiving all candidate dicts for a
        generation at once and returning their scores in matching order. When
        provided, each generation is evaluated in one call while selection,
        rejection bookkeeping, best tracking, and delta-rule updates match the
        sequential loop.

    Returns
    -------
    dict[str, Any]
        A dict with keys:
        - "best_parameters": dict mapping parameter names to optimal float values
        - "best_score": best (lowest) score achieved
        - "generation_records": list of dicts, one per generation:
            {"generation": int, "best_score": float, "best_parameters": dict}
        - "all_scores": list of all scores evaluated, in order
        - "all_candidates": list of all candidate dicts evaluated, in order

    Notes
    -----
    Implemented AGSDR mathematics (verified against source 2026-08-18):

      - State: center ``theta_c`` initialized at the bounds midpoint;
        best-so-far ``theta*`` / ``s*``; generation counter; PRNG key
        ``PRNGKey(seed)``.
      - Proposal: candidate 0 is locked to ``clip(theta_c)`` (elitist anchor);
        candidates ``i >= 1`` are ``clip(theta_c + exploration * (hi - lo) * z_i)``
        with ``z_i ~ N(0, I_d)`` standard-normal noise, pre-generated for all
        generations in one vectorized JAX call (deterministic given seed).
      - Evaluation: ``s_i = evaluate_fn(c_i)`` (black-box; lower is better).
      - Selection: generation best ``theta*_g = argmin_i s_i``; global best is
        monotone non-increasing.
      - Update (delta rule): ``theta_c <- clip(theta_c + alpha * (theta*_g - theta_c),
        lo, hi)``.
      - Genetic component: population-based generational competition with an
        elitist anchor; exploration/exploitation balance is set by the constant
        ``exploration`` scale (no per-generation variance decay in this loop).
      - Bounds: all proposals and the center are clipped to ``[lo, hi]``
        (linear) or ``[ln lo, ln hi]`` in ``u`` with candidates reported as
        ``exp(u)`` (log); degenerate (``hi == lo``), non-finite, non-positive
        log, and unknown-scale bounds are rejected.
      - Termination: fixed ``n_generations``; returns best parameters, best
        score, per-generation records, all scores, and all candidates.

    The two-phase scope (Phase 1 broad exploration from bounds center, Phase 2
    shrinking-radius refinement) is implemented in the scalar single-parameter
    path ``propose_blackbox_candidates``, which is related but NOT equivalent to
    this multi-parameter loop (fixed center, no population, no delta-rule update).

    The function uses a deterministic JAX PRNG key derived from ``seed`` and
    requires JAX for noise generation; ``evaluate_fn`` itself is a plain Python
    callback. It is suitable for integration into Jupyter notebooks and
    Model.tune() as the "multi-parameter" optimization path.

    Example
    -------
    >>> def score_model(params):
    ...     m = model.with_parameters(params)
    ...     signals = m.simulate(...)
    ...     return model.evaluate(signals, objective)
    >>> bounds = {"drive_scale_a": (0.35, 2.25), "drive_scale_b": (0.35, 2.25)}
    >>> result = _run_agsdr_optimization_loop(
    ...     evaluate_fn=score_model,
    ...     parameter_bounds=bounds,
    ...     n_generations=8,
    ...     n_population=6,
    ...     alpha=0.65,
    ...     exploration=0.18,
    ...     seed=42,
    ... )
    >>> print(f"Best score: {result['best_score']}")
    >>> print(f"Best params: {result['best_parameters']}")
    """
    # Validate inputs
    if not parameter_bounds:
        raise ValueError("parameter_bounds must be non-empty dict")
    n_generations = _validate_pos_int("n_generations", n_generations)
    n_population = _validate_pos_int("n_population", n_population)
    alpha_f = float(alpha)
    if not (math.isfinite(alpha_f) and 0.0 <= alpha_f <= 1.0):
        raise ValueError(f"alpha must be finite and in [0, 1]; got {alpha!r}")
    exploration_f = float(exploration)
    if not (math.isfinite(exploration_f) and exploration_f >= 0.0):
        raise ValueError(f"exploration must be finite and >= 0; got {exploration!r}")

    # Initialize deterministic JAX key for vectorized population proposal.
    base_key = jax.random.PRNGKey(int(seed))

    param_names = sorted(parameter_bounds.keys())
    bounds_list = [parameter_bounds[name] for name in param_names]

    # Validate and normalize bounds. A bound is (lo, hi) for a linear-scale
    # parameter or (lo, hi, "log") for a log-scale one (optimized in
    # u = ln(theta)); any other third element is refused by name.
    normalized_bounds: list[tuple[float, float, str]] = []
    for name, raw in zip(param_names, bounds_list):
        try:
            items = list(raw)
        except TypeError as exc:
            raise ValueError(
                f"parameter {name!r} needs a (lo, hi) or (lo, hi, scale) "
                f"bound; got {raw!r}"
            ) from exc
        if len(items) == 2:
            lo_raw, hi_raw = items
            scale = "linear"
        elif len(items) == 3:
            lo_raw, hi_raw, scale = items
        else:
            raise ValueError(
                f"parameter {name!r} needs a (lo, hi) or (lo, hi, scale) "
                f"bound; got {raw!r}"
            )
        if scale not in ("linear", "log"):
            raise ValueError(
                f"parameter {name!r} has unknown bound scale {scale!r}; "
                'expected "linear" or "log"'
            )
        lo = float(lo_raw)
        hi = float(hi_raw)
        if scale == "log":
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
                raise ValueError(
                    f"log-scale bounds for parameter {name!r} need finite "
                    f"0 < lo < hi; got {(lo_raw, hi_raw, scale)!r}"
                )
        else:
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"non-finite bounds for parameter {name!r}: {(lo_raw, hi_raw)!r}")
            if hi < lo:
                lo, hi = hi, lo
            if hi == lo:
                raise ValueError(f"degenerate bounds for parameter {name!r}: {(lo, hi)!r}")
        normalized_bounds.append((lo, hi, scale))
    bounds_list = normalized_bounds

    # Working space is theta for linear parameters and u = ln(theta) for log
    # ones; proposals, clipping, and the delta rule all run in working space,
    # while evaluated candidates and reports stay in theta units.
    is_log = [scale == "log" for (_, _, scale) in bounds_list]

    def _to_theta(values: Any) -> dict[str, float]:
        """Map one working-space vector to a theta-unit candidate dict."""
        out: dict[str, float] = {}
        for idx, name in enumerate(param_names):
            lo, hi, _ = bounds_list[idx]
            raw = math.exp(float(values[idx])) if is_log[idx] else float(values[idx])
            out[name] = min(hi, max(lo, raw))
        return out

    def _to_working(candidate: dict[str, float]) -> Any:
        """Map one theta-unit candidate dict back to a working-space vector."""
        return jnp.asarray(
            [
                math.log(float(candidate[name])) if is_log[idx] else float(candidate[name])
                for idx, name in enumerate(param_names)
            ],
            dtype=_wdtype,
        )

    # Derive working dtype from bounds via JAX type promotion; JAX defaults to
    # float32 unless jax_enable_x64 is enabled, so verify bounds remain distinct
    # and finite after conversion to _wdtype.
    _raw_bounds = [b[0] for b in bounds_list] + [b[1] for b in bounds_list]
    _inferred = jnp.result_type(*_raw_bounds)
    _wdtype = _inferred if jnp.issubdtype(_inferred, jnp.floating) else jnp.float32

    lows = jnp.asarray(
        [math.log(b[0]) if log else b[0] for b, log in zip(bounds_list, is_log)],
        dtype=_wdtype,
    )
    highs = jnp.asarray(
        [math.log(b[1]) if log else b[1] for b, log in zip(bounds_list, is_log)],
        dtype=_wdtype,
    )
    for i, name in enumerate(param_names):
        lo_w = float(lows[i])
        hi_w = float(highs[i])
        span_w = float(highs[i] - lows[i])
        if not (math.isfinite(lo_w) and math.isfinite(hi_w) and math.isfinite(span_w) and hi_w > lo_w):
            raise ValueError(
                f"bounds for parameter {name!r} collapse to zero span or overflow "
                f"in {_wdtype}; widen the bounds or enable jax_enable_x64"
            )

    # Initialize at the declared theta_0 when provided; midpoint remains the
    # backward-compatible default for scalar callers without an initial state
    # (the geometric mean in theta units for log-scale parameters).
    center_arr = 0.5 * lows + 0.5 * highs
    if initial_parameters:
        mapped: list[float] = []
        for i, name in enumerate(param_names):
            if name in initial_parameters:
                value = float(initial_parameters[name])
                if not math.isfinite(value):
                    raise ValueError(
                        f"initial value for parameter {name!r} must be finite; "
                        f"got {value!r}"
                    )
                if is_log[i]:
                    if not value > 0.0:
                        raise ValueError(
                            f"log-scale initial value for parameter {name!r} "
                            f"must be > 0; got {value!r}"
                        )
                    value = math.log(value)
                mapped.append(value)
            else:
                mapped.append(float(center_arr[i]))
        center_arr = jnp.asarray(mapped, dtype=_wdtype)
        center_arr = jnp.clip(center_arr, lows, highs)
    theta_center = _to_theta(center_arr)

    # Track best result
    best_score = float("inf")
    best_parameters: dict[str, float] = {}

    # Track history
    generation_records: list[dict[str, Any]] = []
    all_scores: list[float] = []
    all_candidates: list[dict[str, float]] = []

    # Pre-generate noise for all generations in one vectorized JAX call
    all_noise = jax.random.normal(
        base_key,
        shape=(int(n_generations), int(n_population), len(param_names)),
        dtype=_wdtype,
    )

    # Main AGSDR loop.  Candidate proposal is JAX-native (jit + vmap) while
    # evaluate_fn remains a Python black-box callback over a Model simulation.
    for gen in range(int(n_generations)):
        gen_best_score = float("inf")
        gen_best_params: dict[str, float] = {}
        generation_candidates_history = []

        noise = all_noise[gen]
        candidate_matrix = _agsdr_candidates_from_noise(
            center_arr,
            lows,
            highs,
            exploration_f,
            noise,
        )

        # Evaluate population for this generation
        if evaluate_batch_fn is not None:
            gen_candidates = [_to_theta(candidate_matrix[row]) for row in range(int(n_population))]
            gen_scores = [float(s) for s in evaluate_batch_fn(gen_candidates)]
            if len(gen_scores) != len(gen_candidates):
                raise ValueError(
                    f"evaluate_batch_fn returned {len(gen_scores)} scores for "
                    f"{len(gen_candidates)} candidates"
                )
            gen_pairs = zip(gen_candidates, gen_scores)
        else:
            gen_pairs = (
                (cand, float(evaluate_fn(cand)))
                for cand in (
                    _to_theta(candidate_matrix[row]) for row in range(int(n_population))
                )
            )

        for candidate, score in gen_pairs:
            all_scores.append(score)
            all_candidates.append(dict(candidate))

            reasons = []
            if rejections_map is not None:
                if isinstance(rejections_map, list):
                    reasons = rejections_map.pop(0) if rejections_map else []
                else:
                    key_tuple = tuple(sorted(candidate.items()))
                    reasons = rejections_map.get(key_tuple, [])

            generation_candidates_history.append({
                "parameters": dict(candidate),
                "score": score if math.isfinite(score) else None,
                "rejection_reasons": reasons,
                "gates_pass": "failed_objective_gates" not in reasons,
            })

            if score < gen_best_score:
                gen_best_score = score
                gen_best_params = dict(candidate)

            if score < best_score:
                best_score = score
                best_parameters = dict(candidate)

        # Delta-rule update: move center toward best candidate of this generation
        if gen_best_params:
            gen_best_arr = _to_working(gen_best_params)
            center_arr = jnp.clip(center_arr + alpha_f * (gen_best_arr - center_arr), lows, highs)
            theta_center = _to_theta(center_arr)

        # Record generation-local and best-so-far state.  The best_so_far field is
        # monotone non-increasing even when exploratory candidates worsen.
        generation_records.append({
            "generation": int(gen),
            "generation_best_score": gen_best_score if math.isfinite(gen_best_score) else None,
            "generation_best_parameters": dict(gen_best_params),
            "best_score": best_score if math.isfinite(best_score) else None,
            "best_parameters": dict(best_parameters),
            "theta_center": dict(theta_center),
            "evaluated_candidates": generation_candidates_history,
        })

    # Return results
    return {
        "best_parameters": best_parameters,
        "best_score": best_score,
        "generation_records": generation_records,
        "all_scores": all_scores,
        "all_candidates": all_candidates,
    }


# Re-exports preserve backward-compatible imports from jaxfne.optim.core.
from .optax_loops import (  # noqa: E402, F401
    _SCALAR_SOFT_RATE_PARAMETERS,
    _SOURCE_SCALE_LINEAR_METRICS,
    _candidate_sim_seed,
    _fallback_key,
    _resolve_optax_tx,
    _run_optax_clipped_loop,
    _tune_learning_rate,
    _tune_matrix_agsdr_optax,
    _tune_scalar_soft_rate_optax,
    _tune_source_scale_optax,
)
from .transforms import (  # noqa: E402, F401
    _TransformAGSDRState,
    _TransformGSDRState,
    _TransformSDRState,
    _leafwise_normal,
    agsdr_transform,
    gsdr_transform,
    sdr_transform,
)
