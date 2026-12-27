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

from dataclasses import dataclass, field, replace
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
    span = jnp.maximum(highs - lows, jnp.asarray(0.0, dtype=dtype))
    proposals = center[None, :] + exploration_val * span[None, :] * noise.astype(dtype)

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
        metadata=metadata or {},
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
    alpha: float = 0.7,
    exploration: float = 0.05,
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
    alpha : float
        Step size for delta-rule center update (default 0.7 for legacy, 0.65 for multi-param).
    exploration : float
        Standard deviation scale for proposal distribution (default 0.05 for legacy, 0.18 for multi-param).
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
            generations=int(generations) if generations is not None else 8,
            population_size=int(population_size) if population_size is not None else 6,
            alpha=float(alpha) if alpha != 0.7 else 0.65,  # Use 0.65 default for multi-param
            exploration=float(exploration) if exploration != 0.05 else 0.18,  # Use 0.18 default for multi-param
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
        alpha=alpha,
        exploration=exploration,
        deselect_factor=deselect_factor,
        metadata=metadata or {},
    )


def random_search(metadata: Optional[dict[str, Any]] = None) -> OptimizerSpec:
    """Return an OptimizerSpec for random search."""
    return OptimizerSpec(
        optimizer="random_search",
        optimizer_class="blackbox",
        differentiability_status="non_differentiable",
        surrogate_status="not_applicable",
        metadata=metadata or {},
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
        metadata=metadata or {},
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
        metadata=metadata or {},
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
        metadata=metadata or {},
    )


def _resolve_optimizer(optimizer: Any) -> OptimizerSpec:
    """Convert string shorthand or optimizer-spec objects into OptimizerSpec."""
    if isinstance(optimizer, OptimizerSpec):
        return optimizer
    if isinstance(optimizer, AGSDROptimizerSpec):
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
                            {"type": "MatrixParameterSpec", "mask": v.mask, "bounds": _serialize_bound(v.bounds)}
                            if hasattr(v, "mask")
                            else _serialize_bound(v)
                        )
                    )
                    for k, v in optimizer.parameters.items()
                },
                "generations": int(optimizer.generations),
                "population_size": int(optimizer.population_size),
                "seed": int(optimizer.seed),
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
        upd = getattr(optimizer, "update", None)
        if getattr(upd, "_is_jaxfne_agsdr", False) and getattr(upd, "_agsdr_mode", "") != "supervised":
            raise ValueError(
                "agsdr_optax_transform requires aux_updates which Model.tune() does not wire; "
                "call tx.update(updates, state, params, aux_updates=...) directly or use mode='supervised'."
            )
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
    if hi < lo:
        lo, hi = hi, lo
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
        center = 0.5 * (lo + hi)
        span = max(0.0, hi - lo)

        # Two-phase allocation: exploration_fraction for phase 1, rest for phase 2
        exploration_fraction = max(0.3, min(0.7, float(optimizer.alpha)))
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
            radius_scale = (1.0 - step_in_phase) * (1.0 - optimizer.exploration) + optimizer.exploration
            radius = span * radius_scale * (1.0 / (1.0 + step / max(1.0, optimizer.deselect_factor)))
            proposal = center + rng.uniform(-radius, radius)
            out.append(min(hi, max(lo, proposal)))

        return out
    # GSDR and unknown black-box specs use a deterministic sweep with small jitter.
    if n == 1:
        return [0.5 * (lo + hi)]
    out = []
    for step in range(n):
        frac = step / max(1, n - 1)
        jitter = (rng.random() - 0.5) * optimizer.exploration * (hi - lo)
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
    import math

    # Validate inputs
    if not parameter_bounds:
        raise ValueError("parameter_bounds must be non-empty dict")
    if n_generations < 1 or n_population < 1:
        raise ValueError("n_generations and n_population must be >= 1")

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
        return {
            name: (
                math.exp(float(values[idx])) if is_log[idx] else float(values[idx])
            )
            for idx, name in enumerate(param_names)
        }

    def _to_working(candidate: dict[str, float]) -> Any:
        """Map one theta-unit candidate dict back to a working-space vector."""
        return jnp.asarray(
            [
                math.log(float(candidate[name])) if is_log[idx] else float(candidate[name])
                for idx, name in enumerate(param_names)
            ],
            dtype=_wdtype,
        )

    # v0.3.17: derive working dtype from bounds values so float64 inputs are
    # preserved end-to-end without silent downcasting to float32.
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

    # Initialize at the declared theta_0 when provided; midpoint remains the
    # backward-compatible default for scalar callers without an initial state
    # (the geometric mean in theta units for log-scale parameters).
    center_arr = 0.5 * (lows + highs)
    if initial_parameters:
        mapped: list[float] = []
        for i, name in enumerate(param_names):
            if name in initial_parameters:
                value = float(initial_parameters[name])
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
            float(exploration),
            noise,
        )

        # Evaluate population for this generation
        for row in range(int(n_population)):
            values = candidate_matrix[row]
            candidate = _to_theta(values)

            score = float(evaluate_fn(candidate))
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
            center_arr = jnp.clip(center_arr + float(alpha) * (gen_best_arr - center_arr), lows, highs)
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


# Transform state dataclasses for Optax-compatible gradient optimization paths.
# These are PyTree-compatible (frozen=True, all JAX arrays) and hold no hidden
# global random state. Explicit PRNG keys required for stochasticity.
#
# Named with a `_Transform` prefix (not the bare `SDRState`/`GSDRState`/
# `AGSDRState` names) to avoid colliding with the unrelated, separately
# exported `BaseSDRState`-based classes of the same bare names in
# `optim/sdr.py`/`gsdr.py`/`agsdr.py` (the public `jaxfne.optim.SDRState`
# etc.). These classes back the parallel `sdr_transform`/`gsdr_transform`/
# `agsdr_transform` entry points below, not `step_sdr_transform`/
# `step_gsdr_transform`/`step_agsdr_transform`.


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
    alpha_adaptive: float = 0.7  # Adaptive alpha, updated via variance ratio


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
        jax.random.normal(k, leaf.shape, dtype=leaf.dtype) if hasattr(leaf, "shape") else leaf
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
    """
    for name, value, default in (("alpha_min", alpha_min, 0.0), ("alpha_max", alpha_max, 1.0)):
        if value != default:
            raise ValueError(
                f"sdr_transform: {name}={value!r} is not consumed by this transform; "
                f"only the default {default!r} is accepted"
            )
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
        import jax.numpy as jnp

        inner_updates, inner_state = inner_optimizer.update(updates, inner_state, params)

        # Add stochastic delta term using the explicit PRNG key
        key_delta = jax.random.fold_in(key, sdr_state.step)
        stochastic_delta = jax.tree_util.tree_map(
            lambda r: stochastic_scale * r if hasattr(r, "shape") else r,
            _leafwise_normal(key_delta, inner_updates),
        )
        combined_updates = jax.tree_util.tree_map(
            lambda u, d: u + d if hasattr(u, "dtype") else u,
            inner_updates,
            stochastic_delta,
        )

        # Update best-loss tracking and EMA variance if loss provided
        # The step counter keys the noise (fold_in above), so it advances on every update.
        new_sdr_state = replace(sdr_state, step=sdr_state.step + 1)
        if loss is not None and params is not None:
            loss_finite = bool(jnp.isfinite(loss))
            is_improvement = loss_finite and (loss < sdr_state.best_loss)
            new_best_loss = jnp.minimum(sdr_state.best_loss, loss) if loss_finite else sdr_state.best_loss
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
                    lambda p_use, p: p_use - p, params_to_use, params
                )
                new_reset_counter = 0

            # Simple EMA update of variance estimates
            # (In practice, these would be computed from historical losses)
            var_sup = jnp.mean(jnp.asarray([jnp.mean(jnp.abs(u)) for u in jax.tree_util.tree_leaves(inner_updates)]))
            var_unsup = jnp.mean(jnp.asarray([jnp.mean(jnp.abs(d)) for d in jax.tree_util.tree_leaves(stochastic_delta)]))
            new_var_sup_ema = sdr_state.ema_decay * sdr_state.var_sup_ema + (1.0 - sdr_state.ema_decay) * var_sup
            new_var_unsup_ema = sdr_state.ema_decay * sdr_state.var_unsup_ema + (1.0 - sdr_state.ema_decay) * var_unsup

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
    """
    if checkpoint_n_steps != 50:
        raise ValueError(
            f"gsdr_transform: checkpoint_n_steps={checkpoint_n_steps!r} is not consumed by "
            "this transform; only the default 50 is accepted"
        )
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
        import jax.numpy as jnp

        inner_updates, inner_state = inner_optimizer.update(updates, inner_state, params)

        key_delta = jax.random.fold_in(key, gsdr_state.step)
        stochastic_delta = jax.tree_util.tree_map(
            lambda r: stochastic_scale * r if hasattr(r, "shape") else r,
            _leafwise_normal(key_delta, inner_updates),
        )
        combined_updates = jax.tree_util.tree_map(
            lambda u, d: u + d if hasattr(u, "dtype") else u,
            inner_updates,
            stochastic_delta,
        )

        new_gsdr_state = replace(gsdr_state, step=gsdr_state.step + 1)
        if loss is not None and params is not None:
            loss_finite = bool(jnp.isfinite(loss))
            is_improvement = loss_finite and (loss < gsdr_state.best_loss)
            new_best_loss = jnp.minimum(gsdr_state.best_loss, loss) if loss_finite else gsdr_state.best_loss
            new_best_param = params if is_improvement else gsdr_state.best_param

            new_desel_counter = 0 if is_improvement else gsdr_state.deselection_counter + 1
            should_reset = new_desel_counter >= deselection_threshold
            params_to_use = new_best_param if should_reset else params

            if should_reset:
                # Same gap as sdr_transform: update() returns a delta, not raw
                # params, so the genetic reset must be expressed as the delta
                # that carries params back to params_to_use (best_param).
                combined_updates = jax.tree_util.tree_map(
                    lambda p_use, p: p_use - p, params_to_use, params
                )
                new_desel_counter = 0

            var_sup = jnp.mean(jnp.asarray([jnp.mean(jnp.abs(u)) for u in jax.tree_util.tree_leaves(inner_updates)]))
            var_unsup = jnp.mean(jnp.asarray([jnp.mean(jnp.abs(d)) for d in jax.tree_util.tree_leaves(stochastic_delta)]))
            new_var_sup_ema = gsdr_state.ema_decay * gsdr_state.var_sup_ema + (1.0 - gsdr_state.ema_decay) * var_sup
            new_var_unsup_ema = gsdr_state.ema_decay * gsdr_state.var_unsup_ema + (1.0 - gsdr_state.ema_decay) * var_unsup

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
    where α_t = (Var(R_t) + ε) / (Var(R_t) + Var(D_t) + 2ε)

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
    """
    if checkpoint_n_steps != 50:
        raise ValueError(
            f"agsdr_transform: checkpoint_n_steps={checkpoint_n_steps!r} is not consumed by "
            "this transform; only the default 50 is accepted"
        )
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
            alpha_adaptive=0.5,  # Start neutral
        )
        return agsdr_state, inner_state

    def _calc_tree_variance(tree: Any) -> jax.Array:
        """Compute true L2 variance of a PyTree."""
        leaves = [jnp.ravel(leaf) for leaf in jax.tree_util.tree_leaves(tree) if hasattr(leaf, "shape")]
        if not leaves:
            return jnp.asarray(0.0, dtype=jnp.float32)
        flat_concat = jnp.concatenate(leaves)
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
        import jax.numpy as jnp

        # 1. Compute D_t (Supervised Update Vector from Inner Optimizer)
        inner_updates, inner_state = inner_optimizer.update(updates, inner_state, params)

        # 2. Compute R_t (Stochastic Base Representation Vector)
        key_delta = jax.random.fold_in(key, agsdr_state.step)
        base_representation = _leafwise_normal(key_delta, inner_updates)

        # 3. Calculate True Mathematical Variances
        var_d = _calc_tree_variance(inner_updates)
        var_r = _calc_tree_variance(base_representation) * (stochastic_scale ** 2)

        # 4. Synthesize Combined Updates via Damped Convex Combination
        # U_{t+1} = U_t + λ * [ α_t * (σ * R_t) + (1 - α_t) * D_t ]
        alpha = agsdr_state.alpha_adaptive
        combined_updates = jax.tree_util.tree_map(
            lambda d, r: jnp.asarray(global_scale, dtype=d.dtype) * (
                alpha * (jnp.asarray(stochastic_scale, dtype=r.dtype) * r) +
                (jnp.asarray(1.0, dtype=d.dtype) - alpha) * d
            ) if hasattr(d, "dtype") else d,
            inner_updates,
            base_representation
        )

        new_agsdr_state = replace(agsdr_state, step=agsdr_state.step + 1)
        if loss is not None and params is not None:
            loss_finite = bool(jnp.isfinite(loss))
            is_improvement = loss_finite and (loss < agsdr_state.best_loss)
            new_best_loss = jnp.minimum(agsdr_state.best_loss, loss) if loss_finite else agsdr_state.best_loss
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
                    lambda p_use, p: p_use - p, params_to_use, params
                )
                new_desel_counter = 0

            # Apply Exponential Moving Average (EMA) to tracked variances
            new_var_sup_ema = agsdr_state.ema_decay * agsdr_state.var_sup_ema + (1.0 - agsdr_state.ema_decay) * var_d
            new_var_unsup_ema = agsdr_state.ema_decay * agsdr_state.var_unsup_ema + (1.0 - agsdr_state.ema_decay) * var_r

            # Mathematical Formula: α_t = (Var(R_t) + ε) / (Var(R_t) + Var(D_t) + 2ε)
            var_total_stable = new_var_unsup_ema + new_var_sup_ema + 2.0 * epsilon
            alpha_next = (new_var_unsup_ema + epsilon) / var_total_stable

            new_agsdr_state = _TransformAGSDRState(
                step=agsdr_state.step + 1,
                best_loss=float(new_best_loss),
                best_param=new_best_param,
                reset_counter=agsdr_state.reset_counter + (1 if should_reset else 0),
                deselection_counter=int(new_desel_counter),
                var_sup_ema=float(new_var_sup_ema),
                var_unsup_ema=float(new_var_unsup_ema),
                ema_decay=agsdr_state.ema_decay,
                alpha_adaptive=float(jnp.clip(alpha_next, alpha_min, alpha_max)),
            )

        return combined_updates, (new_agsdr_state, inner_state)

    @dataclass(frozen=True)
    class GradientTransformation:
        """Documented public class `GradientTransformation`."""
        init: Callable[[Any], Any]
        update: Callable[[Any, Any], Any]

    return GradientTransformation(init=init, update=update)


def _fallback_key(base_key: jax.Array, gen: int, row: int, inner_step: int) -> jax.Array:
    """Key of the flat-gradient fallback at one inner step (nested fold_in: no index packing)."""
    return jax.random.fold_in(
        jax.random.fold_in(jax.random.fold_in(base_key, int(gen)), int(row)), int(inner_step)
    )


def _candidate_sim_seed(seed: int, gen: int, row: int) -> int:
    """Simulation seed of one AGSDR candidate, from SeedSequence over (run seed, generation, row).

    A negative run seed is taken modulo 2**64, since SeedSequence takes only
    non-negative entropy.
    """
    import numpy as np

    entropy = [int(seed) % (1 << 64), int(gen), int(row)]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def _tune_matrix_agsdr_optax(
    model: Any,
    objective: Any,
    parameters: Any,
    param_specs: Any,
    scalar_bounds: Any,
    inner_optimizer: Any,
    inner_steps: int,
    inner_objective: Any,
    spec: Any,
    generations: int,
    population_size: int,
    seed: int,
    strict: bool,
    simulation: Any,
    base_report: Any,
) -> Any:
    """Two-level matrix AGSDR + optax.adam optimization (proxy-scale calibration scaffold).

    Scope: Simulated/proxy readouts for a computational optimization scaffold.
    The inner-loop surrogate gradients use differentiable sigmoid approximations and
    do NOT represent biological learning mechanisms. Final scoring uses the real
    declared objective for selection.

    OUTER LOOP: AGSDR proposes candidate scale values (one per matrix parameter).
    INNER LOOP: Adam refines each candidate on a soft-rate surrogate loss using
                jax.value_and_grad (differentiable sigmoid spike approximation).
                NOTE: Hard spike resets in simulate() create zero-gradient artifacts;
                fallback stochastic steps are injected when gradients flatten.
    FINAL SCORING: Real objective (group_rate_targets) evaluates the refined candidate.
    BEST-STATE MEMORY: Tracks best parameters and loss across all generations.

    Parameters
    ----------
    model : Model
        Starting model.
    objective : Objective
        Real scoring objective (used for final selection).
    parameters : dict
        Full parameters dict (may contain MatrixParameterSpec values).
    param_specs : dict
        Only the MatrixParameterSpec entries.
    scalar_bounds : dict
        Bounds dict for AGSDR proposal (extracted from param_specs).
    inner_optimizer : Any
        Optax optimizer instance (e.g. optax.adam(1e-2)).
    inner_steps : int
        Gradient steps per candidate in the inner loop.
    inner_objective : str or None
        Inner surrogate objective name; None = soft_rate_mse.
    spec : OptimizerSpec
        Resolved AGSDR spec (for alpha/exploration).
    generations, population_size, seed, strict, simulation : ...
        Standard AGSDR parameters.
    base_report : dict
        Pre-built base report dict for the TuneResult summary.

    Returns
    -------
    TuneResult
    """
    import math as _math
    from dataclasses import replace as _replace

    # Guard: require Optax for inner loop
    optax = require_optax()

    try:
        from jaxfne.core import (
            TuneResult,
            MatrixParameterSpec,
            _evaluate_soft_rate_targets,
            _model_with_parameters,
        )
        from jaxfne.io import json_safe
    except ImportError:
        # Fallback: lazy import from current package context
        import importlib
        _core = importlib.import_module("jaxfne.core")
        TuneResult = _core.TuneResult
        MatrixParameterSpec = _core.MatrixParameterSpec
        _evaluate_soft_rate_targets = _core._evaluate_soft_rate_targets
        _model_with_parameters = _core._model_with_parameters
        _io = importlib.import_module("jaxfne.io")
        json_safe = _io.json_safe

    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxfne._model_evaluate import _soft_rate_options
    from jaxfne.emitters import is_placeholder_dense_W

    emitter0 = model.params["emitter"]
    if is_placeholder_dense_W(emitter0.W, emitter0.n_neurons) and "edge_list" in model.params:
        raise ValueError(
            "matrix tune with an inner optimizer refuses a placeholder emitter.W "
            "(recurrent_backend='edge_list'): the refined matrix would be reported as []"
        )
    # MatrixParameterSpec.bounds scale the masked entries of the base W, so the inner loop keeps each
    # masked entry within [lo, hi] times its base value (sign kept) and leaves unmasked entries fixed.
    from jaxfne._model_tune import _mask_for_parameter

    W0 = np.asarray(emitter0.W, dtype=float)
    w_lo = np.full(W0.shape, -np.inf)
    w_hi = np.full(W0.shape, np.inf)
    w_free = np.zeros(W0.shape, dtype=bool)
    for _name, _spec in param_specs.items():
        if not isinstance(_spec, MatrixParameterSpec) or getattr(_spec, "target", "W") != "W":
            continue
        _mask = np.asarray(_mask_for_parameter(model, _name, _spec.mask), dtype=bool)
        _a, _b = float(_spec.bounds[0]) * W0, float(_spec.bounds[1]) * W0
        w_lo[_mask] = np.maximum(w_lo[_mask], np.minimum(_a, _b)[_mask])
        w_hi[_mask] = np.minimum(w_hi[_mask], np.maximum(_a, _b)[_mask])
        w_free |= _mask
    if (w_free & (w_lo > w_hi)).any():
        raise ValueError(
            "declared matrix parameters overlap on entries whose scale bounds have no common value; "
            "the refined W cannot honour every declared pair"
        )
    w_free_flat = jnp.asarray(w_free.reshape(-1))
    w_lo_flat = jnp.asarray(np.where(w_free, w_lo, 0.0).reshape(-1))
    w_hi_flat = jnp.asarray(np.where(w_free, w_hi, 0.0).reshape(-1))

    # Extract group rate targets for inner soft-rate surrogate
    # Try to parse groups and target rates from the objective
    groups_for_inner: dict = {}
    targets_hz_for_inner: dict = {}
    if hasattr(objective, "gates"):
        for gate_spec in objective.gates:
            if isinstance(gate_spec, dict) and "metadata" in gate_spec:
                meta = gate_spec["metadata"]
                if "groups" in meta:
                    groups_for_inner = dict(meta.get("groups", {}))
                    targets_hz_for_inner = dict(meta.get("targets_hz", {}))
                    break

    rate_options = _soft_rate_options(objective)

    def _inner_loss_fn(W_flat: jax.Array, candidate_model: Any) -> jax.Array:
        """Differentiable inner-loop loss using soft rate surrogate.

        Runs a forward pass by extracting V_m from the emitter and computing
        soft-spike approximation.  We approximate V_m by running the model
        and reading the V_m output.
        """
        # We cannot JIT over the full simulation easily, so use V_m from
        # a fast forward pass (no JIT, no spike reset in loss path).
        try:
            # 50 ms of measured time: a declared burn-in comes on top of it.
            fast_ms = rate_options.get("burn_in_ms", 0.0) + 50.0
            fast_sim = _replace(simulation, duration_ms=min(float(simulation.duration_ms), fast_ms))
            sigs = candidate_model.simulate(fast_sim)
            if groups_for_inner:
                loss = _evaluate_soft_rate_targets(
                    V_m=sigs.V_m,
                    groups=groups_for_inner,
                    targets_hz=targets_hz_for_inner,
                    duration_ms=float(fast_sim.duration_ms),
                    dt_ms=float(fast_sim.dt_ms),
                    **rate_options,
                )
            else:
                # Fallback: mean V_m should be near threshold
                loss = jnp.mean(jnp.abs(sigs.V_m - (-45.0)))
        except _CANDIDATE_FAILURES:
            fallback_counts["inner_loop_step_failed"] += 1
            loss = jnp.asarray(float("inf"), dtype=_wdtype_outer)
        return loss

    # AGSDR outer loop setup
    param_names = sorted(scalar_bounds.keys())
    bounds_list = [(float(scalar_bounds[n][0]), float(scalar_bounds[n][1])) for n in param_names]

    # v0.3.17: derive working dtype from bounds to avoid silent float32 downcast.
    _raw_outer = [b[0] for b in bounds_list] + [b[1] for b in bounds_list]
    _inf_outer = jnp.result_type(*_raw_outer) if _raw_outer else jnp.float32
    _wdtype_outer = _inf_outer if jnp.issubdtype(_inf_outer, jnp.floating) else jnp.float32

    lows = jnp.asarray([b[0] for b in bounds_list], dtype=_wdtype_outer)
    highs = jnp.asarray([b[1] for b in bounds_list], dtype=_wdtype_outer)
    center_arr = 0.5 * (lows + highs)

    best_score = float("inf")
    best_parameters: dict = {}
    best_model = model
    generation_records = []
    all_scores = []
    fallback_counts = {
        "inner_loop_step_failed": 0,
        "candidate_refinement_failed": 0,
        "final_scoring_failed": 0,
        "matrix_extraction_failed": 0,
        "diagnostics_failed": 0,
    }

    base_key = jax.random.PRNGKey(int(seed))

    # Pre-generate noise for all generations in one vectorized JAX call
    all_noise = jax.random.normal(
        base_key,
        shape=(int(generations), int(population_size), len(param_names)),
        dtype=_wdtype_outer,
    )

    for gen in range(int(generations)):
        gen_best_score = float("inf")
        gen_best_params: dict = {}

        # Propose AGSDR candidates
        noise = all_noise[gen]
        candidate_matrix = _agsdr_candidates_from_noise(
            center_arr,
            lows,
            highs,
            float(spec.exploration),
            noise,
        )

        for row in range(int(population_size)):
            raw_values = candidate_matrix[row]
            candidate_scalars = {
                name: float(raw_values[idx])
                for idx, name in enumerate(param_names)
            }

            # Build candidate model (outer AGSDR scale)
            candidate_model = _model_with_parameters(model, candidate_scalars, param_specs)

            # INNER LOOP: Adam refinement on soft-rate surrogate
            if inner_steps > 0 and groups_for_inner:
                try:
                    from jaxfne.emitters import is_placeholder_dense_W

                    emitter = candidate_model.params["emitter"]
                    edges = candidate_model.params.get("edge_list")
                    _placeholder_w = (
                        is_placeholder_dense_W(emitter.W, emitter.n_neurons)
                        and edges is not None
                    )
                    if _placeholder_w:
                        w_dtype = edges.weight.dtype if hasattr(edges.weight, "dtype") else _wdtype_outer
                        W_init = jnp.asarray(edges.weight, dtype=w_dtype).reshape(-1)
                        w_shape = edges.weight.shape
                    else:
                        W_init = jnp.asarray(
                            emitter.W,
                            dtype=emitter.W.dtype if hasattr(emitter.W, "dtype") else _wdtype_outer,
                        ).reshape(-1)
                        w_shape = emitter.W.shape

                    opt_state = inner_optimizer.init(W_init)
                    current_W = W_init

                    # Define and JIT compile the gradient function once per candidate to avoid retracing
                    def inner_loss_only(W_flat: jax.Array) -> jax.Array:
                        """Documented public function `inner_loss_only`."""
                        if _placeholder_w:
                            new_weight = W_flat.reshape(w_shape)
                            new_edges = _replace(edges, weight=new_weight)
                            new_params = dict(candidate_model.params)
                            new_params["edge_list"] = new_edges
                        else:
                            new_W = W_flat.reshape(w_shape)
                            new_emitter = _replace(emitter, W=new_W)
                            new_params = dict(candidate_model.params)
                            new_params["emitter"] = new_emitter
                        updated_model = _replace(candidate_model, params=new_params)
                        return _inner_loss_fn(W_flat, updated_model)

                    grad_fn = jax.jit(jax.value_and_grad(inner_loss_only))

                    for inner_step in range(int(inner_steps)):
                        try:
                            loss_val, grads = grad_fn(current_W)

                            # GRADIENT FLATLINE HARDENING: Detect and mitigate zero-gradient artifacts
                            # from hard spike resets that block differentiable path
                            grads_flat = jnp.ravel(grads)
                            is_flatline = jnp.all(jnp.abs(grads_flat) < 1e-7)

                            # Adaptive fallback: inject stochastic step when gradient is flat
                            key_fallback = _fallback_key(base_key, gen, row, inner_step)
                            fallback_grads = jax.tree_util.tree_map(
                                lambda g: jnp.where(
                                    is_flatline,
                                    jax.random.uniform(key_fallback, g.shape, minval=-0.01, maxval=0.01, dtype=g.dtype),
                                    g
                                ) if hasattr(g, "shape") else g,
                                grads
                            )

                            updates, opt_state = inner_optimizer.update(fallback_grads, opt_state)
                            current_W = optax.apply_updates(current_W, updates)
                            # Masked entries stay within their declared scale of the base W;
                            # unmasked entries keep the candidate's value.
                            current_W = jnp.where(
                                w_free_flat,
                                jnp.clip(current_W, w_lo_flat.astype(current_W.dtype), w_hi_flat.astype(current_W.dtype)),
                                W_init,
                            )
                        except _CANDIDATE_FAILURES:
                            fallback_counts["inner_loop_step_failed"] += 1
                            break  # Inner loop failed; use AGSDR candidate as-is

                    # Apply refined weights without restoring permanent dense W storage.
                    refined = current_W.reshape(w_shape)
                    if _placeholder_w:
                        new_params = dict(candidate_model.params)
                        new_params["edge_list"] = _replace(edges, weight=refined)
                        candidate_model = _replace(candidate_model, params=new_params)
                    else:
                        new_emitter = _replace(emitter, W=refined)
                        new_params = dict(candidate_model.params)
                        new_params["emitter"] = new_emitter
                        candidate_model = _replace(candidate_model, params=new_params)
                except _CANDIDATE_FAILURES:
                    fallback_counts["candidate_refinement_failed"] += 1  # Fall back to unrefined AGSDR candidate

            # FINAL SCORING: real objective
            try:
                candidate_signals = candidate_model.simulate(
                    simulation.with_seed(_candidate_sim_seed(seed, gen, row))
                )
                candidate_report = candidate_model.evaluate(candidate_signals, objective, strict=strict)
                score = candidate_report.get("total_loss")
                gates_pass = bool(candidate_report.get("all_gates_pass", False))
                if score is None:
                    score = 0.0 if gates_pass else float("inf")
                score = float(score)
            except _CANDIDATE_FAILURES:
                fallback_counts["final_scoring_failed"] += 1
                score = float("inf")

            all_scores.append(score)

            if score < gen_best_score:
                gen_best_score = score
                gen_best_params = dict(candidate_scalars)

            if score < best_score:
                best_score = score
                # Preserve both scalar proposal values AND matrix parameters
                best_parameters = dict(candidate_scalars)
                # Extract tuned matrices from the refined model for ALL matrix parameters
                for matrix_name in param_specs:
                    param_spec = param_specs[matrix_name]
                    if isinstance(param_spec, MatrixParameterSpec):
                        try:
                            tuned_W = np.asarray(candidate_model.params["emitter"].W, dtype=np.float32)
                            # Convert to JSON-safe nested list
                            best_parameters[matrix_name] = tuned_W.tolist()
                        except (KeyError, AttributeError):
                            # No dense emitter W (edge-list placeholder): keep scalar as placeholder
                            fallback_counts["matrix_extraction_failed"] += 1
                best_model = candidate_model

        # Delta-rule center update
        if gen_best_params:
            gen_best_arr = jnp.asarray(
                [gen_best_params[n] for n in param_names],
                dtype=_wdtype_outer,
            )
            center_arr = jnp.clip(
                center_arr + float(spec.alpha) * (gen_best_arr - center_arr),
                lows,
                highs,
            )

        generation_records.append({
            "generation": int(gen),
            "generation_best_score": gen_best_score,
            "generation_best_parameters": dict(gen_best_params),
            "best_score": best_score,
            "best_parameters": dict(best_parameters),
        })

    inner_meta = "optax_optimizer_object_not_serialized" if inner_optimizer is not None else None

    # Build matrix parameters metadata (compact, no huge arrays in summary)
    matrix_parameters_meta = {}
    for matrix_name in param_specs:
        param_spec = param_specs[matrix_name]
        if isinstance(param_spec, MatrixParameterSpec) and matrix_name in best_parameters:
            try:
                W_values = best_parameters[matrix_name]
                W_array = np.asarray(W_values, dtype=np.float32)
                matrix_parameters_meta[matrix_name] = {
                    "shape": list(W_array.shape),
                    "mask": param_specs[matrix_name].mask,
                    "bounds": list(param_specs[matrix_name].bounds),
                    "finite": bool(np.isfinite(W_array).all()),
                    "min": float(np.min(W_array)) if np.isfinite(W_array).all() else None,
                    "max": float(np.max(W_array)) if np.isfinite(W_array).all() else None,
                    "mean": float(np.mean(W_array)) if np.isfinite(W_array).all() else None,
                    "nonzero": int(np.count_nonzero(W_array)),
                }
            except (AttributeError, KeyError, TypeError, ValueError):
                fallback_counts["diagnostics_failed"] += 1

    _fallback_warnings = [
        f"{count}x {name} (silently degraded to a fallback path, not a raised error)"
        for name, count in fallback_counts.items() if count > 0
    ]

    report = {
        **base_report,
        "same_model_unchanged": False,
        "tuning_status": "matrix_agsdr_optax_v0.0.1",
        "acceptance_decision": "ACCEPT_CANDIDATE" if _math.isfinite(best_score) else "REVISE",
        "best_score": best_score if _math.isfinite(best_score) else None,
        "generation_records": generation_records,
        "all_scores": all_scores,
        "n_candidates_evaluated": len(all_scores),
        "tuning_path": "matrix_two_level_agsdr_adam",
        "inner_optimizer": inner_meta,
        "inner_steps": int(inner_steps),
        "matrix_parameters": matrix_parameters_meta,
        "fallback_counts": dict(fallback_counts),
        "warnings": [
            "two_level_agsdr_adam_is_computational_scaffold_only",
            "inner_soft_rate_surrogate_is_not_biological_truth",
            *_fallback_warnings,
        ],
    }

    return TuneResult(
        best_parameters=best_parameters,
        best_score=float(best_score) if _math.isfinite(best_score) else float("inf"),
        history=generation_records,
        summary=json_safe(report),
        model=best_model,
    )


_SOURCE_SCALE_LINEAR_METRICS = frozenset({"source_proxy_abs_mean"})


def _tune_learning_rate(spec: "OptimizerSpec") -> float:
    """Optax step size for a tune loop: the declared learning_rate, else 1e-2.

    Only None takes the default; 0.0 is a declared value. Zero is refused: a
    zero step returns the initial value as tuned, and a negative step ascends
    the loss.
    """
    if spec.learning_rate is None:
        return 1e-2
    lr = float(spec.learning_rate)
    if not lr > 0.0:
        raise ValueError(
            f"learning_rate must be > 0; got {spec.learning_rate!r}: a zero step "
            "returns the initial value as tuned and a negative step ascends the loss"
        )
    return lr


def _resolve_optax_tx(spec: "OptimizerSpec") -> Any:
    """Resolve an OptimizerSpec to an Optax GradientTransformation."""
    optax = require_optax()
    if getattr(spec, "optax_transform", None) is not None:
        return spec.optax_transform
    lr = _tune_learning_rate(spec)
    if spec.optimizer == "optax_adam":
        return optax.adam(lr)
    if spec.optimizer == "optax_adamw":
        wd = float((spec.metadata or {}).get("weight_decay", 1e-4))
        return optax.adamw(lr, weight_decay=wd)
    return optax.sgd(lr)


def _tune_source_scale_optax(
    model: Any,
    simulation: Any,
    objective: Any,
    spec: Any,
    bounds: tuple,
    n_steps: int,
    seed: int,
    base_report: dict,
) -> Any:
    """Real jax.grad-based tuning loop for the single-scalar source_scale
    parameter (proxy-scale calibration scaffold).

    Scope: source_proxy = source_scale * (current_native + GAIN * spikes) is a
    linear post-processing rescale of already-simulated, frozen arrays -- it
    never crosses the spike/reset boundary, so this loop is genuinely
    differentiable end to end without any surrogate gradient. This is
    deliberately narrower than a general differentiable-tune path: only a
    single loss on a metric that is linear in source_scale (currently just
    source_proxy_abs_mean) is supported. Anything else falls back to the
    existing metadata-only guard in Model.tune() -- this function must only
    be called when that narrow condition is already confirmed by the caller.
    """
    import math as _math

    if int(seed) not in (0, int(simulation.seed)):
        raise ValueError(
            f"source_scale gradient loop reads no seed of its own: seed={seed!r} applies only to the "
            f"default simulation, and this simulation has seed={int(simulation.seed)!r}. Pass seed=0, "
            "or build the simulation with that seed"
        )
    base_report = {**base_report, "seed": int(simulation.seed)}

    require_optax()

    from jaxfne.core import TuneResult, json_safe, _model_with_scalar_parameter

    signals = model.simulate(simulation)
    if signals.field is None or signals.field.source_proxy is None:
        report = {
            **base_report,
            "tuning_status": "differentiable_source_scale_unavailable",
            "acceptance_decision": "REVISE",
            "warnings": ["no_field_output_to_differentiate_through"],
        }
        return TuneResult(best_parameters={}, best_score=float("inf"), history=[], summary=json_safe(report), model=model)

    loss_spec = objective.losses[0]
    target = float(loss_spec["target"])
    weight = float(loss_spec.get("weight", 1.0))

    old_scale = float(jnp.asarray(model.params["emitter"].source_scale))
    if old_scale == 0.0:
        report = {
            **base_report,
            "tuning_status": "differentiable_source_scale_unavailable",
            "acceptance_decision": "REVISE",
            "warnings": ["source_scale_zero_cannot_recover_raw_proxy"],
        }
        return TuneResult(best_parameters={}, best_score=float("inf"), history=[], summary=json_safe(report), model=model)

    raw = jax.lax.stop_gradient(signals.field.source_proxy) / old_scale
    optax = require_optax()

    def loss_fn(scale: jax.Array) -> jax.Array:
        proxy = scale * raw
        value = jnp.mean(jnp.abs(proxy))
        return weight * (value - target) ** 2

    scale = jnp.asarray(old_scale, dtype=raw.dtype)
    tx = _resolve_optax_tx(spec)
    opt_state = tx.init(scale)

    lo, hi = float(bounds[0]), float(bounds[1])
    history = []
    best_scale = float(scale)
    best_loss = float(loss_fn(scale))
    for step in range(int(n_steps)):
        scale_cur = scale
        loss_val, grad = jax.value_and_grad(loss_fn)(scale_cur)
        updates, opt_state = tx.update(grad, opt_state, params=scale_cur)
        scale = optax.apply_updates(scale_cur, updates)
        scale = jnp.clip(scale, lo, hi)
        loss_val = float(loss_val)
        grad_val = float(grad)
        if _math.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_scale = float(scale_cur)
        history.append({
            "step": step,
            "source_scale": float(scale_cur),
            "loss": _math.nan if not _math.isfinite(loss_val) else loss_val,
            "gradient": grad_val,
        })
    final_loss = float(loss_fn(scale))
    if _math.isfinite(final_loss) and final_loss < best_loss:
        best_loss = final_loss
        best_scale = float(scale)

    best_model = _model_with_scalar_parameter(model, "source_scale", best_scale)

    report = {
        **base_report,
        "same_model_unchanged": False,
        "tuning_status": "differentiable_source_scale_loop_v0.1",
        "acceptance_decision": "ACCEPT_CANDIDATE" if _math.isfinite(best_loss) else "REVISE",
        "best_parameter_value": best_scale,
        "best_score": best_loss if _math.isfinite(best_loss) else None,
        "tuning_path": "scalar_differentiable_postprocessing_only",
        "gradient_history": history,
        "warnings": [
            "differentiable_source_scale_is_computational_scaffold_only",
            "gradient_flows_only_through_the_linear_postprocessing_rescale_not_the_spiking_dynamics",
        ],
    }

    return TuneResult(
        best_parameters={"source_scale": best_scale},
        best_score=best_loss,
        history=history,
        summary=json_safe(report),
        model=best_model,
    )


_SCALAR_SOFT_RATE_PARAMETERS = frozenset({"drive_gain", "synaptic_gain", "gAMPA"})


def _run_optax_clipped_loop(
    *,
    loss_fn: Any,
    init_theta: jax.Array,
    lo: Any,
    hi: Any,
    tx: Any,
    n_steps: int,
    scalar: bool = False,
) -> tuple[Any, float, list[dict[str, Any]], int]:
    """Shared clipped Optax value_and_grad loop for scalar and handle soft-rate tuning."""
    import math as _math

    optax = require_optax()
    theta = init_theta
    opt_state = tx.init(theta)
    history: list[dict[str, Any]] = []
    best_theta: Any = float(theta) if scalar else [float(v) for v in theta]
    best_loss = float(loss_fn(theta))
    fallback_count = 0
    val_and_grad = jax.value_and_grad(loss_fn)
    jit_val_grad = jax.jit(val_and_grad)
    use_jit = True
    for step in range(int(n_steps)):
        theta_cur = theta
        try:
            if use_jit:
                try:
                    loss_val, grad = jit_val_grad(theta_cur)
                except (
                    TypeError,
                    jax.errors.JAXTypeError,
                    jax.errors.ConcretizationTypeError,
                    jax.errors.TracerArrayConversionError,
                ):
                    use_jit = False
                    loss_val, grad = val_and_grad(theta_cur)
            else:
                loss_val, grad = val_and_grad(theta_cur)
            loss_val = float(loss_val)
            if scalar:
                grad_val: Any = float(grad)
                grad_norm = grad_val
            else:
                grad_val = jnp.asarray(grad, dtype=theta_cur.dtype)
                grad_norm = float(jnp.sum(jnp.abs(grad_val)))
        except _CANDIDATE_FAILURES:
            fallback_count += 1
            loss_val = float("nan")
            grad_val = None if not scalar else 0.0
            grad_norm = 0.0
        if grad_val is None or grad_norm == 0.0 or not _math.isfinite(grad_norm):
            fallback_count += 1
        else:
            grad_in = jnp.asarray(grad_val, dtype=theta_cur.dtype) if scalar else grad_val
            updates, opt_state = tx.update(grad_in, opt_state, params=theta_cur)
            theta = optax.apply_updates(theta_cur, updates)
            theta = jnp.clip(theta, lo, hi)
        if _math.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_theta = (
                float(theta_cur)
                if scalar
                else [float(v) for v in jnp.asarray(theta_cur).reshape(-1)]
            )
        history.append(
            {
                "step": step,
                "theta": float(theta_cur) if scalar else [float(v) for v in jnp.asarray(theta_cur).reshape(-1)],
                "loss": loss_val,
                "grad_norm": float(grad_norm),
            }
        )
    try:
        final_loss = float(jit_val_grad(theta)[0] if use_jit else loss_fn(theta))
        if _math.isfinite(final_loss) and final_loss < best_loss:
            best_loss = final_loss
            best_theta = (
                float(theta)
                if scalar
                else [float(v) for v in jnp.asarray(theta).reshape(-1)]
            )
    except _CANDIDATE_FAILURES:
        pass
    return best_theta, best_loss, history, fallback_count


def _tune_scalar_soft_rate_optax(
    model: Any,
    simulation: Any,
    objective: Any,
    spec: Any,
    parameter: str,
    bounds: tuple,
    n_steps: int,
    seed: int,
    base_report: dict,
) -> Any:
    """Real jax.grad-based tuning loop for a scalar emitter parameter that
    DOES cross the spike/reset boundary (drive_gain, synaptic_gain, gAMPA),
    unlike _tune_source_scale_optax's pure post-processing case.

    Scope: JAX already differentiates through Model.simulate()'s hard
    jnp.where-based spike-reset dynamics without any custom surrogate
    gradient on the kernel itself (verified empirically: a real nonzero
    gradient flows end-to-end for drive_gain/synaptic_gain/gAMPA). The
    "surrogate" needed is only at the LOSS level -- comparing a continuous
    proxy (V_m via a sigmoid soft-spike approximation, _evaluate_soft_rate_targets,
    already used and tested in _tune_matrix_agsdr_optax's inner loop) rather
    than the discrete spike count, which is what makes the loss landscape
    smooth enough for gradient descent to be useful. No change to
    jaxfne/emitters.py's step kernels was needed or made.

    Only supports a jtfne.rate_targets(...)-built Objective (kind
    "group_rate_targets", groups/targets_hz in objective.gates[0].metadata) --
    anything else falls back to the existing metadata-only stub in Model.tune().
    """
    import math as _math

    if int(seed) not in (0, int(simulation.seed)):
        raise ValueError(
            f"scalar soft-rate gradient loop reads no seed of its own: seed={seed!r} applies only to the "
            f"default simulation, and this simulation has seed={int(simulation.seed)!r}. Pass seed=0, "
            "or build the simulation with that seed"
        )
    base_report = {**base_report, "seed": int(simulation.seed)}

    require_optax()

    from jaxfne.core import TuneResult, json_safe, _model_with_scalar_parameter, _evaluate_soft_rate_targets
    from jaxfne._model_evaluate import _soft_rate_options

    # Edge-list-authoritative models (placeholder emitter.W, topology in
    # params["edge_list"]) scale through host-side numpy in
    # _model_with_scalar_parameter's synaptic_gain/gAMPA branches, which is
    # concrete-only: under jax.value_and_grad it raises a raw
    # ConcretizationTypeError. Refuse explicitly before the gradient loop.
    if parameter in ("synaptic_gain", "gAMPA"):
        from jaxfne.emitters import is_placeholder_dense_W

        emitter = model.params["emitter"]
        if is_placeholder_dense_W(emitter.W, emitter.n_neurons) and "edge_list" in model.params:
            raise ValueError(
                f"Differentiable tuning of {parameter!r} is not supported for "
                "edge_list-authoritative models (placeholder emitter.W): the "
                "edge_list scaling path is concrete-only; use the black-box "
                "tune path instead"
            )

    groups: dict = {}
    targets_hz: dict = {}
    for gate_spec in getattr(objective, "gates", []):
        meta = gate_spec.get("metadata", {}) if isinstance(gate_spec, dict) else {}
        if "groups" in meta and "targets_hz" in meta:
            groups = dict(meta["groups"])
            targets_hz = {k: float(v) for k, v in meta["targets_hz"].items()}
            break

    if not groups or not targets_hz:
        report = {
            **base_report,
            "tuning_status": "differentiable_scalar_soft_rate_unavailable",
            "acceptance_decision": "REVISE",
            "warnings": ["objective_is_not_a_rate_targets_style_group_rate_targets_spec"],
        }
        return TuneResult(best_parameters={}, best_score=float("inf"), history=[], summary=json_safe(report), model=model)

    rate_options = _soft_rate_options(objective)

    def loss_fn(value: jax.Array) -> jax.Array:
        candidate = _model_with_scalar_parameter(model, parameter, value)
        signals = candidate.simulate(simulation)
        return _evaluate_soft_rate_targets(
            V_m=signals.V_m,
            groups=groups,
            targets_hz=targets_hz,
            duration_ms=float(simulation.duration_ms),
            dt_ms=float(simulation.dt_ms),
            **rate_options,
        )

    # The start is 1.0 clipped to the declared bounds (it is returned when no step improves).
    init_value = min(max(1.0, float(bounds[0])), float(bounds[1]))
    value = jnp.asarray(init_value, dtype=jnp.float32)
    tx = _resolve_optax_tx(spec)
    lo, hi = float(bounds[0]), float(bounds[1])
    best_value, best_loss, raw_history, fallback_count = _run_optax_clipped_loop(
        loss_fn=loss_fn,
        init_theta=value,
        lo=lo,
        hi=hi,
        tx=tx,
        n_steps=int(n_steps),
        scalar=True,
    )
    history = [
        {
            "step": item["step"],
            "value": item["theta"],
            "loss": item["loss"],
            "gradient": item["grad_norm"],
        }
        for item in raw_history
    ]

    best_model = _model_with_scalar_parameter(model, parameter, best_value)

    report = {
        **base_report,
        "same_model_unchanged": False,
        "tuning_status": "differentiable_scalar_soft_rate_loop_v0.1",
        "acceptance_decision": "ACCEPT_CANDIDATE" if _math.isfinite(best_loss) else "REVISE",
        "best_parameter_value": best_value,
        "best_score": best_loss if _math.isfinite(best_loss) else None,
        "tuning_path": "scalar_differentiable_soft_rate_surrogate",
        "gradient_history": history,
        "fallback_step_count": fallback_count,
        "warnings": [
            "differentiable_scalar_soft_rate_is_computational_scaffold_only",
            "loss_uses_a_soft_rate_surrogate_from_V_m_not_the_real_declared_objective_metric",
            "inner_soft_rate_surrogate_is_not_biological_truth",
        ],
    }

    return TuneResult(
        best_parameters={parameter: best_value},
        best_score=best_loss if _math.isfinite(best_loss) else float("inf"),
        history=history,
        summary=json_safe(report),
        model=best_model,
    )
