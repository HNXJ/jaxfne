"""Optimization sub-package namespace for jaxfne.

Exposes specialized Stochastic Delta Rule and stochastic gradient descent optimization steps.

NAMING COLLISION WARNING: ``SDRState``/``GSDRState``/``AGSDRState`` exported
here (from ``.sdr``/``.gsdr``/``.agsdr``) are UNRELATED to the similarly-named
``_TransformSDRState``/``_TransformGSDRState``/``_TransformAGSDRState``
classes defined privately in ``jaxfne.optim.core`` and used by the real
``sdr_transform``/``gsdr_transform``/``agsdr_transform`` Optax-integrated
factories (also exported here). Same bare concept name, two independent
implementations -- see ``jaxfne/optim/core.py``'s own comment above
``_TransformSDRState`` for the full explanation, and each ``step_*_transform``
function's docstring for which implementation is actually on
``Model.tune()``'s call path.

AGSDR surface classification (0.4.17 semantic contract -- single source of
truth; mirrored in ``tests/test_agsdr_classification.py``):
``AGSDR_SURFACE_CLASSIFICATION`` below maps every AGSDR-labelled public
surface to CANONICAL / EXPERIMENTAL / COMPATIBILITY / HYBRID / TUTORIAL. Canonical
meaning: AGSDR = Adaptive Genetic Stochastic Delta Rule. Do not collapse
these distinctions in docs, tests, or API descriptions.
"""
from __future__ import annotations

AGSDR_SURFACE_CLASSIFICATION: dict[str, str] = {
    # CANONICAL -- the AGSDR algorithm as implemented in jaxfne.optim.core:
    # multi-parameter engine `_run_agsdr_optimization_loop` (population +
    # delta-rule center update + elitist anchor). This is the only engine
    # that is the canonical AGSDR.
    "agsdr": "CANONICAL",
    "AGSDROptimizerSpec": "CANONICAL",
    "OptimizerSpec": "CANONICAL",
    "_resolve_optimizer": "CANONICAL",
    "_run_agsdr_optimization_loop": "CANONICAL",
    "_agsdr_candidates_from_noise": "CANONICAL",
    # COMPATIBILITY -- legacy single-parameter two-phase shrinking-radius
    # search. Related to but NOT equivalent to the canonical multi-parameter
    # engine (fixed center, no population, no delta-rule update); preserved
    # for the legacy `tune(parameter=..., bounds=...)` API and old notebooks.
    "propose_blackbox_candidates": "COMPATIBILITY",
    # HYBRID -- matrix/two-level path: canonical AGSDR outer proposals with an
    # inner Optax (Adam) refinement surrogate. NOT mathematically identical to
    # canonical AGSDR; classified as hybrid, reachable via
    # `agsdr(parameters={...: MatrixParameterSpec}, inner_optimizer=...)`.
    "_tune_matrix_agsdr_optax": "HYBRID",
    # HYBRID -- Suite No. 2 two-level variant: AGSDR outer proposals + inner
    # Adam refinement (vis/report surfaces use the same classification).
    "suite2_tune_noise_agsdr_adam": "HYBRID",
    "agsdr_rate_tuning_panel_grid": "TUTORIAL",  # visualization helper; not an optimizer
    # CANONICAL -- Optax-compliant nested AGSDR (upstreamed from jomission-agsdr)
    "agsdr_optax_transform": "CANONICAL",
    "AGSDRStatsState": "CANONICAL",
    # EXPERIMENTAL -- Optax-integrated GradientTransformation variant, NOT on
    # Model.tune's path, exercised only by tests.
    "agsdr_transform": "EXPERIMENTAL",
    # COMPATIBILITY -- retained for old notebooks/tests; NOT canonical.
    "AGSDR": "COMPATIBILITY",  # v0.0.4 legacy metadata adapter
    "AGSDRState": "COMPATIBILITY",  # documented misnomer: plain-GD step state
    "step_agsdr_transform": "COMPATIBILITY",  # documented misnomer: plain GD
    # TUTORIAL -- scaffold-level variant, explicitly not canonical AGSDR.
    "tune_laminar_agsdr": "TUTORIAL",
}

from .base import BaseSDRState
from .agsdr import AGSDRState, AGSDRStatsState, agsdr_optax_transform, step_agsdr_transform
from .bounds import apply_parameter_constraints, enforce_parameter_bounds
from .gsdr import GSDRState, step_gsdr_transform
from .gsgd import GSGDState, step_gsgd_transform
from .manifests import serialize_optimization_manifest
from .sdr import SDRState, step_sdr_transform
from .core import (
    AGSDR,
    AGSDROptimizerSpec,
    OptimizerSpec,
    agsdr,
    agsdr_transform,
    gsdr,
    gsdr_transform,
    gsgd,
    optax_adam,
    optax_adamw,
    optax_sgd,
    random_search,
    require_optax,
    sdr_transform,
    _agsdr_candidates_from_noise,
    propose_blackbox_candidates,
    _run_agsdr_optimization_loop,
    _quadratic_target_loss,
    quadratic_target_loss_grad,
    _resolve_optimizer,
    _tune_matrix_agsdr_optax,
    _tune_source_scale_optax,
    _tune_scalar_soft_rate_optax,
)
from .handles import tune_handles

__all__ = [
    "step_agsdr_transform",
    "step_gsdr_transform",
    "step_sdr_transform",
    "step_gsgd_transform",
    "apply_parameter_constraints",
    "enforce_parameter_bounds",
    "serialize_optimization_manifest",
    "BaseSDRState",
    "AGSDRState",
    "AGSDRStatsState",
    "GSDRState",
    "SDRState",
    "GSGDState",
    "AGSDR",
    "AGSDROptimizerSpec",
    "OptimizerSpec",
    "agsdr",
    "agsdr_optax_transform",
    "agsdr_transform",
    "gsdr",
    "gsdr_transform",
    "gsgd",
    "optax_adam",
    "optax_adamw",
    "optax_sgd",
    "random_search",
    "require_optax",
    "sdr_transform",
    "propose_blackbox_candidates",
    "quadratic_target_loss_grad",
]
# NOTE: _agsdr_candidates_from_noise, _run_agsdr_optimization_loop,
# _quadratic_target_loss, _resolve_optimizer, _tune_matrix_agsdr_optax are
# intentionally imported above but NOT in __all__ -- they are internal
# helpers (leading underscore = not part of the public API contract), still
# directly importable (e.g. `from jaxfne.optim import _resolve_optimizer`,
# used by core.py and tests/test_v0317_dtype_invariants.py) but excluded
# from `from jaxfne.optim import *` and from being advertised as stable
# public surface.
