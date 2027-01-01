"""JDNA developmental completion: defaults, K_D sampling, value origins.

TFNE states constraints and may leave quantities open that realization
requires. This module is the single owner of completing them, per
``docs/theory/doctrine/tfne_jdna_boundary.md`` and project source 7 S29.1:

    A (TFNE constraints) + D (rules/defaults) + K_D (development RNG) -> M.

Every completed value carries its origin in
{TFNE-declared, JDNA-derived, JDNA-default, JDNA-sampled}, where "declared"
means stated in the input specification (TFNE constraints, or equivalently
PseudoGenome rules on the genome path).

K_D discipline: callers pass an integer development seed from the K_D domain
(distinct from construction/simulation K_S and optimizer K_A). Keys are
derived by splitting once per completed scope in sorted order; a key is never
reused across scopes. Same seed reproduces the same completion; different
seeds realize different phenotypes within the same constraint bands.

Positions are float32 arrays with documented axes: columns are (x, y, z) in
relative units. Compute in float32 (matching the JAX default); no accumulation
is performed here, so no precision is at stake beyond representation.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import jax
import jax.numpy as jnp

ORIGIN_DECLARED = "TFNE-declared"
ORIGIN_DERIVED = "JDNA-derived"
ORIGIN_DEFAULT = "JDNA-default"
ORIGIN_SAMPLED = "JDNA-sampled"

ORIGINS = frozenset({ORIGIN_DECLARED, ORIGIN_DERIVED, ORIGIN_DEFAULT, ORIGIN_SAMPLED})

#: Provenance label for values rewritten by controlled augmentation
#: (``jaxfne.augment``), not by JDNA completion. Kept outside ``ORIGINS``
#: on purpose: that set is JDNA completion's vocabulary, unchanged here.
ORIGIN_AUGMENTED = "augmented"

#: Provenance label for per-connection values sampled under the augmentation
#: seed ``K_V`` (``jaxfne.augment`` W_0 jitter), distinct from JDNA ``K_D``
#: sampling (``ORIGIN_SAMPLED``). Kept outside ``ORIGINS`` on purpose, like
#: ``ORIGIN_AUGMENTED``: that set is JDNA completion's vocabulary, unchanged here.
ORIGIN_AUGMENT_SAMPLED = "augment-sampled"

#: Default developmental domain per axis: the unit cube in relative units.
DEFAULT_DOMAIN_3D: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (0.0, 1.0),
    (0.0, 1.0),
)

#: Default position distribution when none is declared.
DEFAULT_GEOMETRY_DISTRIBUTION = "uniform"

#: Working precision of realized positions (JAX default; representation only).
POSITIONS_DTYPE = "float32"


@dataclass(frozen=True)
class CompletionRule:
    """One completable quantity: how JDNA resolves it when undeclared."""

    name: str
    policy: str  # "default" | "derive" | "sample" | "required"
    default: Any = None


def _require_policy(rule: CompletionRule) -> None:
    if rule.policy not in ("default", "derive", "sample", "required"):
        raise ValueError(f"unknown completion policy {rule.policy!r}")


#: The canonical defaults table. "required" means the quantity is
#: consequential without a canonical default: JDNA refuses rather than
#: invents. Mechanism kinetics stay "required" by design even though the
#: TFNE mechanism vocabulary has landed (TFNE2-07, resolve_mechanism):
#: JDNA completes structure, not kinetics; tau resolution happens
#: downstream at the tensor bridge into StaticParams.
COMPLETION_RULES: Mapping[str, CompletionRule] = {
    "geometry_distribution": CompletionRule(
        name="geometry_distribution", policy="default", default=DEFAULT_GEOMETRY_DISTRIBUTION
    ),
    "geometry_domain": CompletionRule(
        name="geometry_domain", policy="default", default=DEFAULT_DOMAIN_3D
    ),
    # Cell allocation is never defaulted or sampled: exact integer counts
    # must be derived from declared N/P (largest-remainder), or refused.
    "cell_allocation": CompletionRule(name="cell_allocation", policy="derive"),
    "mechanism_tau_ms": CompletionRule(name="mechanism_tau_ms", policy="required"),
}


def resolve(
    name: str,
    declared: Any = None,
    *,
    derive: Optional[Callable[[], Any]] = None,
    sample: Optional[Callable[[Any], Any]] = None,
    key: Any = None,
) -> tuple[Any, str]:
    """Resolve one completable quantity to (value, origin).

    A declared value always wins (TFNE-declared). Otherwise the quantity's
    rule applies: canonical default, deterministic derivation, K_D sampling,
    or refusal. Unknown quantity names are refused even when declared;
    accepting them would let a misspelled quantity pass as completed while
    downstream ignores it.
    """
    rule = COMPLETION_RULES.get(name)
    if rule is None:
        raise ValueError(
            f"unknown completable quantity {name!r}; JDNA completes only "
            f"declared quantities: {sorted(COMPLETION_RULES)}"
        )
    if declared is not None:
        return declared, ORIGIN_DECLARED
    _require_policy(rule)
    if rule.policy == "default":
        return rule.default, ORIGIN_DEFAULT
    if rule.policy == "derive":
        if derive is None:
            raise ValueError(
                f"{name!r} must be derived from another constraint, "
                "but no derive function was given"
            )
        return derive(), ORIGIN_DERIVED
    if rule.policy == "sample":
        if sample is None or key is None:
            raise ValueError(
                f"{name!r} is stochastic: it requires a sample function and an explicit K_D key"
            )
        return sample(key), ORIGIN_SAMPLED
    raise ValueError(
        f"{name!r} is required but has no canonical default; refusing "
        "rather than inventing a consequential value"
    )


def _is_bool_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    dtype = getattr(value, "dtype", None)
    return dtype is not None and getattr(dtype, "kind", None) == "b"


def _validate_finite_bound(name: str, value: Any) -> float:
    if _is_bool_scalar(value) or isinstance(value, (str, bytes, bytearray, complex)):
        raise ValueError(f"geometry bound {name} must be a finite real scalar, got {value!r}")
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", None) not in ("i", "u", "f"):
        raise ValueError(f"geometry bound {name} must be a finite real scalar, got dtype {dtype}")
    if hasattr(value, "ndim") and value.ndim != 0:
        raise ValueError(
            f"geometry bound {name} must be a finite real scalar, got shape {tuple(value.shape)}"
        )
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"geometry bound {name} must be a finite real scalar, got {value!r}"
        ) from exc
    if not math.isfinite(fv):
        raise ValueError(f"geometry bound {name} must be finite, got {value!r}")
    return fv


def _validate_int(name: str, value: Any, *, min_value: Optional[int] = None) -> int:
    if _is_bool_scalar(value):
        raise ValueError(f"{name} must be an int, not bool")
    if isinstance(value, (float, complex, str, bytes, bytearray)):
        raise ValueError(f"{name} must be an int, got {value!r}")
    dtype = getattr(value, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", None) not in ("i", "u"):
        raise ValueError(f"{name} must be an int, got dtype {dtype}")
    if hasattr(value, "ndim") and value.ndim != 0:
        raise ValueError(f"{name} must be a scalar int, got shape {tuple(value.shape)}")
    if not isinstance(value, numbers.Integral) and dtype is None:
        raise ValueError(f"{name} must be an int, got {value!r}")
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an int, got {value!r}") from exc
    if iv != value:
        raise ValueError(f"{name} must be an int, got {value!r}")
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return iv


def _make_prng_key(seed: Any) -> Any:
    seed_int = _validate_int("seed", seed)
    try:
        return jax.random.PRNGKey(seed_int)
    except OverflowError as exc:
        raise ValueError(f"seed out of range for PRNGKey: {seed!r}") from exc


def _axis_range(declared: Mapping[str, Any], axis: str) -> tuple[float, float]:
    """Resolve one axis domain: declared pair, default pair, or refusal."""
    lo_key, hi_key = f"{axis}0", f"{axis}1"
    range_key = f"{axis}_range"
    raw_range = declared.get(range_key)
    lo = declared.get(lo_key)
    hi = declared.get(hi_key)
    if raw_range is not None and (lo is not None or hi is not None):
        raise ValueError(
            f"conflicting {axis} domain specifies both {range_key} and "
            f"{lo_key}/{hi_key}; declare one form only"
        )
    if raw_range is not None:
        if isinstance(raw_range, (str, bytes, bytearray)) or not isinstance(raw_range, Sequence) or len(raw_range) != 2:
            raise ValueError(
                f"{range_key} must be a 2-element sequence of finite bounds, got {raw_range!r}"
            )
        lo_f = _validate_finite_bound(f"{range_key}[0]", raw_range[0])
        hi_f = _validate_finite_bound(f"{range_key}[1]", raw_range[1])
        return lo_f, hi_f
    if lo is not None and hi is not None:
        return _validate_finite_bound(lo_key, lo), _validate_finite_bound(hi_key, hi)
    if lo is None and hi is None:
        return DEFAULT_DOMAIN_3D["xyz".index(axis)]
    raise ValueError(
        f"partial {axis} domain declares only one bound "
        f"({lo_key}={lo!r}, {hi_key}={hi!r}); a half-domain cannot be "
        "honoured exactly, so it is refused rather than half-defaulted"
    )


def _validate_f32_domain(axis: str, lo: float, hi: float) -> tuple[float, float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"non-finite {axis} domain [{lo!r}, {hi!r}]")
    lo_f32 = float(jnp.asarray(lo, dtype=jnp.float32))
    hi_f32 = float(jnp.asarray(hi, dtype=jnp.float32))
    if not (math.isfinite(lo_f32) and math.isfinite(hi_f32)):
        raise ValueError(f"{axis} domain [{lo!r}, {hi!r}] overflows float32")
    span_f32 = float(jnp.float32(hi_f32) - jnp.float32(lo_f32))
    if not math.isfinite(span_f32):
        raise ValueError(f"{axis} domain span [{lo_f32!r}, {hi_f32!r}] overflows float32")
    if not hi_f32 > lo_f32:
        raise ValueError(f"degenerate {axis} domain [{lo}, {hi}]; bounds must order in float32")
    return lo_f32, hi_f32


#: Keys a declared geometry body may carry; any other key is refused.
_GEOMETRY_KEYS = frozenset(
    {"distribution"} | {f"{ax}{suffix}" for ax in "xyz" for suffix in ("0", "1", "_range")}
)


def _realize_geometry_with_key(
    declared: Optional[Mapping[str, Any]], n: int, key: Any
) -> tuple[Any, dict[str, str]]:
    if declared is None:
        body: Mapping[str, Any] = {}
    elif isinstance(declared, Mapping):
        body = declared
    else:
        raise ValueError(f"declared geometry must be a mapping or None, got {type(declared).__name__}")
    unknown = sorted(str(k) for k in body if k not in _GEOMETRY_KEYS)
    if unknown:
        raise ValueError(
            f"unknown geometry key(s) {unknown}; JDNA honours only "
            f"{sorted(_GEOMETRY_KEYS)}, and any other key would default its axis silently"
        )
    n_int = _validate_int("n", n, min_value=0)
    distribution, dist_origin = resolve("geometry_distribution", body.get("distribution"))
    if distribution != "uniform":
        raise ValueError(
            f"unsupported geometry distribution {distribution!r}; only "
            "'uniform' can be honoured exactly"
        )
    domain: list[tuple[float, float]] = []
    origins: dict[str, str] = {"distribution": dist_origin}
    for axis in "xyz":
        lo, hi = _axis_range(body, axis)
        lo_f32, hi_f32 = _validate_f32_domain(axis, lo, hi)
        domain.append((lo_f32, hi_f32))
        # An explicit None bound is absent, so the axis is labelled default, as _axis_range treats it.
        if (body.get(axis + "0") is not None and body.get(axis + "1") is not None) or (
            body.get(axis + "_range") is not None
        ):
            origins[axis] = ORIGIN_DECLARED
        else:
            origins[axis] = ORIGIN_DEFAULT
    keys = jax.random.split(key, 3)
    cols = [
        jax.random.uniform(
            keys[i], shape=(n_int,), minval=domain[i][0], maxval=domain[i][1], dtype=jnp.float32
        )
        for i in range(3)
    ]
    positions = jnp.stack(cols, axis=1).reshape((n_int, 3))
    origins["positions"] = ORIGIN_SAMPLED
    return positions, origins


def realize_geometry(
    declared: Optional[Mapping[str, Any]], n: int, seed: int
) -> tuple[Any, dict[str, str]]:
    """Realize positions for `n` neurons under K_D.

    `declared` is the TFNE `G` body (possibly empty): per-axis bounds as
    `{ax}0`/`{ax}1` (or `{ax}_range` pairs) plus an optional `distribution`.
    Missing axes fall back to the unit interval (JDNA-default); a declared
    axis is obeyed (TFNE-declared); a half-declared axis is refused. Only
    `uniform` sampling is supported; any other declared distribution is
    refused rather than silently uniformed.

    Returns `(positions, origins)` with positions a float32 `(n, 3)` array
    of `(x, y, z)` columns and origins per axis/distribution/positions.
    `n == 0` yields an empty `(0, 3)` array deterministically.
    """
    n_int = _validate_int("n", n, min_value=0)
    key = _make_prng_key(seed)
    return _realize_geometry_with_key(declared, n_int, key)


def complete_tfne(realization: Any, seed: int) -> dict[str, Any]:
    """Complete a TFNE realization's per-leaf geometry under K_D.

    Reads each realized leaf's neuron count from `I["neuron_paths"]` and its
    declared `G` body from `s["geometry"]`; realizes positions per leaf with
    one split of the development key each, in sorted leaf order. The input
    realization is never mutated; the TFNE bridge is untouched; this is the
    JDNA-side path that owns coordinates.

    Returns `{"positions", "origins", "seed", "domain"}` with positions and
    origins keyed by leaf path.
    """
    seed_int = _validate_int("seed", seed)
    master = _make_prng_key(seed_int)
    paths: list[str] = list(realization.I["neuron_paths"])
    counts: dict[str, int] = {}
    for path in paths:
        counts[path] = counts.get(path, 0) + 1
    leaves = sorted(counts)
    leaf_keys = jax.random.split(master, len(leaves)) if leaves else ()
    positions: dict[str, Any] = {}
    origins: dict[str, Any] = {}
    raw_geometry = realization.s.get("geometry")
    if raw_geometry is None:
        geometry: Mapping[str, Any] = {}
    elif isinstance(raw_geometry, Mapping):
        geometry = raw_geometry
    else:
        raise ValueError(
            f"realization.s['geometry'] must be a mapping or None, got {type(raw_geometry).__name__}"
        )
    absent = sorted(str(k) for k in geometry if k not in counts)
    if absent:
        raise ValueError(
            f"declared geometry for leaf {absent} has no realized neurons "
            f"(realized leaves: {leaves}); refusing rather than dropping it silently"
        )
    for leaf, leaf_key in zip(leaves, leaf_keys):
        pos, org = _realize_geometry_with_key(geometry.get(leaf), counts[leaf], leaf_key)
        positions[leaf] = pos
        origins[leaf] = org
    return {"positions": positions, "origins": origins, "seed": seed_int, "domain": "K_D"}
