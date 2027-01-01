"""Configuration: the declarative TFNE model-declaration object.

Split out of ``jaxfne/core.py`` (slice 3 of the core.py monolith split, see
``docs/v047_refactor_audit.md``). ``jaxfne/core.py`` re-exports every symbol
here for backward compatibility -- import from ``jaxfne.core``, not this
module, unless you are working on core.py itself.

``Configuration`` is purely declarative: its methods record metadata, they
do not touch dynamics. ``construct()``/``Model`` (still in core.py) consume
it one-directionally -- nothing here calls back into ``Model`` or
``construct()``. A handful of module-level helpers (``_default_operator_status``,
``_counts_from_fractions``) are also used by group-1 connectivity code that
remains in core.py; core.py imports them back from here rather than
duplicating them.
"""

from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence

from .io import config_hash
from ._runtime_config import RuntimeConfig, _validate_fixed_in_degree_value, is_real_scalar


def _is_non_bool_integral(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _require_non_bool_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    if not _is_non_bool_integral(value):
        raise ValueError(f"{label} must be a non-bool integer; got {value!r}")
    out = int(value)
    if min_value is not None and out < min_value:
        if min_value == 1:
            raise ValueError(f"{label} must be positive (>= 1); got {value!r}")
        if min_value == 0:
            raise ValueError(f"{label} must be non-negative (>= 0); got {value!r}")
        raise ValueError(f"{label} must be >= {min_value}; got {value!r}")
    return out


def _require_finite_real(
    value: Any,
    label: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: float | None = None,
) -> float:
    if not is_real_scalar(value):
        raise ValueError(f"{label} must be a finite real number; got {value!r}")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{label} must be a finite real number; got {value!r}") from None
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite; got {value!r}")
    if min_value is not None and out < min_value:
        if min_value == 0.0:
            raise ValueError(f"{label} must be non-negative (>= {min_value}); got {value!r}")
        raise ValueError(f"{label} must be >= {min_value}; got {value!r}")
    if strict_min is not None and out <= strict_min:
        if strict_min == 0.0:
            raise ValueError(f"{label} must be positive (> {strict_min}); got {value!r}")
        raise ValueError(f"{label} must be > {strict_min}; got {value!r}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{label} must be <= {max_value}; got {value!r}")
    return out


def _check_str_key_collisions(mapping: Mapping[Any, Any], label: str) -> None:
    seen: dict[str, Any] = {}
    for key in mapping:
        skey = str(key)
        if skey in seen:
            raise ValueError(
                f"{label} has colliding stringified keys: {seen[skey]!r} and {key!r} both map to {skey!r}"
            )
        seen[skey] = key


def _require_pair_bounds(
    value: Any,
    label: str,
    *,
    strict: bool = False,
) -> tuple[float, float]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a 2-element sequence (low, high); got {value!r}")
    if len(value) != 2:
        raise ValueError(f"{label} must have exactly 2 elements (low, high); got {value!r}")
    lo = _require_finite_real(value[0], f"{label}[0]")
    hi = _require_finite_real(value[1], f"{label}[1]")
    if strict and lo >= hi:
        raise ValueError(f"{label} requires low < high; got ({lo!r}, {hi!r})")
    if not strict and lo > hi:
        raise ValueError(f"{label} reversed: low {lo} > high {hi}")
    return (lo, hi)


def _default_operator_status() -> dict[str, str]:
    return {
        "E_theta": "prototype_api",
        "S_WDR": "prototype_api",
        "C_mu_nu": "not_implemented",
        "Q_eta_alpha": "prototype_api",
        "F_field": "prototype_api",
        "P_probe": "prototype_api",
        "A_objective": "prototype_api",
        "O_optimizer": "prototype_api",
        "C_constraints": "prototype_api",
    }


def _circuit_json_safe(value: Any, path: str) -> Any:
    """Recursively validate and return a strict-JSON-safe copy of a declaration.

    Used by the v0.3.28 circuit/training declaration methods. Raises ``ValueError``
    on non-finite numbers (NaN/Inf) or unsupported types so non-serializable
    declarations fail loudly at declaration time rather than at manifest export.
    ``bool`` is checked before ``int`` because ``bool`` is an ``int`` subclass.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value at {path}: {value!r}")
        return float(value)
    if isinstance(value, Mapping):
        _check_str_key_collisions(value, path)
        return {str(k): _circuit_json_safe(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_circuit_json_safe(v, f"{path}[{i}]") for i, v in enumerate(value)]
    raise ValueError(f"non-JSON-safe value at {path}: {type(value).__name__}")


def _default_metadata() -> dict[str, Any]:
    return {
        "claim_level": "computational_scaffold",
        "source_calibration_status": "uncalibrated_izhikevich_native_current",
        "source_projection_mode": "proxy_no_field_solve",
        "source_decomposition": "proxy_reduced_emitter",
        "boundary_condition": "mean_zero_neumann",
        "gauge": "mean_zero",
        "csd_sign_convention": "positive_equals_extracellular_source",
        "field_solver_status": "linear_solver",
        "field_claim_level": "proxy_readout",
        "physical_amplitude_calibrated": False,
        "manifest_schema_version": "0.0.4",
        "operator_status": _default_operator_status(),
        # Suite No. 2 truth gates; always present so validation passes regardless
        # of which subset of chainable methods the caller uses.
        "connectivity_status": "declared_metadata_proxy",
        "geometry_mode": "declared_metadata_not_solved_3d_pde_grid",
    }


# Conservative claim defaults. Public metadata merges cannot escalate these.
_ALLOWED_CLAIM_LEVELS = frozenset({"computational_scaffold"})
_ALLOWED_FIELD_CLAIM_LEVELS = frozenset({"proxy_readout"})
_ALLOWED_FIELD_SOLVER_STATUS = frozenset(
    {
        "linear_solver",
        "not_computed",
        "experimental_pde_solver",
        "pde_solver",  # reserved token; amplitude still forced False
    }
)


def clamp_truth_gate_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a copy of ``metadata`` with non-escalatable truth gates pinned.

    Forces ``physical_amplitude_calibrated=False``, pins ``claim_level`` and
    ``field_claim_level`` to scaffold/proxy defaults when missing or escalated,
    and coerces unknown ``field_solver_status`` values to ``linear_solver``.
    Does not mutate the input mapping.
    """
    out = dict(metadata or {})
    claim = out.get("claim_level", "computational_scaffold")
    if claim not in _ALLOWED_CLAIM_LEVELS:
        out["claim_level"] = "computational_scaffold"
    else:
        out["claim_level"] = str(claim)

    field_claim = out.get("field_claim_level", "proxy_readout")
    if field_claim not in _ALLOWED_FIELD_CLAIM_LEVELS:
        out["field_claim_level"] = "proxy_readout"
    else:
        out["field_claim_level"] = str(field_claim)

    solver = out.get("field_solver_status", "linear_solver")
    if solver not in _ALLOWED_FIELD_SOLVER_STATUS:
        out["field_solver_status"] = "linear_solver"
    else:
        out["field_solver_status"] = str(solver)

    out["physical_amplitude_calibrated"] = False
    return out


def _counts_from_fractions(total: int, fractions: Mapping[str, float]) -> dict[str, int]:
    total = _require_non_bool_int(total, f"network(n={total!r})", min_value=0)
    _check_str_key_collisions(fractions, "network(cell_types=...)")
    if total == 0:
        return {str(k): 0 for k in fractions}
    if not fractions:
        raise ValueError(
            f"network(cell_types={fractions!r}) fractions must not be empty; "
            "pass at least one cell-type fraction such as {'E': 1.0}"
        )
    items = [
        (
            str(k),
            _require_finite_real(
                v,
                f"network(cell_types={fractions!r}) fractions",
            ),
        )
        for k, v in fractions.items()
    ]
    if any(v < 0.0 for _, v in items):
        raise ValueError(
            f"network(cell_types={fractions!r}) fractions must be finite and non-negative (>= 0)"
        )
    mass = sum(v for _, v in items)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(
            f"network(cell_types={fractions!r}) fractions must have finite positive total mass (> 0)"
        )
    normalized = [(k, v / mass) for k, v in items]
    last_pos_idx = max(idx for idx, (_, frac) in enumerate(normalized) if frac > 0.0)
    counts: dict[str, int] = {}
    remaining = total
    for idx, (key, frac) in enumerate(normalized):
        if frac == 0.0:
            count = 0
        elif idx == last_pos_idx:
            count = remaining
        else:
            count = int(round(total * frac))
            count = max(0, min(count, remaining))
        counts[key] = count
        remaining -= count
    return counts


def check_n_contacts(value: Any, where: str) -> int:
    """Return ``value`` as an int >= 2 (the laminar readout's contact count) or refuse it."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 2:
        raise ValueError(f"{where}: n_contacts must be >= 2 and an int; got {value!r}")
    return int(value)


# Declarative keys and the only values the implementation realizes (H1, human decision
# 2026-09-27). The field is the laminar proxy: a density-preserving Gaussian projection
# (width 0.10) onto contacts at linspace(0, 1, n_contacts); boundary/gauge are the
# canonical labels of that proxy. Unlisted keys have no consumer and are refused.
_FIELD_REALIZED: dict[str, tuple] = {
    "domain": ("laminar_column",),
    "conductivity": ("proxy",),
    "boundary": ("mean_zero_neumann", "declared_proxy"),
    "gauge": ("mean_zero",),
    "kind": ("laminar_proxy",),
}
_FIELD_LABELS = {"name"}
_POISSON_KEYS = {"solver", "conductivity", "n_bins"}  # opt-in experimental_poisson_1d accessory
_PROBE_LABELS = {"name", "modes", "kind", "mode", "operator_status", "field_solver_status",
                 "physical_amplitude_calibrated", "n_contacts"}
_PROBE_WIDTH = 0.10


def _refuse_unrealized(method: str, key: str, value: Any, realized: Sequence[Any]) -> None:
    if value not in realized:
        raise ValueError(
            f"{method}({key}={value!r}) is not realized: the implementation realizes "
            f"{key} in {list(realized)} only"
        )


def _validate_config_in_degree(name: str, in_degree: Any) -> "int | None":
    """Validate a ``connections()`` exact fixed ``in_degree`` (or pass None through).

    None = undeclared = the density path; a declared value must be a
    positive integer (bools, non-integral numbers and values < 1 are
    refused, never coerced).
    """
    return _validate_fixed_in_degree_value(f"connection {name!r}", in_degree)


def _check_field_kwargs(kwargs: Mapping[str, Any]) -> None:
    solver = kwargs.get("solver")
    if solver is not None:
        _refuse_unrealized("field", "solver", solver, ("experimental_poisson_1d",))
        # simulate() swallows solver errors (opt-in diagnostic), so bad inputs are refused here.
        cond = kwargs.get("conductivity", 1.0)
        if not is_real_scalar(cond) or not (math.isfinite(cond) and cond > 0):
            raise ValueError(f"field(conductivity={cond!r}): the Poisson diagnostic needs a finite conductivity > 0")
        n_bins = kwargs.get("n_bins", 2)
        if isinstance(n_bins, bool) or not isinstance(n_bins, numbers.Integral) or n_bins < 2:
            raise ValueError(f"field(n_bins={n_bins!r}): the Poisson diagnostic needs an int n_bins >= 2")
    for key, value in kwargs.items():
        if key == "solver" or (solver is not None and key in _POISSON_KEYS):
            continue
        if key in _FIELD_REALIZED:
            _refuse_unrealized("field", key, value, _FIELD_REALIZED[key])
        elif key not in _FIELD_LABELS:
            raise ValueError(f"field({key}=...) has no consumer; supported keys: "
                             f"{sorted({*_FIELD_REALIZED, *_FIELD_LABELS, *_POISSON_KEYS})}")


def poisson_signature(spec: Mapping[str, Any], n_contacts: int) -> tuple[Any, float, int]:
    """What simulate solves for a Poisson field declaration (defaults: conductivity 1.0, n_bins = n_contacts)."""
    return spec.get("solver"), float(spec.get("conductivity", 1.0)), int(spec.get("n_bins", n_contacts))


def _real_baseline(method: str, value: Any) -> float:
    if not is_real_scalar(value) or not math.isfinite(value):
        raise ValueError(f"{method}(relative_baseline={value!r}) is not realized: it takes a finite real number")
    return float(value)


# Keys of connectivity() that construct reads, and route labels nothing reads that
# stay labels (agent decision 2026-09-27); any other key is refused.
_CONNECTIVITY_READ_KEYS = frozenset({
    "p_connect", "within_area", "within_gain", "recurrent", "edge_seed", "tcm_v1_6pop",
    "feedforward_gain", "feedback_gain",
})
_CONNECTIVITY_LABEL_KEYS = frozenset({
    "feedforward", "feedback", "kind", "mode", "e_to_all", "i_to_all",
    "excitatory_to_inhibitory", "inhibitory_to_excitatory",
})


def _check_edge_seed(value: Any) -> None:
    """Refuse a ``connectivity(edge_seed=)`` value that is not an int seed."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f"connectivity(edge_seed={value!r}) is not realized: it takes an int seed or None"
        )


def edge_seed_from_metadata(metadata: Mapping[str, Any]) -> int:
    """Seed for connectivity edge sampling: ``metadata["connectivity"]["edge_seed"]``.

    Returns the declared ``edge_seed`` when set, else the runtime seed
    (``metadata["seed"]``). Positions, random v0 and canonical biophysics
    keep the runtime seed -- only edge draws read this.
    """
    connectivity = metadata.get("connectivity", {}) or {}
    edge_seed = connectivity.get("edge_seed", None)
    if edge_seed is None:
        return int(metadata.get("seed", 0) or 0)
    _check_edge_seed(edge_seed)  # metadata set without connectivity() skips the declaration check
    return int(edge_seed)


def _check_cell_type_fractions(fractions: Mapping[str, Any]) -> dict[str, float]:
    """Return ``fractions`` as floats; refuse an empty map, a bool, non-real, non-finite or
    negative value, colliding stringified keys, and non-finite or zero total mass."""
    if not fractions:
        raise ValueError("cell type fractions must not be empty")
    _check_str_key_collisions(fractions, "cell type fractions")
    clean: dict[str, float] = {}
    for key, value in fractions.items():
        clean[str(key)] = _require_finite_real(
            value,
            f"cell type fraction for {key!r}",
            min_value=0.0,
        )
    mass = sum(clean.values())
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("cell type fractions must have finite positive total mass")
    return clean


def _validate_layer_cell_types(
    layer_cell_types: Mapping[Any, Mapping[Any, Any]],
    label: str,
) -> dict[str, dict[str, float]]:
    if not isinstance(layer_cell_types, Mapping):
        raise ValueError(f"{label} must be a mapping; got {type(layer_cell_types).__name__}")
    _check_str_key_collisions(layer_cell_types, label)
    out: dict[str, dict[str, float]] = {}
    for layer, fracs in layer_cell_types.items():
        if not isinstance(fracs, Mapping):
            raise ValueError(
                f"{label}[{layer!r}] must be a mapping; got {type(fracs).__name__}"
            )
        out[str(layer)] = _check_cell_type_fractions(fracs)
    return out


def _check_probe_kwargs(kwargs: Mapping[str, Any]) -> None:
    n = check_n_contacts(kwargs.get("n_contacts", 16), "probe")
    depths = [i / (n - 1) for i in range(n)]
    for key, value in kwargs.items():
        if key in _PROBE_LABELS:
            continue
        if key == "width":
            _refuse_unrealized("probe", key, value, (_PROBE_WIDTH,))
        elif key in ("contact_depths", "position"):
            if value is None:
                continue
            if isinstance(value, (str, bytes, bytearray, Mapping)):
                raise ValueError(f"probe({key}={value!r}) is not realized: contacts sit at "
                                 f"linspace(0, 1, n_contacts={n})")
            try:
                raw_values = list(value)
            except TypeError:
                raise ValueError(f"probe({key}={value!r}) is not realized: contacts sit at "
                                 f"linspace(0, 1, n_contacts={n})") from None
            given: list[float] = []
            for v in raw_values:
                if not is_real_scalar(v):
                    raise ValueError(
                        f"probe({key}={value!r}) is not realized: contact values must be "
                        f"finite real numbers at linspace(0, 1, n_contacts={n})"
                    )
                try:
                    fv = float(v)
                except (OverflowError, TypeError, ValueError):
                    raise ValueError(
                        f"probe({key}={value!r}) is not realized: contact values must be "
                        f"finite real numbers at linspace(0, 1, n_contacts={n})"
                    ) from None
                given.append(fv)
            if len(given) != n or any((not math.isfinite(a)) or abs(a - b) > 1e-9 for a, b in zip(given, depths)):
                raise ValueError(f"probe({key}={value!r}) is not realized: contacts sit at "
                                 f"linspace(0, 1, n_contacts={n})")
        elif key in ("reference", "filter_spec"):
            _refuse_unrealized("probe", key, value, (None, "none"))
        else:
            raise ValueError(f"probe({key}=...) has no consumer; supported keys: "
                             f"{sorted({*_PROBE_LABELS, 'width', 'contact_depths', 'position', 'reference', 'filter_spec'})}")


_EMITTER_KEYS = (
    "family", "preset", "homeostatic_ei_rules", "homeostatic_ei_bound_mode",
    "homeostatic_ei_x_min", "homeostatic_ei_x_max",
    "adex_decay", "adex_step_order", "izhikevich_update_order",
    "jansen_rit_params", "jansen_rit_drive",
)
_ADEX_DECAYS = ("exp", "euler")
_ADEX_STEP_ORDERS = ("default", "brian2")
_IZHIKEVICH_UPDATE_ORDERS = ("default", "net_m")
# construct reads name, n and cell_types; kind is a label; p_connect is checked against the
# route's connectivity; layers come from column(). column()/cell_types() build _BUILT_NETWORK_KINDS.
_NETWORK_KEYS = ("name", "n", "cell_types", "kind", "p_connect", "layers")
_BUILT_NETWORK_KINDS = ("multi_column", "configured")
# Keys of Configuration.runtime() that simulate(model) maps onto a RuntimeConfig; seed/dt_ms/
# duration_ms are inherited by simulate(model), canonical_biophysics/random_v0 are read by construct.
RUNTIME_METADATA_KEYS = (
    "dtype", "recurrent_backend", "jit", "vmap", "backend", "synaptic_kernel", "precision",
    "device_type", "enable_homeostasis", "homeostasis_params", "enable_hdp", "hdp_params",
)
_RUNTIME_KEYS = (*RUNTIME_METADATA_KEYS, "seed", "dt_ms", "duration_ms", "canonical_biophysics", "random_v0")


def emitter_signature(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The part of an emitter declaration construct reads (``preset`` is a label)."""
    return {**{k: v for k, v in spec.items() if k != "preset"}, "family": spec.get("family") or "izhikevich"}


def check_emitter_conflict(first: Mapping[str, Any], later: Mapping[str, Any]) -> None:
    """Refuse a later emitter declaration that construct, which reads the first only, would drop."""
    if emitter_signature(later) != emitter_signature(first):
        raise ValueError(
            f"emitter({dict(later)!r}) is not realized: construct builds the first emitter "
            f"{dict(first)!r} only. probes()/set_probes() insert the default izhikevich emitter "
            "when none is declared, so declare the emitter before them."
        )


def _reject_retired_like(value: Any) -> None:
    """Reject the retired ``*_like`` probe vocabulary in favor of ``*_proxy``.

    The ``lfp_like``/``csd_like``/``eeg_like``/``meg_like`` naming is fully
    retired (no aliases): proxy readouts carry the ``*_proxy`` suffix only.
    """
    items = value if isinstance(value, (list, tuple)) else [value]
    for item in items:
        if isinstance(item, str) and item.lower().endswith("_like"):
            proxy = item[: -len("_like")] + "_proxy"
            raise ValueError(
                f"Probe kind/mode {item!r} uses the retired `*_like` vocabulary; "
                f"use {proxy!r} instead. `*_like` names are no longer accepted."
            )


class _ProbeDeclarations(list):
    """List-like probe declaration container that also supports ``cfg.probes(...)``.

    ``Configuration`` historically exposes ``cfg.probes`` as a list of probe
    declaration dictionaries.  Suite No. 2 needs the more compact grammar
    ``cfg = cfg.probes([...])``.  A callable list preserves the old read path
    while adding the verb-like write path without renaming the public field.
    """

    def __init__(
        self,
        values: Sequence[Mapping[str, Any]] | None = None,
        owner: "Configuration | None" = None,
    ):
        super().__init__(dict(v) for v in (values or ()))
        self._owner = owner

    def bind(self, owner: "Configuration") -> "_ProbeDeclarations":
        """Documented public function `bind`."""
        return _ProbeDeclarations(self, owner=owner)

    def __call__(
        self,
        modes: Sequence[str],
        *,
        name: str = "multimodal_probe",
        n_contacts: int | None = None,
        ensure_defaults: bool = True,
        **kwargs: Any,
    ) -> "Configuration":
        """Declare multimodal proxy probe modes through the Suite No. 2 DSL.

        Parameters
        ----------
        modes:
            Probe/readout mode labels.  They remain declarative labels and are
            not upgraded to physical sensor claims.
        name:
            Probe declaration name.
        n_contacts:
            Optional number of laminar contacts.  When omitted, the existing
            construct-time default is preserved.
        ensure_defaults:
            If true, add the canonical Izhikevich emitter and laminar proxy
            field declarations when they are absent.
        **kwargs:
            Additional probe metadata, for example ``contact_depths`` or
            ``claim_level``.
        """
        cfg = self._owner
        if cfg is None:
            raise TypeError(
                "Detached probe declarations cannot be called as a Configuration facade."
            )
        return cfg._with_probe_modes(
            modes=modes,
            name=name,
            n_contacts=n_contacts,
            ensure_defaults=ensure_defaults,
            **kwargs,
        )


@dataclass(frozen=True)
class Configuration:
    """Declarative TFNE model configuration.

    It is the anatomical/model declaration, not the compiled model.  Methods
    return new objects, making the public API friendly while keeping mutation
    out of the construction path.
    """

    networks: list[dict[str, Any]] = field(default_factory=list)
    emitters: list[dict[str, Any]] = field(default_factory=list)
    fields: list[dict[str, Any]] = field(default_factory=list)
    probes: list[dict[str, Any]] = field(default_factory=_ProbeDeclarations)
    metadata: dict[str, Any] = field(default_factory=_default_metadata)

    def __post_init__(self) -> None:
        """Normalize mutable containers after dataclass construction.

        The public object is frozen, but the fields are list/dict shaped for
        backwards compatibility.  We defensively copy declarations so method
        chaining does not leak mutable state across configurations, and we bind
        the probe list proxy so ``cfg.probes([...])`` works while
        ``len(cfg.probes)`` and ``cfg.probes[0]`` continue to work.
        """
        object.__setattr__(self, "networks", [dict(v) for v in self.networks])
        object.__setattr__(self, "emitters", [dict(v) for v in self.emitters])
        object.__setattr__(self, "fields", [dict(v) for v in self.fields])
        object.__setattr__(self, "metadata", dict(self.metadata))
        if self.metadata.get("recurrent_backend") is not None:
            from ._runtime_config import check_recurrent_backend

            check_recurrent_backend(self.metadata["recurrent_backend"])
        probe_decls = self.probes
        if not isinstance(probe_decls, _ProbeDeclarations) or probe_decls._owner is not self:
            object.__setattr__(self, "probes", _ProbeDeclarations(probe_decls, owner=self))

    def network(self, **kwargs: Any) -> "Configuration":
        """Attach network metadata to the configuration.

        construct reads ``name``, ``n`` and ``cell_types``; ``kind`` is a label.
        construct checks ``p_connect`` without reading it: the plain route
        builds dense connectivity, so it takes 1.0; the population route reads
        ``connectivity(p_connect=)``, which it must equal. ``layers`` come from
        ``column()``. construct builds the
        first network only, and ``column()``/``cell_types()`` also fill that
        slot, so declare ``network()`` once, before them; an identical repeat is
        accepted.

        Returns
        -------
        Configuration
            Updated configuration.
        """
        unknown = sorted(set(kwargs) - set(_NETWORK_KEYS))
        if unknown:
            raise ValueError(f"network({unknown[0]}=...) has no consumer; supported keys: {list(_NETWORK_KEYS)}")
        if kwargs.get("layers"):
            raise ValueError(f"network(layers={kwargs['layers']!r}) is not realized: layers come from column()")
        if kwargs.get("kind") in _BUILT_NETWORK_KINDS:
            raise ValueError(
                f"network(kind={kwargs['kind']!r}) is not realized: that kind marks the network "
                "column()/cell_types() build, and column() replaces it; declare columns with column()"
            )
        if self.networks and dict(kwargs) == self.networks[0]:
            return self
        if self.networks:
            raise ValueError(
                f"network({dict(kwargs)!r}) is not realized: construct builds the first network "
                f"{self.networks[0].get('name', 'unnamed')!r} only; declare network() once, before "
                "column() or cell_types()"
            )
        return replace(self, networks=[*self.networks, dict(kwargs)])

    def emitter(self, **kwargs: Any) -> "Configuration":
        """Attach emitter metadata to the configuration.

        Keyword arguments describe the emitter family and parameters.
        The ``family`` key selects the emitter kernel at build time.

        ``preset`` selects no parameters; construct realizes the ``cortical_eig``
        Izhikevich set, so that is the only accepted preset. construct builds the
        first emitter only: a later declaration must repeat it.

        Returns
        -------
        Configuration
            Updated configuration.
        """
        unknown = sorted(set(kwargs) - set(_EMITTER_KEYS))
        if unknown:
            raise ValueError(f"emitter({unknown[0]}=...) has no consumer; supported keys: {list(_EMITTER_KEYS)}")
        if kwargs.get("preset") is not None:
            _refuse_unrealized("emitter", "preset", kwargs["preset"], ("cortical_eig",))
        rule_keys = sorted(k for k in kwargs if k.startswith("homeostatic_ei_"))
        if rule_keys and kwargs.get("family") != "homeostatic_ei":
            raise ValueError(
                f"emitter({rule_keys[0]}=...) is not realized for family={kwargs.get('family')!r}: "
                "construct reads it for family='homeostatic_ei' only"
            )
        adex_keys = sorted(k for k in kwargs if k.startswith("adex_"))
        if adex_keys and kwargs.get("family") not in ("adex", "adex2comp"):
            raise ValueError(
                f"emitter({adex_keys[0]}=...) is not realized for family={kwargs.get('family')!r}: "
                "construct reads it for family='adex' or 'adex2comp' only"
            )
        if kwargs.get("adex_decay") is not None:
            _refuse_unrealized("emitter", "adex_decay", kwargs["adex_decay"], _ADEX_DECAYS)
        if kwargs.get("adex_step_order") is not None:
            _refuse_unrealized("emitter", "adex_step_order", kwargs["adex_step_order"], _ADEX_STEP_ORDERS)
        jr_keys = sorted(k for k in kwargs if k.startswith("jansen_rit_"))
        if jr_keys and kwargs.get("family") != "jansen_rit":
            raise ValueError(
                f"emitter({jr_keys[0]}=...) is not realized for family={kwargs.get('family')!r}: "
                "construct reads it for family='jansen_rit' only"
            )
        izhi_keys = sorted(k for k in kwargs if k.startswith("izhikevich_"))
        if izhi_keys and kwargs.get("family") not in ("izhikevich", None):
            raise ValueError(
                f"emitter({izhi_keys[0]}=...) is not realized for family={kwargs.get('family')!r}: "
                "construct reads it for family='izhikevich' only "
                "(or an undeclared family, which defaults to izhikevich)"
            )
        if kwargs.get("izhikevich_update_order") is not None:
            _refuse_unrealized("emitter", "izhikevich_update_order",
                               kwargs["izhikevich_update_order"], _IZHIKEVICH_UPDATE_ORDERS)
        if self.emitters:
            check_emitter_conflict(self.emitters[0], kwargs)
        return replace(self, emitters=[*self.emitters, dict(kwargs)])

    def field(self, **kwargs: Any) -> "Configuration":
        """Attach field metadata to the configuration.

        Describes source-to-field projection settings. Current implementation
        is a laminar proxy; no PDE field solver is invoked. Each key accepts only
        the value the proxy realizes (``domain="laminar_column"``,
        ``conductivity="proxy"``, ``boundary="mean_zero_neumann"`` or
        ``"declared_proxy"``, ``gauge="mean_zero"``); ``solver=
        "experimental_poisson_1d"`` (with ``conductivity``/``n_bins``) adds the
        opt-in final-timestep Poisson diagnostic. simulate runs the first Poisson
        declaration only; construct refuses a later one that solves differently
        (``n_bins`` defaults to the probe's ``n_contacts``).

        Returns
        -------
        Configuration
            Updated configuration.
        """
        _check_field_kwargs(kwargs)
        return replace(self, fields=[*self.fields, dict(kwargs)])

    def probe(self, **kwargs: Any) -> "Configuration":
        """Attach probe metadata to the configuration.

        The ``n_contacts`` key sets the number of recording contacts.
        Minimum is 2; default is 16. Contacts sit at ``linspace(0, 1,
        n_contacts)`` with projection width 0.10 and no reference or filter;
        ``width``/``contact_depths``/``position``/``reference``/``filter_spec``
        accept only those realized values.

        Returns
        -------
        Configuration
            Updated configuration.
        """
        for _key in ("kind", "mode", "modes"):
            if _key in kwargs:
                _reject_retired_like(kwargs[_key])
        _check_probe_kwargs(kwargs)
        return replace(self, probes=[*self.probes, dict(kwargs)])

    def update_metadata(self, **kwargs: Any) -> "Configuration":
        """Merge keyword arguments into configuration metadata.

        Use for administrative tags. Keys are stored without the checks that
        ``runtime()`` and the declaration methods apply; a key nothing reads
        stays a tag. ``recurrent_backend`` is checked on every configuration
        (``"auto"``, ``"dense"`` or ``"edge_list"``). Truth-gate fields
        (``claim_level``, ``field_claim_level``, ``field_solver_status``,
        ``physical_amplitude_calibrated``) are clamped after merge so callers
        cannot escalate claim surfaces via this API.

        Returns
        -------
        Configuration
            Updated configuration.
        """
        metadata = dict(self.metadata)
        metadata.update(kwargs)
        return replace(self, metadata=clamp_truth_gate_metadata(metadata))

    # ------------------------------------------------------------------
    # Suite No. 2 compact DSL facade.
    # These methods are thin, public, backwards-compatible wrappers over the
    # existing explicit declaration grammar.  They do not introduce stronger
    # biological or physical claims; they only make common tutorial declarations
    # more legible.
    # ------------------------------------------------------------------

    def runtime(self, **kwargs: Any) -> "Configuration":
        """Set runtime/simulation metadata in chainable configuration form.

        This intentionally maps to :meth:`update_metadata` rather than creating
        a compiled :class:`RuntimeConfig`; the compiled runtime remains a
        simulation-time object.  Typical keys include ``seed``, ``dtype``,
        ``duration_ms``, and ``dt_ms``; a key nothing reads is refused.
        """
        unknown = sorted(set(kwargs) - set(_RUNTIME_KEYS))
        if unknown:
            raise ValueError(f"runtime({unknown[0]}=...) has no consumer; supported keys: {sorted(_RUNTIME_KEYS)}")
        return self.update_metadata(**kwargs)  # __post_init__ validates recurrent_backend

    def set_runtime(self, **kwargs: Any) -> "Configuration":
        """Backward-compatible alias for :meth:`runtime`."""
        return self.runtime(**kwargs)

    def column(self, name: str, layers: Sequence[str], n: int) -> "Configuration":
        """Declare one cortical column and update the unified constructable network.

        Multiple column declarations are accumulated in ``metadata["columns"]``.
        For the current jaxfne construct path, the columns are represented as one
        unified ``multi_column`` network with explicit offsets.  This preserves
        compatibility with the existing source-to-field core while keeping V1/PFC
        bookkeeping available in manifests and tutorial diagnostics.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("column name must be a non-empty string")
        if isinstance(layers, (str, bytes)):
            raise ValueError("column layers must be a sequence of layer labels, not a bare string")
        layers_list = [str(layer) for layer in layers]
        if not layers_list:
            raise ValueError("column layers must contain at least one layer label")
        n_int = _require_non_bool_int(n, "column n", min_value=1)
        # column() rebuilds networks[0] from the columns; a network() declaration would be dropped.
        if self.networks and self.networks[0].get("kind") not in ("multi_column", "configured"):
            raise ValueError(
                f"column({name!r}) is not realized together with network({self.networks[0]!r}): "
                "column() replaces that network; declare the network with columns or network(), "
                "one of them"
            )

        metadata = dict(self.metadata)
        columns = [dict(col) for col in metadata.get("columns", [])]
        if any(col.get("name") == name for col in columns):
            raise ValueError(f"duplicate column name: {name!r}")

        start_index = sum(int(col["n"]) for col in columns)
        column_decl = {
            "name": name,
            "layers": layers_list,
            "n": n_int,
            "start_index": start_index,
            "stop_index": start_index + n_int,
        }
        columns.append(column_decl)
        total_n = sum(int(col["n"]) for col in columns)
        metadata["columns"] = columns
        metadata["column_names"] = [col["name"] for col in columns]
        metadata["column_count"] = len(columns)
        metadata.setdefault("layout_mode", "unified_multi_column_vertical_slice")
        metadata.setdefault("dx_mm", 0.010)
        metadata.setdefault("dy_mm", 0.010)
        metadata.setdefault("dz_mm", 0.010)
        metadata.setdefault("geometry_mode", "declared_metadata_not_solved_3d_pde_grid")
        metadata.setdefault("physical_amplitude_calibrated", False)

        cell_type_fractions = metadata.get("cell_types", {"E": 0.8, "PV": 0.1, "SST": 0.1})
        networks = [
            {
                "name": "_".join(col["name"] for col in columns) + "_motif",
                "kind": "multi_column",
                "n": total_n,
                "columns": columns,
                "layers": sorted({layer for col in columns for layer in col["layers"]}),
                "cell_types": dict(cell_type_fractions),
            }
        ]
        return replace(self, metadata=metadata, networks=networks)

    def add_column(self, name: str, layers: Sequence[str], n: int) -> "Configuration":
        """Backward-compatible alias for :meth:`column`."""
        return self.column(name=name, layers=layers, n=n)

    def geometry(
        self,
        *,
        layer_thickness: Mapping[str, float] | None = None,
        layer_cell_types: Mapping[str, Mapping[str, float]] | None = None,
    ) -> "Configuration":
        """Declare laminar geometry from per-layer *thickness* (relative depth).

        Thicknesses are normalized and accumulated into ``(z_min, z_max)`` depth
        intervals (z = 0 at the pia/top, z = 1 at the white-matter/bottom), then
        stored as ``layer_fractions``.  This is the ergonomic front-end for
        :meth:`layer_fractions`: you give thicknesses, not cumulative intervals.

        Geometry (where a layer sits / how thick it is) is intentionally
        independent of population (:meth:`population`, how many neurons a layer
        gets).  ``layer_cell_types`` is optional and only written when provided,
        so a prior :meth:`cell_types`/:meth:`area_layer_cell_types` is preserved.
        """
        if layer_thickness is None:
            layer_thickness = {
                "L1": 0.10,
                "L2": 0.15,
                "L3": 0.15,
                "L4": 0.10,
                "L5": 0.30,
                "L6": 0.20,
            }
        _check_str_key_collisions(layer_thickness, "layer_thickness")
        layers = [str(k) for k in layer_thickness]
        if not layers:
            raise ValueError("layer_thickness must not be empty")
        values = [
            _require_finite_real(layer_thickness[k], f"layer thickness for {k!r}", strict_min=0.0)
            for k in layer_thickness
        ]
        total = sum(values)
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("layer thicknesses must have finite positive total")
        fractions: dict[str, tuple[float, float]] = {}
        z = 0.0
        for layer, value in zip(layers, values):
            dz = value / total
            fractions[layer] = (z, min(1.0, z + dz))
            z += dz
        metadata = dict(self.metadata)
        metadata["layer_fractions"] = {k: list(v) for k, v in fractions.items()}
        metadata["layer_thickness"] = dict(zip(layers, values))
        if layer_cell_types is not None:
            metadata["layer_cell_types"] = _validate_layer_cell_types(
                layer_cell_types, "layer_cell_types"
            )
        return replace(self, metadata=metadata)

    def population(
        self,
        N: int,
        neurons: Mapping[str, float],
        *,
        name: str = "V1",
        layers: Sequence[str] | None = None,
    ) -> "Configuration":
        """Declare a column's neuron population: total ``N`` + per-layer budget.

        ``neurons`` maps each layer to its share of the total (any positive
        scale: counts like ``{"L2": 250}`` or fractions like ``{"L2": 0.25}``;
        they are normalized).  Keys must be names in ``layers`` and every layer needs
        a share; anything else is refused.  Allocation uses the same largest-remainder rule as
        cell-type allocation, so per-layer integer counts sum exactly to ``N``.

        Changing the whole column size is a single edit to ``N``; the per-layer
        proportions stay fixed.  Per-area populations differ by calling
        ``population(...)`` once per area with distinct ``name`` and ``N``; each
        area's proportions are stored under ``area_layer_count_frac[name]``.
        """
        n_int = _require_non_bool_int(N, "population N", min_value=1)
        if not neurons:
            raise ValueError("neurons map must not be empty")
        _check_str_key_collisions(neurons, "population neurons")
        frac: dict[str, float] = {}
        for key, value in neurons.items():
            frac[str(key)] = _require_finite_real(
                value, f"neuron share for {key!r}", min_value=0.0
            )
        total_frac = sum(frac.values())
        if not math.isfinite(total_frac) or total_frac <= 0.0:
            raise ValueError("neurons map must have finite positive total")
        if layers is None:
            layers = list(frac.keys())
        elif isinstance(layers, (str, bytes)):
            raise ValueError("population layers must be a sequence of layer labels, not a bare string")
        layers_list = [str(layer) for layer in layers]
        unknown = [key for key in frac if key not in layers_list]
        if unknown:
            raise ValueError(
                f"neuron share keys {unknown!r} are not layers of this population; "
                f"valid layers are {layers_list!r}"
            )
        omitted = [layer for layer in layers_list if layer not in frac]
        if omitted:
            raise ValueError(
                f"layers {omitted!r} have no share in neurons=; give every layer a share (0 for none)"
            )

        metadata = dict(self.metadata)
        per_area = dict(metadata.get("area_layer_count_frac", {}))
        per_area[name] = dict(frac)
        metadata["area_layer_count_frac"] = per_area
        metadata.setdefault("layer_count_frac", dict(frac))
        cfg = replace(self, metadata=metadata)
        return cfg.column(name=name, layers=layers_list, n=n_int)

    def cell_types(self, fractions: Mapping[str, float]) -> "Configuration":
        """Set cell-type fractions for the current configuration.

        Fractions are copied into metadata and into the constructable unified
        network.  The method rejects non-real, negative, non-finite, or zero-total
        maps but does not silently normalize values; the manifest should preserve
        exactly what the user declared.
        """
        clean = _check_cell_type_fractions(fractions)

        metadata = dict(self.metadata)
        metadata["cell_types"] = clean
        networks = [dict(net) for net in self.networks]
        if networks:
            networks[0] = dict(networks[0], cell_types=clean)
        else:
            columns = metadata.get("columns", [])
            if columns:
                total_n = sum(int(col["n"]) for col in columns)
                if total_n == 0:
                    raise ValueError(
                        "cell_types(...) with non-empty columns summing to 0 "
                        f"({[(col.get('name'), col.get('n')) for col in columns]!r}): "
                        "declare column populations before cell_types, or fix column sizes."
                    )
            else:
                total_n = 100
            networks = [
                {
                    "name": "configured_network",
                    "kind": "configured",
                    "n": total_n,
                    "cell_types": clean,
                }
            ]
        return replace(self, metadata=metadata, networks=networks)

    def set_cell_types(self, fractions: Mapping[str, float]) -> "Configuration":
        """Backward-compatible alias for :meth:`cell_types`."""
        return self.cell_types(fractions)

    def connectivity(self, **kwargs: Any) -> "Configuration":
        """Attach declared connectivity metadata without overclaiming dynamics.

        Current construct-time dynamics still use the package's existing network
        generator.  These declarations are exported so tutorials and future
        kernels can distinguish feedforward/feedback bookkeeping from the actual
        proxy simulation path.

        construct reads ``p_connect``, ``within_area``, ``within_gain``,
        ``recurrent``, ``edge_seed``, ``tcm_v1_6pop``, ``feedforward_gain`` and
        ``feedback_gain``; the route labels ``feedforward``, ``feedback``, ``kind``,
        ``mode``, ``e_to_all``, ``i_to_all``, ``excitatory_to_inhibitory`` and
        ``inhibitory_to_excitatory`` are recorded only. Any other key is refused.
        """
        for key in kwargs:
            if key not in _CONNECTIVITY_READ_KEYS and key not in _CONNECTIVITY_LABEL_KEYS:
                hint = (" connectivity_mode is top-level metadata: update_metadata(connectivity_mode=...)."
                        if key == "connectivity_mode" else "")
                raise ValueError(
                    f"connectivity({key}=...) is not realized: construct reads "
                    f"{sorted(_CONNECTIVITY_READ_KEYS)}; {sorted(_CONNECTIVITY_LABEL_KEYS)} are "
                    f"kept as labels.{hint}"
                )
        # Within-area edges are uniform random (dense at p_connect=1) and recurrent.
        if "within_area" in kwargs:
            _refuse_unrealized("connectivity", "within_area", kwargs["within_area"], ("all_to_all_uniform_random",))
        if "recurrent" in kwargs:
            _refuse_unrealized("connectivity", "recurrent", kwargs["recurrent"], (True,))
        if "edge_seed" in kwargs:
            _check_edge_seed(kwargs["edge_seed"])
        metadata = dict(self.metadata)
        connectivity = dict(metadata.get("connectivity", {}))
        connectivity.update(kwargs)
        metadata["connectivity"] = connectivity
        metadata.setdefault("connectivity_status", "declared_metadata_proxy")
        networks = [dict(net) for net in self.networks]
        if networks:
            networks[0] = dict(networks[0], connectivity=connectivity)
        return replace(self, metadata=metadata, networks=networks)

    def set_connectivity(self, **kwargs: Any) -> "Configuration":
        """Backward-compatible alias for :meth:`connectivity`."""
        return self.connectivity(**kwargs)

    def plasticity(self, relative_baseline: float = 1.0, **kwargs: Any) -> "Configuration":
        """Declare a plasticity baseline in chainable configuration form (declaration only).

        ``relative_baseline=1.0`` is the identity/neutral setting and is purely
        declarative: it does not change ``simulate()`` output. The STDP weight-
        update kernel (``update_stdp_weights_jax``) runs only through the
        separate ``run_stdp_stream`` path, so ``Model.simulate()`` would ignore
        any other baseline or rule parameter; those are refused. The record in
        ``metadata["plasticity"]`` is visible in ``manifest()``.
        """
        _refuse_unrealized("plasticity", "relative_baseline", _real_baseline("plasticity", relative_baseline), (1.0,))
        if kwargs:
            raise ValueError(
                f"plasticity({sorted(kwargs)[0]}=...) has no consumer: simulate() runs no plasticity "
                "kernel; use jtfne.run_stdp_stream for STDP"
            )
        spec = {
            "relative_baseline": float(relative_baseline),
            **dict(kwargs),
            "status": "declared_not_wired_to_simulate",
        }
        return self.update_metadata(plasticity=spec)

    def homeostasis(self, relative_baseline: float = 1.0, **kwargs: Any) -> "Configuration":
        """Declare a homeostasis baseline in chainable configuration form.

        ``relative_baseline=1.0`` is the identity/neutral setting: it leaves
        ``RuntimeConfig.enable_homeostasis=False`` (today's default; unchanged
        ``simulate()`` output) rather than enabling the kernel with a zeroed
        gain, so no new code path runs at baseline. Deviating from ``1.0``
        (or passing any ``homeostasis_params`` override, e.g. ``k_gain=``,
        ``r_star=``) resolves ``k_gain = relative_baseline - 1.0`` (overridable
        via an explicit ``k_gain=`` kwarg) and enables the existing per-neuron
        homeostatic feedback kernel via ``metadata["enable_homeostasis"]`` /
        ``metadata["homeostasis_params"]``, consumed by ``simulate()`` through
        ``_runtime_config_from_metadata``.
        """
        rb = _real_baseline("homeostasis", relative_baseline)
        spec = {"relative_baseline": rb, **dict(kwargs)}
        metadata = dict(self.metadata)
        metadata["homeostasis"] = spec
        active = rb != 1.0 or bool(kwargs)
        metadata["enable_homeostasis"] = active
        if active:
            params = dict(RuntimeConfig().homeostasis_params)
            params["k_gain"] = rb - 1.0
            params.update(kwargs)
            metadata["homeostasis_params"] = params
        else:
            metadata.pop("homeostasis_params", None)
        return replace(self, metadata=metadata)

    def hdp(self, relative_baseline: float = 1.0, **kwargs: Any) -> "Configuration":
        """Declare an HDP (Hidden-state Dependent Plasticity) baseline, mirroring
        :meth:`homeostasis`.

        ``relative_baseline=1.0`` is the identity/neutral setting: it leaves
        ``RuntimeConfig.enable_hdp=False`` (unchanged ``simulate()`` output).
        Deviating from ``1.0`` (or passing any ``hdp_params`` override, e.g.
        ``K_HDP=``, ``alpha=``) resolves ``K_HDP = relative_baseline - 1.0``
        (overridable via an explicit ``K_HDP=`` kwarg) and enables the HDP
        kernel via ``metadata["enable_hdp"]`` / ``metadata["hdp_params"]``,
        consumed by ``simulate()`` through ``_runtime_config_from_metadata``.
        Mutually exclusive with :meth:`homeostasis` at the ``RuntimeConfig``
        level (enforced in ``RuntimeConfig.__post_init__``).
        """
        rb = _real_baseline("hdp", relative_baseline)
        spec = {"relative_baseline": rb, **dict(kwargs)}
        metadata = dict(self.metadata)
        metadata["hdp"] = spec
        active = rb != 1.0 or bool(kwargs)
        metadata["enable_hdp"] = active
        if active:
            params = dict(RuntimeConfig().hdp_params)
            params["K_HDP"] = rb - 1.0
            params.update(kwargs)
            metadata["hdp_params"] = params
        else:
            metadata.pop("hdp_params", None)
        return replace(self, metadata=metadata)

    # ------------------------------------------------------------------
    # v0.3.28 completion: declarative circuit/training ownership.
    #
    # These methods are DECLARATION-ONLY. They record JSON-safe specs under
    # ``metadata["circuit"]`` / ``metadata["training"]`` for a future
    # connectivity compiler (v0.3.30) to consume. They deliberately do NOT
    # compile edges, change simulation numerics, build dense matrices, trigger
    # JIT, import optional dependencies, or claim biological/physical validity.
    # Each declaration carries an explicit status so nothing reads as compiled,
    # applied, or optimized yet.
    # ------------------------------------------------------------------
    def cell_params(
        self, selector: Mapping[str, Any], params: Mapping[str, Any]
    ) -> "Configuration":
        """Override per-neuron parameters for neurons matching a ``cell_type``
        and/or ``layer`` selector; applied at ``construct()``. A value
        is a scalar for every matched neuron or a list with one value per matched neuron, in
        neuron-index order (a length mismatch is refused). ``v0`` (initial membrane potential)
        and ``u0`` (initial recovery variable) declare the initial state; a declared ``v0``
        needs ``runtime(random_v0=False)``, since the default random initial potential would
        overwrite it. An undeclared ``u0`` is ``b * v0`` per neuron, from the realized ``b`` and
        ``v0`` (P-048); a declared ``u0`` wins. The Izhikevich keys (``a``, ``b``, ``c``,
        ``d``, ``drive``, ``v0``, ``u0``) run on the Izhikevich route; the AdEx keys (the
        ``jaxfne.emitters_adex`` table: ``C_pF``, ``gL_nS``, ``EL_mV``, ``VT_mV``,
        ``Delta_mV``, ``Vreset_mV``, ``tauw_ms``, ``a_nS``, ``b_pA``, ``Tref_ms``,
        ``Vpeak_mV``) run on the ``adex`` route, one scalar per cell type. Each route
        refuses the other's keys at ``construct()``."""
        from .emitters_adex2comp import _ADEX2COMP_PARAM_FIELDS

        allowed = {"a", "b", "c", "d", "drive", "v0", "u0"} | set(_ADEX2COMP_PARAM_FIELDS)
        bad_sel = sorted(set(selector) - {"cell_type", "layer"})
        bad_par = sorted(set(params) - allowed)
        if bad_sel or bad_par:
            raise ValueError(
                f"cell_params: unsupported selector keys {bad_sel} / parameter keys {bad_par}; "
                "selectors: cell_type, layer; parameters: a, b, c, d, drive, v0, u0, "
                f"{', '.join(_ADEX2COMP_PARAM_FIELDS)}"
            )
        entry = {
            "selector": _circuit_json_safe(dict(selector), "cell_params.selector"),
            "params": _circuit_json_safe(dict(params), "cell_params.params"),
            "status": "declared_not_compiled",
        }
        return self._append_circuit("cell_params", entry, dedup_name=False)

    def mechanisms(
        self, *, name: str, kind: str, params: Optional[Mapping[str, Any]] = None, **extra: Any
    ) -> "Configuration":
        """Declare a named mechanism spec (declaration only; not compiled)."""
        if not name:
            raise ValueError("mechanism requires a non-empty name")
        entry = {
            "name": str(name),
            "kind": str(kind),
            "params": _circuit_json_safe(dict(params or {}), "mechanisms.params"),
            **_circuit_json_safe(dict(extra), "mechanisms.extra"),
            "status": "declared_not_compiled",
        }
        return self._append_circuit("mechanisms", entry, dedup_name=True)

    def connections(
        self,
        *,
        name: str,
        source: Mapping[str, Any],
        target: Mapping[str, Any],
        probability: Optional[float] = None,
        weight: Optional[float] = None,
        sign: Optional[str] = None,
        mechanism: Optional[str] = None,
        plasticity: Optional[Mapping[str, Any]] = None,
        control_key: Optional[str] = None,
        max_in_degree: Optional[int] = None,
        in_degree: Optional[int] = None,
        spatial_sigma: Optional[float] = None,
        spatial_radius: Optional[float] = None,
        delay_ms: Optional[float] = None,
        weight_std: Optional[float] = None,
        delay_std_ms: Optional[float] = None,
        weight_range: Optional[Sequence[float]] = None,
        intra_step_rounds: Optional[int] = None,
        sampling: str = "density",
        footprint: Optional[Mapping[str, Any]] = None,
        weight_sharing: Optional[str] = None,
        target_compartment: Optional[str] = None,
    ) -> "Configuration":
        """Declare a connection rule that ``construct()`` compiles into edges.

        Appends a rule to ``metadata["circuit"]["connections"]``; at ``construct``
        time the rule is compiled into real edges in the model's EdgeList (and the
        rule's ``status`` flips from ``"declared_not_compiled"`` to ``"compiled"``,
        with ``compiled_n_edges``). ``source``/``target`` are selector mappings over
        ``area``, ``layer``/``layers``, ``cell_type``/``cell_types`` and ``ids``
        (neuron ids); a missing key, or one set to ``None``, means "any", a singular
        key takes a name or a list, and any other key is refused. Both compilers
        resolve layer names area-locally after the other keys (in ``connect()``
        ensembles, per ``(model_idx, area)``): a requested label that exists in an
        area selects only itself there; an absent superficial name (``"L2"``,
        ``"L3"``, ``"L2/3"``, ``"L23"``) falls back to the superficial labels
        present there; any other absent name selects nothing. ``probability`` is
        the target edge fraction (1.0 = full, 0.0 = none;
        default 1.0), and ``sampling`` selects how it is realized. ``"density"``
        (default) keeps each compiler's existing draw: with mechanisms, an exact edge
        count ``round(p*n_pre*n_post)``; without, per-pair Bernoulli up to 4M candidate
        pairs and an approximate draw above. ``"bernoulli"`` includes each
        (pre, post) pair independently with probability ``p`` at any size (with
        mechanisms, ``p`` resolves to multiples of 2**-23 unless x64 is on); it is
        refused with ``max_in_degree``. ``"capped_bernoulli"`` takes the Bernoulli
        draws and keeps the first ``int(n_pre*p)`` per post cell in pre order; it is
        likewise refused with ``max_in_degree``, and refused on the sign-only
        fallback path (which honours ``"density"``/``"bernoulli"`` only).
        ``"fixed_indegree"`` draws exactly ``in_degree`` distinct presynaptic
        partners per post cell uniformly without replacement; it needs
        ``in_degree`` (a positive int), and is refused with ``probability``,
        ``max_in_degree``, ``footprint`` and the Bernoulli samplings, and on
        the sign-only fallback path (which honours ``"density"``/``"bernoulli"``
        only). ``"multinomial"`` draws exactly ``round(p*n_post)`` synapses
        per rule with replacement (multapses allowed); with ``in_degree=k`` (a
        finite number > 0, the mean in-degree, non-integer allowed) it draws
        ``round(k*n_post)`` instead. It is refused with ``max_in_degree``, with
        ``in_degree`` together with ``probability``, and on the sign-only fallback path.
        ``weight`` is the native edge magnitude
        (default ``1/sqrt(n)``),
        and ``sign`` is ``"excitatory"``/``"inhibitory"``/``"signed"`` (``"signed"`` or
        unset follows the presynaptic neuron's intrinsic sign). When any rule
        materializes edges the model runs on the edge_list backend so the connections
        drive dynamics. ``mechanism`` is resolved into real per-edge tau/receptor_index
        at ``construct()`` time **only when every declared rule** in the
        configuration has a resolvable ``mechanism=`` reference into a
        ``.mechanisms()`` declaration (see
        ``core._all_connection_rules_declare_resolvable_mechanism``); a config
        with no mechanisms, or a mixed rule set where even one rule omits
        ``mechanism=``, compiles entirely through the sign-only fallback
        (receptor inferred from weight sign, tau hardcoded exc=2 ms/inh=5 ms)
        as before.         ``plasticity``/``control_key`` remain declarative metadata
        (not yet compiled). ``delay_ms`` is the configured axonal delay in
        milliseconds (None = undeclared = current behaviour); at
        ``construct()`` time it is realized to integer steps as
        ``round(delay_ms / dt_ms)`` (0.5.2 decision 0b) at the configuration's
        ``dt_ms``, and both the configured ms and the realized steps are
        recorded. A positive delay rounding to 0 steps is refused rather than
        dropped. ``weight_std`` (None = undeclared = one constant weight per
        rule) is the per-rule Gaussian weight spread in native units: the
        mechanism-aware compiler draws one weight per edge around the scalar
        ``weight`` mean and folds sub-zero draws at zero (fixed sign).
        ``delay_std_ms`` (None = undeclared = one constant delay per rule) is
        the per-rule Gaussian delay spread in ms: the mechanism-aware compiler
        draws one delay per edge around the scalar ``delay_ms`` mean (which it
        requires) and folds sub-zero draws at zero (positive delays). Both
        spreads are refused on the sign-only fallback path (fail-closed: that
        compiler has no spread consumer), and a non-scalar ``weight`` with
        ``weight_std`` is refused by the compiler. ``weight_range`` (None = undeclared = the
        rule's existing weights) is a ``(lo, hi)`` pair of finite reals with ``0 <= lo < hi``:
        the compiler draws each edge's magnitude U[lo, hi) from the rule's own stream. It
        replaces a scalar ``weight`` and excludes ``weight_std`` (both refused), and is
        refused on the sign-only fallback path like the spreads. ``intra_step_rounds`` (None = undeclared = current behaviour)
        declares the intra-step fixed point for this connection on the adex
        route: a positive int R admitting a ``delay_ms`` that rounds to 0 steps
        on that connection only (delay 0 means "resolved inside the step"; R
        and the rule are recorded in the manifest). A declared R with a delay
        rounding to >= 1 step is refused at simulate time, as is a declared R
        on any other route at construct time.
        ``footprint`` (None = undeclared) selects pairs
        deterministically from posed positions
        (``jaxfne.pcl_topology.footprint_pairs``: ``{"size": (sx, sy),
        "offset": (ox, oy)}``); it is refused with ``probability``,
        ``max_in_degree`` and non-default ``sampling``. ``weight_sharing``
        (None = per-edge weights; ``"patch"`` = one shared row per
        receiving-depth slot) needs ``footprint``.
        Distinct from :meth:`connectivity`, which records
        feedforward/feedback bookkeeping. ``plasticity`` and ``control_key`` have
        no consumer in the compiler and accept only None.
        """
        if not name:
            raise ValueError("connection requires a non-empty name")
        _refuse_unrealized("connections", "plasticity", plasticity, (None,))
        _refuse_unrealized("connections", "control_key", control_key, (None,))
        if not isinstance(source, Mapping) or not isinstance(target, Mapping):
            raise ValueError(f"connection {name!r} requires source and target selector mappings")
        prob_f: Optional[float] = None
        if probability is not None:
            prob_f = _require_finite_real(
                probability,
                f"connection {name!r} probability",
                min_value=0.0,
                max_value=1.0,
            )
        weight_f: Optional[float] = None
        if weight is not None:
            weight_f = _require_finite_real(weight, f"connection {name!r} weight")
        if sign is not None and sign not in {"excitatory", "inhibitory", "signed"}:
            raise ValueError(
                f"connection {name!r} sign must be excitatory/inhibitory/signed or None; got {sign!r}"
            )
        if max_in_degree is not None and probability is not None:
            raise ValueError(
                f"connection {name!r}: max_in_degree and probability are mutually exclusive "
                f"sampling modes -- probability targets an O(n_pre*n_post) density, "
                f"max_in_degree targets a constant per-post-neuron cap; pick one."
            )
        max_in_degree_int: Optional[int] = None
        if max_in_degree is not None:
            max_in_degree_int = _require_non_bool_int(
                max_in_degree, f"connection {name!r} max_in_degree", min_value=1
            )
        spatial_sigma_f: Optional[float] = None
        if spatial_sigma is not None:
            spatial_sigma_f = _require_finite_real(
                spatial_sigma, f"connection {name!r} spatial_sigma", strict_min=0.0
            )
        spatial_radius_f: Optional[float] = None
        if spatial_radius is not None:
            spatial_radius_f = _require_finite_real(
                spatial_radius, f"connection {name!r} spatial_radius", strict_min=0.0
            )
        delay_ms_f: Optional[float] = None
        if delay_ms is not None:
            delay_ms_f = _require_finite_real(
                delay_ms, f"connection {name!r} delay_ms", min_value=0.0
            )
        weight_std_f: Optional[float] = None
        if weight_std is not None:
            weight_std_f = _require_finite_real(
                weight_std, f"connection {name!r} weight_std", min_value=0.0
            )
        delay_std_ms_f: Optional[float] = None
        if delay_std_ms is not None:
            delay_std_ms_f = _require_finite_real(
                delay_std_ms, f"connection {name!r} delay_std_ms", min_value=0.0
            )
        from .connectivity import _validate_weight_range

        _range = _validate_weight_range(
            name, weight_range, weight=weight, weight_std=weight_std
        )
        if delay_std_ms is not None and delay_ms is None:
            raise ValueError(
                f"connection {name!r} declares delay_std_ms={delay_std_ms!r} without "
                "delay_ms; the spread draws around one scalar mean -- declare both"
            )
        if not isinstance(sampling, str) or sampling not in {
            "density", "bernoulli", "capped_bernoulli", "fixed_indegree",
            "multinomial",
        }:
            raise ValueError(
                f"connection {name!r} sampling must be 'density', 'bernoulli', "
                f"'capped_bernoulli', 'fixed_indegree' or 'multinomial'; got {sampling!r}"
            )
        if sampling in ("bernoulli", "capped_bernoulli", "multinomial") and max_in_degree is not None:
            raise ValueError(
                f"connection {name!r} sampling={sampling!r} is not implemented with "
                "max_in_degree (localized sampling); omit one of them"
            )
        if sampling == "multinomial":
            from .connectivity import _validate_multinomial_in_degree

            in_degree = _validate_multinomial_in_degree(f"connection {name!r}", in_degree)
        else:
            in_degree = _validate_config_in_degree(name, in_degree)
        if sampling == "fixed_indegree" and in_degree is None:
            raise ValueError(
                f"connection {name!r} declares sampling='fixed_indegree' "
                "without in_degree; the fixed-indegree sampler draws exactly "
                "in_degree presynaptic partners per post cell -- declare both"
            )
        if sampling in ("bernoulli", "capped_bernoulli") and in_degree is not None:
            raise ValueError(
                f"connection {name!r} sampling={sampling!r} is not implemented "
                f"with in_degree={in_degree!r} (exact fixed in-degree); "
                "omit one of them"
            )
        if sampling == "fixed_indegree" and max_in_degree is not None:
            raise ValueError(
                f"connection {name!r} declares sampling='fixed_indegree' with "
                f"max_in_degree={max_in_degree!r}; exact fixed in-degree and "
                "localized (distance-weighted) sampling are mutually exclusive "
                "sampling modes -- declare one or neither"
            )
        if in_degree is not None and probability is not None:
            raise ValueError(
                f"connection {name!r} declares in_degree={in_degree!r} with "
                f"probability={probability!r}; the fixed-indegree sampler "
                "draws an exact per-post-cell count, not a density fraction "
                "-- declare one or neither"
            )
        if in_degree is not None and max_in_degree is not None:
            raise ValueError(
                f"connection {name!r} declares in_degree={in_degree!r} with "
                f"max_in_degree={max_in_degree!r}; exact fixed in-degree and "
                "localized (distance-weighted) sampling are mutually exclusive "
                "sampling modes -- declare one or neither"
            )
        from .pcl_topology import validate_footprint, validate_rounds, validate_weight_sharing

        footprint_spec = validate_footprint(footprint, label=f"connection {name!r}")
        sharing_mode = validate_weight_sharing(weight_sharing, label=f"connection {name!r}")
        if footprint_spec is None:
            if sharing_mode is not None:
                raise ValueError(
                    f"connection {name!r} declares weight_sharing={sharing_mode!r} "
                    "without footprint; sharing groups are the footprint rule's "
                    "co-located post slots -- declare both or neither"
                )
        else:
            if probability is not None:
                raise ValueError(
                    f"connection {name!r} declares footprint with "
                    f"probability={probability!r}; the footprint rule selects "
                    "pairs deterministically -- declare one or neither"
                )
            if max_in_degree is not None:
                raise ValueError(
                    f"connection {name!r} declares footprint with "
                    f"max_in_degree={max_in_degree!r}; the footprint rule selects "
                    "pairs deterministically -- declare one or neither"
                )
            if in_degree is not None:
                raise ValueError(
                    f"connection {name!r} declares footprint with "
                    f"in_degree={in_degree!r}; the footprint rule selects "
                    "pairs deterministically -- declare one or neither"
                )
            if sampling != "density":
                raise ValueError(
                    f"connection {name!r} declares footprint with "
                    f"sampling={sampling!r}; the footprint rule selects pairs "
                    "deterministically -- leave sampling at its default"
                )
        entry = {
            "name": str(name),
            "source": _circuit_json_safe(dict(source), "connections.source"),
            "target": _circuit_json_safe(dict(target), "connections.target"),
            "probability": prob_f,
            "weight": weight_f,
            "sign": sign,
            "mechanism": str(mechanism) if mechanism is not None else None,
            "plasticity": _circuit_json_safe(dict(plasticity), "connections.plasticity")
            if plasticity is not None
            else None,
            "control_key": str(control_key) if control_key is not None else None,
            "max_in_degree": max_in_degree_int,
            "spatial_sigma": spatial_sigma_f,
            "delay_ms": delay_ms_f,
            "status": "declared_not_compiled",
        }
        if spatial_radius_f is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["spatial_radius"] = spatial_radius_f
        if weight_std_f is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["weight_std"] = weight_std_f
        if _range is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["weight_range"] = [_range[0], _range[1]]
        if delay_std_ms_f is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["delay_std_ms"] = delay_std_ms_f
        if intra_step_rounds is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["intra_step_rounds"] = validate_rounds(
                intra_step_rounds, label=f"connection {name!r} intra_step_rounds"
            )
        if footprint_spec is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["footprint"] = {
                "size": list(footprint_spec["size"]),
                "offset": list(footprint_spec["offset"]),
            }
        if sharing_mode is not None:
            entry["weight_sharing"] = sharing_mode
        if target_compartment is not None and target_compartment not in {"soma", "dendrite"}:
            raise ValueError(
                f"connection {name!r} target_compartment must be None, 'soma', or 'dendrite'; "
                f"got {target_compartment!r}"
            )
        if sampling in ("bernoulli", "capped_bernoulli", "fixed_indegree", "multinomial"):
            # Stored only when non-default so existing config hashes stay unchanged.
            entry["sampling"] = sampling
        if target_compartment is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["target_compartment"] = str(target_compartment)
        if in_degree is not None:
            # Stored only when declared so existing config hashes stay unchanged.
            entry["in_degree"] = in_degree
        cfg = self._append_circuit("connections", entry, dedup_name=True)
        # Unknown-mechanism reference is a WARNING in this declaration-only phase;
        # the v0.3.30 compiler will promote it to a hard error.
        known = {m.get("name") for m in cfg.metadata["circuit"]["mechanisms"]}
        if mechanism is not None and mechanism not in known:
            warnings.warn(
                f"connection {name!r} references mechanism {mechanism!r} not declared via "
                ".mechanisms() (declared_not_compiled phase)",
                UserWarning,
            )
        return cfg

    def lesions(self, *, name: str, selector: Mapping[str, Any], effect: str) -> "Configuration":
        """Declare a lesion (disabled nodes/edges/mechanisms; declaration only)."""
        if not name:
            raise ValueError("lesion requires a non-empty name")
        entry = {
            "name": str(name),
            "selector": _circuit_json_safe(dict(selector), "lesions.selector"),
            "effect": str(effect),
            "status": "declared_not_applied",
        }
        return self._append_circuit("lesions", entry, dedup_name=True)

    def trainables(
        self,
        *,
        name: str,
        path: str,
        selector: Optional[Mapping[str, Any]] = None,
        bounds: Optional[Sequence[float]] = None,
    ) -> "Configuration":
        """Declare a trainable parameter selector/spec (declaration only; not optimized)."""
        if not name:
            raise ValueError("trainable requires a non-empty name")
        clean_bounds = None
        if bounds is not None:
            lo, hi = _require_pair_bounds(bounds, f"trainable {name!r} bounds")
            clean_bounds = [lo, hi]
        entry = {
            "name": str(name),
            "path": str(path),
            "selector": _circuit_json_safe(dict(selector or {}), "trainables.selector"),
            "bounds": clean_bounds,
            "status": "declared_not_optimized",
        }
        return self._append_training("trainables", entry)

    def objective_outputs(
        self,
        *,
        name: str,
        dtype: str = "float32",
        shape: Optional[Sequence[int]] = None,
        required: bool = True,
    ) -> "Configuration":
        """Declare an expected objective output schema entry (declaration only)."""
        if not name:
            raise ValueError("objective output requires a non-empty name")
        clean_shape = None
        if shape is not None:
            if isinstance(shape, (str, bytes, bytearray, Mapping)) or not isinstance(shape, Sequence):
                raise ValueError(
                    f"objective output {name!r} shape must be a sequence of ints; got {shape!r}"
                )
            clean_shape = [
                _require_non_bool_int(x, f"objective output {name!r} shape[{i}]")
                for i, x in enumerate(shape)
            ]
        entry = {
            "name": str(name),
            "dtype": str(dtype),
            "shape": clean_shape,
            "required": bool(required),
            "status": "declared",
        }
        return self._append_training("objective_outputs", entry)

    def _append_circuit(
        self, key: str, entry: dict[str, Any], *, dedup_name: bool
    ) -> "Configuration":
        metadata = dict(self.metadata)
        circuit = {k: list(v) for k, v in dict(metadata.get("circuit", {})).items()}
        for k in ("cell_params", "mechanisms", "connections", "lesions"):
            circuit.setdefault(k, [])
        lst = list(circuit.get(key, []))
        if dedup_name and any(e.get("name") == entry.get("name") for e in lst):
            raise ValueError(f"duplicate {key} declaration name: {entry.get('name')!r}")
        lst.append(entry)
        circuit[key] = lst
        metadata["circuit"] = circuit
        metadata["circuit_declared"] = True
        # A new declaration invalidates any prior compiled state, so reset
        # rather than setdefault (which would leave a stale True if a future
        # compiler set the flag and the user then chained another declaration).
        metadata["circuit_compiled"] = False
        return replace(self, metadata=metadata)

    def _append_training(self, key: str, entry: dict[str, Any]) -> "Configuration":
        metadata = dict(self.metadata)
        training = {k: list(v) for k, v in dict(metadata.get("training", {})).items()}
        for k in ("trainables", "objective_outputs"):
            training.setdefault(k, [])
        lst = list(training.get(key, []))
        if any(e.get("name") == entry.get("name") for e in lst):
            raise ValueError(f"duplicate {key} declaration name: {entry.get('name')!r}")
        lst.append(entry)
        training[key] = lst
        metadata["training"] = training
        metadata["training_declared"] = True
        # Reset (not setdefault): a new training declaration invalidates any
        # prior executed state.
        metadata["training_executed"] = False
        return replace(self, metadata=metadata)

    def set_emitter(
        self,
        family: str = "izhikevich",
        preset: str = "cortical_eig",
        *,
        activation_rule: str = "cubic",
        conductance_rule: str = "hebbian",
        homeostasis_rule: str = "linear",
        bound_mode: str = "minimal",
        x_min: float | None = None,
        x_max: float | None = None,
    ) -> "Configuration":
        """Chainable config method to set/wrap emitter family and presets.

        For ``family="homeostatic_ei"`` (the second canonical HDP sanity
        circuit -- see ``jaxfne/emitters_homeostatic_ei.py``), the three rule
        kwargs select the update-rule *names* from that module's registries
        (``ACTIVATION_RULES``/``CONDUCTANCE_RULES``/``HOMEOSTASIS_RULES``).
        Only registry names are accepted here -- a custom Python callable
        cannot pass through ``Configuration`` (which must stay JSON-safe for
        ``jtfne.io.json_safe``/``config_hash``); call
        :func:`jaxfne.emitters_homeostatic_ei.simulate_homeostatic_ei`
        directly to use a custom callable rule (including a custom-gain
        ``make_hebbian_pairwise_rule(...)`` closure). Validity of the names is
        checked at ``construct()`` time, not here (this method only records
        metadata). ``bound_mode`` ("minimal"/"stable", default "minimal" --
        zero behavior change from before this kwarg existed) selects
        ``simulate_homeostatic_ei``'s bound_mode; see that function's
        docstring for what "stable" (smooth tanh soft-bound on x/G/H) buys
        over the default hard-clip. ``x_min``/``x_max`` (default None, i.e.
        the construct path's canonical -10.0/10.0) set the ``x`` soft-bound
        range read under ``bound_mode="stable"`` (inert under "minimal").
        """
        if family == "homeostatic_ei":
            extra: dict[str, Any] = {}
            x_min_f: float | None = None
            x_max_f: float | None = None
            if x_min is not None:
                x_min_f = _require_finite_real(x_min, "set_emitter(x_min=...)")
                extra["homeostatic_ei_x_min"] = x_min_f
            if x_max is not None:
                x_max_f = _require_finite_real(x_max, "set_emitter(x_max=...)")
                extra["homeostatic_ei_x_max"] = x_max_f
            if x_min_f is not None and x_max_f is not None and x_min_f >= x_max_f:
                raise ValueError(
                    f"set_emitter requires x_min < x_max; got x_min={x_min_f!r}, x_max={x_max_f!r}"
                )
            return self.emitter(
                family=family,
                homeostatic_ei_rules={
                    "activation_rule": str(activation_rule),
                    "conductance_rule": str(conductance_rule),
                    "homeostasis_rule": str(homeostasis_rule),
                },
                homeostatic_ei_bound_mode=str(bound_mode),
                **extra,
            )
        rules = {"activation_rule": (activation_rule, "cubic"), "conductance_rule": (conductance_rule, "hebbian"),
                 "homeostasis_rule": (homeostasis_rule, "linear"), "bound_mode": (bound_mode, "minimal"),
                 "x_min": (x_min, None), "x_max": (x_max, None)}
        changed = sorted(k for k, (v, default) in rules.items() if v != default)
        if changed:
            raise ValueError(f"set_emitter: {changed} apply only to family='homeostatic_ei'; got family={family!r}")
        return self.emitter(family=family, preset=preset)

    def _with_probe_modes(
        self,
        modes: Sequence[str],
        *,
        name: str = "multimodal_probe",
        n_contacts: int | None = None,
        ensure_defaults: bool = True,
        **kwargs: Any,
    ) -> "Configuration":
        mode_list = [str(mode) for mode in modes]
        if not mode_list:
            raise ValueError("probe modes must contain at least one mode label")

        cfg = self
        if ensure_defaults and not cfg.emitters:
            cfg = cfg.emitter(family="izhikevich", preset="cortical_eig")
        if ensure_defaults and not cfg.fields:
            cfg = cfg.field(
                domain="laminar_column",
                conductivity="proxy",
                boundary="mean_zero_neumann",
                gauge="mean_zero",
            )

        probe_kwargs: dict[str, Any] = {
            "name": name,
            "modes": mode_list,
            "operator_status": "simulated_proxy",
            "field_solver_status": "linear_solver",
            "physical_amplitude_calibrated": False,
        }
        if n_contacts is not None:
            probe_kwargs["n_contacts"] = check_n_contacts(n_contacts, "probes")
        probe_kwargs.update(kwargs)
        return cfg.probe(**probe_kwargs)

    def set_probes(self, modes: Sequence[str], **kwargs: Any) -> "Configuration":
        """Backward-compatible alias for the callable ``cfg.probes(...)`` facade."""
        return self._with_probe_modes(modes=modes, **kwargs)

    # ------------------------------------------------------------------
    # Multi-area laminar configuration (Suite No. 5).
    # These methods support declaring V1/V4/PFC circuits with explicit
    # laminar structure (L1–L6) and layer-specific cell-type distributions.
    # ------------------------------------------------------------------

    def areas(self, area_names: Sequence[str]) -> "Configuration":
        """Declare areas for a multi-area circuit (e.g., ['V1', 'V4', 'PFC']).

        The areas themselves come from ``column()``/``population()``; construct
        refuses a declared list that differs from those column names.

        Parameters
        ----------
        area_names : Sequence[str]
            Names of cortical areas (e.g., ['V1', 'V4', 'PFC']).

        Returns
        -------
        Configuration
            Updated configuration with areas recorded in metadata.
        """
        if not area_names:
            raise ValueError("area_names must not be empty")
        area_list = [str(a) for a in area_names]
        if len(area_list) != len(set(area_list)):
            raise ValueError("duplicate area names detected")

        metadata = dict(self.metadata)
        metadata["areas"] = area_list
        return replace(self, metadata=metadata)

    def layer_fractions(
        self,
        layer_fractions: Mapping[str, tuple[float, float]] | None = None,
        layer_cell_types: Mapping[str, Mapping[str, float]] | None = None,
    ) -> "Configuration":
        """Declare laminar structure and layer-specific cell-type distributions.

        Parameters
        ----------
        layer_fractions : Mapping[str, tuple[float, float]], optional
            Map of layer name to (z_min_rel, z_max_rel) relative depth.
            Example: {'L1': (0.0, 0.1), 'L2': (0.1, 0.25), ...}
            If None, uses standard L1–L6 fractions.
        layer_cell_types : Mapping[str, Mapping[str, float]], optional
            Map of layer name to cell-type fractions within that layer.
            Example: {'L1': {'E': 0.75, 'PV': 0.0, ...}, ...}
            If None, uses default distributions per layer.

        Returns
        -------
        Configuration
            Updated configuration with laminar structure recorded.
        """
        # Use standard L1-L6 fractions if not provided
        if layer_fractions is None:
            layer_fractions = {
                "L1": (0.00, 0.08),
                "L2": (0.08, 0.20),
                "L3": (0.20, 0.35),
                "L4": (0.35, 0.45),
                "L5": (0.45, 0.75),
                "L6": (0.75, 1.00),
            }

        # Validate layer fractions
        if not layer_fractions:
            raise ValueError("layer_fractions must not be empty")
        _check_str_key_collisions(layer_fractions, "layer_fractions")
        clean_fractions: dict[str, list[float]] = {}
        for layer, span in layer_fractions.items():
            if isinstance(span, (str, bytes, bytearray, Mapping)) or not isinstance(span, Sequence) or len(span) != 2:
                raise ValueError(f"layer {layer!r} has invalid fraction range: {span!r}")
            z_min = _require_finite_real(span[0], f"layer {layer!r} z_min")
            z_max = _require_finite_real(span[1], f"layer {layer!r} z_max")
            if not (0.0 <= z_min < z_max <= 1.0):
                raise ValueError(f"layer {layer!r} has invalid fraction range: ({z_min}, {z_max})")
            clean_fractions[str(layer)] = [z_min, z_max]

        # Use default layer cell-type distributions if not provided
        if layer_cell_types is None:
            layer_cell_types = {
                "L1": {"E": 0.20, "PV": 0.10, "SST": 0.10, "VIP": 0.60},
                "L2": {"E": 0.40, "PV": 0.15, "SST": 0.30, "VIP": 0.15},
                "L3": {"E": 0.40, "PV": 0.35, "SST": 0.20, "VIP": 0.05},
                "L4": {"E": 0.50, "PV": 0.35, "SST": 0.10, "VIP": 0.05},
                "L5": {"E": 0.90, "PV": 0.05, "SST": 0.04, "VIP": 0.01},
                "L6": {"E": 0.90, "PV": 0.05, "SST": 0.04, "VIP": 0.01},
            }
        clean_cell_types = _validate_layer_cell_types(layer_cell_types, "layer_cell_types")

        metadata = dict(self.metadata)
        metadata["layer_fractions"] = clean_fractions
        metadata["layer_cell_types"] = clean_cell_types
        return replace(self, metadata=metadata)

    def area_layer_cell_types(
        self, area: str, layer_cell_types: Mapping[str, Mapping[str, float]]
    ) -> "Configuration":
        """Set layer-specific cell-type fractions for one declared area."""
        if not area:
            raise ValueError("area must be a non-empty string")
        clean = _validate_layer_cell_types(layer_cell_types, "layer_cell_types")
        for fracs in clean.values():
            _counts_from_fractions(1, fracs)
        metadata = dict(self.metadata)
        per_area = {
            str(k): dict(v) for k, v in (metadata.get("area_layer_cell_types", {}) or {}).items()
        }
        per_area[str(area)] = clean
        metadata["area_layer_cell_types"] = per_area
        return replace(self, metadata=metadata)

    def uniform3d(self, *, radius_mm: float = 0.25, height_mm: float = 1.60) -> "Configuration":
        """Mark the current column geometry as a uniformly sampled 3D column."""
        radius_f = _require_finite_real(radius_mm, "uniform3d(radius_mm=...)", strict_min=0.0)
        height_f = _require_finite_real(height_mm, "uniform3d(height_mm=...)", strict_min=0.0)
        return self.update_metadata(
            uniform_3d=True,
            column_radius_mm=radius_f,
            column_height_mm=height_f,
            geometry_mode="declared_uniform_3d_metadata_not_solved_pde_grid",
            dx_mm=0.010,
            dy_mm=0.010,
            dz_mm=0.010,
            physical_amplitude_calibrated=False,
        )

    def cell_type_drives(self, drives: Mapping[str, float]) -> "Configuration":
        """Refused (P-014): this call stored drives that construction never read.

        Use ``drive(baseline_drive_by_cell_type=...)``, which reaches the emitter.
        """
        raise TypeError(
            "Configuration.cell_type_drives was never consumed (P-014); use "
            ".drive(baseline_drive_by_cell_type={...}) instead"
        )

    def suite2_interarea(self, enabled: bool = True) -> "Configuration":
        """Enable V1/V4 feedforward-feedback metadata in the construct path."""
        return self.update_metadata(suite2_interarea=bool(enabled))

    # ------------------------------------------------------------------
    # Complete Configuration API: domains 6-10 (inter_column_connectivity,
    # drive, objective, optimizer) as chainable methods.
    # ------------------------------------------------------------------

    def inter_column_connectivity(
        self,
        *,
        source_area: Optional[str] = None,
        target_area: Optional[str] = None,
        layer_to_layer_map: Optional[Mapping[str, str]] = None,
        cell_type_to_cell_type_map: Optional[Mapping[str, str]] = None,
        mode: str = "sparse",
        p_feedforward: Optional[float] = None,
        p_feedback: Optional[float] = None,
        feedforward_weight_range: Optional[tuple] = None,
        feedback_weight_range: Optional[tuple] = None,
        delay_ms_or_status: Optional[float | str] = None,
        sign_policy: str = "intrinsic",
        seed: Optional[int] = None,
    ) -> "Configuration":
        """Declare inter-column (inter-area) connectivity specification.

        This method stores declarative connectivity metadata between two cortical
        areas. No actual matrix construction or edge list generation occurs;
        all parameters are metadata only.

        Parameters
        ----------
        source_area : str, optional
            Name of the source area (e.g., "V1"). Default: "V1".
        target_area : str, optional
            Name of the target area (e.g., "V4"). Default: "V4".
        layer_to_layer_map : dict[str, str], optional
            Mapping from source layers to target layers. Default: declarative
            metadata with common layer pairs (e.g., "L2/3" → "L4").
        cell_type_to_cell_type_map : dict[str, str], optional
            Mapping from source cell types to target cell types. Default:
            identity map (E→E, PV→PV, etc.).
        mode : str
            Connectivity mode: "sparse", "all_to_all", "block_dense",
            or "distance_decay". Default: "sparse".
        p_feedforward : float, optional
            Probability of feedforward connections. Default: 0.3 (UNCALIBRATED
            placeholder).
        p_feedback : float, optional
            Probability of feedback connections. Default: 0.2 (UNCALIBRATED
            placeholder).
        feedforward_weight_range : tuple[float, float], optional
            Weight range for feedforward synapses. Default: (0.5, 2.0)
            (UNCALIBRATED placeholder).
        feedback_weight_range : tuple[float, float], optional
            Weight range for feedback synapses. Default: (0.3, 1.5)
            (UNCALIBRATED placeholder).
        delay_ms_or_status : float or str, optional
            Transmission delay in ms, or a status string (e.g.,
            "no_delay_proxy_metadata"). Default: None.
        sign_policy : str
            "intrinsic" (signs determined by emitter cell types) or "declared".
            Default: "intrinsic".
        seed : int, optional
            PRNG seed for stochastic connectivity generation. Default: None.

        Returns
        -------
        Configuration
            Updated configuration.

        Notes
        -----
        - All parameters are metadata only; no matrix construction.
        - Document explicitly: "Declarative inter-column metadata. Not solved.
          Physical edge delays not modeled."
        - Scope: proxy specification only; no PDE solution.
        """
        # _interarea_W reads areas, layer map, probabilities, weight ranges and seed only.
        _refuse_unrealized("inter_column_connectivity", "mode", mode, ("sparse",))
        _refuse_unrealized("inter_column_connectivity", "sign_policy", sign_policy, ("intrinsic",))
        _refuse_unrealized("inter_column_connectivity", "delay_ms_or_status", delay_ms_or_status, (None,))
        _refuse_unrealized("inter_column_connectivity", "cell_type_to_cell_type_map",
                           cell_type_to_cell_type_map, (None,))
        if source_area is None:
            source_area = "V1"
        if target_area is None:
            target_area = "V4"
        if p_feedforward is None:
            p_feedforward = 0.3
        if p_feedback is None:
            p_feedback = 0.2
        if feedforward_weight_range is None:
            feedforward_weight_range = (0.5, 2.0)
        if feedback_weight_range is None:
            feedback_weight_range = (0.3, 1.5)
        p_ff = _require_finite_real(
            p_feedforward, "inter_column_connectivity(p_feedforward=...)", min_value=0.0, max_value=1.0
        )
        p_fb = _require_finite_real(
            p_feedback, "inter_column_connectivity(p_feedback=...)", min_value=0.0, max_value=1.0
        )
        ff_range = _require_pair_bounds(
            feedforward_weight_range, "inter_column_connectivity(feedforward_weight_range=...)"
        )
        fb_range = _require_pair_bounds(
            feedback_weight_range, "inter_column_connectivity(feedback_weight_range=...)"
        )
        _check_edge_seed(seed)
        seed_clean = int(seed) if seed is not None else None
        # layer_to_layer_map intentionally stays None when unset: the construct
        # path then applies the canonical anatomical routing (feedforward
        # L2/3->L4, feedback L6->L1/L5). Passing a map overrides those defaults.
        if cell_type_to_cell_type_map is None:
            cell_type_to_cell_type_map = {
                "E": "E",
                "PV": "PV",
                "SST": "SST",
                "VIP": "VIP",
            }

        inter_conn_spec = {
            "source_area": str(source_area),
            "target_area": str(target_area),
            "layer_to_layer_map": dict(layer_to_layer_map)
            if layer_to_layer_map is not None
            else None,
            "cell_type_to_cell_type_map": dict(cell_type_to_cell_type_map),
            "mode": str(mode),
            "p_feedforward": p_ff,
            "p_feedback": p_fb,
            "feedforward_weight_range": ff_range,
            "feedback_weight_range": fb_range,
            "delay_ms_or_status": delay_ms_or_status,
            "sign_policy": str(sign_policy),
            "seed": seed_clean,
        }
        # Accumulate specs: each call adds one source->target projection. The
        # construct path (``_apply_connectivity``) already iterates a list of
        # specs, so multiple calls (e.g. one per adjacent area pair, or both
        # directions of a pair) all materialize. Using a list here, rather than
        # overwriting the single key; is what lets a full multi-area hierarchy wire.
        existing = self.metadata.get("inter_column_connectivity")
        if isinstance(existing, list):
            specs = [*existing, inter_conn_spec]
        elif existing:
            specs = [existing, inter_conn_spec]
        else:
            specs = [inter_conn_spec]
        return self.update_metadata(inter_column_connectivity=specs)

    def drive(
        self,
        *,
        baseline_drive_by_cell_type: Optional[Mapping[str, float]] = None,
        drive_by_layer: Optional[Mapping[str, float]] = None,
        drive_by_area: Optional[Mapping[str, float]] = None,
        time_schedule: Optional[str] = None,
        evoked_windows: Optional[Sequence[tuple]] = None,
        oddball_or_omission_schedule: Optional[Mapping[str, Sequence]] = None,
        noise_policy: str = "additive_poisson",
        trial_variability: bool = False,
    ) -> "Configuration":
        """Declare the baseline drive by cell type.

        ``baseline_drive_by_cell_type`` reaches the emitter at construction.
        No other field has a consumer (P-015), so each accepts only its
        neutral value and refuses anything else rather than recording a
        drive that never executes. Time-varying input: ``stimulus_schedule``
        passed as ``paradigm``; noise: ``Simulation(poisson_drive=...)``.

        Parameters
        ----------
        baseline_drive_by_cell_type : dict[str, float], optional
            Baseline external drive per cell type. Default: the ``drive`` of
            E, PV, SST and VIP in ``jaxfne.emitters.IZHIKEVICH_CELL_TYPE_DEFAULTS``.
        drive_by_layer, drive_by_area : dict[str, float], optional
            Refused unless empty (no consumer).
        time_schedule : str, optional
            Refused unless "constant" (no consumer).
        evoked_windows : list[tuple], optional
            Refused unless empty (no consumer).
        oddball_or_omission_schedule : dict[str, list], optional
            Refused unless empty (no consumer).
        noise_policy : str
            Canonical label "additive_poisson" only; noise runs through
            ``Simulation(poisson_drive=...)``.
        trial_variability : bool
            Refused unless False (no consumer).

        Returns
        -------
        Configuration
            Updated configuration.

        """
        for name, val in (("drive_by_layer", drive_by_layer), ("drive_by_area", drive_by_area),
                          ("oddball_or_omission_schedule", oddball_or_omission_schedule)):
            if val is not None and not isinstance(val, Mapping):
                raise ValueError(f"Configuration.drive: {name} must be a mapping; got {type(val).__name__}")
        unconsumed = {
            "drive_by_layer": bool(drive_by_layer),
            "drive_by_area": bool(drive_by_area),
            "time_schedule": time_schedule not in (None, "constant"),
            "evoked_windows": bool(evoked_windows),
            "oddball_or_omission_schedule": bool(oddball_or_omission_schedule),
            "trial_variability": bool(trial_variability),
        }
        refused = [name for name, set_ in unconsumed.items() if set_]
        if refused:
            raise ValueError(
                f"Configuration.drive: {refused} have no consumer and would not execute "
                "(P-015); use stimulus_schedule(...) as paradigm for time-varying input"
            )
        if baseline_drive_by_cell_type is None:
            from .emitters import IZHIKEVICH_CELL_TYPE_DEFAULTS

            baseline_drive_by_cell_type = {
                name: IZHIKEVICH_CELL_TYPE_DEFAULTS[name]["drive"]
                for name in ("E", "PV", "SST", "VIP")
            }
        for cell_type, value in dict(baseline_drive_by_cell_type).items():
            if not is_real_scalar(value) or not math.isfinite(value):
                raise ValueError(
                    f"drive(baseline_drive_by_cell_type={{{cell_type!r}: {value!r}}}) is not realized: "
                    "it takes a finite real number"
                )
        if drive_by_layer is None:
            drive_by_layer = {}
        if drive_by_area is None:
            drive_by_area = {}
        if time_schedule is None:
            time_schedule = "constant"
        if evoked_windows is None:
            evoked_windows = []
        if oddball_or_omission_schedule is None:
            oddball_or_omission_schedule = {}

        # Canonical label only; noise comes from Simulation(poisson_drive=...), so another
        # value would describe noise that never runs.
        _refuse_unrealized("drive", "noise_policy", noise_policy, ("additive_poisson",))

        drive_spec = {
            "baseline_drive_by_cell_type": dict(baseline_drive_by_cell_type),
            "drive_by_layer": dict(drive_by_layer),
            "drive_by_area": dict(drive_by_area),
            "time_schedule": str(time_schedule),
            "evoked_windows": list(evoked_windows),
            "oddball_or_omission_schedule": dict(oddball_or_omission_schedule),
            "noise_policy": str(noise_policy),
            "trial_variability": bool(trial_variability),
        }
        return self.update_metadata(drive=drive_spec)

    def objective(
        self,
        *,
        firing_rate_target: Optional[Mapping[str, float]] = None,
        spectrolaminar_profile_target: Optional[Mapping[str, tuple]] = None,
        band_definitions: Optional[Mapping[str, tuple]] = None,
        synchrony_metrics: Optional[Sequence[str]] = None,
        null_controls: Optional[Mapping[str, str]] = None,
        ablations: Optional[Mapping[str, bool]] = None,
        rejection_gates: Optional[Mapping[str, tuple]] = None,
    ) -> "Configuration":
        """Declare objective specification for optimization and validation.

        This method stores declarative objective metadata: firing-rate targets,
        spectral band definitions, null controls, ablations, and rejection gates.
        No actual loss computation occurs; all parameters are metadata only.

        Parameters
        ----------
        firing_rate_target : dict[str, float], optional
            Target firing rate (Hz) per cell type. Default:
            {"E": 8.0, "PV": 15.0, "SST": 4.0, "VIP": 2.0}.
        spectrolaminar_profile_target : dict[str, tuple], optional
            Target power fraction per band. Default:
            {"alpha_beta": (0.3, 0.5), "gamma": (0.1, 0.3)}.
        band_definitions : dict[str, tuple], optional
            Frequency band definitions (Hz). Default:
            {"alpha_beta": (8.0, 25.0), "gamma": (40.0, 150.0)}.
        synchrony_metrics : list[str], optional
            Synchrony metrics to track. Default:
            ["pairwise_spike_distance", "lfp_cross_correlation"].
        null_controls : dict[str, str], optional
            Null model specification. Default:
            {"null_type": "shuffled_spike_times", "n_null_trials": 10}.
        ablations : dict[str, bool], optional
            Ablation flags (True = remove, False = keep). Default:
            {"E_ablation": False, "PV_ablation": False}.
        rejection_gates : dict[str, tuple], optional
            Hard validation bounds. Default:
            {"max_firing_rate": (0.0, 200.0), "min_synchrony": (-1.0, 1.0)}.

        Returns
        -------
        Configuration
            Updated configuration.

        Notes
        -----
        - All parameters are metadata only; no loss computation.
        - Use with model.tune() and optimizer configuration.
        """
        if firing_rate_target is None:
            firing_rate_target = {
                "E": 8.0,
                "PV": 15.0,
                "SST": 4.0,
                "VIP": 2.0,
            }
        if spectrolaminar_profile_target is None:
            spectrolaminar_profile_target = {
                "alpha_beta": (0.3, 0.5),
                "gamma": (0.1, 0.3),
            }
        if band_definitions is None:
            band_definitions = {
                "alpha_beta": (8.0, 25.0),
                "gamma": (40.0, 150.0),
            }
        if synchrony_metrics is None:
            synchrony_metrics = [
                "pairwise_spike_distance",
                "lfp_cross_correlation",
            ]
        if null_controls is None:
            null_controls = {
                "null_type": "shuffled_spike_times",
                "n_null_trials": 10,
            }
        if ablations is None:
            ablations = {
                "E_ablation": False,
                "PV_ablation": False,
                "SST_ablation": False,
                "VIP_ablation": False,
            }
        if rejection_gates is None:
            rejection_gates = {
                "max_firing_rate": (0.0, 200.0),
                "min_synchrony": (-1.0, 1.0),
            }

        objective_spec = {
            "firing_rate_target": dict(firing_rate_target),
            "spectrolaminar_profile_target": dict(spectrolaminar_profile_target),
            "band_definitions": dict(band_definitions),
            "synchrony_metrics": list(synchrony_metrics),
            "null_controls": dict(null_controls),
            "ablations": dict(ablations),
            "rejection_gates": dict(rejection_gates),
        }
        return self.update_metadata(objective=objective_spec)

    def optimizer(
        self,
        *,
        optimizer_family: str = "AGSDR",
        differentiability_status: str = "non_differentiable",
        surrogate_status: str = "soft_rate_surrogate",
        search_space: Optional[Mapping[str, tuple]] = None,
        budget: Optional[int] = None,
        seed: Optional[int] = None,
        hard_gates: Optional[Mapping[str, str]] = None,
    ) -> "Configuration":
        """Declare optimizer specification.

        This method stores declarative optimizer metadata: family,
        differentiability status, search space, budget, and hard gates
        (e.g., immutable claim_level). No actual optimization occurs;
        all parameters are metadata only.

        Parameters
        ----------
        optimizer_family : str
            Optimizer family: "AGSDR", "GSDR", "random_search",
            "optax_adam", or "optax_sgd". Default: "AGSDR".
        differentiability_status : str
            "non_differentiable", "differentiable_via_surrogate",
            or "fully_differentiable". Default: "non_differentiable".
        surrogate_status : str
            Surrogate type: "soft_rate_surrogate", "quadratic_loss",
            or "none". Default: "soft_rate_surrogate".
        search_space : dict[str, tuple], optional
            Parameter bounds: {param_name: (low, high), ...}.
            Default: {} (empty; no search space).
        budget : int, optional
            Iteration budget (e.g., 50 for AGSDR). Default: 50.
        seed : int, optional
            PRNG seed for stochastic optimizer. Default: None.
        hard_gates : dict[str, str], optional
            Immutable constraints (e.g., {"claim_level":
            "computational_scaffold"}). Default:
            {"claim_level": "computational_scaffold"}.

        Returns
        -------
        Configuration
            Updated configuration.

        Notes
        -----
        - All parameters are metadata only; no optimization execution.
        - hard_gates enforce immutable truth constraints; cannot be overridden.
        - Surrogate paths (differentiable_via_surrogate) are for inner loops
          only; real objective gates biological/physical claims.
        """
        if search_space is None:
            search_space = {}
        if budget is None:
            budget = 50
        budget_int = _require_non_bool_int(budget, "optimizer budget", min_value=1)
        if hard_gates is None:
            hard_gates = {
                "claim_level": "computational_scaffold",
            }

        allowed_families = (
            "AGSDR",
            "GSDR",
            "random_search",
            "optax_adam",
            "optax_adamw",
            "optax_sgd",
        )
        if optimizer_family not in allowed_families:
            raise ValueError(
                f"optimizer_family must be one of {allowed_families}; got {optimizer_family!r}"
            )

        optimizer_spec = {
            "optimizer_family": str(optimizer_family),
            "differentiability_status": str(differentiability_status),
            "surrogate_status": str(surrogate_status),
            "search_space": dict(search_space),
            "budget": budget_int,
            "seed": seed,
            "hard_gates": dict(hard_gates),
        }
        return self.update_metadata(optimizer=optimizer_spec)

    def validate(self) -> dict[str, Any]:
        """Documented public function `validate`."""
        issues: list[str] = []
        if not self.networks:
            issues.append("no_networks_declared")
        if not self.emitters:
            issues.append("no_emitters_declared")
        if not self.fields:
            issues.append("no_field_declared")
        if not self.probes:
            issues.append("no_probes_declared")
        return {
            "valid": not issues,
            "issues": issues,
            "config_hash": config_hash(self),
            "claim_level": self.metadata.get("claim_level"),
        }


Config = Configuration
