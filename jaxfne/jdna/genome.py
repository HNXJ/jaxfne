"""PseudoGenome specification and the ``develop`` operator.

The module implements the JDNA grammar

    PseudoGenome --develop--> NeuronalTensor

A PseudoGenome is a generative specification: it declares structural rules
(area/layer organization, cell-type fractions with tolerance bands, geometry,
connection schemes) that determine the development of a neuronal phenotype.
It never stores the terminal phenotype (no positions, no edges).

Development is deterministic in the development PRNG domain K_D:
``develop(G, seed) == develop(G, seed)`` for every seed. Different K_D values
realize different phenotypes within the genome-declared constraint bands.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import jax
import numpy as np

from .._runtime_config import is_finite_real_scalar
from ..io import save_json, load_json
from .completion import (
    ORIGIN_DECLARED,
    ORIGIN_DEFAULT,
    ORIGIN_DERIVED,
    ORIGIN_SAMPLED,
)
from ..emitter_registry import check_emitter_params
from ..neuronal_tensor import (
    Area,
    AreaConnection,
    Geometry3D,
    InterConnection,
    Layer,
    NeuronalTensor,
    NeuronType,
    PlasticParams,
    Pose3D,
    StaticParams,
    _check_connection_in_degree,
    _check_connection_probability,
    _check_connection_sampling,
)

PSEUDOGENOME_SCHEMA_VERSION = "pseudogenome_v1"


@dataclass(frozen=True)
class LayerGenome:
    """Generative rule for one laminar layer.

    ``cell_type_fractions`` declares the base population composition;
    ``fraction_tolerance`` (optional, per cell type, absolute band in [0, 1])
    declares the developmental constraint within which the realized
    composition may vary. Counts are allocated to exactly ``n_neurons``.
    ``drive`` (optional, per cell type) becomes ``NeuronType.drive``: a
    constant input in the emitter's own unit (pA on ``adex``).
    """

    name: str
    n_neurons: int
    depth_band: tuple[float, float]
    cell_type_fractions: Mapping[str, float]
    fraction_tolerance: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    geometry: Mapping[str, Any] = field(
        default_factory=lambda: {
            "distribution": "uniform_random",
            "x_range": (0.0, 1.0),
            "y_range": (0.0, 1.0),
            "value_tag": "relative",
        }
    )
    relative_sizes: Mapping[str, float] = field(default_factory=dict)
    drive: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ConnectionRuleGenome:
    """Declared within-area connection rule (a typed synapse scheme).

    The optional fields are the ones ``area_connections`` entries accept, with
    the same meaning; None is undeclared and leaves the tensor default
    (all-to-all, no delay, unit gain).
    """

    source_layer: str
    source_neuron_type: str
    target_layer: str
    target_neuron_type: str
    mechanism: str
    probability: Optional[float] = None
    delay_ms: Optional[float] = None
    w_mech: Optional[float] = None
    sampling: Optional[str] = None
    in_degree: Optional[float] = None

    def __post_init__(self) -> None:
        # Plain numbers, so equal declarations hash equally (1, 1.0, np.float32(1)).
        for name in ("probability", "delay_ms", "w_mech", "in_degree"):
            value = getattr(self, name)
            if value is None:
                continue
            value = _finite(f"connection rule {name}", value)
            if name == "in_degree" and value.is_integer():
                value = int(value)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class AreaGenome:
    """Generative rule for one area: layers plus within-area connection scheme."""

    name: str
    layers: Sequence[LayerGenome] = field(default_factory=tuple)
    inter_connections: Sequence[ConnectionRuleGenome] = field(default_factory=tuple)
    pose: Mapping[str, Any] = field(
        default_factory=lambda: {
            "plane": "xy",
            "rotation_deg": 0.0,
            "translation": (0.0, 0.0, 0.0),
            "value_tag": "relative",
        }
    )


@dataclass(frozen=True)
class PseudoGenome:
    """A finite, model-defined generative specification of a neuronal phenotype.

    The genome declares structural rules only. Development (``develop``) maps
    ``(G, K_D)`` to a :class:`NeuronalTensor` whose composition satisfies the
    genome-declared constraints; the tensor carries the development provenance
    (genome identity hash, schema version, development seed, development
    parameters, phenotype hash).
    """

    name: str
    schema_version: str = PSEUDOGENOME_SCHEMA_VERSION
    description: str = ""
    areas: Sequence[AreaGenome] = field(default_factory=tuple)
    area_connections: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    development_parameters: Mapping[str, Any] = field(default_factory=dict)
    # Compact between-area rules, expanded by ``develop`` into explicit
    # area connections (see :func:`expand_area_connection_rules`).
    area_connection_rules: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    # P-023 per-mechanism kinetics table: {mechanism_kind: tau_ms}.
    # ``develop`` puts each connection's mechanism tau into its
    # StaticParams.dT_ms and refuses a mechanism with no entry here.
    mechanism_tau_ms: Mapping[str, float] = field(default_factory=dict)
    # {mechanism_kind: E_rev_mV}, put into StaticParams.reversal_potentials_mV.
    # The conductance (adex) route requires it; current-based routes carry it
    # as metadata. As in mechanism_tau_ms, an entry no connection uses is allowed.
    mechanism_reversal_mV: Mapping[str, float] = field(default_factory=dict)
    # One registered emitter for the whole genome (None = undeclared = the
    # RuntimeConfiguration's choice) and its {cell_type: {param: value}}.
    emitter: Optional[str] = None
    emitter_params: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # Network size at which each w_mech is declared. A constructed edge weighs
    # w_mech / sqrt(N); with N_ref declared, ``develop`` scales every w_mech by
    # sqrt(N / N_ref), so an edge weighs w_mech / sqrt(N_ref) at every size and
    # adding layers or areas does not weaken existing synapses (None = undeclared).
    weight_reference_n: Optional[float] = None
    # What fixes the random draws of a connection (None = undeclared = its place
    # in the rule list, so appending an area with rules of its own redraws the
    # links between areas). "endpoints" keys them by the declaring list, the two
    # ends (area, layer, cell type), the mechanism and a counter among rules of
    # that list that share those.
    connection_streams: Optional[str] = None


CONNECTION_STREAMS = ("endpoints",)
AREA_CONNECTION_RULE_KINDS = ("exponential_distance",)
_EXPONENTIAL_DISTANCE_KEYS = (
    "positions", "p_max", "decay", "traversal_ms", "source", "targets", "mechanism")
_AREA_RULE_KEYS = frozenset({"kind", *_EXPONENTIAL_DISTANCE_KEYS, "p_min", "w_mech"})
_AREA_RULE_END_KEYS = frozenset({"layer", "neuron_type"})
_RULE_OPTIONAL_KEYS = ("probability", "delay_ms", "w_mech", "sampling", "in_degree")
_AREA_CONNECTION_KEYS = frozenset({
    "source_area", "source_layer", "source_neuron_type",
    "target_area", "target_layer", "target_neuron_type",
    "mechanism", *_RULE_OPTIONAL_KEYS})
# z_range is absent: a layer's z always comes from its depth_band.
_GEOMETRY_KEYS = frozenset({"distribution", "x_range", "y_range", "value_tag"})
_POSE_KEYS = frozenset({"plane", "rotation_deg", "translation", "value_tag"})


def _refuse_unknown_keys(ref: str, raw: Iterable[str], allowed: frozenset[str]) -> None:
    """Refuse a key ``develop`` would not consume, instead of dropping it."""
    unknown = sorted(str(k) for k in raw if k not in allowed)
    if unknown:
        raise ValueError(f"{ref}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def _check_placement(ref: str, raw: Mapping[str, Any], allowed: frozenset[str]) -> None:
    """Check a geometry or pose mapping; development places everything relatively."""
    _refuse_unknown_keys(ref, raw, allowed)
    if raw.get("value_tag", "relative") != "relative":
        raise ValueError(f"{ref}: value_tag must be 'relative'; got {raw['value_tag']!r}")


def _field_names(cls: type) -> frozenset[str]:
    return frozenset(f.name for f in fields(cls))


def _finite(ref: str, value: Any) -> float:
    """A finite real number (not bool/str) as a plain float."""
    if not is_finite_real_scalar(value):
        raise ValueError(f"{ref} must be a finite number; got {value!r}")
    return float(value)


def _strict_int(ref: str, value: Any) -> int:
    """An exact integer (not bool/float/str) as a plain int."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{ref} must be an integer; got {value!r}")
    return int(value)


def _unit_float(rule_ref: str, name: str, value: Any, lo: float, hi: float,
                lo_open: bool = False) -> float:
    v = _finite(f"{rule_ref}: {name}", value)
    if v > hi or v < lo or (lo_open and v == lo):
        bound = f"({lo}, {hi}]" if lo_open else f"[{lo}, {hi}]"
        raise ValueError(f"{rule_ref}: {name} must be in {bound}; got {value!r}")
    return v


def _check_xy_range(ref: str, key: str, value: Any) -> tuple[float, float]:
    """Validate a geometry x_range/y_range as a 2-element finite list/tuple with lo <= hi."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{ref}: {key} must be a 2-element list or tuple; got {value!r}")
    lo = _finite(f"{ref}: {key}[0]", value[0])
    hi = _finite(f"{ref}: {key}[1]", value[1])
    if lo > hi:
        raise ValueError(f"{ref}: {key} must satisfy lo <= hi; got {(lo, hi)!r}")
    return (lo, hi)


def _str_keyed_mapping(ref: str, raw: Mapping[Any, Any], value_fn: Any) -> dict[str, Any]:
    """Copy a mapping keyed by ``str(k)``, rejecting colliding keys."""
    out: dict[str, Any] = {}
    for k, v in raw.items():
        sk = str(k)
        if sk in out:
            raise ValueError(f"{ref}: colliding key {sk!r}")
        out[sk] = value_fn(k, v)
    return out


def _positive_gain(ref: str, value: Any) -> float:
    """A projection gain: a real number (not bool/str), finite and > 0."""
    try:
        v = _finite(f"{ref}: w_mech", value)
    except ValueError:
        raise ValueError(f"{ref}: w_mech must be finite and > 0; got {value!r}") from None
    if v <= 0.0:
        raise ValueError(f"{ref}: w_mech must be finite and > 0; got {value!r}")
    return v


def _validate_connection_rule_fields(
    ref: str,
    *,
    probability: Any,
    delay_ms: Any,
    sampling: Any,
    in_degree: Any,
) -> None:
    """Validate optional rule sampler/timing fields matching tensor connection contracts."""
    if probability is not None:
        probability = _finite(f"{ref}: probability", probability)
    checked_prob = _check_connection_probability(probability, label=ref)
    if delay_ms is not None:
        ms = _finite(f"{ref}: delay_ms", delay_ms)
        if ms < 0.0:
            raise ValueError(f"{ref}: delay_ms must be finite and >= 0; got {delay_ms!r}")
    checked_sampling = _check_connection_sampling(sampling, label=ref)
    checked_degree = _check_connection_in_degree(in_degree, label=ref, sampling=checked_sampling)
    if checked_prob is not None and checked_degree is not None:
        raise ValueError(
            f"{ref}: probability and in_degree are mutually exclusive; declare one or neither"
        )
    if checked_sampling == "fixed_indegree" and checked_degree is None:
        raise ValueError(
            f"{ref}: sampling='fixed_indegree' requires in_degree"
        )
    if checked_degree is not None and checked_sampling not in (
        None, "fixed_indegree", "multinomial",
    ):
        raise ValueError(
            f"{ref}: in_degree requires sampling in (None, 'fixed_indegree', 'multinomial'); "
            f"got {checked_sampling!r}"
        )


def expand_area_connection_rules(genome: "PseudoGenome") -> list[dict[str, Any]]:
    """Explicit ``area_connections`` entries derived from the genome's compact rules.

    ``exponential_distance``: each named area sits at a declared relative
    hierarchy position ``h`` in [0, 1]. For every ordered pair ``(a, b)``,
    ``a != b``, with relative distance ``d = |h_a - h_b|``:

        probability = p_max * exp(-d / decay)
        delay_ms    = d * traversal_ms

    ``traversal_ms`` is the conduction time across the whole hierarchy
    (``d = 1``), so the delay is relative distance over a relative conduction
    velocity; no physical length is declared. Pairs with
    ``probability < p_min`` (default 0) are omitted. Optional ``w_mech``
    (default 1.0) is the projection gain, carried to
    ``AreaConnection.plastic.w_mech``. One entry per target
    population in ``targets``; each entry records the index of its rule.
    """
    out: list[dict[str, Any]] = []
    for k, rule in enumerate(genome.area_connection_rules):
        ref = f"area_connection_rules[{k}]"
        if not isinstance(rule, Mapping) or rule.get("kind") not in AREA_CONNECTION_RULE_KINDS:
            raise ValueError(f"{ref}: kind must be one of {AREA_CONNECTION_RULE_KINDS}")
        _refuse_unknown_keys(ref, rule, _AREA_RULE_KEYS)
        missing = [key for key in _EXPONENTIAL_DISTANCE_KEYS if key not in rule]
        if missing:
            raise ValueError(f"{ref}: missing {missing}")
        raw_positions = rule["positions"]
        if not isinstance(raw_positions, Mapping):
            raise ValueError(f"{ref}: positions must be a mapping; got {type(raw_positions).__name__}")
        positions: dict[str, float] = {}
        for a, h in raw_positions.items():
            sa = str(a)
            if sa in positions:
                raise ValueError(f"{ref}: positions has colliding key {sa!r}")
            positions[sa] = _unit_float(ref, f"positions[{a!r}]", h, 0.0, 1.0)
        if len(positions) < 2:
            raise ValueError(f"{ref}: positions must name at least two areas")
        p_max = _unit_float(ref, "p_max", rule["p_max"], 0.0, 1.0, lo_open=True)
        try:
            decay = _finite(f"{ref}: decay", rule["decay"])
        except ValueError:
            raise ValueError(f"{ref}: decay must be finite and > 0; got {rule['decay']!r}")
        if decay <= 0.0:
            raise ValueError(f"{ref}: decay must be finite and > 0; got {rule['decay']!r}")
        try:
            traversal = _finite(f"{ref}: traversal_ms", rule["traversal_ms"])
        except ValueError:
            raise ValueError(
                f"{ref}: traversal_ms must be finite and >= 0; got {rule['traversal_ms']!r}")
        if traversal < 0.0:
            raise ValueError(
                f"{ref}: traversal_ms must be finite and >= 0; got {rule['traversal_ms']!r}")
        p_min = _unit_float(ref, "p_min", rule.get("p_min", 0.0), 0.0, 1.0)
        w_mech = _positive_gain(ref, rule.get("w_mech", 1.0))
        src_raw = rule["source"]
        if not isinstance(src_raw, Mapping):
            raise ValueError(f"{ref}.source must be a mapping; got {type(src_raw).__name__}")
        src = dict(src_raw)
        targets_raw = rule["targets"]
        if isinstance(targets_raw, (str, bytes, bytearray)) or not isinstance(targets_raw, Sequence) or not targets_raw:
            raise ValueError(f"{ref}.targets must be a non-empty sequence of mappings")
        targets: list[dict[str, Any]] = []
        for t in targets_raw:
            if not isinstance(t, Mapping):
                raise ValueError(f"{ref}.targets entries must be mappings; got {type(t).__name__}")
            targets.append(dict(t))
        for role, end in [("source", src), *(("targets", t) for t in targets)]:
            _refuse_unknown_keys(f"{ref}.{role}", end, _AREA_RULE_END_KEYS)
            missing_end = sorted(k for k in _AREA_RULE_END_KEYS if k not in end)
            if missing_end:
                raise ValueError(f"{ref}.{role}: missing required key(s) {missing_end}")
        for a in positions:
            for b in positions:
                if a == b:
                    continue
                d = abs(positions[a] - positions[b])
                p = p_max * math.exp(-d / decay)
                if p <= 0.0 or p < p_min:
                    continue
                for tgt in targets:
                    out.append({
                        "source_area": a,
                        "source_layer": str(src["layer"]),
                        "source_neuron_type": str(src["neuron_type"]),
                        "target_area": b,
                        "target_layer": str(tgt["layer"]),
                        "target_neuron_type": str(tgt["neuron_type"]),
                        "mechanism": str(rule["mechanism"]),
                        "probability": p,
                        "delay_ms": d * traversal,
                        "w_mech": w_mech,
                        "rule_index": k,
                    })
    return out


# --------------------------------------------------------------------------- #
# Serialization
# --------------------------------------------------------------------------- #


def _canonical(obj: Any) -> Any:
    """Canonicalize a JSON-safe object (sorted keys, tuples -> lists) for hashing."""
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k in obj:
            sk = str(k)
            if sk in out:
                raise ValueError(f"colliding mapping key after stringification: {sk!r}")
            out[sk] = _canonical(obj[k])
        return {k: out[k] for k in sorted(out.keys())}
    if isinstance(obj, (list, tuple)):
        return [_canonical(x) for x in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        return float(obj)
    if isinstance(obj, str) or obj is None:
        return obj
    raise TypeError(f"cannot canonicalize {type(obj).__name__}")


def genome_rules_hash(genome: PseudoGenome) -> str:
    """Deterministic sha256 of the generative rules (excludes ``description``)."""
    payload = {
        "schema_version": genome.schema_version,
        "name": genome.name,
        "development_parameters": dict(genome.development_parameters),
        "areas": [_area_to_dict(a) for a in genome.areas],
        "area_connections": [dict(c) for c in genome.area_connections],
    }
    if genome.area_connection_rules:  # absent key keeps rule-free genomes' hashes stable
        payload["area_connection_rules"] = [dict(r) for r in genome.area_connection_rules]
    if genome.mechanism_tau_ms:  # absent key keeps tau-free genomes' hashes stable
        payload["mechanism_tau_ms"] = _str_keyed_mapping(
            "mechanism_tau_ms",
            genome.mechanism_tau_ms,
            lambda k, v: _finite(f"mechanism_tau_ms[{k!r}]", v),
        )
    payload.update(_declared_optional_fields(genome))
    blob = json.dumps(
        _canonical(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def phenotype_sha256(tensor: NeuronalTensor) -> str:
    """Deterministic sha256 of the developed phenotype (provenance excluded)."""
    payload = dict(tensor.to_dict())
    payload.pop("provenance", None)
    blob = json.dumps(
        _canonical(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _declared_optional_fields(genome: PseudoGenome) -> dict[str, Any]:
    """Optional genome fields, present only when declared (stable hashes)."""
    out: dict[str, Any] = {}
    if genome.mechanism_reversal_mV:
        out["mechanism_reversal_mV"] = _str_keyed_mapping(
            "mechanism_reversal_mV",
            genome.mechanism_reversal_mV,
            lambda k, v: _finite(f"mechanism_reversal_mV[{k!r}]", v),
        )
    if genome.emitter is not None:
        out["emitter"] = genome.emitter
    if genome.emitter_params:
        out["emitter_params"] = _str_keyed_mapping(
            "emitter_params",
            genome.emitter_params,
            lambda _k, v: dict(v),
        )
    if genome.weight_reference_n is not None:
        out["weight_reference_n"] = _finite("weight_reference_n", genome.weight_reference_n)
    if genome.connection_streams is not None:
        out["connection_streams"] = genome.connection_streams
    return out


def _declared_rule_fields(rule: ConnectionRuleGenome) -> dict[str, Any]:
    """Optional rule fields, present only when declared (stable hashes)."""
    return {k: getattr(rule, k) for k in _RULE_OPTIONAL_KEYS if getattr(rule, k) is not None}


def _area_to_dict(area: AreaGenome) -> dict[str, Any]:
    return {
        "name": area.name,
        "pose": dict(area.pose),
        "layers": [
            {
                "name": layer.name,
                "n_neurons": layer.n_neurons,
                "depth_band": list(layer.depth_band),
                "cell_type_fractions": dict(layer.cell_type_fractions),
                "fraction_tolerance": {
                    k: list(v) for k, v in layer.fraction_tolerance.items()
                },
                "geometry": dict(layer.geometry),
                "relative_sizes": dict(layer.relative_sizes),
                **({"drive": {k: _finite(f"layer {layer.name!r}: drive[{k!r}]", v) for k, v in layer.drive.items()}}
                   if layer.drive else {}),
            }
            for layer in area.layers
        ],
        "inter_connections": [
            {
                "source_layer": c.source_layer,
                "source_neuron_type": c.source_neuron_type,
                "target_layer": c.target_layer,
                "target_neuron_type": c.target_neuron_type,
                "mechanism": c.mechanism,
                **_declared_rule_fields(c),
            }
            for c in area.inter_connections
        ],
    }


def _parse_layer(raw: Mapping[str, Any]) -> LayerGenome:
    lname = str(raw["name"])
    _refuse_unknown_keys(f"layer {raw.get('name')!r}", raw, _field_names(LayerGenome))
    n_neurons = _strict_int(f"layer {lname!r}: n_neurons", raw["n_neurons"])
    raw_band = raw["depth_band"]
    if isinstance(raw_band, (str, bytes, bytearray)) or not isinstance(raw_band, Sequence) or len(raw_band) != 2:
        raise ValueError(f"layer {lname!r}: depth_band must be a 2-element sequence; got {raw_band!r}")
    depth_band = (
        _finite(f"layer {lname!r}: depth_band[0]", raw_band[0]),
        _finite(f"layer {lname!r}: depth_band[1]", raw_band[1]),
    )
    fraction_tolerance: dict[str, tuple[float, float]] = {}
    for k, v in raw.get("fraction_tolerance", {}).items():
        if isinstance(v, (str, bytes, bytearray)) or not isinstance(v, Sequence) or len(v) != 2:
            raise ValueError(
                f"layer {lname!r}: tolerance band {k!r} must be a 2-element sequence; got {v!r}"
            )
        fraction_tolerance[k] = (
            _finite(f"layer {lname!r}: tolerance band {k!r}[0]", v[0]),
            _finite(f"layer {lname!r}: tolerance band {k!r}[1]", v[1]),
        )
    return LayerGenome(
        name=lname,
        n_neurons=n_neurons,
        depth_band=depth_band,
        cell_type_fractions=dict(raw["cell_type_fractions"]),
        fraction_tolerance=fraction_tolerance,
        geometry=_canonical_geometry(dict(raw.get("geometry", {}))),
        relative_sizes=dict(raw.get("relative_sizes", {})),
        drive=dict(raw.get("drive", {})),
    )


def _canonical_geometry(geometry: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize geometry range values (``x_range``/``y_range``)
    to tuples so a load(save(G)) roundtrip is semantically equal to G."""
    out = dict(geometry)
    for key in ("x_range", "y_range"):
        if key in out:
            val = out[key]
            if not isinstance(val, (list, tuple)):
                raise ValueError(f"geometry {key} must be a list or tuple; got {val!r}")
            out[key] = tuple(_finite(f"geometry {key}[{i}]", x) for i, x in enumerate(val))
    return out


def _canonical_pose(pose: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize pose ``translation`` to a tuple (semantic roundtrip)."""
    out = dict(pose)
    if "translation" in out:
        val = out["translation"]
        if not isinstance(val, (list, tuple)):
            raise ValueError(f"pose translation must be a list or tuple; got {val!r}")
        out["translation"] = tuple(_finite(f"pose translation[{i}]", x) for i, x in enumerate(val))
    return out


def _parse_rule(raw: Mapping[str, Any]) -> ConnectionRuleGenome:
    _refuse_unknown_keys("connection rule", raw, _field_names(ConnectionRuleGenome))
    return ConnectionRuleGenome(
        source_layer=str(raw["source_layer"]),
        source_neuron_type=str(raw["source_neuron_type"]),
        target_layer=str(raw["target_layer"]),
        target_neuron_type=str(raw["target_neuron_type"]),
        mechanism=str(raw["mechanism"]),
        **{k: raw.get(k) for k in _RULE_OPTIONAL_KEYS},
    )


def pseudogenome_from_dict(raw: Mapping[str, Any]) -> PseudoGenome:
    """Build a :class:`PseudoGenome` from a JSON-safe dict (``pseudogenome_v1``).

    Unknown schema versions are rejected explicitly (no silent
    interpretation as v1); a registered migration path is the only way to
    consume a future schema. A key that no genome, area, layer or
    within-area rule field consumes is refused here; keys inside ``geometry``,
    ``pose`` and the between-area entries are checked by
    :func:`validate_genome`, which ``develop`` runs. Top-level ``provenance``
    and ``*_provenance`` notes are admitted and are not part of the genome.
    """
    declared = str(raw.get("schema_version", PSEUDOGENOME_SCHEMA_VERSION))
    if declared != PSEUDOGENOME_SCHEMA_VERSION:
        raise ValueError(
            f"PseudoGenome declares schema_version={declared!r}; "
            f"this package only supports {PSEUDOGENOME_SCHEMA_VERSION!r}. "
            f"Register a migration path to load future schemas."
        )
    _refuse_unknown_keys(
        f"PseudoGenome {str(raw.get('name', ''))!r}",
        [k for k in raw if k != "provenance" and not str(k).endswith("_provenance")],
        _field_names(PseudoGenome))
    areas = []
    for area_raw in raw.get("areas", []):
        _refuse_unknown_keys(
            f"area {area_raw.get('name')!r}", area_raw, _field_names(AreaGenome))
        areas.append(
            AreaGenome(
                name=str(area_raw["name"]),
                layers=tuple(_parse_layer(layer) for layer in area_raw.get("layers", [])),
                inter_connections=tuple(_parse_rule(c) for c in area_raw.get("inter_connections", [])),
                pose=_canonical_pose(dict(area_raw.get("pose", {}))),
            )
        )
    tau_raw = raw.get("mechanism_tau_ms", {})
    if not isinstance(tau_raw, Mapping):
        raise ValueError(
            f"PseudoGenome {str(raw.get('name', ''))!r}: mechanism_tau_ms must be "
            f"a mapping of mechanism kind to tau_ms, got {tau_raw!r}"
        )
    mechanism_tau_ms: dict[str, float] = {}
    for kind, tau in tau_raw.items():
        skind = str(kind)
        if skind in mechanism_tau_ms:
            raise ValueError(
                f"PseudoGenome mechanism_tau_ms: colliding key {skind!r}"
            )
        try:
            tau_ms = _finite(f"PseudoGenome mechanism_tau_ms[{kind!r}]", tau)
        except ValueError:
            raise ValueError(
                f"PseudoGenome mechanism_tau_ms[{kind!r}] must be a number in ms; "
                f"got {tau!r}"
            )
        if tau_ms <= 0.0:
            raise ValueError(
                f"PseudoGenome mechanism_tau_ms[{kind!r}] must be finite and > 0; "
                f"got {tau!r}"
            )
        mechanism_tau_ms[skind] = tau_ms
    return PseudoGenome(
        name=str(raw["name"]),
        schema_version=declared,
        description=str(raw.get("description", "")),
        areas=tuple(areas),
        area_connections=tuple(dict(c) for c in raw.get("area_connections", [])),
        development_parameters=dict(raw.get("development_parameters", {})),
        area_connection_rules=tuple(dict(r) for r in raw.get("area_connection_rules", [])),
        mechanism_tau_ms=mechanism_tau_ms,
        mechanism_reversal_mV=_str_keyed_mapping(
            "PseudoGenome mechanism_reversal_mV",
            raw.get("mechanism_reversal_mV", {}),
            lambda _k, v: v,
        ),
        emitter=raw.get("emitter"),
        emitter_params=_str_keyed_mapping(
            "PseudoGenome emitter_params",
            raw.get("emitter_params", {}),
            lambda _k, v: dict(v),
        ),
        weight_reference_n=raw.get("weight_reference_n"),
        connection_streams=raw.get("connection_streams"),
    )


def genomes_dir() -> Path:
    """Path to the shipped canonical PseudoGenome JSON library."""
    return Path(__file__).resolve().parent / "genomes"


def list_canonical_pseudogenomes() -> list[str]:
    """Names (without ``.json``) of every canonical PseudoGenome shipped."""
    return sorted(p.stem for p in genomes_dir().glob("*.json"))


def load_pseudogenome(path: str | Path | Mapping[str, Any]) -> PseudoGenome:
    """Load a PseudoGenome from a JSON file (or dict)."""
    if isinstance(path, Mapping):
        return pseudogenome_from_dict(path)
    raw = load_json(Path(path))
    return pseudogenome_from_dict(raw)


def load_canonical_pseudogenome(name: str) -> PseudoGenome:
    """Load a canonical PseudoGenome by name from :func:`genomes_dir`."""
    stem = name[:-5] if name.endswith(".json") else name
    path = genomes_dir() / f"{stem}.json"
    if not path.exists():
        available = ", ".join(list_canonical_pseudogenomes())
        raise FileNotFoundError(
            f"No canonical PseudoGenome named {stem!r} in {genomes_dir()}. "
            f"Available: {available}"
        )
    return load_pseudogenome(path)


def save_pseudogenome(genome: PseudoGenome, path: str | Path) -> str:
    """Serialize a PseudoGenome as JSON (data, never code).

    ``schema_version`` is preserved verbatim from the in-memory genome;
    serialization never silently upgrades or downgrades schema versions.
    """
    payload = dict(_area_to_dict_outer(genome))
    payload["schema_version"] = genome.schema_version
    save_json(payload, Path(path))
    return str(path)


def _area_to_dict_outer(genome: PseudoGenome) -> dict[str, Any]:
    out = {
        "name": genome.name,
        "description": genome.description,
        "development_parameters": dict(genome.development_parameters),
        "areas": [_area_to_dict(a) for a in genome.areas],
        "area_connections": [dict(c) for c in genome.area_connections],
    }
    if genome.area_connection_rules:
        out["area_connection_rules"] = [dict(r) for r in genome.area_connection_rules]
    if genome.mechanism_tau_ms:
        out["mechanism_tau_ms"] = _str_keyed_mapping(
            "mechanism_tau_ms",
            genome.mechanism_tau_ms,
            lambda k, v: _finite(f"mechanism_tau_ms[{k!r}]", v),
        )
    out.update(_declared_optional_fields(genome))
    return out


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_genome(genome: PseudoGenome) -> None:
    """Validate genome structure; raise ``ValueError`` on any violation."""
    if not genome.name:
        raise ValueError("PseudoGenome.name must be non-empty")
    if not genome.areas:
        raise ValueError("PseudoGenome must declare at least one area")
    if genome.weight_reference_n is not None:
        # Keeps 1 / sqrt(N_ref) well inside float32: far beyond it every edge would weigh 0 or inf.
        if not 1e-60 <= _finite("weight_reference_n", genome.weight_reference_n) <= 1e60:
            raise ValueError(f"weight_reference_n must be in [1e-60, 1e60]; got {genome.weight_reference_n!r}")
    if genome.connection_streams is not None and genome.connection_streams not in CONNECTION_STREAMS:
        raise ValueError(
            f"connection_streams must be one of {list(CONNECTION_STREAMS)}; got {genome.connection_streams!r}")
    area_names: set[str] = set()
    for area in genome.areas:
        if area.name in area_names:
            raise ValueError(f"duplicate area name {area.name!r}")
        area_names.add(area.name)
        _check_placement(f"area {area.name!r} pose", area.pose, _POSE_KEYS)
        if "rotation_deg" in area.pose:
            _finite(f"area {area.name!r} pose rotation_deg", area.pose["rotation_deg"])
        if "translation" in area.pose:
            tr = area.pose["translation"]
            if not isinstance(tr, (list, tuple)) or len(tr) != 3:
                raise ValueError(
                    f"area {area.name!r} pose translation must be a 3-element list or tuple; got {tr!r}"
                )
            for idx, v in enumerate(tr):
                _finite(f"area {area.name!r} pose translation[{idx}]", v)
        if not area.layers:
            raise ValueError(f"area {area.name!r} must declare at least one layer")
        layer_names: set[str] = set()
        for layer in area.layers:
            if layer.name in layer_names:
                raise ValueError(f"duplicate layer name {layer.name!r} in area {area.name!r}")
            layer_names.add(layer.name)
            n_neurons = _strict_int(f"layer {layer.name!r}: n_neurons", layer.n_neurons)
            if n_neurons <= 0:
                raise ValueError(
                    f"layer {layer.name!r}: n_neurons must be positive, got {layer.n_neurons}"
                )
            if isinstance(layer.depth_band, (str, bytes, bytearray)) or not isinstance(layer.depth_band, Sequence) or len(layer.depth_band) != 2:
                raise ValueError(
                    f"layer {layer.name!r}: depth_band must be a 2-element sequence, got {layer.depth_band!r}"
                )
            lo = _finite(f"layer {layer.name!r}: depth_band[0]", layer.depth_band[0])
            hi = _finite(f"layer {layer.name!r}: depth_band[1]", layer.depth_band[1])
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(
                    f"layer {layer.name!r}: depth_band must satisfy 0 <= lo < hi <= 1, "
                    f"got {layer.depth_band}"
                )
            parsed_fracs: dict[str, float] = {}
            for ct, frac in layer.cell_type_fractions.items():
                f = _finite(f"layer {layer.name!r}: cell type {ct!r} fraction", frac)
                if not (0.0 <= f <= 1.0):
                    raise ValueError(
                        f"layer {layer.name!r}: cell type {ct!r} fraction must be in "
                        f"[0, 1], got {frac}"
                    )
                parsed_fracs[ct] = f
            total = sum(parsed_fracs.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"layer {layer.name!r}: cell_type_fractions must sum to 1, got {total}"
                )
            parsed_tols: dict[str, tuple[float, float]] = {}
            for ct, band in layer.fraction_tolerance.items():
                if ct not in parsed_fracs:
                    raise ValueError(
                        f"layer {layer.name!r}: tolerance for undeclared cell type {ct!r}"
                    )
                if isinstance(band, (str, bytes, bytearray)) or not isinstance(band, Sequence) or len(band) != 2:
                    raise ValueError(
                        f"layer {layer.name!r}: tolerance band {ct!r} must be a 2-element sequence, got {band!r}"
                    )
                tlo = _finite(f"layer {layer.name!r}: tolerance band {ct!r}[0]", band[0])
                thi = _finite(f"layer {layer.name!r}: tolerance band {ct!r}[1]", band[1])
                if not (0.0 <= tlo <= thi <= 1.0):
                    raise ValueError(
                        f"layer {layer.name!r}: tolerance band {ct!r} must satisfy "
                        f"0 <= lo <= hi <= 1, got {(tlo, thi)}"
                    )
                base = parsed_fracs[ct]
                if not (tlo <= base <= thi):
                    raise ValueError(
                        f"layer {layer.name!r}: base fraction {ct!r}={base} lies outside "
                        f"its declared tolerance band {(tlo, thi)}"
                    )
                parsed_tols[ct] = (tlo, thi)
            _check_placement(f"layer {layer.name!r} geometry", layer.geometry, _GEOMETRY_KEYS)
            for key in ("x_range", "y_range"):
                if key in layer.geometry:
                    _check_xy_range(f"layer {layer.name!r} geometry", key, layer.geometry[key])
            for what, table in (("relative_sizes", layer.relative_sizes), ("drive", layer.drive)):
                for ct in table:
                    if ct not in parsed_fracs:
                        raise ValueError(
                            f"layer {layer.name!r}: {what} for undeclared cell type {ct!r}")
            for ct, value in layer.relative_sizes.items():
                rs = _finite(f"layer {layer.name!r}: relative_sizes[{ct!r}]", value)
                if rs <= 0.0:
                    raise ValueError(
                        f"layer {layer.name!r}: relative_sizes[{ct!r}] must be finite and > 0; got {value!r}"
                    )
            for ct, value in layer.drive.items():
                _finite(f"layer {layer.name!r}: drive[{ct!r}]", value)
            frac_lower_sum = sum(
                parsed_tols.get(ct, (f, f))[0]
                for ct, f in parsed_fracs.items()
            )
            frac_upper_sum = sum(
                parsed_tols.get(ct, (f, f))[1]
                for ct, f in parsed_fracs.items()
            )
            if not (frac_lower_sum <= 1.0 + 1e-9 and frac_upper_sum >= 1.0 - 1e-9):
                raise ValueError(
                    f"layer {layer.name!r}: tolerance bands jointly infeasible "
                    f"(sum lo={frac_lower_sum:.4f}, sum hi={frac_upper_sum:.4f}); "
                    f"a feasible probability vector requires sum(lo) <= 1 <= sum(hi)"
                )
        layer_map = {layer.name: layer for layer in area.layers}
        for rule in area.inter_connections:
            for role in ("source_layer", "target_layer"):
                if getattr(rule, role) not in layer_map:
                    raise ValueError(
                        f"area {area.name!r}: connection rule references unknown "
                        f"{role} {getattr(rule, role)!r}"
                    )
            for role in ("source_neuron_type", "target_neuron_type"):
                lname = (
                    rule.source_layer
                    if role == "source_neuron_type"
                    else rule.target_layer
                )
                if getattr(rule, role) not in layer_map[lname].cell_type_fractions:
                    raise ValueError(
                        f"area {area.name!r}: connection rule references unknown "
                        f"{role} {getattr(rule, role)!r} in layer {lname!r}"
                    )
            rule_ref = f"area {area.name!r} connection rule"
            if rule.w_mech is not None:
                _positive_gain(rule_ref, rule.w_mech)
            _validate_connection_rule_fields(
                rule_ref,
                probability=rule.probability,
                delay_ms=rule.delay_ms,
                sampling=rule.sampling,
                in_degree=rule.in_degree,
            )

    _str_keyed_mapping("genome mechanism_tau_ms", genome.mechanism_tau_ms, lambda _k, v: v)
    for kind, tau in dict(genome.mechanism_tau_ms).items():
        try:
            tau_ms = _finite(f"genome mechanism_tau_ms[{kind!r}]", tau)
        except ValueError:
            raise ValueError(
                f"genome mechanism_tau_ms[{kind!r}] must be a number in ms; got {tau!r}"
            )
        if tau_ms <= 0.0:
            raise ValueError(
                f"genome mechanism_tau_ms[{kind!r}] must be finite and > 0; got {tau!r}"
            )

    _str_keyed_mapping("genome mechanism_reversal_mV", genome.mechanism_reversal_mV, lambda _k, v: v)
    for kind, reversal in genome.mechanism_reversal_mV.items():
        _finite(f"genome mechanism_reversal_mV[{kind!r}]", reversal)
        if kind not in genome.mechanism_tau_ms:
            raise ValueError(
                f"genome mechanism_reversal_mV names {kind!r}, which has no "
                f"mechanism_tau_ms entry; declared: {sorted(genome.mechanism_tau_ms)}")

    _str_keyed_mapping("genome emitter_params", genome.emitter_params, lambda _k, v: v)
    if genome.emitter is None and genome.emitter_params:
        raise ValueError("genome declares emitter_params without an emitter")
    if genome.emitter is not None:
        check_emitter_params(genome.emitter, None)
        declared_types = {
            ct for a in genome.areas for layer in a.layers for ct in layer.cell_type_fractions}
        for ct, emitter_params in genome.emitter_params.items():
            if ct not in declared_types:
                raise ValueError(f"genome emitter_params for undeclared cell type {ct!r}")
            check_emitter_params(genome.emitter, emitter_params)

    # Derived entries are checked exactly like declared ones.
    for raw in [*genome.area_connections, *expand_area_connection_rules(genome)]:
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"area_connections entries must be mappings, got {type(raw).__name__}"
            )
        for area_role in ("source_area", "target_area"):
            aname = str(raw.get(area_role, ""))
            if aname not in area_names:
                raise ValueError(
                    f"area_connections entry references unknown {area_role} {aname!r}"
                )
        for area_role, layer_role in (
            ("source_area", "source_layer"),
            ("target_area", "target_layer"),
        ):
            aname = str(raw.get(area_role, ""))
            lname = str(raw.get(layer_role, ""))
            layer_map = {layer.name: layer for layer in next(
                a for a in genome.areas if a.name == aname
            ).layers}
            if lname not in layer_map:
                raise ValueError(
                    f"area_connections entry references unknown {layer_role} {lname!r} "
                    f"in area {aname!r}"
                )
        for area_role, layer_role, nt_role in (
            ("source_area", "source_layer", "source_neuron_type"),
            ("target_area", "target_layer", "target_neuron_type"),
        ):
            aname = str(raw.get(area_role, ""))
            lname = str(raw.get(layer_role, ""))
            nt = str(raw.get(nt_role, ""))
            layer = next(
                layer for a in genome.areas if a.name == aname
                for layer in a.layers if layer.name == lname
            )
            if nt not in layer.cell_type_fractions:
                raise ValueError(
                    f"area_connections entry references unknown {nt_role} {nt!r} "
                    f"in layer {lname!r}"
                )
        _positive_gain("area_connections entry", raw.get("w_mech", 1.0))
        _validate_connection_rule_fields(
            "area_connections entry",
            probability=raw.get("probability"),
            delay_ms=raw.get("delay_ms"),
            sampling=raw.get("sampling"),
            in_degree=raw.get("in_degree"),
        )
    for i, raw in enumerate(genome.area_connections):
        _refuse_unknown_keys(f"area_connections[{i}]", raw, _AREA_CONNECTION_KEYS)


def declared_constraints(genome: PseudoGenome) -> dict[str, Any]:
    """Machine-readable genome-level constraints (used by tests and audits).

    Returns a dict with per-area, per-layer exact neuron counts and integer
    cell-type count bands derived from the declared fraction tolerance.
    """
    out: dict[str, Any] = {"schema_version": genome.schema_version, "areas": {}}
    for area in genome.areas:
        area_entry: dict[str, Any] = {"layers": {}}
        for layer in area.layers:
            bands: dict[str, list[int]] = {}
            for ct, frac in layer.cell_type_fractions.items():
                tol = layer.fraction_tolerance.get(ct, (frac, frac))
                bands[ct] = [
                    int(math.floor(layer.n_neurons * tol[0])),
                    int(math.ceil(layer.n_neurons * tol[1])),
                ]
            area_entry["layers"][layer.name] = {
                "n_neurons": layer.n_neurons,
                "cell_type_count_bands": bands,
            }
        out["areas"][area.name] = area_entry
    return out


# --------------------------------------------------------------------------- #
# Development
# --------------------------------------------------------------------------- #


def _bisect_box_simplex(
    z: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
    target: float,
) -> list[float]:
    """Solve clip(z_i - mu, lo_i, hi_i) summing to ``target`` for one bounded cluster."""
    n = len(z)
    shift = 0.5 * min(z) + 0.5 * max(z)
    z_s = [x - shift for x in z]

    def f(mu: float) -> float:
        return sum(min(max(z_s[i] - mu, lo[i]), hi[i]) for i in range(n)) - target

    mu_lo = min(z_s[i] - hi[i] for i in range(n))
    mu_hi = max(z_s[i] - lo[i] for i in range(n))
    for _ in range(200):
        mid = 0.5 * mu_lo + 0.5 * mu_hi
        if mid == mu_lo or mid == mu_hi:
            break
        if f(mid) > 0.0:
            mu_lo = mid
        else:
            mu_hi = mid
    mu = 0.5 * mu_lo + 0.5 * mu_hi
    return [min(max(z_s[i] - mu, lo[i]), hi[i]) for i in range(n)]


def _project_box_simplex(
    z: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
) -> list[float]:
    """Project ``z`` onto the box-constrained simplex.

    ``C = {p : sum_i p_i = 1, lo_i <= p_i <= hi_i}``.

    Deterministic KKT bisection on the dual variable ``mu``:

        p_i = clip(z_i - mu, lo_i, hi_i),   sum(p) = 1.

    ``p`` is non-increasing in ``mu``, so a simple bisection on ``f(mu) =
    sum(clip(z - mu, lo, hi)) - 1`` converges deterministically. Coordinates
    separated by more than ``max(hi) - min(lo)`` cannot be simultaneously
    interior, so partitioning by that span keeps bisection well-conditioned
    even for huge finite ``z``. Requires ``sum(lo) <= 1 <= sum(hi)`` (joint
    feasibility, enforced by ``validate_genome``); raises ``ValueError``
    otherwise.
    """
    n = len(z)
    z_f = [_finite("box-simplex z", x) for x in z]
    lo_f = [float(x) for x in lo]
    hi_f = [float(x) for x in hi]
    if sum(lo_f) > 1.0 + 1e-9 or sum(hi_f) < 1.0 - 1e-9:
        raise ValueError(
            f"box-constrained simplex infeasible: sum(lo)={sum(lo_f):.4f}, "
            f"sum(hi)={sum(hi_f):.4f}"
        )

    order = sorted(range(n), key=z_f.__getitem__)
    max_span = max(hi_f) - min(lo_f)
    clusters: list[list[int]] = [[order[0]]]
    for idx in order[1:]:
        prev = clusters[-1][-1]
        if (z_f[idx] - z_f[prev]) <= max_span:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    p = list(lo_f)
    above_hi = 0.0
    below_lo = sum(lo_f)
    for cluster in reversed(clusters):
        c_lo = sum(lo_f[i] for i in cluster)
        c_hi = sum(hi_f[i] for i in cluster)
        below_lo -= c_lo
        target = 1.0 - above_hi - below_lo
        if target >= c_hi:
            for i in cluster:
                p[i] = hi_f[i]
            above_hi += c_hi
        elif target <= c_lo:
            above_hi += c_lo
        else:
            solved = _bisect_box_simplex(
                [z_f[i] for i in cluster],
                [lo_f[i] for i in cluster],
                [hi_f[i] for i in cluster],
                target,
            )
            for i, val in zip(cluster, solved):
                p[i] = val
            break

    s = sum(p)
    if abs(s - 1.0) > 1e-9:
        raise ValueError(f"box-simplex projection did not converge (sum={s:.12f})")
    return p


def _allocate_counts(
    layer: LayerGenome,
    sigma: float,
    key: jax.Array,
) -> dict[str, int]:
    """Allocate exact integer cell-type counts for ``n_neurons`` neurons.

    With declared tolerance bands and ``sigma > 0``, base fractions are
    jittered with Gaussian noise (deterministic in the PRNG key) and then
    projected onto the box-constrained simplex (bands + sum-to-one) by
    ``_project_box_simplex``; counts are then allocated by the
    largest-remainder method so they sum exactly to ``n_neurons``. Without
    declared tolerance, base fractions are used exactly.
    """
    n = layer.n_neurons
    types = list(layer.cell_type_fractions.keys())
    base = {ct: _finite(f"layer {layer.name!r}: cell type {ct!r} fraction", layer.cell_type_fractions[ct]) for ct in types}
    base_sum = sum(base.values())
    if abs(base_sum - 1.0) > 1e-6 or base_sum <= 0.0:
        raise ValueError(
            f"layer {layer.name!r}: cell_type_fractions must sum to 1, got {base_sum}"
        )
    if base_sum != 1.0:
        base = {ct: v / base_sum for ct, v in base.items()}
    bands = layer.fraction_tolerance

    if sigma > 0.0 and bands:
        z = jax.random.normal(key, shape=(len(types),))
        lo = [
            bands[ct][0] if ct in bands else float(base[ct]) for ct in types
        ]
        hi = [
            bands[ct][1] if ct in bands else float(base[ct]) for ct in types
        ]
        z_vals = [float(z[i]) for i in range(len(types))]
        max_abs_z = max((abs(v) for v in z_vals), default=0.0)
        eff_sigma = (
            min(sigma, 1e150 / max_abs_z)
            if max_abs_z > 0.0 and sigma > 1e150 / max_abs_z
            else sigma
        )
        jittered = [base[ct] + eff_sigma * z_vals[i] for i, ct in enumerate(types)]
        p = _project_box_simplex(jittered, lo, hi)
        weighted = {ct: n * p[i] for i, ct in enumerate(types)}
    else:
        weighted = {ct: n * base[ct] for ct in types}

    floors = {ct: int(w) for ct, w in weighted.items()}
    remainder = n - sum(floors.values())
    if remainder < 0:
        raise ValueError(
            f"layer {layer.name!r}: fractional allocation exceeds n_neurons={n}"
        )
    if remainder > 0:
        order = sorted(types, key=lambda ct: weighted[ct] - floors[ct], reverse=True)
        for i, ct in enumerate(order):
            if i >= remainder:
                break
            floors[ct] += 1
    assert sum(floors.values()) == n, (
        f"layer {layer.name!r}: allocated {sum(floors.values())} != n_neurons={n}"
    )
    return floors


def _check_realized_constraints(genome: PseudoGenome, tensor: NeuronalTensor) -> None:
    """Assert the developed tensor satisfies the genome-declared constraints."""
    for area in genome.areas:
        for layer in area.layers:
            realized = next(
                (cand for a in tensor.areas if a.name == area.name for cand in a.layers if cand.name == layer.name),
                None,
            )
            if realized is None:
                raise ValueError(f"developed tensor missing layer {layer.name!r}")
            if realized.n_neurons != layer.n_neurons:
                raise ValueError(
                    f"layer {layer.name!r}: developed {realized.n_neurons} neurons, "
                    f"genome declares {layer.n_neurons}"
                )
            counts = {nt.name: 0 for nt in realized.neuron_types}
            for nt in realized.neuron_types:
                if nt.fraction is None:
                    raise ValueError(
                        f"layer {layer.name!r} cell type {nt.name!r} has no realized fraction; "
                        "its count cannot be checked against the declared band"
                    )
                counts[nt.name] = int(round(realized.n_neurons * nt.fraction))
            if sum(counts.values()) != realized.n_neurons:
                raise ValueError(f"layer {layer.name!r}: counts do not sum to n_neurons")
            for ct, frac in layer.cell_type_fractions.items():
                tol = layer.fraction_tolerance.get(ct, (frac, frac))
                lo = int(math.floor(layer.n_neurons * tol[0]))
                if frac > 0.0:
                    lo = max(1, lo)  # a declared type with positive fraction realizes >= 1 cell
                hi = int(math.ceil(layer.n_neurons * tol[1]))
                if not (lo <= counts.get(ct, 0) <= hi):
                    raise ValueError(
                        f"layer {layer.name!r} cell type {ct!r}: count {counts.get(ct, 0)} "
                        f"outside declared band [{lo}, {hi}]"
                    )


#: Development parameters `develop` consumes; any other key is refused.
_DEVELOPMENT_PARAMETER_KEYS = frozenset({"fraction_jitter_sigma"})


def develop(
    genome: PseudoGenome,
    seed: int = 0,
    *,
    development_parameters: Optional[Mapping[str, Any]] = None,
) -> NeuronalTensor:
    """Develop a PseudoGenome into a NeuronalTensor.

    Parameters
    ----------
    genome:
        The generative specification.
    seed:
        Development PRNG key (domain ``K_D``). The same genome and seed
        reproduce the exact same phenotype; different seeds realize different
        phenotypes within the genome-declared constraint bands.
    development_parameters:
        Optional overrides merged over the genome's declared development
        parameters (e.g. ``{"fraction_jitter_sigma": 0.0}`` to disable
        population-composition jitter).

    Returns
    -------
    NeuronalTensor
        The terminal structural phenotype, carrying development provenance
        (genome identity hash, schema version, development seed, development
        parameters, phenotype hash) in ``tensor.provenance``.

    Notes
    -----
    The returned tensor is a build-time specification: geometry positions and
    edge realization are resolved by the ordinary ``construct``/``simulate``
    pipeline under the runtime PRNG domain ``K_S`` (``RuntimeConfiguration``).
    Development determines structure; construction realizes it.

    Kinetics (P-023) come from the genome's ``mechanism_tau_ms`` table: each
    developed connection carries its mechanism's tau in
    ``StaticParams.dT_ms``. A connection whose mechanism has no table entry
    is refused (``ValueError``) rather than defaulted. A declared
    ``mechanism_reversal_mV`` entry goes to
    ``StaticParams.reversal_potentials_mV`` beside it.

    With ``weight_reference_n`` declared, each connection's ``w_mech`` is
    multiplied by ``sqrt(N / weight_reference_n)``, ``N`` the developed neuron
    count, which cancels the ``1 / sqrt(N)`` applied at construction.

    With ``connection_streams = "endpoints"`` declared, each connection gets a
    ``stream`` label naming its declaring list, ends, mechanism and occurrence
    in that list, so its random draws no longer depend on the rules of other
    lists, or on rules with other ends or mechanisms.

    A declared ``emitter`` (with ``emitter_params``) and the layer ``drive``
    become the matching ``NeuronType`` fields, so ``construct`` needs a
    ``RuntimeConfiguration`` naming the same emitter.
    """
    validate_genome(genome)
    tau_table = _str_keyed_mapping(
        "mechanism_tau_ms",
        genome.mechanism_tau_ms,
        lambda k, v: _finite(f"mechanism_tau_ms[{k!r}]", v),
    )

    def _tau_for(mechanism: str, ref: str) -> float:
        if mechanism not in tau_table:
            raise ValueError(
                f"P-023: {ref} uses mechanism {mechanism!r} with no entry in genome "
                "mechanism_tau_ms; time constants are required, never defaulted"
            )
        return tau_table[mechanism]

    def _static_for(mechanism: str, ref: str) -> StaticParams:
        reversal = genome.mechanism_reversal_mV
        return StaticParams(
            dT_ms=_tau_for(mechanism, ref),
            reversal_potentials_mV=(
                {mechanism: float(reversal[mechanism])} if mechanism in reversal else {}),
        )

    params = dict(genome.development_parameters)
    if development_parameters is not None:
        params.update(development_parameters)
    unknown = sorted(str(k) for k in params if k not in _DEVELOPMENT_PARAMETER_KEYS)
    if unknown:
        raise ValueError(
            f"unknown development parameter(s) {unknown}; develop consumes only "
            f"{sorted(_DEVELOPMENT_PARAMETER_KEYS)}, and would record the others as applied"
        )
    sigma = _finite("fraction_jitter_sigma", params.get("fraction_jitter_sigma", 0.0))
    if sigma < 0.0:
        raise ValueError(f"fraction_jitter_sigma must be >= 0; got {sigma!r}")

    gain = 1.0
    if genome.weight_reference_n is not None:
        n_total = sum(layer.n_neurons for area in genome.areas for layer in area.layers)
        gain = math.sqrt(n_total / float(genome.weight_reference_n))

    occurrences: Counter[tuple[str, ...]] = Counter()

    def _stream(*rule: str) -> Optional[str]:
        """JSON, since a joined string could read the same for two different sets of names."""
        if genome.connection_streams is None:
            return None
        occurrences[rule] += 1
        return json.dumps([*rule, occurrences[rule] - 1])

    seed_int = _strict_int("develop seed", seed)
    key = jax.random.PRNGKey(seed_int)
    areas: list[Area] = []
    value_origins: dict[str, Any] = {}
    for area in genome.areas:
        key, area_key = jax.random.split(key)
        layers: list[Layer] = []
        value_origins[f"areas.{area.name}.pose"] = {
            field: (ORIGIN_DECLARED if field in area.pose else ORIGIN_DEFAULT)
            for field in ("plane", "rotation_deg", "translation")}
        for layer in area.layers:
            area_key, layer_key = jax.random.split(area_key)
            counts = _allocate_counts(layer, sigma, layer_key)
            value_origins[f"areas.{area.name}.layers.{layer.name}"] = {
                # A layer without a tolerance band ignores the jitter (exact split).
                "counts": (ORIGIN_SAMPLED if sigma > 0 and layer.fraction_tolerance
                           else ORIGIN_DERIVED),
                "geometry": {
                    "distribution": (ORIGIN_DECLARED
                                     if "distribution" in layer.geometry
                                     else ORIGIN_DEFAULT),
                    "x_range": (ORIGIN_DECLARED
                                if "x_range" in layer.geometry
                                else ORIGIN_DEFAULT),
                    "y_range": (ORIGIN_DECLARED
                                if "y_range" in layer.geometry
                                else ORIGIN_DEFAULT),
                    # z_range always comes from the declared depth band.
                    "z_range": ORIGIN_DECLARED},
            }
            total = sum(counts.values())
            neuron_types = [
                NeuronType.make(
                    ct,
                    relative_size=layer.relative_sizes.get(ct),
                    fraction=count / total,
                    emitter=genome.emitter,
                    emitter_params=genome.emitter_params.get(ct),
                    drive=layer.drive.get(ct),
                )
                for ct, count in counts.items()
            ]
            geom_raw = dict(layer.geometry)
            x_range = _check_xy_range(
                f"layer {layer.name!r} geometry", "x_range", geom_raw.get("x_range", (0.0, 1.0))
            )
            y_range = _check_xy_range(
                f"layer {layer.name!r} geometry", "y_range", geom_raw.get("y_range", (0.0, 1.0))
            )
            layers.append(
                Layer(
                    name=layer.name,
                    neuron_types=neuron_types,
                    geometry=Geometry3D(
                        distribution=str(geom_raw.get("distribution", "uniform_random")),
                        x_range=x_range,
                        y_range=y_range,
                        z_range=tuple(float(v) for v in layer.depth_band),
                        value_tag="relative",
                    ),
                    n_neurons=layer.n_neurons,
                )
            )
        connections = [
            InterConnection(
                source_layer=c.source_layer,
                source_neuron_type=c.source_neuron_type,
                target_layer=c.target_layer,
                target_neuron_type=c.target_neuron_type,
                mechanism=c.mechanism,
                static=_static_for(
                    c.mechanism,
                    f"area {area.name!r} inter_connection "
                    f"{c.source_layer}.{c.source_neuron_type}->"
                    f"{c.target_layer}.{c.target_neuron_type}",
                ),
                plastic=PlasticParams(w_mech=gain * (1.0 if c.w_mech is None else c.w_mech)),
                delay_ms=c.delay_ms,
                probability=c.probability,
                sampling=c.sampling,
                in_degree=c.in_degree,
                stream=_stream("inter_connections", area.name, c.source_layer, c.source_neuron_type,
                               area.name, c.target_layer, c.target_neuron_type, c.mechanism),
            )
            for c in area.inter_connections
        ]
        pose_raw = dict(area.pose)
        tr_raw = pose_raw.get("translation", (0.0, 0.0, 0.0))
        if not isinstance(tr_raw, (list, tuple)) or len(tr_raw) != 3:
            raise ValueError(
                f"area {area.name!r} pose translation must be a 3-element list or tuple; got {tr_raw!r}"
            )
        pose = Pose3D(
            plane=str(pose_raw.get("plane", "xy")),
            rotation_deg=_finite(f"area {area.name!r} pose rotation_deg", pose_raw.get("rotation_deg", 0.0)),
            translation=tuple(
                _finite(f"area {area.name!r} pose translation[{idx}]", v)
                for idx, v in enumerate(tr_raw)
            ),
            value_tag="relative",
        )
        areas.append(
            Area(
                name=area.name,
                layers=layers,
                inter_connections=connections,
                pose=pose,
            )
        )

    area_connections: list[AreaConnection] = []
    derived = expand_area_connection_rules(genome)
    for i, raw in enumerate([*genome.area_connections, *derived]):
        mechanism = str(raw.get("mechanism", "monotonic_cable_synapse"))
        ends = {k: str(raw[k]) for k in (
            "source_area", "source_layer", "source_neuron_type",
            "target_area", "target_layer", "target_neuron_type")}
        area_connections.append(
            AreaConnection(
                **ends,
                mechanism=mechanism,
                static=_static_for(mechanism, f"area_connections[{i}]"),
                delay_ms=raw.get("delay_ms"),
                probability=raw.get("probability"),
                sampling=raw.get("sampling"),
                in_degree=raw.get("in_degree"),
                plastic=PlasticParams(w_mech=gain * float(raw.get("w_mech", 1.0))),
                stream=_stream("area_connection_rules" if "rule_index" in raw else "area_connections",
                               *ends.values(), mechanism),
            )
        )
        if "rule_index" in raw:
            value_origins[f"area_connections.{i}"] = {
                "probability": ORIGIN_DERIVED,
                "delay_ms": ORIGIN_DERIVED,
                "rule_index": raw["rule_index"],
            }

    tensor = NeuronalTensor(
        areas=areas,
        area_connections=area_connections,
        name=genome.name,
        provenance={
            "genome": genome.name,
            "genome_sha256": genome_rules_hash(genome),
            "schema_version": genome.schema_version,
            "development_seed": seed_int,
            "development_parameters": dict(params),
            "phenotype_sha256": None,  # set below
            # Per-value origins for the boundary doctrine: which stage
            # chose each completed value. Additive metadata only; the
            # realized phenotype is unchanged.
            "value_origins": value_origins,
        },
    )
    tensor.provenance["phenotype_sha256"] = phenotype_sha256(tensor)
    _check_realized_constraints(genome, tensor)
    return tensor


def _unwrap_neuronal_tensor(source: Any) -> NeuronalTensor:
    """Accept a ``NeuronalTensor`` directly or a ``Model`` exposing one."""
    if isinstance(source, NeuronalTensor):
        return source
    for attr in ("neuronal_tensor", "_neuronal_tensor", "tensor"):
        cand = getattr(source, attr, None)
        if isinstance(cand, NeuronalTensor):
            return cand
    raise TypeError(
        f"compress_to_jdna expects a NeuronalTensor or a Model exposing one, got {type(source).__name__}"
    )


def compress_to_jdna(
    source: Any,
    *,
    name: Optional[str] = None,
    description: str = "",
    fraction_tolerance_margin: float = 0.0,
) -> PseudoGenome:
    """Lossy structural/statistical compression of a ``NeuronalTensor`` (or ``Model``) to ``PseudoGenome``.

    Extracts area/layer counts, depth bands, realized cell-type fractions, relative sizes,
    per-type drives, within-area and between-area connection rules (probabilities, delays,
    weight gains, sampling, in-degrees), mechanism kinetics/reversals, and emitter metadata.
    Does **not** serialize individual synaptic edges bit-for-bit; evaluate round-trip fidelity
    with :func:`jdna_compression_report`.
    """
    margin = _finite("fraction_tolerance_margin", fraction_tolerance_margin)
    if margin < 0.0 or margin > 1.0:
        raise ValueError(f"fraction_tolerance_margin must be in [0, 1], got {fraction_tolerance_margin!r}")

    tensor = _unwrap_neuronal_tensor(source)
    mech_tau: dict[str, float] = {}
    mech_rev: dict[str, float] = {}
    emitter_seen = False
    emitter_name: Optional[str] = None
    emitter_params_seen: dict[str, dict[str, Any]] = {}

    def _collect_static(mechanism: str, static: StaticParams) -> None:
        dt_ms = _finite(f"mechanism {mechanism!r} dT_ms", static.dT_ms)
        if mechanism not in mech_tau:
            mech_tau[mechanism] = dt_ms
        elif not math.isclose(mech_tau[mechanism], dt_ms, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"conflicting dT_ms for mechanism {mechanism!r}: "
                f"{mech_tau[mechanism]!r} vs {dt_ms!r}"
            )
        if static.reversal_potentials_mV and mechanism in static.reversal_potentials_mV:
            rev = _finite(
                f"mechanism {mechanism!r} reversal_potentials_mV",
                static.reversal_potentials_mV[mechanism],
            )
            if mechanism not in mech_rev:
                mech_rev[mechanism] = rev
            elif not math.isclose(mech_rev[mechanism], rev, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"conflicting reversal_potentials_mV for mechanism {mechanism!r}: "
                    f"{mech_rev[mechanism]!r} vs {rev!r}"
                )

    def _preserve_in_degree(value: Any) -> int | float:
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            return int(value)
        return float(value)

    areas: list[AreaGenome] = []
    for area in tensor.areas:
        layers: list[LayerGenome] = []
        for layer in area.layers:
            if layer.geometry.value_tag != "relative":
                raise ValueError(
                    f"compress_to_jdna: area {area.name!r} layer {layer.name!r} geometry has "
                    f"value_tag={layer.geometry.value_tag!r}; JDNA only accepts value_tag='relative' "
                    "(convert coordinates to relative units before compressing)"
                )
            fracs: dict[str, float] = {}
            rel_sizes: dict[str, float] = {}
            drives: dict[str, float] = {}
            tols: dict[str, tuple[float, float]] = {}
            seen_ct: set[str] = set()
            n_none = 0
            raw_fracs: list[float] = []
            for nt in layer.neuron_types:
                if nt.name in seen_ct:
                    raise ValueError(
                        f"compress_to_jdna: duplicate neuron type {nt.name!r} "
                        f"in area {area.name!r} layer {layer.name!r}"
                    )
                seen_ct.add(nt.name)
                if nt.fraction is None:
                    n_none += 1
                else:
                    rf = _finite(
                        f"compress_to_jdna: area {area.name!r} layer {layer.name!r} "
                        f"cell type {nt.name!r} fraction",
                        nt.fraction,
                    )
                    if rf < 0.0:
                        raise ValueError(
                            f"compress_to_jdna: area {area.name!r} layer {layer.name!r} "
                            f"cell type {nt.name!r} fraction must be >= 0; got {nt.fraction!r}"
                        )
                    raw_fracs.append(rf)
            if 0 < n_none < len(layer.neuron_types):
                raise ValueError(
                    f"compress_to_jdna: area {area.name!r} layer {layer.name!r} "
                    "mixes None and declared cell-type fractions"
                )
            if n_none == len(layer.neuron_types) and layer.neuron_types:
                raw_fracs = [1.0 / len(layer.neuron_types)] * len(layer.neuron_types)
            f_sum = sum(raw_fracs)
            if layer.neuron_types and f_sum <= 0.0:
                raise ValueError(
                    f"compress_to_jdna: area {area.name!r} layer {layer.name!r} "
                    f"cell-type fractions must sum to > 0; got {f_sum!r}"
                )
            f_sum = f_sum or 1.0
            for nt, rf in zip(layer.neuron_types, raw_fracs):
                f = rf / f_sum
                fracs[nt.name] = f
                if nt.relative_size is not None:
                    rel_sizes[nt.name] = float(nt.relative_size)
                if nt.drive is not None:
                    drives[nt.name] = float(nt.drive)
                if margin > 0.0:
                    tols[nt.name] = (max(0.0, f - margin), min(1.0, f + margin))
                nt_emitter = None if nt.emitter is None else str(nt.emitter)
                if not emitter_seen:
                    emitter_seen = True
                    emitter_name = nt_emitter
                elif nt_emitter != emitter_name:
                    raise ValueError(
                        f"compress_to_jdna: conflicting emitter across neuron types: "
                        f"{emitter_name!r} vs {nt_emitter!r} "
                        f"(area {area.name!r}, layer {layer.name!r}, cell type {nt.name!r})"
                    )
                norm_params = dict(nt.emitter_params) if nt.emitter_params else {}
                if nt.name not in emitter_params_seen:
                    emitter_params_seen[nt.name] = norm_params
                elif emitter_params_seen[nt.name] != norm_params:
                    raise ValueError(
                        f"compress_to_jdna: conflicting emitter_params for cell type {nt.name!r}: "
                        f"{emitter_params_seen[nt.name]!r} vs {norm_params!r}"
                    )
            geom = {
                "distribution": str(layer.geometry.distribution),
                "x_range": tuple(float(v) for v in layer.geometry.x_range),
                "y_range": tuple(float(v) for v in layer.geometry.y_range),
                "value_tag": str(layer.geometry.value_tag),
            }
            layers.append(
                LayerGenome(
                    name=layer.name,
                    n_neurons=int(layer.n_neurons),
                    depth_band=tuple(float(v) for v in layer.geometry.z_range),
                    cell_type_fractions=fracs,
                    fraction_tolerance=tols,
                    geometry=geom,
                    relative_sizes=rel_sizes,
                    drive=drives,
                )
            )
        rules: list[ConnectionRuleGenome] = []
        for c in area.inter_connections:
            _collect_static(c.mechanism, c.static)
            rules.append(
                ConnectionRuleGenome(
                    source_layer=c.source_layer,
                    source_neuron_type=c.source_neuron_type,
                    target_layer=c.target_layer,
                    target_neuron_type=c.target_neuron_type,
                    mechanism=c.mechanism,
                    probability=None if c.probability is None else float(c.probability),
                    delay_ms=None if c.delay_ms is None else float(c.delay_ms),
                    w_mech=float(c.plastic.w_mech),
                    sampling=c.sampling,
                    in_degree=None if c.in_degree is None else _preserve_in_degree(c.in_degree),
                )
            )
        if area.pose.value_tag != "relative":
            raise ValueError(
                f"compress_to_jdna: area {area.name!r} pose has "
                f"value_tag={area.pose.value_tag!r}; JDNA only accepts value_tag='relative' "
                "(convert pose translation to relative units before compressing)"
            )
        pose = {
            "plane": str(area.pose.plane),
            "rotation_deg": float(area.pose.rotation_deg),
            "translation": tuple(float(v) for v in area.pose.translation),
            "value_tag": str(area.pose.value_tag),
        }
        areas.append(AreaGenome(name=area.name, layers=tuple(layers), inter_connections=tuple(rules), pose=pose))

    emitter_params = {ct: params for ct, params in emitter_params_seen.items() if params}

    between_rules: list[dict[str, Any]] = []
    for ac in tensor.area_connections:
        _collect_static(ac.mechanism, ac.static)
        entry: dict[str, Any] = {
            "source_area": ac.source_area,
            "source_layer": ac.source_layer,
            "source_neuron_type": ac.source_neuron_type,
            "target_area": ac.target_area,
            "target_layer": ac.target_layer,
            "target_neuron_type": ac.target_neuron_type,
            "mechanism": ac.mechanism,
            "w_mech": float(ac.plastic.w_mech),
        }
        if ac.probability is not None:
            entry["probability"] = float(ac.probability)
        if ac.delay_ms is not None:
            entry["delay_ms"] = float(ac.delay_ms)
        if ac.sampling is not None:
            entry["sampling"] = str(ac.sampling)
        if ac.in_degree is not None:
            entry["in_degree"] = _preserve_in_degree(ac.in_degree)
        between_rules.append(entry)

    src_hash = phenotype_sha256(tensor)
    desc = description or (
        f"structural_statistical_lossy compression of {tensor.name!r} "
        f"(source_phenotype_sha256={src_hash[:16]})"
    )
    genome = PseudoGenome(
        name=name or f"{tensor.name}_compressed",
        description=desc,
        areas=tuple(areas),
        area_connections=tuple(between_rules),
        development_parameters={"fraction_jitter_sigma": 0.0},
        mechanism_tau_ms=mech_tau,
        mechanism_reversal_mV=mech_rev,
        emitter=emitter_name,
        emitter_params=emitter_params,
    )
    validate_genome(genome)
    return genome


def jdna_compression_report(
    source_tensor: NeuronalTensor,
    genome: PseudoGenome,
    *,
    dev_seed: int = 0,
) -> dict[str, Any]:
    """Evaluate canonical size and round-trip structural fidelity of ``develop(genome)`` vs source."""
    reconstructed = develop(genome, seed=dev_seed)
    canonical_payload = json.dumps(
        _canonical(_area_to_dict_outer(genome)), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    genome_bytes = len(canonical_payload.encode("utf-8"))

    src_layers = {(a.name, ly.name): ly for a in source_tensor.areas for ly in a.layers}
    rec_layers = {(a.name, ly.name): ly for a in reconstructed.areas for ly in a.layers}
    layers_match = set(src_layers) == set(rec_layers)
    src_total = sum(ly.n_neurons for ly in src_layers.values())
    rec_total = sum(ly.n_neurons for ly in rec_layers.values())
    all_layer_keys = set(src_layers) | set(rec_layers)
    max_layer_count_err = max(
        (
            abs(
                (src_layers[k].n_neurons if k in src_layers else 0)
                - (rec_layers[k].n_neurons if k in rec_layers else 0)
            )
            for k in all_layer_keys
        ),
        default=0,
    )
    max_frac_err = 0.0
    for k in all_layer_keys:
        fs = (
            {
                nt.name: 0.0 if nt.fraction is None else _finite(
                    f"layer {k[1]!r} cell type {nt.name!r} fraction", nt.fraction
                )
                for nt in src_layers[k].neuron_types
            }
            if k in src_layers
            else {}
        )
        fr = (
            {
                nt.name: 0.0 if nt.fraction is None else _finite(
                    f"layer {k[1]!r} cell type {nt.name!r} fraction", nt.fraction
                )
                for nt in rec_layers[k].neuron_types
            }
            if k in rec_layers
            else {}
        )
        for ct in set(fs) | set(fr):
            max_frac_err = max(max_frac_err, abs(fs.get(ct, 0.0) - fr.get(ct, 0.0)))

    _RuleEntry = tuple[float | None, float, float | None, str | None, float | None, float]

    def _rule_map(
        t: NeuronalTensor,
    ) -> dict[tuple[str, ...], list[_RuleEntry]]:
        rm: dict[tuple[str, ...], list[_RuleEntry]] = {}
        for a in t.areas:
            for c in a.inter_connections:
                key = ("inter", a.name, c.source_layer, c.source_neuron_type, a.name, c.target_layer, c.target_neuron_type, c.mechanism)
                rm.setdefault(key, []).append((
                    None if c.probability is None else float(c.probability),
                    float(c.plastic.w_mech),
                    None if c.delay_ms is None else float(c.delay_ms),
                    None if c.sampling is None else str(c.sampling),
                    None if c.in_degree is None else float(c.in_degree),
                    float(c.static.dT_ms),
                ))
        for ac in t.area_connections:
            key = ("area", ac.source_area, ac.source_layer, ac.source_neuron_type, ac.target_area, ac.target_layer, ac.target_neuron_type, ac.mechanism)
            rm.setdefault(key, []).append((
                None if ac.probability is None else float(ac.probability),
                float(ac.plastic.w_mech),
                None if ac.delay_ms is None else float(ac.delay_ms),
                None if ac.sampling is None else str(ac.sampling),
                None if ac.in_degree is None else float(ac.in_degree),
                float(ac.static.dT_ms),
            ))
        return rm

    def _rule_sort_key(
        entry: _RuleEntry,
    ) -> tuple[bool, float, float, bool, float, bool, str, bool, float, float]:
        p, w, d, samp, deg, dt = entry
        return (
            p is None, 0.0 if p is None else p,
            w,
            d is None, 0.0 if d is None else d,
            samp is None, "" if samp is None else samp,
            deg is None, 0.0 if deg is None else deg,
            dt,
        )

    src_rm = _rule_map(source_tensor)
    rec_rm = _rule_map(reconstructed)
    max_prob_err = 0.0
    max_w_err = 0.0
    max_delay_err = 0.0
    max_in_degree_err = 0.0
    max_dt_err = 0.0
    sampling_mismatches = 0
    rule_count_mismatches = 0
    for k in set(src_rm) | set(rec_rm):
        s_list = sorted(src_rm.get(k, ()), key=_rule_sort_key)
        r_list = sorted(rec_rm.get(k, ()), key=_rule_sort_key)
        if len(s_list) != len(r_list):
            rule_count_mismatches += abs(len(s_list) - len(r_list))
        for (sp, sw, sd, ssamp, sdeg, sdt), (rp, rw, rd, rsamp, rdeg, rdt) in zip(s_list, r_list):
            if (sp is None) != (rp is None):
                max_prob_err = math.inf
            elif sp is not None and rp is not None:
                max_prob_err = max(max_prob_err, abs(sp - rp))
            max_w_err = max(max_w_err, abs(sw - rw))
            if (sd is None) != (rd is None):
                max_delay_err = math.inf
            elif sd is not None and rd is not None:
                max_delay_err = max(max_delay_err, abs(sd - rd))
            if ssamp != rsamp:
                sampling_mismatches += 1
            if (sdeg is None) != (rdeg is None):
                max_in_degree_err = math.inf
            elif sdeg is not None and rdeg is not None:
                max_in_degree_err = max(max_in_degree_err, abs(sdeg - rdeg))
            max_dt_err = max(max_dt_err, abs(sdt - rdt))

    return {
        "compression_kind": "structural_statistical_lossy",
        "genome_bytes": genome_bytes,
        "source_phenotype_sha256": phenotype_sha256(source_tensor),
        "reconstructed_phenotype_sha256": phenotype_sha256(reconstructed),
        "n_neurons": src_total,
        "n_areas": len(source_tensor.areas),
        "n_layers": len(src_layers),
        "n_within_rules": sum(len(a.inter_connections) for a in source_tensor.areas),
        "n_between_rules": len(source_tensor.area_connections),
        "total_neurons_match": src_total == rec_total,
        "layers_match": layers_match,
        "rules_match": (
            rule_count_mismatches == 0
            and math.isfinite(max_prob_err)
            and math.isfinite(max_delay_err)
            and sampling_mismatches == 0
            and math.isfinite(max_in_degree_err)
            and max_in_degree_err <= 1e-12
            and math.isfinite(max_dt_err)
            and max_dt_err <= 1e-12
        ),
        "rule_count_mismatches": int(rule_count_mismatches),
        "sampling_mismatches": int(sampling_mismatches),
        "max_layer_count_err": int(max_layer_count_err),
        "max_cell_type_fraction_err": float(max_frac_err),
        "max_prob_err": float(max_prob_err),
        "max_weight_err": float(max_w_err),
        "max_delay_err": float(max_delay_err),
        "max_in_degree_err": float(max_in_degree_err),
        "max_dt_ms_err": float(max_dt_err),
    }