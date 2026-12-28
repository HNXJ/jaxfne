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
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import jax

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


def _unit_float(rule_ref: str, name: str, value: Any, lo: float, hi: float,
                lo_open: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v > hi or v < lo or (lo_open and v == lo):
        bound = f"({lo}, {hi}]" if lo_open else f"[{lo}, {hi}]"
        raise ValueError(f"{rule_ref}: {name} must be in {bound}; got {value!r}")
    return v


def _positive_gain(ref: str, value: Any) -> float:
    """A projection gain: a real number (not bool/str), finite and > 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{ref}: w_mech must be finite and > 0; got {value!r}")
    return float(value)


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
        positions = {str(a): _unit_float(ref, f"positions[{a!r}]", h, 0.0, 1.0)
                     for a, h in dict(rule["positions"]).items()}
        if len(positions) < 2:
            raise ValueError(f"{ref}: positions must name at least two areas")
        p_max = _unit_float(ref, "p_max", rule["p_max"], 0.0, 1.0, lo_open=True)
        decay = float(rule["decay"])
        if not (math.isfinite(decay) and decay > 0.0):
            raise ValueError(f"{ref}: decay must be finite and > 0; got {rule['decay']!r}")
        traversal = float(rule["traversal_ms"])
        if not (math.isfinite(traversal) and traversal >= 0.0):
            raise ValueError(
                f"{ref}: traversal_ms must be finite and >= 0; got {rule['traversal_ms']!r}")
        p_min = _unit_float(ref, "p_min", rule.get("p_min", 0.0), 0.0, 1.0)
        w_mech = _positive_gain(ref, rule.get("w_mech", 1.0))
        src = dict(rule["source"])
        for role, end in [("source", src), *(("targets", t) for t in rule["targets"])]:
            _refuse_unknown_keys(f"{ref}.{role}", end, _AREA_RULE_END_KEYS)
        for a in positions:
            for b in positions:
                if a == b:
                    continue
                d = abs(positions[a] - positions[b])
                p = p_max * math.exp(-d / decay)
                if p < p_min:
                    continue
                for tgt in rule["targets"]:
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
        return {k: _canonical(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, (list, tuple)):
        return [_canonical(x) for x in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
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
        payload["mechanism_tau_ms"] = {str(k): float(v) for k, v in genome.mechanism_tau_ms.items()}
    payload.update(_declared_optional_fields(genome))
    blob = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def phenotype_sha256(tensor: NeuronalTensor) -> str:
    """Deterministic sha256 of the developed phenotype (provenance excluded)."""
    payload = dict(tensor.to_dict())
    payload.pop("provenance", None)
    blob = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _declared_optional_fields(genome: PseudoGenome) -> dict[str, Any]:
    """Optional genome fields, present only when declared (stable hashes)."""
    out: dict[str, Any] = {}
    if genome.mechanism_reversal_mV:
        out["mechanism_reversal_mV"] = {
            str(k): float(v) for k, v in genome.mechanism_reversal_mV.items()}
    if genome.emitter is not None:
        out["emitter"] = genome.emitter
    if genome.emitter_params:
        out["emitter_params"] = {str(k): dict(v) for k, v in genome.emitter_params.items()}
    if genome.weight_reference_n is not None:
        out["weight_reference_n"] = float(genome.weight_reference_n)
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
                **({"drive": {k: float(v) for k, v in layer.drive.items()}}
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
    _refuse_unknown_keys(f"layer {raw.get('name')!r}", raw, _field_names(LayerGenome))
    return LayerGenome(
        name=str(raw["name"]),
        n_neurons=int(raw["n_neurons"]),
        depth_band=tuple(float(x) for x in raw["depth_band"]),
        cell_type_fractions=dict(raw["cell_type_fractions"]),
        fraction_tolerance={
            k: tuple(float(x) for x in v) for k, v in raw.get("fraction_tolerance", {}).items()
        },
        geometry=_canonical_geometry(dict(raw.get("geometry", {}))),
        relative_sizes=dict(raw.get("relative_sizes", {})),
        drive=dict(raw.get("drive", {})),
    )


def _canonical_geometry(geometry: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize geometry range values (``x_range``/``y_range``)
    to tuples so a load(save(G)) roundtrip is semantically equal to G."""
    out = dict(geometry)
    for key in ("x_range", "y_range"):
        if key in out and not isinstance(out[key], tuple):
            out[key] = tuple(float(x) for x in out[key])
    return out


def _canonical_pose(pose: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize pose ``translation`` to a tuple (semantic roundtrip)."""
    out = dict(pose)
    if "translation" in out and not isinstance(out["translation"], tuple):
        out["translation"] = tuple(float(x) for x in out["translation"])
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
        try:
            tau_ms = float(tau)
        except (TypeError, ValueError):
            raise ValueError(
                f"PseudoGenome mechanism_tau_ms[{kind!r}] must be a number in ms; "
                f"got {tau!r}"
            )
        if not (math.isfinite(tau_ms) and tau_ms > 0.0):
            raise ValueError(
                f"PseudoGenome mechanism_tau_ms[{kind!r}] must be finite and > 0; "
                f"got {tau!r}"
            )
        mechanism_tau_ms[str(kind)] = tau_ms
    return PseudoGenome(
        name=str(raw["name"]),
        schema_version=declared,
        description=str(raw.get("description", "")),
        areas=tuple(areas),
        area_connections=tuple(dict(c) for c in raw.get("area_connections", [])),
        development_parameters=dict(raw.get("development_parameters", {})),
        area_connection_rules=tuple(dict(r) for r in raw.get("area_connection_rules", [])),
        mechanism_tau_ms=mechanism_tau_ms,
        mechanism_reversal_mV=dict(raw.get("mechanism_reversal_mV", {})),
        emitter=raw.get("emitter"),
        emitter_params={str(k): dict(v) for k, v in raw.get("emitter_params", {}).items()},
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
        out["mechanism_tau_ms"] = {str(k): float(v) for k, v in genome.mechanism_tau_ms.items()}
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
        if not area.layers:
            raise ValueError(f"area {area.name!r} must declare at least one layer")
        layer_names: set[str] = set()
        for layer in area.layers:
            if layer.name in layer_names:
                raise ValueError(f"duplicate layer name {layer.name!r} in area {area.name!r}")
            layer_names.add(layer.name)
            if layer.n_neurons <= 0:
                raise ValueError(
                    f"layer {layer.name!r}: n_neurons must be positive, got {layer.n_neurons}"
                )
            lo, hi = layer.depth_band
            if not (0.0 <= lo < hi <= 1.0):
                raise ValueError(
                    f"layer {layer.name!r}: depth_band must satisfy 0 <= lo < hi <= 1, "
                    f"got {layer.depth_band}"
                )
            total = sum(float(f) for f in layer.cell_type_fractions.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"layer {layer.name!r}: cell_type_fractions must sum to 1, got {total}"
                )
            for ct, frac in layer.cell_type_fractions.items():
                if not (0.0 <= float(frac) <= 1.0):
                    raise ValueError(
                        f"layer {layer.name!r}: cell type {ct!r} fraction must be in "
                        f"[0, 1], got {frac}"
                    )
            for ct, (tlo, thi) in layer.fraction_tolerance.items():
                if ct not in layer.cell_type_fractions:
                    raise ValueError(
                        f"layer {layer.name!r}: tolerance for undeclared cell type {ct!r}"
                    )
                if not (0.0 <= tlo <= thi <= 1.0):
                    raise ValueError(
                        f"layer {layer.name!r}: tolerance band {ct!r} must satisfy "
                        f"0 <= lo <= hi <= 1, got {(tlo, thi)}"
                    )
                base = float(layer.cell_type_fractions[ct])
                if not (tlo <= base <= thi):
                    raise ValueError(
                        f"layer {layer.name!r}: base fraction {ct!r}={base} lies outside "
                        f"its declared tolerance band {(tlo, thi)}"
                    )
            _check_placement(f"layer {layer.name!r} geometry", layer.geometry, _GEOMETRY_KEYS)
            for what, table in (("relative_sizes", layer.relative_sizes), ("drive", layer.drive)):
                for ct in table:
                    if ct not in layer.cell_type_fractions:
                        raise ValueError(
                            f"layer {layer.name!r}: {what} for undeclared cell type {ct!r}")
            for ct, value in layer.drive.items():
                _finite(f"layer {layer.name!r}: drive[{ct!r}]", value)
            frac_lower_sum = sum(
                float(layer.fraction_tolerance.get(ct, (f, f))[0])
                for ct, f in layer.cell_type_fractions.items()
            )
            frac_upper_sum = sum(
                float(layer.fraction_tolerance.get(ct, (f, f))[1])
                for ct, f in layer.cell_type_fractions.items()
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
            if rule.w_mech is not None:
                _positive_gain(f"area {area.name!r} connection rule", rule.w_mech)

    for kind, tau in dict(genome.mechanism_tau_ms).items():
        try:
            tau_ms = float(tau)
        except (TypeError, ValueError):
            raise ValueError(
                f"genome mechanism_tau_ms[{kind!r}] must be a number in ms; got {tau!r}"
            )
        if not (math.isfinite(tau_ms) and tau_ms > 0.0):
            raise ValueError(
                f"genome mechanism_tau_ms[{kind!r}] must be finite and > 0; got {tau!r}"
            )

    for kind, reversal in genome.mechanism_reversal_mV.items():
        _finite(f"genome mechanism_reversal_mV[{kind!r}]", reversal)
        if kind not in genome.mechanism_tau_ms:
            raise ValueError(
                f"genome mechanism_reversal_mV names {kind!r}, which has no "
                f"mechanism_tau_ms entry; declared: {sorted(genome.mechanism_tau_ms)}")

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
    sum(clip(z - mu, lo, hi)) - 1`` converges deterministically. Requires
    ``sum(lo) <= 1 <= sum(hi)`` (joint feasibility, enforced by
    ``validate_genome``); raises ``ValueError`` otherwise.
    """
    n = len(z)
    lo_f = [float(x) for x in lo]
    hi_f = [float(x) for x in hi]
    if sum(lo_f) > 1.0 + 1e-9 or sum(hi_f) < 1.0 - 1e-9:
        raise ValueError(
            f"box-constrained simplex infeasible: sum(lo)={sum(lo_f):.4f}, "
            f"sum(hi)={sum(hi_f):.4f}"
        )

    def f(mu: float) -> float:
        return sum(min(max(z[i] - mu, lo_f[i]), hi_f[i]) for i in range(n)) - 1.0

    mu_lo = min(z) - max(hi_f)
    mu_hi = max(z) - min(lo_f)
    for _ in range(200):
        mid = 0.5 * (mu_lo + mu_hi)
        if f(mid) > 0.0:
            mu_lo = mid
        else:
            mu_hi = mid
    mu = 0.5 * (mu_lo + mu_hi)
    p = [min(max(z[i] - mu, lo_f[i]), hi_f[i]) for i in range(n)]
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
    base = {ct: float(layer.cell_type_fractions[ct]) for ct in types}
    bands = layer.fraction_tolerance

    if sigma > 0.0 and bands:
        z = jax.random.normal(key, shape=(len(types),))
        lo = [
            bands[ct][0] if ct in bands else float(base[ct]) for ct in types
        ]
        hi = [
            bands[ct][1] if ct in bands else float(base[ct]) for ct in types
        ]
        jittered = [base[ct] + sigma * float(z[i]) for i, ct in enumerate(types)]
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
    tau_table = {str(k): float(v) for k, v in dict(genome.mechanism_tau_ms).items()}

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
    sigma = float(params.get("fraction_jitter_sigma", 0.0))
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

    key = jax.random.PRNGKey(int(seed))
    areas: list[Area] = []
    value_origins: dict[str, Any] = {}
    for area in genome.areas:
        key, area_key = jax.random.split(key)
        layers: list[Layer] = []
        pose_raw = dict(area.pose)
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
            x_range = tuple(float(v) for v in geom_raw.get("x_range", (0.0, 1.0)))
            y_range = tuple(float(v) for v in geom_raw.get("y_range", (0.0, 1.0)))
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
        pose = Pose3D(
            plane=str(pose_raw.get("plane", "xy")),
            rotation_deg=float(pose_raw.get("rotation_deg", 0.0)),
            translation=tuple(float(v) for v in pose_raw.get("translation", (0.0, 0.0, 0.0))),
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
            "development_seed": int(seed),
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
    margin = float(fraction_tolerance_margin)
    if margin < 0.0 or margin > 1.0 or not math.isfinite(margin):
        raise ValueError(f"fraction_tolerance_margin must be in [0, 1], got {fraction_tolerance_margin}")

    tensor = _unwrap_neuronal_tensor(source)
    mech_tau: dict[str, float] = {}
    mech_rev: dict[str, float] = {}
    emitter_name: Optional[str] = None
    emitter_params: dict[str, dict[str, Any]] = {}

    def _collect_static(mechanism: str, static: StaticParams) -> None:
        if mechanism not in mech_tau:
            mech_tau[mechanism] = float(static.dT_ms)
        if static.reversal_potentials_mV and mechanism in static.reversal_potentials_mV:
            if mechanism not in mech_rev:
                mech_rev[mechanism] = float(static.reversal_potentials_mV[mechanism])

    areas: list[AreaGenome] = []
    for area in tensor.areas:
        layers: list[LayerGenome] = []
        for layer in area.layers:
            fracs: dict[str, float] = {}
            rel_sizes: dict[str, float] = {}
            drives: dict[str, float] = {}
            tols: dict[str, tuple[float, float]] = {}
            raw_fracs = [
                float(nt.fraction) if nt.fraction is not None else 1.0 / max(1, len(layer.neuron_types))
                for nt in layer.neuron_types
            ]
            f_sum = sum(raw_fracs) or 1.0
            for nt, rf in zip(layer.neuron_types, raw_fracs):
                f = rf / f_sum
                fracs[nt.name] = f
                if nt.relative_size is not None:
                    rel_sizes[nt.name] = float(nt.relative_size)
                if nt.drive is not None:
                    drives[nt.name] = float(nt.drive)
                if margin > 0.0:
                    tols[nt.name] = (max(0.0, f - margin), min(1.0, f + margin))
                if nt.emitter is not None and emitter_name is None:
                    emitter_name = str(nt.emitter)
                if nt.emitter_params:
                    emitter_params.setdefault(nt.name, dict(nt.emitter_params))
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
                    in_degree=None if c.in_degree is None else float(c.in_degree),
                )
            )
        pose = {
            "plane": str(area.pose.plane),
            "rotation_deg": float(area.pose.rotation_deg),
            "translation": tuple(float(v) for v in area.pose.translation),
            "value_tag": str(area.pose.value_tag),
        }
        areas.append(AreaGenome(name=area.name, layers=tuple(layers), inter_connections=tuple(rules), pose=pose))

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
            entry["in_degree"] = float(ac.in_degree)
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
    canonical_payload = json.dumps(_area_to_dict_outer(genome), sort_keys=True, separators=(",", ":"))
    genome_bytes = len(canonical_payload.encode("utf-8"))

    src_layers = {(a.name, ly.name): ly for a in source_tensor.areas for ly in a.layers}
    rec_layers = {(a.name, ly.name): ly for a in reconstructed.areas for ly in a.layers}
    src_total = sum(ly.n_neurons for ly in src_layers.values())
    rec_total = sum(ly.n_neurons for ly in rec_layers.values())
    max_layer_count_err = max(
        abs(src_layers[k].n_neurons - rec_layers[k].n_neurons) for k in src_layers
    )
    max_frac_err = 0.0
    for k, ly_s in src_layers.items():
        ly_r = rec_layers[k]
        fs = {nt.name: float(nt.fraction or 0.0) for nt in ly_s.neuron_types}
        fr = {nt.name: float(nt.fraction or 0.0) for nt in ly_r.neuron_types}
        for ct in set(fs) | set(fr):
            max_frac_err = max(max_frac_err, abs(fs.get(ct, 0.0) - fr.get(ct, 0.0)))

    def _rule_map(t: NeuronalTensor) -> dict[tuple[str, ...], tuple[float | None, float, float | None]]:
        rm: dict[tuple[str, ...], tuple[float | None, float, float | None]] = {}
        for a in t.areas:
            for c in a.inter_connections:
                rm[(a.name, c.source_layer, c.source_neuron_type, a.name, c.target_layer, c.target_neuron_type, c.mechanism)] = (
                    None if c.probability is None else float(c.probability),
                    float(c.plastic.w_mech),
                    None if c.delay_ms is None else float(c.delay_ms),
                )
        for ac in t.area_connections:
            rm[(ac.source_area, ac.source_layer, ac.source_neuron_type, ac.target_area, ac.target_layer, ac.target_neuron_type, ac.mechanism)] = (
                None if ac.probability is None else float(ac.probability),
                float(ac.plastic.w_mech),
                None if ac.delay_ms is None else float(ac.delay_ms),
            )
        return rm

    src_rm = _rule_map(source_tensor)
    rec_rm = _rule_map(reconstructed)
    max_prob_err = 0.0
    max_w_err = 0.0
    max_delay_err = 0.0
    for k, (sp, sw, sd) in src_rm.items():
        rp, rw, rd = rec_rm[k]
        if sp is not None and rp is not None:
            max_prob_err = max(max_prob_err, abs(sp - rp))
        max_w_err = max(max_w_err, abs(sw - rw))
        if sd is not None and rd is not None:
            max_delay_err = max(max_delay_err, abs(sd - rd))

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
        "max_layer_count_err": int(max_layer_count_err),
        "max_cell_type_fraction_err": float(max_frac_err),
        "max_prob_err": float(max_prob_err),
        "max_weight_err": float(max_w_err),
        "max_delay_err": float(max_delay_err),
    }