"""Suite No. 2 population construction: per-layer/per-area neuron sampling,
cell-type composition, and within-area connectivity weight building.

Split out of ``jaxfne/_construct.py`` (Phase 2 defragmentation, 2026-07-20,
part of the 0.4.8-0.4.48 roadmap's Defragmentation wave 1). ``jaxfne/_construct.py``
re-exports every symbol here for backward compatibility -- import from
``jaxfne.core`` or ``jaxfne._construct``, not this module, unless you are
working on this split itself.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp

from .emitters import (
    IZHIKEVICH_CELL_TYPE_DEFAULTS,
    EdgeList,
    IzhikevichParams,
    izhikevich_params_from_labels,
    refresh_v_coefs,
)
from ._config import (
    Configuration,
    _check_cell_type_fractions,
    _check_str_key_collisions,
    _counts_from_fractions,
    _validate_layer_cell_types,
    edge_seed_from_metadata,
)
from ._construct_connectivity import _empty_edge_list, _interarea_W
from ._runtime_config import is_finite_real_scalar, refuse_float64_without_x64


# P-029: the _SUITE2_* tables below are versioned suite-2 experiment presets,
# not the canonical composition. Source of truth for canonical fractions is
# builders.CANONICAL_LAYER_CELL_TYPE_FRACTIONS (qualitative scaffold); the HDP
# lane default is hdp_network.HDP_LAYER_CELL_TYPE_FRAC_DEFAULT.
_SUITE2_LAYER_FRACTIONS = {
    "L1": (0.00, 0.10),
    "L2": (0.10, 0.25),
    "L3": (0.25, 0.45),
    "L4": (0.45, 0.55),
    "L5": (0.55, 0.85),
    "L6": (0.85, 1.00),
}

_SUITE2_LAYER_CELL_TYPES_V1 = {
    "L1": {"E": 0.75, "PV": 0.00, "SST": 0.00, "VIP": 0.25},
    "L2": {"E": 0.75, "PV": 0.05, "SST": 0.05, "VIP": 0.15},
    "L3": {"E": 0.75, "PV": 0.10, "SST": 0.10, "VIP": 0.05},
    "L4": {"E": 0.25, "PV": 0.45, "SST": 0.15, "VIP": 0.15},
    "L5": {"E": 0.15, "PV": 0.25, "SST": 0.30, "VIP": 0.30},
    "L6": {"E": 0.10, "PV": 0.20, "SST": 0.20, "VIP": 0.50},
}

_SUITE2_LAYER_CELL_TYPES_V4 = {
    "L1": {"E": 0.70, "PV": 0.00, "SST": 0.00, "VIP": 0.30},
    "L2": {"E": 0.70, "PV": 0.08, "SST": 0.06, "VIP": 0.16},
    "L3": {"E": 0.70, "PV": 0.12, "SST": 0.12, "VIP": 0.06},
    "L4": {"E": 0.30, "PV": 0.40, "SST": 0.15, "VIP": 0.15},
    "L5": {"E": 0.20, "PV": 0.25, "SST": 0.30, "VIP": 0.25},
    "L6": {"E": 0.15, "PV": 0.20, "SST": 0.25, "VIP": 0.40},
}

_SUITE2_PROXY_MODES = (
    "spikes", "V_m", "source", "LFP", "CSD", "EEG-proxy", "MEG-proxy", "EMM-proxy"
)


def _default_layer_cell_types() -> dict[str, dict[str, float]]:
    return {k: dict(v) for k, v in _SUITE2_LAYER_CELL_TYPES_V1.items()}


# Column k of a Configuration sits at x = k * AREA_X_SPACING_MM (mm); the
# NeuronalTensor pose overlay removes this offset before applying a Pose3D.
AREA_X_SPACING_MM = 2.0


def _layer_ranges_for(layers: Sequence[str], metadata: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    declared = metadata.get("layer_fractions") or _SUITE2_LAYER_FRACTIONS
    out: dict[str, tuple[float, float]] = {}
    missing = [str(layer) for layer in layers if str(layer) not in declared]
    if missing:
        n = len(layers)
        for idx, layer in enumerate(layers):
            out[str(layer)] = (idx / max(n, 1), (idx + 1) / max(n, 1))
        return out
    for layer in layers:
        z0, z1 = declared[str(layer)]
        out[str(layer)] = (float(z0), float(z1))
    return out


def _area_layer_cell_type_map(metadata: Mapping[str, Any], area: str) -> dict[str, dict[str, float]]:
    per_area = metadata.get("area_layer_cell_types", {}) or {}
    if area in per_area:
        return _validate_layer_cell_types(per_area[area], f"area_layer_cell_types[{area!r}]")
    base = metadata.get("layer_cell_types", None)
    if base:
        return _validate_layer_cell_types(base, "layer_cell_types")
    # A flat cell_types() declaration (metadata["cell_types"]) was previously
    # invisible here -- Configuration.cell_types() writes that key, but this
    # resolver only ever checked area_layer_cell_types/layer_cell_types, so a
    # bare .cell_types({...}) after .population()/.geometry() silently fell
    # through to the hardcoded _default_layer_cell_types() table below
    # instead (confirmed regression: {"E":0.5,"PV":0.5} at N=2 on layer "L4"
    # produced ["PV","VIP"], not ["E","PV"], because L4's hardcoded default is
    # {"E":0.25,"PV":0.45,"SST":0.15,"VIP":0.15}). Broadcasting the flat
    # declaration to every layer here closes that gap without touching
    # cell_types()'s own write behavior.
    flat = metadata.get("cell_types", None)
    if flat:
        if not isinstance(flat, Mapping):
            raise ValueError(f"cell_types must be a mapping; got {type(flat).__name__}")
        clean = _check_cell_type_fractions(flat)
        layers = metadata.get("layer_fractions") or _SUITE2_LAYER_FRACTIONS
        return {str(layer): dict(clean) for layer in layers}
    return _default_layer_cell_types()


def _area_layer_count_frac(metadata: Mapping[str, Any], area: str) -> dict[str, float] | None:
    """Per-layer neuron *population* fractions (count budget, NOT thickness).

    These are set by ``Configuration.population(...)`` and decouple how many
    neurons a layer gets from how thick it is (e.g. a thin but dense L2 holding
    more neurons than a thick but sparse L5). Resolution order: per-area override
    (``area_layer_count_frac``) -> global ``layer_count_frac`` -> ``None`` (caller
    falls back to the historical thickness-proportional allocation).
    """
    per_area = metadata.get("area_layer_count_frac", {}) or {}
    if area in per_area:
        raw = per_area[area]
        if not isinstance(raw, Mapping):
            raise ValueError(f"area_layer_count_frac[{area!r}] must be a mapping; got {type(raw).__name__}")
        return _check_cell_type_fractions(raw)
    base = metadata.get("layer_count_frac", None)
    if base:
        if not isinstance(base, Mapping):
            raise ValueError(f"layer_count_frac must be a mapping; got {type(base).__name__}")
        return _check_cell_type_fractions(base)
    return None


# Keys of make_eig_network's default cell-type mix (jaxfne/emitters.py): the
# declared composition when a configuration names no cell types anywhere.
_UNDECLARED_CELL_TYPES_DEFAULT = ("E", "PV", "SST", "VIP")


def _declared_cell_types(cfg: "Configuration") -> set[str]:
    """Cell types the configuration declares, whether or not count rounding
    builds one of each: the union of the keys of ``networks[0]["cell_types"]``,
    ``metadata["cell_types"]``, ``metadata["layer_cell_types"][*]`` and
    ``metadata["area_layer_cell_types"][*][*]``. Empty (nothing declared
    anywhere) falls back to the ``make_eig_network`` default mix, which is
    what the plain route builds then."""
    declared: set[str] = set()
    networks = getattr(cfg, "networks", None) or []
    if networks:
        for key in (networks[0].get("cell_types") or {}):
            declared.add(str(key))
    metadata = getattr(cfg, "metadata", None) or {}
    for key in (metadata.get("cell_types") or {}):
        declared.add(str(key))
    for per_layer in (metadata.get("layer_cell_types") or {}).values():
        for key in (per_layer or {}):
            declared.add(str(key))
    for per_area in (metadata.get("area_layer_cell_types") or {}).values():
        for per_layer in (per_area or {}).values():
            for key in (per_layer or {}):
                declared.add(str(key))
    if not declared:
        declared.update(_UNDECLARED_CELL_TYPES_DEFAULT)
    return declared


def _refuse_unmatched_baseline_drive(
    labels: Sequence[str],
    baseline: Mapping[str, Any] | None,
    declared: set[str],
) -> None:
    """Refuse a ``drive(baseline_drive_by_cell_type=)`` entry that is not a
    finite real number (metadata surgery bypassing ``drive()`` must fail as
    ValueError, not TypeError), or that names a cell type in neither the built
    population nor the declared composition -- unless it holds that cell
    type's emitter default (the ``drive()`` defaults name all four types). A
    declared-but-rounded-away type is accepted: the configuration names it, so
    the entry is a count artifact, not a dropped declaration."""
    present = set(labels)
    for cell_type, value in (baseline or {}).items():
        if not is_finite_real_scalar(value):
            raise ValueError(
                f"drive(baseline_drive_by_cell_type={{{cell_type!r}: {value!r}}}) is not realized: "
                "it takes a finite real number"
            )
        default = IZHIKEVICH_CELL_TYPE_DEFAULTS.get(str(cell_type), {}).get("drive")
        if str(cell_type) in present or str(cell_type) in declared:
            continue
        if default is not None and float(value) == float(default):
            continue
        raise ValueError(
            f"drive(baseline_drive_by_cell_type={{{cell_type!r}: {value!r}}}) is not realized: "
            f"no neuron of the built population has that label (labels: {sorted(present)}), "
            f"nor does the declared composition name it (declared: {sorted(declared)})"
        )


def _apply_baseline_drive(
    params: IzhikevichParams,
    metadata: Mapping[str, Any],
    declared: set[str],
) -> IzhikevichParams:
    """Apply ``drive(baseline_drive_by_cell_type=)`` to built parameters: a neuron whose
    label the map names takes that drive, the others keep their cell type's default,
    as ``izhikevich_params_from_labels(drive_overrides=)`` builds them."""
    import numpy as np

    from .inputs import baseline_drive_entries

    spec = metadata.get("drive")
    baseline = spec.get("baseline_drive_by_cell_type") if isinstance(spec, dict) else None
    _refuse_unmatched_baseline_drive(params.labels, baseline, declared)
    # Values come from the compiled baseline entries (defaults-filled in
    # drive() vocabulary order); a defaults-filled override map is
    # bit-identical to the historical partial/None application because the
    # defaults equal the emitter-table values the params were built from.
    overrides = {e.targets[0]: float(e.value) for e in baseline_drive_entries(metadata)}
    drive = [overrides.get(label, value) for label, value in zip(params.labels, np.asarray(params.drive).tolist())]
    return replace(params, drive=jnp.asarray(drive, dtype=params.drive.dtype))


def _apply_tensor_triple_drive(
    params: IzhikevichParams,
    neuron_rows: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    declared: set[str],
) -> IzhikevichParams:
    """Apply ``NeuronType.drive`` declarations bridged as ``tensor_triple_drive``.

    The bridge records one entry per declaring (area, layer, type) triple;
    each entry overrides the drive of every built neuron that triple
    selected, after ``drive(baseline_drive_by_cell_type=)`` and before
    ``cell_params()``. Absent metadata (every tensor without a declared
    drive) returns the params unchanged. An entry naming no built neuron is
    refused unless its cell type is in the declared composition (declared
    but rounded away: accepted, applies to no neuron); a non-finite drive
    (metadata surgery bypassing the bridge) fails as ValueError.
    """
    import numpy as np

    from .inputs import triple_drive_entries

    entries = metadata.get("tensor_triple_drive")
    if not entries:
        return params
    # Values and order come from the compiled triple entries (metadata
    # order); membership refusal below keeps this route's exact messages.
    compiled = triple_drive_entries(metadata)
    drive = np.array(np.asarray(params.drive).tolist(), dtype=float)
    for entry in compiled:
        area, layer, cell_type = entry.targets
        value: Any = float(entry.value)
        matched = sum(
            1
            for row in neuron_rows
            if str(row.get("area")) == area
            and str(row.get("layer")) == layer
            and str(row.get("cell_type")) == cell_type
        )
        if not matched:
            if str(cell_type) in declared:
                continue
            raise ValueError(
                f"tensor_triple_drive(area={area!r}, layer={layer!r}, "
                f"cell_type={cell_type!r}) is not realized: it matches no neuron "
                "of the built population"
            )
        for i, row in enumerate(neuron_rows):
            if (
                str(row.get("area")) == area
                and str(row.get("layer")) == layer
                and str(row.get("cell_type")) == cell_type
            ):
                drive[i] = float(value)
    return replace(params, drive=jnp.asarray(drive, dtype=params.drive.dtype))


def _apply_cell_params(
    params: IzhikevichParams,
    labels: Sequence[str],
    layer_labels: Sequence[str] | None,
    metadata: Mapping[str, Any],
    jdtype: Any,
    declared: set[str],
) -> IzhikevichParams:
    """Apply ``cell_params()`` declarations in order: each sets ``a``/``b``/``c``/``d``/
    ``drive``/``v0``/``u0`` of the neurons its ``cell_type``/``layer`` selector matches.
    ``layer_labels=None`` (an unlayered population) refuses a ``layer`` selector.
    A ``cell_type`` selector matching no neuron is refused unless the type is in
    the declared composition (declared but rounded away: accepted, applies to
    no neuron). A declared ``v0`` is refused while ``random_v0`` is on (the default),
    because the random initial potential would overwrite it."""
    import numpy as np

    decls = (metadata.get("circuit") or {}).get("cell_params") or []
    if not decls:
        return params
    arrays = {key: np.array(getattr(params, key)) for key in ("a", "b", "c", "d", "drive", "v0", "u0")}
    for decl in decls:
        selector = decl.get("selector", {})
        overrides = decl.get("params", {})
        if "v0" in overrides and metadata.get("random_v0", True):
            raise ValueError(
                f"cell_params(selector={dict(selector)!r}) declares v0, but random_v0 is on "
                "(the default): the random initial potential would overwrite it. Pass "
                "runtime(random_v0=False) to realize a declared v0."
            )
        if "layer" in selector and layer_labels is None:
            raise ValueError(
                f"cell_params(selector={dict(selector)!r}) is not realized on this construction "
                "route: it builds one unlayered population"
            )
        hits = _selector_hits(selector, labels, layer_labels)
        matched = len(hits)
        for key in arrays:
            if key not in overrides:
                continue
            value = overrides[key]
            if isinstance(value, (list, tuple)):
                if len(value) != matched:
                    raise ValueError(
                        f"cell_params(selector={dict(selector)!r}): {key!r} has {len(value)} values but the "
                        f"selector matches {matched} neurons; give one value per matched neuron or a scalar"
                    )
                for idx, elem in enumerate(value):
                    if not is_finite_real_scalar(elem):
                        raise ValueError(
                            f"cell_params(selector={dict(selector)!r}): {key!r}[{idx}] must be a "
                            f"finite real number; got {elem!r}"
                        )
                if matched:
                    arrays[key][hits] = np.asarray([float(elem) for elem in value], dtype=float)
            else:
                if not is_finite_real_scalar(value):
                    raise ValueError(
                        f"cell_params(selector={dict(selector)!r}): {key!r} must be a "
                        f"finite real number; got {value!r}"
                    )
                if matched:
                    arrays[key][hits] = float(value)
        if not matched:
            if "cell_type" in selector and str(selector["cell_type"]) in declared:
                continue
            raise ValueError(
                f"cell_params(selector={dict(selector)!r}) is not realized: it matches no neuron "
                "of the built population"
            )
    # P-054: a cell whose a, b, c or d leave its preset's class-1 set integrates the standard equation.
    return refresh_v_coefs(
        replace(params, **{key: jnp.asarray(value, dtype=jdtype) for key, value in arrays.items()}))


def _selector_hits(
    selector: Mapping[str, Any], labels: Sequence[str], layer_labels: Sequence[str] | None
) -> list[int]:
    """Indices of the built neurons a ``cell_params()`` selector matches."""
    return [
        i for i in range(len(labels))
        if not ("cell_type" in selector and labels[i] != selector["cell_type"])
        and not ("layer" in selector and layer_labels[i] != selector["layer"])
    ]


def _apply_default_u0(
    params: IzhikevichParams,
    labels: Sequence[str],
    layer_labels: Sequence[str] | None,
    metadata: Mapping[str, Any],
) -> IzhikevichParams:
    """Default initial recovery state ``u0 = b * v0`` per cell (P-048, ruled 2026-10-28).

    Call once the realized ``b`` (after ``cell_params()``) and ``v0`` (after the random v0
    draw) are final. A cell whose ``u0`` a ``cell_params()`` declaration sets keeps it.
    """
    import numpy as np

    declared = np.zeros(len(labels), dtype=bool)
    for decl in (metadata.get("circuit") or {}).get("cell_params") or []:
        if "u0" in decl.get("params", {}):
            declared[np.asarray(_selector_hits(decl.get("selector", {}), labels, layer_labels), dtype=np.intp)] = True
    u0 = jnp.where(jnp.asarray(declared), params.u0, params.b * params.v0)
    return replace(params, u0=u0.astype(params.u0.dtype))


def _refuse_dropped_layer_tables(metadata: Mapping[str, Any], columns: Sequence[Mapping[str, Any]], uniform_3d: bool) -> None:
    """Refuse layer declarations the population builder would drop (H1 e).

    A column built as one ``uniform_3d`` layer samples its cell types from the
    flat composition and places neurons in a cylinder: it reads no layer
    table. uniform3d() builds every column that way, so it drops declared
    column layers too.
    """
    uniform_areas = set()
    for area_idx, column in enumerate(columns):
        area = str(column.get("name", f"area_{area_idx}"))
        layers = [str(x) for x in column.get("layers", ["uniform_3d"])] or ["uniform_3d"]
        if uniform_3d and layers != ["uniform_3d"]:
            raise ValueError(
                f"column({area!r}, layers={layers!r}) is not realized: uniform3d() builds every "
                "column as one 'uniform_3d' layer. Declare layers=['uniform_3d'], or drop "
                "uniform3d() for a laminar column"
            )
        if uniform_3d or layers == ["uniform_3d"]:
            uniform_areas.add(area)
    areas = {str(column.get("name", f"area_{i}")) for i, column in enumerate(columns)}
    for key, call in (("area_layer_cell_types", "area_layer_cell_types"), ("area_layer_count_frac", "population")):
        for area in (metadata.get(key) or {}):
            if str(area) not in areas:
                raise ValueError(f"{call}({str(area)!r}, ...) is not realized: no column is named {str(area)!r}")
            if str(area) in uniform_areas:
                raise ValueError(
                    f"{call}({str(area)!r}, ...) is not realized: column {str(area)!r} is one "
                    "'uniform_3d' layer and reads no layer table"
                )
    if uniform_areas == areas:
        for key, call in (
            ("layer_fractions", "layer_fractions"),
            ("layer_cell_types", "layer_fractions(layer_cell_types=)"),
            ("layer_count_frac", "population"),
        ):
            if metadata.get(key):
                raise ValueError(
                    f"{call}(...) is not realized: every column is one 'uniform_3d' layer and "
                    "reads no layer table. Drop it, or build a laminar column (no uniform3d())"
                )


def _neuron_population_from_config(cfg: "Configuration", *, dtype: str = "float32") -> tuple[IzhikevichParams, jax.Array, dict[str, Any], EdgeList | None]:
    """Build explicit Suite No. 2 neuron metadata and reduced emitter arrays."""
    import numpy as np

    metadata = cfg.metadata
    net = cfg.networks[0]
    columns = [dict(c) for c in metadata.get("columns", [])]
    if not columns:
        columns = [{"name": str(net.get("name", "net1")), "layers": ["uniform_3d"], "n": int(net.get("n", 100)), "start_index": 0, "stop_index": int(net.get("n", 100))}]
    seed = int(metadata.get("seed", 0))
    uniform_3d = bool(metadata.get("uniform_3d", False))
    _refuse_dropped_layer_tables(metadata, columns, uniform_3d)
    raw_global_cell_types = net.get("cell_types", {"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03})
    if not isinstance(raw_global_cell_types, Mapping):
        raise ValueError(
            f"network(cell_types=...) must be a mapping; got {type(raw_global_cell_types).__name__}"
        )
    _check_str_key_collisions(raw_global_cell_types, "network(cell_types=...)")
    global_cell_types = raw_global_cell_types

    labels: list[str] = []
    layer_labels: list[str] = []
    area_labels: list[str] = []
    neuron_rows: list[dict[str, Any]] = []
    position_chunks: list[jax.Array] = []
    refuse_float64_without_x64(dtype)
    jdtype = jnp.float64 if dtype == "float64" and bool(jax.config.read("jax_enable_x64")) else jnp.float32
    neuron_id = 0

    for area_idx, column in enumerate(columns):
        area = str(column.get("name", f"area_{area_idx}"))
        n_col = int(column.get("n", 0))
        if n_col <= 0:
            continue
        layers = [str(x) for x in column.get("layers", ["uniform_3d"])] or ["uniform_3d"]
        key = jax.random.PRNGKey(seed + 1009 * (area_idx + 1))

        if uniform_3d or layers == ["uniform_3d"]:
            counts_by_type = _counts_from_fractions(n_col, global_cell_types)
            col_labels: list[str] = []
            for cell_type, count in counts_by_type.items():
                col_labels.extend([cell_type] * count)
            col_labels = col_labels[:n_col] + ["E"] * max(0, n_col - len(col_labels))
            x_key, y_key, z_key = jax.random.split(key, 3)
            radius = float(metadata.get("column_radius_mm", 0.25))
            height = float(metadata.get("column_height_mm", 1.60))
            x = jax.random.uniform(x_key, (n_col,), minval=-radius, maxval=radius, dtype=jdtype) + jnp.asarray(area_idx * AREA_X_SPACING_MM, dtype=jdtype)
            y = jax.random.uniform(y_key, (n_col,), minval=-radius, maxval=radius, dtype=jdtype)
            z = jax.random.uniform(z_key, (n_col,), minval=0.0, maxval=height, dtype=jdtype)
            position_chunks.append(jnp.stack([x, y, z], axis=1))
            xh, yh, zh = np.asarray(x), np.asarray(y), np.asarray(z)  # one device read per chunk
            for local_idx, cell_type in enumerate(col_labels[:n_col]):
                labels.append(cell_type)
                layer_labels.append("uniform_3d")
                area_labels.append(area)
                neuron_rows.append({"neuron_id": neuron_id, "area": area, "layer": "uniform_3d", "cell_type": cell_type, "x": float(xh[local_idx]), "y": float(yh[local_idx]), "z": float(zh[local_idx])})
                neuron_id += 1
            continue

        layer_ranges = _layer_ranges_for(layers, metadata)
        # TFNE-declared relative geometry (0.5.2 PARAM-04): per-(area, layer)
        # fractional sub-range domains, each axis a [lo, hi] pair in [0,1].
        # Absent (no TFNE sub-range declared) the sampling below is exactly
        # the historical call; a declared full [0,1] axis is likewise left
        # on the historical bounds (rescaling by an exact full range would
        # still perturb floats, so only non-full axes are remapped).
        tfne_domains = (
            (metadata.get("tfne_geometry") or {}).get("domains", {}).get(area, {})
            or {}
        )
        count_frac = _area_layer_count_frac(metadata, area)
        if count_frac is not None:
            alloc = {}
            for layer in layers:
                raw_share = count_frac.get(layer, 0.0)
                if not is_finite_real_scalar(raw_share):
                    raise ValueError(
                        f"population count_frac for area {area!r}, layer {layer!r} "
                        f"must be a finite real number; got {raw_share!r}"
                    )
                share = float(raw_share)
                if share < 0.0:
                    raise ValueError(
                        f"population count_frac for area {area!r}, layer {layer!r} "
                        f"must be non-negative (>= 0); got {raw_share!r}"
                    )
                alloc[layer] = share
            total_share = sum(alloc.values())
            if not math.isfinite(total_share) or total_share <= 0.0:
                raise ValueError(
                    f"population count_frac for area {area!r} has non-positive or non-finite "
                    f"total mass ({total_share!r}) over layers {layers!r}"
                )
        else:
            # Historical fallback: allocate neurons proportional to layer thickness.
            alloc = {layer: max(0.0, layer_ranges[layer][1] - layer_ranges[layer][0]) for layer in layers}
        layer_counts = _counts_from_fractions(n_col, alloc)
        area_layer_map = _area_layer_cell_type_map(metadata, area)
        for layer_idx, layer in enumerate(layers):
            n_layer = int(layer_counts.get(layer, 0))
            if n_layer <= 0:
                continue
            z0, z1 = layer_ranges[layer]
            type_fracs = area_layer_map.get(layer, global_cell_types)
            type_counts = _counts_from_fractions(n_layer, type_fracs)
            layer_cell_labels: list[str] = []
            for cell_type, count in type_counts.items():
                layer_cell_labels.extend([cell_type] * count)
            layer_cell_labels = layer_cell_labels[:n_layer] + ["E"] * max(0, n_layer - len(layer_cell_labels))
            x_key, y_key, z_key = jax.random.split(jax.random.fold_in(key, layer_idx), 3)
            radius = float(metadata.get("column_radius_mm", 0.25))
            x_lo, x_hi = -radius, radius
            y_lo, y_hi = -radius, radius
            z_lo, z_hi = float(z0), float(z1)
            dom = tfne_domains.get(layer)
            if dom:
                for ax, span_lo, span in (
                    ("x", -radius, 2.0 * radius),
                    ("y", -radius, 2.0 * radius),
                    ("z", float(z0), float(z1) - float(z0)),
                ):
                    frac = dom.get(ax)
                    if frac is None or list(frac) == [0.0, 1.0]:
                        continue
                    a, b = float(frac[0]), float(frac[1])
                    blo, bhi = span_lo + a * span, span_lo + b * span
                    if ax == "x":
                        x_lo, x_hi = blo, bhi
                    elif ax == "y":
                        y_lo, y_hi = blo, bhi
                    else:
                        z_lo, z_hi = blo, bhi
            # P-066: z is declared as a fraction of the column; realize it in mm like x and y.
            height_mm = float(metadata.get("column_height_mm", 1.60))
            z_lo, z_hi = z_lo * height_mm, z_hi * height_mm
            x = jax.random.uniform(x_key, (n_layer,), minval=x_lo, maxval=x_hi, dtype=jdtype) + jnp.asarray(area_idx * AREA_X_SPACING_MM, dtype=jdtype)
            y = jax.random.uniform(y_key, (n_layer,), minval=y_lo, maxval=y_hi, dtype=jdtype)
            z = jax.random.uniform(z_key, (n_layer,), minval=z_lo, maxval=z_hi, dtype=jdtype)
            position_chunks.append(jnp.stack([x, y, z], axis=1))
            xh, yh, zh = np.asarray(x), np.asarray(y), np.asarray(z)  # one device read per chunk
            for local_idx, cell_type in enumerate(layer_cell_labels[:n_layer]):
                labels.append(cell_type)
                layer_labels.append(layer)
                area_labels.append(area)
                neuron_rows.append({"neuron_id": neuron_id, "area": area, "layer": layer, "cell_type": cell_type, "x": float(xh[local_idx]), "y": float(yh[local_idx]), "z": float(zh[local_idx])})
                neuron_id += 1

    # Apply baseline_drive_by_cell_type from drive specification if present
    drive_spec = metadata.get("drive", {})
    baseline_drive = drive_spec.get("baseline_drive_by_cell_type") if isinstance(drive_spec, dict) else None
    _refuse_unmatched_baseline_drive(labels, baseline_drive, _declared_cell_types(cfg))

    params = izhikevich_params_from_labels(
        labels,
        layer_labels=layer_labels,
        dtype=dtype,
        drive_overrides=baseline_drive,
        # _apply_connectivity (called a few lines below) unconditionally
        # replaces W in every branch (sparse-direct placeholder or a freshly
        # rebuilt dense matrix) -- the dense W built here would be pure waste,
        # confirmed as a real 40GB OOM at N=100,000 before this fix.
        build_dense_connectivity=False,
    )
    
    params = _apply_tensor_triple_drive(
        params, neuron_rows, metadata, _declared_cell_types(cfg)
    )

    params = _apply_cell_params(params, labels, layer_labels, metadata, jdtype, _declared_cell_types(cfg))

    positions = jnp.concatenate(position_chunks, axis=0) if position_chunks else jnp.zeros((0, 3), dtype=jdtype)
    # Edge draws take the declared edge_seed when set, else the runtime seed;
    # positions above (and random v0 / canonical biophysics downstream) keep it.
    edge_seed = edge_seed_from_metadata(metadata)
    params, _prebuilt_edges = _apply_connectivity(params, area_labels, layer_labels, labels, metadata, seed=edge_seed, dtype=dtype)
    geometry_meta = {
        "neuron_rows": neuron_rows,
        "area_labels": area_labels,
        "layer_labels": layer_labels,
        "cell_type_labels": labels,
        "geometry_mode": metadata.get("geometry_mode", "declared_metadata_not_solved_3d_pde_grid"),
        "position_units": "mm_declared_metadata",
        "uniform_3d": bool(uniform_3d),
    }
    return params, positions, geometry_meta, _prebuilt_edges


# Above this neuron count, a dense all-to-all within-area weight matrix is flagged
# as an O(N^2) cost (memory + edges). Sparse connectivity (p_connect<1) avoids it.
_DENSE_CONNECTIVITY_WARN_N = 5000


# At/above this neuron count, a SPARSE within-area connectivity request (p_connect<1
# with no special-structure specs) is built as an edge list DIRECTLY, skipping the
# dense (n,n) weight matrix entirely. Below it, the dense-then-mask path is kept so
# small-N behavior (and the W-inspecting tests) stay exact.
_SPARSE_DIRECT_N = 5000


def _sample_unique_ordered_pairs(rng, m: int, n_edges: int):
    """Sample ``n_edges`` distinct ordered non-self pairs (pre, post) in [0, m)."""
    import numpy as _np

    total = m * (m - 1)
    if n_edges >= total:
        pairs = _np.arange(total, dtype=_np.int64)
    else:
        target = n_edges if n_edges <= total // 2 else (total - n_edges)
        chosen = _np.empty(0, dtype=_np.int64)
        while chosen.size < target:
            need = target - chosen.size
            draw_size = max(need, int(need * 1.15) + 16)
            draw = _np.unique(rng.integers(0, total, size=draw_size, dtype=_np.int64))
            if chosen.size == 0:
                cand = draw
            else:
                cand = draw[~_np.isin(draw, chosen, assume_unique=True)]
            if cand.size > need:
                cand = rng.choice(cand, size=need, replace=False)
            chosen = _np.concatenate((chosen, cand))
        if n_edges <= total // 2:
            pairs = chosen
        else:
            mask = _np.ones(total, dtype=bool)
            mask[chosen] = False
            pairs = _np.flatnonzero(mask)
    pre_loc = pairs // (m - 1)
    post_raw = pairs % (m - 1)
    post_loc = post_raw + (post_raw >= pre_loc)
    return pre_loc, post_loc


def _make_sparse_within_area_edges(area_labels, sign, n, *, within_gain, p_connect, seed, jdtype):
    """Build a within-area sparse EdgeList directly (no dense (n,n) materialization).

    Erdos-Renyi-style: each within-area ordered pair (j->i, i!=j) is included with
    probability ``p_connect``. Edge weight matches the dense path's connected-edge
    magnitude ``within_gain * U(0.25,1) * sign[pre] / (sqrt(n) * p_connect)`` so the
    expected total input is preserved. Edges are excitatory/inhibitory by presyn
    sign (receptor_index + tau follow make_edge_list_from_dense). Deterministic from
    ``seed``. Statistically equivalent to the dense path; NOT bit-identical.
    """
    import numpy as _np
    raw_seed = int(seed) + 4242
    rng = _np.random.default_rng(
        raw_seed if raw_seed >= 0 else _np.random.SeedSequence([1, -raw_seed])
    )
    codes = _np.unique(_np.asarray(area_labels), return_inverse=True)[1]
    sign_np = _np.asarray(sign, dtype=_np.float64)
    sqrt_n = float(max(n, 1)) ** 0.5
    p = float(p_connect)
    pre_chunks, post_chunks, w_chunks = [], [], []
    for code in _np.unique(codes):
        idx = _np.where(codes == code)[0]
        m = idx.size
        if m < 2:
            continue
        n_edges = int(rng.binomial(m * (m - 1), p))
        if n_edges == 0:
            continue
        pre_loc, post_loc = _sample_unique_ordered_pairs(rng, m, n_edges)
        pre_g = idx[pre_loc]
        post_g = idx[post_loc]
        rnd = rng.uniform(0.25, 1.0, n_edges)
        w = within_gain * rnd * sign_np[pre_g] / (sqrt_n * p)
        pre_chunks.append(pre_g)
        post_chunks.append(post_g)
        w_chunks.append(w)
    if pre_chunks:
        pre = _np.concatenate(pre_chunks)
        post = _np.concatenate(post_chunks)
        w = _np.concatenate(w_chunks)
    else:
        pre = _np.zeros(0, int)
        post = _np.zeros(0, int)
        w = _np.zeros(0, float)
    receptor = (w < 0).astype(_np.int32)
    tau = _np.where(receptor == 0, 2.0, 5.0)
    return EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(w, jdtype),
        receptor_index=jnp.asarray(receptor, jnp.int32),
        tau_ms=jnp.asarray(tau, jdtype),
        source_calibration_status="uncalibrated_izhikevich_native_current",
    )


def _apply_connectivity(params: IzhikevichParams, area_labels: Sequence[str], layer_labels: Sequence[str], cell_labels: Sequence[str], metadata: Mapping[str, Any], *, seed: int, dtype: str):
    n = len(cell_labels)
    if n == 0:
        return params, None
    refuse_float64_without_x64(dtype)
    jdtype = jnp.float64 if dtype == "float64" and bool(jax.config.read("jax_enable_x64")) else jnp.float32
    connectivity_mode = metadata.get("connectivity_mode")
    if connectivity_mode == "explicit":
        # NeuronalTensor explicit topology is authoritative. Return an empty
        # prebuilt graph so construct() can append only declared tensor rules.
        return replace(params, W=jnp.zeros((0, 0), dtype=jdtype)), _empty_edge_list(jdtype)
    if connectivity_mode not in (None, "unspecified"):
        raise ValueError(
            "unsupported connectivity_mode for construction: "
            f"{connectivity_mode!r}"
        )
    connectivity_spec = metadata.get("connectivity", {}) or {}
    p_connect = connectivity_spec.get("p_connect")
    p_val: float | None = None
    if p_connect is not None:
        if not is_finite_real_scalar(p_connect):
            raise ValueError(
                f"connectivity(p_connect) must be a finite real number in [0, 1]; got {p_connect!r}"
            )
        p_val = float(p_connect)
        if p_val < 0.0 or p_val > 1.0:
            raise ValueError(
                f"connectivity(p_connect) must be in [0, 1]; got {p_connect!r}"
            )
    base_gain = float(connectivity_spec.get("within_gain", 0.45))

    # ── Sparse-direct path ────────────────────────────────────────────────────
    # For a sparse within-area request at scale (p_connect<1, n>=threshold) with no
    # special-structure specs (TCM / suite2-interarea / inter-column), build the
    # EdgeList DIRECTLY and skip the dense (n,n) weight matrix entirely. Returns a
    # (0,0) placeholder W; the model is run on the edge_list backend. This is the
    # O(N^2)-memory escape for large sparse columns. Small-N / all-to-all / special
    # specs keep the exact dense path below.
    _tcm = bool(metadata.get("tcm_v1_6pop", False)) or bool(connectivity_spec.get("tcm_v1_6pop", False))
    _interarea = bool(metadata.get("suite2_interarea", False))
    _inter_col = bool(metadata.get("inter_column_connectivity"))
    if p_val == 0.0 and not (_tcm or _interarea or _inter_col):
        # Zero within-area recurrence: skip the O(N^2) dense allocation entirely.
        # Declared .connections() rules supply realized topology on the edge_list
        # backend; dynamics do not read emitter.W (W10 U_k dynamics=0 on this path).
        placeholder_W = jnp.zeros((0, 0), dtype=jdtype)
        return replace(params, W=placeholder_W), None
    if (p_val is not None and 0.0 < p_val < 1.0
            and n >= _SPARSE_DIRECT_N and not (_tcm or _interarea or _inter_col)):
        edges = _make_sparse_within_area_edges(
            area_labels, params.sign, n,
            within_gain=base_gain, p_connect=p_val, seed=seed, jdtype=jdtype)
        placeholder_W = jnp.zeros((0, 0), dtype=jdtype)
        return replace(params, W=placeholder_W), edges

    key = jax.random.PRNGKey(seed + 4242)
    rnd = jax.random.uniform(key, (n, n), minval=0.25, maxval=1.0, dtype=jdtype)
    sign = params.sign.astype(jdtype)
    # Vectorized same-area mask: O(N^2) numpy broadcast instead of an O(N^2)
    # pure-Python double comprehension (~100M ops at N=10k dominated construct cost).
    import numpy as _np
    _area_codes = _np.unique(_np.asarray(area_labels), return_inverse=True)[1]
    same_area = jnp.asarray(_area_codes[:, None] == _area_codes[None, :], dtype=jdtype)
    eye = jnp.eye(n, dtype=jdtype)
    W = base_gain * rnd * sign[None, :] * same_area * (1.0 - eye) / jnp.sqrt(jnp.asarray(max(n, 1), dtype=jdtype))

    # Transparency: dense all-to-all within-area connectivity materializes an (n,n)
    # weight matrix and ~n^2 edges. That is inherent to all-to-all topology, not a
    # bug, but it is O(N^2) in memory and edge count. Make the cost visible at scale
    # and point to the sparse lever (p_connect < 1) rather than failing silently.
    #
    # tcm_v1_6pop / suite2_interarea / inter_column_connectivity all force this dense
    # path unconditionally (the sparse-direct escape above is explicitly gated OFF for
    # them, since they need the full (n,n) matrix to apply population/inter-area masks
    # or additive cross-area weights). That means p_connect<1 alone does not shrink
    # their memory footprint the way it does for the plain within-area case -- warn
    # whenever any of them is active at scale, independent of p_connect (Phase 3
    # 0.4.8-0.4.48 roadmap; closes plans::multiarea-wadd-dense-alloc-o-n2-risk).
    if n >= _DENSE_CONNECTIVITY_WARN_N and (
        (p_val is None or p_val >= 1.0) or _tcm or _interarea or _inter_col
    ):
        import warnings as _warnings
        _mb = (n * n * (8 if jdtype == jnp.float64 else 4)) / 1e6
        _reason = (
            "tcm_v1_6pop/suite2_interarea/inter_column_connectivity forces the dense path"
            if (_tcm or _interarea or _inter_col)
            else "all-to-all within-area connectivity"
        )
        _extra = (
            " p_connect<1 does not shrink this -- these specs require the full (n,n) "
            "matrix regardless."
            if (_tcm or _interarea or _inter_col)
            else " For large columns set connectivity p_connect<1 (or a sparse rule) to "
            "reduce memory and edge count."
        )
        _warnings.warn(
            f"dense connectivity at N={n} ({_reason}) materializes an ({n}x{n}) weight "
            f"matrix (~{_mb:.0f} MB) and ~{n*n} edges (O(N^2))."
            f"{_extra}",
            RuntimeWarning,
            stacklevel=2,
        )
    if p_val is not None:
        if p_val == 0.0:
            W = jnp.zeros_like(W)
        elif 0.0 < p_val < 1.0:
            mask_key = jax.random.fold_in(key, 999)
            mask = jax.random.bernoulli(mask_key, p_val, (n, n)).astype(jdtype)
            W = W * mask / p_val

    # Apply TCM_V1_6POP specific population-based connection mask if enabled
    tcm_active = bool(metadata.get("tcm_v1_6pop", False)) or bool(connectivity_spec.get("tcm_v1_6pop", False))
    if tcm_active:
        import numpy as np
        pop = []
        for idx in range(n):
            lyr = layer_labels[idx]
            cell = cell_labels[idx]
            is_e = (cell == "E")
            if lyr in {"L2/3", "L2", "L3"}:
                pop.append("SP" if is_e else "SI")
            elif lyr == "L4":
                pop.append("SS" if is_e else "other")
            elif lyr == "L5":
                pop.append("DP" if is_e else "DI")
            elif lyr == "L6":
                pop.append("TP" if is_e else "other")
            else:
                pop.append("other")
        allowed_pairs = {
            ("SS", "SP"),
            ("SS", "SI"),
            ("SP", "SP"),
            ("SP", "SI"),
            ("SI", "SP"),
            ("DP", "DP"),
            ("DP", "DI"),
            ("DI", "DP"),
            ("SP", "DP"),
            ("DP", "SP"),
            ("SP", "TP"),
            ("TP", "DP")
        }
        # Vectorized population-pair mask (bit-identical to the prior O(N^2) Python
        # double loop, which was ~N^2 Python-level iterations, ~1e8 at N=1e4).
        # tcm_mask[i, j] = 1 iff (pop[j] (pre), pop[i] (post)) in allowed_pairs.
        uniq = list(dict.fromkeys(pop))
        code = {p: c for c, p in enumerate(uniq)}
        K = len(uniq)
        allowed_code = np.zeros((K, K), dtype=float)   # [src_code, dst_code]
        for src, dst in allowed_pairs:
            if src in code and dst in code:
                allowed_code[code[src], code[dst]] = 1.0
        codes = np.fromiter((code[p] for p in pop), dtype=np.intp, count=n)
        tcm_mask = allowed_code[codes[None, :], codes[:, None]]  # [i,j] = allowed[codes[j], codes[i]]
        W = W * jnp.asarray(tcm_mask, dtype=jdtype)

    if bool(metadata.get("suite2_interarea", False)):
        pre_v1_l23 = jnp.asarray([area_labels[j] == "V1" and layer_labels[j] in {"L2", "L3", "L2/3"} and cell_labels[j] == "E" for j in range(n)], dtype=jdtype)
        post_v4_l4 = jnp.asarray([area_labels[i] == "V4" and layer_labels[i] == "L4" and cell_labels[i] == "E" for i in range(n)], dtype=jdtype)
        pre_v4_l23 = jnp.asarray([area_labels[j] == "V4" and layer_labels[j] in {"L2", "L3", "L2/3"} and cell_labels[j] == "E" for j in range(n)], dtype=jdtype)
        post_v1_deep_l1 = jnp.asarray([area_labels[i] == "V1" and layer_labels[i] in {"L1", "L5", "L6"} and cell_labels[i] == "E" for i in range(n)], dtype=jdtype)
        ff_gain = float((metadata.get("connectivity", {}) or {}).get("feedforward_gain", 0.65)) / jnp.sqrt(jnp.asarray(max(n, 1), dtype=jdtype))
        fb_gain = float((metadata.get("connectivity", {}) or {}).get("feedback_gain", 0.50)) / jnp.sqrt(jnp.asarray(max(n, 1), dtype=jdtype))
        W = W + ff_gain * (post_v4_l4[:, None] * pre_v1_l23[None, :])
        W = W + fb_gain * (post_v1_deep_l1[:, None] * pre_v4_l23[None, :])

    # Declarative inter-column connectivity (from Configuration.inter_column_connectivity).
    # Materializes real cross-area edges using anatomical routing: feedforward
    # from source L2/3 E-cells -> target L4; feedback from source L6 -> target
    # L1/L5. An explicit layer_to_layer_map overrides these defaults. Proxy
    # scaffold connectivity, not a calibrated axonal projection.
    inter = metadata.get("inter_column_connectivity")
    if inter:
        specs = inter if isinstance(inter, list) else [inter]
        for spec in specs:
            W = W + _interarea_W(spec, area_labels, layer_labels, cell_labels, n, jdtype, seed)

    return replace(params, W=W), None

