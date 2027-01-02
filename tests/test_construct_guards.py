"""Tests of construct guards, merged from 7 files; each part starts with its old file name."""
from __future__ import annotations

import dataclasses
import math
import typing
import warnings
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jf
import jaxfne as jtfne
from jaxfne._config import Configuration as Configuration_config_guards
from jaxfne._config import _check_cell_type_fractions, _circuit_json_safe, _counts_from_fractions
from jaxfne._construct_adex import _refuse_adex_cell_params, construct_adex_model
from jaxfne._construct_adex2comp import (
    _build_adex2comp_params_from_neuron_dicts,
    _refuse_adex2comp_cell_params,
    _split_somatic_and_compartment_fields,
    adex2comp_kernel_args,
    construct_adex2comp_model,
    refuse_adex2comp_simulation,
)
from jaxfne._construct_connectivity import (
    _apply_edge_sign_policy,
    _compile_connection_rules,
    _concat_edge_lists,
    _connect_merge_positions,
    _interarea_W,
)
from jaxfne._construct_hh import (
    _hh_population,
    _hh_rules,
    construct_hh_model,
    hh_kernel_args,
)
from jaxfne._construct_jansen_rit import (
    _column_count,
    construct_jansen_rit_model,
    jansen_rit_drive_array,
    refuse_jansen_rit_simulation,
)
from jaxfne._construct_lif import (
    _position_group_of_neuron,
    apply_lif_triple_param_overrides,
    construct_lif_tensor_model,
    lif_edge_arrays,
)
from jaxfne._construct_population import (
    _apply_cell_params,
    _apply_connectivity,
    _area_layer_cell_type_map,
    _area_layer_count_frac,
    _make_sparse_within_area_edges,
    _neuron_population_from_config,
    _refuse_unmatched_baseline_drive,
)
from jaxfne._model import EdgeParameterSpec, MatrixParameterSpec, Model
from jaxfne._model_tune import (
    _mask_for_parameter,
    _model_with_matrix_parameter,
    _validate_parameter_specs,
)
from jaxfne.builders import Configuration, _layer_thickness_mm
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    izhikevich_params_from_labels,
    resolve_edge_weight,
)
from jaxfne.emitters_hh import HHMorphology
from jaxfne.emitters_lif import LIFNetworkParams, make_lif_params
from jaxfne.emitters_rate import _checked_rate_scalar, check_rate_params
from jaxfne.neuronal_tensor import (
    Area,
    InterConnection,
    Layer,
    NeuronalTensor,
    NeuronType,
    StaticParams,
)

# --- builders_guards ---
# Regression guards for jaxfne.builders validation, geometry, and summary tables.


class _StubModel:
    """Minimal Model-like object for table helpers without running construct()."""

    def __init__(self, rows: list[dict], metadata: dict):
        self._rows = rows
        self.metadata = metadata

    def neuron_table(self) -> list[dict]:
        return [dict(r) for r in self._rows]


def _make_laminar_cfg(
    *,
    areas: list[str],
    layers: list[str],
    n_per_area: int = 120,
    layer_fractions: dict[str, tuple[float, float]] | None = None,
    radius_mm: float | None = None,
    height_mm: float | None = None,
) -> Configuration:
    cfg = Configuration().runtime(seed=0, duration_ms=1.0, dt_ms=0.5)
    for area in areas:
        cfg = cfg.column(area, layers=layers, n=n_per_area)
    cfg = cfg.cell_types({"E": 0.8, "PV": 0.2})
    if layer_fractions is not None:
        cfg = cfg.layer_fractions(layer_fractions)
    if radius_mm is not None:
        cfg = cfg.update_metadata(column_radius_mm=radius_mm)
    if height_mm is not None:
        cfg = cfg.update_metadata(column_height_mm=height_mm)
    return (
        cfg.set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )


class TestBuildLaminarColumnGuards:
    """Input validation for build_laminar_column geometry and dimensions."""

    @pytest.mark.parametrize("param", ["radius_mm", "height_mm"])
    @pytest.mark.parametrize(
        "bad_value",
        [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), 0.0, -0.5, "0.25"],
    )
    def test_rejects_invalid_dimensions(self, param: str, bad_value):
        with pytest.raises(ValueError, match="positive"):
            jtfne.build_laminar_column("V1", 20, geometry="laminar", **{param: bad_value})

    @pytest.mark.parametrize("bad_geometry", ["cylinder", "flat", "laminarr", "", None, 123])
    def test_rejects_unrecognized_geometry(self, bad_geometry):
        with pytest.raises(ValueError, match="geometry"):
            jtfne.build_laminar_column("V1", 20, geometry=bad_geometry)


class TestColumnDensityTable:
    """Density accounting across multi-area columns and constructed z-bands."""

    def test_multi_area_density_matches_single_area_density(self):
        layers = ["L1", "L2/3", "L4", "L5", "L6"]
        one = jtfne.column_density_table(
            _make_laminar_cfg(areas=["V1"], layers=layers, n_per_area=200)
        )
        three = jtfne.column_density_table(
            _make_laminar_cfg(areas=["V1", "V4", "PFC"], layers=layers, n_per_area=200)
        )
        assert set(one) == set(three)
        for layer in layers:
            assert math.isclose(three[layer], one[layer], rel_tol=1e-9), (
                f"layer {layer}: multi-area density {three[layer]} != single-area {one[layer]}"
            )

    def test_unset_layer_fractions_reuses_constructed_suite2_bands(self):
        layers = ["L1", "L2", "L3", "L4", "L5", "L6"]
        height_mm = 1.6
        radius_mm = 0.25
        cfg = _make_laminar_cfg(
            areas=["V1"], layers=layers, n_per_area=100, height_mm=height_mm, radius_mm=radius_mm
        )
        assert "layer_fractions" not in cfg.metadata

        # _SUITE2_LAYER_FRACTIONS gives L4 width 0.10 and L5 width 0.30 (not equal 1/6).
        assert math.isclose(_layer_thickness_mm("L4", cfg.metadata), 0.10 * height_mm, rel_tol=1e-12)
        assert math.isclose(_layer_thickness_mm("L5", cfg.metadata), 0.30 * height_mm, rel_tol=1e-12)

        model = jtfne.construct(cfg)
        counts = jtfne.layer_celltype_count_table(model)
        density = jtfne.column_density_table(model)
        n_l4 = sum(counts["L4"].values())
        n_l5 = sum(counts["L5"].values())
        expected_l4 = n_l4 / (math.pi * radius_mm**2 * 0.10 * height_mm)
        expected_l5 = n_l5 / (math.pi * radius_mm**2 * 0.30 * height_mm)
        assert math.isclose(density["L4"], expected_l4, rel_tol=1e-9)
        assert math.isclose(density["L5"], expected_l5, rel_tol=1e-9)

    def test_heterogeneous_columns_count_only_columns_with_layer(self):
        cfg = jtfne.default_complete_configuration(
            "V1", "thalamus", n_column=100, n_nucleus=60, seed=0
        )
        density = jtfne.column_density_table(cfg)
        radius_mm = float(cfg.metadata.get("column_radius_mm", 0.25))
        height_mm = float(cfg.metadata.get("column_height_mm", 1.60))
        expected_core = 60 / (math.pi * radius_mm**2 * height_mm)
        assert math.isclose(density["core"], expected_core, rel_tol=1e-9)
        # V1 has 5 layers of equal width (L2/3 absent from _SUITE2_LAYER_FRACTIONS -> uniform 1/5).
        expected_l4 = 20 / (math.pi * radius_mm**2 * (height_mm / 5.0))
        assert math.isclose(density["L4"], expected_l4, rel_tol=1e-9)

    def test_rows_only_multi_area_model_uses_distinct_area_count(self):
        radius_mm = 0.25
        height_mm = 1.6
        rows = [
            {"area": "V1", "layer": "L4", "cell_type": "E"},
            {"area": "V1", "layer": "L4", "cell_type": "E"},
            {"area": "V4", "layer": "L4", "cell_type": "E"},
            {"area": "V4", "layer": "L4", "cell_type": "E"},
        ]
        model = _StubModel(
            rows,
            {"column_radius_mm": radius_mm, "column_height_mm": height_mm, "layer_fractions": {"L4": [0.0, 0.5]}},
        )
        density = jtfne.column_density_table(model)
        expected = 4 / (2 * math.pi * radius_mm**2 * (0.5 * height_mm))
        assert math.isclose(density["L4"], expected, rel_tol=1e-9)


class TestConfigurationTableProbes:
    """configuration_table must not silently overwrite unnamed or duplicate probes."""

    def test_multiple_unnamed_probes_preserved(self):
        cfg = jtfne.default_cortical_column_config(n=16, seed=0)
        p1 = {"modes": ["spikes"]}
        p2 = {"modes": ["LFP"]}
        p3 = {"name": "", "modes": ["CSD"]}
        cfg = replace(cfg, probes=[p1, p2, p3])

        table = jtfne.configuration_table(cfg)
        probes = table["probes"]
        assert len(probes) == 3
        assert list(probes.values()) == [p1, p2, p3]
        assert len(set(probes)) == 3

    def test_single_unnamed_probe_keeps_unnamed_key(self):
        cfg = jtfne.default_cortical_column_config(n=16, seed=0)
        p1 = {"modes": ["spikes"]}
        cfg = replace(cfg, probes=[p1])
        assert jtfne.configuration_table(cfg)["probes"] == {"unnamed": p1}

    def test_named_and_duplicate_probes_preserved(self):
        cfg = jtfne.default_cortical_column_config(n=16, seed=0)
        p1 = {"name": "laminar", "modes": ["spikes"]}
        p2 = {"name": "laminar", "modes": ["LFP"]}
        cfg = replace(cfg, probes=[p1, p2])
        probes = jtfne.configuration_table(cfg)["probes"]
        assert len(probes) == 2
        assert probes["laminar"] == p1
        assert list(probes.values()) == [p1, p2]


class TestValidateConfigurationTruthGates:
    """validate_configuration enforces claim_level and field_solver_status."""

    def _valid_cfg(self) -> Configuration:
        return (
            Configuration()
            .column("V1", layers=["L1"], n=10)
            .cell_types({"E": 1.0})
            .set_emitter("izhikevich", "cortical_eig")
            .probes(["spikes"])
            .field(domain="laminar_column")
        )

    def test_valid_config_passes_strict(self):
        result = jtfne.validate_configuration(self._valid_cfg(), strict=True)
        assert result["status"] == "PASS"
        assert result["issues"] == []

    @pytest.mark.parametrize(
        "status",
        ["linear_solver", "not_computed", "experimental_pde_solver", "pde_solver"],
    )
    def test_allowed_field_solver_status_passes(self, status: str):
        cfg = self._valid_cfg()
        md = dict(cfg.metadata, field_solver_status=status)
        cfg = replace(cfg, metadata=md)
        result = jtfne.validate_configuration(cfg, strict=True)
        assert result["status"] == "PASS"
        assert result["truth_gates"]["field_solver_status"] == status

    @pytest.mark.parametrize("bad_claim", ["validated_biophysical", "", None, ["bad"]])
    def test_invalid_claim_level_fails_strict(self, bad_claim):
        cfg = self._valid_cfg()
        md = dict(cfg.metadata, claim_level=bad_claim)
        cfg = replace(cfg, metadata=md)
        result = jtfne.validate_configuration(cfg, strict=True)
        assert result["status"] == "FAIL"
        assert "invalid_claim_level" in result["issues"]

    @pytest.mark.parametrize("bad_status", ["exact_pde", "", None, {"bad": 1}])
    def test_invalid_field_solver_status_fails_strict(self, bad_status):
        cfg = self._valid_cfg()
        md = dict(cfg.metadata, field_solver_status=bad_status)
        cfg = replace(cfg, metadata=md)
        result = jtfne.validate_configuration(cfg, strict=True)
        assert result["status"] == "FAIL"
        assert "invalid_field_solver_status" in result["issues"]


class TestLaminarCortexConfigGuards:
    """laminar_cortex_config rejects empty areas."""

    def test_empty_areas_raises(self):
        with pytest.raises(ValueError, match="areas must not be empty"):
            jtfne.laminar_cortex_config(areas=[], n=32)


# --- config_guards ---
# Red-first falsifiable guards for Configuration and _config helpers.


# --- H7: _check_probe_kwargs / contact_depths & position ----------------------
@pytest.mark.parametrize(
    "bad_depths",
    [
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [False, True],
        [np.bool_(False), np.bool_(True)],
        ["0.0", "1.0"],
        [0.0 + 0j, 1.0 + 0j],
        "01",
        b"01",
        [10**400, 1.0],
    ],
)
@pytest.mark.parametrize("key", ["contact_depths", "position"])
def test_probe_contact_depths_rejects_invalid_scalars(key, bad_depths):
    with pytest.raises(ValueError, match=key):
        Configuration_config_guards().probe(n_contacts=2, **{key: bad_depths})


def test_probe_contact_depths_accepts_valid_linspace():
    cfg = Configuration_config_guards().probe(n_contacts=3, contact_depths=[0.0, 0.5, 1.0])
    assert cfg.probes[-1]["contact_depths"] == [0.0, 0.5, 1.0]


# --- H8: uniform3d ------------------------------------------------------------
@pytest.mark.parametrize("field", ["radius_mm", "height_mm"])
@pytest.mark.parametrize(
    "bad",
    [
        0.0,
        -0.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        "1.0",
        1.0 + 0j,
        10**400,
    ],
)
def test_uniform3d_rejects_invalid_dimensions(field, bad):
    with pytest.raises(ValueError, match=field):
        Configuration_config_guards().uniform3d(**{field: bad})


def test_uniform3d_accepts_valid_numpy_real_scalars():
    cfg = Configuration_config_guards().uniform3d(radius_mm=np.float32(0.5), height_mm=np.int64(2))
    assert cfg.metadata["column_radius_mm"] == pytest.approx(0.5)
    assert cfg.metadata["column_height_mm"] == pytest.approx(2.0)


# --- M17: _counts_from_fractions ----------------------------------------------
@pytest.mark.parametrize("bad_total", [True, False, np.bool_(True), 1.5, "4", None])
def test_counts_from_fractions_rejects_non_integral_or_bool_total(bad_total):
    with pytest.raises(ValueError, match="total|n="):
        _counts_from_fractions(bad_total, {"E": 1.0})


def test_counts_from_fractions_rejects_colliding_str_keys():
    colliding = {1: 0.5, "1": 0.5}
    with pytest.raises(ValueError, match="collid|duplicate"):
        _counts_from_fractions(4, colliding)
    with pytest.raises(ValueError, match="collid|duplicate"):
        _counts_from_fractions(0, colliding)


@pytest.mark.parametrize("bad_frac", [True, False, np.bool_(True), "0.5", 10**400])
def test_counts_from_fractions_rejects_bad_fraction_values(bad_frac):
    with pytest.raises(ValueError):
        _counts_from_fractions(4, {"E": bad_frac})


def test_counts_from_fractions_rejects_overflowing_mass():
    with pytest.raises(ValueError, match="finite"):
        _counts_from_fractions(4, {"E": 1e308, "PV": 1e308})


def test_counts_from_fractions_remainder_goes_to_last_positive_key():
    counts = _counts_from_fractions(1, {"A": 0.3, "B": 0.3, "C": 0.0})
    assert counts["C"] == 0
    assert counts["A"] + counts["B"] == 1
    assert counts["B"] == 1

    counts2 = _counts_from_fractions(3, {"A": 0.4, "B": 0.4, "C": 0.0})
    assert counts2["C"] == 0
    assert sum(counts2.values()) == 3


# --- M18: Configuration.connections -------------------------------------------
@pytest.mark.parametrize("bad_p", [True, False, np.bool_(True), "0.5", float("nan"), float("inf"), 10**400])
def test_connections_rejects_invalid_probability(bad_p):
    with pytest.raises(ValueError, match="probability"):
        Configuration_config_guards().connections(name="c", source={}, target={}, probability=bad_p)


@pytest.mark.parametrize("bad_w", [True, False, np.bool_(True), "1.0", float("nan"), float("inf"), 10**400])
def test_connections_rejects_invalid_weight(bad_w):
    with pytest.raises(ValueError, match="weight"):
        Configuration_config_guards().connections(name="c", source={}, target={}, weight=bad_w)


@pytest.mark.parametrize("bad_d", [True, False, np.bool_(True), "1.0", float("nan"), float("inf"), -0.1, 10**400])
def test_connections_rejects_invalid_delay_ms(bad_d):
    with pytest.raises(ValueError, match="delay_ms"):
        Configuration_config_guards().connections(name="c", source={}, target={}, delay_ms=bad_d)


@pytest.mark.parametrize("key", ["weight_std", "delay_std_ms"])
@pytest.mark.parametrize("bad_std", [True, False, np.bool_(True), "0.1", float("nan"), float("inf"), -0.1, 10**400])
def test_connections_rejects_invalid_stds(key, bad_std):
    extra = {"delay_ms": 1.0} if key == "delay_std_ms" else {"weight": 1.0}
    with pytest.raises(ValueError, match=key):
        Configuration_config_guards().connections(name="c", source={}, target={}, **{key: bad_std}, **extra)


@pytest.mark.parametrize("bad_k", [True, False, np.bool_(True), 1.5, 0, -2, "3"])
def test_connections_rejects_invalid_max_in_degree(bad_k):
    with pytest.raises(ValueError, match="max_in_degree"):
        Configuration_config_guards().connections(name="c", source={}, target={}, max_in_degree=bad_k)


@pytest.mark.parametrize("bad_s", [True, False, np.bool_(True), "0.1", 0.0, -0.1, float("nan"), float("inf"), 10**400])
def test_connections_rejects_invalid_spatial_sigma(bad_s):
    with pytest.raises(ValueError, match="spatial_sigma"):
        Configuration_config_guards().connections(name="c", source={}, target={}, max_in_degree=2, spatial_sigma=bad_s)


@pytest.mark.parametrize("bad_r", [True, False, np.bool_(True), "0.1", 0.0, -0.1, float("nan"), float("inf"), 10**400])
def test_connections_rejects_invalid_spatial_radius(bad_r):
    with pytest.raises(ValueError, match="spatial_radius"):
        Configuration_config_guards().connections(
            name="c", source={}, target={}, max_in_degree=2, spatial_sigma=0.1, spatial_radius=bad_r
        )


def test_connections_accepts_valid_numpy_scalars():
    cfg = Configuration_config_guards().connections(
        name="c",
        source={},
        target={},
        weight=np.float32(0.5),
        delay_ms=np.float64(1.0),
        weight_std=np.float32(0.05),
        delay_std_ms=np.float32(0.1),
        max_in_degree=np.int64(4),
        spatial_sigma=np.float32(0.2),
        spatial_radius=np.float32(0.5),
    )
    entry = cfg.metadata["circuit"]["connections"][-1]
    assert entry["max_in_degree"] == 4
    assert entry["spatial_radius"] == pytest.approx(0.5)


# --- M19: inter_column_connectivity -------------------------------------------
@pytest.mark.parametrize("key", ["p_feedforward", "p_feedback"])
@pytest.mark.parametrize("bad_p", [True, False, np.bool_(True), "0.3", -0.1, 1.1, float("nan"), float("inf"), 10**400])
def test_inter_column_connectivity_rejects_invalid_probs(key, bad_p):
    with pytest.raises(ValueError, match=key):
        Configuration_config_guards().inter_column_connectivity(**{key: bad_p})


@pytest.mark.parametrize("key", ["feedforward_weight_range", "feedback_weight_range"])
@pytest.mark.parametrize(
    "bad_range",
    [
        "01",
        b"01",
        (1.0,),
        (1.0, 2.0, 3.0),
        (2.0, 1.0),
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (False, True),
        (np.bool_(False), 1.0),
        ("0.1", "1.0"),
        (0.0, 10**400),
    ],
)
def test_inter_column_connectivity_rejects_invalid_weight_ranges(key, bad_range):
    with pytest.raises(ValueError, match=key):
        Configuration_config_guards().inter_column_connectivity(**{key: bad_range})


@pytest.mark.parametrize("bad_seed", [True, False, np.bool_(True), 1.5, "7"])
def test_inter_column_connectivity_rejects_invalid_seed(bad_seed):
    with pytest.raises(ValueError, match="edge_seed|seed"):
        Configuration_config_guards().inter_column_connectivity(seed=bad_seed)


def test_inter_column_connectivity_accepts_equal_finite_bounds_and_int_seed():
    cfg = Configuration_config_guards().inter_column_connectivity(
        p_feedforward=0.0,
        p_feedback=1.0,
        feedforward_weight_range=(1.0, 1.0),
        feedback_weight_range=(0.2, 0.5),
        seed=np.int64(3),
    )
    spec = cfg.metadata["inter_column_connectivity"][-1]
    assert spec["feedforward_weight_range"] == (1.0, 1.0)
    assert spec["p_feedforward"] == 0.0
    assert spec["p_feedback"] == 1.0


# --- M20: geometry, layer_fractions, area_layer_cell_types --------------------
@pytest.mark.parametrize("bad_t", [True, False, np.bool_(True), "0.5", 0.0, -0.1, float("nan"), float("inf"), 10**400])
def test_geometry_rejects_invalid_thickness(bad_t):
    with pytest.raises(ValueError):
        Configuration_config_guards().geometry(layer_thickness={"L1": bad_t})


def test_geometry_rejects_colliding_str_keys():
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration_config_guards().geometry(layer_thickness={1: 0.5, "1": 0.5})


def test_geometry_validates_and_copies_layer_cell_types():
    with pytest.raises(ValueError):
        Configuration_config_guards().geometry(layer_cell_types={"L1": {"E": True}})
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration_config_guards().geometry(layer_cell_types={1: {"E": 1.0}, "1": {"E": 1.0}})
    src = {"L1": {"E": 0.8, "PV": 0.2}}
    cfg = Configuration_config_guards().geometry(layer_cell_types=src)
    src["L1"]["E"] = 0.0
    assert cfg.metadata["layer_cell_types"]["L1"]["E"] == pytest.approx(0.8)


@pytest.mark.parametrize(
    "bad_span",
    [
        (False, True),
        (np.bool_(False), 0.5),
        (0.0, np.bool_(True)),
        ("0.0", "1.0"),
        (float("nan"), 1.0),
        (0.0, float("inf")),
        (0.0, 10**400),
        "01",
    ],
)
def test_layer_fractions_rejects_invalid_bounds(bad_span):
    with pytest.raises(ValueError):
        Configuration_config_guards().layer_fractions(layer_fractions={"L1": bad_span})


def test_layer_fractions_rejects_empty_and_colliding_keys():
    with pytest.raises(ValueError):
        Configuration_config_guards().layer_fractions(layer_fractions={})
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration_config_guards().layer_fractions(layer_fractions={1: (0.0, 0.5), "1": (0.5, 1.0)})


def test_layer_fractions_validates_and_deep_copies_layer_cell_types():
    with pytest.raises(ValueError):
        Configuration_config_guards().layer_fractions(layer_cell_types={"L1": {"E": False}})
    src = {"L1": {"E": 0.7, "PV": 0.3}}
    cfg = Configuration_config_guards().layer_fractions(layer_cell_types=src)
    src["L1"]["E"] = 0.1
    assert cfg.metadata["layer_cell_types"]["L1"]["E"] == pytest.approx(0.7)


@pytest.mark.parametrize("bad_f", [True, False, np.bool_(True), "1.0", -0.1, float("nan"), 10**400])
def test_area_layer_cell_types_rejects_bad_fractions(bad_f):
    with pytest.raises(ValueError):
        Configuration_config_guards().area_layer_cell_types("V1", {"L1": {"E": bad_f}})


def test_area_layer_cell_types_rejects_colliding_layer_keys():
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration_config_guards().area_layer_cell_types("V1", {1: {"E": 1.0}, "1": {"E": 1.0}})


# --- LOW checks ---------------------------------------------------------------
def test_circuit_json_safe_rejects_colliding_str_keys():
    with pytest.raises(ValueError, match="collid|duplicate"):
        _circuit_json_safe({1: "a", "1": "b"}, "root")


def test_check_cell_type_fractions_rejects_colliding_str_keys_and_overflow():
    with pytest.raises(ValueError, match="collid|duplicate"):
        _check_cell_type_fractions({1: 0.5, "1": 0.5})
    with pytest.raises(ValueError):
        _check_cell_type_fractions({"E": 10**400})
    with pytest.raises(ValueError, match="finite"):
        _check_cell_type_fractions({"E": 1e308, "PV": 1e308})


@pytest.mark.parametrize("bad_n", [True, False, np.bool_(True), 2.5, "4"])
def test_column_and_population_reject_bad_n(bad_n):
    with pytest.raises(ValueError):
        Configuration_config_guards().column("V1", ["L4"], bad_n)
    with pytest.raises(ValueError):
        Configuration_config_guards().population(bad_n, {"L4": 1.0})


def test_column_and_population_reject_bare_str_layers():
    with pytest.raises(ValueError, match="layers"):
        Configuration_config_guards().column("V1", "L4", 4)
    with pytest.raises(ValueError, match="layers"):
        Configuration_config_guards().population(4, {"L": 0.5, "4": 0.5}, layers="L4")


@pytest.mark.parametrize("bad_share", [True, False, np.bool_(True), "0.5", 10**400])
def test_population_rejects_bad_neuron_shares(bad_share):
    with pytest.raises(ValueError):
        Configuration_config_guards().population(4, {"L4": bad_share})


def test_population_rejects_colliding_neuron_keys():
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration_config_guards().population(4, {1: 0.5, "1": 0.5})


@pytest.mark.parametrize(
    "bad_bounds",
    ["01", b"01", (False, True), (np.bool_(False), 1.0), ("0.0", "1.0"), (0.0, 10**400)],
)
def test_trainables_rejects_invalid_bounds(bad_bounds):
    with pytest.raises(ValueError):
        Configuration_config_guards().trainables(name="t", path="x", bounds=bad_bounds)


@pytest.mark.parametrize("bad_shape", ["12", b"12", (True,), (np.bool_(True),), (1.5,), ("2",)])
def test_objective_outputs_rejects_invalid_shape(bad_shape):
    with pytest.raises(ValueError):
        Configuration_config_guards().objective_outputs(name="o", shape=bad_shape)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x_min": True},
        {"x_min": np.bool_(False)},
        {"x_min": "0.0"},
        {"x_min": float("nan")},
        {"x_min": 10**400},
        {"x_max": True},
        {"x_max": float("inf")},
        {"x_min": 5.0, "x_max": 5.0},
        {"x_min": 6.0, "x_max": 2.0},
    ],
)
def test_set_emitter_rejects_invalid_x_bounds(kwargs):
    with pytest.raises(ValueError):
        Configuration_config_guards().set_emitter(family="homeostatic_ei", **kwargs)


@pytest.mark.parametrize("bad_budget", [True, False, np.bool_(True), 0, -5, 1.5, "10"])
def test_optimizer_rejects_invalid_budget(bad_budget):
    with pytest.raises(ValueError, match="budget"):
        Configuration_config_guards().optimizer(budget=bad_budget)


def test_homeostasis_and_hdp_reset_clears_stale_params():
    cfg = Configuration_config_guards().homeostasis(relative_baseline=2.0).homeostasis(1.0)
    assert cfg.metadata["enable_homeostasis"] is False
    assert "homeostasis_params" not in cfg.metadata

    cfg2 = Configuration_config_guards().hdp(relative_baseline=2.0).hdp(1.0)
    assert cfg2.metadata["enable_hdp"] is False
    assert "hdp_params" not in cfg2.metadata


# --- Pinned quirks preserved --------------------------------------------------
def test_set_emitter_defers_rule_name_validation():
    cfg = Configuration_config_guards().set_emitter(
        family="homeostatic_ei",
        activation_rule="not_a_real_rule",
    )
    assert cfg.emitters[-1]["homeostatic_ei_rules"]["activation_rule"] == "not_a_real_rule"


def test_clamp_truth_gate_metadata_coerces_unknown_solver():
    from jaxfne._config import clamp_truth_gate_metadata

    out = clamp_truth_gate_metadata(
        {"field_solver_status": "bogus", "physical_amplitude_calibrated": True}
    )
    assert out["field_solver_status"] == "linear_solver"
    assert out["physical_amplitude_calibrated"] is False


# --- construct_connectivity_guards ---
# Regression and guard tests for jaxfne._construct_connectivity.


def _col(name, n, seed, *, layers=("L2/3", "L4"), dt_ms=0.5):
    cfg = (
        jtfne.Configuration()
        .runtime(duration_ms=20, dt_ms=dt_ms, seed=seed, recurrent_backend="edge_list")
        .column(name, layers=list(layers), n=n)
        .cell_types({"E": 0.7, "PV": 0.3})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _edge_list(n_edges, *, dtype=jnp.float32, status="calibrated_test", value=0.25):
    pre = jnp.arange(n_edges, dtype=jnp.int32)
    post = (jnp.arange(n_edges, dtype=jnp.int32) + 1) % max(n_edges, 1)
    w = jnp.full((n_edges,), value, dtype=dtype)
    ri = jnp.zeros((n_edges,), dtype=jnp.int32)
    tau = jnp.full((n_edges,), 2.0, dtype=dtype)
    ds = jnp.zeros((n_edges,), dtype=jnp.int32)
    return EdgeList(
        pre=pre,
        post=post,
        weight=w,
        receptor_index=ri,
        tau_ms=tau,
        delay_steps=ds,
        source_calibration_status=status,
    )


# --- H1: connect() with magnitude_times_presynaptic_sign ----------------------
def test_connect_materializes_magnitude_times_presynaptic_sign_members():
    m0 = _col("V1", 10, 0)
    m1 = _col("V2", 8, 1)
    mags = (0.25, 0.4)
    members = []
    expected_w = []
    for m, mag in zip((m0, m1), mags):
        el = m.params["edge_list"]
        n_e = int(el.n_edges)
        assert n_e > 0
        sign = np.asarray(m.params["emitter"].sign, dtype=np.float32)
        compact = EdgeList(
            pre=el.pre,
            post=el.post,
            weight=jnp.zeros((0,), dtype=jnp.float32),
            receptor_index=el.receptor_index,
            tau_ms=el.tau_ms,
            tau_storage=el.tau_storage,
            delay_steps=el.delay_steps,
            delay_storage=el.delay_storage,
            uniform_delay_steps=el.uniform_delay_steps,
            receptor_index_storage=el.receptor_index_storage,
            mechanism_tau_table=el.mechanism_tau_table,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(mag, dtype=jnp.float32),
            source_calibration_status=el.source_calibration_status,
        )
        members.append(replace(m, params={**m.params, "edge_list": compact}))
        expected_w.append(mag * sign[np.asarray(el.pre, dtype=np.int32)])

    ens = jtfne.connect(members[0], members[1], namespace=("A", "B"))
    el_out = ens.params["edge_list"]
    actual_w = np.asarray(
        resolve_edge_weight(el_out, jnp.float32, presynaptic_sign=ens.params["emitter"].sign),
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual_w, np.concatenate(expected_w), rtol=1e-6, atol=1e-6)


# --- H2: nested ensemble cross_model ownership --------------------------------
def test_connect_nested_ensemble_rewrites_cross_model_scope_both_orders():
    m0, m1, m2 = _col("V1", 10, 0), _col("V2", 8, 1), _col("V3", 6, 2)
    r01 = dict(
        name="v1_to_v2",
        source={"model": 0, "area": "V1", "cell_type": "E"},
        target={"model": 1, "area": "V2"},
        probability=0.5,
        weight=0.3,
        sign="excitatory",
    )
    m01 = jtfne.connect(m0, m1, namespace=("A", "B"), edges=[r01])
    assert m01.cfg.metadata["ensemble"]["cross_model_edges"] > 0
    m01_conns_before = [dict(r) for r in m01.cfg.metadata["circuit"]["connections"]]

    ens_left = jtfne.connect(m01, m2, namespace=("AB", "C"))
    ens_right = jtfne.connect(m2, m01, namespace=("C", "AB"))
    # Rewriting scope for the merged ensemble must not mutate the input nested member.
    assert m01.cfg.metadata["circuit"]["connections"] == m01_conns_before
    assert any(r.get("scope") == "cross_model" for r in m01.cfg.metadata["circuit"]["connections"])

    for ens, sizes in (
        (ens_left, (m01.params["edge_list"].n_edges, m2.params["edge_list"].n_edges)),
        (ens_right, (m2.params["edge_list"].n_edges, m01.params["edge_list"].n_edges)),
    ):
        own = jtfne.ensemble_edge_ownership(ens)
        assert own["member_ranges"] == [(0, sizes[0]), (sizes[0], sizes[0] + sizes[1])]
        assert own["cross_ranges"] == []

    left_conns = ens_left.cfg.metadata["circuit"]["connections"]
    inherited = [r for r in left_conns if r.get("name") == "v1_to_v2"]
    assert len(inherited) == 1
    assert inherited[0]["scope"] == "member_ensemble"

    # Adding a new top-level cross edge must count only the new rule in cross_ranges.
    r_left = dict(
        name="ab_to_c",
        source={"model": 0, "cell_type": "E"},
        target={"model": 1, "area": "V3"},
        probability=1.0,
        weight=0.2,
        sign="excitatory",
    )
    r_right = dict(
        name="c_to_ab",
        source={"model": 0, "area": "V3", "cell_type": "E"},
        target={"model": 1},
        probability=1.0,
        weight=0.2,
        sign="excitatory",
    )
    ens_left_x = jtfne.connect(m01, m2, namespace=("AB", "C"), edges=[r_left])
    ens_right_x = jtfne.connect(m2, m01, namespace=("C", "AB"), edges=[r_right])

    for ens in (ens_left_x, ens_right_x):
        own = jtfne.ensemble_edge_ownership(ens)
        assert len(own["cross_ranges"]) == 1
        lo, hi = own["cross_ranges"][0]
        assert hi - lo == ens.cfg.metadata["ensemble"]["cross_model_edges"]
        assert hi == int(ens.params["edge_list"].n_edges)


# --- M6: _compile_connection_rules validation before skip ---------------------
def _compile_one(rule, *, dt_ms=0.5, default_seed=0, n=4):
    return _compile_connection_rules(
        [rule],
        ["V1"] * n,
        ["L4"] * n,
        ["E"] * n,
        np.ones(n, dtype=np.float32),
        n,
        jnp.float32,
        default_seed,
        dt_ms=dt_ms,
    )


@pytest.mark.parametrize(
    "bad_p",
    [True, False, np.bool_(True), np.bool_(False), -0.1, 1.1, float("nan"), float("inf"), 10**400, "bad"],
)
def test_compile_connection_rules_rejects_bad_probability(bad_p):
    with pytest.raises(ValueError, match="probability"):
        _compile_one({"name": "r", "source": {}, "target": {}, "probability": bad_p})
    with pytest.raises(ValueError, match="probability"):
        _compile_one(
            {"name": "r", "source": {"area": "NONE"}, "target": {}, "probability": bad_p}
        )


@pytest.mark.parametrize(
    "bad_w",
    [True, False, np.bool_(True), np.bool_(False), float("nan"), float("inf"), 10**400, "bad"],
)
def test_compile_connection_rules_rejects_bad_weight(bad_w):
    with pytest.raises(ValueError, match="weight"):
        _compile_one({"name": "r", "source": {}, "target": {}, "weight": bad_w})
    with pytest.raises(ValueError, match="weight"):
        _compile_one(
            {"name": "r", "source": {}, "target": {}, "probability": 0.0, "weight": bad_w}
        )
    with pytest.raises(ValueError, match="weight"):
        _compile_one(
            {"name": "r", "source": {"area": "NONE"}, "target": {}, "weight": bad_w}
        )


@pytest.mark.parametrize(
    "bad_delay",
    [-1.0, float("nan"), float("inf"), 0.01, True, np.bool_(True), np.bool_(False), 10**400, "bad"],
)
def test_compile_connection_rules_validates_delay_before_skip(bad_delay):
    # Empty selector
    with pytest.raises(ValueError):
        _compile_one({"name": "r", "source": {"area": "NONE"}, "target": {}, "delay_ms": bad_delay})
    # Zero probability
    with pytest.raises(ValueError):
        _compile_one({"name": "r", "source": {}, "target": {}, "probability": 0.0, "delay_ms": bad_delay})


# --- M7: density fallback multiedge warning -----------------------------------
def test_compile_connection_rules_density_fallback_warns_multiedges(monkeypatch):
    import jaxfne._construct_connectivity as mod

    monkeypatch.setattr(mod, "_CONNECTIONS_EXACT_PRODUCT_CAP", 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _compile_one({"name": "big", "source": {}, "target": {}, "probability": 0.5, "sampling": "density"})
    msgs = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert any("multiedge" in m.lower() or "replacement" in m.lower() or "duplicate" in m.lower() for m in msgs)


# --- M13: _concat_edge_lists dtype cast & calibration reconciliation ----------
def test_concat_edge_lists_casts_weight_dtype():
    a = _edge_list(2, dtype=jnp.float16, status="cal_a", value=0.5)
    b = _edge_list(2, dtype=jnp.float32, status="cal_a", value=0.25)
    out = _concat_edge_lists(a, b)
    assert out.weight.dtype == jnp.float16
    np.testing.assert_allclose(np.asarray(out.weight), [0.5, 0.5, 0.25, 0.25])


def test_concat_edge_lists_reconciles_calibration_status():
    e_a = _edge_list(0, status="default_a")
    e_b = _edge_list(0, status="default_b")
    n_a = _edge_list(2, status="cal_a")
    n_b_same = _edge_list(2, status="cal_a")
    n_b_diff = _edge_list(2, status="cal_b")

    assert _concat_edge_lists(e_a, n_b_diff).source_calibration_status == "cal_b"
    assert _concat_edge_lists(n_a, e_b).source_calibration_status == "cal_a"
    assert _concat_edge_lists(n_a, n_b_same).source_calibration_status == "cal_a"
    assert _concat_edge_lists(n_a, n_b_diff).source_calibration_status == "mixed_uncalibrated_proxy"
    assert _concat_edge_lists(e_a, e_b).source_calibration_status == "default_a"


# --- Safe LOW guards ----------------------------------------------------------
@pytest.mark.parametrize("bad_sign", ["bogus", "", 123])
def test_apply_edge_sign_policy_rejects_unknown_sign(bad_sign):
    with pytest.raises(ValueError, match="sign"):
        _apply_edge_sign_policy(bad_sign, np.array([1.0]), np.array([0]), np.array([1.0]))


def test_apply_edge_sign_policy_valid_values():
    sign_int = np.array([1.0, -1.0])
    pre = np.array([0, 1])
    mag = np.array([-2.0, 3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy("excitatory", mag, pre, sign_int), [2.0, 3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy("inhibitory", mag, pre, sign_int), [-2.0, -3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy("signed", mag, pre, sign_int), [2.0, -3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy(None, mag, pre, sign_int), [2.0, -3.0])


def test_connect_merge_positions_rejects_invalid_layout():
    m0, m1 = _col("V1", 4, 0), _col("V2", 4, 1)
    with pytest.raises(ValueError, match="layout"):
        _connect_merge_positions((m0, m1), "vertical", jnp.float32)


def test_interarea_w_guards():
    area = ["V1"] * 4 + ["V4"] * 4
    layer = ["L2"] * 2 + ["L4"] * 2 + ["L4"] * 2 + ["L5"] * 2
    cell = ["E"] * 8
    base_args = (area, layer, cell, 8, jnp.float32, 0)

    with pytest.raises(ValueError, match="duplicate"):
        _interarea_W(
            {"source_area": "V1", "target_area": "V4", "layer_to_layer_map": [("L2", "L4"), ("L2", "L5")]},
            *base_args,
        )
    for bad_p in (True, np.bool_(True), np.bool_(False), -0.1, 1.5, float("nan"), float("inf"), 10**400):
        with pytest.raises(ValueError):
            _interarea_W({"p_feedforward": bad_p}, *base_args)
        with pytest.raises(ValueError):
            _interarea_W({"p_feedback": bad_p}, *base_args)
    for bad_range in (
        (),
        [],
        False,
        0,
        "12",
        b"12",
        {1: 2, 3: 4},
        (1.0,),
        (2.0, 1.0),
        (0.0, float("inf")),
        (0.0, 10**400),
        (True, 1.0),
        (np.bool_(False), 1.0),
    ):
        with pytest.raises(ValueError):
            _interarea_W({"feedforward_weight_range": bad_range}, *base_args)
        with pytest.raises(ValueError):
            _interarea_W({"feedback_weight_range": bad_range}, *base_args)
    with pytest.raises(ValueError, match="seed"):
        _interarea_W({"seed": -1}, *base_args)
    with pytest.raises(ValueError, match="seed"):
        _interarea_W({}, area, layer, cell, 8, jnp.float32, -1)
    with pytest.raises(ValueError, match="seed"):
        _interarea_W({}, area, layer, cell, 8, jnp.float32, True)


@pytest.mark.parametrize("bad_seed", [-1, True, np.bool_(True), np.bool_(False)])
def test_compile_connection_rules_rejects_negative_or_bool_seed(bad_seed):
    with pytest.raises(ValueError, match="seed"):
        _compile_one({"name": "r", "source": {}, "target": {}}, default_seed=bad_seed)
    with pytest.raises(ValueError, match="seed"):
        _compile_one({"name": "r", "source": {}, "target": {}, "seed": bad_seed}, default_seed=0)


def test_connect_column_height_mm_none_handled():
    m0 = _col("V1", 6, 0)
    m1 = _col("V2", 6, 1)
    m0_h = replace(m0, params={**m0.params, "column_height_mm": 2.0})
    m1_none = replace(m1, params={**m1.params, "column_height_mm": None})
    with pytest.raises(ValueError, match="refusing to merge laminar"):
        jtfne.connect(m0_h, m1_none, namespace=("A", "B"))

    m0_none = replace(m0, params={**m0.params, "column_height_mm": None})
    ens = jtfne.connect(m0_none, m1_none, namespace=("A", "B"))
    assert "column_height_mm" not in ens.params
_SCALAR_GUARD_MATRIX = (
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    10**400,
    1 + 2j,
    np.array(1 + 2j),
    b"12",
    bytearray(b"12"),
    np.str_("0.5"),
    np.array("0.5"),
    np.bytes_(b"0.5"),
    np.array(b"0.5"),
    np.array(True, dtype=object),
    np.array("0.5", dtype=object),
    np.array([1.0]),
    np.array([True]),
    np.array(["0.5"]),
    np.array([b"0.5"]),
)


@pytest.mark.parametrize("bad", _SCALAR_GUARD_MATRIX)
def test_require_finite_prob_and_real_reject_scalar_matrix(bad):
    from jaxfne._construct_connectivity import _require_finite_prob, _require_finite_real

    with pytest.raises(ValueError, match="probability"):
        _require_finite_prob(bad, "probability")
    with pytest.raises(ValueError, match="weight"):
        _require_finite_real(bad, "weight")


# --- construct_families_hardening ---
# Regression tests for validation, dtype, sharing-group, and aliasing fixes across construct families.
BAD_SCALARS = (
    True,
    False,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    np.array([1.0]),
    [1.0, True],
    np.str_("12"),
    np.bytes_(b"12"),
    np.array("12"),
    np.array(b"12"),
    np.array(1.0, dtype=object),
    10**400,
    1 + 2j,
    b"12",
    bytearray(b"12"),
)


def _make_lif_params_and_rows(cell_type: str = "simple") -> tuple[LIFNetworkParams, list[dict]]:
    base = make_lif_params([cell_type])
    params = LIFNetworkParams(
        tau_m_ms=jnp.asarray(base.tau_m_ms, dtype=jnp.float32),
        v_thresh_mV=jnp.asarray(base.v_thresh_mV, dtype=jnp.float32),
        v_reset_mV=jnp.asarray(base.v_reset_mV, dtype=jnp.float32),
        v_min_mV=jnp.asarray(base.v_min_mV, dtype=jnp.float32),
        eta_rp_mV=jnp.asarray(base.eta_rp_mV, dtype=jnp.float32),
        tau_rp_ms=jnp.asarray(base.tau_rp_ms, dtype=jnp.float32),
        tau_sra_ms=jnp.asarray(base.tau_sra_ms, dtype=jnp.float32),
        delta_sra_mV=jnp.asarray(base.delta_sra_mV, dtype=jnp.float32),
        t_ref_ms=jnp.asarray(base.t_ref_ms, dtype=jnp.float32),
        tau_syn_ms=jnp.asarray(base.tau_syn_ms, dtype=jnp.float32),
        drive=jnp.asarray([0.0], dtype=jnp.float32),
        sign=jnp.asarray([1.0], dtype=jnp.float32),
        W=jnp.zeros((0, 0), dtype=jnp.float32),
        labels=(cell_type,),
        layer_labels=("L4",),
    )
    rows = [{"area": "V1", "layer": "L4", "cell_type": cell_type}]
    return params, rows


def _make_adex2comp_cfg(*, comp: dict | None = None, dtype: str = "float32", with_edge: bool = True):
    cfg = (
        jf.Configuration()
        .network(name="net", n=4, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .runtime(seed=0, dtype=dtype)
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
    )
    cparams = comp if comp is not None else {"alpha_soma": 0.5, "g_c_nS": 10.0}
    for ct in ("E", "PV"):
        cfg = cfg.cell_params({"cell_type": ct}, dict(cparams))
    if with_edge:
        cfg = cfg.connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            mechanism="AMPA",
            weight=0.5,
            probability=1.0,
            delay_ms=1.0,
        )
    return cfg


def _make_hh_cfg(*, n=2, weight=1.0, dtype: str = "float32"):
    return (
        jf.Configuration()
        .network(name="hhnet", n=n, cell_types={"E": 1.0})
        .emitter(family="hh")
        .runtime(seed=0, dtype=dtype)
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=None,
            weight=weight,
            mechanism="ampa",
        )
    )


def _make_lif_tensor(*, local_inhibition: dict | None = None) -> NeuronalTensor:
    conn = InterConnection(
        source_layer="L4",
        source_neuron_type="E",
        target_layer="L4",
        target_neuron_type="E",
        mechanism="AMPA",
        static=StaticParams(dT_ms=5.0),
    )
    if local_inhibition is not None:
        # Bypass dataclass validation to exercise _construct_lif.py directly.
        object.__setattr__(conn, "local_inhibition", local_inhibition)
    return NeuronalTensor(
        name="lif_t",
        areas=[
            Area(
                name="V1",
                layers=[
                    Layer(
                        name="L4",
                        n_neurons=4,
                        neuron_types=[NeuronType.make("E"), NeuronType.make("PV")],
                    )
                ],
                inter_connections=[conn],
            )
        ],
    )


# ---- LIF ----
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("-inf")])
def test_lif_param_overrides_refuse_nonpositive_tau_sra_ms(bad):
    params, rows = _make_lif_params_and_rows("complex")
    with pytest.raises(ValueError, match="tau_sra_ms"):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "complex"): {"tau_sra_ms": bad}})


def test_lif_param_overrides_allow_inf_tau_sra_ms_for_complex():
    params, rows = _make_lif_params_and_rows("complex")
    out = apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "complex"): {"tau_sra_ms": math.inf}})
    assert math.isinf(float(out.tau_sra_ms[0])) and float(out.tau_sra_ms[0]) > 0.0


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_lif_param_overrides_refuse_bad_tau_rp_ms(bad):
    params, rows = _make_lif_params_and_rows("simple")
    with pytest.raises(ValueError, match="tau_rp_ms"):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_rp_ms": bad}})


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_lif_param_overrides_scalar_guard_matrix(bad):
    params, rows = _make_lif_params_and_rows("simple")
    with pytest.raises(ValueError):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_m_ms": bad}})


def test_lif_param_overrides_post_cast_underflow_and_overflow():
    params, rows = _make_lif_params_and_rows("simple")
    with pytest.raises(ValueError):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_m_ms": 1e-50}})
    with pytest.raises(ValueError):
        apply_lif_triple_param_overrides(params, rows, {("V1", "L4", "simple"): {"tau_m_ms": 1e40}})


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_lif_position_group_refuses_bad_scalars(bad):
    with pytest.raises(ValueError):
        _position_group_of_neuron([{"x": bad, "y": 0.0}], label="local_inhibition")
    with pytest.raises(ValueError):
        _position_group_of_neuron([{"x": 0.0, "y": bad}], label="local_inhibition")


@pytest.mark.parametrize("bad_rounds", [True, False, np.bool_(True), 1.5, "2"])
def test_lif_local_inhibition_refuses_non_int_rounds(bad_rounds):
    tensor = _make_lif_tensor(local_inhibition={"order": "ascending", "rounds": bad_rounds})
    with pytest.raises(ValueError, match="rounds"):
        construct_lif_tensor_model(tensor)


def test_lif_edge_arrays_numpy_groups_and_sparse_large_ids():
    edges = SimpleNamespace(
        n_edges=3,
        pre=np.array([0, 1, 0], dtype=np.int64),
        post=np.array([1, 0, 1], dtype=np.int64),
        weight=np.array([1.0, 3.0, 5.0], dtype=np.float64),
        weight_storage="per_edge",
        delay_steps=np.array([1, 1, 1], dtype=np.int64),
        delay_storage="per_edge",
        delay_uniform_steps=None,
        mechanism=None,
    )
    model = SimpleNamespace(
        params={"edge_list": edges, "emitter": SimpleNamespace(sign=np.array([1.0, 1.0]))},
        static={"lif": {"sharing_group_of_edge": np.array([10**12, 10**12, 10**12 + 7], dtype=np.int64)}},
    )
    out = lif_edge_arrays(model)
    assert out["weight_sharing"] is True
    np.testing.assert_allclose(out["weight"], [2.0, 2.0, 5.0])


def test_lif_sharing_group_negative_id_refused(monkeypatch):
    tensor = _make_lif_tensor()
    import jaxfne.core as core_mod

    orig_construct = core_mod.construct

    def _patched_construct(cfg):
        model = orig_construct(cfg)
        meta = dict(model.cfg.metadata)
        circuit = dict(meta.get("circuit") or {})
        conns = [dict(c) for c in circuit.get("connections", [])]
        if conns:
            n_e = int(conns[0].get("compiled_n_edges", 0) or 0)
            conns[0]["weight_sharing"] = "shared"
            conns[0]["sharing_group_of_edge"] = [-1] * n_e
            circuit["connections"] = conns
            meta["circuit"] = circuit
            model = replace(model, cfg=replace(model.cfg, metadata=meta))
        return model

    monkeypatch.setattr(core_mod, "construct", _patched_construct)
    with pytest.raises(ValueError, match="sharing_group_of_edge|>= 0|negative"):
        construct_lif_tensor_model(tensor)


# ---- AdEx2Comp ----
def test_adex2comp_explicit_els_override_rechecks_vpeak():
    with pytest.raises(ValueError, match="Vpeak_mV"):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{"Vpeak_mV": -10.0}],
            [{"Cs_pF": 100.0, "Cd_pF": 50.0, "gLs_nS": 5.0, "gLd_nS": 2.0, "gc_nS": 10.0, "ELs_mV": -5.0}],
            jnp.float32,
        )


def test_adex2comp_matched_alpha_one_requires_zero_gc():
    with pytest.raises(ValueError, match="g_c_nS"):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{}],
            [{"alpha_soma": 1.0, "g_c_nS": 10.0}],
            jnp.float32,
        )


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_adex2comp_scalar_guard_matrix(bad):
    # Bypass Configuration.cell_params JSON check to exercise _refuse_adex2comp_cell_params directly.
    cfg = SimpleNamespace(
        networks=[{"n": 2, "cell_types": {"E": 1.0}}],
        metadata={"circuit": {"cell_params": [{"selector": {"cell_type": "E"}, "params": {"C_pF": bad}}]}},
    )
    with pytest.raises(ValueError):
        _refuse_adex2comp_cell_params(cfg)
    with pytest.raises(ValueError):
        _split_somatic_and_compartment_fields({"C_pF": bad}, where="test")


def test_adex2comp_refuse_sim_checks_dt_and_seed():
    cfg = _make_adex2comp_cfg()
    bad_dt_cfg = replace(cfg, metadata={**cfg.metadata, "dt_ms": 10**400})
    with pytest.raises(ValueError):
        refuse_adex2comp_simulation(jf.Simulation(duration_ms=5.0, dt_ms=0.1), bad_dt_cfg)
    with pytest.raises(ValueError, match="seed"):
        refuse_adex2comp_simulation(jf.Simulation(duration_ms=5.0, dt_ms=0.1, seed=True), cfg)


def test_adex2comp_positions_target_compartment_dtype_and_copy():
    if not jax.config.read("jax_enable_x64"):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            construct_adex2comp_model(_make_adex2comp_cfg(dtype="float64"))

    cfg = _make_adex2comp_cfg()
    rows = [
        {"neuron_id": i, "area": "V1", "layer": "L4", "cell_type": ct}
        for i, ct in enumerate(("E", "E", "PV", "PV"))
    ]
    good_pos = np.zeros((4, 3), dtype=np.float64)
    model = construct_adex2comp_model(cfg, neuron_rows=rows, positions=good_pos)
    assert model.params["positions"].dtype == jnp.float32

    with pytest.raises(ValueError):
        construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.full((4, 3), np.nan))
    with pytest.raises(ValueError):
        construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.zeros((4, 3), dtype=bool))
    with pytest.raises(ValueError):
        construct_adex2comp_model(cfg, neuron_rows=rows, positions=np.zeros((4, 3), dtype=np.complex128))
    with pytest.raises(ValueError):
        construct_adex2comp_model(
            cfg,
            neuron_rows=rows,
            positions=[[1.0, True, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        )

    # Bypass Configuration.connections validation to exercise _construct_adex2comp.py directly.
    base_meta = dict(cfg.metadata)
    base_circuit = dict(base_meta["circuit"])
    bad_conns = [dict(c) for c in base_circuit["connections"]]
    bad_conns[0]["target_compartment"] = "axon"
    base_circuit["connections"] = bad_conns
    base_meta["circuit"] = base_circuit
    bad_tc_cfg = replace(cfg, metadata=base_meta)
    with pytest.raises(ValueError, match="target_compartment"):
        construct_adex2comp_model(bad_tc_cfg)

    with pytest.raises(ValueError):
        adex2comp_kernel_args(construct_adex2comp_model(_make_adex2comp_cfg(with_edge=False)), dt_ms=True)

    kw = adex2comp_kernel_args(model, dt_ms=0.1)
    assert kw["edge_pre"].size > 0
    orig = kw["edge_pre"].copy()
    kw["edge_pre"][0] = 999
    assert np.array_equal(model.static["adex2comp"]["pre"], orig)


def test_adex2comp_post_cast_underflow_and_overflow():
    with pytest.raises(ValueError):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{}],
            [{"Cs_pF": 1e-50, "Cd_pF": 0.0, "gLs_nS": 5.0, "gLd_nS": 0.0, "gc_nS": 0.0}],
            jnp.float32,
        )
    with pytest.raises(ValueError):
        _build_adex2comp_params_from_neuron_dicts(
            ("E",),
            [{"EL_mV": 1e40}],
            [{"alpha_soma": 1.0, "g_c_nS": 0.0}],
            jnp.float32,
        )


# ---- HH ----
@pytest.mark.parametrize("bad_n", [True, False, np.bool_(True), 3.9, "5", 0, -2])
def test_hh_population_refuses_bad_n(bad_n):
    cfg = SimpleNamespace(networks=[{"n": bad_n, "cell_types": {"E": 1.0}}])
    with pytest.raises(ValueError):
        _hh_population(cfg)


@pytest.mark.parametrize("bad_w", BAD_SCALARS)
def test_hh_rules_scalar_guard_matrix_on_weight(bad_w):
    cfg = SimpleNamespace(
        metadata={
            "circuit": {
                "connections": [{"name": "ee", "mechanism": "ampa", "weight": bad_w}]
            }
        }
    )
    with pytest.raises(ValueError):
        _hh_rules(cfg, ["ampa"])


def _cfg_with_hh_weight(weight):
    base = _make_hh_cfg(weight=1.0)
    meta = dict(base.metadata)
    circuit = dict(meta["circuit"])
    conns = [dict(c) for c in circuit["connections"]]
    conns[0]["weight"] = weight
    circuit["connections"] = conns
    meta["circuit"] = circuit
    return replace(base, metadata=meta)


def test_hh_rules_handles_dict_weight_spec():
    cfg = _cfg_with_hh_weight({"mode": "scalar", "value": 1.5})
    rules = _hh_rules(cfg, ["ampa"])
    assert len(rules) == 1
    model = construct_hh_model(cfg)
    np.testing.assert_allclose(model.static["hh"]["weight"], 1.5)

    neg_cfg = _cfg_with_hh_weight({"mode": "scalar", "value": -1.0})
    with pytest.raises(ValueError, match="weight"):
        construct_hh_model(neg_cfg)


@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_hh_gate_init_and_dt_ms_scalar_guard_matrix(bad):
    cfg = _make_hh_cfg()
    with pytest.raises(ValueError):
        construct_hh_model(cfg, gate_init=bad)
    model = construct_hh_model(cfg)
    with pytest.raises(ValueError):
        hh_kernel_args(model, dt_ms=bad)


def test_hh_dtype_guard_and_kernel_args_copy():
    if not jax.config.read("jax_enable_x64"):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            construct_hh_model(_make_hh_cfg(dtype="float64"))

    morph = HHMorphology(parents=(-1, 0), length_um=(20.0, 40.0), radius_um=(5.0, 2.0), ra_ohmcm=100.0)
    model = construct_hh_model(_make_hh_cfg(), morphology=morph)
    kw = hh_kernel_args(model, dt_ms=0.1)
    for k, sk in (
        ("edge_pre", "pre"),
        ("edge_post", "post"),
        ("edge_receptor", "receptor"),
        ("edge_weight", "weight"),
        ("edge_pre_comp", "edge_pre_comp"),
        ("edge_post_comp", "edge_post_comp"),
        ("stim_comp", "stim_comp"),
        ("record_comp", "record_comp"),
    ):
        arr = kw[k]
        if arr.size:
            orig = arr.copy()
            arr[0] = arr[0] + 1
            assert np.array_equal(model.static["hh"][sk], orig)


# ---- Jansen-Rit ----
@pytest.mark.parametrize("bad", BAD_SCALARS + (0.0, -0.1, float("nan"), float("inf")))
def test_jr_drive_array_refuses_bad_dt_and_hold(bad):
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": 2.0}, seed=0, column=0, n_steps=10, dt_ms=bad)
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": bad}, seed=0, column=0, n_steps=10, dt_ms=0.1)


@pytest.mark.parametrize("bad_steps", [True, False, np.bool_(True), 1.5, "5", 0, -1])
def test_jr_drive_array_refuses_bad_n_steps(bad_steps):
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": 2.0}, seed=0, column=0, n_steps=bad_steps, dt_ms=0.1)


@pytest.mark.parametrize("bad_seed", [True, False, np.bool_(True), 1.5, "0"])
def test_jr_drive_array_refuses_bad_seed(bad_seed):
    with pytest.raises(ValueError):
        jansen_rit_drive_array({"low": 100.0, "high": 200.0, "hold_ms": 2.0}, seed=bad_seed, column=0, n_steps=10, dt_ms=0.1)


def test_jr_column_count_refuses_bool_cell_type_value():
    cfg_bool = SimpleNamespace(networks=[{"n": 2, "cell_types": {"column": True}}])
    with pytest.raises(ValueError, match="cell_types"):
        _column_count(cfg_bool)
    cfg_ok = SimpleNamespace(networks=[{"n": 2, "cell_types": {"column": np.float64(1.0)}}])
    assert _column_count(cfg_ok) == 2


def test_jr_refuse_sim_and_dtype_guard():
    cfg = jf.configuration().network(name="JR", kind="population", n=1).emitter(family="jansen_rit")
    bad_cfg = replace(cfg, metadata={**cfg.metadata, "dt_ms": 10**400})
    with pytest.raises(ValueError):
        refuse_jansen_rit_simulation(jf.Simulation(duration_ms=10.0, dt_ms=0.1), bad_cfg)
    if not jax.config.read("jax_enable_x64"):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            construct_jansen_rit_model(replace(cfg, metadata={**cfg.metadata, "dtype": "float64"}))


# ---- Rate ----
@pytest.mark.parametrize("bad", BAD_SCALARS)
def test_rate_checked_scalar_guard_matrix(bad):
    with pytest.raises(ValueError):
        _checked_rate_scalar("tau_ms", bad)
    with pytest.raises(ValueError):
        check_rate_params({"tau_ms": bad})


@pytest.mark.parametrize("good", [np.float32(2.5), np.float64(2.5), np.int64(2), np.int32(2)])
def test_rate_checked_scalar_accepts_numpy_reals(good):
    assert _checked_rate_scalar("tau_ms", good) == float(good)


# --- construct_population_guards ---
# Regression and guard tests for jaxfne._construct_population.


def _small_params(n: int = 4, labels: tuple[str, ...] | None = None):
    if labels is None:
        labels = ("E",) * (n // 2) + ("PV",) * (n - n // 2)
    layer_labels = ("L4",) * n
    area_labels = ("V1",) * n
    params = izhikevich_params_from_labels(
        labels=labels,
        layer_labels=layer_labels,
        dtype="float32",
        build_dense_connectivity=False,
    )
    return params, list(area_labels), list(layer_labels), list(labels)


# --- 1. p_connect validation & dense-path p_connect == 0.0 -------------------
@pytest.mark.parametrize(
    "bad_p",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        jnp.bool_(True),
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        "0.5",
        1 + 0j,
    ],
)
def test_apply_connectivity_rejects_invalid_p_connect(bad_p):
    params, area_labels, layer_labels, cell_labels = _small_params(4)
    metadata = {"connectivity": {"p_connect": bad_p}}
    with pytest.raises(ValueError, match="p_connect"):
        _apply_connectivity(
            params, area_labels, layer_labels, cell_labels, metadata, seed=0, dtype="float32"
        )


def test_apply_connectivity_dense_path_zero_p_connect_zeroes_within_area_W():
    labels = ["E"] * 4
    layer_labels = ["L2"] * 4
    area_labels = ["V1"] * 4
    params = izhikevich_params_from_labels(
        labels=labels, layer_labels=layer_labels, dtype="float32", build_dense_connectivity=False
    )
    metadata = {
        "connectivity": {"p_connect": 0.0, "within_gain": 0.45},
        "tcm_v1_6pop": True,
    }
    out_params, out_edges = _apply_connectivity(
        params, area_labels, layer_labels, labels, metadata, seed=0, dtype="float32"
    )
    assert out_edges is None
    assert out_params.W.shape == (4, 4)
    assert float(jnp.max(jnp.abs(out_params.W))) == 0.0


def test_apply_connectivity_dense_path_zero_p_connect_preserves_only_interarea():
    labels = ["E", "E", "E", "E"]
    layers = ["L2", "L3", "L4", "L4"]
    areas = ["V1", "V1", "V4", "V4"]
    params = izhikevich_params_from_labels(
        labels=labels, layer_labels=layers, dtype="float32", build_dense_connectivity=False
    )
    metadata = {
        "connectivity": {"p_connect": 0.0, "within_gain": 0.45, "feedforward_gain": 0.65},
        "suite2_interarea": True,
    }
    out_params, out_edges = _apply_connectivity(
        params, areas, layers, labels, metadata, seed=0, dtype="float32"
    )
    assert out_edges is None
    W = np.asarray(out_params.W)
    # Within-area blocks must be strictly zero when p_connect == 0.0.
    assert np.all(W[:2, :2] == 0.0)
    assert np.all(W[2:, 2:] == 0.0)
    # Inter-area feedforward block (V1 L2/L3 E -> V4 L4 E) remains non-zero.
    assert np.all(W[2:, :2] > 0.0)


# --- 2. _apply_cell_params rejects invalid scalars/elements even if matched==0 -
@pytest.mark.parametrize(
    "bad_val",
    [
        True,
        False,
        np.bool_(True),
        "bad",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        np.array([0.1, 0.2]),
        jnp.array(0.1),
    ],
)
def test_apply_cell_params_rejects_invalid_scalar_matched_and_unmatched(bad_val):
    params, _, layer_labels, labels = _small_params(4, labels=("E", "E", "PV", "PV"))
    declared = {"E", "PV", "SST"}

    meta_matched = {
        "random_v0": False,
        "circuit": {"cell_params": [{"selector": {"cell_type": "E"}, "params": {"a": bad_val}}]},
    }
    with pytest.raises(ValueError, match="finite real"):
        _apply_cell_params(params, labels, layer_labels, meta_matched, jnp.float32, declared)

    # Declared-but-absent type has matched == 0; invalid scalar must still fail.
    meta_unmatched = {
        "random_v0": False,
        "circuit": {"cell_params": [{"selector": {"cell_type": "SST"}, "params": {"a": bad_val}}]},
    }
    with pytest.raises(ValueError, match="finite real"):
        _apply_cell_params(params, labels, layer_labels, meta_unmatched, jnp.float32, declared)


@pytest.mark.parametrize(
    "bad_elem",
    [True, np.bool_(False), "bad", None, float("nan"), float("inf"), 10**400, np.array([0.1])],
)
def test_apply_cell_params_rejects_invalid_sequence_element(bad_elem):
    params, _, layer_labels, labels = _small_params(4, labels=("E", "E", "PV", "PV"))
    meta = {
        "random_v0": False,
        "circuit": {
            "cell_params": [{"selector": {"cell_type": "E"}, "params": {"a": [0.02, bad_elem]}}]
        },
    }
    with pytest.raises(ValueError, match="finite real"):
        _apply_cell_params(params, labels, layer_labels, meta, jnp.float32, {"E", "PV"})


# --- 3. _make_sparse_within_area_edges negative seed & unique pairs ----------
@pytest.mark.parametrize("seed", [-4242, -4243, -10000, -10**20])
def test_sparse_within_area_edges_handles_negative_seeds(seed):
    params, area_labels, _, _ = _small_params(20)
    edges_a = _make_sparse_within_area_edges(
        area_labels, params.sign, 20, within_gain=0.45, p_connect=0.2, seed=seed, jdtype=jnp.float32
    )
    edges_b = _make_sparse_within_area_edges(
        area_labels, params.sign, 20, within_gain=0.45, p_connect=0.2, seed=seed, jdtype=jnp.float32
    )
    assert np.array_equal(np.asarray(edges_a.pre), np.asarray(edges_b.pre))
    assert np.array_equal(np.asarray(edges_a.post), np.asarray(edges_b.post))
    assert np.array_equal(np.asarray(edges_a.weight), np.asarray(edges_b.weight))


def test_sparse_within_area_edges_no_duplicate_or_self_edges():
    n = 60
    params, area_labels, _, _ = _small_params(n)
    for p_connect in (0.3, 0.75):
        edges = _make_sparse_within_area_edges(
            area_labels,
            params.sign,
            n,
            within_gain=0.45,
            p_connect=p_connect,
            seed=7,
            jdtype=jnp.float32,
        )
        pre = np.asarray(edges.pre, dtype=np.int64)
        post = np.asarray(edges.post, dtype=np.int64)
        assert not np.any(pre == post)
        keys = pre * n + post
        assert np.unique(keys).size == keys.size


# --- 4. Reject bools and colliding stringified keys before coercion ----------
def test_area_layer_cell_type_map_rejects_bool_and_key_collisions():
    with pytest.raises(ValueError):
        _area_layer_cell_type_map({"area_layer_cell_types": {"V1": {"L4": {"E": True}}}}, "V1")
    with pytest.raises(ValueError, match="colliding"):
        _area_layer_cell_type_map({"area_layer_cell_types": {"V1": {4: {"E": 1.0}, "4": {"E": 1.0}}}}, "V1")
    with pytest.raises(ValueError):
        _area_layer_cell_type_map({"layer_cell_types": {"L4": {"E": False}}}, "V1")
    with pytest.raises(ValueError, match="colliding"):
        _area_layer_cell_type_map({"layer_cell_types": {"L4": {1: 0.5, "1": 0.5}}}, "V1")
    with pytest.raises(ValueError):
        _area_layer_cell_type_map({"cell_types": {"E": True}}, "V1")
    with pytest.raises(ValueError, match="colliding"):
        _area_layer_cell_type_map({"cell_types": {1: 0.5, "1": 0.5}}, "V1")


def test_area_layer_count_frac_rejects_bool_and_key_collisions():
    with pytest.raises(ValueError):
        _area_layer_count_frac({"area_layer_count_frac": {"V1": {"L4": True}}}, "V1")
    with pytest.raises(ValueError, match="colliding"):
        _area_layer_count_frac({"area_layer_count_frac": {"V1": {4: 0.5, "4": 0.5}}}, "V1")
    with pytest.raises(ValueError):
        _area_layer_count_frac({"layer_count_frac": {"L4": False}}, "V1")
    with pytest.raises(ValueError, match="colliding"):
        _area_layer_count_frac({"layer_count_frac": {4: 0.5, "4": 0.5}}, "V1")


def test_neuron_population_from_config_rejects_global_cell_type_bool_and_collision():
    cfg_bool = jtfne.Configuration(
        networks=[{"name": "V1", "n": 4, "cell_types": {"E": True, "PV": 0.5}}],
        metadata={"columns": [{"name": "V1", "layers": ["uniform_3d"], "n": 4}]},
    )
    with pytest.raises(ValueError):
        _neuron_population_from_config(cfg_bool)

    cfg_coll = jtfne.Configuration(
        networks=[{"name": "V1", "n": 4, "cell_types": {1: 0.5, "1": 0.5}}],
        metadata={"columns": [{"name": "V1", "layers": ["uniform_3d"], "n": 4}]},
    )
    with pytest.raises(ValueError, match="colliding"):
        _neuron_population_from_config(cfg_coll)


# --- 5. count_frac validation over layers (no silent fallback) ---------------
@pytest.mark.parametrize(
    "count_frac",
    [
        {"L2": 0.5, "L3": 0.5},  # zero sum over declared layer ["L4"]
        {"L4": -0.5, "L5": 1.5},  # negative
        {"L4": float("nan")},  # non-finite
        {"L4": float("inf")},  # non-finite
        {"L4": True},  # bool
        {"L4": 10**400},  # overflow
    ],
)
def test_neuron_population_from_config_rejects_invalid_count_frac(count_frac):
    cfg = jtfne.Configuration(
        networks=[{"name": "V1", "n": 4, "cell_types": {"E": 1.0}}],
        metadata={
            "columns": [{"name": "V1", "layers": ["L4"], "n": 4}],
            "area_layer_count_frac": {"V1": count_frac},
        },
    )
    with pytest.raises(ValueError):
        _neuron_population_from_config(cfg)


# --- 6. _refuse_unmatched_baseline_drive rejects huge int with ValueError ----
def test_refuse_unmatched_baseline_drive_rejects_overflow_int():
    with pytest.raises(ValueError, match="finite real"):
        _refuse_unmatched_baseline_drive(("E",), {"E": 10**400}, {"E"})


# --- 7. Return annotation of _neuron_population_from_config is 4-tuple -------
def test_neuron_population_from_config_return_annotation_is_4_tuple():
    hints = typing.get_type_hints(_neuron_population_from_config)
    ret = hints["return"]
    args = typing.get_args(ret)
    assert len(args) == 4
    assert args[0] is IzhikevichParams
    assert args[2] == dict[str, typing.Any]
    assert EdgeList in typing.get_args(args[3])
    assert type(None) in typing.get_args(args[3])


# --- tune_and_construct_guards ---
# Regression tests for tune, evaluate, adex, and homeostatic_ei guards.


def _izh_model(n: int = 12) -> Model:
    cfg = (
        jtfne.configuration()
        .network(n=n, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _sim(duration_ms: float = 15.0, dt_ms: float = 0.2, seed: int = 0):
    return jtfne.Simulation(duration_ms=duration_ms, dt_ms=dt_ms, seed=seed)


def _adex_cfg(*, cell_params=(), dtype: str = "float32"):
    cfg = (
        jtfne.configuration()
        .network(n=4, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="AMPA", kind="receptor", params={"reversal_mV": 0.0, "tau_ms": 5.0})
        .runtime(dtype=dtype)
    )
    for selector, params in cell_params:
        cfg = cfg.cell_params(selector, params)
    return cfg


def _hei_cfg(bound_mode: str = "stable", **emitter_kw):
    return (
        jtfne.configuration()
        .runtime(seed=0, duration_ms=5.0, dt_ms=0.5)
        .network(n=4)
        .set_emitter("homeostatic_ei", bound_mode=bound_mode, **emitter_kw)
        .field()
        .probe(modes=["vm"])
    )


# ---------------------------------------------------------------------------
# Config-metadata gates forward cfg_meta in evaluate and batched tune paths
# ---------------------------------------------------------------------------
def _model_with_custom_claim_level(level: str = "custom_test_scaffold") -> Model:
    base = _izh_model(12)
    meta = {**base.cfg.metadata, "claim_level": level}
    return Model(
        cfg=dataclasses.replace(base.cfg, metadata=meta),
        params=dict(base.params),
        static=dict(base.static),
    )


def test_evaluate_forwards_cfg_meta_to_config_gate():
    level = "custom_test_scaffold"
    model = _model_with_custom_claim_level(level)
    sig = model.simulate(_sim())
    obj = jtfne.objective().gate("claim_check", metric="claim_level", threshold=level)
    rep = model.evaluate(sig, obj)
    assert rep["all_gates_pass"] is True
    assert rep["gates"][0]["value"] == level


def test_tune_scalar_batched_forwards_cfg_meta_to_config_gate():
    level = "custom_test_scaffold"
    model = _model_with_custom_claim_level(level)
    obj = (
        jtfne.objective()
        .loss("rate", metric="spike_rate_hz_mean", target=10.0)
        .gate("claim_check", metric="claim_level", threshold=level)
    )
    res = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=3,
        seed=5,
        simulation=_sim(),
        parameter="drive_gain",
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert all(h["all_gates_pass"] is True for h in res.summary["candidate_history"])
    assert res.summary["acceptance_decision"] == "ACCEPT_CANDIDATE"


def test_tune_multiparam_batched_forwards_cfg_meta_to_config_gate():
    level = "custom_test_scaffold"
    model = _model_with_custom_claim_level(level)
    obj = (
        jtfne.objective()
        .loss("rate", metric="spike_rate_hz_mean", target=10.0)
        .gate("claim_check", metric="claim_level", threshold=level)
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 1.8), "source_scale": (0.5, 2.0)},
        generations=1,
        population_size=2,
        seed=5,
        simulation=_sim(),
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert all(e["accepted"] is True for e in res.summary["candidate_evaluations"])
    assert res.summary["acceptance_decision"] == "ACCEPT_CANDIDATE"


# ---------------------------------------------------------------------------
# Gate-failing candidates with finite loss are never accepted
# ---------------------------------------------------------------------------
def test_scalar_tune_rejects_gate_failing_candidate_with_finite_loss(monkeypatch):
    model = _izh_model(12)
    monkeypatch.setattr(
        Model,
        "evaluate",
        lambda self, signals, objective, **kwargs: {
            "evaluation_status": "stub",
            "total_loss": 0.25,
            "all_gates_pass": False,
        },
    )
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    res = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=3,
        seed=3,
        simulation=_sim(),
        parameter="drive_gain",
    )
    assert res.summary["acceptance_decision"] == "REVISE"
    assert res.best_score == float("inf")
    assert res.summary["same_model_unchanged"] is True
    assert all(h["accepted_as_best"] is False for h in res.summary["candidate_history"])
    assert all("failed_objective_gates" in h["rejection_reasons"] for h in res.summary["candidate_history"])


def test_multiparam_serial_tune_rejects_gate_failing_candidate_with_finite_loss(monkeypatch):
    model = _izh_model(12)
    monkeypatch.setattr(
        Model,
        "evaluate",
        lambda self, signals, objective, **kwargs: {
            "evaluation_status": "stub",
            "total_loss": 0.25,
            "all_gates_pass": False,
        },
    )
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 1.8), "source_scale": (0.5, 2.0)},
        generations=1,
        population_size=2,
        seed=3,
        simulation=_sim(),
    )
    assert res.summary["acceptance_decision"] == "REVISE"
    assert res.best_score == float("inf")
    assert res.best_parameters == {}
    assert res.summary["same_model_unchanged"] is True
    assert all(s is None or not math.isfinite(s) for s in res.summary["all_scores"])
    assert all(e["accepted"] is False for e in res.summary["candidate_evaluations"])


def test_multiparam_batched_tune_rejects_gate_failing_candidate_with_finite_loss():
    model = _izh_model(12)
    obj = (
        jtfne.objective()
        .loss("rate", metric="spike_rate_hz_mean", target=10.0)
        .gate("impossible_gate", metric="spike_rate_hz_mean", threshold=-1.0, criterion="below")
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 1.8), "source_scale": (0.5, 2.0)},
        generations=1,
        population_size=2,
        seed=3,
        simulation=_sim(),
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert res.summary["acceptance_decision"] == "REVISE"
    assert res.best_score == float("inf")
    assert res.best_parameters == {}
    assert res.summary["same_model_unchanged"] is True
    assert all(s is None or not math.isfinite(s) for s in res.summary["all_scores"])
    assert all(e["accepted"] is False for e in res.summary["candidate_evaluations"])


# ---------------------------------------------------------------------------
# AdEx cell_params merges entries per type before Vpeak_mV > EL_mV check
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "entries",
    [
        [({"cell_type": "E"}, {"EL_mV": -40.0}), ({"cell_type": "E"}, {"Vpeak_mV": -45.0})],
        [({"cell_type": "E"}, {"Vpeak_mV": -45.0}), ({"cell_type": "E"}, {"EL_mV": -40.0})],
    ],
)
def test_adex_cell_params_merges_before_vpeak_el_check(entries):
    with pytest.raises(ValueError, match="Vpeak_mV"):
        _refuse_adex_cell_params(_adex_cfg(cell_params=entries))


def test_adex_cell_params_accepts_vpeak_above_overridden_el_below_default_el():
    entries = [({"cell_type": "E"}, {"Vpeak_mV": -70.0}), ({"cell_type": "E"}, {"EL_mV": -80.0})]
    _refuse_adex_cell_params(_adex_cfg(cell_params=entries))


# ---------------------------------------------------------------------------
# Optax fast-paths do not silently drop extra objective terms
# ---------------------------------------------------------------------------
def test_source_scale_optax_fast_path_skips_when_regularizers_or_gates_present():
    pytest.importorskip("optax")
    model = _izh_model(12)
    sim = _sim()
    opt = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

    obj_reg = (
        jtfne.objective()
        .loss("hit", metric="source_proxy_abs_mean", target=1.0)
        .regularizer("reg", metric="spike_rate_hz_mean", target=10.0, weight=0.1)
    )
    res_reg = model.tune(objectives=obj_reg, optimizer=opt, simulation=sim, steps=3)
    assert res_reg.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"

    obj_gate = (
        jtfne.objective()
        .loss("hit", metric="source_proxy_abs_mean", target=1.0)
        .gate("cap", metric="spike_rate_hz_mean", threshold=50.0, criterion="below")
    )
    res_gate = model.tune(objectives=obj_gate, optimizer=opt, simulation=sim, steps=3)
    assert res_gate.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"


def test_soft_rate_optax_fast_path_skips_when_extra_terms_present():
    pytest.importorskip("optax")
    model = _izh_model(12)
    sim = _sim()
    opt = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")

    obj_loss = jtfne.rate_targets(
        groups={"all": list(range(12))}, targets_hz={"all": 15.0}
    ).loss("extra", metric="mean_V_m", target=-60.0)
    res_loss = model.tune(
        objectives=obj_loss, optimizer=opt, simulation=sim, parameter="drive_gain", steps=3
    )
    assert res_loss.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"

    obj_reg = jtfne.rate_targets(
        groups={"all": list(range(12))}, targets_hz={"all": 15.0}
    ).regularizer("reg", metric="mean_V_m", target=-60.0, weight=0.1)
    res_reg = model.tune(
        objectives=obj_reg, optimizer=opt, simulation=sim, parameter="drive_gain", steps=3
    )
    assert res_reg.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"

    obj_gate = jtfne.rate_targets(
        groups={"all": list(range(12))}, targets_hz={"all": 15.0}
    ).gate("cap", metric="spike_rate_hz_mean", threshold=50.0, criterion="below")
    res_gate = model.tune(
        objectives=obj_gate, optimizer=opt, simulation=sim, parameter="drive_gain", steps=3
    )
    assert res_gate.summary["tuning_status"] == "optax_guarded_path_no_loop_v0.0.8"


# ---------------------------------------------------------------------------
# _model_with_matrix_parameter validates bounds and value
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bounds, value",
    [
        ((float("nan"), 1.0), 0.5),
        ((0.0, float("inf")), 0.5),
        ((2.0, 1.0), 1.5),
        ((True, 2.0), 1.0),
        ((0.5, 2.0), float("nan")),
        ((0.5, 2.0), float("inf")),
        ((0.5, 2.0), True),
        ((0.5, 2.0), np.bool_(False)),
    ],
)
def test_model_with_matrix_parameter_rejects_bad_bounds_and_values(bounds, value):
    model = _izh_model(12)
    spec = MatrixParameterSpec(mask="E_to_E", bounds=bounds)
    with pytest.raises(ValueError):
        _model_with_matrix_parameter(model, "w", spec, value)


# ---------------------------------------------------------------------------
# _mask_for_parameter fails closed on missing/empty labels & stays consistent
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mask_type", ["E_to_E", "E_to_I", "I_to_E", "excitatory_to_all"])
@pytest.mark.parametrize("bad_labels", [(), ("E", "PV"), ("E", "", "PV", "E")])
def test_mask_for_parameter_rejects_missing_or_empty_labels(mask_type, bad_labels):
    base = _izh_model(4)
    emitter = dataclasses.replace(base.params["emitter"], labels=bad_labels)
    model = Model(cfg=base.cfg, params={**base.params, "emitter": emitter}, static=dict(base.static))
    with pytest.raises(ValueError, match="label"):
        _mask_for_parameter(model, "w", mask_type)


def test_excitatory_to_all_matches_label_based_masks_even_if_weights_disagree():
    base = _izh_model(4)
    emitter = dataclasses.replace(
        base.params["emitter"],
        labels=("E", "E", "PV", "PV"),
        W=jnp.ones((4, 4), dtype=base.params["emitter"].W.dtype),
    )
    model = Model(cfg=base.cfg, params={**base.params, "emitter": emitter}, static=dict(base.static))
    exc_mask = np.asarray(_mask_for_parameter(model, "w", "excitatory_to_all"), dtype=bool)
    e_cols = np.asarray([True, True, False, False])
    np.testing.assert_array_equal(exc_mask, np.outer(np.ones(4, dtype=bool), e_cols))


# ---------------------------------------------------------------------------
# AdEx harvested positions follow configured dtype
# ---------------------------------------------------------------------------
def test_adex_harvested_positions_use_configured_dtype():
    import jax

    cfg = _adex_cfg(dtype="float32")
    rows = [
        {"neuron_id": 0, "area": "V1", "layer": "L4", "cell_type": "E"},
        {"neuron_id": 1, "area": "V1", "layer": "L4", "cell_type": "E"},
        {"neuron_id": 2, "area": "V1", "layer": "L4", "cell_type": "PV"},
        {"neuron_id": 3, "area": "V1", "layer": "L4", "cell_type": "PV"},
    ]
    positions = np.zeros((4, 3), dtype=np.float64)
    with jax.enable_x64():
        model = construct_adex_model(cfg, neuron_rows=rows, positions=positions)
    assert model.params["positions"].dtype == jnp.float32


# ---------------------------------------------------------------------------
# reevaluate_winner prefers total_score and flags non-finite seeds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("multiparam", [False, True])
def test_reevaluate_winner_prefers_total_score_over_total_loss(multiparam, monkeypatch):
    model = _izh_model(12)
    calls = {"n": 0}

    def fake_eval(self, signals, objective, **kwargs):
        calls["n"] += 1
        # First pass (optimization) returns 1.0; reeval returns total_score=2.5 vs total_loss=99.0.
        if calls["n"] <= (2 if multiparam else 2):
            return {"evaluation_status": "stub", "total_loss": 1.0, "all_gates_pass": True}
        return {
            "evaluation_status": "stub",
            "total_score": 2.5,
            "total_loss": 99.0,
            "all_gates_pass": True,
        }

    monkeypatch.setattr(Model, "evaluate", fake_eval)
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    kwargs = (
        dict(
            parameters={"drive_gain": (0.6, 1.8)},
            generations=1,
            population_size=2,
        )
        if multiparam
        else dict(parameter="drive_gain", steps=2)
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        seed=7,
        simulation=_sim(),
        reevaluate_winner=True,
        reevaluate_seeds=2,
        **kwargs,
    )
    assert res.summary["reevaluated_best_score"] == 2.5
    assert res.summary["reevaluation_failed_count"] == 0
    assert res.summary["selection_optimism_gap"] == 1.5


@pytest.mark.parametrize("multiparam", [False, True])
def test_reevaluate_winner_reports_non_finite_seed_failure(multiparam, monkeypatch):
    model = _izh_model(12)
    calls = {"n": 0}

    def fake_eval(self, signals, objective, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            return {"evaluation_status": "stub", "total_loss": 1.0, "all_gates_pass": True}
        if calls["n"] == 3:
            return {"evaluation_status": "stub", "total_loss": float("inf"), "all_gates_pass": False}
        return {"evaluation_status": "stub", "total_loss": 1.0, "all_gates_pass": True}

    monkeypatch.setattr(Model, "evaluate", fake_eval)
    obj = jtfne.objective().loss("rate", metric="spike_rate_hz_mean", target=10.0)
    kwargs = (
        dict(
            parameters={"drive_gain": (0.6, 1.8)},
            generations=1,
            population_size=2,
        )
        if multiparam
        else dict(parameter="drive_gain", steps=2)
    )
    res = model.tune(
        obj,
        optimizer="AGSDR",
        seed=7,
        simulation=_sim(),
        reevaluate_winner=True,
        reevaluate_seeds=2,
        **kwargs,
    )
    assert res.summary["reevaluation_failed_count"] == 1
    assert res.summary["reevaluated_best_score"] is None
    assert res.summary["selection_optimism_gap"] is None


# ---------------------------------------------------------------------------
# Safe LOW guards
# ---------------------------------------------------------------------------
def test_validate_parameter_specs_refuses_missing_or_none_edge_list():
    base = _izh_model(8)
    sim = jtfne.Simulation(
        duration_ms=5.0,
        dt_ms=0.2,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    spec = EdgeParameterSpec(edge_indices=(0,), bounds=(0.1, 2.0))
    no_el = Model(
        cfg=base.cfg,
        params={k: v for k, v in base.params.items() if k != "edge_list"},
        static=dict(base.static),
    )
    none_el = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": None},
        static=dict(base.static),
    )
    with pytest.raises(ValueError, match="EdgeList"):
        _validate_parameter_specs(no_el, {"e": spec}, sim)
    with pytest.raises(ValueError, match="EdgeList"):
        _validate_parameter_specs(none_el, {"e": spec}, sim)


def test_adex_negative_poisson_drive_delay_message():
    model = jtfne.construct(_adex_cfg())
    drive = {
        "n_sources": 4,
        "rate_hz": 10.0,
        "weight_nS": 1.0,
        "mechanism": "AMPA",
        "target_cell_types": ["E"],
        "delay_ms": -0.2,
        "seed": 1,
    }
    with pytest.raises(ValueError) as info:
        model.simulate(_sim(duration_ms=5.0, dt_ms=0.1, seed=0).__class__(
            duration_ms=5.0, dt_ms=0.1, seed=0, poisson_drive=drive
        ))
    msg = str(info.value)
    assert "negative" in msg
    assert "rounds to 0 steps" not in msg


def test_homeostatic_ei_refuses_mechanisms_and_tensor_triple_drive():
    cfg_mech = _hei_cfg().mechanisms(
        name="AMPA", kind="receptor", params={"reversal_mV": 0.0, "tau_ms": 5.0}
    )
    with pytest.raises(ValueError, match="not realized"):
        jtfne.construct(cfg_mech)

    cfg_drive = _hei_cfg().update_metadata(
        tensor_triple_drive=[{"area": "V1", "layer": "L4", "cell_type": "E", "drive": 1.0}]
    )
    with pytest.raises(ValueError, match="not realized"):
        jtfne.construct(cfg_drive)


@pytest.mark.parametrize(
    "key, bad",
    [
        ("homeostatic_ei_x_min", float("nan")),
        ("homeostatic_ei_x_max", float("inf")),
        ("homeostatic_ei_x_min", True),
        ("homeostatic_ei_x_max", False),
    ],
)
def test_homeostatic_ei_refuses_non_finite_or_bool_x_bounds(key, bad):
    base = _hei_cfg(bound_mode="stable")
    cfg = dataclasses.replace(base, emitters=[{**base.emitters[0], key: bad}])
    with pytest.raises(ValueError):
        jtfne.construct(cfg)


@pytest.mark.parametrize("family", ["izhikevich", "hh"])
def test_intra_step_rounds_refusal_is_adex_only(family):
    cfg = jtfne.configuration().network(n=4, cell_types={"E": 0.5, "PV": 0.5})
    if family == "izhikevich":
        cfg = cfg.emitter(family="izhikevich", preset="cortical_eig").field().probe(name="p")
    else:
        cfg = cfg.emitter(family="hh").mechanisms(
            name="AMPA", kind="receptor", params={"reversal_mV": 0.0, "tau_ms": 5.0}
        )
    cfg = cfg.connections(
        name="c",
        source={"cell_type": "E"},
        target={"cell_type": "E"},
        probability=0.5,
        weight=0.1,
        intra_step_rounds=2,
    )
    with pytest.raises(ValueError) as info:
        jtfne.construct(cfg)
    msg = str(info.value)
    assert "adex route only (emitter family 'adex')" in msg
    assert "'hh'" not in msg


# --- conn_intervene_guards ---
# Guard tests for connectivity compilation and intervention verification.
from jaxfne.connectivity import (
    ConnectionCompileResult,
    _candidate_pairs_localized,
    compile_connection_rules,
    compile_connection_rules_jax,
)
from jaxfne.intervene import (
    Intervention,
    _observe,
    _verdict,
    intervention_from_manifest,
    network_spec_digest,
)


# --- compile_connection_rules_jax (padding, empties, validation) ---
def test_compile_connection_rules_jax_pads_when_total_lt_max_edges():
    pre = jnp.array([0, 1], dtype=jnp.int32)
    post = jnp.array([2, 3], dtype=jnp.int32)
    key = jax.random.PRNGKey(0)
    max_edges = 10

    ep, eq, ew = compile_connection_rules_jax(pre, post, 1.0, key, max_edges, weight_val=2.5)
    assert ep.shape == (max_edges,)
    assert eq.shape == (max_edges,)
    assert ew.shape == (max_edges,)
    valid = ep != -1
    assert int(jnp.sum(valid)) == 4
    assert int(jnp.sum(eq != -1)) == 4
    assert int(jnp.sum(ew == 2.5)) == 4
    assert bool(jnp.all(eq[~valid] == -1))
    assert bool(jnp.all(ew[~valid] == 0.0))


def test_compile_connection_rules_jax_handles_empty_and_zero_max_edges():
    key = jax.random.PRNGKey(1)
    empty = jnp.array([], dtype=jnp.int32)
    nonempty = jnp.array([0, 1], dtype=jnp.int32)

    ep, eq, ew = compile_connection_rules_jax(empty, nonempty, 0.5, key, 4, weight_val=1.0)
    assert ep.shape == (4,)
    assert eq.shape == (4,)
    assert ew.shape == (4,)
    assert bool(jnp.all(ep == -1))
    assert bool(jnp.all(eq == -1))
    assert bool(jnp.all(ew == 0.0))

    ep0, eq0, ew0 = compile_connection_rules_jax(nonempty, nonempty, 0.5, key, 0, weight_val=1.0)
    assert ep0.shape == (0,)
    assert eq0.shape == (0,)
    assert ew0.shape == (0,)


@pytest.mark.parametrize("bad_prob", [-0.1, 1.1, float("nan"), float("inf"), float("-inf"), True, np.bool_(False)])
def test_compile_connection_rules_jax_rejects_bad_probability(bad_prob):
    pre = jnp.array([0, 1], dtype=jnp.int32)
    post = jnp.array([2, 3], dtype=jnp.int32)
    with pytest.raises(ValueError, match="probability"):
        compile_connection_rules_jax(pre, post, bad_prob, jax.random.PRNGKey(0), 4)


@pytest.mark.parametrize("bad_max_edges", [-1, True, False, np.bool_(True), 2.5, "4"])
def test_compile_connection_rules_jax_rejects_bad_max_edges(bad_max_edges):
    pre = jnp.array([0, 1], dtype=jnp.int32)
    post = jnp.array([2, 3], dtype=jnp.int32)
    with pytest.raises(ValueError, match="max_edges"):
        compile_connection_rules_jax(pre, post, 0.5, jax.random.PRNGKey(0), bad_max_edges)


# --- spatial_sigma validation ---
def _simple_neurons():
    return [
        {"neuron_id": 0, "x": 0.0, "y": 0.0, "z": 0.0},
        {"neuron_id": 1, "x": 0.1, "y": 0.0, "z": 0.0},
    ]


@pytest.mark.parametrize(
    "bad_sigma",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "0.1"],
)
def test_compile_connection_rules_rejects_bad_spatial_sigma(bad_sigma):
    neurons = _simple_neurons()
    rules = [
        {
            "name": "loc",
            "source": {},
            "target": {},
            "max_in_degree": 1,
            "spatial_sigma": bad_sigma,
            "weight": 1.0,
            "mechanism": "ampa",
        }
    ]
    mechs = [{"name": "ampa", "tau_ms": 2.0}]
    with pytest.raises(ValueError, match="spatial_sigma"):
        compile_connection_rules(neurons, rules, mechs, seed=0)


@pytest.mark.parametrize(
    "bad_sigma",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "0.1"],
)
def test_candidate_pairs_localized_rejects_bad_spatial_sigma(bad_sigma):
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([0.1, 0.0, 0.0]),
    }
    with pytest.raises(ValueError, match="spatial_sigma"):
        _candidate_pairs_localized(
            [0],
            [1],
            positions,
            max_in_degree=1,
            spatial_sigma=bad_sigma,
            allow_self=True,
            key=jax.random.PRNGKey(0),
        )


# --- localized sampling underflow ---
def test_candidate_pairs_localized_handles_gaussian_underflow():
    positions = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([1.0, 0.0, 0.0]),  # far enough for exp(-d^2/(2*sigma^2)) to underflow to 0.0
        2: np.array([0.0, 0.0, 0.0]),
    }
    pairs = _candidate_pairs_localized(
        [0, 1],
        [2],
        positions,
        max_in_degree=2,
        spatial_sigma=0.01,
        spatial_radius=2.0,
        allow_self=True,
        key=jax.random.PRNGKey(0),
    )
    # Only candidate 0 has non-zero probability mass; must not crash.
    assert pairs == [(0, 2)]


# --- ConnectionCompileResult.to_edge_list dt_ms validation ---
@pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, np.bool_(True), "0.5"])
def test_to_edge_list_rejects_bad_dt_ms_even_when_empty_or_spread_only(bad_dt):
    empty_res = ConnectionCompileResult(
        edge_pre=np.zeros((0,), dtype=np.int32),
        edge_post=np.zeros((0,), dtype=np.int32),
        edge_weight=np.zeros((0,), dtype=np.float32),
        edge_mechanism=np.zeros((0,), dtype=np.int32),
        edge_rule_id=np.zeros((0,), dtype=np.int32),
        mechanism_table=[{"name": "ampa", "tau_ms": 2.0}],
        connection_table=[],
        edge_delay_ms=jnp.zeros((0,), dtype=jnp.float32),
    )
    with pytest.raises(ValueError, match="dt_ms"):
        empty_res.to_edge_list(dt_ms=bad_dt)

    spread_res = ConnectionCompileResult(
        edge_pre=jnp.array([0], dtype=jnp.int32),
        edge_post=jnp.array([1], dtype=jnp.int32),
        edge_weight=jnp.array([1.0], dtype=jnp.float32),
        edge_mechanism=jnp.array([0], dtype=jnp.int32),
        edge_rule_id=jnp.array([0], dtype=jnp.int32),
        mechanism_table=[{"name": "ampa", "tau_ms": 2.0}],
        connection_table=[{"name": "r", "delay_std_ms": 0.5}],
        edge_delay_ms=jnp.array([1.0], dtype=jnp.float32),
    )
    with pytest.raises(ValueError, match="dt_ms"):
        spread_res.to_edge_list(dt_ms=bad_dt)


# --- intervention manifest digest and observation/verdict checks ---
def _sample_iv(subset: str = "all", expect: str = "different", mask=None, tolerance=None):
    return Intervention(
        name="iv-guard",
        network={
            "builder": "suite2_net1",
            "build": {"seed": 1, "n": 4},
            "run": {"duration_ms": 2.0, "dt_ms": 0.5, "seed": 2},
            "hdp_params": {},
        },
        control={
            "mechanism": "plasticity",
            "mode": "clamp" if mask is not None else "disable",
            "mask": mask,
            "value": 0.5 if mask is not None else None,
        },
        observation={
            "signal": "w_final",
            "subset": subset,
            "expect": expect,
            "tolerance": tolerance,
        },
    )


def test_intervention_from_manifest_verifies_spec_digest():
    iv = _sample_iv()
    m = iv.to_manifest()
    assert intervention_from_manifest(m) == iv
    assert m["network"]["spec_digest"] == network_spec_digest(iv)

    tampered = iv.to_manifest()
    tampered["network"]["spec_digest"] = "0" * 64
    with pytest.raises(ValueError, match="spec_digest"):
        intervention_from_manifest(tampered)

    no_digest = iv.to_manifest()
    del no_digest["network"]["spec_digest"]
    assert intervention_from_manifest(no_digest) == iv


def test_observe_rejects_empty_subset():
    class _DummyModel:
        def last_hdp_diagnostics(self):
            return {"w_final": np.array([1.0, 2.0])}

    iv = _sample_iv(subset="clamped", mask=[1.0, 1.0])
    with pytest.raises(ValueError, match="empty"):
        _observe(iv, None, _DummyModel())


@pytest.mark.parametrize("expect,tol", [("different", None), ("equal", None), ("within", 0.5), ("exceeds", 0.5)])
def test_verdict_rejects_nonfinite_values(expect, tol):
    iv = _sample_iv(expect=expect, tolerance=tol)
    with pytest.raises(ValueError, match="finite"):
        _verdict(iv, {"values": [float("nan")]}, {"values": [float("nan")]})
    with pytest.raises(ValueError, match="finite"):
        _verdict(iv, {"values": [float("inf")]}, {"values": [0.0]})


def test_verdict_rejects_empty_values():
    iv = _sample_iv(expect="different")
    with pytest.raises(ValueError, match="empty"):
        _verdict(iv, {"values": []}, {"values": []})
