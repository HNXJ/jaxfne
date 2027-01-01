"""Red-first falsifiable guards for Configuration and _config helpers."""

from __future__ import annotations

import numpy as np
import pytest

from jaxfne._config import (
    Configuration,
    _check_cell_type_fractions,
    _circuit_json_safe,
    _counts_from_fractions,
)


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
        Configuration().probe(n_contacts=2, **{key: bad_depths})


def test_probe_contact_depths_accepts_valid_linspace():
    cfg = Configuration().probe(n_contacts=3, contact_depths=[0.0, 0.5, 1.0])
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
        Configuration().uniform3d(**{field: bad})


def test_uniform3d_accepts_valid_numpy_real_scalars():
    cfg = Configuration().uniform3d(radius_mm=np.float32(0.5), height_mm=np.int64(2))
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
        Configuration().connections(name="c", source={}, target={}, probability=bad_p)


@pytest.mark.parametrize("bad_w", [True, False, np.bool_(True), "1.0", float("nan"), float("inf"), 10**400])
def test_connections_rejects_invalid_weight(bad_w):
    with pytest.raises(ValueError, match="weight"):
        Configuration().connections(name="c", source={}, target={}, weight=bad_w)


@pytest.mark.parametrize("bad_d", [True, False, np.bool_(True), "1.0", float("nan"), float("inf"), -0.1, 10**400])
def test_connections_rejects_invalid_delay_ms(bad_d):
    with pytest.raises(ValueError, match="delay_ms"):
        Configuration().connections(name="c", source={}, target={}, delay_ms=bad_d)


@pytest.mark.parametrize("key", ["weight_std", "delay_std_ms"])
@pytest.mark.parametrize("bad_std", [True, False, np.bool_(True), "0.1", float("nan"), float("inf"), -0.1, 10**400])
def test_connections_rejects_invalid_stds(key, bad_std):
    extra = {"delay_ms": 1.0} if key == "delay_std_ms" else {"weight": 1.0}
    with pytest.raises(ValueError, match=key):
        Configuration().connections(name="c", source={}, target={}, **{key: bad_std}, **extra)


@pytest.mark.parametrize("bad_k", [True, False, np.bool_(True), 1.5, 0, -2, "3"])
def test_connections_rejects_invalid_max_in_degree(bad_k):
    with pytest.raises(ValueError, match="max_in_degree"):
        Configuration().connections(name="c", source={}, target={}, max_in_degree=bad_k)


@pytest.mark.parametrize("bad_s", [True, False, np.bool_(True), "0.1", 0.0, -0.1, float("nan"), float("inf"), 10**400])
def test_connections_rejects_invalid_spatial_sigma(bad_s):
    with pytest.raises(ValueError, match="spatial_sigma"):
        Configuration().connections(name="c", source={}, target={}, max_in_degree=2, spatial_sigma=bad_s)


@pytest.mark.parametrize("bad_r", [True, False, np.bool_(True), "0.1", 0.0, -0.1, float("nan"), float("inf"), 10**400])
def test_connections_rejects_invalid_spatial_radius(bad_r):
    with pytest.raises(ValueError, match="spatial_radius"):
        Configuration().connections(
            name="c", source={}, target={}, max_in_degree=2, spatial_sigma=0.1, spatial_radius=bad_r
        )


def test_connections_accepts_valid_numpy_scalars():
    cfg = Configuration().connections(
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
        Configuration().inter_column_connectivity(**{key: bad_p})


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
        Configuration().inter_column_connectivity(**{key: bad_range})


@pytest.mark.parametrize("bad_seed", [True, False, np.bool_(True), 1.5, "7"])
def test_inter_column_connectivity_rejects_invalid_seed(bad_seed):
    with pytest.raises(ValueError, match="edge_seed|seed"):
        Configuration().inter_column_connectivity(seed=bad_seed)


def test_inter_column_connectivity_accepts_equal_finite_bounds_and_int_seed():
    cfg = Configuration().inter_column_connectivity(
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
        Configuration().geometry(layer_thickness={"L1": bad_t})


def test_geometry_rejects_colliding_str_keys():
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration().geometry(layer_thickness={1: 0.5, "1": 0.5})


def test_geometry_validates_and_copies_layer_cell_types():
    with pytest.raises(ValueError):
        Configuration().geometry(layer_cell_types={"L1": {"E": True}})
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration().geometry(layer_cell_types={1: {"E": 1.0}, "1": {"E": 1.0}})
    src = {"L1": {"E": 0.8, "PV": 0.2}}
    cfg = Configuration().geometry(layer_cell_types=src)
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
        Configuration().layer_fractions(layer_fractions={"L1": bad_span})


def test_layer_fractions_rejects_empty_and_colliding_keys():
    with pytest.raises(ValueError):
        Configuration().layer_fractions(layer_fractions={})
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration().layer_fractions(layer_fractions={1: (0.0, 0.5), "1": (0.5, 1.0)})


def test_layer_fractions_validates_and_deep_copies_layer_cell_types():
    with pytest.raises(ValueError):
        Configuration().layer_fractions(layer_cell_types={"L1": {"E": False}})
    src = {"L1": {"E": 0.7, "PV": 0.3}}
    cfg = Configuration().layer_fractions(layer_cell_types=src)
    src["L1"]["E"] = 0.1
    assert cfg.metadata["layer_cell_types"]["L1"]["E"] == pytest.approx(0.7)


@pytest.mark.parametrize("bad_f", [True, False, np.bool_(True), "1.0", -0.1, float("nan"), 10**400])
def test_area_layer_cell_types_rejects_bad_fractions(bad_f):
    with pytest.raises(ValueError):
        Configuration().area_layer_cell_types("V1", {"L1": {"E": bad_f}})


def test_area_layer_cell_types_rejects_colliding_layer_keys():
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration().area_layer_cell_types("V1", {1: {"E": 1.0}, "1": {"E": 1.0}})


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
        Configuration().column("V1", ["L4"], bad_n)
    with pytest.raises(ValueError):
        Configuration().population(bad_n, {"L4": 1.0})


def test_column_and_population_reject_bare_str_layers():
    with pytest.raises(ValueError, match="layers"):
        Configuration().column("V1", "L4", 4)
    with pytest.raises(ValueError, match="layers"):
        Configuration().population(4, {"L": 0.5, "4": 0.5}, layers="L4")


@pytest.mark.parametrize("bad_share", [True, False, np.bool_(True), "0.5", 10**400])
def test_population_rejects_bad_neuron_shares(bad_share):
    with pytest.raises(ValueError):
        Configuration().population(4, {"L4": bad_share})


def test_population_rejects_colliding_neuron_keys():
    with pytest.raises(ValueError, match="collid|duplicate"):
        Configuration().population(4, {1: 0.5, "1": 0.5})


@pytest.mark.parametrize(
    "bad_bounds",
    ["01", b"01", (False, True), (np.bool_(False), 1.0), ("0.0", "1.0"), (0.0, 10**400)],
)
def test_trainables_rejects_invalid_bounds(bad_bounds):
    with pytest.raises(ValueError):
        Configuration().trainables(name="t", path="x", bounds=bad_bounds)


@pytest.mark.parametrize("bad_shape", ["12", b"12", (True,), (np.bool_(True),), (1.5,), ("2",)])
def test_objective_outputs_rejects_invalid_shape(bad_shape):
    with pytest.raises(ValueError):
        Configuration().objective_outputs(name="o", shape=bad_shape)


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
        Configuration().set_emitter(family="homeostatic_ei", **kwargs)


@pytest.mark.parametrize("bad_budget", [True, False, np.bool_(True), 0, -5, 1.5, "10"])
def test_optimizer_rejects_invalid_budget(bad_budget):
    with pytest.raises(ValueError, match="budget"):
        Configuration().optimizer(budget=bad_budget)


def test_homeostasis_and_hdp_reset_clears_stale_params():
    cfg = Configuration().homeostasis(relative_baseline=2.0).homeostasis(1.0)
    assert cfg.metadata["enable_homeostasis"] is False
    assert "homeostasis_params" not in cfg.metadata

    cfg2 = Configuration().hdp(relative_baseline=2.0).hdp(1.0)
    assert cfg2.metadata["enable_hdp"] is False
    assert "hdp_params" not in cfg2.metadata


# --- Pinned quirks preserved --------------------------------------------------


def test_set_emitter_defers_rule_name_validation():
    cfg = Configuration().set_emitter(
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
