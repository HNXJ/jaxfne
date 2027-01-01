"""Regression and guard tests for jaxfne._construct_population."""

from __future__ import annotations

import typing

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._construct_population import (
    _apply_cell_params,
    _apply_connectivity,
    _area_layer_cell_type_map,
    _area_layer_count_frac,
    _make_sparse_within_area_edges,
    _neuron_population_from_config,
    _refuse_unmatched_baseline_drive,
)
from jaxfne.emitters import EdgeList, IzhikevichParams, izhikevich_params_from_labels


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
