"""Regression tests for compact tau_storage, delay_storage, and receptor_index_storage validation."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import _construct_core, _model_tune, _param_handles
from jaxfne._edge_class_storage import (
    delay_steps_are_uniform_zero,
    tau_ms_matches_declared_mechanism_table,
)
from jaxfne._model import EdgeParameterSpec, Model
from jaxfne.emitters import EdgeList, resolve_edge_tau_ms
from jaxfne.protocol_e_integration import e2_execution
from jaxfne.util import validate_model
from jaxfne.vis.column_viewer import collect_column_viewer_data


def _small_edge_model() -> Model:
    cfg = (
        jtfne.Configuration()
        .runtime(seed=0, dtype="float32", duration_ms=2.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="V1", layers=["L4"], n=8)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _with_edges(model: Model, edges: EdgeList) -> Model:
    return Model(
        cfg=model.cfg,
        params={**model.params, "edge_list": edges},
        static=dict(model.static),
    )


def _make_per_edge(n: int = 2) -> EdgeList:
    return EdgeList(
        pre=jnp.arange(n, dtype=jnp.int32),
        post=jnp.arange(n, dtype=jnp.int32),
        weight=jnp.full((n,), 0.1, dtype=jnp.float32),
        receptor_index=jnp.asarray([i % 2 for i in range(n)], dtype=jnp.int32),
        tau_ms=jnp.asarray([2.0 if i % 2 == 0 else 5.0 for i in range(n)], dtype=jnp.float32),
        delay_steps=jnp.zeros((n,), dtype=jnp.int32),
        tau_storage="per_edge",
        delay_storage="per_edge",
        receptor_index_storage="per_edge_int32",
    )


def test_resolve_edge_tau_ms_rejects_unknown_tau_storage():
    edges = replace(_make_per_edge(2), tau_storage="bogus_mode")
    with pytest.raises(ValueError, match="tau_storage"):
        resolve_edge_tau_ms(edges, jnp.float32)


@pytest.mark.parametrize(
    ("field", "value", "extra_updates"),
    [
        ("tau_storage", "bogus_tau", {"tau_ms": []}),
        ("delay_storage", "bogus_delay", {"delay_steps": []}),
        ("receptor_index_storage", "bogus_ri", {}),
    ],
)
def test_edge_list_from_dict_rejects_unknown_storage_modes(field, value, extra_updates):
    payload = _make_per_edge(2).to_dict()
    payload[field] = value
    payload.update(extra_updates)
    with pytest.raises(ValueError, match=field):
        EdgeList.from_dict(payload)


@pytest.mark.parametrize("bad_table", [None, []])
def test_edge_list_from_dict_rejects_from_mechanism_table_missing_or_empty(bad_table):
    payload = _make_per_edge(2).to_dict()
    payload["tau_storage"] = "from_mechanism_table"
    payload["tau_ms"] = []
    payload["mechanism_tau_table"] = bad_table
    with pytest.raises(ValueError, match="mechanism_tau_table"):
        EdgeList.from_dict(payload)


def test_edge_list_from_dict_allows_empty_edge_list_without_mechanism_tau_table():
    payload = _make_per_edge(0).to_dict()
    payload["tau_storage"] = "from_mechanism_table"
    payload["tau_ms"] = []
    payload["mechanism_tau_table"] = None
    restored = EdgeList.from_dict(payload)
    assert restored.n_edges == 0
    assert restored.tau_storage == "from_mechanism_table"


def test_tau_ms_matches_declared_mechanism_table_checks_actual_table():
    edges = EdgeList(
        pre=jnp.asarray([0, 1], dtype=jnp.int32),
        post=jnp.asarray([1, 0], dtype=jnp.int32),
        weight=jnp.asarray([0.1, -0.1], dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="from_mechanism_table",
        delay_storage="uniform_zero",
        mechanism_tau_table=jnp.asarray([2.0, 5.0], dtype=jnp.float32),
    )
    assert tau_ms_matches_declared_mechanism_table(edges, np.asarray([2.0, 5.0], dtype=np.float64))
    assert not tau_ms_matches_declared_mechanism_table(
        edges, np.asarray([7.0, 9.0], dtype=np.float64)
    )
    assert not tau_ms_matches_declared_mechanism_table(
        edges, np.asarray([2.0, 5.0, 8.0], dtype=np.float64)
    )
    missing_tbl = replace(edges, mechanism_tau_table=None)
    assert not tau_ms_matches_declared_mechanism_table(
        missing_tbl, np.asarray([2.0, 5.0], dtype=np.float64)
    )
    empty_tbl = replace(edges, mechanism_tau_table=jnp.zeros((0,), dtype=jnp.float32))
    assert not tau_ms_matches_declared_mechanism_table(
        empty_tbl, np.asarray([2.0, 5.0], dtype=np.float64)
    )
    oob_ri = replace(
        edges,
        receptor_index=jnp.asarray([0, 2], dtype=jnp.int32),
        mechanism_tau_table=jnp.asarray([2.0, 5.0], dtype=jnp.float32),
    )
    assert not tau_ms_matches_declared_mechanism_table(
        oob_ri, np.asarray([2.0, 5.0], dtype=np.float64)
    )


def test_delay_steps_are_uniform_zero_checks_uniform_delay_steps():
    edges = replace(_make_per_edge(2), delay_storage="uniform_zero", delay_steps=jnp.zeros((0,), dtype=jnp.int32))
    assert delay_steps_are_uniform_zero(replace(edges, uniform_delay_steps=0))
    assert not delay_steps_are_uniform_zero(replace(edges, uniform_delay_steps=2))


def test_validate_model_flags_unknown_storage_and_empty_mechanism_tau_table():
    base = _small_edge_model()
    edges = base.params["edge_list"]
    assert edges.n_edges > 0

    w_tau = validate_model(_with_edges(base, replace(edges, tau_storage="bogus_tau")))
    assert any("tau_storage" in w for w in w_tau)

    w_delay = validate_model(_with_edges(base, replace(edges, delay_storage="bogus_delay")))
    assert any("delay_storage" in w for w in w_delay)

    w_empty = validate_model(
        _with_edges(
            base,
            replace(
                edges,
                tau_storage="from_mechanism_table",
                tau_ms=jnp.zeros((0,), dtype=edges.weight.dtype),
                mechanism_tau_table=jnp.zeros((0,), dtype=edges.weight.dtype),
            ),
        )
    )
    assert any("mechanism_tau_table" in w and "empty" in w for w in w_empty)

    empty_edges = _make_per_edge(0)
    w_zero = validate_model(
        _with_edges(
            base,
            replace(
                empty_edges,
                tau_storage="from_mechanism_table",
                mechanism_tau_table=jnp.zeros((0,), dtype=jnp.float32),
            ),
        )
    )
    assert not any("mechanism_tau_table" in w for w in w_zero)


def test_receptor_index_reads_route_through_resolve_receptor_index(monkeypatch):
    # 1. _construct_core._reject_duplicate_explicit_edges
    edges_dup = EdgeList(
        pre=jnp.asarray([0, 0], dtype=jnp.int32),
        post=jnp.asarray([1, 1], dtype=jnp.int32),
        weight=jnp.asarray([0.1, 0.1], dtype=jnp.float32),
        receptor_index=jnp.asarray([0, 1], dtype=jnp.int32),
        tau_ms=jnp.asarray([2.0, 5.0], dtype=jnp.float32),
        delay_steps=jnp.asarray([0, 0], dtype=jnp.int32),
    )
    _construct_core._reject_duplicate_explicit_edges(edges_dup)
    monkeypatch.setattr(
        "jaxfne.emitters.resolve_receptor_index",
        lambda e: jnp.zeros((e.n_edges,), dtype=jnp.int32),
    )
    if hasattr(_construct_core, "resolve_receptor_index"):
        monkeypatch.setattr(
            _construct_core,
            "resolve_receptor_index",
            lambda e: jnp.zeros((e.n_edges,), dtype=jnp.int32),
        )
    with pytest.raises(ValueError, match="duplicate"):
        _construct_core._reject_duplicate_explicit_edges(edges_dup)

    # 2. _model_tune._edge_parameter_mask
    base = _small_edge_model()
    edges = base.params["edge_list"]
    sentinel_ri = jnp.full((edges.n_edges,), 9, dtype=jnp.int32)
    monkeypatch.setattr("jaxfne.emitters.resolve_receptor_index", lambda e: sentinel_ri)
    if hasattr(_model_tune, "resolve_receptor_index"):
        monkeypatch.setattr(_model_tune, "resolve_receptor_index", lambda e: sentinel_ri)
    spec = EdgeParameterSpec(receptor_indices=(9,))
    mask = _model_tune._edge_parameter_mask(base, "r9", spec)
    assert bool(np.all(mask))

    # 3. _param_handles._edge_store (placeholder dense W triggers edge_list branch)
    em = base.params["emitter"]
    base_sparse = Model(
        cfg=base.cfg,
        params={**base.params, "emitter": replace(em, W=jnp.zeros((0, 0), dtype=em.W.dtype))},
        static=dict(base.static),
    )
    store = _param_handles._edge_store(base_sparse)
    assert store["kind"] == "edge_list"
    assert np.array_equal(store["receptor"], np.full((edges.n_edges,), 9, dtype=np.int64))

    # 4. vis.column_viewer.collect_column_viewer_data
    viewer = collect_column_viewer_data(base)
    assert np.array_equal(viewer["receptor_index"], np.full((edges.n_edges,), 9, dtype=int))

    # 5. protocol_e_integration.e2_execution.hierarchy_fingerprint
    monkeypatch.setattr(
        "jaxfne.emitters.resolve_receptor_index",
        lambda e: jnp.asarray(e.receptor_index, dtype=jnp.int32),
    )
    if hasattr(e2_execution, "resolve_receptor_index"):
        monkeypatch.setattr(
            e2_execution,
            "resolve_receptor_index",
            lambda e: jnp.asarray(e.receptor_index, dtype=jnp.int32),
        )
    fp_orig = e2_execution.hierarchy_fingerprint(base)
    monkeypatch.setattr("jaxfne.emitters.resolve_receptor_index", lambda e: sentinel_ri)
    if hasattr(e2_execution, "resolve_receptor_index"):
        monkeypatch.setattr(e2_execution, "resolve_receptor_index", lambda e: sentinel_ri)
    fp_sentinel = e2_execution.hierarchy_fingerprint(base)
    assert fp_sentinel["edge_topology_digest"] != fp_orig["edge_topology_digest"]
