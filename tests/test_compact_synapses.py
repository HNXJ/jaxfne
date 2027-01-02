"""Tests of compact synapses, merged from 5 files; each part starts with its old file name."""
from __future__ import annotations

import importlib
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import _construct_core, _model_tune, _param_handles
from jaxfne import w2_parameter_expression as w2
from jaxfne._edge_class_storage import (
    audit_edge_list_storage,
    delay_steps_are_uniform_zero,
    tau_ms_matches_declared_mechanism_table,
    weight_matches_presynaptic_sign_magnitude,
    weight_matches_sign_receptor_magnitude,
)
from jaxfne._model import EdgeParameterSpec, MatrixParameterSpec, Model
from jaxfne._model_tune import (
    CANDIDATE_BATCH_STATUS,
    _candidate_state_evidence,
    _model_with_matrix_parameter,
)
from jaxfne.emitters import (
    EdgeList,
    _izhikevich_event_edges_fingerprint,
    resolve_edge_delay_steps,
    resolve_edge_tau_ms,
    resolve_edge_weight,
    sign_only_tau_exc_ms,
    sign_only_tau_inh_ms,
)
from jaxfne.h4_matrix import loop_return_time_ms
from jaxfne.intervene import _realized_weights
from jaxfne.neuronal_tensor import _apply_velocity_delays_izhi
from jaxfne.protocol_e_integration import e2_execution
from jaxfne.protocol_e_integration.e1_execution import build_e1_configuration
from jaxfne.protocol_e_integration.e2_execution import hierarchy_fingerprint
from jaxfne.util import validate_model
from jaxfne.vis.column_viewer import collect_column_viewer_data
from jaxfne.vis.visualize import _edge_info, _panel_connectivity, _panel_parameter_summary

# --- compact_tau_delay_b46 ---
# Regression tests for compact tau_storage and delay_storage fixes.
vis_mod = importlib.import_module("jaxfne.vis.visualize")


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


def _compact_tau_delay_edges(
    edges: EdgeList,
    *,
    tau_storage: str,
    delay_storage: str,
    uniform_delay_steps: int = 0,
    mechanism_tau_table: jnp.ndarray | None = None,
) -> EdgeList:
    n = edges.n_edges
    ri = jnp.asarray([i % 2 for i in range(n)], dtype=jnp.int32)
    tau_ms = jnp.zeros((0,), dtype=edges.weight.dtype) if tau_storage != "per_edge" else edges.tau_ms
    delay_steps = jnp.zeros((0,), dtype=jnp.int32) if delay_storage != "per_edge" else edges.delay_steps
    if tau_storage == "from_mechanism_table" and mechanism_tau_table is None:
        mechanism_tau_table = jnp.asarray([3.5, 7.5], dtype=edges.weight.dtype)
    return replace(
        edges,
        receptor_index=ri,
        receptor_index_storage="per_edge_int32",
        tau_ms=tau_ms,
        tau_storage=tau_storage,
        mechanism_tau_table=mechanism_tau_table,
        delay_steps=delay_steps,
        delay_storage=delay_storage,
        uniform_delay_steps=uniform_delay_steps,
    )


# ---------------------------------------------------------------------------
# 1. jaxfne/vis/visualize.py: _edge_info resolves compact tau_ms / delay_steps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("tau_storage", "delay_storage", "uniform_delay_steps"),
    [
        ("sign_from_receptor", "uniform_zero", 0),
        ("sign_from_receptor", "uniform", 3),
        ("from_mechanism_table", "uniform", 4),
    ],
)
def test_visualize_edge_info_resolves_compact_tau_and_delay(
    tau_storage: str,
    delay_storage: str,
    uniform_delay_steps: int,
):
    base = _small_edge_model()
    edges = _compact_tau_delay_edges(
        base.params["edge_list"],
        tau_storage=tau_storage,
        delay_storage=delay_storage,
        uniform_delay_steps=uniform_delay_steps,
    )
    model = _with_edges(base, edges)
    info = _edge_info(model)
    assert info is not None
    expected_tau = np.asarray(resolve_edge_tau_ms(edges, edges.weight.dtype))
    expected_delay = np.asarray(resolve_edge_delay_steps(edges))
    assert info["tau_ms"].shape == (edges.n_edges,)
    assert info["delay_steps"].shape == (edges.n_edges,)
    np.testing.assert_allclose(info["tau_ms"], expected_tau)
    np.testing.assert_array_equal(info["delay_steps"], expected_delay)


def test_visualize_panels_handle_compact_tau_delay_and_large_edge_subsample(monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = _small_edge_model()
    edges = _compact_tau_delay_edges(
        base.params["edge_list"],
        tau_storage="from_mechanism_table",
        delay_storage="uniform",
        uniform_delay_steps=3,
        mechanism_tau_table=jnp.asarray([2.5, 6.5], dtype=base.params["edge_list"].weight.dtype),
    )
    model = _with_edges(base, edges)
    assert edges.n_edges > 4
    monkeypatch.setattr(vis_mod, "MAX_CONNECTIVITY_EDGES", 4)

    fig_conn = _panel_connectivity(model, None, backend="static")
    fig_sum = _panel_parameter_summary(model, None, backend="static")
    try:
        top_text = "\n".join(t.get_text() for t in fig_sum.axes[0].texts)
        assert "Tau:" in top_text
        assert "max 3" in top_text
        assert "Delays: all zero / not declared" not in top_text
    finally:
        plt.close(fig_conn)
        plt.close(fig_sum)


# ---------------------------------------------------------------------------
# 2. jaxfne/util.py: validate_model handles compact tau_storage / delay_storage
# ---------------------------------------------------------------------------
def test_validate_model_clean_compact_tau_and_delay():
    base = _small_edge_model()
    for tau_storage, delay_storage, udelay in [
        ("sign_from_receptor", "uniform_zero", 0),
        ("from_mechanism_table", "uniform", 2),
        ("from_mechanism_table", "uniform", 0),
    ]:
        edges = _compact_tau_delay_edges(
            base.params["edge_list"],
            tau_storage=tau_storage,
            delay_storage=delay_storage,
            uniform_delay_steps=udelay,
        )
        assert jtfne.validate_model(_with_edges(base, edges)) == []


def test_validate_model_tau_table_missing_and_nonfinite():
    base = _small_edge_model()
    edges_missing = replace(
        _compact_tau_delay_edges(
            base.params["edge_list"],
            tau_storage="from_mechanism_table",
            delay_storage="uniform_zero",
        ),
        mechanism_tau_table=None,
    )
    w_missing = jtfne.validate_model(_with_edges(base, edges_missing))
    assert any("mechanism_tau_table" in w and "missing" in w for w in w_missing)

    edges_nan = _compact_tau_delay_edges(
        base.params["edge_list"],
        tau_storage="from_mechanism_table",
        delay_storage="uniform_zero",
        mechanism_tau_table=jnp.asarray([float("nan"), 5.0], dtype=jnp.float32),
    )
    w_nan = jtfne.validate_model(_with_edges(base, edges_nan))
    assert any("mechanism_tau_table" in w and "non-finite" in w for w in w_nan)


def test_validate_model_skips_sign_from_receptor_tau_and_checks_per_edge():
    base = _small_edge_model()
    edges_sfr = replace(
        _compact_tau_delay_edges(
            base.params["edge_list"],
            tau_storage="sign_from_receptor",
            delay_storage="uniform_zero",
        ),
        tau_ms=jnp.asarray([float("nan")], dtype=jnp.float32),
    )
    assert jtfne.validate_model(_with_edges(base, edges_sfr)) == []

    edges_per_edge_nan = replace(
        base.params["edge_list"],
        tau_storage="per_edge",
        tau_ms=jnp.full((base.params["edge_list"].n_edges,), float("inf"), dtype=jnp.float32),
    )
    w_pe = jtfne.validate_model(_with_edges(base, edges_per_edge_nan))
    assert any("tau_ms" in w and "non-finite" in w for w in w_pe)


def test_validate_model_flags_negative_uniform_delay_steps():
    base = _small_edge_model()
    edges_neg = _compact_tau_delay_edges(
        base.params["edge_list"],
        tau_storage="sign_from_receptor",
        delay_storage="uniform",
        uniform_delay_steps=-2,
    )
    w_neg = jtfne.validate_model(_with_edges(base, edges_neg))
    assert any("uniform_delay_steps" in w for w in w_neg)


# ---------------------------------------------------------------------------
# 3. jaxfne/emitters.py: resolve_edge_delay_steps fails closed
# ---------------------------------------------------------------------------
def test_resolve_edge_delay_steps_fails_closed():
    base = _small_edge_model()
    edges = base.params["edge_list"]
    assert edges.n_edges > 0

    bad_shape = replace(edges, delay_storage="per_edge", delay_steps=jnp.zeros((0,), dtype=jnp.int32))
    with pytest.raises(ValueError, match="delay_steps"):
        resolve_edge_delay_steps(bad_shape)

    bad_len = replace(edges, delay_storage="per_edge", delay_steps=jnp.zeros((1,), dtype=jnp.int32))
    with pytest.raises(ValueError, match="delay_steps"):
        resolve_edge_delay_steps(bad_len)

    bad_none = replace(edges, delay_storage="per_edge", delay_steps=jnp.zeros((0,), dtype=jnp.int32))
    object.__setattr__(bad_none, "delay_steps", None)
    with pytest.raises(ValueError, match="delay_steps"):
        resolve_edge_delay_steps(bad_none)

    bad_mode = replace(edges, delay_storage="bogus_mode")
    with pytest.raises(ValueError, match="delay_storage"):
        resolve_edge_delay_steps(bad_mode)

    u_zero = replace(
        edges,
        delay_storage="uniform_zero",
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        uniform_delay_steps=9,
    )
    np.testing.assert_array_equal(
        np.asarray(resolve_edge_delay_steps(u_zero)),
        np.zeros((edges.n_edges,), dtype=np.int32),
    )

    u_pos = replace(
        edges,
        delay_storage="uniform",
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        uniform_delay_steps=3,
    )
    np.testing.assert_array_equal(
        np.asarray(resolve_edge_delay_steps(u_pos)),
        np.full((edges.n_edges,), 3, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# 4. jaxfne/util.py: canonical_compact_summary handles compact tau & delay
# ---------------------------------------------------------------------------
def test_canonical_compact_summary_uniform_delay_and_compact_tau_catalog():
    base = _small_edge_model()
    n_neurons = int(base.params["emitter"].v0.shape[0])
    edges_tbl = _compact_tau_delay_edges(
        base.params["edge_list"],
        tau_storage="from_mechanism_table",
        delay_storage="uniform",
        uniform_delay_steps=4,
        mechanism_tau_table=jnp.asarray([2.0, 5.0, 9.0], dtype=jnp.float32),
    )
    summ_tbl = jtfne.canonical_compact_summary(_with_edges(base, edges_tbl))
    hs = summ_tbl["taxonomy"]["history_state"]
    assert hs["delay_max_steps"] == 4
    assert hs["delay_buffer_Bt"] == 5 * n_neurons
    assert hs["total_buffer_elements"] == edges_tbl.n_edges + n_neurons + 5 * n_neurons
    assert summ_tbl["Theta"]["W"]["tau_catalog"] == 3
    assert summ_tbl["taxonomy"]["fixed_parameters"]["tau_catalog"] == 3

    edges_sfr = _compact_tau_delay_edges(
        base.params["edge_list"],
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
    )
    summ_sfr = jtfne.canonical_compact_summary(_with_edges(base, edges_sfr))
    assert summ_sfr["Theta"]["W"]["tau_catalog"] == 2
    assert summ_sfr["taxonomy"]["history_state"]["delay_max_steps"] == 0
    assert summ_sfr["taxonomy"]["history_state"]["delay_buffer_Bt"] == 0

    edges_pe = replace(
        base.params["edge_list"],
        tau_storage="per_edge",
        tau_ms=jnp.full((base.params["edge_list"].n_edges,), sign_only_tau_exc_ms(), dtype=jnp.float32),
    )
    summ_pe = jtfne.canonical_compact_summary(_with_edges(base, edges_pe))
    assert summ_pe["Theta"]["W"]["tau_catalog"] == edges_pe.n_edges

    # Keep sanity check that sign_from_receptor resolves to exc/inh pair
    assert sign_only_tau_exc_ms() != sign_only_tau_inh_ms()


def test_canonical_compact_summary_unknown_delay_storage_is_unknown():
    base = _small_edge_model()
    edges_bad = replace(base.params["edge_list"], delay_storage="bogus_mode")
    summ = jtfne.canonical_compact_summary(_with_edges(base, edges_bad))
    hs = summ["taxonomy"]["history_state"]
    assert hs["delay_max_steps"] is None
    assert hs["delay_buffer_Bt"] is None
    assert hs["unknown_reason"] is not None
    assert "delay_storage" in hs["unknown_reason"]


# ---------------------------------------------------------------------------
# 5. jaxfne/h4_matrix.py: loop_return_time_ms resolves compact delay_steps
# ---------------------------------------------------------------------------
def test_loop_return_time_ms_resolves_compact_delay():
    pre = jnp.asarray([0, 1, 2], dtype=jnp.int32)
    post = jnp.asarray([1, 2, 0], dtype=jnp.int32)
    base_edges = EdgeList(
        pre=pre,
        post=post,
        weight=jnp.full((3,), 1.0, dtype=jnp.float32),
        receptor_index=jnp.zeros((3,), dtype=jnp.int32),
        tau_ms=jnp.full((3,), 3.0, dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        delay_storage="uniform",
        uniform_delay_steps=4,
    )
    assert loop_return_time_ms(base_edges, dt_ms=0.5) == pytest.approx(6.0)

    zero_edges = replace(base_edges, delay_storage="uniform_zero", uniform_delay_steps=9)
    assert loop_return_time_ms(zero_edges, dt_ms=0.5) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. jaxfne/neuronal_tensor.py: _apply_velocity_delays_izhi uses resolver
# ---------------------------------------------------------------------------
def test_apply_velocity_delays_izhi_uses_resolver_and_copies(monkeypatch):
    base = _small_edge_model()
    edges0 = base.params["edge_list"]
    assert edges0.n_edges >= 2
    rows = base.static["neuron_metadata"]

    def _fake_velocity(tensor, rows_, positions, pre, post):
        return [(None, None, {0: 1.5}, None)]

    monkeypatch.setattr("jaxfne.neuronal_tensor._velocity_edge_delays", _fake_velocity)

    # Stale non-zero uniform_delay_steps must be ignored when delay_storage == "uniform_zero".
    edges_uz = replace(
        edges0,
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        delay_storage="uniform_zero",
        uniform_delay_steps=5,
    )
    out_uz = _apply_velocity_delays_izhi(_with_edges(base, edges_uz), None, rows)
    steps_uz = np.asarray(out_uz.params["edge_list"].delay_steps)
    assert out_uz.params["edge_list"].delay_storage == "per_edge"
    assert int(steps_uz[0]) == 3  # 1.5 ms / 0.5 ms
    assert int(steps_uz[1]) == 0
    assert np.all(steps_uz[1:] == 0)

    # Uniform positive delay keeps non-velocity edges at uniform_delay_steps.
    edges_u = replace(
        edges0,
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        delay_storage="uniform",
        uniform_delay_steps=2,
    )
    out_u = _apply_velocity_delays_izhi(_with_edges(base, edges_u), None, rows)
    steps_u = np.asarray(out_u.params["edge_list"].delay_steps)
    assert int(steps_u[0]) == 3
    assert np.all(steps_u[1:] == 2)

    # Per-edge input array must not be mutated in place.
    orig_arr = np.full((edges0.n_edges,), 1, dtype=np.int32)
    edges_pe = replace(
        edges0,
        delay_steps=orig_arr,
        delay_storage="per_edge",
    )
    out_pe = _apply_velocity_delays_izhi(_with_edges(base, edges_pe), None, rows)
    steps_pe = np.asarray(out_pe.params["edge_list"].delay_steps)
    assert int(steps_pe[0]) == 3
    assert int(orig_arr[0]) == 1

    # Unknown delay_storage fails closed.
    edges_bad = replace(edges0, delay_storage="bogus_mode")
    with pytest.raises(ValueError, match="delay_storage"):
        _apply_velocity_delays_izhi(_with_edges(base, edges_bad), None, rows)


# --- compact_tau_delay_low_b47 ---
# Regression tests for compact tau_storage, delay_storage, and receptor_index_storage validation.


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


# --- compact_weight_lowmed_b44 ---
# Regression tests for compact weight_storage low/medium sibling sites.
_COMPACT_MODES = (
    "magnitude_times_presynaptic_sign_table",
    "magnitude_times_presynaptic_sign_scalar",
    "sign_from_receptor",
)


def _compact_edge_model(
    *,
    weight_storage: str,
    n: int = 8,
    seed: int = 1,
    magnitude: float = 0.05,
    table: tuple[float, ...] = (0.04, 0.06),
) -> Model:
    cfg = (
        jtfne.Configuration()
        .runtime(seed=seed, dtype="float32", duration_ms=10.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="c", layers=["L4"], n=n)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    model = jtfne.construct(cfg)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)

    pre = np.array([i for i in range(n)], dtype=np.int32)
    post = np.array([(i + 1) % n for i in range(n)], dtype=np.int32)
    ri = np.where(sign[pre] > 0, 0, 1).astype(np.uint8)
    base_edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray(table, dtype=jnp.float32),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor":
        edges = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    else:
        raise ValueError(f"Unknown weight_storage: {weight_storage!r}")

    emitter_ph = replace(emitter, W=jnp.zeros((0, 0), dtype=jnp.float32))
    params = dict(model.params)
    params["emitter"] = emitter_ph
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _expected_weights(model: Model) -> np.ndarray:
    edges = model.params["edge_list"]
    emitter = model.params["emitter"]
    return np.asarray(
        resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=emitter.sign),
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# 1. jaxfne/intervene.py: _realized_weights resolves compact edge_list weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_intervene_realized_weights_resolves_compact_modes(weight_storage):
    model = _compact_edge_model(weight_storage=weight_storage)
    expected = _expected_weights(model)
    actual = _realized_weights(model)
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


# ---------------------------------------------------------------------------
# 2. jaxfne/vis/visualize.py: _edge_info resolves compact edge_list weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_visualize_edge_info_resolves_compact_modes(weight_storage):
    model = _compact_edge_model(weight_storage=weight_storage)
    expected = _expected_weights(model)
    info = _edge_info(model)
    assert info is not None
    assert info["n_edges"] == expected.shape[0]
    assert info["weight"].shape == expected.shape
    np.testing.assert_array_equal(info["weight"], expected)


# ---------------------------------------------------------------------------
# 3. jaxfne/w2_parameter_expression.py: run_w2_expression resolves compact weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_w2_expression_resolves_compact_weights(monkeypatch, weight_storage):
    orig_build = w2.build_w2_circuit

    def _compact_build(omega, **kwargs):
        params, edges = orig_build(omega, **kwargs)
        mag = float(abs(omega.coupling_ab(kwargs.get("sign_ab", 1))))
        if weight_storage == "magnitude_times_presynaptic_sign_table":
            compact_edges = replace(
                edges,
                weight=jnp.zeros((0,), dtype=edges.weight.dtype),
                weight_storage="magnitude_times_presynaptic_sign",
                weight_magnitude=None,
                mechanism_weight_magnitude_table=jnp.asarray([mag, mag * 0.5], dtype=edges.weight.dtype),
                receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
                receptor_index_storage="per_edge_uint8",
            )
            params = replace(params, sign=jnp.asarray([1.0, -1.0], dtype=jnp.float32))
        elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
            compact_edges = replace(
                edges,
                weight=jnp.zeros((0,), dtype=edges.weight.dtype),
                weight_storage="magnitude_times_presynaptic_sign",
                weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
                mechanism_weight_magnitude_table=None,
                receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
                receptor_index_storage="per_edge_uint8",
            )
            params = replace(params, sign=jnp.asarray([1.0, -1.0], dtype=jnp.float32))
        else:
            compact_edges = replace(
                edges,
                weight=jnp.zeros((0,), dtype=edges.weight.dtype),
                weight_storage="sign_from_receptor",
                weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
                mechanism_weight_magnitude_table=None,
                receptor_index=jnp.asarray([0, 1], dtype=jnp.uint8),
                receptor_index_storage="per_edge_uint8",
            )
        return params, compact_edges

    monkeypatch.setattr(w2, "build_w2_circuit", _compact_build)
    omega = w2.W2FrozenOmegaState(omega_ab=0.1, omega_ba=0.0, w0_ab=6.0, w0_ba=6.0)
    cfg = w2.W2ProtocolConfig(n_steps=8, pulse_step=2, response_start=2, response_end=6)
    out = w2.run_w2_expression(omega, cfg=cfg, seed=0, sign_ab=1, sign_ba=-1, isolate_ab=False)

    expected_params, expected_edges = _compact_build(
        omega,
        sign_ab=1,
        sign_ba=-1,
        isolate_ab=False,
        syn_tau_ms=cfg.syn_tau_ms,
        delay_steps=cfg.delay_steps,
    )
    expected_w = np.asarray(
        resolve_edge_weight(
            expected_edges,
            expected_edges.weight.dtype,
            presynaptic_sign=expected_params.sign,
        ),
        dtype=np.float32,
    )
    assert out["effective_weight_ab"] == pytest.approx(float(expected_w[0]))
    assert out["effective_weight_ba"] == pytest.approx(float(expected_w[1]))


# ---------------------------------------------------------------------------
# 4. jaxfne/_model_tune.py: _model_with_matrix_parameter preserves unrelated compact fields
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weight_storage", _COMPACT_MODES)
def test_model_with_matrix_parameter_preserves_unrelated_compact_fields(weight_storage):
    model = _compact_edge_model(weight_storage=weight_storage)
    orig_edges = model.params["edge_list"]
    expected_init = _expected_weights(model)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)
    pre = np.asarray(orig_edges.pre, dtype=int)
    post = np.asarray(orig_edges.post, dtype=int)

    scale = 1.5
    spec = MatrixParameterSpec(mask="E_to_I", bounds=(0.1, 5.0))
    updated = _model_with_matrix_parameter(model, "w_e_to_i", spec, scale)
    out_edges = updated.params["edge_list"]

    assert out_edges.weight_storage == "per_edge"
    assert out_edges.weight_magnitude is None
    assert out_edges.mechanism_weight_magnitude_table is None

    # Unrelated compact attributes must stay compact.
    assert out_edges.tau_storage == "sign_from_receptor"
    assert int(out_edges.tau_ms.size) == 0
    assert out_edges.delay_storage == "uniform_zero"
    assert int(out_edges.delay_steps.size) == 0
    assert out_edges.receptor_index_storage == "per_edge_uint8"

    # Only E->I edges should be scaled by ``scale``.
    expected_scaled = expected_init.copy()
    is_e_to_i = (sign[pre] > 0) & (sign[post] < 0)
    assert np.any(is_e_to_i), "fixture should include at least one E->I edge"
    expected_scaled[is_e_to_i] = expected_scaled[is_e_to_i] * scale
    np.testing.assert_allclose(np.asarray(out_edges.weight), expected_scaled, rtol=1e-6, atol=1e-7)


# --- compact_weight_siblings_b41 ---
# Regression tests for compact weight_storage sibling bugs.


def _small_edge_model_compact_weight_siblings_b41(
    *,
    weight_storage: str = "magnitude_times_presynaptic_sign_table",
    n: int = 8,
    seed: int = 1,
    magnitude: float = 0.05,
    table: tuple[float, ...] = (0.04, 0.06),
) -> Model:
    cfg = (
        jtfne.Configuration()
        .runtime(seed=seed, dtype="float32", duration_ms=10.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="c", layers=["L4"], n=n)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    model = jtfne.construct(cfg)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)

    pre = np.array([i for i in range(n)], dtype=np.int32)
    post = np.array([(i + 1) % n for i in range(n)], dtype=np.int32)
    ri = np.where(sign[pre] > 0, 0, 1).astype(np.uint8)
    base_edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray(table, dtype=jnp.float32),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor":
        edges = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "per_edge":
        tmp = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
        )
        w = resolve_edge_weight(tmp, jnp.float32, presynaptic_sign=emitter.sign)
        edges = replace(
            base_edges,
            weight=w,
            weight_storage="per_edge",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=None,
        )
    else:
        raise ValueError(f"Unknown weight_storage: {weight_storage!r}")

    params = dict(model.params)
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _to_per_edge_weights_only(model: Model) -> Model:
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    resolved = resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=emitter.sign)
    new_edges = replace(
        edges,
        weight=resolved,
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    params = dict(model.params)
    params["edge_list"] = new_edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


# ---------------------------------------------------------------------------
# 1. jaxfne/optim/optax_loops.py: _tune_matrix_agsdr_optax compact edge_list
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_optax_matrix_loop_resolves_and_updates_compact_edge_list(monkeypatch, weight_storage):
    optax = pytest.importorskip("optax")
    from jaxfne import core as jcore
    from jaxfne.core import MatrixParameterSpec
    from jaxfne.optim.core import _resolve_optimizer
    from jaxfne.optim.optax_loops import _tune_matrix_agsdr_optax

    # Build a 2-neuron dense model (W0 size == 4) to pass the initial placeholder check.
    cfg = (
        jtfne.Configuration()
        .runtime(seed=0, dtype="float32", duration_ms=5.0, dt_ms=0.5, recurrent_backend="dense")
        .column(name="c", layers=["L4"], n=2)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    dense_model = jtfne.construct(cfg)
    emitter0 = dense_model.params["emitter"]
    sign0 = np.asarray(emitter0.sign, dtype=np.float32)

    pre = np.array([0, 0, 1, 1], dtype=np.int32)
    post = np.array([0, 1, 0, 1], dtype=np.int32)
    ri = np.where(sign0[pre] > 0, 0, 1).astype(np.uint8)
    base_edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        compact_edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray([0.04, 0.06], dtype=jnp.float32),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        compact_edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(0.05, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    else:
        compact_edges = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(0.05, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )

    expected_init_w = np.asarray(
        resolve_edge_weight(compact_edges, jnp.float32, presynaptic_sign=emitter0.sign),
        dtype=np.float32,
    )
    ph_emitter = replace(emitter0, W=jnp.zeros((0, 0), dtype=jnp.float32))
    ph_model = Model(
        cfg=dense_model.cfg.runtime(recurrent_backend="edge_list"),
        params={**dense_model.params, "emitter": ph_emitter, "edge_list": compact_edges},
        static=dict(dense_model.static),
    )

    seen_inner_edges: list[EdgeList] = []

    orig_model_with_params = jcore._model_with_parameters
    orig_simulate = Model.simulate

    def _fake_model_with_params(m, scalars, specs):
        _ = orig_model_with_params
        return ph_model

    def _capture_simulate(self, sim, *args, **kwargs):
        if "edge_list" in self.params:
            seen_inner_edges.append(self.params["edge_list"])
        return orig_simulate(self, sim, *args, **kwargs)

    monkeypatch.setattr(jcore, "_model_with_parameters", _fake_model_with_params)
    monkeypatch.setattr(Model, "simulate", _capture_simulate)

    # Ensure W0 entries are non-zero so scale bounds [0.5, 2.0] span a non-degenerate range.
    nonzero_W = jnp.asarray([[0.2, 0.2], [-0.2, -0.2]], dtype=jnp.float32)
    dense_model = Model(
        cfg=dense_model.cfg,
        params={**dense_model.params, "emitter": replace(emitter0, W=nonzero_W)},
        static=dict(dense_model.static),
    )

    param_specs = {"W_scale": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0))}
    obj = jtfne.rate_targets(groups={"all": [0, 1]}, targets_hz={"all": 20.0})
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0)
    spec = _resolve_optimizer("AGSDR")

    result = _tune_matrix_agsdr_optax(
        model=dense_model,
        objective=obj,
        parameters=param_specs,
        param_specs=param_specs,
        scalar_bounds={"W_scale": (0.5, 2.0)},
        inner_optimizer=optax.adam(0.02),
        inner_steps=2,
        inner_objective=None,
        spec=spec,
        generations=1,
        population_size=1,
        seed=3,
        strict=False,
        simulation=sim,
        base_report={},
    )

    fallbacks = result.summary["fallback_counts"]
    assert fallbacks["candidate_refinement_failed"] == 0
    assert fallbacks["inner_loop_step_failed"] == 0
    assert seen_inner_edges, "inner loop should have run simulate() on edge_list"

    out_edges = result.model.params["edge_list"]
    assert out_edges.weight_storage == "per_edge"
    assert out_edges.weight_magnitude is None
    assert out_edges.mechanism_weight_magnitude_table is None
    assert tuple(np.asarray(out_edges.weight).shape) == (4,)
    assert out_edges.tau_storage == "sign_from_receptor"
    assert out_edges.delay_storage == "uniform_zero"
    assert out_edges.receptor_index_storage == "per_edge_uint8"
    assert np.all(np.isfinite(np.asarray(out_edges.weight)))
    assert not np.array_equal(np.asarray(out_edges.weight), expected_init_w)


# ---------------------------------------------------------------------------
# 2. jaxfne/protocol_e_integration/e2_execution.py: hierarchy_fingerprint
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_hierarchy_fingerprint_matches_per_edge_for_compact_weights(weight_storage):
    base = jtfne.construct(build_e1_configuration())
    emitter = base.params["emitter"]
    edges = base.params["edge_list"]
    sign = np.asarray(emitter.sign, dtype=np.float32)
    n_edges = int(edges.n_edges)

    if weight_storage == "magnitude_times_presynaptic_sign_table":
        compact_edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray([0.03, 0.05], dtype=edges.weight.dtype),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        compact_edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(0.03, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    else:
        ri = np.where(sign[np.asarray(edges.pre, dtype=np.int32)] > 0, 0, 1).astype(np.int32)
        compact_edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri, dtype=jnp.int32),
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(0.03, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )

    compact_model = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": compact_edges},
        static=dict(base.static),
    )
    per_edge_model = _to_per_edge_weights_only(compact_model)
    assert int(per_edge_model.params["edge_list"].weight.shape[0]) == n_edges

    fp_compact = hierarchy_fingerprint(compact_model)
    fp_per_edge = hierarchy_fingerprint(per_edge_model)
    assert fp_compact == fp_per_edge


# ---------------------------------------------------------------------------
# 3. jaxfne/emitters.py: _izhikevich_event_edges_fingerprint fail-closed
# ---------------------------------------------------------------------------
def test_event_edges_fingerprint_raises_when_sign_from_receptor_magnitude_missing():
    model = _small_edge_model_compact_weight_siblings_b41(weight_storage="sign_from_receptor")
    bad_edges = replace(model.params["edge_list"], weight_magnitude=None)
    with pytest.raises(ValueError, match="weight_magnitude"):
        _izhikevich_event_edges_fingerprint(bad_edges, 8, jnp.float32, 0.5)


def test_event_edges_fingerprint_raises_when_presynaptic_sign_magnitudes_missing():
    model = _small_edge_model_compact_weight_siblings_b41(weight_storage="magnitude_times_presynaptic_sign_scalar")
    bad_edges = replace(
        model.params["edge_list"],
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    with pytest.raises(ValueError, match="weight_magnitude"):
        _izhikevich_event_edges_fingerprint(bad_edges, 8, jnp.float32, 0.5)


# ---------------------------------------------------------------------------
# 4. jaxfne/util.py: validate_model and model_diff on compact weight_storage
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_validate_model_clean_compact_models(weight_storage):
    model = _small_edge_model_compact_weight_siblings_b41(weight_storage=weight_storage)
    assert jtfne.validate_model(model) == []


def test_validate_model_flags_nonfinite_compact_magnitudes():
    m_table = _small_edge_model_compact_weight_siblings_b41(weight_storage="magnitude_times_presynaptic_sign_table")
    bad_table = replace(
        m_table.params["edge_list"],
        mechanism_weight_magnitude_table=jnp.asarray([float("nan"), 0.06], dtype=jnp.float32),
    )
    m_bad_table = Model(
        cfg=m_table.cfg, params={**m_table.params, "edge_list": bad_table}, static=dict(m_table.static)
    )
    assert any("non-finite" in w for w in jtfne.validate_model(m_bad_table))

    m_scalar = _small_edge_model_compact_weight_siblings_b41(weight_storage="magnitude_times_presynaptic_sign_scalar")
    bad_scalar = replace(
        m_scalar.params["edge_list"],
        weight_magnitude=jnp.asarray(float("inf"), dtype=jnp.float32),
    )
    m_bad_scalar = Model(
        cfg=m_scalar.cfg, params={**m_scalar.params, "edge_list": bad_scalar}, static=dict(m_scalar.static)
    )
    assert any("non-finite" in w for w in jtfne.validate_model(m_bad_scalar))

    m_sfr = _small_edge_model_compact_weight_siblings_b41(weight_storage="sign_from_receptor")
    bad_sfr = replace(
        m_sfr.params["edge_list"],
        weight_magnitude=jnp.asarray(float("nan"), dtype=jnp.float32),
    )
    m_bad_sfr = Model(
        cfg=m_sfr.cfg, params={**m_sfr.params, "edge_list": bad_sfr}, static=dict(m_sfr.static)
    )
    assert any("non-finite" in w for w in jtfne.validate_model(m_bad_sfr))


def test_validate_model_flags_missing_compact_magnitude_metadata():
    m_sfr = _small_edge_model_compact_weight_siblings_b41(weight_storage="sign_from_receptor")
    bad_sfr = replace(m_sfr.params["edge_list"], weight_magnitude=None)
    m_bad_sfr = Model(
        cfg=m_sfr.cfg, params={**m_sfr.params, "edge_list": bad_sfr}, static=dict(m_sfr.static)
    )
    assert jtfne.validate_model(m_bad_sfr)

    m_ps = _small_edge_model_compact_weight_siblings_b41(weight_storage="magnitude_times_presynaptic_sign_scalar")
    bad_ps = replace(
        m_ps.params["edge_list"],
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    m_bad_ps = Model(
        cfg=m_ps.cfg, params={**m_ps.params, "edge_list": bad_ps}, static=dict(m_ps.static)
    )
    assert jtfne.validate_model(m_bad_ps)


@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_model_diff_handles_compact_weights_without_nan(weight_storage):
    # Use unequal E/PV counts so resolved mean edge weight is strictly non-zero.
    model = _small_edge_model_compact_weight_siblings_b41(weight_storage=weight_storage, magnitude=0.05, table=(0.04, 0.08))
    assert jtfne.model_diff(model, model) == {}

    pe_model = _to_per_edge_weights_only(model)
    assert jtfne.model_diff(model, pe_model) == {}

    if weight_storage == "magnitude_times_presynaptic_sign_table":
        scaled_edges = replace(
            model.params["edge_list"],
            mechanism_weight_magnitude_table=jnp.asarray([0.20, 0.08], dtype=jnp.float32),
        )
    else:
        scaled_edges = replace(
            model.params["edge_list"],
            weight_magnitude=jnp.asarray(0.20, dtype=jnp.float32),
        )
    other = Model(
        cfg=model.cfg, params={**model.params, "edge_list": scaled_edges}, static=dict(model.static)
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        diff = jtfne.model_diff(model, other)
        assert "mean_edge_weight" in diff
        assert np.all(np.isfinite(diff["mean_edge_weight"]))
    else:
        # With balanced E/PV counts, mean is 0 for both scales; check non-NaN and test unbalanced.
        assert jtfne.model_diff(model, other) == {}
        unbal = _small_edge_model_compact_weight_siblings_b41(weight_storage=weight_storage, n=10, magnitude=0.05)
        e0 = unbal.params["emitter"]
        unbal_sign = jnp.ones_like(e0.sign)
        unbal_edges = unbal.params["edge_list"]
        if weight_storage == "sign_from_receptor":
            unbal_edges = replace(
                unbal_edges,
                receptor_index=jnp.zeros_like(unbal_edges.receptor_index),
            )
        unbal = Model(
            cfg=unbal.cfg,
            params={
                **unbal.params,
                "emitter": replace(e0, sign=unbal_sign),
                "edge_list": unbal_edges,
            },
            static=dict(unbal.static),
        )
        unbal_big = Model(
            cfg=unbal.cfg,
            params={
                **unbal.params,
                "edge_list": replace(
                    unbal.params["edge_list"],
                    weight_magnitude=jnp.asarray(0.20, dtype=jnp.float32),
                ),
            },
            static=dict(unbal.static),
        )
        diff = jtfne.model_diff(unbal, unbal_big)
        assert "mean_edge_weight" in diff
        assert np.allclose(diff["mean_edge_weight"], [0.05, 0.20], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. jaxfne/_edge_class_storage.py: fail-closed predicates & audit
# ---------------------------------------------------------------------------
def test_edge_class_storage_predicates_fail_closed_on_missing_metadata():
    sfr = _small_edge_model_compact_weight_siblings_b41(weight_storage="sign_from_receptor").params["edge_list"]
    assert weight_matches_sign_receptor_magnitude(sfr) is True
    assert weight_matches_sign_receptor_magnitude(replace(sfr, weight_magnitude=None)) is False

    ps_scalar = _small_edge_model_compact_weight_siblings_b41(
        weight_storage="magnitude_times_presynaptic_sign_scalar"
    ).params["edge_list"]
    sign = np.ones((8,), dtype=np.float64)
    assert weight_matches_presynaptic_sign_magnitude(ps_scalar, sign) is True
    assert (
        weight_matches_presynaptic_sign_magnitude(
            replace(ps_scalar, weight_magnitude=None, mechanism_weight_magnitude_table=None),
            sign,
        )
        is False
    )


def test_audit_edge_list_storage_resolves_sign_from_receptor_without_presynaptic_sign():
    sfr = _small_edge_model_compact_weight_siblings_b41(weight_storage="sign_from_receptor").params["edge_list"]
    audit = audit_edge_list_storage(sfr, presynaptic_sign=None)
    assert audit["redundancy"]["weight"]["size"] == int(sfr.n_edges)
    assert audit["redundancy"]["weight"]["n_unique"] == 2
    assert audit["weight_sign_receptor_compatible"] is True

    bad_sfr = replace(sfr, weight_magnitude=None)
    bad_audit = audit_edge_list_storage(bad_sfr, presynaptic_sign=None)
    assert bad_audit["weight_sign_receptor_compatible"] is False


# ---------------------------------------------------------------------------
# 6. jaxfne/_model_tune.py: _candidate_state_evidence & CANDIDATE_BATCH_STATUS
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_candidate_state_evidence_resolves_compact_weights(weight_storage):
    compact_model = _small_edge_model_compact_weight_siblings_b41(weight_storage=weight_storage)
    pe_model = _to_per_edge_weights_only(compact_model)

    ev_compact = _candidate_state_evidence(compact_model, None)
    ev_pe = _candidate_state_evidence(pe_model, None)
    assert ev_compact["W0"]["shape"] == [int(compact_model.params["edge_list"].n_edges)]
    assert ev_compact["W0"] == ev_pe["W0"]


def test_candidate_batch_status_reflects_zero_delay_edge_list_support():
    assert "zero-delay edge_list" in CANDIDATE_BATCH_STATUS
    assert "adaptive" in CANDIDATE_BATCH_STATUS
    assert "serial" in CANDIDATE_BATCH_STATUS


# --- tune_compact_gampa_fix ---
# Regression tests for compact-storage gAMPA scaling and tune batch recording flags.
from jaxfne._edge_class_storage import materialize_edge_list_arrays
from jaxfne._model_tune import _model_with_scalar_parameter
from jaxfne.emitters import resolve_receptor_index


def _build_edge_model(
    n: int = 32,
    *,
    max_in_degree: int = 8,
    weight_storage: str = "per_edge",
    seed: int = 1,
) -> Model:
    from scripts.perf.w10_allocation_map import build_config

    cfg = build_config(
        n=n,
        p_connect=0.0,
        max_in_degree=max_in_degree,
        duration_ms=20.0,
        dt_ms=0.2,
        seed=seed,
    )
    model = jtfne.construct(cfg)
    emitter = model.params["emitter"]
    assert emitter.W.shape == (0, 0)
    emitter = replace(emitter, drive=jnp.full_like(emitter.drive, 12.0))
    edges: EdgeList = model.params["edge_list"]

    if weight_storage == "per_edge":
        edges = materialize_edge_list_arrays(
            edges, presynaptic_sign=np.asarray(emitter.sign, dtype=float)
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_table":
        assert edges.weight_storage == "magnitude_times_presynaptic_sign"
        assert edges.mechanism_weight_magnitude_table is not None
    elif weight_storage == "magnitude_times_presynaptic_sign_multitable":
        ri = np.asarray(resolve_receptor_index(edges), dtype=np.int32)
        half = ri.size // 2
        ri_mixed = ri.copy()
        ri_mixed[:half] = 0
        ri_mixed[half:] = 1
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri_mixed, dtype=jnp.uint8),
            receptor_index_storage="per_edge_uint8",
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray([0.03, 0.05], dtype=edges.weight.dtype),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        mag = float(np.asarray(edges.mechanism_weight_magnitude_table[0]))
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor":
        mag = float(np.asarray(edges.mechanism_weight_magnitude_table[0]))
        sign_arr = np.asarray(emitter.sign)
        pre_arr = np.asarray(edges.pre, dtype=np.int32)
        ri_signed = np.where(sign_arr[pre_arr] > 0, 0, 1).astype(np.uint8)
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri_signed, dtype=jnp.uint8),
            receptor_index_storage="per_edge_uint8",
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor_negative_mag":
        mag = -float(np.asarray(edges.mechanism_weight_magnitude_table[0]))
        sign_arr = np.asarray(emitter.sign)
        pre_arr = np.asarray(edges.pre, dtype=np.int32)
        ri_signed = np.where(sign_arr[pre_arr] > 0, 0, 1).astype(np.uint8)
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri_signed, dtype=jnp.uint8),
            receptor_index_storage="per_edge_uint8",
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    else:
        raise ValueError(f"Unknown weight_storage fixture: {weight_storage!r}")

    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _to_per_edge_weights_only_tune_compact_gampa_fix(model: Model) -> Model:
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    resolved = resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=emitter.sign)
    pe_edges = replace(
        edges,
        weight=resolved,
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    params = dict(model.params)
    params["edge_list"] = pe_edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))
_ALL_COMPACT_STORAGES = [
    "magnitude_times_presynaptic_sign_table",
    "magnitude_times_presynaptic_sign_multitable",
    "magnitude_times_presynaptic_sign_scalar",
    "sign_from_receptor",
    "sign_from_receptor_negative_mag",
]


@pytest.mark.parametrize("storage", _ALL_COMPACT_STORAGES)
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_compact_gampa_matches_per_edge_and_preserves_inhibitory_weights(storage, scale):
    model = _build_edge_model(n=32, weight_storage=storage, seed=2)
    ref_model = _to_per_edge_weights_only_tune_compact_gampa_fix(model)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign)
    edges0 = model.params["edge_list"]
    orig_tau_storage = edges0.tau_storage
    orig_delay_storage = edges0.delay_storage
    orig_ri_storage = edges0.receptor_index_storage

    base_w = np.asarray(resolve_edge_weight(edges0, edges0.weight.dtype, presynaptic_sign=sign))
    exc_mask = base_w > 0
    inh_mask = base_w < 0
    assert np.any(exc_mask), "fixture must include excitatory edges"
    assert np.any(inh_mask), "fixture must include inhibitory edges"

    scaled_compact = _model_with_scalar_parameter(model, "gAMPA", scale)
    scaled_ref = _model_with_scalar_parameter(ref_model, "gAMPA", scale)

    edges_c = scaled_compact.params["edge_list"]
    edges_r = scaled_ref.params["edge_list"]

    w_c = np.asarray(resolve_edge_weight(edges_c, edges_c.weight.dtype, presynaptic_sign=sign))
    w_r = np.asarray(resolve_edge_weight(edges_r, edges_r.weight.dtype, presynaptic_sign=sign))
    expected_w = np.where(base_w > 0, base_w * np.float32(scale), base_w)

    np.testing.assert_array_equal(w_c[inh_mask], base_w[inh_mask])
    np.testing.assert_array_equal(w_c, w_r)
    assert not np.array_equal(w_c[exc_mask], base_w[exc_mask])
    np.testing.assert_allclose(w_c, expected_w, rtol=1e-6, atol=0.0)

    # gAMPA on compact weights materializes per_edge signed weights while preserving
    # unrelated compact attributes (tau, delay, receptor_index).
    assert edges_c.weight_storage == "per_edge"
    assert edges_c.weight_magnitude is None
    assert edges_c.mechanism_weight_magnitude_table is None
    assert edges_c.tau_storage == orig_tau_storage
    assert edges_c.delay_storage == orig_delay_storage
    assert edges_c.receptor_index_storage == orig_ri_storage

    # Full simulation parity with equivalent per_edge gAMPA.
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=5, record_sources=True)
    sig_c = scaled_compact.simulate(sim)
    sig_r = scaled_ref.simulate(sim)
    np.testing.assert_array_equal(np.asarray(sig_c.spikes), np.asarray(sig_r.spikes))
    np.testing.assert_array_equal(np.asarray(sig_c.V_m), np.asarray(sig_r.V_m))
    np.testing.assert_array_equal(np.asarray(sig_c.sources), np.asarray(sig_r.sources))


@pytest.mark.parametrize("storage", _ALL_COMPACT_STORAGES)
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_compact_synaptic_gain_still_scales_both_e_and_i_and_keeps_storage(storage, scale):
    model = _build_edge_model(n=32, weight_storage=storage, seed=2)
    edges0 = model.params["edge_list"]
    orig_storage = edges0.weight_storage
    sign = np.asarray(model.params["emitter"].sign)
    base_w = np.asarray(resolve_edge_weight(edges0, edges0.weight.dtype, presynaptic_sign=sign))
    exc_mask = base_w > 0
    inh_mask = base_w < 0
    assert np.any(exc_mask) and np.any(inh_mask)

    scaled = _model_with_scalar_parameter(model, "synaptic_gain", scale)
    edges_s = scaled.params["edge_list"]
    assert edges_s.weight_storage == orig_storage
    w_s = np.asarray(resolve_edge_weight(edges_s, edges_s.weight.dtype, presynaptic_sign=sign))
    assert not np.array_equal(w_s[exc_mask], base_w[exc_mask])
    assert not np.array_equal(w_s[inh_mask], base_w[inh_mask])
    np.testing.assert_allclose(w_s, base_w * scale, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("parameter", ["synaptic_gain", "gAMPA"])
def test_compact_empty_edge_list_and_missing_metadata(parameter):
    base = _build_edge_model(n=16, weight_storage="per_edge", seed=1)
    empty_edges = EdgeList(
        pre=jnp.zeros((0,), dtype=jnp.int32),
        post=jnp.zeros((0,), dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.zeros((0,), dtype=jnp.int32),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        weight_storage="sign_from_receptor",
        weight_magnitude=None,
    )
    empty_model = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": empty_edges},
        static=dict(base.static),
    )
    if parameter == "synaptic_gain":
        with pytest.raises(ValueError, match="magnitude"):
            _model_with_scalar_parameter(empty_model, parameter, 1.5)
    else:
        with pytest.raises(ValueError, match="weight_magnitude"):
            _model_with_scalar_parameter(empty_model, parameter, 1.5)

    non_empty_missing = replace(
        base.params["edge_list"],
        weight=jnp.zeros((0,), dtype=jnp.float32),
        weight_storage="sign_from_receptor",
        weight_magnitude=None,
    )
    missing_model = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": non_empty_missing},
        static=dict(base.static),
    )
    with pytest.raises(ValueError, match="weight_magnitude"):
        _model_with_scalar_parameter(missing_model, parameter, 1.5)


def test_tune_batch_wires_record_v_and_record_sources(monkeypatch):
    import jaxfne._model_simulate as sim_mod
    from jaxfne._signals import _compute_metrics_batch

    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=16, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="laminar_probe", modes=["spikes", "V_m", "LFP"])
    )
    model = jtfne.construct(cfg)

    seen_flags: list[tuple[bool, bool]] = []
    orig_arrays = sim_mod._simulate_scalar_candidate_batch_arrays

    def spy_arrays(*args, **kwargs):
        seen_flags.append((kwargs.get("record_v", True), kwargs.get("record_sources", True)))
        return orig_arrays(*args, **kwargs)

    monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch_arrays", spy_arrays)

    # 1. group_rate_targets with record_sources=False: must keep record_v=True for nonfinite parity.
    obj_gr = jtfne.rate_targets(
        groups={"E": list(range(12)), "I": list(range(12, 16))},
        targets_hz={"E": 10.0, "I": 20.0},
    )
    sim_nosrc = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_sources=False)
    r_ser = model.tune(obj_gr, optimizer="RANDOM_SEARCH", steps=4, seed=3, simulation=sim_nosrc, parameter="drive_gain")
    seen_flags.clear()
    r_bat = model.tune(obj_gr, optimizer="RANDOM_SEARCH", steps=4, seed=3, simulation=sim_nosrc, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(True, False)]
    assert np.isclose(r_bat.best_score, r_ser.best_score, rtol=1e-6, atol=1e-6)

    # 2. group_rate_targets with record_sources=True: keeps both True.
    sim_src = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_sources=True)
    seen_flags.clear()
    r_bat_src = model.tune(obj_gr, optimizer="RANDOM_SEARCH", steps=4, seed=3, simulation=sim_src, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(True, True)]
    assert r_bat_src.summary["candidate_batch_mode"] == "jax_vmap"

    # 3. Generic rate-only metric: skips both record_v and record_sources.
    obj_rate = jtfne.objective().loss("rate", target=12.0, metric="spike_rate_hz_mean")
    r_ser_r = model.tune(obj_rate, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain")
    seen_flags.clear()
    r_bat_r = model.tune(obj_rate, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(False, False)]
    assert r_bat_r.summary["candidate_batch_mode"] == "jax_vmap"
    assert np.isclose(r_bat_r.best_score, r_ser_r.best_score, rtol=1e-6, atol=1e-6)

    # 4. Generic mean_V_m metric: keeps record_v=True, skips record_sources.
    obj_vm = jtfne.objective().loss("vm", target=-60.0, metric="mean_V_m")
    r_ser_v = model.tune(obj_vm, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain")
    seen_flags.clear()
    r_bat_v = model.tune(obj_vm, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(True, False)]
    assert r_bat_v.summary["candidate_batch_mode"] == "jax_vmap"
    assert np.isclose(r_bat_v.best_score, r_ser_v.best_score, rtol=1e-5, atol=1e-5)

    # 5. Generic field metric with record_fields=True: skips returned V_m and sources.
    sim_fld = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_fields=True, record_sources=True)
    obj_fld = jtfne.objective().loss("src_proxy", target=0.1, metric="source_proxy_abs_mean")
    r_ser_f = model.tune(obj_fld, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_fld, parameter="drive_gain")
    seen_flags.clear()
    r_bat_f = model.tune(obj_fld, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_fld, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(False, False)]
    assert r_bat_f.summary["candidate_batch_mode"] == "jax_vmap"
    assert np.isclose(r_bat_f.best_score, r_ser_f.best_score, rtol=1e-5, atol=1e-5)

    # 6. _compute_metrics_batch fails loudly when mean_V_m is requested without voltages_b.
    time_ms = jnp.arange(10, dtype=jnp.float32) * 0.2
    spikes_b = jnp.zeros((2, 10, 16), dtype=jnp.float32)
    with pytest.raises(ValueError, match="voltages_b"):
        _compute_metrics_batch(time_ms, None, spikes_b, None, frozenset({"mean_V_m"}))
