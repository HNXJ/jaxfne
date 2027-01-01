"""Regression tests for compact tau_storage and delay_storage fixes (Lane B46-J)."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._model import Model
from jaxfne.emitters import (
    EdgeList,
    resolve_edge_delay_steps,
    resolve_edge_tau_ms,
    sign_only_tau_exc_ms,
    sign_only_tau_inh_ms,
)
from jaxfne.h4_matrix import loop_return_time_ms
from jaxfne.neuronal_tensor import _apply_velocity_delays_izhi
import importlib

from jaxfne.vis.visualize import _edge_info, _panel_connectivity, _panel_parameter_summary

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
