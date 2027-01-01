"""Regression tests for HIGH and MEDIUM guards in jaxfne.emitters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _shared_fixtures import MockNeuronsDataFrame
from jaxfne import emitters
from jaxfne.emitters import (
    DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE,
    EdgeList,
    SynapseLayer,
    _edge_tau_from_receptor_index,
    _rbd_restoring_term,
    _rbd_validate_delayed_init_state,
    _simulate_edge_recurrent_izhikevich_delayed,
    _validate_delayed_init_state,
    edge_delay_steps_from_ms,
    izhikevich_params_from_labels,
    make_edge_list_from_dense,
    resolve_edge_weight,
    simulate_dynamic_ei_coupling,
    simulate_edge_recurrent_izhikevich_activity_h_k_rbd,
    simulate_edge_recurrent_izhikevich_dynamic_h_k_recovery,
    simulate_edge_recurrent_izhikevich_hdp,
    simulate_edge_recurrent_izhikevich_homeostatic,
    simulate_edge_recurrent_izhikevich_owned_h_k_delayed,
    simulate_edge_recurrent_izhikevich_rbd,
    simulate_edge_recurrent_izhikevich_static_h_k_recovery,
    simulate_eig_izhikevich,
    simulate_multi_area_izhikevich,
    synaptic_current_tensor,
    synaptic_tensor_report,
)


def _simple_network(n: int = 3, delays=(0, 0)):
    labels = tuple(["E"] * (n - 1) + ["PV"])
    params = izhikevich_params_from_labels(labels, dtype="float32")
    pre = jnp.array([0, 1], dtype=jnp.int32)
    post = jnp.array([1, 2 if n > 2 else 0], dtype=jnp.int32)
    weight = jnp.array([1.0, -0.5], dtype=jnp.float32)
    receptor_index = jnp.array([0, 1], dtype=jnp.int32)
    tau_ms = jnp.array([2.0, 5.0], dtype=jnp.float32)
    delay_steps = jnp.array(delays, dtype=jnp.int32)
    edges = EdgeList(
        pre=pre,
        post=post,
        weight=weight,
        receptor_index=receptor_index,
        tau_ms=tau_ms,
        delay_steps=delay_steps,
    )
    return params, edges


def _delayed_init_state(n_neurons: int, n_edges: int, bufsize: int, offset: int = 0):
    return {
        "v": jnp.full((n_neurons,), -65.0, dtype=jnp.float32),
        "u": jnp.full((n_neurons,), -13.0, dtype=jnp.float32),
        "prev_spikes": jnp.zeros((n_neurons,), dtype=jnp.float32),
        "syn_state": jnp.zeros((n_edges,), dtype=jnp.float32),
        "delay_state": jnp.zeros((bufsize, n_neurons), dtype=jnp.float32),
        "continuation_step_offset": jnp.asarray(offset, dtype=jnp.int32),
    }


def _edge_dict(**overrides):
    base = {
        "backend": "edge_list_recurrent_v0.0.9",
        "n_edges": 2,
        "pre": jnp.array([0, 1], dtype=jnp.int32),
        "post": jnp.array([1, 0], dtype=jnp.int32),
        "weight": jnp.array([1.0, -0.5], dtype=jnp.float32),
        "receptor_index_arr": jnp.array([0, 1], dtype=jnp.int32),
        "tau_ms": jnp.array([2.0, 5.0], dtype=jnp.float32),
        "delay_steps": jnp.array([0, 0], dtype=jnp.int32),
    }
    base.update(overrides)
    return base


# --- H1 & M7: JIT-safe delayed init_state validation & RBD continuation ---


def test_h1_validate_delayed_init_state_rejects_bad_shapes():
    good = _delayed_init_state(n_neurons=3, n_edges=2, bufsize=4)
    _validate_delayed_init_state(good, bufsize=4, n_neurons=3, n_edges=2)

    bad_delay = dict(good, delay_state=jnp.zeros((2, 3), dtype=jnp.float32))
    with pytest.raises(ValueError, match="delay_state must have shape"):
        _validate_delayed_init_state(bad_delay, bufsize=4, n_neurons=3, n_edges=2)

    bad_syn = dict(good, syn_state=jnp.zeros((5,), dtype=jnp.float32))
    with pytest.raises(ValueError, match="syn_state must have shape"):
        _validate_delayed_init_state(bad_syn, bufsize=4, n_neurons=3, n_edges=2)


def test_h1_m7_rbd_validate_and_simulate_under_jit():
    params, edges = _simple_network(n=3, delays=(2, 1))
    bufsize = 3
    init_state = _delayed_init_state(n_neurons=3, n_edges=2, bufsize=bufsize, offset=5)

    def check_fn(st):
        _rbd_validate_delayed_init_state(st, bufsize=bufsize, n_neurons=3, n_edges=2)
        return st["syn_state"]

    out = jax.jit(check_fn)(init_state)
    assert out.shape == (2,)

    bad_state = dict(init_state, delay_state=jnp.zeros((1, 3), dtype=jnp.float32))
    with pytest.raises(ValueError, match="delay_state must have shape"):
        jax.jit(check_fn)(bad_state)

    @jax.jit
    def run_delayed(st):
        v, s, _, final = simulate_edge_recurrent_izhikevich_rbd(
            params, edges, 4, 0.5, jax.random.PRNGKey(0), init_state=st
        )
        return v, s, final["continuation_step_offset"]

    v, s, off = run_delayed(init_state)
    assert v.shape == (4, 3)
    assert np.all(np.isfinite(v))
    assert int(off) == 9

    _, edges_nd = _simple_network(n=3, delays=(0, 0))

    @jax.jit
    def run_nodelay(st):
        v, _, _, final = simulate_edge_recurrent_izhikevich_rbd(
            params, edges_nd, 3, 0.5, jax.random.PRNGKey(1), init_state=st
        )
        return v, final["continuation_step_offset"]

    v_nd, off_nd = run_nodelay(init_state)
    assert v_nd.shape == (3, 3)
    assert int(off_nd) == 8


# --- H2: recording subsets with enable_boundary_stabilization=True ---


def test_h2_boundary_stabilization_applies_record_subsets():
    params, edges = _simple_network(n=3, delays=(0, 0))
    _, _, _, diag = simulate_edge_recurrent_izhikevich_hdp(
        params,
        edges,
        5,
        0.5,
        jax.random.PRNGKey(0),
        enable_boundary_stabilization=True,
        record_h_subset=jnp.array([0, 2], dtype=jnp.int32),
        record_w_subset=jnp.array([1], dtype=jnp.int32),
        record_weight_trace=True,
    )
    assert diag["H_trace"].shape == (5, 2)
    assert diag["w_trace"].shape == (5, 1)

    _, _, _, diag_no_w = simulate_edge_recurrent_izhikevich_hdp(
        params,
        edges,
        5,
        0.5,
        jax.random.PRNGKey(0),
        enable_boundary_stabilization=True,
        record_h_subset=jnp.array([1], dtype=jnp.int32),
        record_weight_trace=False,
    )
    assert diag_no_w["H_trace"].shape == (5, 1)
    assert diag_no_w["w_trace"] is None


# --- H3: eager hdp_rule validation ---


@pytest.mark.parametrize("enable_bs", [False, True])
def test_h3_hdp_rejects_unknown_hdp_rule_eagerly(enable_bs):
    params, edges = _simple_network(n=3)
    with pytest.raises(ValueError, match="Unknown hdp_rule"):
        simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            3,
            0.5,
            jax.random.PRNGKey(0),
            enable_boundary_stabilization=enable_bs,
            hdp_rule="not_a_rule",
        )


@pytest.mark.parametrize(
    "h_state_locality,enable_bs,hdp_rule",
    [
        ("node", False, "population_vector_restoring"),
        ("node", True, "population_vector_restoring"),
        ("population", True, "population_vector_restoring"),
        (None, True, "population_vector_restoring"),
        ("population", False, "not_a_rule"),
    ],
)
def test_h3_hdp_population_rule_locality_and_boundary_guards(
    h_state_locality, enable_bs, hdp_rule
):
    params, edges = _simple_network(n=3)
    with pytest.raises(ValueError, match="Unknown hdp_rule"):
        simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            3,
            0.5,
            jax.random.PRNGKey(0),
            h_state_locality=h_state_locality,
            enable_boundary_stabilization=enable_bs,
            hdp_rule=hdp_rule,
        )


# --- H4 & M3: boundary stabilization guards ---


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"H_min": 0.2}, "H_min"),
        ({"H_max": 8.0}, "H_max"),
        ({"beta": 0.1}, "beta"),
        ({"beta": True}, "beta"),
        ({"beta": False}, "beta"),
        ({"h_state_dim": 2}, "h_state_dim"),
    ],
)
def test_h4_m3_boundary_stabilization_rejects_unsupported_args(kwargs, match):
    params, edges = _simple_network(n=3)
    with pytest.raises(ValueError, match=match):
        simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            3,
            0.5,
            jax.random.PRNGKey(0),
            enable_boundary_stabilization=True,
            **kwargs,
        )


# --- H5: simulate_multi_area_izhikevich preserves neuron order ---


def test_h5_multi_area_preserves_neuron_order(monkeypatch):
    seen = {}

    def fake_kernel(params, **kwargs):
        seen["labels"] = params.labels
        seen["layer_labels"] = params.layer_labels
        seen["W"] = np.asarray(params.W)
        return None, None, None

    monkeypatch.setattr(emitters, "simulate_eig_izhikevich", fake_kernel)
    cell_types = ["PV", "E", "SST", "E", "VIP"]
    layers = ["L2/3", "L4", "L5", "L6", "L1"]
    neurons = MockNeuronsDataFrame(
        n=5,
        areas=["V1"] * 5,
        layers=layers,
        cell_types=cell_types,
    )
    W = np.full((5, 5), 2.0, dtype=np.float32)
    simulate_multi_area_izhikevich(
        neurons, np.zeros((5, 3), dtype=np.float32), W, n_steps=4, seed=0
    )
    assert seen["labels"] == tuple(cell_types)
    assert seen["layer_labels"] == tuple(layers)
    np.testing.assert_allclose(seen["W"], 0.2, rtol=1e-6)


# --- H6: DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE["I"] alias ---


def test_h6_default_hdp_size_scale_includes_i_alias():
    assert "I" in DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE
    assert DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE["I"] == DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE["VIP"]


# --- H7: edge_delay_steps_from_ms guards ---


@pytest.mark.parametrize(
    "delay_ms,dt_ms",
    [
        (1.0, True),
        (True, 1.0),
        (np.array([True, False]), 1.0),
        (1.0, np.inf),
        (1.0, np.nan),
        (np.inf, 1.0),
        (np.nan, 1.0),
        (1e12, 1.0),
    ],
)
def test_h7_edge_delay_steps_from_ms_rejects_bad_inputs(delay_ms, dt_ms):
    with pytest.raises(ValueError):
        edge_delay_steps_from_ms(delay_ms, dt_ms)


# --- M1: n_steps=0 continuation_step_offset ---


def test_m1_zero_steps_continuation_step_offset():
    params, edges = _simple_network(n=3, delays=(2, 1))
    init_state = _delayed_init_state(n_neurons=3, n_edges=2, bufsize=3, offset=7)

    _, _, _, d_base = _simulate_edge_recurrent_izhikevich_delayed(
        params, edges, 0, 0.5, jax.random.PRNGKey(0), init_state=init_state
    )
    assert int(d_base["continuation_step_offset"]) == 7

    owner = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    h_k0 = jnp.ones((3,), dtype=jnp.float32)
    _, _, _, d_owned = simulate_edge_recurrent_izhikevich_owned_h_k_delayed(
        params,
        edges,
        0,
        0.5,
        jax.random.PRNGKey(0),
        h_k0=h_k0,
        owner_mask=owner,
        init_state=init_state,
    )
    assert int(d_owned["continuation_step_offset"]) == 7

    _, _, _, d_hdp = simulate_edge_recurrent_izhikevich_hdp(
        params, edges, 0, 0.5, jax.random.PRNGKey(0), init_state=init_state
    )
    assert int(d_hdp["continuation_step_offset"]) == 7

    _, _, _, d_hdp_bs = simulate_edge_recurrent_izhikevich_hdp(
        params,
        edges,
        0,
        0.5,
        jax.random.PRNGKey(0),
        enable_boundary_stabilization=True,
        init_state=init_state,
    )
    assert int(d_hdp_bs["continuation_step_offset"]) == 7


# --- M2: _rbd_restoring_term f2 double-where AD guard ---


def test_m2_rbd_f2_grad_no_nan_leak():
    def f(H):
        return _rbd_restoring_term("f2", H, jdtype=jnp.float32).sum()

    g_pos = jax.grad(f)(jnp.array([1.0, 2.0], dtype=jnp.float32))
    np.testing.assert_allclose(g_pos, [-1.0, -0.25], rtol=1e-6)

    g_zero = jax.grad(f)(jnp.array([1.0, 0.0], dtype=jnp.float32))
    assert np.all(np.isfinite(g_zero))
    np.testing.assert_allclose(g_zero, [-1.0, 0.0], rtol=1e-6)

    g_neg = jax.grad(f)(jnp.array([1.0, -2.0], dtype=jnp.float32))
    assert np.all(np.isfinite(g_neg))
    np.testing.assert_allclose(g_neg, [-1.0, 0.0], rtol=1e-6)


# --- M4: has_plastic_weights cancels-to-zero and tracer guard ---


def test_m4_has_plastic_weights_detects_canceling_and_rejects_tracer():
    params, edges = _simple_network(n=3)
    init_state = {
        "v": params.v0,
        "u": params.u0,
        "prev_spikes": jnp.zeros((3,), dtype=jnp.float32),
        "syn_state": jnp.zeros((2,), dtype=jnp.float32),
        "H_final": jnp.array([1.0, 2.0, 0.5], dtype=jnp.float32),
    }
    _, _, _, diag_zero = simulate_edge_recurrent_izhikevich_hdp(
        params,
        edges,
        4,
        0.5,
        jax.random.PRNGKey(0),
        init_state=init_state,
        alpha=0.5,
        K_HDP=jnp.array([0.0, 0.0], dtype=jnp.float32),
    )
    _, _, _, diag = simulate_edge_recurrent_izhikevich_hdp(
        params,
        edges,
        4,
        0.5,
        jax.random.PRNGKey(0),
        init_state=init_state,
        alpha=0.5,
        K_HDP=jnp.array([1.0, -1.0], dtype=jnp.float32),
    )
    assert np.all(np.isfinite(diag["w_final"]))
    assert not np.allclose(diag["w_final"], diag_zero["w_final"])
    assert not np.allclose(diag["w_final"], edges.weight)

    with pytest.raises(ValueError, match="concrete K_HDP and K_w_ctrl"):
        jax.jit(
            lambda k: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, 2, 0.5, jax.random.PRNGKey(0), K_HDP=k
            )[0]
        )(jnp.float32(1.0))


# --- M5: delayed HDP step_indices length and missing delay_state ---


def test_m5_delayed_hdp_validates_step_indices_and_init_state():
    params, edges = _simple_network(n=3, delays=(2, 1))
    with pytest.raises(ValueError, match="step_indices must have shape"):
        simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            4,
            0.5,
            jax.random.PRNGKey(0),
            step_indices=jnp.arange(2, dtype=jnp.int32),
        )

    incomplete = {
        "v": jnp.full((3,), -65.0, dtype=jnp.float32),
        "u": jnp.full((3,), -13.0, dtype=jnp.float32),
        "prev_spikes": jnp.zeros((3,), dtype=jnp.float32),
        "syn_state": jnp.zeros((2,), dtype=jnp.float32),
    }
    with pytest.raises(ValueError, match="delay_state"):
        simulate_edge_recurrent_izhikevich_hdp(
            params, edges, 3, 0.5, jax.random.PRNGKey(0), init_state=incomplete
        )

    with_offset = {
        **incomplete,
        "H_final": jnp.ones((3,), dtype=jnp.float32),
        "continuation_step_offset": jnp.asarray(1, dtype=jnp.int32),
    }
    with pytest.raises(ValueError, match="delay_state"):
        simulate_edge_recurrent_izhikevich_hdp(
            params, edges, 3, 0.5, jax.random.PRNGKey(0), init_state=with_offset
        )

    bad_delay_with_hw = {
        **incomplete,
        "H_final": jnp.ones((3,), dtype=jnp.float32),
        "delay_state": jnp.zeros((1, 3), dtype=jnp.float32),
    }
    with pytest.raises(ValueError, match="delay_state must have shape"):
        simulate_edge_recurrent_izhikevich_hdp(
            params, edges, 3, 0.5, jax.random.PRNGKey(0), init_state=bad_delay_with_hw
        )

    partial_hw = {
        **incomplete,
        "H_final": jnp.zeros((3,), dtype=jnp.float32),
        "w_final": jnp.full((2,), 0.25, dtype=jnp.float32),
    }
    _, _, _, diag = jax.jit(
        lambda st: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            3,
            0.5,
            jax.random.PRNGKey(0),
            K_HDP=0.0,
            K_w_ctrl=0.0,
            init_state=st,
        )
    )(partial_hw)
    assert np.all(np.asarray(diag["H_trace"])[0] < 0.5)
    assert np.allclose(np.asarray(diag["w_final"]), 0.25)


# --- M6: weight_storage validation ---


def test_m6_weight_storage_validation():
    with pytest.raises(ValueError, match="weight_storage"):
        EdgeList.from_dict(_edge_dict(weight_storage="unknown", weight=jnp.zeros((0,))))

    with pytest.raises(ValueError, match="weight_magnitude"):
        EdgeList.from_dict(
            _edge_dict(
                weight_storage="sign_from_receptor",
                weight=jnp.zeros((0,), dtype=jnp.float32),
                weight_magnitude=None,
            )
        )

    _, edges = _simple_network(n=3)
    bad = EdgeList(
        pre=edges.pre,
        post=edges.post,
        weight=edges.weight,
        receptor_index=edges.receptor_index,
        tau_ms=edges.tau_ms,
        weight_storage="bogus_mode",
    )
    with pytest.raises(ValueError, match="weight_storage"):
        resolve_edge_weight(bad, jnp.float32)


# --- M8: net_m dt_ms guard ---


@pytest.mark.parametrize("bad_dt", [True, "bad", np.nan, np.inf])
def test_m8_net_m_rejects_bad_dt_ms(bad_dt):
    params, _ = _simple_network(n=3)
    with pytest.raises(ValueError):
        simulate_eig_izhikevich(
            params, 2, bad_dt, jax.random.PRNGKey(0), update_order="net_m"
        )


# --- M9/M10: NaN/inf/non-positive parameter guards ---


def test_m9_m10_nonfinite_and_nonpositive_guards():
    params, edges = _simple_network(n=3)
    key = jax.random.PRNGKey(0)
    ones = jnp.ones((3,), dtype=jnp.float32)

    with pytest.raises(ValueError, match="H_K"):
        simulate_edge_recurrent_izhikevich_static_h_k_recovery(
            params, edges, 2, 0.5, key, h_k=jnp.array([1.0, jnp.nan, 1.0])
        )

    with pytest.raises(ValueError, match="tau_k_ms"):
        simulate_edge_recurrent_izhikevich_dynamic_h_k_recovery(
            params, edges, 2, 0.5, key, h_k0=ones, tau_k_ms=np.nan
        )
    with pytest.raises(ValueError, match="H_K"):
        simulate_edge_recurrent_izhikevich_dynamic_h_k_recovery(
            params, edges, 2, 0.5, key, h_k0=jnp.array([1.0, jnp.nan, 1.0]), tau_k_ms=10.0
        )

    with pytest.raises(ValueError, match="tau_k_ms"):
        simulate_edge_recurrent_izhikevich_owned_h_k_delayed(
            params, edges, 2, 0.5, key, h_k0=ones, owner_mask=ones, tau_k_ms=np.nan, dynamic=True
        )

    with pytest.raises(ValueError, match="tau_a_ms|tau_k_ms"):
        simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
            params, edges, 2, 0.5, key, h_k0=ones, tau_a_ms=np.nan, tau_k_ms=10.0, kappa_ak=0.0
        )
    with pytest.raises(ValueError, match="tau_k_ms"):
        jax.jit(
            lambda ta: simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
                params, edges, 2, 0.5, key, h_k0=ones, tau_a_ms=ta, tau_k_ms=np.nan, kappa_ak=0.0
            )[0]
        )(jnp.float32(10.0))
    with pytest.raises(ValueError, match="tau_a_ms"):
        jax.jit(
            lambda tk: simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
                params, edges, 2, 0.5, key, h_k0=ones, tau_a_ms=0.0, tau_k_ms=tk, kappa_ak=0.0
            )[0]
        )(jnp.float32(10.0))
    with pytest.raises(ValueError, match="H_A"):
        simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
            params,
            edges,
            2,
            0.5,
            key,
            h_a0=jnp.array([0.0, jnp.nan, 0.0]),
            h_k0=ones,
            tau_a_ms=10.0,
            tau_k_ms=10.0,
            kappa_ak=0.0,
        )

    with pytest.raises(ValueError, match="tau_h_ms"):
        simulate_edge_recurrent_izhikevich_rbd(params, edges, 2, 0.5, key, tau_h_ms=np.nan)
    with pytest.raises(ValueError, match="i_ref"):
        simulate_edge_recurrent_izhikevich_rbd(params, edges, 2, 0.5, key, i_ref=np.nan)
    with pytest.raises(ValueError, match="H>0"):
        simulate_edge_recurrent_izhikevich_rbd(
            params,
            edges,
            2,
            0.5,
            key,
            rbd_family="f2",
            init_state={"H": jnp.array([1.0, jnp.nan, 1.0])},
        )

    with pytest.raises(ValueError, match="tau_r_ms"):
        simulate_edge_recurrent_izhikevich_homeostatic(params, edges, 2, 0.5, key, tau_r_ms=0.0)
    with pytest.raises(ValueError, match="eta"):
        simulate_edge_recurrent_izhikevich_homeostatic(params, edges, 2, 0.5, key, eta=np.nan)
    with pytest.raises(ValueError, match="eta"):
        simulate_edge_recurrent_izhikevich_homeostatic(params, edges, 2, 0.5, key, eta=True)
    with pytest.raises(ValueError, match="w_min"):
        simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, 2, 0.5, key, eta=0.1, w_min=np.nan
        )
    with pytest.raises(ValueError, match="w_max"):
        jax.jit(
            lambda wlo: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, 2, 0.5, key, eta=0.1, w_min=wlo, w_max=np.nan
            )[0]
        )(jnp.float32(-1.0))
    with pytest.raises(ValueError, match="tau_x_ms"):
        simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, 2, 0.5, key, eta=0.1, tau_x_ms=np.nan
        )

    with pytest.raises(ValueError, match="tau_0_ms"):
        simulate_edge_recurrent_izhikevich_hdp(params, edges, 2, 0.5, key, tau_0_ms=0.0)

    with pytest.raises(ValueError, match="tau_ms"):
        synaptic_current_tensor(jnp.zeros((2, 2)), jnp.array([1.0, 0.0]), dt_ms=0.5)
    with pytest.raises(ValueError, match="dt_ms"):
        synaptic_current_tensor(jnp.zeros((2, 2)), jnp.array([1.0, 2.0]), dt_ms=-0.5)

    p2 = izhikevich_params_from_labels(("E", "PV"), dtype="float32")
    with pytest.raises(ValueError, match="tau_syn"):
        simulate_dynamic_ei_coupling(p2, 2, 0.5, key, tau_syn_e_ms=0.0)
    with pytest.raises(ValueError, match="dt_ms"):
        simulate_dynamic_ei_coupling(p2, 2, np.nan, key)

    with pytest.raises(ValueError, match="tau_ms"):
        SynapseLayer(2, jnp.zeros((2, 2)), tau_ms=0.0)
    with pytest.raises(ValueError, match="tau_ms"):
        SynapseLayer(2, jnp.zeros((2, 2)), tau_ms=True)


# --- M11: synaptic_tensor_report empty tau_ms ---


def test_m11_synaptic_tensor_report_empty():
    rep = synaptic_tensor_report(jnp.array([], dtype=jnp.float32))
    assert rep["tau_ms_mean"] is None
    assert rep["tau_ms_min"] is None
    assert rep["tau_ms_max"] is None


# --- M12: simulate_dynamic_ei_coupling requires n_neurons == 2 ---


def test_m12_dynamic_ei_coupling_rejects_wrong_neuron_count():
    p3 = izhikevich_params_from_labels(("E", "E", "PV"), dtype="float32")
    with pytest.raises(ValueError, match="n_neurons=2"):
        simulate_dynamic_ei_coupling(p3, 2, 0.5, jax.random.PRNGKey(0))


# --- M13: make_edge_list_from_dense ndim == 2 ---


def test_m13_make_edge_list_from_dense_rejects_non_2d():
    with pytest.raises(ValueError, match="2D"):
        make_edge_list_from_dense(np.ones((3,)))
    with pytest.raises(ValueError, match="2D"):
        make_edge_list_from_dense(np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="2D"):
        jax.jit(lambda w: make_edge_list_from_dense(w).weight)(jnp.ones((3,)))


# --- M14: _edge_tau_from_receptor_index bounds ---


@pytest.mark.parametrize("bad_idx", [[-1], [4], [0, 9]])
def test_m14_edge_tau_from_receptor_index_rejects_out_of_bounds(bad_idx):
    with pytest.raises(ValueError, match="receptor_index"):
        _edge_tau_from_receptor_index(jnp.array(bad_idx, dtype=jnp.int32))
