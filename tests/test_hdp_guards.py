"""Tests of hdp guards, merged from 6 files; each part starts with its old file name."""
from __future__ import annotations

import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _shared_fixtures import MockNeuronsDataFrame

import jaxfne.hdp_rules_pkpd  # noqa: F401  (registers pkpd_modulation)
from jaxfne import emitters, hdp_rules_pcl
from jaxfne import hdp_network as hn
from jaxfne._hdp_registrable_kernel import (
    simulate_edge_recurrent_izhikevich_hdp_registered as sim,
)
from jaxfne.emitters import (
    DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE,
    EdgeList,
    IzhikevichParams,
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
from jaxfne.hdp_rule import (
    HDPRuleContext,
    HDPRuleDescriptor,
    HDPRuleUpdate,
    _trace_decay_dH,
    _trace_tau,
    apply_registered_rule_update,
    check_hdp_rule_params,
    get_hdp_rule,
    list_registered_hdp_rules,
    register_hdp_rule,
    superpose_hdp_rules,
)
from jaxfne.hdp_rules_ephaptic import (
    EPHAPTIC_RULE_NAME,
    ephaptic_field,
    ephaptic_rule_params,
)
from jaxfne.hdp_rules_multiscale import register_macro_bridge_rule
from jaxfne.istdp_vogels2011 import (
    ISTDP_RULE_NAME,
    istdp_plasticity_mask,
    resolve_istdp_params,
)
from jaxfne.multiscale.mechanisms import CustomPopulationSpec
from jaxfne.multiscale.pkpd import (
    CompartmentPKParams,
    hill_occupancy,
    step_compartment_pk,
    validate_pk_params,
)
from jaxfne.plasticity import STDPPlasticityConfig, stdp_weight_update
from jaxfne.stimulus import triangular_drive

# --- emitters_guards_hdp ---
# Regression tests for HIGH and MEDIUM guards in jaxfne.emitters.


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


# --- hdp_net_rule_guards ---
# Regression guards for hdp_network and hdp_rule validation and numerics.


def _dummy_ctx(
    *,
    H: jnp.ndarray,
    aux: jnp.ndarray | None = None,
    dt: float | jnp.ndarray = 1.0,
    dt_ms: float | None = None,
    rule_params: dict | None = None,
    spikes: jnp.ndarray | None = None,
) -> HDPRuleContext:
    n = int(H.shape[0])
    spk = jnp.zeros((n,), dtype=H.dtype) if spikes is None else spikes
    aux_arr = jnp.zeros((0,), dtype=H.dtype) if aux is None else aux
    return HDPRuleContext(
        H=H,
        aux=aux_arr,
        v=jnp.zeros((n,), dtype=H.dtype),
        u=jnp.zeros((n,), dtype=H.dtype),
        spikes=spk,
        prev_spikes=jnp.zeros((n,), dtype=H.dtype),
        syn_state=jnp.zeros((1,), dtype=H.dtype),
        w=jnp.array([1.0], dtype=H.dtype),
        pre=jnp.array([0], dtype=jnp.int32),
        post=jnp.array([1], dtype=jnp.int32),
        exc_mask=jnp.array([True]),
        dt=jnp.asarray(dt, dtype=H.dtype),
        n_neurons=n,
        rule_params={} if rule_params is None else rule_params,
        key=jax.random.PRNGKey(0),
        pre_sp=None,
        dt_ms=dt_ms,
    )


def _ensure_rule(name: str, descriptor: HDPRuleDescriptor, step_fn) -> None:
    if name not in list_registered_hdp_rules():
        register_hdp_rule(descriptor, step_fn)


# --- hdp_network.run rejects hdp_rule_params ---------------------------------
def test_hdp_network_run_rejects_hdp_rule_params():
    cfg = hn.HDPColumnConfig(n_neurons=8, duration_ms=4.0, dt_ms=0.5, seed=1)
    model = hn.build_model(cfg)
    with pytest.raises(ValueError, match="hdp_rule_params"):
        hn.run(
            model,
            cfg,
            4.0,
            1,
            hdp_kwargs={"hdp_rule_params": {"k_h": 0.1}},
        )


# --- disable_plasticity whitelists legacy rules & rejects typos --------------
@pytest.mark.parametrize("rule", ("signed_linear", "signed_quadratic", "hebbian_product"))
def test_disable_plasticity_accepts_legacy_rules(rule):
    out = hn.disable_plasticity({"hdp_rule": rule, "K_HDP": 0.2, "K_w_ctrl": 0.01})
    assert out["K_HDP"] == 0.0
    assert out["K_w_ctrl"] == 0.0
    assert out["hdp_rule"] == rule


@pytest.mark.parametrize("bad_rule", ("signed_linera", "no_such_hdp_rule"))
def test_disable_plasticity_rejects_unknown_rule_name(bad_rule):
    with pytest.raises(ValueError, match=bad_rule):
        hn.disable_plasticity({"hdp_rule": bad_rule, "K_HDP": 0.2})


# --- projection_mask / pin_projection_weights / _validated_mask --------------
def test_projection_mask_rejects_non_1d_include():
    with pytest.raises(ValueError, match="1-D"):
        hn.projection_mask(4, [[0, 1]])


@pytest.mark.parametrize(
    "bad_include",
    ([0.5, 1.0], [0.0, 1.0], [True, False], np.array([], dtype=bool)),
)
def test_projection_mask_rejects_non_integer_include(bad_include):
    with pytest.raises(ValueError, match="integer dtype"):
        hn.projection_mask(4, bad_include)


def test_projection_mask_accepts_empty_list():
    mask = hn.projection_mask(3, [])
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [False, False, False])


@pytest.mark.parametrize("bad_val", (float("nan"), float("inf"), float("-inf")))
def test_pin_projection_weights_rejects_nonfinite_mask(bad_val):
    with pytest.raises(ValueError, match="finite"):
        hn.pin_projection_weights(jnp.array([0.1, 0.2]), [1.0, bad_val], 0.5)


def test_pin_projection_weights_uses_half_threshold():
    pinned = hn.pin_projection_weights(
        jnp.array([0.1, 0.2, 0.3]), [0.2, 0.8, 0.5], 0.9
    )
    np.testing.assert_array_equal(
        np.asarray(pinned), np.array([0.9, 0.2, 0.9], dtype=np.float32)
    )


def test_validated_mask_normalizes_with_half_threshold():
    dis = hn.disable_plasticity({"K_HDP": 0.1}, mask=[0.2, 0.8, 0.5])
    np.testing.assert_array_equal(
        np.asarray(dis["plasticity_mask"]), np.array([0.0, 1.0, 0.0])
    )
    clp = hn.clamp_plasticity({"K_HDP": 0.1}, mask=[0.2, 0.8, 0.5], value=0.4)
    np.testing.assert_array_equal(
        np.asarray(clp["plasticity_mask"]), np.array([0.0, 1.0, 0.0])
    )


# --- trace rules: traced tau, traced dt with dt_ms, invalid tau --------------
@pytest.mark.parametrize(
    ("rule_name", "param_key", "h_shape"),
    (
        ("trace_ltp", "tau_plus", (2,)),
        ("trace_ltd", "tau_minus", (2,)),
        ("trace_stdp", "tau_plus", (2, 2)),
        ("trace_stdp", "tau_minus", (2, 2)),
    ),
)
def test_trace_rules_grad_wrt_tau(rule_name, param_key, h_shape):
    _, step_fn = get_hdp_rule(rule_name)

    def loss(tau):
        ctx = _dummy_ctx(
            H=jnp.ones(h_shape, dtype=jnp.float32),
            dt=1.0,
            dt_ms=1.0,
            rule_params={param_key: tau},
        )
        return jnp.sum(step_fn(ctx).dH)

    grad = jax.grad(loss)(jnp.asarray(17.0, dtype=jnp.float32))
    assert bool(jnp.isfinite(grad))
    assert float(jnp.abs(grad)) > 0.0


@pytest.mark.parametrize(
    ("rule_name", "param_key", "h_shape"),
    (
        ("trace_ltp", "tau_plus", (2,)),
        ("trace_ltd", "tau_minus", (2,)),
        ("trace_stdp", "tau_plus", (2, 2)),
    ),
)
@pytest.mark.parametrize("bad_tau", (0.0, -5.0, float("nan"), float("inf")))
def test_trace_rules_reject_invalid_concrete_tau(rule_name, param_key, h_shape, bad_tau):
    _, step_fn = get_hdp_rule(rule_name)
    ctx = _dummy_ctx(H=jnp.ones(h_shape, dtype=jnp.float32), rule_params={param_key: bad_tau})
    with pytest.raises(ValueError, match="finite and > 0"):
        step_fn(ctx)


def test_trace_decay_grad_wrt_dt_preserved_when_dt_ms_set():
    h = jnp.array([1.0, 2.0], dtype=jnp.float32)
    spk = jnp.array([0.0, 0.0], dtype=jnp.float32)

    def loss_with_dt_ms(dt):
        return jnp.sum(_trace_decay_dH(h, spk, dt, 10.0, dt_ms=1.0))

    def loss_no_dt_ms(dt):
        return jnp.sum(_trace_decay_dH(h, spk, dt, 10.0, dt_ms=None))

    g_with = jax.grad(loss_with_dt_ms)(jnp.asarray(1.0, dtype=jnp.float32))
    g_without = jax.grad(loss_no_dt_ms)(jnp.asarray(1.0, dtype=jnp.float32))
    assert bool(jnp.isfinite(g_with))
    assert float(jnp.abs(g_with)) > 0.0
    np.testing.assert_allclose(np.asarray(g_with), np.asarray(g_without), rtol=1e-5, atol=1e-7)

    # Finite-diff vs jax.grad at both dt == dt_ms and dt != dt_ms.
    eps = 1e-3
    for dt_val in (1.0, 2.5):
        dt0 = jnp.asarray(dt_val, dtype=jnp.float32)
        g_ad = float(jax.grad(loss_with_dt_ms)(dt0))
        fd = float(
            (loss_with_dt_ms(jnp.asarray(dt_val + eps, dtype=jnp.float32))
             - loss_with_dt_ms(jnp.asarray(dt_val - eps, dtype=jnp.float32)))
            / (2.0 * eps)
        )
        np.testing.assert_allclose(g_ad, fd, rtol=1e-3, atol=1e-5)


def test_trace_decay_jit_and_vmap_respect_dt_when_not_dt_ms():
    h = jnp.array([1.0, 2.0], dtype=jnp.float32)
    spk = jnp.array([0.0, 1.0], dtype=jnp.float32)
    tau = 10.0
    dts = jnp.array([0.5, 1.0, 2.5], dtype=jnp.float32)

    got_jit = jax.jit(lambda dt: _trace_decay_dH(h, spk, dt, tau, dt_ms=1.0))(
        jnp.asarray(2.5, dtype=jnp.float32)
    )
    ref_jit = _trace_decay_dH(h, spk, jnp.asarray(2.5, dtype=jnp.float32), tau, dt_ms=None)
    np.testing.assert_allclose(np.asarray(got_jit), np.asarray(ref_jit), rtol=0.0, atol=0.0)

    got_vmap = jax.vmap(lambda dt: _trace_decay_dH(h, spk, dt, tau, dt_ms=1.0))(dts)
    ref_vmap = jax.vmap(lambda dt: _trace_decay_dH(h, spk, dt, tau, dt_ms=None))(dts)
    # Off-nominal dt values must match jnp.expm1(-dt / tau) exactly.
    np.testing.assert_allclose(np.asarray(got_vmap[0]), np.asarray(ref_vmap[0]), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(got_vmap[2]), np.asarray(ref_vmap[2]), rtol=0.0, atol=0.0)
    # Nominal dt == dt_ms stays within 1 float32 ulp of jnp.expm1.
    np.testing.assert_allclose(np.asarray(got_vmap[1]), np.asarray(ref_vmap[1]), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "bad_tau",
    (1e40, 1e-50, True, np.bool_(True), np.array(True), 10**400),
)
def test_trace_tau_rejects_float32_overflow_underflow_and_bool(bad_tau):
    with pytest.raises(ValueError, match="finite and > 0"):
        _trace_tau(bad_tau, jnp.float32, "tau_plus")


def test_trace_ltp_dt_zero_finite():
    _, step_fn = get_hdp_rule("trace_ltp")
    ctx = _dummy_ctx(
        H=jnp.array([1.0, 0.5], dtype=jnp.float32),
        dt=0.0,
        spikes=jnp.array([1.0, 1.0], dtype=jnp.float32),
    )
    upd = step_fn(ctx)
    assert bool(jnp.all(jnp.isfinite(upd.dH)))
    assert bool(jnp.all(jnp.isfinite(upd.d_theta["edge_weight"])))


# --- superpose_hdp_rules & check_hdp_rule_params -----------------------------
def test_superpose_rejects_component_undeclared_theta_target():
    _ensure_rule(
        "guard_sup_w_only_bad",
        HDPRuleDescriptor(name="guard_sup_w_only_bad", theta_targets=("edge_weight",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            d_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    _ensure_rule(
        "guard_sup_b_only",
        HDPRuleDescriptor(name="guard_sup_b_only", theta_targets=("drive_bias",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            d_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    if "guard_sup_undecl_pair" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_undecl_pair", ["guard_sup_w_only_bad", "guard_sup_b_only"])
    _, step_fn = get_hdp_rule("guard_sup_undecl_pair")
    ctx = _dummy_ctx(H=jnp.ones((2, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match="guard_sup_w_only_bad.*undeclared.*drive_bias"):
        step_fn(ctx)


def test_superpose_rejects_component_undeclared_j_theta_target():
    _ensure_rule(
        "guard_sup_jw_bad",
        HDPRuleDescriptor(name="guard_sup_jw_bad", theta_targets=("edge_weight",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            j_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    _ensure_rule(
        "guard_sup_b_only",
        HDPRuleDescriptor(name="guard_sup_b_only", theta_targets=("drive_bias",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            d_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    if "guard_sup_undecl_j_pair" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_undecl_j_pair", ["guard_sup_jw_bad", "guard_sup_b_only"])
    _, step_fn = get_hdp_rule("guard_sup_undecl_j_pair")
    ctx = _dummy_ctx(H=jnp.ones((2, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match="guard_sup_jw_bad.*undeclared.*drive_bias"):
        step_fn(ctx)


def test_superpose_rejects_component_wrong_jH_size():
    _ensure_rule(
        "guard_sup_bad_jh",
        HDPRuleDescriptor(name="guard_sup_bad_jh"),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            jH=jnp.zeros((1,), dtype=ctx.H.dtype),
        ),
    )
    _ensure_rule(
        "guard_sup_ok_zero",
        HDPRuleDescriptor(name="guard_sup_ok_zero"),
        lambda ctx: HDPRuleUpdate(dH=jnp.zeros_like(ctx.H)),
    )
    if "guard_sup_bad_jh_pair" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_bad_jh_pair", ["guard_sup_bad_jh", "guard_sup_ok_zero"])
    _, step_fn = get_hdp_rule("guard_sup_bad_jh_pair")
    ctx = _dummy_ctx(H=jnp.ones((3, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match="guard_sup_bad_jh.*jH of size"):
        step_fn(ctx)


def test_check_hdp_rule_params_recurses_superposed_components():
    if "guard_sup_trace_params" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_trace_params", ["trace_ltp", "trace_ltd"])
    with pytest.raises(ValueError, match="trace_ltp.*A_plus_typo"):
        check_hdp_rule_params(
            "guard_sup_trace_params",
            {"trace_ltp": {"A_plus_typo": 0.01}},
        )
    with pytest.raises(ValueError, match="trace_ltp.*mapping"):
        check_hdp_rule_params(
            "guard_sup_trace_params",
            {"trace_ltp": 0.5},
        )
    merged = check_hdp_rule_params(
        "guard_sup_trace_params",
        {"trace_ltp": {"A_plus": 0.01}},
    )
    assert merged["trace_ltp"]["A_plus"] == 0.01
    assert merged["trace_ltp"]["tau_plus"] == 17.0
    assert merged["trace_ltd"]["tau_minus"] == 34.0
    desc, _ = get_hdp_rule("guard_sup_trace_params")
    merged["trace_ltp"]["A_plus"] = 999.0
    assert desc.default_params["trace_ltp"]["A_plus"] == 0.005


# --- Euler decay stability clamp for synthetic_presyn_gain / eligibility -----
@pytest.mark.parametrize(("gamma", "dt"), ((5.0, 1.0), (50.0, 0.5)))
def test_synthetic_presyn_gain_large_gamma_does_not_overshoot(gamma, dt):
    _, step_fn = get_hdp_rule("synthetic_presyn_gain")
    h0 = jnp.array([3.0, 0.2], dtype=jnp.float32)
    ctx = _dummy_ctx(H=h0, dt=dt, rule_params={"k_h": 0.0, "k_w": 0.0, "gamma": gamma})
    upd = step_fn(ctx)
    h_next = h0 + dt * upd.dH
    np.testing.assert_allclose(np.asarray(h_next), [1.0, 1.0], atol=1e-6)


@pytest.mark.parametrize(("tau_e", "dt"), ((0.0, 1.0), (0.2, 1.0)))
def test_eligibility_trace_gain_small_tau_does_not_blow_up(tau_e, dt):
    _, step_fn = get_hdp_rule("eligibility_trace_gain")
    h0 = jnp.array([2.5, 0.5], dtype=jnp.float32)
    e0 = jnp.array([1.5], dtype=jnp.float32)
    ctx = _dummy_ctx(
        H=h0,
        aux=e0,
        dt=dt,
        rule_params={"k_h": 0.0, "k_w": 0.0, "gamma": 10.0, "tau_e": tau_e},
    )
    upd = step_fn(ctx)
    h_next = h0 + dt * upd.dH
    e_next = e0 + dt * upd.d_aux
    np.testing.assert_allclose(np.asarray(h_next), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(e_next), [0.0], atol=1e-6)


# --- apply_registered_rule_update rejects broadcasting dH / jH ---------------
def test_apply_registered_rule_update_rejects_dH_broadcast():
    desc = HDPRuleDescriptor(name="guard_dh_bcast")
    with pytest.raises(ValueError, match="dH.*shape"):
        apply_registered_rule_update(
            descriptor=desc,
            rule_step=lambda ctx: HDPRuleUpdate(dH=jnp.zeros((2, 1), dtype=ctx.H.dtype)),
            H=jnp.ones((2, 2), dtype=jnp.float32),
            aux=jnp.zeros((0,), dtype=jnp.float32),
            bias=jnp.zeros((2,), dtype=jnp.float32),
            v=jnp.zeros((2,), dtype=jnp.float32),
            u=jnp.zeros((2,), dtype=jnp.float32),
            spikes=jnp.zeros((2,), dtype=jnp.float32),
            prev_spikes=jnp.zeros((2,), dtype=jnp.float32),
            syn_state=jnp.zeros((1,), dtype=jnp.float32),
            w=jnp.array([1.0], dtype=jnp.float32),
            pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([1], dtype=jnp.int32),
            exc_mask=None,
            dt=jnp.asarray(1.0, dtype=jnp.float32),
            n_neurons=2,
            rule_params={},
            key=jax.random.PRNGKey(0),
            pre_sp=None,
            rule_name="guard_dh_bcast",
        )


def test_apply_registered_rule_update_rejects_jH_broadcast():
    desc = HDPRuleDescriptor(name="guard_jh_bcast")
    with pytest.raises(ValueError, match="jH.*shape"):
        apply_registered_rule_update(
            descriptor=desc,
            rule_step=lambda ctx: HDPRuleUpdate(
                dH=jnp.zeros_like(ctx.H),
                jH=jnp.zeros((1,), dtype=ctx.H.dtype),
            ),
            H=jnp.ones((3,), dtype=jnp.float32),
            aux=jnp.zeros((0,), dtype=jnp.float32),
            bias=jnp.zeros((3,), dtype=jnp.float32),
            v=jnp.zeros((3,), dtype=jnp.float32),
            u=jnp.zeros((3,), dtype=jnp.float32),
            spikes=jnp.zeros((3,), dtype=jnp.float32),
            prev_spikes=jnp.zeros((3,), dtype=jnp.float32),
            syn_state=jnp.zeros((1,), dtype=jnp.float32),
            w=jnp.array([1.0], dtype=jnp.float32),
            pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([1], dtype=jnp.int32),
            exc_mask=None,
            dt=jnp.asarray(1.0, dtype=jnp.float32),
            n_neurons=3,
            rule_params={},
            key=jax.random.PRNGKey(0),
            pre_sp=None,
            rule_name="guard_jh_bcast",
        )


# --- hdp_registrable_kernel_guards ---
# Regression guards for the registered-rule HDP edge-list kernel.
_RULE = "test_reg_kernel_guards_null"
if _RULE not in list_registered_hdp_rules():
    register_hdp_rule(
        HDPRuleDescriptor(name=_RULE, w_bounds=(0.0, 1e6)),
        lambda ctx: HDPRuleUpdate(dH=jnp.zeros_like(ctx.H)),
    )


def _make_net(delay: int = 0, n_neurons: int = 2):
    def f(x):
        return jnp.full((n_neurons,), x, dtype=jnp.float32)

    params = IzhikevichParams(
        a=f(0.02),
        b=f(0.2),
        c=f(-65.0),
        d=f(8.0),
        drive=f(0.0),
        sign=f(1.0),
        W=jnp.zeros((n_neurons, n_neurons), dtype=jnp.float32),
        v0=f(-65.0),
        u0=f(-13.0),
        source_scale=f(1.0),
        labels=tuple("E" for _ in range(n_neurons)),
        source_calibration_status="x",
    )
    edges = EdgeList(
        pre=jnp.array([0], dtype=jnp.int32),
        post=jnp.array([1], dtype=jnp.int32),
        weight=jnp.array([1.0], dtype=jnp.float32),
        receptor_index=jnp.array([0], dtype=jnp.int32),
        tau_ms=jnp.array([2.0], dtype=jnp.float32),
        source_calibration_status="x",
        delay_steps=jnp.array([delay], dtype=jnp.int32),
    )
    return params, edges


def _full_init_state(n_neurons: int = 2, n_edges: int = 1, bufsize: int = 3, offset: int = 7):
    return {
        "v": jnp.full((n_neurons,), -65.0, dtype=jnp.float32),
        "u": jnp.full((n_neurons,), -13.0, dtype=jnp.float32),
        "prev_spikes": jnp.zeros((n_neurons,), dtype=jnp.float32),
        "syn_state": jnp.zeros((n_edges,), dtype=jnp.float32),
        "H_final": jnp.ones((n_neurons,), dtype=jnp.float32),
        "w_final": jnp.ones((n_edges,), dtype=jnp.float32),
        "delay_state": jnp.zeros((bufsize, n_neurons), dtype=jnp.float32),
        "continuation_step_offset": jnp.asarray(offset, dtype=jnp.int32),
    }


@pytest.mark.parametrize("delay", [0, 2])
def test_init_state_missing_v_raises(delay):
    params, edges = _make_net(delay=delay)
    partial = {
        "H_final": jnp.full((2,), 2.0, dtype=jnp.float32),
        "w_final": jnp.full((1,), 3.0, dtype=jnp.float32),
    }
    with pytest.raises(ValueError, match="init_state missing required key 'v'"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=partial)


@pytest.mark.parametrize("delay", [0, 2])
def test_zero_steps_preserves_continuation_step_offset(delay):
    params, edges = _make_net(delay=delay)
    init = _full_init_state(bufsize=delay + 1, offset=7)
    if delay == 0:
        init.pop("delay_state")
    _, _, _, diag = sim(
        params, edges, 0, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=init
    )
    assert "continuation_step_offset" in diag
    assert int(diag["continuation_step_offset"]) == 7


@pytest.mark.parametrize("delay", [0, 2])
def test_continuation_step_offset_advances_after_nonzero_steps(delay):
    params, edges = _make_net(delay=delay)
    init = _full_init_state(bufsize=delay + 1, offset=7)
    if delay == 0:
        init.pop("delay_state")
    _, _, _, diag = sim(
        params, edges, 5, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=init
    )
    assert "continuation_step_offset" in diag
    assert int(diag["continuation_step_offset"]) == 12


@pytest.mark.parametrize("delay", [0, 2])
def test_zero_steps_with_no_init_state_offset_is_zero(delay):
    params, edges = _make_net(delay=delay)
    _, _, _, diag = sim(params, edges, 0, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE)
    assert int(diag["continuation_step_offset"]) == 0


@pytest.mark.parametrize("bad_floor", [float("nan"), float("inf"), -float("inf")])
def test_v_floor_rejects_non_finite_concrete_scalar(bad_floor):
    params, edges = _make_net(delay=0)
    with pytest.raises(ValueError, match="v_floor must be finite"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, v_floor=bad_floor)


def test_v_floor_rejects_non_finite_concrete_array():
    params, edges = _make_net(delay=2)
    bad = jnp.array([-80.0, jnp.nan], dtype=jnp.float32)
    with pytest.raises(ValueError, match="v_floor must be finite"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, v_floor=bad)


def test_v_floor_accepts_traced_value_under_jit():
    params, edges = _make_net(delay=0)

    def run(vf):
        return sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, v_floor=vf)[0]

    out = jax.jit(run)(jnp.asarray(-85.0, dtype=jnp.float32))
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(np.asarray(out)))


@pytest.mark.parametrize("delay", [0, 2])
def test_plasticity_mask_traced_under_jit(delay):
    params, edges = _make_net(delay=delay)

    def run(mask):
        return sim(
            params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, plasticity_mask=mask
        )[0]

    out = jax.jit(run)(jnp.array([1.0], dtype=jnp.float32))
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(np.asarray(out)))

    with pytest.raises(ValueError, match="plasticity_mask must have shape"):
        jax.jit(run)(jnp.array([[1.0]], dtype=jnp.float32))


@pytest.mark.parametrize("bad_mask", [jnp.ones((2, 1)), jnp.ones((3,)), jnp.asarray(1.0)])
def test_silence_mask_rejects_bad_shape(bad_mask):
    params, edges = _make_net(delay=0)
    with pytest.raises(ValueError, match="silence_mask must have shape"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, silence_mask=bad_mask)


@pytest.mark.parametrize("delay", [0, 2])
def test_w_final_rejects_bad_shape(delay):
    params, edges = _make_net(delay=delay)
    init = _full_init_state(bufsize=delay + 1, offset=0)
    if delay == 0:
        init.pop("delay_state")
    init["w_final"] = jnp.ones((3,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="w_final must have shape"):
        sim(params, edges, 4, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, init_state=init)


@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize("bad_idx", [jnp.zeros((2, 2), dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)])
def test_step_indices_rejects_non_1d(delay, bad_idx):
    params, edges = _make_net(delay=delay)
    n_steps = 4 if bad_idx.ndim == 2 else 1
    with pytest.raises(ValueError, match="step_indices must have shape"):
        sim(params, edges, n_steps, 0.5, jax.random.PRNGKey(0), hdp_rule=_RULE, step_indices=bad_idx)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True, False, np.bool_(True)])
def test_dt_ms_rejects_invalid_values(bad_dt):
    params, edges = _make_net(delay=0)
    with pytest.raises(ValueError, match="dt_ms must be"):
        sim(params, edges, 4, bad_dt, jax.random.PRNGKey(0), hdp_rule=_RULE)


def test_dt_ms_accepts_traced_value_under_jit():
    params, edges = _make_net(delay=0)

    def run(dt):
        return sim(params, edges, 4, dt, jax.random.PRNGKey(0), hdp_rule=_RULE)[0]

    out = jax.jit(run)(jnp.asarray(0.5, dtype=jnp.float32))
    assert out.shape == (4, 2)
    assert np.all(np.isfinite(np.asarray(out)))


# --- hdp_rules_guards ---
# Guard and numerical-reliability tests for multiscale, PCL STDP, and ephaptic HDP rules.


def _make_ctx(
    *,
    aux: jax.Array,
    n_neurons: int = 2,
    n_edges: int = 2,
    dt: float | jax.Array = 0.5,
    spikes: jax.Array | None = None,
    v: jax.Array | None = None,
    w: jax.Array | None = None,
    pre: jax.Array | None = None,
    post: jax.Array | None = None,
    rule_params: dict,
) -> HDPRuleContext:
    return HDPRuleContext(
        H=jnp.zeros((n_neurons,), dtype=jnp.float32),
        aux=aux,
        v=jnp.zeros((n_neurons,), dtype=jnp.float32) if v is None else v,
        u=jnp.zeros((n_neurons,), dtype=jnp.float32),
        spikes=jnp.zeros((n_neurons,), dtype=jnp.float32) if spikes is None else spikes,
        prev_spikes=jnp.zeros((n_neurons,), dtype=jnp.float32),
        syn_state=jnp.zeros((n_neurons,), dtype=jnp.float32),
        w=jnp.ones((n_edges,), dtype=jnp.float32) if w is None else w,
        pre=jnp.arange(n_edges, dtype=jnp.int32) % n_neurons if pre is None else pre,
        post=(jnp.arange(n_edges, dtype=jnp.int32) + 1) % n_neurons if post is None else post,
        exc_mask=jnp.ones((n_edges,), dtype=bool),
        dt=jnp.asarray(dt, dtype=jnp.float32),
        n_neurons=n_neurons,
        rule_params=rule_params,
        key=jax.random.PRNGKey(0),
    )


def _get_or_register_bridge(
    name: str,
    step_fn,
    *,
    n_macro_state: int = 1,
    delay_steps: int = 0,
    macro_stride: int = 1,
):
    from jaxfne.hdp_rule import is_registered_hdp_rule

    if not is_registered_hdp_rule(name):
        spec = CustomPopulationSpec(
            name=f"{name}_spec",
            init_fn=lambda p: jnp.zeros((n_macro_state,), dtype=jnp.float32),
            step_fn=step_fn,
        )
        register_macro_bridge_rule(
            name,
            spec,
            n_macro_state=n_macro_state,
            delay_steps=delay_steps,
            macro_stride=macro_stride,
            macro_input_key="r_in",
            output_key="y",
        )
    return get_hdp_rule(name)


# --- Multiscale macro bridge ---
@pytest.mark.parametrize(
    ("idx", "kwargs", "match"),
    [
        (0, {"n_macro_state": True}, "n_macro_state"),
        (1, {"n_macro_state": 1.0}, "n_macro_state"),
        (2, {"delay_steps": True}, "delay_steps"),
        (3, {"delay_steps": 1.5}, "delay_steps"),
        (4, {"delay_steps": -1}, "delay_steps"),
        (5, {"macro_stride": True}, "macro_stride"),
        (6, {"macro_stride": 2.0}, "macro_stride"),
        (7, {"macro_stride": 0}, "macro_stride"),
        (8, {"n_macro_state": 4, "macro_state_shape": (2, 3)}, "macro_state_shape"),
    ],
)
def test_macro_bridge_rejects_invalid_structure_params(idx: int, kwargs: dict, match: str) -> None:
    spec = CustomPopulationSpec(
        name="_guard_bad_macro",
        init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=lambda st, inp, dt_ms, p: (st, {"y": st[0]}),
    )
    base = {"n_macro_state": 1, "delay_steps": 0, "macro_stride": 1}
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        register_macro_bridge_rule(f"_guard_bad_macro_rule_{idx}", spec, **base)


def test_macro_bridge_step0_passes_elapsed_dt_to_macro_step() -> None:
    def _step_fn(st, inp, dt_ms, p):
        # Record the exact dt_ms passed to the macro integrator.
        return jnp.array([dt_ms], dtype=st.dtype), {"y": dt_ms}

    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_elapsed_dt", _step_fn, n_macro_state=1, delay_steps=0, macro_stride=4
    )
    aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    dts_seen = {}
    for step in range(5):
        ctx = _make_ctx(
            aux=aux,
            dt=0.5,
            rule_params={**desc.default_params, "w_fb": 1.0},
        )
        upd = rule_fn(ctx)
        aux = aux + upd.j_aux
        if step in (0, 4):
            dts_seen[step] = float(aux[0])
    assert dts_seen[0] == pytest.approx(0.5, abs=1e-6)
    assert dts_seen[4] == pytest.approx(2.0, abs=1e-6)


def test_macro_bridge_hold_preserves_tiny_and_dynamic_w_fb() -> None:
    def _step_fn(st, inp, dt_ms, p):
        return jnp.array([inp["r_in"]], dtype=st.dtype), {"y": jnp.asarray(10.0, dtype=st.dtype)}

    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_hold_fb", _step_fn, n_macro_state=1, delay_steps=0, macro_stride=4
    )
    aux0 = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    # Step 0 with tiny nonzero w_fb (below old 1e-12 cutoff).
    w_tiny = 1e-20
    ctx0 = _make_ctx(aux=aux0, dt=0.5, rule_params={**desc.default_params, "w_fb": w_tiny})
    upd0 = rule_fn(ctx0)
    aux1 = aux0 + upd0.j_aux
    assert float(aux1[-2]) == pytest.approx(10.0 * w_tiny, rel=1e-5)

    # Step 1 (hold) with same tiny w_fb must keep target_bias nonzero (no comb-pulsing).
    ctx1 = _make_ctx(aux=aux1, dt=0.5, rule_params={**desc.default_params, "w_fb": w_tiny})
    upd1 = rule_fn(ctx1)
    aux2 = aux1 + upd1.j_aux
    assert float(aux2[-2]) == pytest.approx(10.0 * w_tiny, rel=1e-5)
    assert float(jnp.max(jnp.abs(upd1.j_theta["drive_bias"]))) == pytest.approx(0.0, abs=1e-25)

    # Step 2 (hold) with dynamic w_fb=2.5 must scale the held observable directly.
    ctx2 = _make_ctx(aux=aux2, dt=0.5, rule_params={**desc.default_params, "w_fb": 2.5})
    upd2 = rule_fn(ctx2)
    aux3 = aux2 + upd2.j_aux
    assert float(aux3[-2]) == pytest.approx(25.0, rel=1e-5)
    assert jnp.allclose(upd2.j_theta["drive_bias"], 25.0 - 10.0 * w_tiny, rtol=1e-5)

    # Step 3 (hold) with w_fb=0.0 cancels prev_bias to zero.
    ctx3 = _make_ctx(aux=aux3, dt=0.5, rule_params={**desc.default_params, "w_fb": 0.0})
    upd3 = rule_fn(ctx3)
    aux4 = aux3 + upd3.j_aux
    assert float(aux4[-2]) == 0.0
    assert jnp.allclose(upd3.j_theta["drive_bias"], -25.0, rtol=1e-5)


def test_macro_bridge_wraps_without_freeze_or_step0_reset() -> None:
    def _step_fn(st, inp, dt_ms, p):
        return jnp.array([inp["r_in"]], dtype=st.dtype), {"y": st[0] + 1.0}

    stride, delay = 2, 2
    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_wrap", _step_fn, n_macro_state=1, delay_steps=delay, macro_stride=stride
    )
    assert "fb_raw" in desc.aux_coords
    assert "step_idx" in desc.aux_coords
    idx_step = desc.aux_coords.index("step_idx")
    aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)

    # Walk across multiple full ring periods (stride * delay = 4 steps).
    # Constant 1 spike per neuron per step at dt=0.5 ms -> rate = 2000 Hz on every full stride.
    # After wrap, elapsed_dt_ms must stay macro_dt_ms (1.0 ms), never reverting to ctx.dt (0.5 ms).
    ones = jnp.ones((2,), dtype=jnp.float32)
    for step in range(3 * stride * delay + 2):
        ctx = _make_ctx(aux=aux, dt=0.5, spikes=ones, rule_params={**desc.default_params, "w_fb": 1.0})
        aux = aux + rule_fn(ctx).j_aux
        assert float(aux[idx_step]) < stride

    # At step 12 (a macro update after wrapping), ring holds 2000 Hz, NOT 4000 Hz.
    assert float(aux[0]) == pytest.approx(2000.0, rel=1e-5)

    # Injecting a large float32 step_idx (2**24) must not freeze progression.
    aux_big = aux.at[idx_step].set(jnp.float32(2**24))
    ctx_big = _make_ctx(aux=aux_big, dt=0.5, spikes=ones, rule_params={**desc.default_params, "w_fb": 1.0})
    aux_after = aux_big + rule_fn(ctx_big).j_aux
    assert float(aux_after[idx_step]) < stride


def test_macro_bridge_zero_w_fb_double_where_ad_safe() -> None:
    def _step_inf(st, inp, dt_ms, p):
        return st, {"y": jnp.asarray(jnp.inf, dtype=st.dtype)}

    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_ad_zero_w", _step_inf, n_macro_state=1, delay_steps=0, macro_stride=1
    )
    aux0 = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)

    def _loss(w_fb):
        ctx = _make_ctx(aux=aux0, dt=0.5, rule_params={**desc.default_params, "w_fb": w_fb})
        upd = rule_fn(ctx)
        return jnp.sum(upd.j_theta["drive_bias"])

    val, grad = jax.value_and_grad(_loss)(jnp.float32(0.0))
    assert float(val) == 0.0
    assert bool(jnp.isfinite(grad))
    assert float(grad) == 0.0

    # Finite macro output must preserve exact d(target_bias)/d(w_fb) = fb_raw * sum(t_mask) at w_fb == 0.0.
    y_fin = jnp.float32(3.5)

    def _step_fin(st, inp, dt_ms, p):
        return st, {"y": y_fin}

    desc_f, rule_fn_f = _get_or_register_bridge(
        "_guard_macro_ad_zero_w_fin", _step_fin, n_macro_state=1, delay_steps=0, macro_stride=1
    )
    aux0_f = jnp.zeros((len(desc_f.aux_coords),), dtype=jnp.float32)
    t_mask = jnp.array([1.0, 0.25], dtype=jnp.float32)

    def _loss_fin(w_fb):
        ctx = _make_ctx(
            aux=aux0_f,
            dt=0.5,
            rule_params={**desc_f.default_params, "w_fb": w_fb, "target_mask": t_mask},
        )
        upd = rule_fn_f(ctx)
        return jnp.sum(upd.j_theta["drive_bias"])

    val_f, grad_f = jax.value_and_grad(_loss_fin)(jnp.float32(0.0))
    assert float(val_f) == 0.0
    assert float(grad_f) == pytest.approx(float(y_fin * jnp.sum(t_mask)), rel=1e-6)


# --- PCL STDP ---
def test_pcl_stdp_dt_zero_uses_jumps_and_is_finite() -> None:
    desc, rule_fn = get_hdp_rule(hdp_rules_pcl.NAME)
    rp = hdp_rules_pcl.rule_params(
        tau=np.array([7.0, 7.0]),
        w_max=np.array([5.0, 5.0]),
        eta=np.array([0.1, 0.1]),
        f=np.array([0.5, 0.5]),
        lam=np.array([3.0, 3.0]),
        norm=np.array([1.0, 1.0]),
        group=np.array([0, 0], dtype=np.int32),
        n_groups=1,
    )
    aux = jnp.array([[0.5, 0.1, 0.8], [0.2, 0.3, 0.8]], dtype=jnp.float32)
    ctx = _make_ctx(
        aux=aux,
        n_neurons=3,
        n_edges=2,
        dt=0.0,
        spikes=jnp.array([1.0, 0.0, 1.0], dtype=jnp.float32),
        w=jnp.array([1.0, 2.0], dtype=jnp.float32),
        pre=jnp.array([0, 1], dtype=jnp.int32),
        post=jnp.array([2, 2], dtype=jnp.int32),
        rule_params=rp,
    )
    upd = rule_fn(ctx)
    assert upd.d_aux is None
    assert upd.d_theta is None
    assert upd.j_aux is not None and upd.j_theta is not None
    assert bool(jnp.all(jnp.isfinite(upd.j_aux)))
    assert bool(jnp.all(jnp.isfinite(upd.j_theta["edge_weight"])))

    _, w_next, aux_next, _ = apply_registered_rule_update(
        descriptor=desc,
        rule_step=rule_fn,
        H=ctx.H,
        aux=ctx.aux,
        bias=jnp.zeros((3,), dtype=jnp.float32),
        v=ctx.v,
        u=ctx.u,
        spikes=ctx.spikes,
        prev_spikes=ctx.prev_spikes,
        syn_state=ctx.syn_state,
        w=ctx.w,
        pre=ctx.pre,
        post=ctx.post,
        exc_mask=ctx.exc_mask,
        dt=ctx.dt,
        n_neurons=3,
        rule_params=rp,
        key=ctx.key,
        pre_sp=None,
        rule_name=hdp_rules_pcl.NAME,
    )
    assert bool(jnp.all(jnp.isfinite(w_next)))
    assert bool(jnp.all(jnp.isfinite(aux_next)))
    np.testing.assert_allclose(np.asarray(aux_next), [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1e-6)
    assert float(jnp.sum(w_next)) == pytest.approx(3.0, rel=1e-5)


def test_pcl_stdp_eta_zero_does_not_normalize() -> None:
    _, rule_fn = get_hdp_rule(hdp_rules_pcl.NAME)
    rp = hdp_rules_pcl.rule_params(
        tau=np.array([7.0, 7.0]),
        w_max=np.array([5.0, 5.0]),
        eta=np.array([0.0, 0.0]),
        f=np.array([0.5, 0.5]),
        lam=np.array([10.0, 10.0]),
        norm=np.array([1.0, 1.0]),
        group=np.array([0, 0], dtype=np.int32),
        n_groups=1,
    )
    w0 = jnp.array([3.0, 1.0], dtype=jnp.float32)
    ctx = _make_ctx(
        aux=jnp.zeros((2, 3), dtype=jnp.float32),
        n_neurons=3,
        n_edges=2,
        dt=0.5,
        spikes=jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
        w=w0,
        pre=jnp.array([0, 1], dtype=jnp.int32),
        post=jnp.array([2, 2], dtype=jnp.int32),
        rule_params=rp,
    )
    upd = rule_fn(ctx)
    assert upd.j_theta is not None
    np.testing.assert_allclose(np.asarray(w0 + upd.j_theta["edge_weight"]), [3.0, 1.0], atol=0.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"tau": [0.0, 7.0]},
        {"tau": [-1.0, 7.0]},
        {"tau": [np.inf, 7.0]},
        {"tau": [1e40, 7.0]},
        {"n_groups": -1},
        {"n_groups": True},
        {"group": [0, 1], "n_groups": 1},
        {"group": [-1, 0], "n_groups": 2},
        {"group": [True, False], "n_groups": 2},
        {"eta": [0.1]},
    ],
)
def test_pcl_stdp_rule_params_validation(bad: dict) -> None:
    base = {
        "tau": [7.0, 7.0],
        "w_max": [5.0, 5.0],
        "eta": [0.1, 0.1],
        "f": [0.5, 0.5],
        "lam": [3.0, 3.0],
        "norm": [1.0, 1.0],
        "group": [0, 0],
        "n_groups": 1,
    }
    base.update(bad)
    with pytest.raises(ValueError):
        hdp_rules_pcl.rule_params(**base)


def test_pcl_stdp_step_is_tracer_safe_under_jit() -> None:
    _, rule_fn = get_hdp_rule(hdp_rules_pcl.NAME)

    @jax.jit
    def _run(tau_val, group_arr):
        rp = {
            "tau": jnp.full((2,), tau_val, dtype=jnp.float32),
            "w_max": jnp.full((2,), 5.0, dtype=jnp.float32),
            "eta": jnp.full((2,), 0.1, dtype=jnp.float32),
            "f": jnp.full((2,), 0.5, dtype=jnp.float32),
            "lam": jnp.full((2,), 3.0, dtype=jnp.float32),
            "norm": jnp.full((2,), 1.0, dtype=jnp.float32),
            "group": group_arr,
            "n_groups": 1,
        }
        ctx = _make_ctx(
            aux=jnp.zeros((2, 3), dtype=jnp.float32),
            n_neurons=3,
            n_edges=2,
            dt=0.5,
            spikes=jnp.array([1.0, 0.0, 1.0], dtype=jnp.float32),
            w=jnp.array([1.0, 2.0], dtype=jnp.float32),
            pre=jnp.array([0, 1], dtype=jnp.int32),
            post=jnp.array([2, 2], dtype=jnp.int32),
            rule_params=rp,
        )
        upd = rule_fn(ctx)
        return upd.j_aux, upd.j_theta["edge_weight"]

    ja, jw = _run(jnp.float32(7.0), jnp.array([0, 0], dtype=jnp.int32))
    assert bool(jnp.all(jnp.isfinite(ja)))
    assert bool(jnp.all(jnp.isfinite(jw)))


# --- Ephaptic field ---
@pytest.mark.parametrize("field_name", ["alpha", "v_rest"])
def test_ephaptic_rejects_float32_overflow_scalars(field_name: str) -> None:
    if jax.config.read("jax_enable_x64"):
        pytest.skip("requires jax_enable_x64=False")
    kernel = {"src": np.array([0], np.int32), "dst": np.array([1], np.int32), "weight": np.array([1.0])}
    kwargs = {"alpha": 0.1, "v_rest": -65.0}
    kwargs[field_name] = 1e40
    with pytest.raises(ValueError):
        ephaptic_rule_params(kernel, **kwargs)

    # Also guard _step directly when ephaptic_rule_params is bypassed.
    _, rule_fn = get_hdp_rule(EPHAPTIC_RULE_NAME)
    rp = {
        "src": jnp.array([0], dtype=jnp.int32),
        "dst": jnp.array([1], dtype=jnp.int32),
        "weight": jnp.array([1.0], dtype=jnp.float32),
        "alpha": 0.1,
        "v_rest": -65.0,
        "n": 2,
    }
    rp[field_name] = 1e40
    ctx = _make_ctx(aux=jnp.zeros((2,), dtype=jnp.float32), n_neurons=2, n_edges=1, rule_params=rp)
    with pytest.raises(ValueError):
        rule_fn(ctx)


def test_ephaptic_field_alpha_zero_ad_safe_with_nonfinite_voltage() -> None:
    src = jnp.array([0], dtype=jnp.int32)
    dst = jnp.array([1], dtype=jnp.int32)
    weight = jnp.array([1.0], dtype=jnp.float32)

    def _loss_inf(alpha, v):
        phi = ephaptic_field(v, src=src, dst=dst, weight=weight, alpha=alpha, v_rest=jnp.float32(-65.0))
        return jnp.sum(phi)

    val, (ga, gv) = jax.value_and_grad(_loss_inf, argnums=(0, 1))(
        jnp.float32(0.0), jnp.array([jnp.inf, 0.0], dtype=jnp.float32)
    )
    assert float(val) == 0.0
    assert bool(jnp.isfinite(ga)) and float(ga) == 0.0
    assert bool(jnp.all(jnp.isfinite(gv))) and float(jnp.max(jnp.abs(gv))) == 0.0

    # Finite voltage still preserves exact dPhi/dalpha = M (v - v_rest).
    v_fin = jnp.array([-55.0, -65.0], dtype=jnp.float32)
    val_f, (ga_f, gv_f) = jax.value_and_grad(_loss_inf, argnums=(0, 1))(jnp.float32(0.0), v_fin)
    assert float(val_f) == 0.0
    assert float(ga_f) == pytest.approx(10.0, rel=1e-6)
    assert float(jnp.max(jnp.abs(gv_f))) == 0.0


# --- pkpd_hdp_guards ---
# Regression tests for PK/PD and Hill occupancy numerical and validation guards.


def _pkpd_ctx(
    *,
    rule_params: dict,
    aux: jax.Array | None = None,
    w: jax.Array | None = None,
    exc_mask: jax.Array | None = None,
    dt_ms: float = 50.0,
) -> HDPRuleContext:
    desc, _ = get_hdp_rule("pkpd_modulation")
    if w is None:
        w = jnp.array([-1.0], dtype=jnp.float32)
    n_e = int(w.shape[0])
    if exc_mask is None:
        exc_mask = jnp.zeros((n_e,), dtype=bool)
    if aux is None:
        aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    zero_n = jnp.zeros((1,), dtype=jnp.float32)
    return HDPRuleContext(
        H=zero_n,
        aux=aux,
        v=zero_n,
        u=zero_n,
        spikes=zero_n,
        prev_spikes=zero_n,
        syn_state=zero_n,
        w=w,
        pre=jnp.zeros((n_e,), dtype=jnp.int32),
        post=jnp.zeros((n_e,), dtype=jnp.int32),
        exc_mask=exc_mask,
        dt=jnp.asarray(dt_ms, dtype=jnp.float32),
        n_neurons=1,
        rule_params=rule_params,
        key=jax.random.PRNGKey(0),
        dt_ms=dt_ms,
    )


def test_hill_occupancy_log_odds_overflow_and_underflow_float32() -> None:
    """Extreme c_e^n / ec50^n stay finite and exact in float32 via log-odds sigmoid."""
    for grad_mode, c_eps in (("exact", 0.0), ("surrogate_zero", 0.0)):
        hi = hill_occupancy(
            jnp.asarray(100.0, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(20.0, dtype=jnp.float32),
            grad_mode=grad_mode,
            c_eps=c_eps,
        )
        assert math.isfinite(float(hi))
        assert abs(float(hi) - 1.0) < 1e-6

        mid = hill_occupancy(
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(10.0, dtype=jnp.float32),
            grad_mode=grad_mode,
            c_eps=c_eps,
        )
        assert math.isfinite(float(mid))
        assert abs(float(mid) - 0.5) < 1e-6

        # Forward-mode JVP at large c^n must stay finite without squaring overflowing denom.
        y, y_dot = jax.jvp(
            lambda c, ec, n, em: hill_occupancy(c, ec, n, em, grad_mode=grad_mode, c_eps=c_eps),
            (
                jnp.asarray(100.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(20.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
            ),
            (
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(1.0, dtype=jnp.float32),
            ),
        )
        assert math.isfinite(float(y)) and abs(float(y) - 1.0) < 1e-6
        assert math.isfinite(float(y_dot))

        # Reverse-mode grad at small equal c == ec with high n stays finite and matches analytic slope.
        gc, gec, gn = jax.grad(
            lambda c, ec, n: hill_occupancy(c, ec, n, 1.0, grad_mode=grad_mode, c_eps=c_eps),
            argnums=(0, 1, 2),
        )(
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(1e-5, dtype=jnp.float32),
            jnp.asarray(10.0, dtype=jnp.float32),
        )
        assert math.isfinite(float(gc)) and math.isfinite(float(gec)) and math.isfinite(float(gn))
        assert math.isclose(float(gc), 2.5e5, rel_tol=1e-4)
        assert math.isclose(float(gec), -2.5e5, rel_tol=1e-4)
        assert abs(float(gn)) < 1e-4

    # Regularized mode stays finite under the same extreme exponent regime.
    reg_hi, reg_hi_dot = jax.jvp(
        lambda c: hill_occupancy(c, 1.0, 20.0, grad_mode="regularized", c_eps=1e-4),
        (jnp.asarray(100.0, dtype=jnp.float32),),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert math.isfinite(float(reg_hi)) and abs(float(reg_hi) - 1.0) < 1e-6
    assert math.isfinite(float(reg_hi_dot))


@pytest.mark.parametrize("bad_ec50", [0.0, -1.0, float("nan"), float("inf")])
def test_hill_occupancy_rejects_invalid_ec50(bad_ec50: float) -> None:
    with pytest.raises(ValueError, match="ec50"):
        hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), bad_ec50, 1.0)


@pytest.mark.parametrize("bad_n", [0.0, -1.0, float("nan"), float("inf")])
def test_hill_occupancy_rejects_invalid_hill_n(bad_n: float) -> None:
    with pytest.raises(ValueError, match="hill_n"):
        hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), 1.0, bad_n)


def test_hill_occupancy_validation_is_jit_tracer_safe() -> None:
    fn = jax.jit(lambda c, ec, n: hill_occupancy(c, ec, n))
    val = fn(
        jnp.asarray(2.0, dtype=jnp.float32),
        jnp.asarray(2.0, dtype=jnp.float32),
        jnp.asarray(2.0, dtype=jnp.float32),
    )
    assert abs(float(val) - 0.5) < 1e-6
    # Concrete tracers under grad/jvp still reject invalid ec50 / hill_n.
    with pytest.raises(ValueError, match="ec50"):
        jax.grad(lambda ec: hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), ec, 1.0))(
            jnp.asarray(-1.0, dtype=jnp.float32)
        )
    with pytest.raises(ValueError, match="hill_n"):
        jax.grad(lambda n: hill_occupancy(jnp.asarray(1.0, dtype=jnp.float32), 1.0, n))(
            jnp.asarray(0.0, dtype=jnp.float32)
        )


def test_pkpd_rule_validates_pk_params_and_min_w_scale() -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    base = dict(desc.default_params)

    for bad_scale in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_w_scale"):
            rule_fn(_pkpd_ctx(rule_params={**base, "min_w_scale": bad_scale}))

    # Bad PK parameters are rejected inside _step (including non-finite rate matrix & negative volume).
    with pytest.raises(ValueError, match="rate_matrix_per_s"):
        rule_fn(
            _pkpd_ctx(
                rule_params={
                    **base,
                    "rate_matrix_per_s": [[float("nan")]],
                    "volumes_L": [1.0],
                }
            )
        )
    with pytest.raises(ValueError, match="volumes_L"):
        rule_fn(
            _pkpd_ctx(
                rule_params={
                    **base,
                    "rate_matrix_per_s": [[-0.5]],
                    "volumes_L": [-1.0],
                }
            )
        )
    with pytest.raises(ValueError, match="k_e0_per_s"):
        rule_fn(_pkpd_ctx(rule_params={**base, "k_e0_per_s": -0.1}))

    # Fixed invalid PK params still fail inside jax.jit; traced valid params pass.
    with pytest.raises(ValueError, match="volumes_L"):
        jax.jit(
            lambda inf: rule_fn(
                _pkpd_ctx(
                    rule_params={
                        **base,
                        "infusion_rate": inf,
                        "rate_matrix_per_s": [[-0.5]],
                        "volumes_L": [0.0],
                    }
                )
            ).j_aux
        )(jnp.asarray(1.0, dtype=jnp.float32))

    # Traced min_w_scale inside jax.jit must not raise ConcretizationTypeError.
    j_aux = jax.jit(
        lambda ms: rule_fn(_pkpd_ctx(rule_params={**base, "min_w_scale": ms})).j_aux
    )(jnp.asarray(1e-4, dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(j_aux)))


def test_pkpd_rule_supports_1_2_3_compartments_and_rejects_gt3() -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    base = dict(desc.default_params)
    cases = [
        ([[-0.5]], [2.0]),
        ([[-0.5, 0.1], [0.2, -0.3]], [2.0, 3.0]),
        ([[-0.5, 0.1, 0.0], [0.2, -0.3, 0.05], [0.0, 0.1, -0.2]], [2.0, 3.0, 4.0]),
    ]
    for rate_mat, vols in cases:
        params = {
            **base,
            "rate_matrix_per_s": rate_mat,
            "volumes_L": vols,
            "infusion_rate": 2.0,
            "k_e0_per_s": 1.0,
            "ec50": 0.5,
            "gain_w": 1.0,
        }
        upd = rule_fn(_pkpd_ctx(rule_params=params, dt_ms=50.0))
        assert bool(jnp.all(jnp.isfinite(upd.j_aux)))
        k = len(vols)
        pk_ref = CompartmentPKParams(
            rate_matrix_per_s=jnp.asarray(rate_mat, dtype=jnp.float32),
            input_scale=1.0,
            k_e0_per_s=1.0,
            volumes_L=jnp.asarray(vols, dtype=jnp.float32),
        )
        pk_next_ref, ce_ref = step_compartment_pk(
            jnp.zeros((k + 1,), dtype=jnp.float32),
            jnp.asarray(2.0, dtype=jnp.float32),
            0.05,
            pk_ref,
        )
        np.testing.assert_allclose(np.asarray(upd.j_aux[:k]), np.asarray(pk_next_ref[:k]), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(float(upd.j_aux[3]), float(ce_ref), rtol=1e-6, atol=1e-7)
        if k < 3:
            np.testing.assert_array_equal(np.asarray(upd.j_aux[k:3]), np.zeros((3 - k,), dtype=np.float32))

    # K > 3 is rejected clearly.
    with pytest.raises(ValueError, match="1\\.\\.3"):
        rule_fn(
            _pkpd_ctx(
                rule_params={
                    **base,
                    "rate_matrix_per_s": np.eye(4, dtype=np.float32) * -0.5,
                    "volumes_L": [1.0, 1.0, 1.0, 1.0],
                }
            )
        )


def test_pkpd_rule_exposes_pk_integrator_and_exp_is_stiff_stable() -> None:
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    assert desc.default_params.get("pk_integrator") == "rk4"
    merged_exp = check_hdp_rule_params("pkpd_modulation", {"pk_integrator": "exp"})
    assert merged_exp["pk_integrator"] == "exp"

    stiff = {
        **desc.default_params,
        "rate_matrix_per_s": [[-2.0]],
        "volumes_L": [1.0],
        "k_e0_per_s": 2.0,
        "infusion_rate": 2.0,
    }
    upd_rk4 = rule_fn(_pkpd_ctx(rule_params={**stiff, "pk_integrator": "rk4"}, dt_ms=5000.0))
    upd_exp = rule_fn(_pkpd_ctx(rule_params={**stiff, "pk_integrator": "exp"}, dt_ms=5000.0))
    assert bool(jnp.all(jnp.isfinite(upd_exp.j_aux)))
    assert abs(float(upd_exp.j_aux[0]) - 1.0) < 1e-3
    assert abs(float(upd_rk4.j_aux[0]) - float(upd_exp.j_aux[0])) > 1.0

    with pytest.raises(ValueError, match="integrator"):
        rule_fn(_pkpd_ctx(rule_params={**stiff, "pk_integrator": "euler"}))


def test_pkpd_rule_no_washout_hysteresis_at_upper_and_lower_w_bounds() -> None:
    """Clipping at w_bounds must store effective scale so washout restores w_base."""
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    for w_base, gain_w in ((10.0, 10.0), (0.001, -0.99)):
        w = jnp.array([-w_base], dtype=jnp.float32)
        aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
        H = jnp.zeros((1,), dtype=jnp.float32)
        bias = jnp.zeros((1,), dtype=jnp.float32)
        exc_mask = jnp.array([False])
        load_p = {
            **desc.default_params,
            "rate_matrix_per_s": [[-1.0]],
            "volumes_L": [1.0],
            "k_e0_per_s": 5.0,
            "ec50": 0.1,
            "gain_w": gain_w,
            "infusion_rate": 50.0,
            "pk_integrator": "exp",
        }
        wash_p = {**load_p, "infusion_rate": 0.0}

        clipped = False
        for step_idx in range(40):
            p = load_p if step_idx < 10 else wash_p
            H, w, aux, bias = apply_registered_rule_update(
                descriptor=desc,
                rule_step=rule_fn,
                H=H,
                aux=aux,
                bias=bias,
                v=jnp.zeros((1,), dtype=jnp.float32),
                u=jnp.zeros((1,), dtype=jnp.float32),
                spikes=jnp.zeros((1,), dtype=jnp.float32),
                prev_spikes=jnp.zeros((1,), dtype=jnp.float32),
                syn_state=jnp.zeros((1,), dtype=jnp.float32),
                w=w,
                pre=jnp.array([0], dtype=jnp.int32),
                post=jnp.array([0], dtype=jnp.int32),
                exc_mask=exc_mask,
                dt=jnp.float32(1000.0),
                n_neurons=1,
                rule_params=p,
                key=jax.random.PRNGKey(0),
                pre_sp=None,
                rule_name="pkpd_modulation",
                dt_ms=1000.0,
            )
            mag = float(jnp.abs(w[0]))
            if step_idx < 10 and (mag >= desc.w_bounds[1] - 1e-4 or mag <= desc.w_bounds[0] + 1e-7):
                clipped = True

        assert clipped, f"Expected test fixture (w_base={w_base}, gain_w={gain_w}) to hit w_bounds"
        assert math.isclose(float(jnp.abs(w[0])), w_base, rel_tol=1e-3, abs_tol=1e-6), (
            f"Washout hysteresis corrupted w_base={w_base}: recovered {float(jnp.abs(w[0]))}"
        )


def test_hill_occupancy_rejects_bool_and_out_of_range_c_eps() -> None:
    c32 = jnp.asarray(1.0, dtype=jnp.float32)
    for bad_bool in (True, np.bool_(True), jnp.asarray(False)):
        with pytest.raises(ValueError, match="bool"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=bad_bool)
        with pytest.raises(ValueError, match="bool"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="exact", c_eps=bad_bool)

    # Complex c_eps and huge ints that overflow Python float() must raise ValueError in all modes.
    for bad_eps in (1 + 2j, 10**400):
        with pytest.raises(ValueError, match="c_eps"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=bad_eps)
        with pytest.raises(ValueError, match="c_eps"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="exact", c_eps=bad_eps)

    # Underflows to 0.0 in float32 (0/0 = NaN) and overflows to inf in float32 (NaN).
    for bad_eps in (1e-46, 1e40):
        with pytest.raises(ValueError, match="c_eps"):
            hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=bad_eps)

    ok = hill_occupancy(c32, 1.0, 1.0, 1.0, grad_mode="regularized", c_eps=1e-4)
    assert math.isfinite(float(ok))


def test_hill_occupancy_exact_jvp_cusp_sign_and_inf_concentration() -> None:
    c0 = jnp.asarray(0.0, dtype=jnp.float32)
    ec = jnp.asarray(1.0, dtype=jnp.float32)
    n_cusp = jnp.asarray(0.5, dtype=jnp.float32)

    _, neg_dot = jax.jvp(
        lambda c: hill_occupancy(c, ec, n_cusp, -2.0, grad_mode="exact"),
        (c0,),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert math.isinf(float(neg_dot)) and float(neg_dot) < 0.0

    _, zero_dot = jax.jvp(
        lambda c: hill_occupancy(c, ec, n_cusp, 0.0, grad_mode="exact"),
        (c0,),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert float(zero_dot) == 0.0

    _, pos_dot = jax.jvp(
        lambda c: hill_occupancy(c, ec, n_cusp, 2.0, grad_mode="exact"),
        (c0,),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert math.isinf(float(pos_dot)) and float(pos_dot) > 0.0

    # c_e == +inf must not produce 0.0 * inf = NaN in df/dn.
    c_inf = jnp.asarray(jnp.inf, dtype=jnp.float32)
    y_inf, dn_inf = jax.jvp(
        lambda n: hill_occupancy(c_inf, ec, n, 1.0, grad_mode="exact"),
        (jnp.asarray(2.0, dtype=jnp.float32),),
        (jnp.asarray(1.0, dtype=jnp.float32),),
    )
    assert float(y_inf) == 1.0
    assert float(dn_inf) == 0.0

    gc, gec, gn, gem = jax.grad(
        lambda c, e, n, em: hill_occupancy(c, e, n, em, grad_mode="exact"),
        argnums=(0, 1, 2, 3),
    )(c_inf, ec, jnp.asarray(2.0, dtype=jnp.float32), jnp.asarray(1.0, dtype=jnp.float32))
    assert all(math.isfinite(float(g)) for g in (gc, gec, gn, gem))
    assert float(gc) == 0.0 and float(gec) == 0.0 and float(gn) == 0.0 and float(gem) == 1.0


@pytest.mark.parametrize("integrator", ["rk4", "exp"])
def test_step_compartment_pk_promotes_int_state_and_validates_shape(integrator: str) -> None:
    pk = CompartmentPKParams(
        rate_matrix_per_s=jnp.asarray([[-0.5]], dtype=jnp.float32),
        input_scale=1.0,
        k_e0_per_s=0.8,
        volumes_L=jnp.asarray([0.5], dtype=jnp.float32),
    )
    st_int = jnp.array([0, 0], dtype=jnp.int32)
    st_flt = jnp.array([0.0, 0.0], dtype=jnp.float32)
    inf = jnp.asarray(1.5, dtype=jnp.float32)

    ns_int, ce_int = step_compartment_pk(st_int, inf, 0.1, pk, integrator=integrator)
    ns_flt, ce_flt = step_compartment_pk(st_flt, inf, 0.1, pk, integrator=integrator)
    assert jnp.issubdtype(ns_int.dtype, jnp.floating)
    assert jnp.issubdtype(ce_int.dtype, jnp.floating)
    np.testing.assert_allclose(np.asarray(ns_int), np.asarray(ns_flt), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(ce_int), float(ce_flt), rtol=1e-6, atol=1e-7)

    # Short, long, and wrong-rank states must raise ValueError instead of silently clamping.
    for bad_state in (
        jnp.zeros((1,), dtype=jnp.float32),
        jnp.zeros((3,), dtype=jnp.float32),
        jnp.zeros((1, 2), dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="state"):
            step_compartment_pk(bad_state, inf, 0.1, pk, integrator=integrator)


def test_validate_pk_params_rejects_bool_complex_and_nonscalar() -> None:
    good_A = jnp.asarray([[-0.5]], dtype=jnp.float32)
    good_V = jnp.asarray([1.0], dtype=jnp.float32)

    for bad_scalar in (
        True,
        np.bool_(False),
        jnp.asarray(True),
        1 + 2j,
        np.complex64(1 + 0j),
        jnp.asarray(1 + 0j),
        [1.0, 2.0],
        jnp.asarray([1.0]),
        10**400,
    ):
        with pytest.raises(ValueError, match="input_scale"):
            validate_pk_params(CompartmentPKParams(good_A, bad_scalar, 0.5, good_V))
        with pytest.raises(ValueError, match="k_e0_per_s"):
            validate_pk_params(CompartmentPKParams(good_A, 1.0, bad_scalar, good_V))

    for bad_A in (
        [[True]],
        [[True, 0.0], [0.0, -1.0]],
        [[1 + 2j]],
    ):
        vols = jnp.ones((len(bad_A),), dtype=jnp.float32)
        with pytest.raises(ValueError, match="rate_matrix_per_s"):
            validate_pk_params(CompartmentPKParams(bad_A, 1.0, 0.5, vols))

    for bad_V in ([True], [True, 1.0], [1 + 2j]):
        A = jnp.eye(len(bad_V), dtype=jnp.float32) * -0.5
        with pytest.raises(ValueError, match="volumes_L"):
            validate_pk_params(CompartmentPKParams(A, 1.0, 0.5, bad_V))

    # Traced bool, complex, and non-scalar parameters under jax.jit still raise ValueError.
    for bad_traced in (jnp.asarray(True), jnp.asarray(1.0 + 0j), jnp.asarray([1.0, 2.0])):
        with pytest.raises(ValueError, match="input_scale"):
            jax.jit(lambda x: validate_pk_params(CompartmentPKParams(good_A, x, 0.5, good_V)))(bad_traced)


# --- plasticity_istdp_stim_guards ---
# Regression guards for plasticity, Vogels 2011 iSTDP, and triangular_drive.
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def _istdp_ctx(*, rule_params, aux=None, H_dtype=jnp.float32):
    n = 2
    return HDPRuleContext(
        H=jnp.ones((n,), dtype=H_dtype),
        aux=jnp.zeros((1, 2), dtype=H_dtype) if aux is None else jnp.asarray(aux, dtype=H_dtype),
        v=jnp.zeros((n,), dtype=H_dtype),
        u=jnp.zeros((n,), dtype=H_dtype),
        spikes=jnp.asarray([0.0, 1.0], dtype=H_dtype),
        prev_spikes=jnp.zeros((n,), dtype=H_dtype),
        syn_state=jnp.zeros((1,), dtype=H_dtype),
        w=jnp.asarray([3.0], dtype=H_dtype),
        pre=jnp.asarray([1]),
        post=jnp.asarray([0]),
        exc_mask=jnp.asarray([True]),
        dt=jnp.asarray(0.1, dtype=H_dtype),
        n_neurons=n,
        rule_params=dict(rule_params),
        key=jax.random.PRNGKey(0),
        pre_sp=jnp.asarray([1.0], dtype=H_dtype),
    )


def _istdp_step(ctx):
    _, rule_fn = get_hdp_rule(ISTDP_RULE_NAME)
    return rule_fn(ctx)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
def test_stdp_weight_update_preserves_dtype_under_x64(dtype):
    """Diagonal zeroing must not promote float32/float16/bfloat16 W to float64."""
    previous = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        W = jnp.array([[1.0, 0.2], [0.3, 1.0]], dtype=dtype)
        trace_pre = jnp.array([0.1, 0.2], dtype=dtype)
        trace_post = jnp.array([0.2, 0.1], dtype=dtype)
        spiked = jnp.array([True, False])
        exc_mask = jnp.array([True, True])
        out = stdp_weight_update(
            W, trace_pre, trace_post, spiked, exc_mask,
            A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
            w_min=0.0, w_max=1.5,
        )
        assert out.dtype == dtype
        assert float(out[0, 0]) == 0.0
        assert float(out[1, 1]) == 0.0
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("bad_diag", [float("nan"), float("inf"), float("-inf")])
def test_stdp_weight_update_zeros_nonfinite_diagonal(bad_diag):
    """jnp.where diagonal masking zeros NaN/inf instead of producing NaN."""
    W = jnp.array([[bad_diag, 0.5], [0.25, bad_diag]], dtype=jnp.float32)
    out = stdp_weight_update(
        W,
        trace_pre=jnp.zeros(2, dtype=jnp.float32),
        trace_post=jnp.zeros(2, dtype=jnp.float32),
        spiked=jnp.array([False, False]),
        exc_mask=jnp.array([False, False]),
        A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
        w_min=0.0, w_max=1.5,
    )
    assert out.dtype == jnp.float32
    assert bool(jnp.isfinite(out[0, 0])) and float(out[0, 0]) == 0.0
    assert bool(jnp.isfinite(out[1, 1])) and float(out[1, 1]) == 0.0
    assert float(out[0, 1]) == pytest.approx(0.5)
    assert float(out[1, 0]) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("A_plus", float("nan")),
        ("A_minus", float("inf")),
        ("A_plus", True),
        ("A_minus", np.bool_(False)),
        ("tau_plus", 0.0),
        ("tau_plus", -1.0),
        ("tau_minus", 0.0),
        ("tau_minus", float("nan")),
        ("tau_plus", True),
        ("w_min", float("-inf")),
        ("w_max", "1.5"),
    ],
)
def test_stdp_config_rejects_invalid_fields(field, bad_value):
    with pytest.raises(ValueError):
        STDPPlasticityConfig(**{field: bad_value})


def test_stdp_config_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="w_min <= w_max"):
        STDPPlasticityConfig(w_min=2.0, w_max=1.0)


@pytest.mark.parametrize("bad_shape", [(2, 3), (4,), (1, 2, 2)])
def test_stdp_weight_update_rejects_non_square_or_non_2d_W(bad_shape):
    W = jnp.zeros(bad_shape, dtype=jnp.float32)
    with pytest.raises(ValueError, match="square 2-D"):
        stdp_weight_update(
            W,
            trace_pre=jnp.zeros(2, dtype=jnp.float32),
            trace_post=jnp.zeros(2, dtype=jnp.float32),
            spiked=jnp.zeros(2, dtype=bool),
            exc_mask=jnp.ones(2, dtype=bool),
            A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
            w_min=0.0, w_max=1.5,
        )


def test_stdp_weight_update_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="w_min <= w_max"):
        stdp_weight_update(
            jnp.zeros((2, 2), dtype=jnp.float32),
            trace_pre=jnp.zeros(2, dtype=jnp.float32),
            trace_post=jnp.zeros(2, dtype=jnp.float32),
            spiked=jnp.zeros(2, dtype=bool),
            exc_mask=jnp.ones(2, dtype=bool),
            A_plus=0.01, A_minus=0.012, plasticity_scale=1.0,
            w_min=2.0, w_max=1.0,
        )


def test_istdp_step_supports_traced_eta_and_grad():
    """Traced rule_params inside jax.grad must not trigger host float()/isfinite()."""
    def loss(eta):
        upd = _istdp_step(_istdp_ctx(rule_params={"eta": eta}))
        return jnp.sum(upd.d_theta["edge_weight"])

    grad_eta = jax.grad(loss)(jnp.asarray(1e-2, dtype=jnp.float32))
    expected = (0.0 - 2.0 * 3.0 * (20.0 / 1000.0)) / 0.1
    np.testing.assert_allclose(float(grad_eta), expected, rtol=1e-5)


def test_istdp_step_supports_traced_tau_and_rho0():
    """Traced tau_stdp_ms and rho0_hz differentiate cleanly through alpha."""
    def loss(tau_ms, rho0_hz):
        upd = _istdp_step(
            _istdp_ctx(rule_params={"eta": 1e-2, "tau_stdp_ms": tau_ms, "rho0_hz": rho0_hz})
        )
        return jnp.sum(upd.d_theta["edge_weight"])

    g_tau, g_rho0 = jax.grad(loss, argnums=(0, 1))(
        jnp.asarray(20.0, dtype=jnp.float32),
        jnp.asarray(3.0, dtype=jnp.float32),
    )
    # dw = eta * (-2 * rho0 * tau / 1000) / dt
    np.testing.assert_allclose(float(g_tau), 1e-2 * (-2.0 * 3.0 / 1000.0) / 0.1, rtol=1e-5)
    np.testing.assert_allclose(float(g_rho0), 1e-2 * (-2.0 * 20.0 / 1000.0) / 0.1, rtol=1e-5)


@pytest.mark.parametrize(
    "pre, post",
    [
        (["False", "False"], [True, True]),
        ([True, True], ["False", "False"]),
        ([np.nan, 0.0], [True, True]),
        ([True, True], [np.nan, 0.0]),
        ([1, 0], [True, True]),
    ],
)
def test_istdp_plasticity_mask_rejects_non_boolean_inputs(pre, post):
    with pytest.raises(ValueError, match="boolean"):
        istdp_plasticity_mask(pre, post)


@pytest.mark.parametrize("key", ["eta", "tau_stdp_ms", "rho0_hz"])
@pytest.mark.parametrize("bad_val", [True, False, np.bool_(True), np.bool_(False), "0.5", "1"])
def test_resolve_istdp_params_rejects_bool_and_string(key, bad_val):
    with pytest.raises(ValueError):
        resolve_istdp_params({key: bad_val})


def test_resolve_istdp_params_rejects_nonfinite_derived_alpha():
    with pytest.raises(ValueError, match="alpha"):
        resolve_istdp_params({"rho0_hz": 1e308, "tau_stdp_ms": 1e6})


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(duration_ms=0.0, dt_ms=0.5),
        dict(duration_ms=-10.0, dt_ms=0.5),
        dict(duration_ms=10.0, dt_ms=0.0),
        dict(duration_ms=10.0, dt_ms=-0.5),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=0.0),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=-6.0),
        dict(duration_ms=float("nan"), dt_ms=0.5),
        dict(duration_ms=10.0, dt_ms=float("inf")),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=float("nan")),
        dict(duration_ms=10.0, dt_ms=0.5, amplitude=float("inf")),
        dict(duration_ms=True, dt_ms=0.5),
        dict(duration_ms=10.0, dt_ms=np.bool_(True)),
        dict(duration_ms=10.0, dt_ms=0.5, freq_hz=True),
        dict(duration_ms=10.0, dt_ms=0.5, amplitude=False),
        dict(duration_ms="10", dt_ms=0.5),
        dict(duration_ms=1e-12, dt_ms=1.0),
    ],
)
def test_triangular_drive_rejects_invalid_args(kwargs):
    with pytest.raises(ValueError):
        triangular_drive(**kwargs)


def test_triangular_drive_allows_zero_amplitude():
    drive = triangular_drive(duration_ms=10.0, dt_ms=0.5, freq_hz=6.0, amplitude=0.0)
    assert drive.shape == (20,)
    assert float(jnp.max(jnp.abs(drive))) == 0.0
