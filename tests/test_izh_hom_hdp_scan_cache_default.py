"""Regression tests: repeated Izhikevich homeostatic and HDP scan emitter calls reuse compiled kernels."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne._noise_blocks import chain_noise, noise_block_plan
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    simulate_edge_recurrent_izhikevich_hdp,
    simulate_edge_recurrent_izhikevich_homeostatic,
)

_COMPILES = {"n": 0}


def _compile_listener(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1


jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _count_compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    leaves = jax.tree_util.tree_leaves(out)
    for leaf in leaves:
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
            break
    return out, _COMPILES["n"] - before


def _assert_tree_equal(a, b):
    ta, da = jax.tree_util.tree_flatten(a)
    tb, db = jax.tree_util.tree_flatten(b)
    assert da == db, f"pytree structure mismatch: {da} != {db}"
    for xa, xb in zip(ta, tb):
        if xa is None or xb is None:
            assert xa is None and xb is None
        elif isinstance(xa, str):
            assert xa == xb
        else:
            np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))


def _edge_fixture(
    n: int = 16,
    *,
    n_edges: int = 48,
    max_delay: int = 0,
    custom_vq: bool = False,
    dtype=jnp.float32,
):
    rng = np.random.default_rng(7)
    inh = np.arange(n) >= (n - 4)
    if n_edges > 0:
        pre = rng.integers(0, n, size=n_edges, dtype=np.int32)
        post = rng.integers(0, n, size=n_edges, dtype=np.int32)
        weight = (rng.uniform(0.5, 2.5, size=n_edges) * np.where(inh[pre], -1.0, 1.0)).astype(
            np.float32
        )
        rec = rng.integers(0, 2, size=n_edges, dtype=np.int32)
        tau = np.where(rec == 0, 2.0, 5.0).astype(np.float32)
        if max_delay > 0:
            delay = rng.integers(0, max_delay + 1, size=n_edges, dtype=np.int32)
            delay[0] = max_delay
        else:
            delay = np.zeros(n_edges, dtype=np.int32)
    else:
        pre = np.zeros((0,), dtype=np.int32)
        post = np.zeros((0,), dtype=np.int32)
        weight = np.zeros((0,), dtype=np.float32)
        rec = np.zeros((0,), dtype=np.int32)
        tau = np.zeros((0,), dtype=np.float32)
        delay = np.zeros((0,), dtype=np.int32)

    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=dtype),
        u0=jnp.full((n,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((n,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.full((n,), 6.0, dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.zeros((n, n), dtype=dtype),
        source_scale=jnp.ones((n,), dtype=dtype),
        labels=tuple("VIP" if (custom_vq and i) else ("PV" if i else "E") for i in inh),
        layer_labels=("L4",) * n,
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )
    edges = EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(weight, dtype),
        receptor_index=jnp.asarray(rec, jnp.int32),
        tau_ms=jnp.asarray(tau, dtype),
        delay_steps=jnp.asarray(delay, jnp.int32) if max_delay > 0 else None,
    )
    return params, edges


def _pop_kwargs(params: IzhikevichParams, edges: EdgeList, dtype=jnp.float32) -> dict:
    e_mask = jnp.asarray([lbl.startswith("E") for lbl in params.labels], dtype=dtype)
    m_ei = (e_mask[edges.pre] > 0.5) & (e_mask[edges.post] < 0.5)
    return dict(
        h_state_locality="population",
        h_state_dim=2,
        controller_B=jnp.asarray([[0.5, 0.1], [-0.1, 0.4]], dtype=dtype),
        controller_lambda=0.45,
        controller_tau_H_s=0.2,
        controller_tau_theta_s=2.0,
        controller_rate_setpoint_E_hz=5.0,
        controller_rate_setpoint_I_hz=15.0,
        controller_theta_S_init=(1.1, 0.9),
        m_ei_edge_mask=m_ei.astype(dtype),
        e_neuron_mask=e_mask,
    )


def _hom_case(mode: str):
    n = 16
    n_steps = 60
    dt_ms = 0.5
    key = jax.random.PRNGKey(3)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    noise_arr = jax.random.normal(jax.random.PRNGKey(9), (n_steps, n), dtype=jnp.float32)

    if mode == "hom_plain":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "hom_schedule_mask_init_noise":
        params, edges = _edge_fixture(n=n)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "r_final": jnp.full((n,), 0.08, dtype=jnp.float32),
        }
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            r_star=0.06,
            k_gain=1.2,
        )
    if mode == "hom_noise_chain":
        params, edges = _edge_fixture(n=n)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(11), chain_steps, n, jnp.float32)
        assert noise_block_plan(chain_steps) is not None or chain_steps >= 64
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain
        )
    if mode == "hom_custom_vq":
        params, edges = _edge_fixture(n=n, custom_vq=True)
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "hom_plastic_record_w":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            eta=0.02,
            tau_x_ms=80.0,
            w_min=-8.0,
            w_max=8.0,
            record_weight_trace=True,
        )
    if mode == "hom_plastic_no_w_trace":
        params, edges = _edge_fixture(n=n)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "r_trace": jnp.full((n,), 0.04, dtype=jnp.float32),
            "w": edges.weight,
            "x": jnp.full((n,), 0.1, dtype=jnp.float32),
        }
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            eta=0.02,
            tau_x_ms=80.0,
            record_weight_trace=False,
        )
    raise ValueError(f"Unknown hom mode: {mode}")


def _hdp_case(mode: str):
    n = 16
    n_steps = 64
    dt_ms = 0.5
    key = jax.random.PRNGKey(5)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    noise_arr = jax.random.normal(jax.random.PRNGKey(17), (n_steps, n), dtype=jnp.float32)

    if mode == "hdp_node_plain":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            beta=0.02,
            gamma=0.05,
            delta=0.001,
            K_HDP=0.5,
        )
    if mode == "hdp_node_no_plastic":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            K_HDP=0.0,
            K_w_ctrl=0.0,
            record_weight_trace=False,
        )
    if mode == "hdp_node_signed_quadratic":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            alpha=0.01,
            beta=0.02,
            gamma=0.05,
            delta=0.001,
            C_spike=0.05,
            K_HDP=0.5,
            K_ctrl=0.1,
            K_w_ctrl=0.05,
            rho_passive=0.01,
            barrier_c=0.01,
            barrier_d=0.1,
            H_boost_gain=0.2,
            hdp_rule="signed_quadratic",
            record_dH_components=True,
            record_edge_current=True,
        )
    if mode == "hdp_node_hebbian_product":
        params, edges = _edge_fixture(n=n)
        pmask = (jnp.arange(edges.n_edges) % 2 == 0).astype(jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            gamma=0.05,
            K_HDP=0.2,
            hdp_rule="hebbian_product",
            plasticity_mask=pmask,
        )
    if mode == "hdp_node_custom_vq":
        params, edges = _edge_fixture(n=n, custom_vq=True)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, n_steps, dt_ms, key, alpha=0.01, K_HDP=0.5
        )
    if mode == "hdp_node_vector_h":
        params, edges = _edge_fixture(n=n)
        readout = jnp.asarray([0.7, 0.3], dtype=jnp.float32)
        coupling = jnp.asarray([[-0.05, 0.02], [0.01, -0.04]], dtype=jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            h_state_dim=2,
            h_state_readout=readout,
            h_state_coupling=coupling,
            H_min=jnp.asarray([0.1, 0.2], dtype=jnp.float32),
            H_max=jnp.asarray([10.0, 8.0], dtype=jnp.float32),
            C_spike=jnp.asarray([0.02, 0.01], dtype=jnp.float32),
            rho_passive=jnp.asarray([0.01, 0.02], dtype=jnp.float32),
            barrier_c=jnp.asarray([0.01, 0.02], dtype=jnp.float32),
            barrier_d=jnp.asarray([0.05, 0.04], dtype=jnp.float32),
            alpha=0.01,
            gamma=0.05,
            K_HDP=0.5,
            record_dH_components=True,
        )
    if mode == "hdp_node_strided_subset":
        params, edges = _edge_fixture(n=n)
        h_idx = jnp.asarray([0, 3, 7, 12], dtype=jnp.int32)
        w_idx = jnp.asarray([1, 5, 10, 20, 30], dtype=jnp.int32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            K_HDP=0.5,
            record_stride=4,
            record_h_subset=h_idx,
            record_w_subset=w_idx,
        )
    if mode == "hdp_node_strided_unaligned":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, n_steps, dt_ms, key, alpha=0.01, K_HDP=0.5, record_stride=3
        )
    if mode == "hdp_node_noise_chain":
        params, edges = _edge_fixture(n=n)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(19), chain_steps, n, jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain, alpha=0.01, K_HDP=0.5
        )
    if mode == "hdp_node_delayed":
        params, edges = _edge_fixture(n=n, max_delay=3)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "H_final": jnp.ones((n,), dtype=jnp.float32),
            "w_final": edges.weight,
            "delay_state": jnp.zeros((4, n), dtype=jnp.float32),
            "continuation_step_offset": jnp.int32(5),
        }
        step_idx = jnp.arange(5, 5 + n_steps, dtype=jnp.int32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            step_indices=step_idx,
            alpha=0.01,
            gamma=0.05,
            K_HDP=0.5,
            record_dH_components=True,
            record_edge_current=True,
        )
    if mode == "hdp_node_delayed_noise_chain":
        params, edges = _edge_fixture(n=n, max_delay=3)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(23), chain_steps, n, jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain, alpha=0.01, K_HDP=0.5
        )
    if mode == "hdp_boundary_plain":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            enable_boundary_stabilization=True,
            K_HDP=0.5,
            K_w_ctrl=0.05,
            record_boundary_components=True,
            record_edge_current=True,
        )
    if mode == "hdp_boundary_delayed_no_w":
        params, edges = _edge_fixture(n=n, max_delay=3)
        pmask = (jnp.arange(edges.n_edges) % 2 == 0).astype(jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            enable_boundary_stabilization=True,
            hdp_rule="signed_quadratic",
            plasticity_mask=pmask,
            K_HDP=0.5,
            record_weight_trace=False,
        )
    if mode == "hdp_population_plain":
        params, edges = _edge_fixture(n=n)
        pk = _pop_kwargs(params, edges)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, n_steps, dt_ms, key, record_weight_trace=True, **pk
        )
    if mode == "hdp_population_delayed_no_w":
        params, edges = _edge_fixture(n=n, max_delay=3)
        pk = _pop_kwargs(params, edges)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            record_weight_trace=False,
            record_stride=4,
            **pk,
        )
    raise ValueError(f"Unknown hdp mode: {mode}")


HOM_MODES = [
    "hom_plain",
    "hom_schedule_mask_init_noise",
    "hom_noise_chain",
    "hom_custom_vq",
    "hom_plastic_record_w",
    "hom_plastic_no_w_trace",
]

HDP_MODES = [
    "hdp_node_plain",
    "hdp_node_no_plastic",
    "hdp_node_signed_quadratic",
    "hdp_node_hebbian_product",
    "hdp_node_custom_vq",
    "hdp_node_vector_h",
    "hdp_node_strided_subset",
    "hdp_node_strided_unaligned",
    "hdp_node_noise_chain",
    "hdp_node_delayed",
    "hdp_node_delayed_noise_chain",
    "hdp_boundary_plain",
    "hdp_boundary_delayed_no_w",
    "hdp_population_plain",
    "hdp_population_delayed_no_w",
]


@pytest.mark.parametrize("mode", HOM_MODES)
def test_homeostatic_reuses_compiled_scan(mode: str):
    """Repeated simulate_edge_recurrent_izhikevich_homeostatic calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _hom_case(mode)
        out1, _ = _count_compiles(fn)
        out2, c2 = _count_compiles(fn)
        out3, c3 = _count_compiles(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} times"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} times"
        _assert_tree_equal(out1, out2)
        _assert_tree_equal(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


@pytest.mark.parametrize("mode", HDP_MODES)
def test_hdp_reuses_compiled_scan(mode: str):
    """Repeated simulate_edge_recurrent_izhikevich_hdp calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _hdp_case(mode)
        out1, _ = _count_compiles(fn)
        out2, c2 = _count_compiles(fn)
        out3, c3 = _count_compiles(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} times"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} times"
        _assert_tree_equal(out1, out2)
        _assert_tree_equal(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_dynamic_inputs_never_hit_stale_cache_or_recompile():
    """Changing runtime arrays, weights, cell params, dt_ms, and rates yields distinct outputs with 0 extra compiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        n, n_steps = 16, 40
        key = jax.random.PRNGKey(21)
        params, edges = _edge_fixture(n=n)
        # Pre-warm eager scalar ops used by _noise_coef / dt division outside jit.
        jax.block_until_ready(jnp.float32(1.0) * jnp.float32(1.0))

        # Homeostatic non-plastic
        edges_w3 = replace(edges, weight=edges.weight * 3.0)
        h1, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(params, edges, n_steps, 0.5, key)
        )
        h2, ch_w = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges_w3, n_steps, 0.5, key
            )
        )
        assert ch_w == 0 and not np.array_equal(np.asarray(h1[0]), np.asarray(h2[0]))

        h3, ch_k = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.5, key, k_gain=3.0
            )
        )
        assert ch_k == 0 and not np.array_equal(np.asarray(h1[3]["g_bias"]), np.asarray(h3[3]["g_bias"]))

        h4, ch_dt = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.25, key
            )
        )
        assert ch_dt == 0 and not np.array_equal(np.asarray(h1[0]), np.asarray(h4[0]))

        # Homeostatic plastic
        hp1, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.5, key, eta=0.02
            )
        )
        hp2, chp_eta = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.5, key, eta=0.1
            )
        )
        assert chp_eta == 0 and not np.array_equal(
            np.asarray(hp1[3]["w_final"]), np.asarray(hp2[3]["w_final"])
        )

        # HDP node
        edges_w25 = replace(edges, weight=edges.weight * 2.5)
        h_idx1 = jnp.asarray([0, 1, 2], dtype=jnp.int32)
        h_idx2 = jnp.asarray([4, 5, 6], dtype=jnp.int32)
        d1, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=0.5, K_ctrl=0.1
            )
        )
        d2, cd_w = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges_w25,
                n_steps,
                0.5,
                key,
                alpha=0.01,
                gamma=0.05,
                K_HDP=0.5,
                K_ctrl=0.1,
            )
        )
        assert cd_w == 0 and not np.array_equal(np.asarray(d1[0]), np.asarray(d2[0]))

        d3, cd_kh = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=2.0, K_ctrl=0.1
            )
        )
        assert cd_kh == 0 and not np.array_equal(
            np.asarray(d1[3]["w_final"]), np.asarray(d3[3]["w_final"])
        )

        d4, cd_dt = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.25, key, alpha=0.01, gamma=0.05, K_HDP=0.5, K_ctrl=0.1
            )
        )
        assert cd_dt == 0 and not np.array_equal(np.asarray(d1[0]), np.asarray(d4[0]))

        d5, cd_al = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.5, key, alpha=0.05, gamma=0.05, K_HDP=0.5, K_ctrl=0.1
            )
        )
        assert cd_al == 0 and not np.array_equal(
            np.asarray(d1[3]["H_final"]), np.asarray(d5[3]["H_final"])
        )

        # Subset indices of the same length reuse the compiled kernel without stale values.
        s1, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                alpha=0.01,
                K_HDP=0.5,
                record_h_subset=h_idx1,
            )
        )
        s2, cs_idx = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                alpha=0.01,
                K_HDP=0.5,
                record_h_subset=h_idx2,
            )
        )
        assert cs_idx == 0 and not np.array_equal(
            np.asarray(s1[3]["H_trace"]), np.asarray(s2[3]["H_trace"])
        )

        # HDP boundary
        b1, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                enable_boundary_stabilization=True,
                r_bar_init=30.0,
                g_H=0.2,
                K_HDP=0.5,
            )
        )
        b2, cb_gh = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                enable_boundary_stabilization=True,
                r_bar_init=30.0,
                g_H=1.5,
                K_HDP=0.5,
            )
        )
        assert cb_gh == 0 and not np.array_equal(
            np.asarray(b1[3]["I_H_trace"]), np.asarray(b2[3]["I_H_trace"])
        )

        # HDP population
        pk = _pop_kwargs(params, edges)
        pk2 = dict(pk)
        pk2["controller_B"] = pk["controller_B"] * 3.0
        p1, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk)
        )
        p2, cp_b = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk2)
        )
        assert cp_b == 0 and not np.array_equal(
            np.asarray(p1[3]["theta_S_final"]), np.asarray(p2[3]["theta_S_final"])
        )
        # Population static floats (lambda_, tau_H_s, ...) live in cfg.pop_scalars
        # to preserve exact 0.0 XLA constant-folding parity; changing them must
        # never hit a stale cache and must reuse the new entry on repeat.
        pk3 = dict(pk)
        pk3["controller_lambda"] = 1.5
        p3, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk3)
        )
        p3b, cp_lam_rep = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk3)
        )
        assert cp_lam_rep == 0
        assert not np.array_equal(np.asarray(p1[3]["H_final"]), np.asarray(p3[3]["H_final"]))
        _assert_tree_equal(p3, p3b)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_traced_grad_does_not_leak_into_plain_calls():
    """jax.grad through both emitters yields finite gradients and leaves plain calls bit-identical."""
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(31)
    p, e = _edge_fixture(n=n)

    # Homeostatic non-plastic
    ref_h = simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, k_gain=1.0)
    g_h = jax.grad(
        lambda d, kg: jnp.mean(
            simulate_edge_recurrent_izhikevich_homeostatic(
                replace(p, drive=d), e, n_steps, 0.5, key, k_gain=kg
            )[0]
        ),
        argnums=(0, 1),
    )(p.drive, jnp.float32(1.0))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_h)
    _assert_tree_equal(ref_h, simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, k_gain=1.0))

    # Homeostatic plastic
    ref_hp = simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, eta=0.02)
    g_hp = jax.grad(
        lambda w: jnp.mean(
            simulate_edge_recurrent_izhikevich_homeostatic(
                p, replace(e, weight=w), n_steps, 0.5, key, eta=0.02
            )[3]["w_final"]
        )
    )(e.weight)
    assert np.all(np.isfinite(np.asarray(g_hp)))
    _assert_tree_equal(ref_hp, simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, eta=0.02))

    # HDP node
    ref_d = simulate_edge_recurrent_izhikevich_hdp(
        p, e, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=0.5
    )
    g_d = jax.grad(
        lambda d, al: jnp.mean(
            simulate_edge_recurrent_izhikevich_hdp(
                replace(p, drive=d), e, n_steps, 0.5, key, alpha=al, gamma=0.05, K_HDP=0.5
            )[3]["H_final"]
        ),
        argnums=(0, 1),
    )(p.drive, jnp.float32(0.01))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_d)
    _assert_tree_equal(
        ref_d,
        simulate_edge_recurrent_izhikevich_hdp(
            p, e, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=0.5
        ),
    )

    # HDP boundary
    ref_b = simulate_edge_recurrent_izhikevich_hdp(
        p, e, n_steps, 0.5, key, enable_boundary_stabilization=True, g_H=0.22
    )
    g_b = jax.grad(
        lambda gh: jnp.mean(
            simulate_edge_recurrent_izhikevich_hdp(
                p, e, n_steps, 0.5, key, enable_boundary_stabilization=True, g_H=gh
            )[0]
        )
    )(jnp.float32(0.22))
    assert np.all(np.isfinite(np.asarray(g_b)))
    _assert_tree_equal(
        ref_b,
        simulate_edge_recurrent_izhikevich_hdp(
            p, e, n_steps, 0.5, key, enable_boundary_stabilization=True, g_H=0.22
        ),
    )

    # HDP population
    pk = _pop_kwargs(p, e)
    ref_pop = simulate_edge_recurrent_izhikevich_hdp(p, e, n_steps, 0.5, key, **pk)
    g_pop = jax.grad(
        lambda b_mat: jnp.mean(
            simulate_edge_recurrent_izhikevich_hdp(
                p, e, n_steps, 0.5, key, **{**pk, "controller_B": b_mat}
            )[3]["theta_S_final"]
        )
    )(pk["controller_B"])
    assert np.all(np.isfinite(np.asarray(g_pop)))
    _assert_tree_equal(ref_pop, simulate_edge_recurrent_izhikevich_hdp(p, e, n_steps, 0.5, key, **pk))


@pytest.mark.x64
def test_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves output dtypes and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(41)

    p64, e64 = _edge_fixture(n=n, dtype=jnp.float64)
    p32, e32 = _edge_fixture(n=n, dtype=jnp.float32)

    h64 = simulate_edge_recurrent_izhikevich_homeostatic(p64, e64, n_steps, 0.5, key, dtype="float64", eta=0.02)
    h32 = simulate_edge_recurrent_izhikevich_homeostatic(p32, e32, n_steps, 0.5, key, dtype="float32", eta=0.02)
    assert h64[0].dtype == jnp.float64 and h32[0].dtype == jnp.float32
    _assert_tree_equal(
        h64,
        simulate_edge_recurrent_izhikevich_homeostatic(p64, e64, n_steps, 0.5, key, dtype="float64", eta=0.02),
    )

    d64 = simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", alpha=0.01, K_HDP=0.5)
    d32 = simulate_edge_recurrent_izhikevich_hdp(p32, e32, n_steps, 0.5, key, dtype="float32", alpha=0.01, K_HDP=0.5)
    assert d64[0].dtype == jnp.float64 and d32[0].dtype == jnp.float32
    _assert_tree_equal(
        d64,
        simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", alpha=0.01, K_HDP=0.5),
    )

    pk64 = _pop_kwargs(p64, e64, dtype=jnp.float64)
    pk32 = _pop_kwargs(p32, e32, dtype=jnp.float32)
    pop64 = simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", **pk64)
    pop32 = simulate_edge_recurrent_izhikevich_hdp(p32, e32, n_steps, 0.5, key, dtype="float32", **pk32)
    assert pop64[0].dtype == jnp.float64 and pop32[0].dtype == jnp.float32
    _assert_tree_equal(
        pop64,
        simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", **pk64),
    )
