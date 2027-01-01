"""Regression tests: repeated Izhikevich scan emitter calls reuse compiled kernels."""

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
    _izhikevich_event_plan,
    simulate_edge_recurrent_izhikevich,
    simulate_eig_izhikevich,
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


def _eig_fixture(n: int = 16, *, custom_vq: bool = False, dtype=jnp.float32):
    rng = np.random.default_rng(13)
    inh = np.arange(n) >= (n - 4)
    w = rng.uniform(0.0, 1.5, size=(n, n)) * np.where(inh[None, :], -1.0, 1.0)
    np.fill_diagonal(w, 0.0)
    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    return IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=dtype),
        u0=jnp.full((n,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((n,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.full((n,), 6.0, dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.asarray(w, dtype=dtype),
        source_scale=jnp.ones((n,), dtype=dtype),
        labels=tuple("VIP" if (custom_vq and i) else ("PV" if i else "E") for i in inh),
        layer_labels=("L4",) * n,
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )


def _edge_case(mode: str):
    n = 16
    n_steps = 60
    dt_ms = 0.5
    key = jax.random.PRNGKey(3)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    noise_arr = jax.random.normal(jax.random.PRNGKey(9), (n_steps, n), dtype=jnp.float32)

    if mode == "d0_plain":
        params, edges = _edge_fixture(n=n, max_delay=0)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "d0_schedule_mask_traces":
        params, edges = _edge_fixture(n=n, max_delay=0)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
        }
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            record_edge_current=True,
            record_current_trace=True,
            record_u_trace=True,
        )
    if mode == "d0_no_record_zero_noise":
        params, edges = _edge_fixture(n=n, max_delay=0)
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            noise_scale=0.0,
            record_v=False,
            record_sources=False,
        )
    if mode == "d0_no_edges":
        params, edges = _edge_fixture(n=n, n_edges=0, max_delay=0)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "d0_custom_vq":
        params, edges = _edge_fixture(n=n, max_delay=0, custom_vq=True)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "d0_noise_chain":
        params, edges = _edge_fixture(n=n, max_delay=0)
        # Ensure at least two noise blocks when plan is available.
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(11), chain_steps, n, jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain
        )
    if mode == "dpos_plain":
        params, edges = _edge_fixture(n=n, max_delay=3)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "dpos_schedule_mask_traces":
        params, edges = _edge_fixture(n=n, max_delay=3)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "delay_state": jnp.zeros((4, n), dtype=jnp.float32),
            "continuation_step_offset": jnp.int32(5),
        }
        step_idx = jnp.arange(5, 5 + n_steps, dtype=jnp.int32)
        return lambda: simulate_edge_recurrent_izhikevich(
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
            record_edge_current=True,
            record_current_trace=True,
            record_u_trace=True,
        )
    if mode == "dpos_no_record":
        params, edges = _edge_fixture(n=n, max_delay=3)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, n_steps, dt_ms, key, record_v=False, record_sources=False
        )
    if mode == "dpos_noise_chain":
        params, edges = _edge_fixture(n=n, max_delay=3)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(11), chain_steps, n, jnp.float32)
        assert noise_block_plan(chain_steps) is not None or chain_steps >= 64
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain
        )
    if mode == "event_d0":
        params, edges = _edge_fixture(n=n, max_delay=0)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, n_steps, dt_ms, key, edge_delivery="event", event_plan=plan
        )
    if mode == "event_dpos":
        params, edges = _edge_fixture(n=n, max_delay=3)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            edge_delivery="event",
            event_plan=plan,
            drive_schedule=sched,
            silence_mask=mask,
            record_current_trace=True,
            record_u_trace=True,
        )
    if mode == "event_no_edges":
        params, edges = _edge_fixture(n=n, n_edges=0, max_delay=0)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, n_steps, dt_ms, key, edge_delivery="event", event_plan=plan
        )
    if mode == "event_no_record_zero_noise":
        params, edges = _edge_fixture(n=n, max_delay=3)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            edge_delivery="event",
            event_plan=plan,
            noise_scale=0.0,
            record_v=False,
            record_sources=False,
        )
    raise AssertionError(f"unknown mode: {mode}")


def _eig_case(mode: str):
    n = 16
    n_steps = 60
    key = jax.random.PRNGKey(5)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)

    if mode == "default_plain":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(params, n_steps, 0.5, key)
    if mode == "default_schedule_mask_zero_noise":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(
            params, n_steps, 0.5, key, drive_schedule=sched, silence_mask=mask, noise_scale=0.0
        )
    if mode == "default_custom_vq":
        params = _eig_fixture(n=n, custom_vq=True)
        return lambda: simulate_eig_izhikevich(params, n_steps, 0.5, key)
    if mode == "default_surrogate":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(params, n_steps, 0.5, key, surrogate_beta=2.0)
    if mode == "net_m_plain":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(
            params, n_steps, 1.0, key, noise_scale=0.0, update_order="net_m"
        )
    if mode == "net_m_schedule_mask_custom_vq":
        params = _eig_fixture(n=n, custom_vq=True)
        return lambda: simulate_eig_izhikevich(
            params,
            n_steps,
            1.0,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_scale=0.0,
            update_order="net_m",
        )
    raise AssertionError(f"unknown mode: {mode}")


EDGE_MODES = [
    "d0_plain",
    "d0_schedule_mask_traces",
    "d0_no_record_zero_noise",
    "d0_no_edges",
    "d0_custom_vq",
    "d0_noise_chain",
    "dpos_plain",
    "dpos_schedule_mask_traces",
    "dpos_no_record",
    "dpos_noise_chain",
    "event_d0",
    "event_dpos",
    "event_no_edges",
    "event_no_record_zero_noise",
]

EIG_MODES = [
    "default_plain",
    "default_schedule_mask_zero_noise",
    "default_custom_vq",
    "default_surrogate",
    "net_m_plain",
    "net_m_schedule_mask_custom_vq",
]


@pytest.mark.parametrize("mode", EDGE_MODES)
def test_edge_recurrent_reuses_compiled_scan(mode: str):
    """Repeated simulate_edge_recurrent_izhikevich calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _edge_case(mode)
        out1, _ = _count_compiles(fn)
        out2, c2 = _count_compiles(fn)
        out3, c3 = _count_compiles(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} times"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} times"
        _assert_tree_equal(out1, out2)
        _assert_tree_equal(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


@pytest.mark.parametrize("mode", EIG_MODES)
def test_eig_reuses_compiled_scan(mode: str):
    """Repeated simulate_eig_izhikevich calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _eig_case(mode)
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
    """Changing runtime arrays, weights, params, dt_ms, or options yields distinct outputs with 0 extra compiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        n, n_steps = 16, 40
        key = jax.random.PRNGKey(21)

        # Edge zero-delay: weights, drive, dt_ms, noise_scale.
        params, edges = _edge_fixture(n=n, max_delay=0)
        v1, _ = _count_compiles(lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key))
        edges_w = replace(edges, weight=edges.weight * 3.0)
        v2, cw = _count_compiles(lambda: simulate_edge_recurrent_izhikevich(params, edges_w, n_steps, 0.5, key))
        assert cw == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v2[0]))

        params_d = replace(params, drive=params.drive + 2.0)
        v3, cd = _count_compiles(lambda: simulate_edge_recurrent_izhikevich(params_d, edges, n_steps, 0.5, key))
        assert cd == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v3[0]))

        # Pre-warm eager scalar f32 multiply used by _noise_coef when dt_ms != DT_REF_MS.
        jax.block_until_ready(jnp.float32(1.0) * jnp.float32(1.0))
        v4, cdt = _count_compiles(lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.25, key))
        assert cdt == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v4[0]))
        v4b, cdt2 = _count_compiles(lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.1, key))
        assert cdt2 == 0
        assert not np.array_equal(np.asarray(v4[0]), np.asarray(v4b[0]))

        v5, cn = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key, noise_scale=1.5)
        )
        assert cn == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v5[0]))

        # Edge delayed: weights and event plan change.
        p_del, e_del = _edge_fixture(n=n, max_delay=3)
        d1, _ = _count_compiles(lambda: simulate_edge_recurrent_izhikevich(p_del, e_del, n_steps, 0.5, key))
        e_del_w = replace(e_del, weight=e_del.weight * 2.5)
        d2, cdw = _count_compiles(lambda: simulate_edge_recurrent_izhikevich(p_del, e_del_w, n_steps, 0.5, key))
        assert cdw == 0
        assert not np.array_equal(np.asarray(d1[0]), np.asarray(d2[0]))

        plan1 = _izhikevich_event_plan(p_del, e_del, "float32", 0.5)
        plan2 = _izhikevich_event_plan(p_del, e_del_w, "float32", 0.5)
        ev1, _ = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich(
                p_del, e_del, n_steps, 0.5, key, edge_delivery="event", event_plan=plan1
            )
        )
        ev2, cev = _count_compiles(
            lambda: simulate_edge_recurrent_izhikevich(
                p_del, e_del_w, n_steps, 0.5, key, edge_delivery="event", event_plan=plan2
            )
        )
        assert cev == 0
        assert not np.array_equal(np.asarray(ev1[0]), np.asarray(ev2[0]))

        # Dense EIG: W, drive, dt_ms, surrogate_beta, scalar option update_order.
        ep = _eig_fixture(n=n)
        g1, _ = _count_compiles(lambda: simulate_eig_izhikevich(ep, n_steps, 0.5, key))
        ep_w = replace(ep, W=ep.W * 2.0)
        g2, cgw = _count_compiles(lambda: simulate_eig_izhikevich(ep_w, n_steps, 0.5, key))
        assert cgw == 0
        assert not np.array_equal(np.asarray(g1[0]), np.asarray(g2[0]))

        g3, cgdt = _count_compiles(lambda: simulate_eig_izhikevich(ep, n_steps, 0.25, key))
        assert cgdt == 0
        assert not np.array_equal(np.asarray(g1[0]), np.asarray(g3[0]))

        # spike_sigmoid_beta is a straight-through estimator: primal spikes are unchanged,
        # while the gradient depends on surrogate_beta.
        def _grad_sb(beta: float):
            return jax.grad(
                lambda d: jnp.mean(
                    simulate_eig_izhikevich(
                        replace(ep, drive=d), n_steps, 0.5, key, surrogate_beta=beta
                    )[1]
                )
            )(ep.drive)

        sb1, _ = _count_compiles(lambda: _grad_sb(1.0))
        sb2, csb = _count_compiles(lambda: _grad_sb(4.0))
        assert csb == 0
        assert not np.array_equal(np.asarray(sb1), np.asarray(sb2))

        nm_v, nm_s, _ = simulate_eig_izhikevich(ep, n_steps, 1.0, key, noise_scale=0.0, update_order="net_m")
        def_v, def_s, _ = simulate_eig_izhikevich(ep, n_steps, 1.0, key, noise_scale=0.0, update_order="default")
        assert not np.array_equal(np.asarray(nm_v), np.asarray(def_v)) or not np.array_equal(
            np.asarray(nm_s), np.asarray(def_s)
        )
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_traced_grad_does_not_leak_into_plain_calls():
    """jax.grad through both emitters yields finite gradients and leaves plain calls bit-identical."""
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(31)

    p0, e0 = _edge_fixture(n=n, max_delay=0)
    ref0 = simulate_edge_recurrent_izhikevich(p0, e0, n_steps, 0.5, key)
    grad0 = jax.grad(
        lambda d: jnp.mean(
            simulate_edge_recurrent_izhikevich(replace(p0, drive=d), e0, n_steps, 0.5, key)[0]
        )
    )(p0.drive)
    assert np.all(np.isfinite(np.asarray(grad0)))
    _assert_tree_equal(ref0, simulate_edge_recurrent_izhikevich(p0, e0, n_steps, 0.5, key))

    pd, ed = _edge_fixture(n=n, max_delay=3)
    refd = simulate_edge_recurrent_izhikevich(pd, ed, n_steps, 0.5, key)
    gradd = jax.grad(
        lambda w: jnp.mean(
            simulate_edge_recurrent_izhikevich(pd, replace(ed, weight=w), n_steps, 0.5, key)[0]
        )
    )(ed.weight)
    assert np.all(np.isfinite(np.asarray(gradd)))
    _assert_tree_equal(refd, simulate_edge_recurrent_izhikevich(pd, ed, n_steps, 0.5, key))

    pe = _eig_fixture(n=n)
    refe = simulate_eig_izhikevich(pe, n_steps, 0.5, key, surrogate_beta=2.0)
    grade = jax.grad(
        lambda d: jnp.mean(
            simulate_eig_izhikevich(replace(pe, drive=d), n_steps, 0.5, key, surrogate_beta=2.0)[1]
        )
    )(pe.drive)
    assert np.all(np.isfinite(np.asarray(grade)))
    _assert_tree_equal(refe, simulate_eig_izhikevich(pe, n_steps, 0.5, key, surrogate_beta=2.0))


@pytest.mark.x64
def test_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves output dtypes and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(41)

    p64, e64 = _edge_fixture(n=n, max_delay=0, dtype=jnp.float64)
    p32, e32 = _edge_fixture(n=n, max_delay=0, dtype=jnp.float32)
    out64 = simulate_edge_recurrent_izhikevich(p64, e64, n_steps, 0.5, key, dtype="float64")
    out32 = simulate_edge_recurrent_izhikevich(p32, e32, n_steps, 0.5, key, dtype="float32")
    assert out64[0].dtype == jnp.float64 and out32[0].dtype == jnp.float32
    _assert_tree_equal(
        out64,
        simulate_edge_recurrent_izhikevich(p64, e64, n_steps, 0.5, key, dtype="float64"),
    )

    pd64, ed64 = _edge_fixture(n=n, max_delay=3, dtype=jnp.float64)
    pd32, ed32 = _edge_fixture(n=n, max_delay=3, dtype=jnp.float32)
    d64 = simulate_edge_recurrent_izhikevich(pd64, ed64, n_steps, 0.5, key, dtype="float64")
    d32 = simulate_edge_recurrent_izhikevich(pd32, ed32, n_steps, 0.5, key, dtype="float32")
    assert d64[0].dtype == jnp.float64 and d32[0].dtype == jnp.float32
    _assert_tree_equal(
        d64,
        simulate_edge_recurrent_izhikevich(pd64, ed64, n_steps, 0.5, key, dtype="float64"),
    )

    eg64 = _eig_fixture(n=n, dtype=jnp.float64)
    eg32 = _eig_fixture(n=n, dtype=jnp.float32)
    g64 = simulate_eig_izhikevich(eg64, n_steps, 0.5, key, dtype="float64")
    g32 = simulate_eig_izhikevich(eg32, n_steps, 0.5, key, dtype="float32")
    assert g64[0].dtype == jnp.float64 and g32[0].dtype == jnp.float32
    _assert_tree_equal(g64, simulate_eig_izhikevich(eg64, n_steps, 0.5, key, dtype="float64"))
