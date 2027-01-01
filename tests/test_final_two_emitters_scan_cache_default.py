"""Regression tests: repeated calls to the final two scan emitters reuse compiled kernels."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    simulate_dynamic_ei_coupling,
    simulate_receptor_exponential_izhikevich,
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
    custom_vq: bool = False,
    all_receptors: bool = False,
    zero_delay_array: bool = False,
    dtype=jnp.float32,
):
    rng = np.random.default_rng(13)
    inh = np.arange(n) >= (n - 4)
    if n_edges > 0:
        pre = rng.integers(0, n, size=n_edges, dtype=np.int32)
        post = rng.integers(0, n, size=n_edges, dtype=np.int32)
        weight = (rng.uniform(0.5, 2.5, size=n_edges) * np.where(inh[pre], -1.0, 1.0)).astype(
            np.float32
        )
        if all_receptors:
            rec = (np.arange(n_edges, dtype=np.int32) % 4).astype(np.int32)
        else:
            rec = rng.integers(0, 2, size=n_edges, dtype=np.int32)
        tau = np.where(rec == 0, 2.0, 5.0).astype(np.float32)
        delay = np.zeros(n_edges, dtype=np.int32) if zero_delay_array else None
    else:
        pre = np.zeros((0,), dtype=np.int32)
        post = np.zeros((0,), dtype=np.int32)
        weight = np.zeros((0,), dtype=np.float32)
        rec = np.zeros((0,), dtype=np.int32)
        tau = np.zeros((0,), dtype=np.float32)
        delay = np.zeros((0,), dtype=np.int32) if zero_delay_array else None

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
        delay_steps=jnp.asarray(delay, jnp.int32) if delay is not None else None,
    )
    return params, edges


def _two_neuron_params(*, custom_vq: bool = False, dtype=jnp.float32) -> IzhikevichParams:
    inh = np.array([False, True])
    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    return IzhikevichParams(
        v0=jnp.full((2,), -65.0, dtype=dtype),
        u0=jnp.full((2,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((2,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.asarray([12.0, 8.0], dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.zeros((2, 2), dtype=dtype),
        source_scale=jnp.ones((2,), dtype=dtype),
        labels=("E", "I"),
        layer_labels=("L4", "L4"),
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )


def _make_case(mode: str):
    n = 16
    n_steps = 60
    dt_ms = 0.5
    key = jax.random.PRNGKey(3)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    per_neuron_noise = jnp.linspace(0.1, 0.9, n, dtype=jnp.float32)

    if mode == "rec_plain":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "rec_schedule_mask_noise_scalar":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params,
            edges,
            n_steps,
            0.25,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_scale=0.3,
        )
    if mode == "rec_noise_per_neuron":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params,
            edges,
            n_steps,
            0.2,
            key,
            noise_scale=per_neuron_noise,
        )
    if mode == "rec_custom_vq":
        params, edges = _edge_fixture(n=n, custom_vq=True)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "rec_zero_edges":
        params, edges = _edge_fixture(n=n, n_edges=0)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "rec_zero_steps":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, 0, dt_ms, key
        )
    if mode == "rec_all_receptors":
        params, edges = _edge_fixture(n=n, all_receptors=True, zero_delay_array=True)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "dei_plain":
        params = _two_neuron_params()
        return lambda: simulate_dynamic_ei_coupling(params, 100, 0.1, key)
    if mode == "dei_custom_params":
        params = _two_neuron_params()
        return lambda: simulate_dynamic_ei_coupling(
            params,
            150,
            0.5,
            key,
            g_ei=10.0,
            g_ie=5.0,
            tau_syn_e_ms=2.5,
            tau_syn_i_ms=15.0,
        )
    if mode == "dei_custom_vq":
        params = _two_neuron_params(custom_vq=True)
        return lambda: simulate_dynamic_ei_coupling(params, 100, 0.1, key)
    if mode == "dei_zero_steps":
        params = _two_neuron_params()
        return lambda: simulate_dynamic_ei_coupling(params, 0, 0.1, key)
    raise ValueError(f"unknown mode: {mode}")


_ALL_MODES = [
    "rec_plain",
    "rec_schedule_mask_noise_scalar",
    "rec_noise_per_neuron",
    "rec_custom_vq",
    "rec_zero_edges",
    "rec_zero_steps",
    "rec_all_receptors",
    "dei_plain",
    "dei_custom_params",
    "dei_custom_vq",
    "dei_zero_steps",
]


@pytest.mark.parametrize("mode", _ALL_MODES)
def test_repeat_calls_do_not_recompile(mode):
    """Repeated identical calls with compilation cache disabled must have c2 == 0 and c3 == 0."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _make_case(mode)
        out1, _ = _count_compiles(fn)
        out2, c2 = _count_compiles(fn)
        out3, c3 = _count_compiles(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} time(s)"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} time(s)"
        _assert_tree_equal(out1, out2)
        _assert_tree_equal(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_runtime_changes_do_not_recompile_or_hit_stale_cache():
    """Changing runtime arrays, weights, cell params, dt_ms, or coupling/receptor params never hits stale cache or recompiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        n, n_steps = 16, 60
        key1 = jax.random.PRNGKey(5)
        key2 = jax.random.PRNGKey(6)
        params, edges = _edge_fixture(n=n, all_receptors=True)

        # Warm receptor_exponential kernel
        r0, _ = _count_compiles(
            lambda: simulate_receptor_exponential_izhikevich(
                params, edges, n_steps, 0.5, key1
            )
        )
        # Repeat identical -> 0 compiles
        r0_rep, c = _count_compiles(
            lambda: simulate_receptor_exponential_izhikevich(
                params, edges, n_steps, 0.5, key1
            )
        )
        assert c == 0
        _assert_tree_equal(r0, r0_rep)

        # Different cell params (drive, a, b, c, d, v0, u0, source_scale)
        p2 = replace(
            params,
            drive=params.drive + 2.0,
            a=params.a * 1.1,
            b=params.b * 0.9,
            c=params.c - 1.0,
            d=params.d + 0.5,
            v0=params.v0 + 0.5,
            u0=params.u0 - 0.5,
            source_scale=params.source_scale * 2.0,
        )
        r_p, c = _count_compiles(
            lambda: simulate_receptor_exponential_izhikevich(p2, edges, n_steps, 0.5, key1)
        )
        assert c == 0 and not np.array_equal(np.asarray(r0[0]), np.asarray(r_p[0]))

        # Different weights and receptor indices
        e2 = replace(
            edges,
            weight=edges.weight * 1.5,
            receptor_index=(edges.receptor_index + 1) % 4,
            pre=jnp.roll(edges.pre, 1),
            post=jnp.roll(edges.post, 2),
        )
        r_e, c = _count_compiles(
            lambda: simulate_receptor_exponential_izhikevich(params, e2, n_steps, 0.5, key1)
        )
        assert c == 0
        assert not np.array_equal(
            np.asarray(r0[3]["tau_per_edge"]), np.asarray(r_e[3]["tau_per_edge"])
        )

        # Different dt_ms
        r_dt, c = _count_compiles(
            lambda: simulate_receptor_exponential_izhikevich(
                params, edges, n_steps, 0.25, key1
            )
        )
        assert c == 0 and not np.array_equal(np.asarray(r0[0]), np.asarray(r_dt[0]))

        # Different drive_schedule, silence_mask, scalar noise_scale, key
        sched = jnp.full((n_steps, n), 3.0, dtype=jnp.float32)
        mask = jnp.ones((n,), dtype=jnp.float32).at[1].set(0.0)
        r_opt, c = _count_compiles(
            lambda: simulate_receptor_exponential_izhikevich(
                params,
                edges,
                n_steps,
                0.5,
                key2,
                drive_schedule=sched,
                silence_mask=mask,
                noise_scale=0.8,
            )
        )
        assert c == 0 and not np.array_equal(np.asarray(r0[0]), np.asarray(r_opt[0]))

        # Warm dynamic_ei_coupling kernel
        dp = _two_neuron_params()
        d0, _ = _count_compiles(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.1, key1)
        )
        d0_rep, c = _count_compiles(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.1, key1)
        )
        assert c == 0
        _assert_tree_equal(d0, d0_rep)

        # Different cell params
        dp2 = replace(
            dp,
            drive=dp.drive + 3.0,
            a=dp.a * 1.1,
            b=dp.b * 0.9,
            c=dp.c - 1.0,
            d=dp.d + 0.5,
            v0=dp.v0 + 0.5,
            u0=dp.u0 - 0.5,
            source_scale=dp.source_scale * 2.0,
        )
        d_p, c = _count_compiles(
            lambda: simulate_dynamic_ei_coupling(dp2, 120, 0.1, key1)
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_p[0]))

        # Different dt_ms, g_ei, g_ie, tau_syn_e_ms, tau_syn_i_ms, key
        d_dt, c = _count_compiles(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.25, key1)
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_dt[0]))

        d_g, c = _count_compiles(
            lambda: simulate_dynamic_ei_coupling(
                dp, 120, 0.1, key1, g_ei=15.0, g_ie=8.0, tau_syn_e_ms=3.0, tau_syn_i_ms=20.0
            )
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_g[0]))

        d_k, c = _count_compiles(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.1, key2)
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_k[0]))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_traced_grad_does_not_leak_into_plain_calls():
    """jax.grad through both emitters yields finite gradients and leaves plain calls bit-identical."""
    key = jax.random.PRNGKey(31)

    # receptor_exponential
    p, e = _edge_fixture(n=8, n_edges=24, all_receptors=True)
    ref_r = simulate_receptor_exponential_izhikevich(p, e, 25, 0.5, key, noise_scale=0.4)
    g_r = jax.grad(
        lambda d, w, ns, dt: jnp.mean(
            simulate_receptor_exponential_izhikevich(
                replace(p, drive=d), replace(e, weight=w), 25, dt, key, noise_scale=ns
            )[0]
        ),
        argnums=(0, 1, 2, 3),
    )(p.drive, e.weight, jnp.float32(0.4), jnp.float32(0.5))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_r)
    _assert_tree_equal(
        ref_r, simulate_receptor_exponential_izhikevich(p, e, 25, 0.5, key, noise_scale=0.4)
    )

    # dynamic_ei_coupling
    dp = _two_neuron_params()
    ref_d = simulate_dynamic_ei_coupling(dp, 40, 0.1, key, g_ei=5.0, g_ie=3.0)
    g_d = jax.grad(
        lambda d, gei, gie, taue, taui, dt: jnp.mean(
            simulate_dynamic_ei_coupling(
                replace(dp, drive=d),
                40,
                dt,
                key,
                g_ei=gei,
                g_ie=gie,
                tau_syn_e_ms=taue,
                tau_syn_i_ms=taui,
            )[0]
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(
        dp.drive,
        jnp.float32(5.0),
        jnp.float32(3.0),
        jnp.float32(5.0),
        jnp.float32(10.0),
        jnp.float32(0.1),
    )
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_d)
    _assert_tree_equal(
        ref_d, simulate_dynamic_ei_coupling(dp, 40, 0.1, key, g_ei=5.0, g_ie=3.0)
    )


@pytest.mark.x64
def test_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves output dtypes and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    key = jax.random.PRNGKey(41)

    p64, e64 = _edge_fixture(n=8, dtype=jnp.float64)
    p32, e32 = _edge_fixture(n=8, dtype=jnp.float32)

    r64, _ = _count_compiles(
        lambda: simulate_receptor_exponential_izhikevich(p64, e64, 25, 0.5, key, dtype="float64")
    )
    r32, _ = _count_compiles(
        lambda: simulate_receptor_exponential_izhikevich(p32, e32, 25, 0.5, key, dtype="float32")
    )
    assert r64[0].dtype == jnp.float64 and r32[0].dtype == jnp.float32
    r64_rep, c64 = _count_compiles(
        lambda: simulate_receptor_exponential_izhikevich(p64, e64, 25, 0.5, key, dtype="float64")
    )
    assert c64 == 0
    _assert_tree_equal(r64, r64_rep)
    r32_rep, c32 = _count_compiles(
        lambda: simulate_receptor_exponential_izhikevich(p32, e32, 25, 0.5, key, dtype="float32")
    )
    assert c32 == 0
    _assert_tree_equal(r32, r32_rep)

    dp64 = _two_neuron_params(dtype=jnp.float64)
    dp32 = _two_neuron_params(dtype=jnp.float32)

    d64, _ = _count_compiles(
        lambda: simulate_dynamic_ei_coupling(dp64, 40, 0.1, key, dtype="float64")
    )
    d32, _ = _count_compiles(
        lambda: simulate_dynamic_ei_coupling(dp32, 40, 0.1, key, dtype="float32")
    )
    assert d64[0].dtype == jnp.float64 and d32[0].dtype == jnp.float32
    d64_rep, cd64 = _count_compiles(
        lambda: simulate_dynamic_ei_coupling(dp64, 40, 0.1, key, dtype="float64")
    )
    assert cd64 == 0
    _assert_tree_equal(d64, d64_rep)
    d32_rep, cd32 = _count_compiles(
        lambda: simulate_dynamic_ei_coupling(dp32, 40, 0.1, key, dtype="float32")
    )
    assert cd32 == 0
    _assert_tree_equal(d32, d32_rep)
