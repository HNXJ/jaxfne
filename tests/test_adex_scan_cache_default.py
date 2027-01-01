"""Regression tests: repeated ``simulate_adex`` calls reuse the compiled scan kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_adex import make_adex_params, simulate_adex


def _fixture():
    labels = ("E",) * 12 + ("PV",) * 4
    n = len(labels)
    params = make_adex_params(labels)
    rng = np.random.default_rng(7)
    edges = {
        "edge_pre": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_post": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_weight_nS": rng.uniform(0.1, 0.5, size=48).astype(np.float32),
        "edge_receptor": np.zeros(48, dtype=np.int32),
        "edge_delay_steps": rng.integers(1, 5, size=48, dtype=np.int32),
    }
    return params, edges, n


_COMPILES = {"n": 0}


def _compile_listener(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1


jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _count_compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["V_mV"])
    return out, _COMPILES["n"] - before


@pytest.mark.parametrize("mode", ["plain", "ext", "event"])
def test_simulate_adex_default_reuses_compiled_scan(mode):
    """Repeated calls with default _scan_cache=None and persistent cache off do 0 backend compiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, edges, n = _fixture()
        kw = dict(
            n_steps=60,
            dt_ms=0.1,
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(2.0,),
            decay="exp",
            I_ext_pA=jnp.full((n,), 400.0, dtype=jnp.float32),
            record_v=True,
            **edges,
        )
        if mode == "ext":
            kw.update(
                ext_targets=np.arange(0, 8, dtype=np.int32),
                ext_lambda=0.05,
                ext_weight_nS=0.5,
                ext_receptor=0,
                ext_delay_steps=2,
                key=jax.random.PRNGKey(0),
            )
        elif mode == "event":
            kw["edge_delivery"] = "event"

        out1, _ = _count_compiles(lambda: simulate_adex(params, **kw))
        out2, c2 = _count_compiles(lambda: simulate_adex(params, **kw))
        out3, c3 = _count_compiles(lambda: simulate_adex(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    np.testing.assert_array_equal(np.asarray(out1["V_mV"]), np.asarray(out2["V_mV"]))
    np.testing.assert_array_equal(np.asarray(out1["spikes"]), np.asarray(out2["spikes"]))
    np.testing.assert_array_equal(np.asarray(out1["V_mV"]), np.asarray(out3["V_mV"]))
    np.testing.assert_array_equal(np.asarray(out1["spikes"]), np.asarray(out3["spikes"]))


def test_simulate_adex_changed_arrays_and_configs_never_hit_stale_cache():
    """Changing dynamic arrays or static config returns exact distinct outputs (zero stale hits)."""
    params, edges, n = _fixture()
    base_kw = dict(
        n_steps=100,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 700.0, dtype=jnp.float32),
        record_v=True,
        **edges,
    )
    out_a = simulate_adex(params, **base_kw)
    assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so edge weights act"

    # Same shape/dtype, different dynamic array value -> 0 extra compiles, distinct output.
    kw_i = {**base_kw, "I_ext_pA": jnp.full((n,), 500.0, dtype=jnp.float32)}
    out_i, c_i = _count_compiles(lambda: simulate_adex(params, **kw_i))
    assert c_i == 0
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

    # Different edge weights -> 0 extra compiles, distinct output.
    edges_w = {**edges, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(3.0)}
    out_w, c_w = _count_compiles(lambda: simulate_adex(params, **{**base_kw, **edges_w}))
    assert c_w == 0
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

    # Different cell params -> 0 extra compiles, distinct output.
    params_b = make_adex_params(("E",) * 12 + ("PV",) * 4, overrides={"E": {"C_pF": 150.0}})
    out_p, c_p = _count_compiles(lambda: simulate_adex(params_b, **base_kw))
    assert c_p == 0
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

    # Different scalar ext_lambda -> 0 extra compiles on second scalar value, distinct output.
    ext_kw = dict(
        **base_kw,
        ext_targets=np.arange(0, 8, dtype=np.int32),
        ext_weight_nS=1.5,
        ext_receptor=0,
        ext_delay_steps=2,
        key=jax.random.PRNGKey(3),
    )
    out_e1 = simulate_adex(params, ext_lambda=0.05, **ext_kw)
    out_e2, c_e2 = _count_compiles(lambda: simulate_adex(params, ext_lambda=0.8, **ext_kw))
    assert c_e2 == 0
    assert not np.array_equal(np.asarray(out_e1["V_mV"]), np.asarray(out_e2["V_mV"]))

    # Different static dt_ms -> distinct output.
    out_dt = simulate_adex(params, **{**base_kw, "dt_ms": 0.2})
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

    # Different static decay -> distinct output.
    out_dec = simulate_adex(params, **{**base_kw, "decay": "euler"})
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dec["V_mV"]))


def test_simulate_adex_explicit_scan_cache_still_works():
    """Passing an explicit _scan_cache dict works cleanly and never replays stale weights."""
    params, edges, n = _fixture()
    cache: dict = {}
    kw_a = dict(
        n_steps=100,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 700.0, dtype=jnp.float32),
        record_v=True,
        _scan_cache=cache,
        **edges,
    )
    out1 = simulate_adex(params, **kw_a)
    assert bool(np.any(np.asarray(out1["spikes"]))), "fixture must spike so edge weights act"
    out2, c2 = _count_compiles(lambda: simulate_adex(params, **kw_a))
    assert c2 == 0
    np.testing.assert_array_equal(np.asarray(out1["V_mV"]), np.asarray(out2["V_mV"]))

    # Even reusing the same dict with different weights must not replay stale weights.
    kw_b = {**kw_a, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(4.0)}
    out_b = simulate_adex(params, **kw_b)
    out_b_fresh = simulate_adex(params, **{k: v for k, v in kw_b.items() if k != "_scan_cache"})
    np.testing.assert_array_equal(np.asarray(out_b["V_mV"]), np.asarray(out_b_fresh["V_mV"]))
    assert not np.array_equal(np.asarray(out1["V_mV"]), np.asarray(out_b["V_mV"]))


def test_simulate_adex_traced_call_does_not_leak_into_plain_call():
    """Running simulate_adex under jax.grad must leave subsequent plain calls bit-identical."""
    params, edges, n = _fixture()
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        record_v=True,
        **edges,
    )
    i_ext = jnp.full((n,), 350.0, dtype=jnp.float32)
    ref = simulate_adex(params, I_ext_pA=i_ext, **kw)

    grad = jax.grad(lambda x: jnp.mean(simulate_adex(params, I_ext_pA=x, **kw)["V_mV"]))(i_ext)
    assert np.all(np.isfinite(np.asarray(grad)))

    after = simulate_adex(params, I_ext_pA=i_ext, **kw)
    np.testing.assert_array_equal(np.asarray(after["V_mV"]), np.asarray(ref["V_mV"]))
    np.testing.assert_array_equal(np.asarray(after["spikes"]), np.asarray(ref["spikes"]))


@pytest.mark.x64
def test_simulate_adex_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and values."""
    labels = ("E",) * 8
    n = len(labels)
    params64 = make_adex_params(labels)
    params32 = params64._replace(**{f: jnp.asarray(getattr(params64, f), jnp.float32) for f in params64._fields[:-1]})
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 350.0, dtype=jnp.float32),
        record_v=True,
    )
    out64 = simulate_adex(params64, **kw)
    out32 = simulate_adex(params32, **kw)
    assert out64["V_mV"].dtype == jnp.float64
    assert out32["V_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_mV"])))
