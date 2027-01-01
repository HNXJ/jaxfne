"""Regression tests: repeated ``simulate_adex2comp`` calls reuse the compiled scan kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_adex import make_adex_params
from jaxfne.emitters_adex2comp import make_adex2comp_matched_params, simulate_adex2comp


def _fixture():
    labels = ("E",) * 12 + ("PV",) * 4
    n = len(labels)
    base = make_adex_params(labels)
    params = make_adex2comp_matched_params(base, alpha_soma=0.6, g_c_nS=10.0)
    rng = np.random.default_rng(7)
    edges = {
        "edge_pre": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_post": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_weight_nS": rng.uniform(0.1, 0.5, size=48).astype(np.float32),
        "edge_receptor": np.zeros(48, dtype=np.int32),
        "edge_delay_steps": rng.integers(1, 5, size=48, dtype=np.int32),
    }
    return base, params, edges, n


_COMPILES = {"n": 0}


def _compile_listener(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1


jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _count_compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["V_s_mV"])
    return out, _COMPILES["n"] - before


@pytest.mark.parametrize("mode", ["event", "all_edges", "ext", "groups"])
def test_simulate_adex2comp_default_reuses_compiled_scan(mode):
    """Repeated calls with persistent cache off incur 0 backend compiles on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        _, params, edges, n = _fixture()
        kw = dict(
            n_steps=60,
            dt_ms=0.1,
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(2.0,),
            receptor_comp=(0,),
            decay="exp",
            I_ext_s_pA=jnp.full((n,), 400.0, dtype=jnp.float32),
            record_v=True,
            edge_delivery="all_edges" if mode == "all_edges" else "event",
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
        elif mode == "groups":
            masks = np.zeros((2, n), dtype=bool)
            masks[0, :12] = True
            masks[1, 12:] = True
            kw["group_masks"] = masks

        out1, _ = _count_compiles(lambda: simulate_adex2comp(params, **kw))
        out2, c2 = _count_compiles(lambda: simulate_adex2comp(params, **kw))
        out3, c3 = _count_compiles(lambda: simulate_adex2comp(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    for key in ("V_s_mV", "V_d_mV", "spikes", "I_ax_solved_pA"):
        np.testing.assert_array_equal(np.asarray(out1[key]), np.asarray(out2[key]))
        np.testing.assert_array_equal(np.asarray(out1[key]), np.asarray(out3[key]))
    if mode == "groups":
        np.testing.assert_array_equal(np.asarray(out1["v_s_mean_mV"]), np.asarray(out2["v_s_mean_mV"]))
        np.testing.assert_array_equal(np.asarray(out1["v_s_mean_mV"]), np.asarray(out3["v_s_mean_mV"]))


def test_simulate_adex2comp_changed_arrays_and_configs_never_hit_stale_cache():
    """Changing dynamic arrays or static config returns exact distinct outputs (zero stale hits)."""
    base, params, edges, n = _fixture()
    base_kw = dict(
        n_steps=100,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        receptor_comp=(0,),
        decay="exp",
        I_ext_s_pA=jnp.full((n,), 700.0, dtype=jnp.float32),
        record_v=True,
        edge_delivery="event",
        **edges,
    )
    out_a = simulate_adex2comp(params, **base_kw)
    assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so edge weights act"

    # Different I_ext_s_pA -> 0 extra compiles, distinct output.
    out_i, c_i = _count_compiles(
        lambda: simulate_adex2comp(
            params, **{**base_kw, "I_ext_s_pA": jnp.full((n,), 500.0, dtype=jnp.float32)}
        )
    )
    assert c_i == 0
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_i["V_s_mV"]))

    # Different edge weights -> 0 extra compiles, distinct output.
    edges_w = {**edges, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(3.0)}
    out_w, c_w = _count_compiles(lambda: simulate_adex2comp(params, **{**base_kw, **edges_w}))
    assert c_w == 0
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_w["V_s_mV"]))

    # Different cell params -> 0 extra compiles, distinct output.
    params_b = make_adex2comp_matched_params(
        make_adex_params(("E",) * 12 + ("PV",) * 4, overrides={"E": {"C_pF": 150.0}}),
        alpha_soma=0.6,
        g_c_nS=10.0,
    )
    out_p, c_p = _count_compiles(lambda: simulate_adex2comp(params_b, **base_kw))
    assert c_p == 0
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_p["V_s_mV"]))

    # Different scalar ext_lambda and receptor_reversal_mV -> 0 extra compiles on second call.
    ext_kw = dict(
        **base_kw,
        ext_targets=np.arange(0, 8, dtype=np.int32),
        ext_weight_nS=1.5,
        ext_receptor=0,
        ext_delay_steps=2,
        key=jax.random.PRNGKey(3),
    )
    out_e1 = simulate_adex2comp(params, ext_lambda=0.05, **ext_kw)
    out_e2, c_e2 = _count_compiles(lambda: simulate_adex2comp(params, ext_lambda=0.8, **ext_kw))
    assert c_e2 == 0
    assert not np.array_equal(np.asarray(out_e1["V_s_mV"]), np.asarray(out_e2["V_s_mV"]))

    ext_rev_kw = {**ext_kw, "receptor_reversal_mV": (-70.0,)}
    out_r, c_r = _count_compiles(lambda: simulate_adex2comp(params, ext_lambda=0.8, **ext_rev_kw))
    assert c_r == 0
    assert not np.array_equal(np.asarray(out_e2["V_s_mV"]), np.asarray(out_r["V_s_mV"]))

    # Different static dt_ms and decay -> distinct outputs.
    out_dt = simulate_adex2comp(params, **{**base_kw, "dt_ms": 0.2})
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_dt["V_s_mV"]))
    out_dec = simulate_adex2comp(params, **{**base_kw, "decay": "euler"})
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_dec["V_s_mV"]))


def test_simulate_adex2comp_traced_call_does_not_leak_into_plain_call():
    """Running simulate_adex2comp under jax.grad leaves subsequent plain calls bit-identical."""
    _, params, edges, n = _fixture()
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        receptor_comp=(0,),
        decay="exp",
        record_v=True,
        edge_delivery="event",
        **edges,
    )
    i_ext = jnp.full((n,), 350.0, dtype=jnp.float32)
    ref = simulate_adex2comp(params, I_ext_s_pA=i_ext, **kw)

    grad = jax.grad(lambda x: jnp.mean(simulate_adex2comp(params, I_ext_s_pA=x, **kw)["V_s_mV"]))(i_ext)
    assert np.all(np.isfinite(np.asarray(grad)))

    after = simulate_adex2comp(params, I_ext_s_pA=i_ext, **kw)
    for key in ("V_s_mV", "V_d_mV", "spikes"):
        np.testing.assert_array_equal(np.asarray(after[key]), np.asarray(ref[key]))


@pytest.mark.x64
def test_simulate_adex2comp_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and values."""
    labels = ("E",) * 8
    n = len(labels)
    base64 = make_adex_params(labels)
    p64 = make_adex2comp_matched_params(base64, alpha_soma=0.6, g_c_nS=10.0)
    p32 = p64._replace(**{f: jnp.asarray(getattr(p64, f), jnp.float32) for f in p64._fields[:-2]})
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        receptor_comp=(0,),
        decay="exp",
        I_ext_s_pA=jnp.full((n,), 350.0, dtype=jnp.float32),
        record_v=True,
    )
    out64 = simulate_adex2comp(p64, **kw)
    out32 = simulate_adex2comp(p32, **kw)
    assert out64["V_s_mV"].dtype == jnp.float64
    assert out32["V_s_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_s_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_s_mV"])))
