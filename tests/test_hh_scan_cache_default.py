"""Regression tests: repeated ``simulate_hh`` calls reuse the compiled scan kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_hh import (
    HHMorphology,
    make_hh_params,
    reference_4comp_morphology,
    simulate_hh,
)

_COMPILES = {"n": 0}


def _compile_listener(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1


jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _count_compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["v"])
    return out, _COMPILES["n"] - before


def _chain_morphology(n_comp: int) -> HHMorphology:
    return HHMorphology(
        parents=tuple([-1] + list(range(n_comp - 1))),
        length_um=tuple([10.0] * n_comp),
        radius_um=tuple([1.0] * n_comp),
        ra_ohmcm=5000.0,
    )


def _single_fixture(n: int = 16, n_steps: int = 100):
    labels = ("E",) * (n - 4) + ("Ig",) * 4
    params = make_hh_params(labels)
    rng = np.random.default_rng(7)
    edges = {
        "edge_pre": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_post": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_weight": rng.uniform(0.1, 0.5, size=48).astype(np.float32),
        "edge_receptor": np.zeros(48, dtype=np.int32),
    }
    rec = dict(
        receptor_e_rev=(0.0,),
        receptor_tau_r=(0.2,),
        receptor_tau_d=(2.0,),
        receptor_slope=(5.0,),
        receptor_vth=(-20.0,),
    )
    i_ext = np.full((n_steps, n), 10.0, dtype=np.float32)
    return params, edges, rec, i_ext, n, n_steps


def _mode_kwargs(mode: str):
    params, edges, rec, i_ext, n, n_steps = _single_fixture()
    kw = dict(n_steps=n_steps, dt_ms=0.1, record_v=True, **rec)
    if mode == "plain":
        kw["I_ext"] = jnp.full((n,), 10.0, dtype=jnp.float32)
    elif mode == "edges":
        kw["I_ext"] = jnp.asarray(i_ext)
        kw.update(edges)
    elif mode == "noise":
        kw["I_ext"] = jnp.asarray(i_ext)
        kw.update(edges)
        kw.update(
            ou_tau=np.full((n,), 20.0, dtype=np.float32),
            ou_sigma=np.full((n,), 0.5, dtype=np.float32),
            ou_key=jax.random.PRNGKey(0),
        )
    elif mode == "edges_no_record_v":
        kw["I_ext"] = jnp.asarray(i_ext)
        kw["record_v"] = False
        kw.update(edges)
    elif mode == "multi_dense":
        kw["dt_ms"] = 0.025
        kw["morphology"] = reference_4comp_morphology()
        kw["I_ext_nA"] = np.full((n_steps, n), 0.02, dtype=np.float32)
        kw["stim_comp"] = 2
        kw["record_comp"] = 0
        kw["edge_pre"] = edges["edge_pre"]
        kw["edge_post"] = edges["edge_post"]
        kw["edge_receptor"] = edges["edge_receptor"]
        kw["edge_weight_uS"] = np.full((48,), 0.1, dtype=np.float32)
        kw["edge_pre_comp"] = 0
        kw["edge_post_comp"] = 3
        kw["ou_tau"] = np.full((n,), 20.0, dtype=np.float32)
        kw["ou_sigma"] = np.full((n,), 0.5, dtype=np.float32)
        kw["ou_key"] = jax.random.PRNGKey(0)
    elif mode == "multi_hines_levels":
        kw["dt_ms"] = 0.025
        kw["morphology"] = _chain_morphology(6)
        kw["I_ext"] = jnp.asarray(i_ext)
        kw["stim_comp"] = 2
        kw["record_comp"] = 0
        kw.update(edges)
        kw["edge_pre_comp"] = 0
        kw["edge_post_comp"] = 5
    elif mode == "multi_hines_scan":
        kw["dt_ms"] = 0.025
        kw["morphology"] = _chain_morphology(18)
        kw["I_ext"] = jnp.asarray(i_ext)
        kw["stim_comp"] = 2
        kw["record_comp"] = 0
        kw.update(edges)
        kw["edge_pre_comp"] = 0
        kw["edge_post_comp"] = 17
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return params, kw


def _assert_outputs_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    is_cpu = jax.default_backend() == "cpu"
    for hkey in ("s", "ou"):
        np.testing.assert_array_equal(
            np.asarray(a["held_steps"][hkey]), np.asarray(b["held_steps"][hkey])
        )
    if is_cpu:
        for key in ("spikes", "v", "m", "h", "n", "ou", "s"):
            np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]))
        if "V_mV" in a:
            np.testing.assert_array_equal(np.asarray(a["V_mV"]), np.asarray(b["V_mV"]))
    else:
        # On GPU, jax.ops.segment_sum uses floating-point atomicAdd, which can shift
        # individual float32 reductions by ~1 ULP (amplified slightly during spikes).
        np.testing.assert_array_equal(np.asarray(a["spikes"]), np.asarray(b["spikes"]))
        for key in ("v", "m", "h", "n", "ou", "s"):
            arr_a, arr_b = np.asarray(a[key]), np.asarray(b[key])
            atol = 1e-10 if arr_a.dtype == np.float64 else 1e-3
            rtol = 1e-12 if arr_a.dtype == np.float64 else 1e-5
            np.testing.assert_allclose(arr_a, arr_b, rtol=rtol, atol=atol)
        if "V_mV" in a:
            arr_a, arr_b = np.asarray(a["V_mV"]), np.asarray(b["V_mV"])
            atol = 1e-10 if arr_a.dtype == np.float64 else 1e-3
            rtol = 1e-12 if arr_a.dtype == np.float64 else 1e-5
            np.testing.assert_allclose(arr_a, arr_b, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "mode",
    [
        "plain",
        "edges",
        "noise",
        "edges_no_record_v",
        "multi_dense",
        "multi_hines_levels",
        "multi_hines_scan",
    ],
)
def test_simulate_hh_default_reuses_compiled_scan(mode):
    """Repeated calls with persistent cache off incur 0 backend compiles on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, kw = _mode_kwargs(mode)
        out1, _ = _count_compiles(lambda: simulate_hh(params, **kw))
        out2, c2 = _count_compiles(lambda: simulate_hh(params, **kw))
        out3, c3 = _count_compiles(lambda: simulate_hh(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal(out1, out2)
    _assert_outputs_equal(out1, out3)


def test_simulate_hh_changed_arrays_and_scalars_never_hit_stale_cache():
    """Changing dynamic arrays or scalar options returns exact distinct outputs (0 extra compiles)."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, edges, rec, i_ext, n, n_steps = _single_fixture()
        base_kw = dict(
            n_steps=n_steps,
            dt_ms=0.1,
            record_v=True,
            I_ext=jnp.asarray(i_ext),
            ou_tau=np.full((n,), 20.0, dtype=np.float32),
            ou_sigma=np.full((n,), 0.5, dtype=np.float32),
            ou_key=jax.random.PRNGKey(0),
            noise_gain=1.0,
            receptor_s0=0.1,
            **rec,
            **edges,
        )
        out_a, _ = _count_compiles(lambda: simulate_hh(params, **base_kw))
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so edge weights act"

        # Different I_ext -> 0 extra compiles, distinct output.
        i_ext_15 = jnp.full((n_steps, n), 15.0, dtype=jnp.float32)
        jax.block_until_ready(i_ext_15)
        out_i, c_i = _count_compiles(
            lambda: simulate_hh(params, **{**base_kw, "I_ext": i_ext_15})
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight -> 0 extra compiles, distinct output.
        edges_w = {**edges, "edge_weight": edges["edge_weight"] * np.float32(5.0)}
        out_w, c_w = _count_compiles(lambda: simulate_hh(params, **{**base_kw, **edges_w}))
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

        # Different cell params -> 0 extra compiles, distinct output.
        params_b = make_hh_params(("E",) * (n - 4) + ("Ig",) * 4, overrides={"E": {"Cm_uF_cm2": 1.5}})
        out_p, c_p = _count_compiles(lambda: simulate_hh(params_b, **base_kw))
        assert c_p == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

        # Different receptor_e_rev -> 0 extra compiles, distinct output.
        out_r, c_r = _count_compiles(
            lambda: simulate_hh(params, **{**base_kw, "receptor_e_rev": (-80.0,)})
        )
        assert c_r == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_r["V_mV"]))

        # Different noise_gain -> 0 extra compiles, distinct output.
        out_g, c_g = _count_compiles(
            lambda: simulate_hh(params, **{**base_kw, "noise_gain": 2.5})
        )
        assert c_g == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_g["V_mV"]))

        # Different receptor_s0 -> 0 extra compiles, distinct output.
        out_s, c_s = _count_compiles(
            lambda: simulate_hh(params, **{**base_kw, "receptor_s0": 0.4})
        )
        assert c_s == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_s["V_mV"]))

        # Different dt_ms -> distinct output (0 extra compiles if dt_ms is traced, else recompiled).
        out_dt, _ = _count_compiles(lambda: simulate_hh(params, **{**base_kw, "dt_ms": 0.2}))
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

        # Multi-comp dynamic array change (edge_weight_uS) -> 0 extra compiles, distinct output.
        _, mkw = _mode_kwargs("multi_dense")
        out_m1, _ = _count_compiles(lambda: simulate_hh(params, **mkw))
        mkw2 = {**mkw, "edge_weight_uS": mkw["edge_weight_uS"] * np.float32(5.0)}
        out_m2, c_m2 = _count_compiles(lambda: simulate_hh(params, **mkw2))
        assert c_m2 == 0
        assert not np.array_equal(np.asarray(out_m1["V_mV"]), np.asarray(out_m2["V_mV"]))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_simulate_hh_traced_call_does_not_leak_into_plain_call():
    """Running simulate_hh under jax.grad leaves subsequent plain calls bit-identical."""
    params, edges, rec, i_ext, n, _ = _single_fixture(n=8, n_steps=40)
    kw = dict(n_steps=40, dt_ms=0.1, I_ext=jnp.asarray(i_ext), record_v=True, **rec)
    w = jnp.asarray(edges["edge_weight"])
    base_edges = {k: v for k, v in edges.items() if k != "edge_weight"}
    ref = simulate_hh(params, edge_weight=w, **base_edges, **kw)

    def loss(scale):
        return jnp.mean(simulate_hh(params, edge_weight=scale * w, **base_edges, **kw)["V_mV"])

    grad = jax.grad(loss)(jnp.float32(1.0))
    assert np.isfinite(float(grad))

    after = simulate_hh(params, edge_weight=w, **base_edges, **kw)
    _assert_outputs_equal(ref, after)


@pytest.mark.x64
def test_simulate_hh_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and values."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    params64, edges, rec, i_ext, n, n_steps = _single_fixture(n=8, n_steps=30)
    params32 = params64._replace(**{f: jnp.asarray(getattr(params64, f), jnp.float32) for f in params64._fields})
    kw = dict(n_steps=n_steps, dt_ms=0.1, I_ext=jnp.asarray(i_ext), record_v=True, **rec, **edges)

    out64 = simulate_hh(params64, **kw)
    out32 = simulate_hh(params32, **kw)
    assert out64["V_mV"].dtype == jnp.float64
    assert out32["V_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_mV"])))

    # Re-calling float64 stays float64 and bit-identical.
    out64_b = simulate_hh(params64, **kw)
    _assert_outputs_equal(out64, out64_b)

    # Also check multi-compartment x64 vs float32 separation.
    morph = reference_4comp_morphology()
    mkw = dict(n_steps=n_steps, dt_ms=0.025, morphology=morph, I_ext=jnp.asarray(i_ext), record_v=True, **rec, **edges)
    mout64 = simulate_hh(params64, **mkw)
    mout32 = simulate_hh(params32, **mkw)
    assert mout64["V_mV"].dtype == jnp.float64
    assert mout32["V_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(mout64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(mout32["V_mV"])))
