"""Regression tests: repeated ``simulate_hh_batch`` calls reuse the compiled batch kernel."""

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
    simulate_hh_batch,
)

_COMPILES = {"n": 0}


def _compile_listener(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1


jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _count_compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    for leaf in jax.tree_util.tree_leaves(out):
        if isinstance(leaf, jax.Array):
            leaf.block_until_ready()
    return out, _COMPILES["n"] - before


def _chain_morphology(n_comp: int) -> HHMorphology:
    return HHMorphology(
        parents=tuple([-1] + list(range(n_comp - 1))),
        length_um=tuple([10.0] * n_comp),
        radius_um=tuple([1.0] * n_comp),
        ra_ohmcm=5000.0,
    )


def _batch_fixture(n: int = 16, n_steps: int = 100, b: int = 3):
    labels = ("E",) * (n - 4) + ("Ig",) * 4
    params = make_hh_params(labels)
    rng = np.random.default_rng(7)
    pre = rng.integers(0, n, size=48, dtype=np.int32)
    post = rng.integers(0, n, size=48, dtype=np.int32)
    w = rng.uniform(0.1, 0.5, size=48).astype(np.float32)
    rec_idx = np.zeros(48, dtype=np.int32)
    rec = dict(
        receptor_e_rev=(0.0,),
        receptor_tau_r=(0.2,),
        receptor_tau_d=(2.0,),
        receptor_slope=(5.0,),
        receptor_vth=(-20.0,),
    )
    return params, pre, post, w, rec_idx, rec, n, n_steps, b


def _mode_kwargs(mode: str):
    params, pre, post, w, rec_idx, rec, n, n_steps, b = _batch_fixture()
    shared = dict(edge_pre=pre, edge_post=post, edge_receptor=rec_idx, record_v=True, **rec)
    if mode == "single_const":
        i_ext_b = np.full((b, n), 10.0, dtype=np.float32)
        i_ext_b[:, 0] = [8.0, 10.0, 12.0]
        w_b = np.stack([w * s for s in (0.8, 1.0, 1.2)], axis=0)
        kw = dict(n_steps=n_steps, dt_ms=0.1, batch={"I_ext": i_ext_b, "edge_weight": w_b}, **shared)
    elif mode == "single_timevarying":
        i_ext_b = np.full((b, n_steps, n), 10.0, dtype=np.float32)
        i_ext_b[:, :, 0] = np.array([8.0, 10.0, 12.0], dtype=np.float32)[:, None]
        w_b = np.stack([w * s for s in (0.8, 1.0, 1.2)], axis=0)
        v0_b = np.full((b, n), -70.0, dtype=np.float32)
        v0_b[:, 0] = [-72.0, -70.0, -68.0]
        kw = dict(
            n_steps=n_steps,
            dt_ms=0.1,
            batch={"I_ext": i_ext_b, "edge_weight": w_b, "V0_mV": v0_b},
            **shared,
        )
    elif mode == "noise":
        keys = jax.random.split(jax.random.PRNGKey(0), b)
        gains = np.asarray([1.0, 0.5, 2.0], dtype=np.float32)
        kw = dict(
            n_steps=n_steps,
            dt_ms=0.1,
            batch={"ou_key": keys, "noise_gain": gains},
            edge_weight=w,
            I_ext=np.full((n,), 6.0, dtype=np.float32),
            ou_sigma=np.full((n,), 1.0, dtype=np.float32),
            ou_tau=np.full((n,), 20.0, dtype=np.float32),
            **shared,
        )
    elif mode == "no_record_v":
        i_ext_b = np.full((b, n), 10.0, dtype=np.float32)
        shared["record_v"] = False
        kw = dict(n_steps=n_steps, dt_ms=0.1, batch={"I_ext": i_ext_b}, edge_weight=w, **shared)
    elif mode == "multi_dense":
        nA_b = np.full((b, n), 0.02, dtype=np.float32)
        nA_b[:, 0] = [0.02, 0.025, 0.03]
        uS_b = np.stack([np.full((48,), s, dtype=np.float32) for s in (0.08, 0.1, 0.12)], axis=0)
        kw = dict(
            n_steps=n_steps,
            dt_ms=0.025,
            batch={"I_ext_nA": nA_b, "edge_weight_uS": uS_b},
            morphology=reference_4comp_morphology(),
            stim_comp=2,
            record_comp=0,
            edge_pre_comp=0,
            edge_post_comp=3,
            **shared,
        )
    elif mode == "multi_hines_levels":
        i_ext_b = np.full((b, n_steps, n), 10.0, dtype=np.float32)
        i_ext_b[:, :, 0] = np.array([8.0, 10.0, 12.0], dtype=np.float32)[:, None]
        w_b = np.stack([w * s for s in (0.8, 1.0, 1.2)], axis=0)
        kw = dict(
            n_steps=n_steps,
            dt_ms=0.025,
            batch={"I_ext": i_ext_b, "edge_weight": w_b},
            morphology=_chain_morphology(6),
            stim_comp=2,
            record_comp=0,
            edge_pre_comp=0,
            edge_post_comp=5,
            **shared,
        )
    elif mode == "multi_hines_scan":
        i_ext_b = np.full((b, n), 10.0, dtype=np.float32)
        i_ext_b[:, 0] = [8.0, 10.0, 12.0]
        w_b = np.stack([w * s for s in (0.8, 1.0, 1.2)], axis=0)
        kw = dict(
            n_steps=n_steps,
            dt_ms=0.025,
            batch={"I_ext": i_ext_b, "edge_weight": w_b},
            morphology=_chain_morphology(18),
            stim_comp=2,
            record_comp=0,
            edge_pre_comp=0,
            edge_post_comp=17,
            **shared,
        )
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return params, kw


def _assert_outputs_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for hkey in ("s", "ou"):
        np.testing.assert_array_equal(
            np.asarray(a["held_steps"][hkey]), np.asarray(b["held_steps"][hkey])
        )
    if jax.default_backend() == "cpu":
        for key in ("spikes", "v", "m", "h", "n", "ou", "s"):
            np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]))
        if "V_mV" in a:
            np.testing.assert_array_equal(np.asarray(a["V_mV"]), np.asarray(b["V_mV"]))
    else:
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
        "single_const",
        "single_timevarying",
        "noise",
        "no_record_v",
        "multi_dense",
        "multi_hines_levels",
        "multi_hines_scan",
    ],
)
def test_simulate_hh_batch_default_reuses_compiled_scan(mode):
    """Repeated calls with persistent cache off incur 0 backend compiles on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, kw = _mode_kwargs(mode)
        out1, _ = _count_compiles(lambda: simulate_hh_batch(params, **kw))
        out2, c2 = _count_compiles(lambda: simulate_hh_batch(params, **kw))
        out3, c3 = _count_compiles(lambda: simulate_hh_batch(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal(out1, out2)
    _assert_outputs_equal(out1, out3)


def test_simulate_hh_batch_changed_inputs_never_hit_stale_cache():
    """Changing dynamic arrays, params, dt_ms, batch size, or morphology gives distinct outputs."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, pre, post, w, rec_idx, rec, n, n_steps, b = _batch_fixture()
        i_ext_b = np.full((b, n), 10.0, dtype=np.float32)
        w_b = np.stack([w * s for s in (0.8, 1.0, 1.2)], axis=0)
        base_kw = dict(
            n_steps=n_steps,
            dt_ms=0.1,
            record_v=True,
            edge_pre=pre,
            edge_post=post,
            edge_receptor=rec_idx,
            ou_tau=np.full((n,), 20.0, dtype=np.float32),
            ou_sigma=np.full((n,), 0.5, dtype=np.float32),
            ou_key=jax.random.PRNGKey(0),
            noise_gain=1.0,
            receptor_s0=0.1,
            **rec,
        )
        out_a, _ = _count_compiles(
            lambda: simulate_hh_batch(params, batch={"I_ext": i_ext_b, "edge_weight": w_b}, **base_kw)
        )
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike"

        # Different I_ext -> 0 extra compiles, distinct output.
        out_i, c_i = _count_compiles(
            lambda: simulate_hh_batch(
                params, batch={"I_ext": i_ext_b + np.float32(5.0), "edge_weight": w_b}, **base_kw
            )
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight -> 0 extra compiles, distinct output.
        out_w, c_w = _count_compiles(
            lambda: simulate_hh_batch(
                params, batch={"I_ext": i_ext_b, "edge_weight": w_b * np.float32(5.0)}, **base_kw
            )
        )
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

        # Different params -> 0 extra compiles, distinct output.
        params_b = make_hh_params(("E",) * (n - 4) + ("Ig",) * 4, overrides={"E": {"Cm_uF_cm2": 1.5}})
        out_p, c_p = _count_compiles(
            lambda: simulate_hh_batch(params_b, batch={"I_ext": i_ext_b, "edge_weight": w_b}, **base_kw)
        )
        assert c_p == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

        # Different receptor_e_rev -> 0 extra compiles, distinct output.
        out_r, c_r = _count_compiles(
            lambda: simulate_hh_batch(
                params,
                batch={"I_ext": i_ext_b, "edge_weight": w_b},
                **{**base_kw, "receptor_e_rev": (-80.0,)},
            )
        )
        assert c_r == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_r["V_mV"]))

        # Different dt_ms -> distinct output.
        out_dt, _ = _count_compiles(
            lambda: simulate_hh_batch(
                params,
                batch={"I_ext": i_ext_b, "edge_weight": w_b},
                **{**base_kw, "dt_ms": 0.2},
            )
        )
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

        # Different batch size B=2 -> distinct shape and matching rows.
        out_b2, _ = _count_compiles(
            lambda: simulate_hh_batch(
                params, batch={"I_ext": i_ext_b[:2], "edge_weight": w_b[:2]}, **base_kw
            )
        )
        assert out_b2["V_mV"].shape == (2, n_steps, n)
        np.testing.assert_allclose(
            np.asarray(out_b2["V_mV"]), np.asarray(out_a["V_mV"][:2]), rtol=0, atol=1e-1
        )

        # Different noise_gain starting from 0.0 in element 0 -> later elements stay live.
        gains_z = np.asarray([0.0, 2.0, 4.0], dtype=np.float32)
        noise_kw = {k: v for k, v in base_kw.items() if k != "noise_gain"}
        out_nz, _ = _count_compiles(
            lambda: simulate_hh_batch(
                params, batch={"noise_gain": gains_z}, I_ext=i_ext_b[0], edge_weight=w, **noise_kw
            )
        )
        assert not np.array_equal(np.asarray(out_nz["ou"][0]), np.asarray(out_nz["ou"][1]))
        assert np.all(np.asarray(out_nz["ou"][0]) == 0.0)

        # Different morphology (4-comp vs 6-comp) -> distinct shape and output.
        _, mkw4 = _mode_kwargs("multi_dense")
        _, mkw6 = _mode_kwargs("multi_hines_levels")
        out_m4, _ = _count_compiles(lambda: simulate_hh_batch(params, **mkw4))
        out_m6, _ = _count_compiles(lambda: simulate_hh_batch(params, **mkw6))
        assert out_m4["V_mV"].shape == (b, n_steps, n, 4)
        assert out_m6["V_mV"].shape == (b, n_steps, n, 6)

        # Same morphology shape, different geometry (radius_um) -> 0 extra compiles, distinct output.
        morph_alt = HHMorphology(
            parents=(-1, 0, 1, 2),
            length_um=(10.0, 10.0, 10.0, 10.0),
            radius_um=(2.0, 1.0, 1.0, 1.0),
            ra_ohmcm=5000.0,
        )
        out_m4_alt, c_m4_alt = _count_compiles(
            lambda: simulate_hh_batch(params, **{**mkw4, "morphology": morph_alt})
        )
        assert c_m4_alt == 0
        assert not np.array_equal(np.asarray(out_m4["V_mV"]), np.asarray(out_m4_alt["V_mV"]))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_simulate_hh_batch_traced_grad_does_not_leak_into_plain_call():
    """Differentiating simulate_hh_batch (and simulate_hh) leaves plain calls bit-identical."""
    params, pre, post, w, rec_idx, rec, n, _, b = _batch_fixture(n=8, n_steps=40, b=3)
    i_ext_b = jnp.full((b, n), 10.0, dtype=jnp.float32)
    shared = dict(
        n_steps=40,
        dt_ms=0.1,
        record_v=True,
        edge_pre=pre,
        edge_post=post,
        edge_receptor=rec_idx,
        edge_weight=w,
        **rec,
    )
    ref_batch = simulate_hh_batch(params, batch={"I_ext": i_ext_b}, **shared)

    def batch_loss(scale):
        return jnp.mean(
            simulate_hh_batch(params, batch={"I_ext": scale * i_ext_b}, **shared)["V_mV"]
        )

    g_batch = jax.grad(batch_loss)(jnp.float32(1.0))
    assert np.isfinite(float(g_batch))
    after_batch = simulate_hh_batch(params, batch={"I_ext": i_ext_b}, **shared)
    _assert_outputs_equal(ref_batch, after_batch)

    # Also verify serial simulate_hh grad does not leak into batch.
    w_j = jnp.asarray(w)
    shared_no_w = {k: v for k, v in shared.items() if k != "edge_weight"}
    g_serial = jax.grad(
        lambda s: jnp.mean(
            simulate_hh(params, edge_weight=s * w_j, I_ext=i_ext_b[0], **shared_no_w)["V_mV"]
        )
    )(jnp.float32(1.0))
    assert np.isfinite(float(g_serial))
    after_serial = simulate_hh_batch(params, batch={"I_ext": i_ext_b}, **shared)
    _assert_outputs_equal(ref_batch, after_serial)


@pytest.mark.x64
def test_simulate_hh_batch_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and values."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    params64, pre, post, w, rec_idx, rec, n, n_steps, b = _batch_fixture(n=8, n_steps=30, b=2)
    params32 = params64._replace(
        **{f: jnp.asarray(getattr(params64, f), jnp.float32) for f in params64._fields}
    )
    i_ext_b = np.full((b, n), 10.0, dtype=np.float32)
    w_b = np.stack([w, w * np.float32(1.2)], axis=0)
    kw = dict(
        n_steps=n_steps,
        dt_ms=0.1,
        record_v=True,
        edge_pre=pre,
        edge_post=post,
        edge_receptor=rec_idx,
        batch={"I_ext": i_ext_b, "edge_weight": w_b},
        **rec,
    )

    out64 = simulate_hh_batch(params64, **kw)
    out32 = simulate_hh_batch(params32, **kw)
    assert out64["V_mV"].dtype == jnp.float64
    assert out32["V_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_mV"])))

    out64_b = simulate_hh_batch(params64, **kw)
    _assert_outputs_equal(out64, out64_b)

    morph = reference_4comp_morphology()
    mkw = dict(
        n_steps=n_steps,
        dt_ms=0.025,
        morphology=morph,
        record_v=True,
        edge_pre=pre,
        edge_post=post,
        edge_receptor=rec_idx,
        batch={"I_ext": i_ext_b, "edge_weight": w_b},
        **rec,
    )
    mout64 = simulate_hh_batch(params64, **mkw)
    mout32 = simulate_hh_batch(params32, **mkw)
    assert mout64["V_mV"].dtype == jnp.float64
    assert mout32["V_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(mout64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(mout32["V_mV"])))
