"""Guard tests for tracer safety, dtype casts, validation, AD holds, and edges in ``emitters_hh``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import emitters_hh
from jaxfne.emitters_hh import (
    _host_all,
    _prepare_hh_multi_scan,
    _prepare_hh_single_scan,
    _run_hh_multi_scan,
    _run_hh_scan,
    graded_syn_step,
    make_hh_params,
    ou_step,
    reference_4comp_morphology,
    simulate_hh,
    simulate_hh_batch,
)

DT_MS = 0.1
REC = dict(
    receptor_e_rev=(0.0,),
    receptor_tau_r=(0.2,),
    receptor_tau_d=(2.0,),
    receptor_slope=(5.0,),
    receptor_vth=(-20.0,),
)


def _float32_params(labels=("E", "Ig")):
    p = make_hh_params(labels)
    return p._replace(
        **{f: jnp.asarray(getattr(p, f), dtype=jnp.float32) for f in p._fields}
    )


def _single_kwargs(**over):
    kw = dict(
        params=make_hh_params(["E", "Ig"]),
        n_steps=20,
        dt_ms=DT_MS,
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        **REC,
        I_ext=np.asarray([8.0, 0.0], dtype=np.float32),
    )
    kw.update(over)
    return kw


def _multi_kwargs(**over):
    kw = dict(
        params=make_hh_params(["E", "Ig"]),
        n_steps=20,
        dt_ms=0.025,
        morphology=reference_4comp_morphology(),
        stim_comp=2,
        record_comp=0,
        **REC,
        I_ext=np.asarray([8.0, 0.0], dtype=np.float32),
    )
    kw.update(over)
    return kw


# --- Tracer-safe host checks ---


def test_host_all_skips_tracer():
    def f(x):
        return _host_all(x, jnp.float32, x, jnp.isfinite)

    assert bool(jax.jit(f)(jnp.asarray([1.0, 2.0], dtype=jnp.float32))) is True


def test_simulate_hh_single_jit_traced_ou_sigma_tau():
    key = jax.random.PRNGKey(0)
    base = _single_kwargs(params=_float32_params(), ou_key=key)

    def run(sig, tau):
        return simulate_hh(**base, ou_sigma=sig, ou_tau=tau)["V_mV"]

    sig = jnp.asarray([0.02, 0.01], dtype=jnp.float32)
    tau = jnp.asarray([15.0, 25.0], dtype=jnp.float32)
    got = jax.jit(run)(sig, tau)
    ref = run(sig, tau)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


def test_simulate_hh_single_jit_traced_ou_sigma_conservative_guards():
    key = jax.random.PRNGKey(0)
    sig = jnp.asarray([0.0, 0.0], dtype=jnp.float32)

    with pytest.raises(ValueError, match="ou_tau"):
        jax.jit(lambda s: simulate_hh(**_single_kwargs(params=_float32_params(), ou_key=key, ou_sigma=s)))(sig)

    with pytest.raises(ValueError, match="ou_key"):
        jax.jit(
            lambda s: simulate_hh(
                **_single_kwargs(
                    params=_float32_params(),
                    ou_key=None,
                    ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
                    ou_sigma=s,
                )
            )
        )(sig)


def test_simulate_hh_multi_jit_traced_ou_sigma_tau():
    key = jax.random.PRNGKey(0)
    base = _multi_kwargs(params=_float32_params(), ou_key=key)

    def run(sig, tau):
        return simulate_hh(**base, ou_sigma=sig, ou_tau=tau)["V_mV"]

    sig = jnp.asarray([0.02, 0.01], dtype=jnp.float32)
    tau = jnp.asarray([15.0, 25.0], dtype=jnp.float32)
    got = jax.jit(run)(sig, tau)
    ref = run(sig, tau)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


def test_simulate_hh_multi_jit_traced_ou_sigma_conservative_guards():
    key = jax.random.PRNGKey(0)
    sig = jnp.asarray([0.0, 0.0], dtype=jnp.float32)

    with pytest.raises(ValueError, match="ou_tau"):
        jax.jit(lambda s: simulate_hh(**_multi_kwargs(params=_float32_params(), ou_key=key, ou_sigma=s)))(sig)

    with pytest.raises(ValueError, match="ou_key"):
        jax.jit(
            lambda s: simulate_hh(
                **_multi_kwargs(
                    params=_float32_params(),
                    ou_key=None,
                    ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
                    ou_sigma=s,
                )
            )
        )(sig)


def test_simulate_hh_multi_grad_wrt_edge_weight_uS():
    base = _multi_kwargs(
        params=_float32_params(),
        edge_pre=[0],
        edge_post=[1],
        edge_receptor=[0],
        edge_post_comp=3,
    )

    def loss(w_us):
        return jnp.mean(simulate_hh(**base, edge_weight_uS=w_us)["V_mV"])

    w0 = jnp.asarray([0.05], dtype=jnp.float32)
    g = np.asarray(jax.grad(loss)(w0))
    assert g.shape == (1,) and np.all(np.isfinite(g)) and float(g[0]) != 0.0
    eps = jnp.float32(1e-3)
    fd = float(loss(w0 + eps) - loss(w0 - eps)) / float(2.0 * eps)
    np.testing.assert_allclose(float(g[0]), fd, rtol=5e-2, atol=1e-6)


def test_simulate_hh_multi_jit_traced_I_ext_in_list():
    base = _multi_kwargs(params=_float32_params())
    base.pop("I_ext")

    def run(i0):
        return simulate_hh(**base, I_ext=[i0, 0.0])["V_mV"]

    i0 = jnp.float32(8.0)
    got = jax.jit(run)(i0)
    ref = simulate_hh(**base, I_ext=[8.0, 0.0])["V_mV"]
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


def test_simulate_hh_multi_jit_traced_I_ext_nA_in_list():
    base = _multi_kwargs(params=_float32_params())
    base.pop("I_ext")

    def run(i0):
        return simulate_hh(**base, I_ext_nA=[i0, 0.0])["V_mV"]

    i0 = jnp.float32(0.02)
    got = jax.jit(run)(i0)
    ref = simulate_hh(**base, I_ext_nA=[0.02, 0.0])["V_mV"]
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-5)


def test_simulate_hh_batch_grad_wrt_edge_weight():
    params = _float32_params()
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_receptor=[0],
        I_ext=np.asarray([8.0, 0.0], dtype=np.float32),
        **REC,
    )

    def loss(w):
        return jnp.mean(
            simulate_hh_batch(
                params, n_steps=20, dt_ms=DT_MS, batch={"edge_weight": w}, **shared
            )["V_mV"]
        )

    w0 = jnp.asarray([[2.0], [4.0]], dtype=jnp.float32)
    g = np.asarray(jax.grad(loss)(w0))
    assert g.shape == (2, 1) and np.all(np.isfinite(g)) and np.any(g != 0.0)


def test_simulate_hh_batch_jit_traced_ou_sigma():
    params = _float32_params()
    keys = jax.random.split(jax.random.PRNGKey(1), 2)
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
        I_ext=np.asarray([6.0, 0.0], dtype=np.float32),
        **REC,
    )

    def run(sig):
        return simulate_hh_batch(
            params, n_steps=15, dt_ms=DT_MS, batch={"ou_key": keys}, ou_sigma=sig, **shared
        )["V_mV"]

    sig = jnp.asarray([0.02, 0.01], dtype=jnp.float32)
    got = jax.jit(run)(sig)
    ref = run(sig)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-6, atol=1e-6)


# --- noise_gain dtype cast under x64 ---


@pytest.mark.x64
def test_prepare_prevalidated_casts_noise_gain_dtype():
    params32 = _float32_params()
    gain64 = jnp.asarray(1.5, dtype=jnp.float64)
    _, consts_s, *_ = _prepare_hh_single_scan(
        params32,
        n_steps=10,
        dt_ms=DT_MS,
        ou_sigma=jnp.asarray([0.02, 0.02], dtype=jnp.float32),
        ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
        ou_key=jax.random.PRNGKey(0),
        noise_gain=gain64,
        _prevalidated=True,
        **REC,
    )
    assert consts_s.sig_j.dtype == jnp.float32

    _, consts_m, *_ = _prepare_hh_multi_scan(
        params32,
        n_steps=10,
        dt_ms=0.025,
        morphology=reference_4comp_morphology(),
        ou_sigma=jnp.asarray([0.02, 0.02], dtype=jnp.float32),
        ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
        ou_key=jax.random.PRNGKey(0),
        noise_gain=gain64,
        _prevalidated=True,
        **REC,
    )
    assert consts_m.sig_j.dtype == jnp.float32


@pytest.mark.x64
def test_simulate_hh_batch_x64_float32_params_float64_noise_gain():
    params32 = _float32_params()
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    gains64 = np.asarray([0.5, 1.5], dtype=np.float64)
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        ou_sigma=np.asarray([0.02, 0.02], dtype=np.float32),
        ou_tau=np.asarray([20.0, 20.0], dtype=np.float32),
        I_ext=np.asarray([6.0, 0.0], dtype=np.float32),
        **REC,
    )
    out = simulate_hh_batch(
        params32,
        n_steps=20,
        dt_ms=DT_MS,
        batch={"ou_key": keys, "noise_gain": gains64},
        **shared,
    )
    assert out["V_mV"].dtype == jnp.float32
    assert out["ou"].dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out["V_mV"])))


# --- HHParams, receptor, and input validation ---


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Cm_uF_cm2", 0.0),
        ("Cm_uF_cm2", -1.0),
        ("Cm_uF_cm2", float("nan")),
        ("Cm_uF_cm2", float("inf")),
        ("Cm_uF_cm2", True),
        ("Cm_uF_cm2", np.bool_(True)),
        ("gNa_mS_cm2", -0.1),
        ("gK_mS_cm2", -0.1),
        ("gL_mS_cm2", -0.1),
        ("gNa_mS_cm2", float("nan")),
        ("gK_mS_cm2", float("inf")),
        ("gL_mS_cm2", True),
        ("gL_mS_cm2", np.bool_(False)),
        ("ENa_mV", float("nan")),
        ("EK_mV", float("inf")),
        ("EL_mV", False),
        ("ENa_mV", "50.0"),
    ],
)
def test_make_hh_params_refuses_bad_overrides(field, value):
    with pytest.raises(ValueError, match=field):
        make_hh_params(["E"], overrides={"E": {field: value}})


def test_make_hh_params_allows_zero_conductance():
    p = make_hh_params(
        ["E"], overrides={"E": {"gNa_mS_cm2": 0.0, "gK_mS_cm2": 0.0, "gL_mS_cm2": 0.0}}
    )
    assert float(p.gNa_mS_cm2[0]) == 0.0
    assert float(p.gK_mS_cm2[0]) == 0.0
    assert float(p.gL_mS_cm2[0]) == 0.0


@pytest.mark.parametrize("path", ["single", "multi"])
@pytest.mark.parametrize(
    "field",
    [
        "receptor_e_rev",
        "receptor_tau_r",
        "receptor_tau_d",
        "receptor_slope",
        "receptor_vth",
    ],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_simulate_hh_refuses_nonfinite_receptors(path, field, bad):
    kw = _single_kwargs() if path == "single" else _multi_kwargs()
    kw[field] = (bad,)
    with pytest.raises(ValueError, match=field):
        simulate_hh(**kw)


@pytest.mark.parametrize("path", ["single", "multi"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_simulate_hh_refuses_nonfinite_I_ext_and_V0(path, bad):
    kw = _single_kwargs() if path == "single" else _multi_kwargs()
    with pytest.raises(ValueError, match="I_ext"):
        simulate_hh(**{**kw, "I_ext": np.asarray([bad, 0.0], dtype=np.float64)})
    with pytest.raises(ValueError, match="V0_mV"):
        simulate_hh(**{**kw, "V0_mV": np.asarray([bad, -70.0], dtype=np.float64)})


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_simulate_hh_multi_refuses_nonfinite_I_ext_nA(bad):
    kw = _multi_kwargs()
    kw.pop("I_ext")
    with pytest.raises(ValueError, match="I_ext_nA"):
        simulate_hh(**kw, I_ext_nA=np.asarray([bad, 0.0], dtype=np.float64))


@pytest.mark.parametrize("kind", ["I_ext", "I_ext_nA", "V0_mV"])
def test_simulate_hh_batch_refuses_nonfinite_later_element(kind):
    params = make_hh_params(["E", "Ig"])
    shared = dict(
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        **REC,
    )
    if kind == "I_ext":
        arr = np.zeros((2, 2), dtype=np.float64)
        arr[1, 0] = np.nan
        with pytest.raises(ValueError, match="I_ext"):
            simulate_hh_batch(params, n_steps=10, dt_ms=DT_MS, batch={"I_ext": arr}, **shared)
    elif kind == "I_ext_nA":
        arr = np.zeros((2, 2), dtype=np.float64)
        arr[1, 0] = np.inf
        with pytest.raises(ValueError, match="I_ext_nA"):
            simulate_hh_batch(
                params,
                n_steps=10,
                dt_ms=0.025,
                batch={"I_ext_nA": arr},
                morphology=reference_4comp_morphology(),
                **shared,
            )
    else:
        arr = np.full((2, 2), -70.0, dtype=np.float64)
        arr[1, 0] = np.nan
        with pytest.raises(ValueError, match="V0_mV"):
            simulate_hh_batch(params, n_steps=10, dt_ms=DT_MS, batch={"V0_mV": arr}, **shared)


# --- AD-safe non-finite hold barrier ---


def test_graded_syn_step_grad_safe_paired_finite_and_nonfinite():
    s_fin = jnp.asarray([0.1], dtype=jnp.float32)
    v_fin = jnp.asarray([-18.0], dtype=jnp.float32)
    g_s_fin = jax.grad(lambda s: graded_syn_step(s, v_fin, 2.0, 0.2, dt=DT_MS).sum())(s_fin)
    g_v_fin = jax.grad(lambda v: graded_syn_step(s_fin, v, 2.0, 0.2, dt=DT_MS).sum())(v_fin)
    assert bool(jnp.all(jnp.isfinite(g_s_fin))) and float(g_s_fin[0]) != 0.0
    assert bool(jnp.all(jnp.isfinite(g_v_fin))) and float(g_v_fin[0]) != 0.0

    # s=NaN: hold returns s; gradient wrt s is 1 and wrt v_pre must be finite 0 (not NaN)
    s_nan = jnp.asarray([np.nan], dtype=jnp.float32)
    g_s_nan = jax.grad(lambda s: graded_syn_step(s, v_fin, 2.0, 0.2, dt=DT_MS).sum())(s_nan)
    g_v_nan = jax.grad(lambda v: graded_syn_step(s_nan, v, 2.0, 0.2, dt=DT_MS).sum())(v_fin)
    assert bool(jnp.all(g_s_nan == 1.0))
    assert bool(jnp.all(jnp.isfinite(g_v_nan))) and float(g_v_nan[0]) == 0.0

    # tau_r underflow to 0 in float32: hold returns s; grad wrt tau_r must be finite 0 (not NaN)
    tr_ovf = jnp.asarray(1e-45, dtype=jnp.float32)
    g_tr_ovf = jax.grad(lambda tr: graded_syn_step(s_fin, v_fin, 2.0, tr, dt=DT_MS).sum())(tr_ovf)
    assert np.isfinite(float(g_tr_ovf)) and float(g_tr_ovf) == 0.0

    # v_pre=NaN: hold returns s; grad wrt s is 1 and wrt v_pre is finite 0
    v_nan = jnp.asarray([np.nan], dtype=jnp.float32)
    g_v_vnan = jax.grad(lambda v: graded_syn_step(s_fin, v, 2.0, 0.2, dt=DT_MS).sum())(v_nan)
    assert bool(jnp.all(jnp.isfinite(g_v_vnan))) and float(g_v_vnan[0]) == 0.0


@pytest.mark.parametrize("exact", [False, True])
def test_ou_step_grad_safe_paired_finite_and_nonfinite(exact):
    key = jax.random.PRNGKey(0)
    n0 = jnp.asarray([0.0], dtype=jnp.float32)
    g_tau_fin = jax.grad(lambda t: ou_step(n0, key, 0.0, 0.05, t, DT_MS, exact=exact).sum())(
        jnp.asarray(20.0, dtype=jnp.float32)
    )
    assert np.isfinite(float(g_tau_fin)) and float(g_tau_fin) != 0.0

    # Non-finite candidate update: hold returns old n; all grads finite.
    # For Euler-Maruyama (exact=False), sigma=1e30/tau=1e-30 overflows raw to inf;
    # for exact OU, sigma=inf (or tau=NaN) produces a non-finite candidate.
    sig_ovf = jnp.asarray(np.inf if exact else 1e30, dtype=jnp.float32)
    tau_ovf = jnp.asarray(1e-30, dtype=jnp.float32)
    g_n = jax.grad(lambda n: ou_step(n, key, 0.0, sig_ovf, tau_ovf, DT_MS, exact=exact).sum())(n0)
    g_sig = jax.grad(lambda sg: ou_step(n0, key, 0.0, sg, tau_ovf, DT_MS, exact=exact).sum())(sig_ovf)
    g_tau = jax.grad(lambda t: ou_step(n0, key, 0.0, sig_ovf, t, DT_MS, exact=exact).sum())(tau_ovf)
    g_dt = jax.grad(lambda d: ou_step(n0, key, 0.0, sig_ovf, tau_ovf, d, exact=exact).sum())(
        jnp.asarray(DT_MS, dtype=jnp.float32)
    )
    assert bool(jnp.all(jnp.isfinite(g_n)))
    assert np.isfinite(float(g_sig))
    assert np.isfinite(float(g_tau))
    assert np.isfinite(float(g_dt))

    # Non-finite input state n=inf
    n_inf = jnp.asarray([np.inf], dtype=jnp.float32)
    g_sig_inf = jax.grad(lambda sg: ou_step(n_inf, key, 0.0, sg, 20.0, DT_MS, exact=exact).sum())(
        jnp.asarray(0.05, dtype=jnp.float32)
    )
    g_tau_inf = jax.grad(lambda t: ou_step(n_inf, key, 0.0, 0.05, t, DT_MS, exact=exact).sum())(
        jnp.asarray(20.0, dtype=jnp.float32)
    )
    assert np.isfinite(float(g_sig_inf))
    assert np.isfinite(float(g_tau_inf))


def test_scan_kernels_grad_safe_on_held_updates():
    params32 = _float32_params()
    cfg_s, consts_s, carry0_s, i_all_s, *_ = _prepare_hh_single_scan(
        params32,
        n_steps=20,
        dt_ms=DT_MS,
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        receptor_e_rev=(0.0,),
        receptor_tau_r=(1e-320,),
        receptor_tau_d=(2.0,),
        receptor_slope=(5.0,),
        receptor_vth=(-20.0,),
        ou_sigma=[1e30, 0.0],
        ou_tau=[1e-30, 20.0],
        ou_key=jax.random.PRNGKey(0),
        I_ext=np.asarray([10.0, 0.0], dtype=np.float32),
    )

    def loss_s(taur, tau):
        c = consts_s._replace(taur_j=taur, tau_j=tau)
        (v, *_rest, n_hs, n_hou), _ = _run_hh_scan(cfg_s, c, carry0_s, i_all_s)
        return jnp.sum(v) + 0.0 * (n_hs + n_hou)

    gs_tr, gs_tau = jax.grad(loss_s, argnums=(0, 1))(consts_s.taur_j, consts_s.tau_j)
    assert bool(jnp.all(jnp.isfinite(gs_tr)))
    assert bool(jnp.all(jnp.isfinite(gs_tau)))

    cfg_m, consts_m, carry0_m, i_all_m, *_ = _prepare_hh_multi_scan(
        params32,
        n_steps=20,
        dt_ms=0.025,
        morphology=reference_4comp_morphology(),
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[2.0],
        edge_receptor=[0],
        receptor_e_rev=(0.0,),
        receptor_tau_r=(1e-320,),
        receptor_tau_d=(2.0,),
        receptor_slope=(5.0,),
        receptor_vth=(-20.0,),
        ou_sigma=[1e30, 0.0],
        ou_tau=[1e-30, 20.0],
        ou_key=jax.random.PRNGKey(0),
        I_ext=np.asarray([10.0, 0.0], dtype=np.float32),
    )

    def loss_m(taur, tau):
        c = consts_m._replace(taur_j=taur, tau_j=tau)
        (v, *_rest, n_hs, n_hou), _ = _run_hh_multi_scan(cfg_m, c, carry0_m, i_all_m)
        return jnp.sum(v) + 0.0 * (n_hs + n_hou)

    gm_tr, gm_tau = jax.grad(loss_m, argnums=(0, 1))(consts_m.taur_j, consts_m.tau_j)
    assert bool(jnp.all(jnp.isfinite(gm_tr)))
    assert bool(jnp.all(jnp.isfinite(gm_tau)))


# --- edge_weight_uS ndim and empty-edge batch consistency ---


@pytest.mark.parametrize(
    "bad_uS",
    [
        0.5,
        np.asarray(0.5),
        np.zeros((0, 2), dtype=np.float64),
        np.ones((1, 1), dtype=np.float64),
    ],
)
def test_multi_edge_weight_uS_refuses_wrong_ndim(bad_uS):
    with pytest.raises(ValueError, match="one-dimensional"):
        simulate_hh(**_multi_kwargs(edge_weight_uS=bad_uS))


def test_multi_edge_weight_uS_empty_jax_array_matches_none():
    kw = _multi_kwargs()
    ref = simulate_hh(**kw)
    got = simulate_hh(**kw, edge_weight_uS=jnp.zeros((0,), dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(got["V_mV"]), np.asarray(ref["V_mV"]))


def test_batch_empty_edge_weight_uS_matches_serial():
    kw = _multi_kwargs()
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    ref = simulate_hh(params, n_steps=n_steps, dt_ms=dt_ms, edge_weight_uS=[], **kw)
    out = simulate_hh_batch(
        params,
        n_steps=n_steps,
        dt_ms=dt_ms,
        batch={"edge_weight_uS": np.zeros((2, 0), dtype=np.float64)},
        **kw,
    )
    assert np.asarray(out["V_mV"]).shape == (2, n_steps, 2, 4)
    for b in range(2):
        np.testing.assert_array_equal(np.asarray(out["V_mV"][b]), np.asarray(ref["V_mV"]))


def test_batch_empty_edge_weight_uS_still_refuses_partial_edges():
    kw = _multi_kwargs()
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    with pytest.raises(ValueError, match="all given or all None"):
        simulate_hh_batch(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            batch={"edge_weight_uS": np.zeros((2, 0), dtype=np.float64)},
            edge_pre=[],
            **kw,
        )


def test_emitters_hh_serial_traced_gain_still_refuses():
    params = make_hh_params(["E", "Ig"])
    with pytest.raises(ValueError, match="noise_gain"):
        jax.jit(
            lambda g: emitters_hh.simulate_hh(
                params, n_steps=10, dt_ms=DT_MS, noise_gain=g, **REC
            )
        )(1.0)


# --- Finding 0: fixed and JVP-traced ou_sigma / ou_tau checks inside jit/jvp ---


def test_fixed_ou_sigma_and_tau_checked_inside_jit():
    base = _single_kwargs(params=_float32_params(), ou_key=jax.random.PRNGKey(0))
    drive = jnp.asarray([8.0, 0.0], dtype=jnp.float32)
    bad_sigma = jnp.asarray([jnp.nan, 0.0], dtype=jnp.float32)
    good_sigma = jnp.asarray([0.02, 0.02], dtype=jnp.float32)
    bad_tau = jnp.asarray([0.0, 20.0], dtype=jnp.float32)
    good_tau = jnp.asarray([20.0, 20.0], dtype=jnp.float32)

    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        jax.jit(
            lambda i: simulate_hh(
                **{**base, "I_ext": i},
                ou_sigma=bad_sigma,
                ou_tau=good_tau,
            )["V_mV"]
        )(drive)

    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        jax.jit(
            lambda i: simulate_hh(
                **{**base, "I_ext": i},
                ou_sigma=good_sigma,
                ou_tau=bad_tau,
            )["V_mV"]
        )(drive)


def test_jvp_checks_concrete_primal_ou_sigma_and_tau():
    base = _single_kwargs(params=_float32_params(), ou_key=jax.random.PRNGKey(0))

    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        jax.jvp(
            lambda s: jnp.sum(
                simulate_hh(
                    **base,
                    ou_sigma=s,
                    ou_tau=jnp.asarray([20.0, 20.0], dtype=jnp.float32),
                )["V_mV"]
            ),
            (jnp.asarray([np.nan, 0.0], dtype=jnp.float32),),
            (jnp.ones(2, dtype=jnp.float32),),
        )

    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        jax.jvp(
            lambda t: jnp.sum(
                simulate_hh(
                    **base,
                    ou_sigma=jnp.asarray([0.02, 0.02], dtype=jnp.float32),
                    ou_tau=t,
                )["V_mV"]
            ),
            (jnp.asarray([0.0, 20.0], dtype=jnp.float32),),
            (jnp.ones(2, dtype=jnp.float32),),
        )


# --- Finding 1: bool/string/bytes/complex/overflow scalar and array guards ---


_BAD_SCALARS_DT = [
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    "0.1",
    b"0.1",
    bytearray(b"0.1"),
    1 + 2j,
    10**400,
]


@pytest.mark.parametrize("bad", [True, np.bool_(True), np.array(True), jnp.bool_(True)])
def test_n_steps_rejects_bool_like(bad):
    with pytest.raises(ValueError, match="n_steps"):
        simulate_hh(**_single_kwargs(n_steps=bad))
    with pytest.raises(ValueError, match="n_steps"):
        simulate_hh_batch(
            make_hh_params(["E", "Ig"]),
            n_steps=bad,
            dt_ms=DT_MS,
            batch={"I_ext": np.zeros((2, 2))},
            **REC,
        )


@pytest.mark.parametrize("bad", _BAD_SCALARS_DT)
def test_dt_ms_rejects_nonreal_and_overflow(bad):
    with pytest.raises((TypeError, ValueError), match="dt_ms"):
        simulate_hh(**_single_kwargs(dt_ms=bad))


@pytest.mark.parametrize("bad", _BAD_SCALARS_DT)
def test_gate_init_rejects_nonreal_and_overflow(bad):
    with pytest.raises(ValueError, match="gate_init"):
        simulate_hh(**_single_kwargs(gate_init=bad))


@pytest.mark.parametrize("bad", _BAD_SCALARS_DT)
def test_receptor_s0_rejects_nonreal_and_overflow(bad):
    with pytest.raises(ValueError, match="receptor_s0"):
        simulate_hh(**_single_kwargs(receptor_s0=bad))


@pytest.mark.parametrize(
    "bad_arr",
    [
        [True],
        [np.bool_(True)],
        np.array([True]),
        jnp.array([True]),
        [1.0, True],
        ["1.0"],
        [b"12"],
        [bytearray(b"12")],
        [1 + 2j],
        [10**400],
    ],
)
def test_receptors_reject_nonreal_dtypes_and_mixed_lists(bad_arr):
    with pytest.raises(ValueError, match="receptor_e_rev"):
        simulate_hh(**_single_kwargs(receptor_e_rev=bad_arr))


@pytest.mark.parametrize(
    "field",
    ["edge_pre", "edge_post", "edge_receptor", "edge_weight"],
)
@pytest.mark.parametrize(
    "bad_arr",
    [
        [True],
        np.array([True]),
        jnp.array([True]),
        [1.0, True],
        ["0"],
        [b"12"],
        [bytearray(b"12")],
        [1 + 2j],
        [10**400],
    ],
)
def test_edges_reject_nonreal_dtypes_and_mixed_lists(field, bad_arr):
    with pytest.raises(ValueError, match=field):
        simulate_hh(**_single_kwargs(**{field: bad_arr}))


@pytest.mark.parametrize(
    "bad_comp",
    [
        True,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        [0, True],
        "0",
        b"12",
        bytearray(b"12"),
        1 + 2j,
        10**400,
    ],
)
def test_comp_index_rejects_nonreal_dtypes_and_mixed_lists(bad_comp):
    with pytest.raises(ValueError, match="stim_comp"):
        simulate_hh(**_multi_kwargs(stim_comp=bad_comp))


# --- Finding 2: validate finiteness/positivity in params dtype (float32) ---


@pytest.mark.x64
def test_float32_params_reject_float64_only_overflow_and_underflow():
    p32 = _float32_params()
    key = jax.random.PRNGKey(0)

    # Single-compartment path
    with pytest.raises(ValueError, match="edge_weight must be finite"):
        simulate_hh(**_single_kwargs(params=p32, edge_weight=[1e40]))
    with pytest.raises(ValueError, match="I_ext must be finite"):
        simulate_hh(**_single_kwargs(params=p32, I_ext=np.asarray([1e40, 0.0], dtype=np.float64)))
    with pytest.raises(ValueError, match="V0_mV must be finite"):
        simulate_hh(**_single_kwargs(params=p32, V0_mV=np.asarray([1e40, -70.0], dtype=np.float64)))

    # Multi-compartment path
    with pytest.raises(ValueError, match="ou_sigma must be finite"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                ou_key=key,
                ou_sigma=[1e40, 0.0],
                ou_tau=[20.0, 20.0],
            )
        )
    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                ou_key=key,
                ou_sigma=[0.02, 0.0],
                ou_tau=[1e-46, 20.0],
            )
        )
    with pytest.raises(ValueError, match="ou_tau must be finite and > 0"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                ou_key=key,
                ou_sigma=[0.02, 0.0],
                ou_tau=[1e40, 20.0],
            )
        )
    with pytest.raises(ValueError, match="edge_weight_uS must be finite"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                edge_pre=[0],
                edge_post=[1],
                edge_receptor=[0],
                edge_weight_uS=[1e40],
            )
        )
    with pytest.raises(ValueError, match="edge_weight must be finite"):
        simulate_hh(
            **_multi_kwargs(
                params=p32,
                edge_pre=[0],
                edge_post=[1],
                edge_receptor=[0],
                edge_weight=[1e40],
            )
        )
    kw_na = _multi_kwargs(params=p32)
    kw_na.pop("I_ext")
    with pytest.raises(ValueError, match="I_ext_nA must be finite"):
        simulate_hh(**kw_na, I_ext_nA=np.asarray([1e40, 0.0], dtype=np.float64))
    with pytest.raises(ValueError, match="I_ext must be finite"):
        simulate_hh(**_multi_kwargs(params=p32, I_ext=np.asarray([1e40, 0.0], dtype=np.float64)))
    with pytest.raises(ValueError, match="V0_mV must be finite"):
        simulate_hh(**_multi_kwargs(params=p32, V0_mV=np.asarray([1e40, -70.0], dtype=np.float64)))


# --- Finding 3: simulate_hh_batch shared edge_weight_uS ---


def test_batch_shared_traced_empty_edge_weight_uS_matches_serial():
    kw = _multi_kwargs(params=_float32_params())
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    kw.pop("I_ext")
    i_ext_b = np.asarray([[8.0, 0.0], [4.0, 0.0]], dtype=np.float32)

    ref = simulate_hh_batch(
        params, n_steps=n_steps, dt_ms=dt_ms, batch={"I_ext": i_ext_b}, **kw
    )

    def run(w_us):
        return simulate_hh_batch(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            batch={"I_ext": i_ext_b},
            edge_weight_uS=w_us,
            **kw,
        )["V_mV"]

    got = jax.jit(run)(jnp.zeros((0,), dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref["V_mV"]))


@pytest.mark.parametrize(
    ("bad_w", "match"),
    [
        ([np.nan], "edge_weight_uS must be finite"),
        ([np.inf], "edge_weight_uS must be finite"),
        ([-0.5], "edge_weight_uS must be >= 0"),
    ],
)
def test_batch_shared_edge_weight_uS_validated_before_conversion(bad_w, match):
    kw = _multi_kwargs(params=_float32_params())
    params = kw.pop("params")
    n_steps = kw.pop("n_steps")
    dt_ms = kw.pop("dt_ms")
    kw.pop("I_ext")
    with pytest.raises(ValueError, match=match):
        simulate_hh_batch(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            batch={"I_ext": np.zeros((2, 2), dtype=np.float32)},
            edge_pre=[0],
            edge_post=[1],
            edge_receptor=[0],
            edge_weight_uS=bad_w,
            **kw,
        )


# --- Finding 4: HHMorphology.__init__ exact int parents ---


@pytest.mark.parametrize(
    "bad_parent",
    [0.5, True, np.bool_(True), np.array(True), jnp.bool_(True), "0", b"0", bytearray(b"0"), 1 + 2j],
)
def test_hh_morphology_rejects_non_exact_int_parents(bad_parent):
    with pytest.raises(ValueError, match="parents"):
        emitters_hh.HHMorphology(
            parents=(-1, bad_parent),
            length_um=(10.0, 10.0),
            radius_um=(1.0, 1.0),
        )


# --- Finding 5: _ou_raw(..., exact=False) casts inputs to dtype ---


@pytest.mark.x64
def test_ou_raw_non_exact_respects_float32_dtype():
    n = jnp.zeros((2,), dtype=jnp.float32)
    xi = jnp.ones((2,), dtype=jnp.float32)
    out = emitters_hh._ou_raw(
        n,
        xi,
        np.float64(0.0),
        np.float64(0.05),
        np.float64(20.0),
        np.float64(0.1),
        jnp.float32,
        False,
    )
    assert out.dtype == jnp.float32


# --- Finding 6: simulate_hh_batch liveness dtype, noise_gain ndim, docstring ---


@pytest.mark.x64
def test_batch_liveness_judged_in_params_dtype():
    p32 = _float32_params()
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    # 1e-40 * 1e-10 = 1e-50: nonzero in float64, underflows to 0.0 in float32.
    out = simulate_hh_batch(
        p32,
        n_steps=10,
        dt_ms=DT_MS,
        batch={"ou_key": keys, "noise_gain": np.asarray([0.0, 1e-10], dtype=np.float64)},
        ou_sigma=np.asarray([1e-40, 1e-40], dtype=np.float64),
        **REC,
    )
    assert out["V_mV"].dtype == jnp.float32


def test_batch_noise_gain_rejects_wrong_ndim_and_bool():
    params = make_hh_params(["E", "Ig"])
    with pytest.raises(ValueError, match="noise_gain"):
        simulate_hh_batch(
            params,
            n_steps=10,
            dt_ms=DT_MS,
            batch={"noise_gain": np.ones((2, 2))},
            **REC,
        )
    with pytest.raises(ValueError, match="noise_gain"):
        simulate_hh_batch(
            params,
            n_steps=10,
            dt_ms=DT_MS,
            batch={"noise_gain": [1.0, True]},
            **REC,
        )


def test_simulate_hh_docstring_noise_gain_not_stale():
    doc = " ".join(simulate_hh.__doc__.split())
    assert "takes it as a traced value" not in doc
