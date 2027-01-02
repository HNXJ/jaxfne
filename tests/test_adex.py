"""Tests of adex, merged from 3 files; each part starts with its old file name."""
from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jf
from jaxfne import compilation_registry
from jaxfne._model import Model
from jaxfne._model_simulate import _SHARED_COMPILED_CACHE
from jaxfne.emitters_adex import (
    _check_edges,
    _check_external_drive_multi,
    _check_zero_delay_edges,
    _checked_lambda,
    _nonneg_float,
    make_adex_params,
    simulate_adex,
    simulate_adex_hdp_registered,
)
from jaxfne.emitters_adex2comp import (
    adex2comp_step,
    make_adex2comp_explicit_params,
    make_adex2comp_matched_params,
    simulate_adex2comp,
    simulate_adex2comp_hdp_registered,
)
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME

# --- adex2comp_edge_guards ---
# Regression guards for edge, input, tracer, overflow, and mixed-dtype handling in adex2comp.
_HDP_RULE = "synthetic_presyn_gain"
_HDP_PARAMS = {"k_h": 0.1, "k_w": 0.05, "gamma": 0.01}


def _tiny_params(n: int = 2):
    labels = ("E",) * n
    base = make_adex_params(labels)
    return make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=10.0)


def _tiny_edges():
    return {
        "edge_pre": np.array([0, 1], dtype=np.int32),
        "edge_post": np.array([1, 0], dtype=np.int32),
        "edge_weight_nS": np.array([0.2, 0.3], dtype=np.float32),
        "edge_receptor": np.array([0, 0], dtype=np.int32),
        "edge_delay_steps": np.array([1, 1], dtype=np.int32),
    }


def _sim_kwargs(fn_name: str):
    kw = dict(
        n_steps=4,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        receptor_comp=(0,),
        decay="exp",
        **_tiny_edges(),
    )
    if fn_name == "hdp":
        kw["hdp_rule"] = _HDP_RULE
        kw["hdp_rule_params"] = _HDP_PARAMS
    return kw


def _run_sim(fn_name: str, params, **extra):
    kw = _sim_kwargs(fn_name)
    kw.update(extra)
    if fn_name == "base":
        return simulate_adex2comp(params, **kw)
    return simulate_adex2comp_hdp_registered(params, **kw)


def test_make_adex2comp_matched_params_traces_base():
    """Tracing ``base`` with concrete ``alpha_soma`` and ``g_c_nS`` works under ``jax.jit``."""
    base = make_adex_params(("E", "PV"))

    def build_sum(c_pf, gl_ns):
        p2 = make_adex2comp_matched_params(
            base._replace(C_pF=c_pf, gL_nS=gl_ns),
            alpha_soma=0.4,
            g_c_nS=12.0,
        )
        return jnp.sum(p2.Cs_pF + p2.Cd_pF + p2.gLs_nS + p2.gLd_nS)

    val, (gc, ggl) = jax.jit(jax.value_and_grad(build_sum, argnums=(0, 1)))(base.C_pF, base.gL_nS)
    expected = jnp.sum(base.C_pF + base.gL_nS)
    np.testing.assert_allclose(np.asarray(val), np.asarray(expected), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(gc), np.ones(2), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(ggl), np.ones(2), rtol=1e-6)


@pytest.mark.parametrize(
    "field",
    ("edge_pre", "edge_post", "edge_weight_nS", "edge_receptor", "edge_delay_steps"),
)
def test_check_edges_rejects_bool_dtype(field: str):
    given = _tiny_edges()
    given[field] = np.array([True, False], dtype=np.bool_)
    with pytest.raises(ValueError, match="bool"):
        _check_edges(2, 1, given)


@pytest.mark.parametrize("bad_val", (np.nan, np.inf, -np.inf))
def test_check_edges_rejects_nonfinite_weight(bad_val: float):
    given = _tiny_edges()
    given["edge_weight_nS"] = np.array([0.2, bad_val], dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        _check_edges(2, 1, given)


def test_check_edges_traced_weight_allows_float_and_rejects_bool():
    def ok(w):
        given = _tiny_edges()
        given["edge_weight_nS"] = w
        return _check_edges(2, 1, given)["weight"]

    out = jax.jit(ok)(jnp.array([0.2, 0.3], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(out), np.array([0.2, 0.3], dtype=np.float32))

    with pytest.raises(ValueError, match="bool"):
        jax.jit(ok)(jnp.array([True, False], dtype=jnp.bool_))


def test_adex2comp_step_stiff_float32_no_premature_overflow():
    """Large conductances that overflow ``sum_a * det`` or ``gc_eff * delta_sd`` stay finite in f32."""
    p_stiff = make_adex2comp_explicit_params(
        ("E",),
        Cs_pF=jnp.asarray([100.0], jnp.float32),
        Cd_pF=jnp.asarray([100.0], jnp.float32),
        gLs_nS=jnp.asarray([10.0], jnp.float32),
        gLd_nS=jnp.asarray([10.0], jnp.float32),
        gc_nS=jnp.asarray([1e20], jnp.float32),
        ELs_mV=jnp.asarray([-70.0], jnp.float32),
        ELd_mV=jnp.asarray([-70.0], jnp.float32),
        gL_exp_nS=jnp.asarray([0.0], jnp.float32),
        overrides={"E": {"a_nS": 0.0, "Delta_mV": 0.0, "Vpeak_mV": 1e6}},
    )
    p_stiff = p_stiff._replace(**{f: jnp.asarray(getattr(p_stiff, f), jnp.float32) for f in p_stiff._fields[:-2]})

    # Active step: a11 ~ 1e12, sum_a ~ 2e12, hgc = 1e19, det ~ 2e31 -> sum_a * det overflows f32.
    # Also safe_a22 * delta_sd ~ 1e39 overflows f32, giving NaN without factor-out.
    st_act = (
        jnp.asarray([-65.0], jnp.float32),
        jnp.asarray([-60.0], jnp.float32),
        jnp.asarray([0.0], jnp.float32),
        jnp.asarray([0], jnp.int32),
    )
    (vs_new, vd_new, _, _), _, diag = adex2comp_step(
        st_act,
        g_nS=jnp.asarray([[1e13, 1e13]], jnp.float32),
        rev_mV=jnp.asarray([0.0, 0.0], jnp.float32),
        comp_is_dend=jnp.asarray([False, True]),
        I_ext_s_pA=jnp.asarray([0.0], jnp.float32),
        I_ext_d_pA=jnp.asarray([0.0], jnp.float32),
        params=p_stiff,
        dt_ms=0.1,
    )
    assert jnp.all(jnp.isfinite(vs_new))
    assert jnp.all(jnp.isfinite(vd_new))
    assert jnp.all(jnp.isfinite(diag["I_ax_solved"]))

    # Active step with huge gc_eff so gc_eff * delta_sd overflows f32 while delta_sd / det is finite.
    p_iax = p_stiff._replace(gc_nS=jnp.asarray([1e30], jnp.float32))
    _, _, diag_iax = adex2comp_step(
        st_act,
        g_nS=jnp.asarray([[1e6, 1e6]], jnp.float32),
        rev_mV=jnp.asarray([0.0, 0.0], jnp.float32),
        comp_is_dend=jnp.asarray([False, True]),
        I_ext_s_pA=jnp.asarray([0.0], jnp.float32),
        I_ext_d_pA=jnp.asarray([0.0], jnp.float32),
        params=p_iax,
        dt_ms=0.1,
    )
    assert jnp.all(jnp.isfinite(diag_iax["I_ax_solved"]))

    # Refractory step with huge gc_eff so gc_eff * (safe_a22*(Vd-Vreset) + h*r_d) overflows f32.
    p_ref = p_stiff._replace(gc_nS=jnp.asarray([1e35], jnp.float32))
    st_ref = (
        jnp.asarray([-65.0], jnp.float32),
        jnp.asarray([-60.0], jnp.float32),
        jnp.asarray([0.0], jnp.float32),
        jnp.asarray([2], jnp.int32),
    )
    _, _, diag_ref = adex2comp_step(
        st_ref,
        g_nS=jnp.asarray([[1e6, 1e6]], jnp.float32),
        rev_mV=jnp.asarray([0.0, 0.0], jnp.float32),
        comp_is_dend=jnp.asarray([False, True]),
        I_ext_s_pA=jnp.asarray([0.0], jnp.float32),
        I_ext_d_pA=jnp.asarray([0.0], jnp.float32),
        params=p_ref,
        dt_ms=0.1,
    )
    assert jnp.all(jnp.isfinite(diag_ref["I_ax_solved"]))


@pytest.mark.parametrize("fn_name", ("base", "hdp"))
@pytest.mark.parametrize("kwarg", ("I_ext_s_pA", "I_ext_d_pA", "V0_mV", "V0_d_mV"))
@pytest.mark.parametrize("bad_kind", ("bool", "nan", "inf"))
def test_simulate_rejects_bool_and_nonfinite_inputs(fn_name: str, kwarg: str, bad_kind: str):
    params = _tiny_params(2)
    if bad_kind == "bool":
        val = np.array([True, False], dtype=np.bool_)
        match = "bool"
    elif bad_kind == "nan":
        val = np.array([0.0, np.nan], dtype=np.float32)
        match = "finite"
    else:
        val = np.array([0.0, np.inf], dtype=np.float32)
        match = "finite"
    with pytest.raises(ValueError, match=match):
        _run_sim(fn_name, params, **{kwarg: val})


@pytest.mark.parametrize("fn_name", ("base", "hdp"))
def test_simulate_accepts_traced_inputs_under_jit(fn_name: str):
    params = _tiny_params(2)

    def run(is_ext, id_ext, v0_s, v0_d):
        out = _run_sim(
            fn_name,
            params,
            I_ext_s_pA=is_ext,
            I_ext_d_pA=id_ext,
            V0_mV=v0_s,
            V0_d_mV=v0_d,
            record_v=True,
        )
        return jnp.mean(out["V_s_mV"])

    val = jax.jit(run)(
        jnp.array([10.0, 20.0], jnp.float32),
        jnp.array([5.0, 5.0], jnp.float32),
        jnp.array([-70.0, -70.0], jnp.float32),
        jnp.array([-70.0, -70.0], jnp.float32),
    )
    assert jnp.isfinite(val)


def test_hdp_plasticity_mask_traced_and_non_numeric():
    params = _tiny_params(2)

    def run_masked(mask):
        out = _run_sim("hdp", params, plasticity_mask=mask, record_w_trace=True)
        return out["w_trace_nS"]

    w_tr = jax.jit(run_masked)(jnp.array([1.0, 0.0], jnp.float32))
    assert w_tr.shape == (4, 2)

    w_bool = run_masked(np.array([True, False], dtype=np.bool_))
    assert w_bool.shape == (4, 2)

    with pytest.raises(ValueError, match="shape"):
        jax.jit(run_masked)(jnp.array([1.0, 0.0, 1.0], jnp.float32))

    with pytest.raises(ValueError):
        run_masked(np.array(["yes", "no"]))

    with pytest.raises(ValueError):
        run_masked(np.array([object(), object()], dtype=object))


@pytest.mark.x64
def test_adex2comp_step_mixed_dtype_promotes_under_x64():
    """Under x64, float32 V_s with float64 params/inputs promotes to float64 instead of truncating."""
    p64 = make_adex2comp_explicit_params(
        ("E",),
        Cs_pF=150.0,
        Cd_pF=150.0,
        gLs_nS=7.5,
        gLd_nS=7.5,
        gc_nS=10.0,
        ELs_mV=-70.0,
        ELd_mV=-70.0,
        gL_exp_nS=7.5,
    )
    assert p64.Cs_pF.dtype == jnp.float64

    st_mixed = (
        jnp.asarray([-65.0], jnp.float32),
        jnp.asarray([-63.0], jnp.float64),
        jnp.asarray([1.0], jnp.float64),
        jnp.asarray([0], jnp.int32),
    )
    st_f64 = (
        jnp.asarray([-65.0], jnp.float64),
        jnp.asarray([-63.0], jnp.float64),
        jnp.asarray([1.0], jnp.float64),
        jnp.asarray([0], jnp.int32),
    )
    g64 = jnp.asarray([[0.5, 0.25]], jnp.float64)
    rev64 = jnp.asarray([0.0, -75.0], jnp.float64)
    comp = jnp.asarray([False, True])
    is64 = jnp.asarray([50.0], jnp.float64)
    id64 = jnp.asarray([25.0], jnp.float64)

    (vs_m, vd_m, w_m, _), _, _ = adex2comp_step(
        st_mixed, g64, rev64, comp, is64, id64, p64, dt_ms=0.1
    )
    (vs_64, vd_64, w_64, _), _, _ = adex2comp_step(
        st_f64, g64, rev64, comp, is64, id64, p64, dt_ms=0.1
    )
    assert vs_m.dtype == jnp.float64
    assert vd_m.dtype == jnp.float64
    assert w_m.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(vs_m), np.asarray(vs_64), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(vd_m), np.asarray(vd_64), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(w_m), np.asarray(w_64), rtol=1e-13, atol=1e-13)

    # All-float32 inputs with Python float dt_ms remain float32 under x64.
    p32 = p64._replace(**{f: jnp.asarray(getattr(p64, f), jnp.float32) for f in p64._fields[:-2]})
    st_f32 = (
        jnp.asarray([-65.0], jnp.float32),
        jnp.asarray([-63.0], jnp.float32),
        jnp.asarray([1.0], jnp.float32),
        jnp.asarray([0], jnp.int32),
    )
    (vs_32, vd_32, w_32, _), _, _ = adex2comp_step(
        st_f32,
        jnp.asarray([[0.5, 0.25]], jnp.float32),
        jnp.asarray([0.0, -75.0], jnp.float32),
        comp,
        jnp.asarray([50.0], jnp.float32),
        jnp.asarray([25.0], jnp.float32),
        p32,
        dt_ms=0.1,
    )
    assert vs_32.dtype == jnp.float32
    assert vd_32.dtype == jnp.float32
    assert w_32.dtype == jnp.float32


# --- adex_emitter_guards ---
# Regression guards for AdEx emitter validation, tracing, state, and dtype handling.
DT_MS = 0.1


def _base_kw(**extra):
    kw = dict(
        dt_ms=DT_MS,
        edge_pre=np.array([0, 1], dtype=np.int32),
        edge_post=np.array([1, 2], dtype=np.int32),
        edge_weight_nS=np.array([2.0, 1.5], dtype=np.float32),
        edge_receptor=np.array([0, 0], dtype=np.int32),
        edge_delay_steps=np.array([1, 1], dtype=np.int32),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=np.array([250.0, 0.0, 0.0], dtype=np.float32),
    )
    kw.update(extra)
    return make_adex_params(["E", "PV", "E"]), kw


def _hdp_kw(**extra):
    params, kw = _base_kw(
        hdp_rule=ISTDP_RULE_NAME,
        hdp_rule_params={"eta": 0.0},
        seed=0,
        record_w_trace=False,
    )
    kw.update(extra)
    return params, kw


# --- H1: traced edge_weight_nS in simulate_adex_hdp_registered ---
def test_h1_hdp_registered_traces_and_grads_edge_weight():
    params, kw = _hdp_kw()
    w0 = jnp.asarray(kw.pop("edge_weight_nS"), jnp.float32)

    def loss(w):
        out = simulate_adex_hdp_registered(params, n_steps=5, edge_weight_nS=w, **kw)
        return jnp.sum(out["V"])

    val, grad = jax.jit(jax.value_and_grad(loss))(w0)
    assert jnp.isfinite(val)
    assert grad.shape == w0.shape
    assert bool(jnp.all(jnp.isfinite(grad)))


# --- H2: traced state["step"] in simulate_adex_hdp_registered ---
def test_h2_hdp_registered_accepts_traced_state_step():
    params, kw = _hdp_kw()
    first = simulate_adex_hdp_registered(params, n_steps=4, return_state=True, **kw)

    def run_from_step(step):
        st = dict(first["state"], step=step)
        out = simulate_adex_hdp_registered(params, n_steps=4, state=st, **kw)
        return out["V"]

    out_jit = jax.jit(run_from_step)(jnp.int32(4))
    out_ref = simulate_adex_hdp_registered(params, n_steps=4, state=first["state"], **kw)["V"]
    np.testing.assert_array_equal(np.asarray(out_jit), np.asarray(out_ref))


# --- H3: simulate_adex state mapping, keys, shapes, and typed key shape ---
def test_h3_simulate_adex_validates_state_mapping_keys_and_shapes():
    params, kw = _base_kw()
    first = simulate_adex(params, n_steps=4, return_state=True, **kw)

    with pytest.raises(ValueError, match="mapping"):
        simulate_adex(params, n_steps=4, state="not_a_mapping", **kw)

    for missing_key in ("V_mV", "w_pA", "ref_steps", "g_nS", "delay_ring", "ext_ring"):
        bad = dict(first["state"])
        del bad[missing_key]
        with pytest.raises(ValueError, match="missing"):
            simulate_adex(params, n_steps=4, state=bad, **kw)

    bad_v = dict(first["state"], V_mV=jnp.zeros((2,), jnp.float32))
    with pytest.raises(ValueError, match="shape"):
        simulate_adex(params, n_steps=4, state=bad_v, **kw)

    bad_g = dict(first["state"], g_nS=jnp.zeros((3, 2), jnp.float32))
    with pytest.raises(ValueError, match="shape"):
        simulate_adex(params, n_steps=4, state=bad_g, **kw)


def test_h3_simulate_adex_validates_typed_prng_key_shape():
    params, kw = _base_kw(
        ext_targets=np.array([0], dtype=np.int32),
        ext_lambda=0.05,
        ext_weight_nS=1.0,
        ext_receptor=0,
        ext_delay_steps=1,
        key=jax.random.key(0),
    )
    first = simulate_adex(params, n_steps=4, return_state=True, **kw)
    # Positive control: matching typed key shape succeeds.
    simulate_adex(params, n_steps=4, state=first["state"], **kw)

    # Wrong-shape typed key must be refused.
    bad_key = jax.random.split(jax.random.key(0), 2)
    bad_state = dict(first["state"], ext_key=bad_key)
    with pytest.raises(ValueError, match="ext_key"):
        simulate_adex(params, n_steps=4, state=bad_state, **kw)


# --- H4: n_steps, dt_ms, receptor_reversal_mV, receptor_tau_ms ---
@pytest.mark.parametrize("kind", ("base", "hdp"))
@pytest.mark.parametrize("bad_steps", (True, False, np.bool_(True), 0, -1, 2.5))
def test_h4_rejects_bad_n_steps(kind: str, bad_steps):
    params, kw = _base_kw() if kind == "base" else _hdp_kw()
    fn = simulate_adex if kind == "base" else simulate_adex_hdp_registered
    with pytest.raises(ValueError, match="n_steps"):
        fn(params, n_steps=bad_steps, **kw)


@pytest.mark.parametrize("kind", ("base", "hdp"))
@pytest.mark.parametrize("bad_dt", (True, False, np.bool_(True), float("nan"), float("inf"), 0.0, -0.1))
def test_h4_rejects_bad_dt_ms(kind: str, bad_dt):
    params, kw = _base_kw() if kind == "base" else _hdp_kw()
    kw["dt_ms"] = bad_dt
    fn = simulate_adex if kind == "base" else simulate_adex_hdp_registered
    with pytest.raises(ValueError, match="dt_ms"):
        fn(params, n_steps=4, **kw)


@pytest.mark.parametrize("kind", ("base", "hdp"))
@pytest.mark.parametrize("bad_rev", ((True,), (np.nan,), (np.inf,), (-np.inf,)))
def test_h4_rejects_bad_receptor_reversal(kind: str, bad_rev):
    params, kw = _base_kw() if kind == "base" else _hdp_kw()
    kw["receptor_reversal_mV"] = bad_rev
    fn = simulate_adex if kind == "base" else simulate_adex_hdp_registered
    with pytest.raises(ValueError, match="receptor_reversal_mV"):
        fn(params, n_steps=4, **kw)


@pytest.mark.parametrize("kind", ("base", "hdp"))
@pytest.mark.parametrize("bad_tau", ((True,), (np.nan,), (np.inf,), (0.0,), (-1.0,)))
def test_h4_rejects_bad_receptor_tau(kind: str, bad_tau):
    params, kw = _base_kw() if kind == "base" else _hdp_kw()
    kw["receptor_tau_ms"] = bad_tau
    fn = simulate_adex if kind == "base" else simulate_adex_hdp_registered
    with pytest.raises(ValueError, match="receptor_tau_ms"):
        fn(params, n_steps=4, **kw)


# --- M6: bool rejection before float64 cast ---
def test_m6_spike_replace_lam_rejects_bool_before_cast():
    params, kw = _base_kw(
        spike_replace_mask=np.array([True, False, False]),
        spike_replace_lam=np.array([True, False, False], dtype=np.bool_),
        spike_replace_key=jax.random.PRNGKey(0),
    )
    with pytest.raises(ValueError, match="bool"):
        simulate_adex(params, n_steps=4, **kw)


@pytest.mark.parametrize("bad_w", (np.bool_(True), np.array([True, False], dtype=np.bool_)))
def test_m6_extm_weight_rejects_bool_scalar_and_1d(bad_w):
    given = {
        "extm_targets": np.array([0, 1], dtype=np.int32),
        "extm_lambda": 0.1,
        "extm_weight_nS": bad_w,
        "extm_receptor": np.array([0, 0], dtype=np.int32),
        "extm_delay_steps": np.array([1, 1], dtype=np.int32),
        "extm_entry_sizes": np.array([2], dtype=np.int32),
        "key": jnp.stack([jax.random.PRNGKey(0)], axis=0),
    }
    with pytest.raises(ValueError, match="extm_weight_nS"):
        _check_external_drive_multi(3, 1, given)


# --- M8: extended concrete AdExParams / I_ext_pA / V0_mV checks ---
@pytest.mark.parametrize("kind", ("base", "hdp"))
@pytest.mark.parametrize(
    ("field", "bad_val"),
    (
        ("gL_nS", 0.0),
        ("gL_nS", -1.0),
        ("tauw_ms", 0.0),
        ("tauw_ms", -5.0),
        ("Delta_mV", -0.1),
        ("Tref_ms", -1.0),
        ("EL_mV", float("nan")),
        ("a_nS", float("inf")),
        ("Vpeak_mV", float("inf")),
    ),
)
def test_m8_rejects_invalid_concrete_adex_params(kind: str, field: str, bad_val: float):
    params, kw = _base_kw() if kind == "base" else _hdp_kw()
    bad_arr = jnp.asarray([bad_val, float(getattr(params, field)[1]), float(getattr(params, field)[2])], jnp.float32)
    bad_params = params._replace(**{field: bad_arr})
    fn = simulate_adex if kind == "base" else simulate_adex_hdp_registered
    with pytest.raises(ValueError, match=field):
        fn(bad_params, n_steps=4, **kw)


@pytest.mark.parametrize("kind", ("base", "hdp"))
@pytest.mark.parametrize("bad_arr", (np.array([True, False, False]), np.array([0.0, np.nan, 0.0]), np.array([0.0, np.inf, 0.0])))
def test_m8_rejects_invalid_I_ext_and_V0(kind: str, bad_arr):
    params, kw = _base_kw() if kind == "base" else _hdp_kw()
    fn = simulate_adex if kind == "base" else simulate_adex_hdp_registered
    with pytest.raises(ValueError, match="I_ext_pA"):
        fn(params, n_steps=4, **{**kw, "I_ext_pA": bad_arr})
    with pytest.raises(ValueError, match="V0_mV"):
        fn(params, n_steps=4, **{**kw, "V0_mV": bad_arr})


# --- Sibling advisories ---
@pytest.mark.parametrize("field", ("edge0_pre", "edge0_post", "edge0_weight_nS", "edge0_receptor"))
def test_sibling_check_zero_delay_edges_rejects_bool(field: str):
    given = {
        "edge0_pre": np.array([0, 1], dtype=np.int32),
        "edge0_post": np.array([1, 0], dtype=np.int32),
        "edge0_weight_nS": np.array([0.2, 0.3], dtype=np.float32),
        "edge0_receptor": np.array([0, 0], dtype=np.int32),
    }
    given[field] = np.array([True, False], dtype=np.bool_)
    with pytest.raises(ValueError, match="bool"):
        _check_zero_delay_edges(2, 1, given)


def test_sibling_check_edges_detects_tracer_in_container():
    def run(w0):
        given = {
            "edge_pre": np.array([0, 1], dtype=np.int32),
            "edge_post": np.array([1, 0], dtype=np.int32),
            "edge_weight_nS": [w0, 0.3],
            "edge_receptor": np.array([0, 0], dtype=np.int32),
            "edge_delay_steps": np.array([1, 1], dtype=np.int32),
        }
        return _check_edges(2, 1, given)["weight"]

    out = jax.jit(run)(jnp.float32(0.2))
    np.testing.assert_allclose(np.asarray(out), np.array([0.2, 0.3], dtype=np.float32))


def test_sibling_hdp_plasticity_mask_checks_tracer_and_nonnumeric():
    params, kw = _hdp_kw()

    @jax.jit
    def run(mask):
        return simulate_adex_hdp_registered(params, n_steps=4, plasticity_mask=mask, **kw)["V"]

    out = run(jnp.array([1.0, 0.0], dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(out)))

    for bad_mask in (np.array([1 + 0j, 0j]), np.array(["a", "b"]), np.array([np.nan, 0.0])):
        with pytest.raises(ValueError, match="plasticity_mask"):
            simulate_adex_hdp_registered(params, n_steps=4, plasticity_mask=bad_mask, **kw)


def test_sibling_nonneg_float_and_checked_lambda_reject_numpy_and_jax_bool():
    for bad in (True, False, np.bool_(True), jnp.asarray(True)):
        with pytest.raises(ValueError, match="ext_weight_nS"):
            _nonneg_float("ext_weight_nS", bad)
        with pytest.raises(ValueError, match="ext_lambda"):
            _checked_lambda(bad)


def test_sibling_make_adex_params_runs_physical_check_before_vpeak():
    with pytest.raises(ValueError, match="C_pF"):
        make_adex_params(("E",), overrides={"E": {"C_pF": -1.0, "Vpeak_mV": -100.0}})


def test_sibling_adex2comp_step_preserves_float64_rev_ext():
    was_x64 = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        base = make_adex_params(("E",))
        p2 = make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=10.0)
        p2_f32 = p2._replace(**{
            f: jnp.asarray(getattr(p2, f), jnp.float32)
            for f in p2._fields
            if isinstance(getattr(p2, f), (jax.Array, np.ndarray))
        })
        state = (
            jnp.asarray([-65.0], jnp.float32),
            jnp.asarray([-65.0], jnp.float32),
            jnp.asarray([0.0], jnp.float32),
            jnp.asarray([0], jnp.int32),
        )
        (vs_new, _, _, _), _, _ = adex2comp_step(
            state,
            jnp.asarray([[0.0]], jnp.float32),
            jnp.asarray([0.0], jnp.float32),
            jnp.asarray([False]),
            jnp.asarray([0.0], jnp.float32),
            jnp.asarray([0.0], jnp.float32),
            p2_f32,
            dt_ms=0.1,
            g_ext_nS=jnp.asarray([1.0], jnp.float32),
            rev_ext_mV=jnp.asarray(0.0, jnp.float64),
        )
        assert vs_new.dtype == jnp.float64
    finally:
        jax.config.update("jax_enable_x64", was_x64)


# --- adex_shared_compile_cache_b55 ---
# Regression tests for shared compile cache on AdEx and AdEx2Comp routes.


def _compiled_elsewhere_warnings(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning)
        and "was compiled again for another Model" in str(w.message)
    ]


def _make_base_cfg(family: str, *, n_neurons: int = 8, seed: int = 0) -> jf.Configuration:
    cfg = jf.Configuration()
    cfg = cfg.network(name="net", n=n_neurons, cell_types={"E": 0.5, "PV": 0.5})
    cfg = cfg.emitter(family=family, adex_decay="exp")
    cfg = cfg.runtime(seed=seed)
    if family == "adex2comp":
        for ct in ("E", "PV"):
            cfg = cfg.cell_params({"cell_type": ct}, {"alpha_soma": 0.6, "g_c_nS": 10.0})
    cfg = cfg.mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
    conn_kw: dict = {
        "name": "ee",
        "source": {"cell_type": "E"},
        "target": {"cell_type": "E"},
        "mechanism": "AMPA",
        "weight": 0.4,
        "probability": 1.0,
        "delay_ms": 1.0,
    }
    cfg = cfg.connections(**conn_kw)
    return cfg


def _variant_models(family: str, *, n_variants: int = 4, n_neurons: int = 8) -> list[Model]:
    base = jf.construct(_make_base_cfg(family, n_neurons=n_neurons, seed=0))
    st_key = "adex" if family == "adex" else "adex2comp"
    em_base = base.params["emitter"]
    st_base = base.static[st_key]
    w_base = np.asarray(st_base["weight_nS"], dtype=np.float64)
    models: list[Model] = []
    for idx in range(n_variants):
        w_scale = 1.0 + 0.75 * idx
        drive_pA = np.linspace(450.0, 650.0, n_neurons, dtype=np.float64) + 80.0 * idx
        st_mod = {
            **st_base,
            "weight_nS": (w_base * w_scale).copy(),
            "triple_drive_pA": drive_pA.copy(),
        }
        if family == "adex":
            em_mod = em_base._replace(
                C_pF=em_base.C_pF + jnp.asarray(10.0 * idx, dtype=em_base.C_pF.dtype),
                EL_mV=em_base.EL_mV + jnp.asarray(0.5 * idx, dtype=em_base.EL_mV.dtype),
            )
        else:
            em_mod = em_base._replace(
                Cs_pF=em_base.Cs_pF + jnp.asarray(8.0 * idx, dtype=em_base.Cs_pF.dtype),
                ELs_mV=em_base.ELs_mV + jnp.asarray(0.5 * idx, dtype=em_base.ELs_mV.dtype),
            )
        models.append(
            Model(
                cfg=base.cfg,
                params={**base.params, "emitter": em_mod},
                static={**base.static, st_key: st_mod},
            )
        )
    return models


@pytest.mark.parametrize("family", ["adex", "adex2comp"])
@pytest.mark.parametrize("edge_delivery", ["all_edges", "event"])
def test_multi_model_uses_shared_compile_cache_zero_warnings_and_parity(
    family: str, edge_delivery: str
):
    models = _variant_models(family, n_variants=4, n_neurons=8)
    route_name = "simulate_adex" if family == "adex" else "simulate_adex2comp"
    rt_jit = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=True,
        recompilation_guard="warning",
        edge_delivery=edge_delivery,
    )
    rt_eager = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=False,
        edge_delivery=edge_delivery,
    )
    sim_jit = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_jit)
    sim_eager = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [m.simulate(sim_jit) for m in models]

    again = _compiled_elsewhere_warnings(caught)
    assert len(again) == 0, (
        f"Expected 0 compiled_elsewhere warnings for {family} ({edge_delivery}), "
        f"got {len(again)}: {[str(w.message) for w in again]}"
    )

    shared = [
        k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == route_name
    ]
    assert len(shared) == 1, (
        f"Expected 1 shared {route_name} entry for 4 distinct models ({edge_delivery}), got {len(shared)}"
    )

    refs = [m.simulate(sim_eager) for m in models]
    assert any(float(np.asarray(r.spikes).sum()) > 0.0 for r in refs), (
        f"Fixture must spike so edge weights act ({family})"
    )
    for out, ref, m in zip(outs, refs, models):
        assert out.metadata["runtime"]["jit"] is True
        assert any(k[0] == route_name for k in m._compiled_cache)
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i].V_m), np.asarray(outs[j].V_m))


@pytest.mark.parametrize("family", ["adex", "adex2comp"])
def test_shared_cache_with_poisson_drive_no_stale_closure(family: str):
    models = _variant_models(family, n_variants=3, n_neurons=8)
    drive = {
        "target_cell_types": ["E"],
        "n_sources": 4,
        "rate_hz": 40.0,
        "weight_nS": 1.5,
        "mechanism": "AMPA",
        "delay_ms": 1.0,
        "seed": 7,
    }
    rt_jit = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=True,
        recompilation_guard="exception",
        edge_delivery="all_edges",
    )
    rt_eager = jf.RuntimeConfig(
        recurrent_backend="edge_list",
        jit=False,
        edge_delivery="all_edges",
    )
    sim_jit = jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, poisson_drive=drive, runtime=rt_jit)
    sim_eager = jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, poisson_drive=drive, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [m.simulate(sim_jit) for m in models]

    assert _compiled_elsewhere_warnings(caught) == []
    refs = [m.simulate(sim_eager) for m in models]
    for out, ref in zip(outs, refs):
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))
    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i].V_m), np.asarray(outs[j].V_m))


def test_adex_shared_cache_separates_static_inputs_and_labels():
    base = jf.construct(_make_base_cfg("adex", n_neurons=8, seed=0))
    st_base = base.static["adex"]
    drive_pA = np.linspace(500.0, 700.0, 8, dtype=np.float64)
    model_a = Model(
        cfg=base.cfg,
        params=base.params,
        static={**base.static, "adex": {**st_base, "triple_drive_pA": drive_pA.copy()}},
    )
    model_delay = Model(
        cfg=base.cfg,
        params=base.params,
        static={
            **base.static,
            "adex": {
                **st_base,
                "triple_drive_pA": drive_pA.copy(),
                "delay_ms": np.full_like(np.asarray(st_base["delay_ms"], dtype=np.float64), 3.0),
            },
        },
    )
    model_tau = Model(
        cfg=base.cfg,
        params=base.params,
        static={
            **base.static,
            "adex": {
                **st_base,
                "triple_drive_pA": drive_pA.copy(),
                "receptor_tau_ms": (12.0,),
            },
        },
    )
    rt_jit = jf.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    rt_eager = jf.RuntimeConfig(recurrent_backend="edge_list", jit=False)
    sim_jit = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_jit)
    sim_eager = jf.Simulation(duration_ms=25.0, dt_ms=0.1, seed=0, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    for m in (model_a, model_delay, model_tau):
        out = m.simulate(sim_jit)
        ref = m.simulate(sim_eager)
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))

    assert not np.array_equal(
        np.asarray(model_a.simulate(sim_jit).V_m),
        np.asarray(model_delay.simulate(sim_jit).V_m),
    )
    assert not np.array_equal(
        np.asarray(model_a.simulate(sim_jit).V_m),
        np.asarray(model_tau.simulate(sim_jit).V_m),
    )


def test_adex_private_copy_guards_static_mutation():
    base = jf.construct(_make_base_cfg("adex", n_neurons=8, seed=0))
    st_mut = {
        **base.static["adex"],
        "triple_drive_pA": np.full(8, 550.0, dtype=np.float64),
        "delay_ms": np.full_like(np.asarray(base.static["adex"]["delay_ms"], dtype=np.float64), 1.0),
    }
    m1 = Model(cfg=base.cfg, params=base.params, static={**base.static, "adex": st_mut})
    rt_jit = jf.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    sim_jit = jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, runtime=rt_jit)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    out1 = m1.simulate(sim_jit)
    orig_v = np.asarray(out1.V_m).copy()
    assert np.isfinite(orig_v).all()
    # Mutate caller-owned array in place and re-run: must match eager for the new delay.
    st_mut["delay_ms"][:] = 4.0
    out2 = m1.simulate(sim_jit)
    ref2 = m1.simulate(
        jf.Simulation(duration_ms=20.0, dt_ms=0.1, seed=0, runtime=jf.RuntimeConfig(jit=False))
    )
    np.testing.assert_allclose(np.asarray(out2.V_m), np.asarray(ref2.V_m), rtol=1e-5, atol=1e-5)


def test_adex2comp_scan_unroll_in_shared_key():
    from jaxfne._model_simulate import _simulate_adex2comp

    base = jf.construct(_make_base_cfg("adex2comp", n_neurons=8, seed=0))
    st_mod = {
        **base.static["adex2comp"],
        "triple_drive_pA": np.full(8, 550.0, dtype=np.float64),
    }
    m = Model(cfg=base.cfg, params=base.params, static={**base.static, "adex2comp": st_mod})
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    for unroll in (1, 2):
        rt = jf.RuntimeConfig(
            recurrent_backend="edge_list", jit=True, recompilation_guard="exception", scan_unroll=unroll
        )
        _simulate_adex2comp(m, jf.Simulation(duration_ms=10.0, dt_ms=0.1, seed=0, runtime=rt), rt)
    entries = [k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_adex2comp"]
    assert len(entries) == 2
