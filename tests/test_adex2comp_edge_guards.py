"""Regression guards for edge, input, tracer, overflow, and mixed-dtype handling in adex2comp."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_adex import _check_edges, make_adex_params
from jaxfne.emitters_adex2comp import (
    adex2comp_step,
    make_adex2comp_explicit_params,
    make_adex2comp_matched_params,
    simulate_adex2comp,
    simulate_adex2comp_hdp_registered,
)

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
