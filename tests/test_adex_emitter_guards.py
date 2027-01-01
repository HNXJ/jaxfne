"""Regression guards for AdEx emitter validation, tracing, state, and dtype handling."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
from jaxfne.emitters_adex2comp import adex2comp_step, make_adex2comp_matched_params
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME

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
