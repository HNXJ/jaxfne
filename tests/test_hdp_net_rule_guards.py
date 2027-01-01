"""Regression guards for hdp_network and hdp_rule validation and numerics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import hdp_network as hn
from jaxfne.hdp_rule import (
    HDPRuleContext,
    HDPRuleDescriptor,
    HDPRuleUpdate,
    _trace_decay_dH,
    _trace_tau,
    apply_registered_rule_update,
    check_hdp_rule_params,
    get_hdp_rule,
    list_registered_hdp_rules,
    register_hdp_rule,
    superpose_hdp_rules,
)


def _dummy_ctx(
    *,
    H: jnp.ndarray,
    aux: jnp.ndarray | None = None,
    dt: float | jnp.ndarray = 1.0,
    dt_ms: float | None = None,
    rule_params: dict | None = None,
    spikes: jnp.ndarray | None = None,
) -> HDPRuleContext:
    n = int(H.shape[0])
    spk = jnp.zeros((n,), dtype=H.dtype) if spikes is None else spikes
    aux_arr = jnp.zeros((0,), dtype=H.dtype) if aux is None else aux
    return HDPRuleContext(
        H=H,
        aux=aux_arr,
        v=jnp.zeros((n,), dtype=H.dtype),
        u=jnp.zeros((n,), dtype=H.dtype),
        spikes=spk,
        prev_spikes=jnp.zeros((n,), dtype=H.dtype),
        syn_state=jnp.zeros((1,), dtype=H.dtype),
        w=jnp.array([1.0], dtype=H.dtype),
        pre=jnp.array([0], dtype=jnp.int32),
        post=jnp.array([1], dtype=jnp.int32),
        exc_mask=jnp.array([True]),
        dt=jnp.asarray(dt, dtype=H.dtype),
        n_neurons=n,
        rule_params={} if rule_params is None else rule_params,
        key=jax.random.PRNGKey(0),
        pre_sp=None,
        dt_ms=dt_ms,
    )


def _ensure_rule(name: str, descriptor: HDPRuleDescriptor, step_fn) -> None:
    if name not in list_registered_hdp_rules():
        register_hdp_rule(descriptor, step_fn)


# --- hdp_network.run rejects hdp_rule_params ---------------------------------


def test_hdp_network_run_rejects_hdp_rule_params():
    cfg = hn.HDPColumnConfig(n_neurons=8, duration_ms=4.0, dt_ms=0.5, seed=1)
    model = hn.build_model(cfg)
    with pytest.raises(ValueError, match="hdp_rule_params"):
        hn.run(
            model,
            cfg,
            4.0,
            1,
            hdp_kwargs={"hdp_rule_params": {"k_h": 0.1}},
        )


# --- disable_plasticity whitelists legacy rules & rejects typos --------------


@pytest.mark.parametrize("rule", ("signed_linear", "signed_quadratic", "hebbian_product"))
def test_disable_plasticity_accepts_legacy_rules(rule):
    out = hn.disable_plasticity({"hdp_rule": rule, "K_HDP": 0.2, "K_w_ctrl": 0.01})
    assert out["K_HDP"] == 0.0
    assert out["K_w_ctrl"] == 0.0
    assert out["hdp_rule"] == rule


@pytest.mark.parametrize("bad_rule", ("signed_linera", "no_such_hdp_rule"))
def test_disable_plasticity_rejects_unknown_rule_name(bad_rule):
    with pytest.raises(ValueError, match=bad_rule):
        hn.disable_plasticity({"hdp_rule": bad_rule, "K_HDP": 0.2})


# --- projection_mask / pin_projection_weights / _validated_mask --------------


def test_projection_mask_rejects_non_1d_include():
    with pytest.raises(ValueError, match="1-D"):
        hn.projection_mask(4, [[0, 1]])


@pytest.mark.parametrize(
    "bad_include",
    ([0.5, 1.0], [0.0, 1.0], [True, False], np.array([], dtype=bool)),
)
def test_projection_mask_rejects_non_integer_include(bad_include):
    with pytest.raises(ValueError, match="integer dtype"):
        hn.projection_mask(4, bad_include)


def test_projection_mask_accepts_empty_list():
    mask = hn.projection_mask(3, [])
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [False, False, False])


@pytest.mark.parametrize("bad_val", (float("nan"), float("inf"), float("-inf")))
def test_pin_projection_weights_rejects_nonfinite_mask(bad_val):
    with pytest.raises(ValueError, match="finite"):
        hn.pin_projection_weights(jnp.array([0.1, 0.2]), [1.0, bad_val], 0.5)


def test_pin_projection_weights_uses_half_threshold():
    pinned = hn.pin_projection_weights(
        jnp.array([0.1, 0.2, 0.3]), [0.2, 0.8, 0.5], 0.9
    )
    np.testing.assert_array_equal(
        np.asarray(pinned), np.array([0.9, 0.2, 0.9], dtype=np.float32)
    )


def test_validated_mask_normalizes_with_half_threshold():
    dis = hn.disable_plasticity({"K_HDP": 0.1}, mask=[0.2, 0.8, 0.5])
    np.testing.assert_array_equal(
        np.asarray(dis["plasticity_mask"]), np.array([0.0, 1.0, 0.0])
    )
    clp = hn.clamp_plasticity({"K_HDP": 0.1}, mask=[0.2, 0.8, 0.5], value=0.4)
    np.testing.assert_array_equal(
        np.asarray(clp["plasticity_mask"]), np.array([0.0, 1.0, 0.0])
    )


# --- trace rules: traced tau, traced dt with dt_ms, invalid tau --------------


@pytest.mark.parametrize(
    ("rule_name", "param_key", "h_shape"),
    (
        ("trace_ltp", "tau_plus", (2,)),
        ("trace_ltd", "tau_minus", (2,)),
        ("trace_stdp", "tau_plus", (2, 2)),
        ("trace_stdp", "tau_minus", (2, 2)),
    ),
)
def test_trace_rules_grad_wrt_tau(rule_name, param_key, h_shape):
    _, step_fn = get_hdp_rule(rule_name)

    def loss(tau):
        ctx = _dummy_ctx(
            H=jnp.ones(h_shape, dtype=jnp.float32),
            dt=1.0,
            dt_ms=1.0,
            rule_params={param_key: tau},
        )
        return jnp.sum(step_fn(ctx).dH)

    grad = jax.grad(loss)(jnp.asarray(17.0, dtype=jnp.float32))
    assert bool(jnp.isfinite(grad))
    assert float(jnp.abs(grad)) > 0.0


@pytest.mark.parametrize(
    ("rule_name", "param_key", "h_shape"),
    (
        ("trace_ltp", "tau_plus", (2,)),
        ("trace_ltd", "tau_minus", (2,)),
        ("trace_stdp", "tau_plus", (2, 2)),
    ),
)
@pytest.mark.parametrize("bad_tau", (0.0, -5.0, float("nan"), float("inf")))
def test_trace_rules_reject_invalid_concrete_tau(rule_name, param_key, h_shape, bad_tau):
    _, step_fn = get_hdp_rule(rule_name)
    ctx = _dummy_ctx(H=jnp.ones(h_shape, dtype=jnp.float32), rule_params={param_key: bad_tau})
    with pytest.raises(ValueError, match="finite and > 0"):
        step_fn(ctx)


def test_trace_decay_grad_wrt_dt_preserved_when_dt_ms_set():
    h = jnp.array([1.0, 2.0], dtype=jnp.float32)
    spk = jnp.array([0.0, 0.0], dtype=jnp.float32)

    def loss_with_dt_ms(dt):
        return jnp.sum(_trace_decay_dH(h, spk, dt, 10.0, dt_ms=1.0))

    def loss_no_dt_ms(dt):
        return jnp.sum(_trace_decay_dH(h, spk, dt, 10.0, dt_ms=None))

    g_with = jax.grad(loss_with_dt_ms)(jnp.asarray(1.0, dtype=jnp.float32))
    g_without = jax.grad(loss_no_dt_ms)(jnp.asarray(1.0, dtype=jnp.float32))
    assert bool(jnp.isfinite(g_with))
    assert float(jnp.abs(g_with)) > 0.0
    np.testing.assert_allclose(np.asarray(g_with), np.asarray(g_without), rtol=1e-5, atol=1e-7)

    # Finite-diff vs jax.grad at both dt == dt_ms and dt != dt_ms.
    eps = 1e-3
    for dt_val in (1.0, 2.5):
        dt0 = jnp.asarray(dt_val, dtype=jnp.float32)
        g_ad = float(jax.grad(loss_with_dt_ms)(dt0))
        fd = float(
            (loss_with_dt_ms(jnp.asarray(dt_val + eps, dtype=jnp.float32))
             - loss_with_dt_ms(jnp.asarray(dt_val - eps, dtype=jnp.float32)))
            / (2.0 * eps)
        )
        np.testing.assert_allclose(g_ad, fd, rtol=1e-3, atol=1e-5)


def test_trace_decay_jit_and_vmap_respect_dt_when_not_dt_ms():
    h = jnp.array([1.0, 2.0], dtype=jnp.float32)
    spk = jnp.array([0.0, 1.0], dtype=jnp.float32)
    tau = 10.0
    dts = jnp.array([0.5, 1.0, 2.5], dtype=jnp.float32)

    got_jit = jax.jit(lambda dt: _trace_decay_dH(h, spk, dt, tau, dt_ms=1.0))(
        jnp.asarray(2.5, dtype=jnp.float32)
    )
    ref_jit = _trace_decay_dH(h, spk, jnp.asarray(2.5, dtype=jnp.float32), tau, dt_ms=None)
    np.testing.assert_allclose(np.asarray(got_jit), np.asarray(ref_jit), rtol=0.0, atol=0.0)

    got_vmap = jax.vmap(lambda dt: _trace_decay_dH(h, spk, dt, tau, dt_ms=1.0))(dts)
    ref_vmap = jax.vmap(lambda dt: _trace_decay_dH(h, spk, dt, tau, dt_ms=None))(dts)
    # Off-nominal dt values must match jnp.expm1(-dt / tau) exactly.
    np.testing.assert_allclose(np.asarray(got_vmap[0]), np.asarray(ref_vmap[0]), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(got_vmap[2]), np.asarray(ref_vmap[2]), rtol=0.0, atol=0.0)
    # Nominal dt == dt_ms stays within 1 float32 ulp of jnp.expm1.
    np.testing.assert_allclose(np.asarray(got_vmap[1]), np.asarray(ref_vmap[1]), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "bad_tau",
    (1e40, 1e-50, True, np.bool_(True), np.array(True), 10**400),
)
def test_trace_tau_rejects_float32_overflow_underflow_and_bool(bad_tau):
    with pytest.raises(ValueError, match="finite and > 0"):
        _trace_tau(bad_tau, jnp.float32, "tau_plus")


def test_trace_ltp_dt_zero_finite():
    _, step_fn = get_hdp_rule("trace_ltp")
    ctx = _dummy_ctx(
        H=jnp.array([1.0, 0.5], dtype=jnp.float32),
        dt=0.0,
        spikes=jnp.array([1.0, 1.0], dtype=jnp.float32),
    )
    upd = step_fn(ctx)
    assert bool(jnp.all(jnp.isfinite(upd.dH)))
    assert bool(jnp.all(jnp.isfinite(upd.d_theta["edge_weight"])))


# --- superpose_hdp_rules & check_hdp_rule_params -----------------------------


def test_superpose_rejects_component_undeclared_theta_target():
    _ensure_rule(
        "guard_sup_w_only_bad",
        HDPRuleDescriptor(name="guard_sup_w_only_bad", theta_targets=("edge_weight",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            d_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    _ensure_rule(
        "guard_sup_b_only",
        HDPRuleDescriptor(name="guard_sup_b_only", theta_targets=("drive_bias",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            d_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    if "guard_sup_undecl_pair" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_undecl_pair", ["guard_sup_w_only_bad", "guard_sup_b_only"])
    _, step_fn = get_hdp_rule("guard_sup_undecl_pair")
    ctx = _dummy_ctx(H=jnp.ones((2, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match="guard_sup_w_only_bad.*undeclared.*drive_bias"):
        step_fn(ctx)


def test_superpose_rejects_component_undeclared_j_theta_target():
    _ensure_rule(
        "guard_sup_jw_bad",
        HDPRuleDescriptor(name="guard_sup_jw_bad", theta_targets=("edge_weight",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            j_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    _ensure_rule(
        "guard_sup_b_only",
        HDPRuleDescriptor(name="guard_sup_b_only", theta_targets=("drive_bias",)),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            d_theta={"drive_bias": jnp.zeros_like(ctx.H)},
        ),
    )
    if "guard_sup_undecl_j_pair" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_undecl_j_pair", ["guard_sup_jw_bad", "guard_sup_b_only"])
    _, step_fn = get_hdp_rule("guard_sup_undecl_j_pair")
    ctx = _dummy_ctx(H=jnp.ones((2, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match="guard_sup_jw_bad.*undeclared.*drive_bias"):
        step_fn(ctx)


def test_superpose_rejects_component_wrong_jH_size():
    _ensure_rule(
        "guard_sup_bad_jh",
        HDPRuleDescriptor(name="guard_sup_bad_jh"),
        lambda ctx: HDPRuleUpdate(
            dH=jnp.zeros_like(ctx.H),
            jH=jnp.zeros((1,), dtype=ctx.H.dtype),
        ),
    )
    _ensure_rule(
        "guard_sup_ok_zero",
        HDPRuleDescriptor(name="guard_sup_ok_zero"),
        lambda ctx: HDPRuleUpdate(dH=jnp.zeros_like(ctx.H)),
    )
    if "guard_sup_bad_jh_pair" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_bad_jh_pair", ["guard_sup_bad_jh", "guard_sup_ok_zero"])
    _, step_fn = get_hdp_rule("guard_sup_bad_jh_pair")
    ctx = _dummy_ctx(H=jnp.ones((3, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match="guard_sup_bad_jh.*jH of size"):
        step_fn(ctx)


def test_check_hdp_rule_params_recurses_superposed_components():
    if "guard_sup_trace_params" not in list_registered_hdp_rules():
        superpose_hdp_rules("guard_sup_trace_params", ["trace_ltp", "trace_ltd"])
    with pytest.raises(ValueError, match="trace_ltp.*A_plus_typo"):
        check_hdp_rule_params(
            "guard_sup_trace_params",
            {"trace_ltp": {"A_plus_typo": 0.01}},
        )
    with pytest.raises(ValueError, match="trace_ltp.*mapping"):
        check_hdp_rule_params(
            "guard_sup_trace_params",
            {"trace_ltp": 0.5},
        )
    merged = check_hdp_rule_params(
        "guard_sup_trace_params",
        {"trace_ltp": {"A_plus": 0.01}},
    )
    assert merged["trace_ltp"]["A_plus"] == 0.01
    assert merged["trace_ltp"]["tau_plus"] == 17.0
    assert merged["trace_ltd"]["tau_minus"] == 34.0
    desc, _ = get_hdp_rule("guard_sup_trace_params")
    merged["trace_ltp"]["A_plus"] = 999.0
    assert desc.default_params["trace_ltp"]["A_plus"] == 0.005


# --- Euler decay stability clamp for synthetic_presyn_gain / eligibility -----


@pytest.mark.parametrize(("gamma", "dt"), ((5.0, 1.0), (50.0, 0.5)))
def test_synthetic_presyn_gain_large_gamma_does_not_overshoot(gamma, dt):
    _, step_fn = get_hdp_rule("synthetic_presyn_gain")
    h0 = jnp.array([3.0, 0.2], dtype=jnp.float32)
    ctx = _dummy_ctx(H=h0, dt=dt, rule_params={"k_h": 0.0, "k_w": 0.0, "gamma": gamma})
    upd = step_fn(ctx)
    h_next = h0 + dt * upd.dH
    np.testing.assert_allclose(np.asarray(h_next), [1.0, 1.0], atol=1e-6)


@pytest.mark.parametrize(("tau_e", "dt"), ((0.0, 1.0), (0.2, 1.0)))
def test_eligibility_trace_gain_small_tau_does_not_blow_up(tau_e, dt):
    _, step_fn = get_hdp_rule("eligibility_trace_gain")
    h0 = jnp.array([2.5, 0.5], dtype=jnp.float32)
    e0 = jnp.array([1.5], dtype=jnp.float32)
    ctx = _dummy_ctx(
        H=h0,
        aux=e0,
        dt=dt,
        rule_params={"k_h": 0.0, "k_w": 0.0, "gamma": 10.0, "tau_e": tau_e},
    )
    upd = step_fn(ctx)
    h_next = h0 + dt * upd.dH
    e_next = e0 + dt * upd.d_aux
    np.testing.assert_allclose(np.asarray(h_next), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.asarray(e_next), [0.0], atol=1e-6)


# --- apply_registered_rule_update rejects broadcasting dH / jH ---------------


def test_apply_registered_rule_update_rejects_dH_broadcast():
    desc = HDPRuleDescriptor(name="guard_dh_bcast")
    with pytest.raises(ValueError, match="dH.*shape"):
        apply_registered_rule_update(
            descriptor=desc,
            rule_step=lambda ctx: HDPRuleUpdate(dH=jnp.zeros((2, 1), dtype=ctx.H.dtype)),
            H=jnp.ones((2, 2), dtype=jnp.float32),
            aux=jnp.zeros((0,), dtype=jnp.float32),
            bias=jnp.zeros((2,), dtype=jnp.float32),
            v=jnp.zeros((2,), dtype=jnp.float32),
            u=jnp.zeros((2,), dtype=jnp.float32),
            spikes=jnp.zeros((2,), dtype=jnp.float32),
            prev_spikes=jnp.zeros((2,), dtype=jnp.float32),
            syn_state=jnp.zeros((1,), dtype=jnp.float32),
            w=jnp.array([1.0], dtype=jnp.float32),
            pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([1], dtype=jnp.int32),
            exc_mask=None,
            dt=jnp.asarray(1.0, dtype=jnp.float32),
            n_neurons=2,
            rule_params={},
            key=jax.random.PRNGKey(0),
            pre_sp=None,
            rule_name="guard_dh_bcast",
        )


def test_apply_registered_rule_update_rejects_jH_broadcast():
    desc = HDPRuleDescriptor(name="guard_jh_bcast")
    with pytest.raises(ValueError, match="jH.*shape"):
        apply_registered_rule_update(
            descriptor=desc,
            rule_step=lambda ctx: HDPRuleUpdate(
                dH=jnp.zeros_like(ctx.H),
                jH=jnp.zeros((1,), dtype=ctx.H.dtype),
            ),
            H=jnp.ones((3,), dtype=jnp.float32),
            aux=jnp.zeros((0,), dtype=jnp.float32),
            bias=jnp.zeros((3,), dtype=jnp.float32),
            v=jnp.zeros((3,), dtype=jnp.float32),
            u=jnp.zeros((3,), dtype=jnp.float32),
            spikes=jnp.zeros((3,), dtype=jnp.float32),
            prev_spikes=jnp.zeros((3,), dtype=jnp.float32),
            syn_state=jnp.zeros((1,), dtype=jnp.float32),
            w=jnp.array([1.0], dtype=jnp.float32),
            pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([1], dtype=jnp.int32),
            exc_mask=None,
            dt=jnp.asarray(1.0, dtype=jnp.float32),
            n_neurons=3,
            rule_params={},
            key=jax.random.PRNGKey(0),
            pre_sp=None,
            rule_name="guard_jh_bcast",
        )
