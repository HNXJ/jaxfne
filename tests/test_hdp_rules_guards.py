"""Guard and numerical-reliability tests for multiscale, PCL STDP, and ephaptic HDP rules."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import hdp_rules_pcl
from jaxfne.hdp_rule import HDPRuleContext, apply_registered_rule_update, get_hdp_rule
from jaxfne.hdp_rules_ephaptic import (
    EPHAPTIC_RULE_NAME,
    ephaptic_field,
    ephaptic_rule_params,
)
from jaxfne.hdp_rules_multiscale import register_macro_bridge_rule
from jaxfne.multiscale.mechanisms import CustomPopulationSpec


def _make_ctx(
    *,
    aux: jax.Array,
    n_neurons: int = 2,
    n_edges: int = 2,
    dt: float | jax.Array = 0.5,
    spikes: jax.Array | None = None,
    v: jax.Array | None = None,
    w: jax.Array | None = None,
    pre: jax.Array | None = None,
    post: jax.Array | None = None,
    rule_params: dict,
) -> HDPRuleContext:
    return HDPRuleContext(
        H=jnp.zeros((n_neurons,), dtype=jnp.float32),
        aux=aux,
        v=jnp.zeros((n_neurons,), dtype=jnp.float32) if v is None else v,
        u=jnp.zeros((n_neurons,), dtype=jnp.float32),
        spikes=jnp.zeros((n_neurons,), dtype=jnp.float32) if spikes is None else spikes,
        prev_spikes=jnp.zeros((n_neurons,), dtype=jnp.float32),
        syn_state=jnp.zeros((n_neurons,), dtype=jnp.float32),
        w=jnp.ones((n_edges,), dtype=jnp.float32) if w is None else w,
        pre=jnp.arange(n_edges, dtype=jnp.int32) % n_neurons if pre is None else pre,
        post=(jnp.arange(n_edges, dtype=jnp.int32) + 1) % n_neurons if post is None else post,
        exc_mask=jnp.ones((n_edges,), dtype=bool),
        dt=jnp.asarray(dt, dtype=jnp.float32),
        n_neurons=n_neurons,
        rule_params=rule_params,
        key=jax.random.PRNGKey(0),
    )


def _get_or_register_bridge(
    name: str,
    step_fn,
    *,
    n_macro_state: int = 1,
    delay_steps: int = 0,
    macro_stride: int = 1,
):
    from jaxfne.hdp_rule import is_registered_hdp_rule

    if not is_registered_hdp_rule(name):
        spec = CustomPopulationSpec(
            name=f"{name}_spec",
            init_fn=lambda p: jnp.zeros((n_macro_state,), dtype=jnp.float32),
            step_fn=step_fn,
        )
        register_macro_bridge_rule(
            name,
            spec,
            n_macro_state=n_macro_state,
            delay_steps=delay_steps,
            macro_stride=macro_stride,
            macro_input_key="r_in",
            output_key="y",
        )
    return get_hdp_rule(name)


# --- Multiscale macro bridge ---


@pytest.mark.parametrize(
    ("idx", "kwargs", "match"),
    [
        (0, {"n_macro_state": True}, "n_macro_state"),
        (1, {"n_macro_state": 1.0}, "n_macro_state"),
        (2, {"delay_steps": True}, "delay_steps"),
        (3, {"delay_steps": 1.5}, "delay_steps"),
        (4, {"delay_steps": -1}, "delay_steps"),
        (5, {"macro_stride": True}, "macro_stride"),
        (6, {"macro_stride": 2.0}, "macro_stride"),
        (7, {"macro_stride": 0}, "macro_stride"),
        (8, {"n_macro_state": 4, "macro_state_shape": (2, 3)}, "macro_state_shape"),
    ],
)
def test_macro_bridge_rejects_invalid_structure_params(idx: int, kwargs: dict, match: str) -> None:
    spec = CustomPopulationSpec(
        name="_guard_bad_macro",
        init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=lambda st, inp, dt_ms, p: (st, {"y": st[0]}),
    )
    base = {"n_macro_state": 1, "delay_steps": 0, "macro_stride": 1}
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        register_macro_bridge_rule(f"_guard_bad_macro_rule_{idx}", spec, **base)


def test_macro_bridge_step0_passes_elapsed_dt_to_macro_step() -> None:
    def _step_fn(st, inp, dt_ms, p):
        # Record the exact dt_ms passed to the macro integrator.
        return jnp.array([dt_ms], dtype=st.dtype), {"y": dt_ms}

    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_elapsed_dt", _step_fn, n_macro_state=1, delay_steps=0, macro_stride=4
    )
    aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    dts_seen = {}
    for step in range(5):
        ctx = _make_ctx(
            aux=aux,
            dt=0.5,
            rule_params={**desc.default_params, "w_fb": 1.0},
        )
        upd = rule_fn(ctx)
        aux = aux + upd.j_aux
        if step in (0, 4):
            dts_seen[step] = float(aux[0])
    assert dts_seen[0] == pytest.approx(0.5, abs=1e-6)
    assert dts_seen[4] == pytest.approx(2.0, abs=1e-6)


def test_macro_bridge_hold_preserves_tiny_and_dynamic_w_fb() -> None:
    def _step_fn(st, inp, dt_ms, p):
        return jnp.array([inp["r_in"]], dtype=st.dtype), {"y": jnp.asarray(10.0, dtype=st.dtype)}

    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_hold_fb", _step_fn, n_macro_state=1, delay_steps=0, macro_stride=4
    )
    aux0 = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    # Step 0 with tiny nonzero w_fb (below old 1e-12 cutoff).
    w_tiny = 1e-20
    ctx0 = _make_ctx(aux=aux0, dt=0.5, rule_params={**desc.default_params, "w_fb": w_tiny})
    upd0 = rule_fn(ctx0)
    aux1 = aux0 + upd0.j_aux
    assert float(aux1[-2]) == pytest.approx(10.0 * w_tiny, rel=1e-5)

    # Step 1 (hold) with same tiny w_fb must keep target_bias nonzero (no comb-pulsing).
    ctx1 = _make_ctx(aux=aux1, dt=0.5, rule_params={**desc.default_params, "w_fb": w_tiny})
    upd1 = rule_fn(ctx1)
    aux2 = aux1 + upd1.j_aux
    assert float(aux2[-2]) == pytest.approx(10.0 * w_tiny, rel=1e-5)
    assert float(jnp.max(jnp.abs(upd1.j_theta["drive_bias"]))) == pytest.approx(0.0, abs=1e-25)

    # Step 2 (hold) with dynamic w_fb=2.5 must scale the held observable directly.
    ctx2 = _make_ctx(aux=aux2, dt=0.5, rule_params={**desc.default_params, "w_fb": 2.5})
    upd2 = rule_fn(ctx2)
    aux3 = aux2 + upd2.j_aux
    assert float(aux3[-2]) == pytest.approx(25.0, rel=1e-5)
    assert jnp.allclose(upd2.j_theta["drive_bias"], 25.0 - 10.0 * w_tiny, rtol=1e-5)

    # Step 3 (hold) with w_fb=0.0 cancels prev_bias to zero.
    ctx3 = _make_ctx(aux=aux3, dt=0.5, rule_params={**desc.default_params, "w_fb": 0.0})
    upd3 = rule_fn(ctx3)
    aux4 = aux3 + upd3.j_aux
    assert float(aux4[-2]) == 0.0
    assert jnp.allclose(upd3.j_theta["drive_bias"], -25.0, rtol=1e-5)


def test_macro_bridge_wraps_without_freeze_or_step0_reset() -> None:
    def _step_fn(st, inp, dt_ms, p):
        return jnp.array([inp["r_in"]], dtype=st.dtype), {"y": st[0] + 1.0}

    stride, delay = 2, 2
    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_wrap", _step_fn, n_macro_state=1, delay_steps=delay, macro_stride=stride
    )
    assert "fb_raw" in desc.aux_coords
    assert "step_idx" in desc.aux_coords
    idx_step = desc.aux_coords.index("step_idx")
    aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)

    # Walk across multiple full ring periods (stride * delay = 4 steps).
    # Constant 1 spike per neuron per step at dt=0.5 ms -> rate = 2000 Hz on every full stride.
    # After wrap, elapsed_dt_ms must stay macro_dt_ms (1.0 ms), never reverting to ctx.dt (0.5 ms).
    ones = jnp.ones((2,), dtype=jnp.float32)
    for step in range(3 * stride * delay + 2):
        ctx = _make_ctx(aux=aux, dt=0.5, spikes=ones, rule_params={**desc.default_params, "w_fb": 1.0})
        aux = aux + rule_fn(ctx).j_aux
        assert float(aux[idx_step]) < stride

    # At step 12 (a macro update after wrapping), ring holds 2000 Hz, NOT 4000 Hz.
    assert float(aux[0]) == pytest.approx(2000.0, rel=1e-5)

    # Injecting a large float32 step_idx (2**24) must not freeze progression.
    aux_big = aux.at[idx_step].set(jnp.float32(2**24))
    ctx_big = _make_ctx(aux=aux_big, dt=0.5, spikes=ones, rule_params={**desc.default_params, "w_fb": 1.0})
    aux_after = aux_big + rule_fn(ctx_big).j_aux
    assert float(aux_after[idx_step]) < stride


def test_macro_bridge_zero_w_fb_double_where_ad_safe() -> None:
    def _step_inf(st, inp, dt_ms, p):
        return st, {"y": jnp.asarray(jnp.inf, dtype=st.dtype)}

    desc, rule_fn = _get_or_register_bridge(
        "_guard_macro_ad_zero_w", _step_inf, n_macro_state=1, delay_steps=0, macro_stride=1
    )
    aux0 = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)

    def _loss(w_fb):
        ctx = _make_ctx(aux=aux0, dt=0.5, rule_params={**desc.default_params, "w_fb": w_fb})
        upd = rule_fn(ctx)
        return jnp.sum(upd.j_theta["drive_bias"])

    val, grad = jax.value_and_grad(_loss)(jnp.float32(0.0))
    assert float(val) == 0.0
    assert bool(jnp.isfinite(grad))
    assert float(grad) == 0.0

    # Finite macro output must preserve exact d(target_bias)/d(w_fb) = fb_raw * sum(t_mask) at w_fb == 0.0.
    y_fin = jnp.float32(3.5)

    def _step_fin(st, inp, dt_ms, p):
        return st, {"y": y_fin}

    desc_f, rule_fn_f = _get_or_register_bridge(
        "_guard_macro_ad_zero_w_fin", _step_fin, n_macro_state=1, delay_steps=0, macro_stride=1
    )
    aux0_f = jnp.zeros((len(desc_f.aux_coords),), dtype=jnp.float32)
    t_mask = jnp.array([1.0, 0.25], dtype=jnp.float32)

    def _loss_fin(w_fb):
        ctx = _make_ctx(
            aux=aux0_f,
            dt=0.5,
            rule_params={**desc_f.default_params, "w_fb": w_fb, "target_mask": t_mask},
        )
        upd = rule_fn_f(ctx)
        return jnp.sum(upd.j_theta["drive_bias"])

    val_f, grad_f = jax.value_and_grad(_loss_fin)(jnp.float32(0.0))
    assert float(val_f) == 0.0
    assert float(grad_f) == pytest.approx(float(y_fin * jnp.sum(t_mask)), rel=1e-6)


# --- PCL STDP ---


def test_pcl_stdp_dt_zero_uses_jumps_and_is_finite() -> None:
    desc, rule_fn = get_hdp_rule(hdp_rules_pcl.NAME)
    rp = hdp_rules_pcl.rule_params(
        tau=np.array([7.0, 7.0]),
        w_max=np.array([5.0, 5.0]),
        eta=np.array([0.1, 0.1]),
        f=np.array([0.5, 0.5]),
        lam=np.array([3.0, 3.0]),
        norm=np.array([1.0, 1.0]),
        group=np.array([0, 0], dtype=np.int32),
        n_groups=1,
    )
    aux = jnp.array([[0.5, 0.1, 0.8], [0.2, 0.3, 0.8]], dtype=jnp.float32)
    ctx = _make_ctx(
        aux=aux,
        n_neurons=3,
        n_edges=2,
        dt=0.0,
        spikes=jnp.array([1.0, 0.0, 1.0], dtype=jnp.float32),
        w=jnp.array([1.0, 2.0], dtype=jnp.float32),
        pre=jnp.array([0, 1], dtype=jnp.int32),
        post=jnp.array([2, 2], dtype=jnp.int32),
        rule_params=rp,
    )
    upd = rule_fn(ctx)
    assert upd.d_aux is None
    assert upd.d_theta is None
    assert upd.j_aux is not None and upd.j_theta is not None
    assert bool(jnp.all(jnp.isfinite(upd.j_aux)))
    assert bool(jnp.all(jnp.isfinite(upd.j_theta["edge_weight"])))

    _, w_next, aux_next, _ = apply_registered_rule_update(
        descriptor=desc,
        rule_step=rule_fn,
        H=ctx.H,
        aux=ctx.aux,
        bias=jnp.zeros((3,), dtype=jnp.float32),
        v=ctx.v,
        u=ctx.u,
        spikes=ctx.spikes,
        prev_spikes=ctx.prev_spikes,
        syn_state=ctx.syn_state,
        w=ctx.w,
        pre=ctx.pre,
        post=ctx.post,
        exc_mask=ctx.exc_mask,
        dt=ctx.dt,
        n_neurons=3,
        rule_params=rp,
        key=ctx.key,
        pre_sp=None,
        rule_name=hdp_rules_pcl.NAME,
    )
    assert bool(jnp.all(jnp.isfinite(w_next)))
    assert bool(jnp.all(jnp.isfinite(aux_next)))
    np.testing.assert_allclose(np.asarray(aux_next), [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], atol=1e-6)
    assert float(jnp.sum(w_next)) == pytest.approx(3.0, rel=1e-5)


def test_pcl_stdp_eta_zero_does_not_normalize() -> None:
    _, rule_fn = get_hdp_rule(hdp_rules_pcl.NAME)
    rp = hdp_rules_pcl.rule_params(
        tau=np.array([7.0, 7.0]),
        w_max=np.array([5.0, 5.0]),
        eta=np.array([0.0, 0.0]),
        f=np.array([0.5, 0.5]),
        lam=np.array([10.0, 10.0]),
        norm=np.array([1.0, 1.0]),
        group=np.array([0, 0], dtype=np.int32),
        n_groups=1,
    )
    w0 = jnp.array([3.0, 1.0], dtype=jnp.float32)
    ctx = _make_ctx(
        aux=jnp.zeros((2, 3), dtype=jnp.float32),
        n_neurons=3,
        n_edges=2,
        dt=0.5,
        spikes=jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
        w=w0,
        pre=jnp.array([0, 1], dtype=jnp.int32),
        post=jnp.array([2, 2], dtype=jnp.int32),
        rule_params=rp,
    )
    upd = rule_fn(ctx)
    assert upd.j_theta is not None
    np.testing.assert_allclose(np.asarray(w0 + upd.j_theta["edge_weight"]), [3.0, 1.0], atol=0.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"tau": [0.0, 7.0]},
        {"tau": [-1.0, 7.0]},
        {"tau": [np.inf, 7.0]},
        {"tau": [1e40, 7.0]},
        {"n_groups": -1},
        {"n_groups": True},
        {"group": [0, 1], "n_groups": 1},
        {"group": [-1, 0], "n_groups": 2},
        {"group": [True, False], "n_groups": 2},
        {"eta": [0.1]},
    ],
)
def test_pcl_stdp_rule_params_validation(bad: dict) -> None:
    base = {
        "tau": [7.0, 7.0],
        "w_max": [5.0, 5.0],
        "eta": [0.1, 0.1],
        "f": [0.5, 0.5],
        "lam": [3.0, 3.0],
        "norm": [1.0, 1.0],
        "group": [0, 0],
        "n_groups": 1,
    }
    base.update(bad)
    with pytest.raises(ValueError):
        hdp_rules_pcl.rule_params(**base)


def test_pcl_stdp_step_is_tracer_safe_under_jit() -> None:
    _, rule_fn = get_hdp_rule(hdp_rules_pcl.NAME)

    @jax.jit
    def _run(tau_val, group_arr):
        rp = {
            "tau": jnp.full((2,), tau_val, dtype=jnp.float32),
            "w_max": jnp.full((2,), 5.0, dtype=jnp.float32),
            "eta": jnp.full((2,), 0.1, dtype=jnp.float32),
            "f": jnp.full((2,), 0.5, dtype=jnp.float32),
            "lam": jnp.full((2,), 3.0, dtype=jnp.float32),
            "norm": jnp.full((2,), 1.0, dtype=jnp.float32),
            "group": group_arr,
            "n_groups": 1,
        }
        ctx = _make_ctx(
            aux=jnp.zeros((2, 3), dtype=jnp.float32),
            n_neurons=3,
            n_edges=2,
            dt=0.5,
            spikes=jnp.array([1.0, 0.0, 1.0], dtype=jnp.float32),
            w=jnp.array([1.0, 2.0], dtype=jnp.float32),
            pre=jnp.array([0, 1], dtype=jnp.int32),
            post=jnp.array([2, 2], dtype=jnp.int32),
            rule_params=rp,
        )
        upd = rule_fn(ctx)
        return upd.j_aux, upd.j_theta["edge_weight"]

    ja, jw = _run(jnp.float32(7.0), jnp.array([0, 0], dtype=jnp.int32))
    assert bool(jnp.all(jnp.isfinite(ja)))
    assert bool(jnp.all(jnp.isfinite(jw)))


# --- Ephaptic field ---


@pytest.mark.parametrize("field_name", ["alpha", "v_rest"])
def test_ephaptic_rejects_float32_overflow_scalars(field_name: str) -> None:
    if jax.config.read("jax_enable_x64"):
        pytest.skip("requires jax_enable_x64=False")
    kernel = {"src": np.array([0], np.int32), "dst": np.array([1], np.int32), "weight": np.array([1.0])}
    kwargs = {"alpha": 0.1, "v_rest": -65.0}
    kwargs[field_name] = 1e40
    with pytest.raises(ValueError):
        ephaptic_rule_params(kernel, **kwargs)

    # Also guard _step directly when ephaptic_rule_params is bypassed.
    _, rule_fn = get_hdp_rule(EPHAPTIC_RULE_NAME)
    rp = {
        "src": jnp.array([0], dtype=jnp.int32),
        "dst": jnp.array([1], dtype=jnp.int32),
        "weight": jnp.array([1.0], dtype=jnp.float32),
        "alpha": 0.1,
        "v_rest": -65.0,
        "n": 2,
    }
    rp[field_name] = 1e40
    ctx = _make_ctx(aux=jnp.zeros((2,), dtype=jnp.float32), n_neurons=2, n_edges=1, rule_params=rp)
    with pytest.raises(ValueError):
        rule_fn(ctx)


def test_ephaptic_field_alpha_zero_ad_safe_with_nonfinite_voltage() -> None:
    src = jnp.array([0], dtype=jnp.int32)
    dst = jnp.array([1], dtype=jnp.int32)
    weight = jnp.array([1.0], dtype=jnp.float32)

    def _loss_inf(alpha, v):
        phi = ephaptic_field(v, src=src, dst=dst, weight=weight, alpha=alpha, v_rest=jnp.float32(-65.0))
        return jnp.sum(phi)

    val, (ga, gv) = jax.value_and_grad(_loss_inf, argnums=(0, 1))(
        jnp.float32(0.0), jnp.array([jnp.inf, 0.0], dtype=jnp.float32)
    )
    assert float(val) == 0.0
    assert bool(jnp.isfinite(ga)) and float(ga) == 0.0
    assert bool(jnp.all(jnp.isfinite(gv))) and float(jnp.max(jnp.abs(gv))) == 0.0

    # Finite voltage still preserves exact dPhi/dalpha = M (v - v_rest).
    v_fin = jnp.array([-55.0, -65.0], dtype=jnp.float32)
    val_f, (ga_f, gv_f) = jax.value_and_grad(_loss_inf, argnums=(0, 1))(jnp.float32(0.0), v_fin)
    assert float(val_f) == 0.0
    assert float(ga_f) == pytest.approx(10.0, rel=1e-6)
    assert float(jnp.max(jnp.abs(gv_f))) == 0.0
