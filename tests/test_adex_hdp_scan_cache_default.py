"""Regression tests: repeated ``simulate_adex_hdp_registered`` calls reuse the compiled scan kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import hdp_rule as _hdp_rule_mod
from jaxfne.emitters_adex import make_adex_params, simulate_adex_hdp_registered
from jaxfne.hdp_rule import (
    HDPRuleDescriptor,
    HDPRuleUpdate,
    list_registered_hdp_rules,
    register_hdp_rule,
)
from jaxfne.hdp_rules_ephaptic import (
    EPHAPTIC_RULE_NAME,
    ephaptic_kernel,
    ephaptic_rule_params,
)
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME, istdp_plasticity_mask

_COMPILES = {"n": 0}


def _compile_listener(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1


jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _count_compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["V"])
    return out, _COMPILES["n"] - before


def _fixture(n: int = 16, n_steps: int = 100):
    labels = ("E",) * (n - 4) + ("PV",) * 4
    params = make_adex_params(labels)
    rng = np.random.default_rng(7)
    pre = rng.integers(0, n, size=48, dtype=np.int32)
    post = rng.integers(0, n, size=48, dtype=np.int32)
    edges = {
        "edge_pre": pre,
        "edge_post": post,
        "edge_weight_nS": rng.uniform(0.1, 0.5, size=48).astype(np.float32),
        "edge_receptor": np.zeros(48, dtype=np.int32),
        "edge_delay_steps": rng.integers(1, 5, size=48, dtype=np.int32),
    }
    return params, edges, pre, post, n, n_steps


def _mode_kwargs(mode: str):
    params, edges, pre, post, n, n_steps = _fixture()
    kw = dict(
        n_steps=n_steps,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 400.0, dtype=jnp.float32),
        record_v=True,
        hdp_rule="synthetic_presyn_gain",
        hdp_rule_params={"k_h": 0.1, "k_w": 0.05, "gamma": 0.01},
        **edges,
    )
    ext_common = dict(
        ext_targets=np.arange(0, 8, dtype=np.int32),
        ext_weight_nS=0.5,
        ext_receptor=0,
        ext_delay_steps=2,
        key=jax.random.PRNGKey(0),
    )
    if mode == "plain":
        pass
    elif mode == "no_record_w":
        kw["record_w_trace"] = False
    elif mode == "I_all":
        kw["I_ext_pA"] = jnp.full((n_steps, n), 400.0, dtype=jnp.float32)
    elif mode == "ext_scalar":
        kw.update(ext_common, ext_lambda=0.05)
    elif mode == "ext_1d":
        kw.update(ext_common, ext_lambda=np.full((n_steps,), 0.05, dtype=np.float32))
    elif mode == "ext_2d":
        kw.update(ext_common, ext_lambda=np.full((n_steps, 8), 0.05, dtype=np.float32))
    elif mode == "ext_window":
        kw.update(ext_common, ext_lambda=0.05, ext_t_start_steps=10, ext_t_stop_steps=80)
    elif mode == "istdp_mask":
        pmask = istdp_plasticity_mask(pre >= (n - 4), post < (n - 4))
        kw.update(
            hdp_rule=ISTDP_RULE_NAME,
            hdp_rule_params={"eta": 0.001, "tau_stdp_ms": 20.0, "rho0_hz": 5.0},
            plasticity_mask=pmask,
        )
    elif mode == "ephaptic":
        pos = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
        kern = ephaptic_kernel(pos, sigma=1.5, cutoff=3.0)
        kw.update(
            hdp_rule=EPHAPTIC_RULE_NAME,
            hdp_rule_params=ephaptic_rule_params(kern, alpha=0.2, v_rest=-65.0),
        )
    elif mode == "trace_stdp":
        kw.update(
            hdp_rule="trace_stdp",
            hdp_rule_params={"tau_plus": 17.0, "tau_minus": 34.0, "A_plus": 0.005, "A_minus": 0.00525},
        )
    elif mode == "no_edges":
        kw = {k: v for k, v in kw.items() if not k.startswith("edge_")}
    elif mode == "resume_state":
        kw.update(ext_common, ext_lambda=0.05)
        first = simulate_adex_hdp_registered(params, **{**kw, "return_state": True})
        kw["state"] = first["state"]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return params, kw


def _assert_outputs_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    is_cpu = jax.default_backend() == "cpu"
    array_keys = [
        k for k, v in a.items() if isinstance(v, (jax.Array, np.ndarray))
    ]
    for key in array_keys:
        arr_a, arr_b = np.asarray(a[key]), np.asarray(b[key])
        if arr_a.dtype == bool or is_cpu:
            np.testing.assert_array_equal(arr_a, arr_b, err_msg=f"mismatch on {key}")
        else:
            atol = 1e-10 if arr_a.dtype == np.float64 else 1e-3
            rtol = 1e-12 if arr_a.dtype == np.float64 else 1e-5
            np.testing.assert_allclose(arr_a, arr_b, rtol=rtol, atol=atol, err_msg=f"mismatch on {key}")


@pytest.mark.parametrize(
    "mode",
    [
        "plain",
        "no_record_w",
        "I_all",
        "ext_scalar",
        "ext_1d",
        "ext_2d",
        "ext_window",
        "istdp_mask",
        "ephaptic",
        "trace_stdp",
        "no_edges",
        "resume_state",
    ],
)
def test_simulate_adex_hdp_default_reuses_compiled_scan(mode):
    """Repeated calls with persistent compilation cache off incur 0 backend compiles on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, kw = _mode_kwargs(mode)
        out1, _ = _count_compiles(lambda: simulate_adex_hdp_registered(params, **kw))
        out2, c2 = _count_compiles(lambda: simulate_adex_hdp_registered(params, **kw))
        out3, c3 = _count_compiles(lambda: simulate_adex_hdp_registered(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal(out1, out2)
    _assert_outputs_equal(out1, out3)


def test_simulate_adex_hdp_changed_arrays_params_and_rules_never_hit_stale_cache():
    """Changing dynamic arrays, scalars, rule params, or rules never replays stale values."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, edges, _, _, n, n_steps = _fixture()
        base_kw = dict(
            n_steps=n_steps,
            dt_ms=0.1,
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(2.0,),
            decay="exp",
            I_ext_pA=jnp.full((n,), 700.0, dtype=jnp.float32),
            record_v=True,
            hdp_rule="synthetic_presyn_gain",
            hdp_rule_params={"k_h": 0.2, "k_w": 0.1, "gamma": 0.01},
            **edges,
        )
        out_a, _ = _count_compiles(lambda: simulate_adex_hdp_registered(params, **base_kw))
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so weights/rules act"

        # Different I_ext_pA -> 0 extra compiles, distinct output.
        out_i, c_i = _count_compiles(
            lambda: simulate_adex_hdp_registered(
                params, **{**base_kw, "I_ext_pA": jnp.full((n,), 500.0, dtype=jnp.float32)}
            )
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight_nS -> 0 extra compiles, distinct output.
        edges_w = {**edges, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(3.0)}
        out_w, c_w = _count_compiles(
            lambda: simulate_adex_hdp_registered(params, **{**base_kw, **edges_w})
        )
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

        # Different cell params -> 0 extra compiles, distinct output.
        params_b = make_adex_params(("E",) * (n - 4) + ("PV",) * 4, overrides={"E": {"C_pF": 150.0}})
        out_p, c_p = _count_compiles(
            lambda: simulate_adex_hdp_registered(params_b, **base_kw)
        )
        assert c_p == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

        # Different scalar ext_lambda -> 0 extra compiles, distinct output.
        ext_kw = dict(
            **base_kw,
            ext_targets=np.arange(0, 8, dtype=np.int32),
            ext_weight_nS=1.5,
            ext_receptor=0,
            ext_delay_steps=2,
            key=jax.random.PRNGKey(3),
        )
        out_e1, _ = _count_compiles(
            lambda: simulate_adex_hdp_registered(params, ext_lambda=0.05, **ext_kw)
        )
        out_e2, c_e2 = _count_compiles(
            lambda: simulate_adex_hdp_registered(params, ext_lambda=0.8, **ext_kw)
        )
        assert c_e2 == 0
        assert not np.array_equal(np.asarray(out_e1["V_mV"]), np.asarray(out_e2["V_mV"]))

        # Different dt_ms -> distinct output.
        out_dt = simulate_adex_hdp_registered(params, **{**base_kw, "dt_ms": 0.2})
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

        # Different rule params (k_h, k_w) -> distinct H_final and w_final_nS.
        out_rp = simulate_adex_hdp_registered(
            params,
            **{**base_kw, "hdp_rule_params": {"k_h": 0.9, "k_w": 0.4, "gamma": 0.01}},
        )
        assert not np.array_equal(np.asarray(out_a["H_final"]), np.asarray(out_rp["H_final"]))
        assert not np.array_equal(np.asarray(out_a["w_final_nS"]), np.asarray(out_rp["w_final_nS"]))

        # Switching to a different registered rule -> distinct output.
        out_rule = simulate_adex_hdp_registered(
            params,
            **{
                **base_kw,
                "hdp_rule": "trace_ltp",
                "hdp_rule_params": {"tau_plus": 17.0, "A_plus": 0.05},
            },
        )
        assert not np.array_equal(np.asarray(out_a["H_final"]), np.asarray(out_rule["H_final"]))

        # Ephaptic rule array params (weight) change -> 0 extra compiles, distinct output.
        pos = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
        kern1 = ephaptic_kernel(pos, sigma=1.5, cutoff=3.0)
        kern2 = {**kern1, "weight": kern1["weight"] * 4.0}
        eph_kw = {k: v for k, v in base_kw.items() if k not in ("hdp_rule", "hdp_rule_params")}
        out_ep1, _ = _count_compiles(
            lambda: simulate_adex_hdp_registered(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern1, alpha=0.5, v_rest=-65.0),
                **eph_kw,
            )
        )
        out_ep2, c_ep2 = _count_compiles(
            lambda: simulate_adex_hdp_registered(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern2, alpha=0.5, v_rest=-65.0),
                **eph_kw,
            )
        )
        assert c_ep2 == 0
        assert not np.array_equal(np.asarray(out_ep1["b_final"]), np.asarray(out_ep2["b_final"]))

        # Replacing a registered rule under the SAME name must not hit the old compiled kernel.
        rule_name = "_b20_test_replace_rule"
        desc_a = HDPRuleDescriptor(name=rule_name, h_coords=("H",), theta_targets=("edge_weight",))
        desc_b = HDPRuleDescriptor(name=rule_name, h_coords=("H",), theta_targets=("edge_weight",))

        def _step_a(ctx):
            return HDPRuleUpdate(dH=jnp.ones_like(ctx.H) * 0.1)

        def _step_b(ctx):
            return HDPRuleUpdate(dH=jnp.ones_like(ctx.H) * 0.5)

        saved = _hdp_rule_mod._REGISTRY.get(rule_name)
        try:
            _hdp_rule_mod._REGISTRY[rule_name] = (desc_a, _step_a)
            out_ra = simulate_adex_hdp_registered(
                params,
                **{k: v for k, v in base_kw.items() if k not in ("hdp_rule", "hdp_rule_params")},
                hdp_rule=rule_name,
            )
            _hdp_rule_mod._REGISTRY[rule_name] = (desc_b, _step_b)
            out_rb = simulate_adex_hdp_registered(
                params,
                **{k: v for k, v in base_kw.items() if k not in ("hdp_rule", "hdp_rule_params")},
                hdp_rule=rule_name,
            )
        finally:
            if saved is None:
                _hdp_rule_mod._REGISTRY.pop(rule_name, None)
            else:
                _hdp_rule_mod._REGISTRY[rule_name] = saved
        assert not np.array_equal(np.asarray(out_ra["H_final"]), np.asarray(out_rb["H_final"]))

        # Sanity: custom rule with traced scalar param in rule_params works cleanly.
        tr_name = "_b20_test_closure_scale_rule"
        if tr_name not in list_registered_hdp_rules():
            def _step_scale(ctx):
                s = jnp.asarray(ctx.rule_params["scale"], dtype=ctx.H.dtype)
                return HDPRuleUpdate(dH=jnp.ones_like(ctx.H) * s)

            register_hdp_rule(
                HDPRuleDescriptor(
                    name=tr_name,
                    h_coords=("H",),
                    theta_targets=("edge_weight",),
                    default_params={"scale": 0.1},
                ),
                _step_scale,
            )
        kw_no_rule = {k: v for k, v in base_kw.items() if k not in ("hdp_rule", "hdp_rule_params")}
        out_s1 = simulate_adex_hdp_registered(
            params, hdp_rule=tr_name, hdp_rule_params={"scale": jnp.float32(0.1)}, **kw_no_rule
        )
        out_s2, c_s2 = _count_compiles(
            lambda: simulate_adex_hdp_registered(
                params, hdp_rule=tr_name, hdp_rule_params={"scale": jnp.float32(0.4)}, **kw_no_rule
            )
        )
        assert c_s2 == 0
        assert not np.array_equal(np.asarray(out_s1["H_final"]), np.asarray(out_s2["H_final"]))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_simulate_adex_hdp_traced_call_does_not_leak_into_plain_call():
    """Running simulate_adex_hdp_registered under jax.grad leaves subsequent plain calls bit-identical."""
    params, edges, _, _, n, _ = _fixture(n=8, n_steps=25)
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        record_v=True,
        hdp_rule="synthetic_presyn_gain",
        hdp_rule_params={"k_h": 0.1, "k_w": 0.05, "gamma": 0.01},
        **edges,
    )
    i_ext = jnp.full((n,), 350.0, dtype=jnp.float32)
    ref = simulate_adex_hdp_registered(params, I_ext_pA=i_ext, **kw)

    grad_i = jax.grad(
        lambda x: jnp.mean(simulate_adex_hdp_registered(params, I_ext_pA=x, **kw)["V_mV"])
    )(i_ext)
    assert np.all(np.isfinite(np.asarray(grad_i)))

    # Also verify grad w.r.t. a traced scalar inside hdp_rule_params.
    kw_no_rp = {k: v for k, v in kw.items() if k != "hdp_rule_params"}
    grad_kw = jax.grad(
        lambda g: jnp.mean(
            simulate_adex_hdp_registered(
                params,
                I_ext_pA=i_ext,
                hdp_rule_params={"k_h": 0.1, "k_w": 0.05, "gamma": g},
                **kw_no_rp,
            )["H_final"]
        )
    )(jnp.float32(0.01))
    assert np.isfinite(float(grad_kw))

    after = simulate_adex_hdp_registered(params, I_ext_pA=i_ext, **kw)
    _assert_outputs_equal(ref, after)


@pytest.mark.x64
def test_simulate_adex_hdp_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    labels = ("E",) * 8
    n = len(labels)
    params64 = make_adex_params(labels)
    params32 = params64._replace(
        **{f: jnp.asarray(getattr(params64, f), jnp.float32) for f in params64._fields[:-1]}
    )
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 350.0, dtype=jnp.float32),
        record_v=True,
        hdp_rule="synthetic_presyn_gain",
        hdp_rule_params={"k_h": 0.1, "k_w": 0.05, "gamma": 0.01},
    )
    out64 = simulate_adex_hdp_registered(params64, **kw)
    out32 = simulate_adex_hdp_registered(params32, **kw)
    assert out64["V_mV"].dtype == jnp.float64
    assert out32["V_mV"].dtype == jnp.float32
    assert out64["H_final"].dtype == jnp.float64
    assert out32["H_final"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_mV"])))

    out64_b = simulate_adex_hdp_registered(params64, **kw)
    _assert_outputs_equal(out64, out64_b)
