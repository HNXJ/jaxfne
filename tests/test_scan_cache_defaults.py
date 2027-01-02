"""Tests of scan cache defaults, merged from 10 files; each part starts with its old file name."""
from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import hdp_rule as _hdp_rule_mod
from jaxfne._noise_blocks import chain_noise, noise_block_plan
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    _izhikevich_event_plan,
    simulate_dynamic_ei_coupling,
    simulate_edge_recurrent_izhikevich,
    simulate_edge_recurrent_izhikevich_hdp,
    simulate_edge_recurrent_izhikevich_homeostatic,
    simulate_eig_izhikevich,
    simulate_receptor_exponential_izhikevich,
)
from jaxfne.emitters_adex import make_adex_params, simulate_adex, simulate_adex_hdp_registered
from jaxfne.emitters_adex2comp import (
    make_adex2comp_matched_params,
    simulate_adex2comp,
    simulate_adex2comp_hdp_registered,
)
from jaxfne.emitters_hh import (
    HHMorphology,
    make_hh_params,
    reference_4comp_morphology,
    simulate_hh,
    simulate_hh_batch,
)
from jaxfne.emitters_lif import (
    lif_network_params_from_labels,
    make_lif_params,
    simulate_lif_edge,
)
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
from jaxfne.hdp_rules_pcl import rule_params as pcl_rule_params
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME, istdp_plasticity_mask
from jaxfne.pcl_topology import local_inhibition_blocks

# --- adex2comp_hdp_scan_cache_default ---
# Regression tests: repeated ``simulate_adex2comp_hdp_registered`` calls reuse the compiled scan kernel.
_COMPILES = {"n": 0}


def _compile_listener(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1
jax.monitoring.register_event_duration_secs_listener(_compile_listener)


def _count_compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["V_s"])
    return out, _COMPILES["n"] - before


def _fixture(n: int = 16, n_steps: int = 100):
    labels = ("E",) * (n - 4) + ("PV",) * 4
    base = make_adex_params(labels)
    params = make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=10.0)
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
        receptor_comp=(0,),
        decay="exp",
        I_ext_s_pA=jnp.full((n,), 400.0, dtype=jnp.float32),
        I_ext_d_pA=jnp.full((n,), 50.0, dtype=jnp.float32),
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
    elif mode == "no_record_v":
        kw["record_v"] = False
    elif mode == "no_record_w":
        kw["record_w_trace"] = False
    elif mode == "I_all":
        kw["I_ext_s_pA"] = jnp.full((n_steps, n), 400.0, dtype=jnp.float32)
        kw["I_ext_d_pA"] = jnp.full((n_steps, n), 50.0, dtype=jnp.float32)
    elif mode == "ext_scalar":
        kw.update(ext_common, ext_lambda=0.05)
    elif mode == "ext_scalar_dend":
        kw.update(ext_common, ext_lambda=0.05, ext_comp=1)
    elif mode == "ext_1d":
        kw.update(ext_common, ext_lambda=np.full((n_steps,), 0.05, dtype=np.float32))
    elif mode == "ext_2d":
        kw.update(ext_common, ext_lambda=np.full((n_steps, 8), 0.05, dtype=np.float32))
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
    elif mode == "edge_comp":
        kw.pop("receptor_comp")
        kw["edge_compartment"] = np.random.default_rng(11).integers(0, 2, size=48, dtype=np.int32)
    elif mode == "brian2":
        kw["step_order"] = "brian2"
    elif mode == "euler":
        kw["decay"] = "euler"
    elif mode == "unroll2":
        kw["unroll"] = 2
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return params, kw


def _assert_outputs_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    is_cpu = jax.default_backend() == "cpu"
    array_keys = [k for k, v in a.items() if isinstance(v, (jax.Array, np.ndarray))]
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
        "no_record_v",
        "no_record_w",
        "I_all",
        "ext_scalar",
        "ext_scalar_dend",
        "ext_1d",
        "ext_2d",
        "istdp_mask",
        "ephaptic",
        "trace_stdp",
        "no_edges",
        "edge_comp",
        "brian2",
        "euler",
        "unroll2",
    ],
)
def test_simulate_adex2comp_hdp_default_reuses_compiled_scan(mode):
    """Repeated calls with persistent compilation cache off incur 0 backend compiles on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, kw = _mode_kwargs(mode)
        out1, _ = _count_compiles(lambda: simulate_adex2comp_hdp_registered(params, **kw))
        out2, c2 = _count_compiles(lambda: simulate_adex2comp_hdp_registered(params, **kw))
        out3, c3 = _count_compiles(lambda: simulate_adex2comp_hdp_registered(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal(out1, out2)
    _assert_outputs_equal(out1, out3)


def test_simulate_adex2comp_hdp_changed_arrays_params_and_rules_never_hit_stale_cache():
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
            receptor_comp=(0,),
            decay="exp",
            I_ext_s_pA=jnp.full((n,), 700.0, dtype=jnp.float32),
            I_ext_d_pA=jnp.full((n,), 50.0, dtype=jnp.float32),
            record_v=True,
            hdp_rule="synthetic_presyn_gain",
            hdp_rule_params={"k_h": 0.2, "k_w": 0.1, "gamma": 0.01},
            **edges,
        )
        out_a, _ = _count_compiles(lambda: simulate_adex2comp_hdp_registered(params, **base_kw))
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so weights/rules act"

        # Different I_ext_s_pA -> 0 extra compiles, distinct output.
        out_is, c_is = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(
                params, **{**base_kw, "I_ext_s_pA": jnp.full((n,), 500.0, dtype=jnp.float32)}
            )
        )
        assert c_is == 0
        assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_is["V_s_mV"]))

        # Different I_ext_d_pA -> 0 extra compiles, distinct output.
        out_id, c_id = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(
                params, **{**base_kw, "I_ext_d_pA": jnp.full((n,), 250.0, dtype=jnp.float32)}
            )
        )
        assert c_id == 0
        assert not np.array_equal(np.asarray(out_a["V_d_mV"]), np.asarray(out_id["V_d_mV"]))

        # Different edge_weight_nS -> 0 extra compiles, distinct output.
        edges_w = {**edges, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(3.0)}
        out_w, c_w = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(params, **{**base_kw, **edges_w})
        )
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_w["V_s_mV"]))

        # Different cell params -> 0 extra compiles, distinct output.
        base_b = make_adex_params(("E",) * (n - 4) + ("PV",) * 4, overrides={"E": {"C_pF": 150.0}})
        params_b = make_adex2comp_matched_params(base_b, alpha_soma=0.5, g_c_nS=10.0)
        out_p, c_p = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(params_b, **base_kw)
        )
        assert c_p == 0
        assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_p["V_s_mV"]))

        # Different scalar ext_lambda and receptor_reversal_mV -> 0 extra compiles, distinct output.
        ext_kw = dict(
            **base_kw,
            ext_targets=np.arange(0, 8, dtype=np.int32),
            ext_weight_nS=1.5,
            ext_receptor=0,
            ext_delay_steps=2,
            key=jax.random.PRNGKey(3),
        )
        out_e1, _ = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(params, ext_lambda=0.05, **ext_kw)
        )
        out_e2, c_e2 = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(params, ext_lambda=0.8, **ext_kw)
        )
        assert c_e2 == 0
        assert not np.array_equal(np.asarray(out_e1["V_s_mV"]), np.asarray(out_e2["V_s_mV"]))

        ext_rev_kw = {**ext_kw, "receptor_reversal_mV": (-80.0,)}
        out_er, c_er = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(params, ext_lambda=0.8, **ext_rev_kw)
        )
        assert c_er == 0
        assert not np.array_equal(np.asarray(out_e2["V_s_mV"]), np.asarray(out_er["V_s_mV"]))

        # Different dt_ms -> distinct output.
        out_dt = simulate_adex2comp_hdp_registered(params, **{**base_kw, "dt_ms": 0.2})
        assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_dt["V_s_mV"]))

        # Different rule params (k_h, k_w) -> distinct H_final and w_final_nS.
        out_rp = simulate_adex2comp_hdp_registered(
            params,
            **{**base_kw, "hdp_rule_params": {"k_h": 0.9, "k_w": 0.4, "gamma": 0.01}},
        )
        assert not np.array_equal(np.asarray(out_a["H_final"]), np.asarray(out_rp["H_final"]))
        assert not np.array_equal(np.asarray(out_a["w_final_nS"]), np.asarray(out_rp["w_final_nS"]))

        # Switching to a different registered rule -> distinct output.
        out_rule = simulate_adex2comp_hdp_registered(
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
            lambda: simulate_adex2comp_hdp_registered(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern1, alpha=0.5, v_rest=-70.0),
                **eph_kw,
            )
        )
        out_ep2, c_ep2 = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern2, alpha=0.5, v_rest=-70.0),
                **eph_kw,
            )
        )
        assert c_ep2 == 0
        assert not np.array_equal(np.asarray(out_ep1["b_final"]), np.asarray(out_ep2["b_final"]))
        assert not np.array_equal(np.asarray(out_ep1["V_s_mV"]), np.asarray(out_ep2["V_s_mV"]))

        # Replacing a registered rule under the SAME name must not hit the old compiled kernel.
        rule_name = "_b24_test_replace_rule"
        desc_a = HDPRuleDescriptor(name=rule_name, h_coords=("H",), theta_targets=("edge_weight",))
        desc_b = HDPRuleDescriptor(name=rule_name, h_coords=("H",), theta_targets=("edge_weight",))

        def _step_a(ctx):
            return HDPRuleUpdate(dH=jnp.ones_like(ctx.H) * 0.1)

        def _step_b(ctx):
            return HDPRuleUpdate(dH=jnp.ones_like(ctx.H) * 0.5)

        saved = _hdp_rule_mod._REGISTRY.get(rule_name)
        try:
            _hdp_rule_mod._REGISTRY[rule_name] = (desc_a, _step_a)
            out_ra = simulate_adex2comp_hdp_registered(
                params,
                **{k: v for k, v in base_kw.items() if k not in ("hdp_rule", "hdp_rule_params")},
                hdp_rule=rule_name,
            )
            _hdp_rule_mod._REGISTRY[rule_name] = (desc_b, _step_b)
            out_rb = simulate_adex2comp_hdp_registered(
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

        # Custom rule with traced scalar param in rule_params works without extra compiles.
        tr_name = "_b24_test_closure_scale_rule"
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
        out_s1 = simulate_adex2comp_hdp_registered(
            params, hdp_rule=tr_name, hdp_rule_params={"scale": jnp.float32(0.1)}, **kw_no_rule
        )
        out_s2, c_s2 = _count_compiles(
            lambda: simulate_adex2comp_hdp_registered(
                params, hdp_rule=tr_name, hdp_rule_params={"scale": jnp.float32(0.4)}, **kw_no_rule
            )
        )
        assert c_s2 == 0
        assert not np.array_equal(np.asarray(out_s1["H_final"]), np.asarray(out_s2["H_final"]))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_simulate_adex2comp_hdp_ephaptic_eager_validators_preserved():
    """Hoisted jit must preserve eager ValueError validation for malformed ephaptic params."""
    params, edges, _, _, n, n_steps = _fixture(n=8, n_steps=10)
    pos = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
    kern = ephaptic_kernel(pos, sigma=1.5, cutoff=3.0)
    kw = dict(
        n_steps=n_steps,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        receptor_comp=(0,),
        decay="exp",
        hdp_rule=EPHAPTIC_RULE_NAME,
        **edges,
    )
    bad_w = {**kern, "weight": np.array([np.nan] * len(kern["weight"]), dtype=np.float64)}
    with pytest.raises(ValueError, match="finite|weight"):
        simulate_adex2comp_hdp_registered(
            params, hdp_rule_params=ephaptic_rule_params(bad_w, alpha=0.2, v_rest=-65.0), **kw
        )
    bad_src = {**kern, "src": np.array([n + 5] + list(kern["src"][1:]), dtype=np.int32)}
    with pytest.raises(ValueError, match="src|range"):
        simulate_adex2comp_hdp_registered(
            params, hdp_rule_params=ephaptic_rule_params(bad_src, alpha=0.2, v_rest=-65.0), **kw
        )


def test_simulate_adex2comp_hdp_traced_call_does_not_leak_into_plain_call():
    """Running simulate_adex2comp_hdp_registered under jax.grad leaves subsequent plain calls bit-identical."""
    params, edges, _, _, n, _ = _fixture(n=8, n_steps=25)
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        receptor_comp=(0,),
        decay="exp",
        record_v=True,
        hdp_rule="synthetic_presyn_gain",
        hdp_rule_params={"k_h": 0.1, "k_w": 0.05, "gamma": 0.01},
        **edges,
    )
    i_ext = jnp.full((n,), 350.0, dtype=jnp.float32)
    ref = simulate_adex2comp_hdp_registered(params, I_ext_s_pA=i_ext, **kw)

    grad_i = jax.grad(
        lambda x: jnp.mean(simulate_adex2comp_hdp_registered(params, I_ext_s_pA=x, **kw)["V_s_mV"])
    )(i_ext)
    assert np.all(np.isfinite(np.asarray(grad_i)))

    kw_no_rp = {k: v for k, v in kw.items() if k != "hdp_rule_params"}
    grad_kw = jax.grad(
        lambda g: jnp.mean(
            simulate_adex2comp_hdp_registered(
                params,
                I_ext_s_pA=i_ext,
                hdp_rule_params={"k_h": 0.1, "k_w": 0.05, "gamma": g},
                **kw_no_rp,
            )["H_final"]
        )
    )(jnp.float32(0.01))
    assert np.isfinite(float(grad_kw))

    after = simulate_adex2comp_hdp_registered(params, I_ext_s_pA=i_ext, **kw)
    _assert_outputs_equal(ref, after)


@pytest.mark.x64
def test_simulate_adex2comp_hdp_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    labels = ("E",) * 8
    n = len(labels)
    base64 = make_adex_params(labels)
    params64 = make_adex2comp_matched_params(base64, alpha_soma=0.5, g_c_nS=10.0)
    params32 = params64._replace(
        **{f: jnp.asarray(getattr(params64, f), jnp.float32) for f in params64._fields[:-2]}
    )
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        receptor_comp=(0,),
        decay="exp",
        I_ext_s_pA=jnp.full((n,), 350.0, dtype=jnp.float32),
        record_v=True,
        hdp_rule="synthetic_presyn_gain",
        hdp_rule_params={"k_h": 0.1, "k_w": 0.05, "gamma": 0.01},
    )
    out64 = simulate_adex2comp_hdp_registered(params64, **kw)
    out32 = simulate_adex2comp_hdp_registered(params32, **kw)
    assert out64["V_s_mV"].dtype == jnp.float64
    assert out32["V_s_mV"].dtype == jnp.float32
    assert out64["V_d_mV"].dtype == jnp.float64
    assert out32["V_d_mV"].dtype == jnp.float32
    assert out64["H_final"].dtype == jnp.float64
    assert out32["H_final"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_s_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_s_mV"])))

    out64_b = simulate_adex2comp_hdp_registered(params64, **kw)
    _assert_outputs_equal(out64, out64_b)


# --- adex2comp_scan_cache_default ---
# Regression tests: repeated ``simulate_adex2comp`` calls reuse the compiled scan kernel.


def _fixture_adex2comp_scan_cache_default():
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


def _count_compiles_adex2comp_scan_cache_default(fn):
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
        _, params, edges, n = _fixture_adex2comp_scan_cache_default()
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

        out1, _ = _count_compiles_adex2comp_scan_cache_default(lambda: simulate_adex2comp(params, **kw))
        out2, c2 = _count_compiles_adex2comp_scan_cache_default(lambda: simulate_adex2comp(params, **kw))
        out3, c3 = _count_compiles_adex2comp_scan_cache_default(lambda: simulate_adex2comp(params, **kw))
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
    base, params, edges, n = _fixture_adex2comp_scan_cache_default()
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
    out_i, c_i = _count_compiles_adex2comp_scan_cache_default(
        lambda: simulate_adex2comp(
            params, **{**base_kw, "I_ext_s_pA": jnp.full((n,), 500.0, dtype=jnp.float32)}
        )
    )
    assert c_i == 0
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_i["V_s_mV"]))

    # Different edge weights -> 0 extra compiles, distinct output.
    edges_w = {**edges, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(3.0)}
    out_w, c_w = _count_compiles_adex2comp_scan_cache_default(lambda: simulate_adex2comp(params, **{**base_kw, **edges_w}))
    assert c_w == 0
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_w["V_s_mV"]))

    # Different cell params -> 0 extra compiles, distinct output.
    params_b = make_adex2comp_matched_params(
        make_adex_params(("E",) * 12 + ("PV",) * 4, overrides={"E": {"C_pF": 150.0}}),
        alpha_soma=0.6,
        g_c_nS=10.0,
    )
    out_p, c_p = _count_compiles_adex2comp_scan_cache_default(lambda: simulate_adex2comp(params_b, **base_kw))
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
    out_e2, c_e2 = _count_compiles_adex2comp_scan_cache_default(lambda: simulate_adex2comp(params, ext_lambda=0.8, **ext_kw))
    assert c_e2 == 0
    assert not np.array_equal(np.asarray(out_e1["V_s_mV"]), np.asarray(out_e2["V_s_mV"]))

    ext_rev_kw = {**ext_kw, "receptor_reversal_mV": (-70.0,)}
    out_r, c_r = _count_compiles_adex2comp_scan_cache_default(lambda: simulate_adex2comp(params, ext_lambda=0.8, **ext_rev_kw))
    assert c_r == 0
    assert not np.array_equal(np.asarray(out_e2["V_s_mV"]), np.asarray(out_r["V_s_mV"]))

    # Different static dt_ms and decay -> distinct outputs.
    out_dt = simulate_adex2comp(params, **{**base_kw, "dt_ms": 0.2})
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_dt["V_s_mV"]))
    out_dec = simulate_adex2comp(params, **{**base_kw, "decay": "euler"})
    assert not np.array_equal(np.asarray(out_a["V_s_mV"]), np.asarray(out_dec["V_s_mV"]))


def test_simulate_adex2comp_traced_call_does_not_leak_into_plain_call():
    """Running simulate_adex2comp under jax.grad leaves subsequent plain calls bit-identical."""
    _, params, edges, n = _fixture_adex2comp_scan_cache_default()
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


# --- adex_hdp_scan_cache_default ---
# Regression tests: repeated ``simulate_adex_hdp_registered`` calls reuse the compiled scan kernel.


def _count_compiles_adex_hdp_scan_cache_default(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["V"])
    return out, _COMPILES["n"] - before


def _fixture_adex_hdp_scan_cache_default(n: int = 16, n_steps: int = 100):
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


def _mode_kwargs_adex_hdp_scan_cache_default(mode: str):
    params, edges, pre, post, n, n_steps = _fixture_adex_hdp_scan_cache_default()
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
        params, kw = _mode_kwargs_adex_hdp_scan_cache_default(mode)
        out1, _ = _count_compiles_adex_hdp_scan_cache_default(lambda: simulate_adex_hdp_registered(params, **kw))
        out2, c2 = _count_compiles_adex_hdp_scan_cache_default(lambda: simulate_adex_hdp_registered(params, **kw))
        out3, c3 = _count_compiles_adex_hdp_scan_cache_default(lambda: simulate_adex_hdp_registered(params, **kw))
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
        params, edges, _, _, n, n_steps = _fixture_adex_hdp_scan_cache_default()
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
        out_a, _ = _count_compiles_adex_hdp_scan_cache_default(lambda: simulate_adex_hdp_registered(params, **base_kw))
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so weights/rules act"

        # Different I_ext_pA -> 0 extra compiles, distinct output.
        out_i, c_i = _count_compiles_adex_hdp_scan_cache_default(
            lambda: simulate_adex_hdp_registered(
                params, **{**base_kw, "I_ext_pA": jnp.full((n,), 500.0, dtype=jnp.float32)}
            )
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight_nS -> 0 extra compiles, distinct output.
        edges_w = {**edges, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(3.0)}
        out_w, c_w = _count_compiles_adex_hdp_scan_cache_default(
            lambda: simulate_adex_hdp_registered(params, **{**base_kw, **edges_w})
        )
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

        # Different cell params -> 0 extra compiles, distinct output.
        params_b = make_adex_params(("E",) * (n - 4) + ("PV",) * 4, overrides={"E": {"C_pF": 150.0}})
        out_p, c_p = _count_compiles_adex_hdp_scan_cache_default(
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
        out_e1, _ = _count_compiles_adex_hdp_scan_cache_default(
            lambda: simulate_adex_hdp_registered(params, ext_lambda=0.05, **ext_kw)
        )
        out_e2, c_e2 = _count_compiles_adex_hdp_scan_cache_default(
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
        out_ep1, _ = _count_compiles_adex_hdp_scan_cache_default(
            lambda: simulate_adex_hdp_registered(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern1, alpha=0.5, v_rest=-65.0),
                **eph_kw,
            )
        )
        out_ep2, c_ep2 = _count_compiles_adex_hdp_scan_cache_default(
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
        out_s2, c_s2 = _count_compiles_adex_hdp_scan_cache_default(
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
    params, edges, _, _, n, _ = _fixture_adex_hdp_scan_cache_default(n=8, n_steps=25)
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


# --- adex_scan_cache_default ---
# Regression tests: repeated ``simulate_adex`` calls reuse the compiled scan kernel.


def _fixture_adex_scan_cache_default():
    labels = ("E",) * 12 + ("PV",) * 4
    n = len(labels)
    params = make_adex_params(labels)
    rng = np.random.default_rng(7)
    edges = {
        "edge_pre": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_post": rng.integers(0, n, size=48, dtype=np.int32),
        "edge_weight_nS": rng.uniform(0.1, 0.5, size=48).astype(np.float32),
        "edge_receptor": np.zeros(48, dtype=np.int32),
        "edge_delay_steps": rng.integers(1, 5, size=48, dtype=np.int32),
    }
    return params, edges, n


def _count_compiles_adex_scan_cache_default(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["V_mV"])
    return out, _COMPILES["n"] - before


@pytest.mark.parametrize("mode", ["plain", "ext", "event"])
def test_simulate_adex_default_reuses_compiled_scan(mode):
    """Repeated calls with default _scan_cache=None and persistent cache off do 0 backend compiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, edges, n = _fixture_adex_scan_cache_default()
        kw = dict(
            n_steps=60,
            dt_ms=0.1,
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(2.0,),
            decay="exp",
            I_ext_pA=jnp.full((n,), 400.0, dtype=jnp.float32),
            record_v=True,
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
        elif mode == "event":
            kw["edge_delivery"] = "event"

        out1, _ = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params, **kw))
        out2, c2 = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params, **kw))
        out3, c3 = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    np.testing.assert_array_equal(np.asarray(out1["V_mV"]), np.asarray(out2["V_mV"]))
    np.testing.assert_array_equal(np.asarray(out1["spikes"]), np.asarray(out2["spikes"]))
    np.testing.assert_array_equal(np.asarray(out1["V_mV"]), np.asarray(out3["V_mV"]))
    np.testing.assert_array_equal(np.asarray(out1["spikes"]), np.asarray(out3["spikes"]))


def test_simulate_adex_changed_arrays_and_configs_never_hit_stale_cache():
    """Changing dynamic arrays or static config returns exact distinct outputs (zero stale hits)."""
    params, edges, n = _fixture_adex_scan_cache_default()
    base_kw = dict(
        n_steps=100,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 700.0, dtype=jnp.float32),
        record_v=True,
        **edges,
    )
    out_a = simulate_adex(params, **base_kw)
    assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so edge weights act"

    # Same shape/dtype, different dynamic array value -> 0 extra compiles, distinct output.
    kw_i = {**base_kw, "I_ext_pA": jnp.full((n,), 500.0, dtype=jnp.float32)}
    out_i, c_i = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params, **kw_i))
    assert c_i == 0
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

    # Different edge weights -> 0 extra compiles, distinct output.
    edges_w = {**edges, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(3.0)}
    out_w, c_w = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params, **{**base_kw, **edges_w}))
    assert c_w == 0
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

    # Different cell params -> 0 extra compiles, distinct output.
    params_b = make_adex_params(("E",) * 12 + ("PV",) * 4, overrides={"E": {"C_pF": 150.0}})
    out_p, c_p = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params_b, **base_kw))
    assert c_p == 0
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

    # Different scalar ext_lambda -> 0 extra compiles on second scalar value, distinct output.
    ext_kw = dict(
        **base_kw,
        ext_targets=np.arange(0, 8, dtype=np.int32),
        ext_weight_nS=1.5,
        ext_receptor=0,
        ext_delay_steps=2,
        key=jax.random.PRNGKey(3),
    )
    out_e1 = simulate_adex(params, ext_lambda=0.05, **ext_kw)
    out_e2, c_e2 = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params, ext_lambda=0.8, **ext_kw))
    assert c_e2 == 0
    assert not np.array_equal(np.asarray(out_e1["V_mV"]), np.asarray(out_e2["V_mV"]))

    # Different static dt_ms -> distinct output.
    out_dt = simulate_adex(params, **{**base_kw, "dt_ms": 0.2})
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

    # Different static decay -> distinct output.
    out_dec = simulate_adex(params, **{**base_kw, "decay": "euler"})
    assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dec["V_mV"]))


def test_simulate_adex_explicit_scan_cache_still_works():
    """Passing an explicit _scan_cache dict works cleanly and never replays stale weights."""
    params, edges, n = _fixture_adex_scan_cache_default()
    cache: dict = {}
    kw_a = dict(
        n_steps=100,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 700.0, dtype=jnp.float32),
        record_v=True,
        _scan_cache=cache,
        **edges,
    )
    out1 = simulate_adex(params, **kw_a)
    assert bool(np.any(np.asarray(out1["spikes"]))), "fixture must spike so edge weights act"
    out2, c2 = _count_compiles_adex_scan_cache_default(lambda: simulate_adex(params, **kw_a))
    assert c2 == 0
    np.testing.assert_array_equal(np.asarray(out1["V_mV"]), np.asarray(out2["V_mV"]))

    # Even reusing the same dict with different weights must not replay stale weights.
    kw_b = {**kw_a, "edge_weight_nS": edges["edge_weight_nS"] * np.float32(4.0)}
    out_b = simulate_adex(params, **kw_b)
    out_b_fresh = simulate_adex(params, **{k: v for k, v in kw_b.items() if k != "_scan_cache"})
    np.testing.assert_array_equal(np.asarray(out_b["V_mV"]), np.asarray(out_b_fresh["V_mV"]))
    assert not np.array_equal(np.asarray(out1["V_mV"]), np.asarray(out_b["V_mV"]))


def test_simulate_adex_traced_call_does_not_leak_into_plain_call():
    """Running simulate_adex under jax.grad must leave subsequent plain calls bit-identical."""
    params, edges, n = _fixture_adex_scan_cache_default()
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        record_v=True,
        **edges,
    )
    i_ext = jnp.full((n,), 350.0, dtype=jnp.float32)
    ref = simulate_adex(params, I_ext_pA=i_ext, **kw)

    grad = jax.grad(lambda x: jnp.mean(simulate_adex(params, I_ext_pA=x, **kw)["V_mV"]))(i_ext)
    assert np.all(np.isfinite(np.asarray(grad)))

    after = simulate_adex(params, I_ext_pA=i_ext, **kw)
    np.testing.assert_array_equal(np.asarray(after["V_mV"]), np.asarray(ref["V_mV"]))
    np.testing.assert_array_equal(np.asarray(after["spikes"]), np.asarray(ref["spikes"]))


@pytest.mark.x64
def test_simulate_adex_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and values."""
    labels = ("E",) * 8
    n = len(labels)
    params64 = make_adex_params(labels)
    params32 = params64._replace(**{f: jnp.asarray(getattr(params64, f), jnp.float32) for f in params64._fields[:-1]})
    kw = dict(
        n_steps=25,
        dt_ms=0.1,
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        I_ext_pA=jnp.full((n,), 350.0, dtype=jnp.float32),
        record_v=True,
    )
    out64 = simulate_adex(params64, **kw)
    out32 = simulate_adex(params32, **kw)
    assert out64["V_mV"].dtype == jnp.float64
    assert out32["V_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_mV"])))


# --- final_two_emitters_scan_cache_default ---
# Regression tests: repeated calls to the final two scan emitters reuse compiled kernels.


def _count_compiles_final_two_emitters_scan_cache_default(fn):
    before = _COMPILES["n"]
    out = fn()
    leaves = jax.tree_util.tree_leaves(out)
    for leaf in leaves:
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
            break
    return out, _COMPILES["n"] - before


def _assert_tree_equal(a, b):
    ta, da = jax.tree_util.tree_flatten(a)
    tb, db = jax.tree_util.tree_flatten(b)
    assert da == db, f"pytree structure mismatch: {da} != {db}"
    for xa, xb in zip(ta, tb):
        if xa is None or xb is None:
            assert xa is None and xb is None
        elif isinstance(xa, str):
            assert xa == xb
        else:
            np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))


def _edge_fixture(
    n: int = 16,
    *,
    n_edges: int = 48,
    custom_vq: bool = False,
    all_receptors: bool = False,
    zero_delay_array: bool = False,
    dtype=jnp.float32,
):
    rng = np.random.default_rng(13)
    inh = np.arange(n) >= (n - 4)
    if n_edges > 0:
        pre = rng.integers(0, n, size=n_edges, dtype=np.int32)
        post = rng.integers(0, n, size=n_edges, dtype=np.int32)
        weight = (rng.uniform(0.5, 2.5, size=n_edges) * np.where(inh[pre], -1.0, 1.0)).astype(
            np.float32
        )
        if all_receptors:
            rec = (np.arange(n_edges, dtype=np.int32) % 4).astype(np.int32)
        else:
            rec = rng.integers(0, 2, size=n_edges, dtype=np.int32)
        tau = np.where(rec == 0, 2.0, 5.0).astype(np.float32)
        delay = np.zeros(n_edges, dtype=np.int32) if zero_delay_array else None
    else:
        pre = np.zeros((0,), dtype=np.int32)
        post = np.zeros((0,), dtype=np.int32)
        weight = np.zeros((0,), dtype=np.float32)
        rec = np.zeros((0,), dtype=np.int32)
        tau = np.zeros((0,), dtype=np.float32)
        delay = np.zeros((0,), dtype=np.int32) if zero_delay_array else None

    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=dtype),
        u0=jnp.full((n,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((n,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.full((n,), 6.0, dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.zeros((n, n), dtype=dtype),
        source_scale=jnp.ones((n,), dtype=dtype),
        labels=tuple("VIP" if (custom_vq and i) else ("PV" if i else "E") for i in inh),
        layer_labels=("L4",) * n,
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )
    edges = EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(weight, dtype),
        receptor_index=jnp.asarray(rec, jnp.int32),
        tau_ms=jnp.asarray(tau, dtype),
        delay_steps=jnp.asarray(delay, jnp.int32) if delay is not None else None,
    )
    return params, edges


def _two_neuron_params(*, custom_vq: bool = False, dtype=jnp.float32) -> IzhikevichParams:
    inh = np.array([False, True])
    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    return IzhikevichParams(
        v0=jnp.full((2,), -65.0, dtype=dtype),
        u0=jnp.full((2,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((2,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.asarray([12.0, 8.0], dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.zeros((2, 2), dtype=dtype),
        source_scale=jnp.ones((2,), dtype=dtype),
        labels=("E", "I"),
        layer_labels=("L4", "L4"),
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )


def _make_case(mode: str):
    n = 16
    n_steps = 60
    dt_ms = 0.5
    key = jax.random.PRNGKey(3)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    per_neuron_noise = jnp.linspace(0.1, 0.9, n, dtype=jnp.float32)

    if mode == "rec_plain":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "rec_schedule_mask_noise_scalar":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params,
            edges,
            n_steps,
            0.25,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_scale=0.3,
        )
    if mode == "rec_noise_per_neuron":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params,
            edges,
            n_steps,
            0.2,
            key,
            noise_scale=per_neuron_noise,
        )
    if mode == "rec_custom_vq":
        params, edges = _edge_fixture(n=n, custom_vq=True)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "rec_zero_edges":
        params, edges = _edge_fixture(n=n, n_edges=0)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "rec_zero_steps":
        params, edges = _edge_fixture(n=n)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, 0, dt_ms, key
        )
    if mode == "rec_all_receptors":
        params, edges = _edge_fixture(n=n, all_receptors=True, zero_delay_array=True)
        return lambda: simulate_receptor_exponential_izhikevich(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "dei_plain":
        params = _two_neuron_params()
        return lambda: simulate_dynamic_ei_coupling(params, 100, 0.1, key)
    if mode == "dei_custom_params":
        params = _two_neuron_params()
        return lambda: simulate_dynamic_ei_coupling(
            params,
            150,
            0.5,
            key,
            g_ei=10.0,
            g_ie=5.0,
            tau_syn_e_ms=2.5,
            tau_syn_i_ms=15.0,
        )
    if mode == "dei_custom_vq":
        params = _two_neuron_params(custom_vq=True)
        return lambda: simulate_dynamic_ei_coupling(params, 100, 0.1, key)
    if mode == "dei_zero_steps":
        params = _two_neuron_params()
        return lambda: simulate_dynamic_ei_coupling(params, 0, 0.1, key)
    raise ValueError(f"unknown mode: {mode}")
_ALL_MODES = [
    "rec_plain",
    "rec_schedule_mask_noise_scalar",
    "rec_noise_per_neuron",
    "rec_custom_vq",
    "rec_zero_edges",
    "rec_zero_steps",
    "rec_all_receptors",
    "dei_plain",
    "dei_custom_params",
    "dei_custom_vq",
    "dei_zero_steps",
]


@pytest.mark.parametrize("mode", _ALL_MODES)
def test_repeat_calls_do_not_recompile(mode):
    """Repeated identical calls with compilation cache disabled must have c2 == 0 and c3 == 0."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _make_case(mode)
        out1, _ = _count_compiles_final_two_emitters_scan_cache_default(fn)
        out2, c2 = _count_compiles_final_two_emitters_scan_cache_default(fn)
        out3, c3 = _count_compiles_final_two_emitters_scan_cache_default(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} time(s)"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} time(s)"
        _assert_tree_equal(out1, out2)
        _assert_tree_equal(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_runtime_changes_do_not_recompile_or_hit_stale_cache():
    """Changing runtime arrays, weights, cell params, dt_ms, or coupling/receptor params never hits stale cache or recompiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        n, n_steps = 16, 60
        key1 = jax.random.PRNGKey(5)
        key2 = jax.random.PRNGKey(6)
        params, edges = _edge_fixture(n=n, all_receptors=True)

        # Warm receptor_exponential kernel
        r0, _ = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_receptor_exponential_izhikevich(
                params, edges, n_steps, 0.5, key1
            )
        )
        # Repeat identical -> 0 compiles
        r0_rep, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_receptor_exponential_izhikevich(
                params, edges, n_steps, 0.5, key1
            )
        )
        assert c == 0
        _assert_tree_equal(r0, r0_rep)

        # Different cell params (drive, a, b, c, d, v0, u0, source_scale)
        p2 = replace(
            params,
            drive=params.drive + 2.0,
            a=params.a * 1.1,
            b=params.b * 0.9,
            c=params.c - 1.0,
            d=params.d + 0.5,
            v0=params.v0 + 0.5,
            u0=params.u0 - 0.5,
            source_scale=params.source_scale * 2.0,
        )
        r_p, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_receptor_exponential_izhikevich(p2, edges, n_steps, 0.5, key1)
        )
        assert c == 0 and not np.array_equal(np.asarray(r0[0]), np.asarray(r_p[0]))

        # Different weights and receptor indices
        e2 = replace(
            edges,
            weight=edges.weight * 1.5,
            receptor_index=(edges.receptor_index + 1) % 4,
            pre=jnp.roll(edges.pre, 1),
            post=jnp.roll(edges.post, 2),
        )
        r_e, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_receptor_exponential_izhikevich(params, e2, n_steps, 0.5, key1)
        )
        assert c == 0
        assert not np.array_equal(
            np.asarray(r0[3]["tau_per_edge"]), np.asarray(r_e[3]["tau_per_edge"])
        )

        # Different dt_ms
        r_dt, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_receptor_exponential_izhikevich(
                params, edges, n_steps, 0.25, key1
            )
        )
        assert c == 0 and not np.array_equal(np.asarray(r0[0]), np.asarray(r_dt[0]))

        # Different drive_schedule, silence_mask, scalar noise_scale, key
        sched = jnp.full((n_steps, n), 3.0, dtype=jnp.float32)
        mask = jnp.ones((n,), dtype=jnp.float32).at[1].set(0.0)
        r_opt, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_receptor_exponential_izhikevich(
                params,
                edges,
                n_steps,
                0.5,
                key2,
                drive_schedule=sched,
                silence_mask=mask,
                noise_scale=0.8,
            )
        )
        assert c == 0 and not np.array_equal(np.asarray(r0[0]), np.asarray(r_opt[0]))

        # Warm dynamic_ei_coupling kernel
        dp = _two_neuron_params()
        d0, _ = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.1, key1)
        )
        d0_rep, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.1, key1)
        )
        assert c == 0
        _assert_tree_equal(d0, d0_rep)

        # Different cell params
        dp2 = replace(
            dp,
            drive=dp.drive + 3.0,
            a=dp.a * 1.1,
            b=dp.b * 0.9,
            c=dp.c - 1.0,
            d=dp.d + 0.5,
            v0=dp.v0 + 0.5,
            u0=dp.u0 - 0.5,
            source_scale=dp.source_scale * 2.0,
        )
        d_p, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_dynamic_ei_coupling(dp2, 120, 0.1, key1)
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_p[0]))

        # Different dt_ms, g_ei, g_ie, tau_syn_e_ms, tau_syn_i_ms, key
        d_dt, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.25, key1)
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_dt[0]))

        d_g, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_dynamic_ei_coupling(
                dp, 120, 0.1, key1, g_ei=15.0, g_ie=8.0, tau_syn_e_ms=3.0, tau_syn_i_ms=20.0
            )
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_g[0]))

        d_k, c = _count_compiles_final_two_emitters_scan_cache_default(
            lambda: simulate_dynamic_ei_coupling(dp, 120, 0.1, key2)
        )
        assert c == 0 and not np.array_equal(np.asarray(d0[0]), np.asarray(d_k[0]))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_traced_grad_does_not_leak_into_plain_calls():
    """jax.grad through both emitters yields finite gradients and leaves plain calls bit-identical."""
    key = jax.random.PRNGKey(31)

    # receptor_exponential
    p, e = _edge_fixture(n=8, n_edges=24, all_receptors=True)
    ref_r = simulate_receptor_exponential_izhikevich(p, e, 25, 0.5, key, noise_scale=0.4)
    g_r = jax.grad(
        lambda d, w, ns, dt: jnp.mean(
            simulate_receptor_exponential_izhikevich(
                replace(p, drive=d), replace(e, weight=w), 25, dt, key, noise_scale=ns
            )[0]
        ),
        argnums=(0, 1, 2, 3),
    )(p.drive, e.weight, jnp.float32(0.4), jnp.float32(0.5))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_r)
    _assert_tree_equal(
        ref_r, simulate_receptor_exponential_izhikevich(p, e, 25, 0.5, key, noise_scale=0.4)
    )

    # dynamic_ei_coupling
    dp = _two_neuron_params()
    ref_d = simulate_dynamic_ei_coupling(dp, 40, 0.1, key, g_ei=5.0, g_ie=3.0)
    g_d = jax.grad(
        lambda d, gei, gie, taue, taui, dt: jnp.mean(
            simulate_dynamic_ei_coupling(
                replace(dp, drive=d),
                40,
                dt,
                key,
                g_ei=gei,
                g_ie=gie,
                tau_syn_e_ms=taue,
                tau_syn_i_ms=taui,
            )[0]
        ),
        argnums=(0, 1, 2, 3, 4, 5),
    )(
        dp.drive,
        jnp.float32(5.0),
        jnp.float32(3.0),
        jnp.float32(5.0),
        jnp.float32(10.0),
        jnp.float32(0.1),
    )
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_d)
    _assert_tree_equal(
        ref_d, simulate_dynamic_ei_coupling(dp, 40, 0.1, key, g_ei=5.0, g_ie=3.0)
    )


@pytest.mark.x64
def test_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves output dtypes and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    key = jax.random.PRNGKey(41)

    p64, e64 = _edge_fixture(n=8, dtype=jnp.float64)
    p32, e32 = _edge_fixture(n=8, dtype=jnp.float32)

    r64, _ = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_receptor_exponential_izhikevich(p64, e64, 25, 0.5, key, dtype="float64")
    )
    r32, _ = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_receptor_exponential_izhikevich(p32, e32, 25, 0.5, key, dtype="float32")
    )
    assert r64[0].dtype == jnp.float64 and r32[0].dtype == jnp.float32
    r64_rep, c64 = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_receptor_exponential_izhikevich(p64, e64, 25, 0.5, key, dtype="float64")
    )
    assert c64 == 0
    _assert_tree_equal(r64, r64_rep)
    r32_rep, c32 = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_receptor_exponential_izhikevich(p32, e32, 25, 0.5, key, dtype="float32")
    )
    assert c32 == 0
    _assert_tree_equal(r32, r32_rep)

    dp64 = _two_neuron_params(dtype=jnp.float64)
    dp32 = _two_neuron_params(dtype=jnp.float32)

    d64, _ = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_dynamic_ei_coupling(dp64, 40, 0.1, key, dtype="float64")
    )
    d32, _ = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_dynamic_ei_coupling(dp32, 40, 0.1, key, dtype="float32")
    )
    assert d64[0].dtype == jnp.float64 and d32[0].dtype == jnp.float32
    d64_rep, cd64 = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_dynamic_ei_coupling(dp64, 40, 0.1, key, dtype="float64")
    )
    assert cd64 == 0
    _assert_tree_equal(d64, d64_rep)
    d32_rep, cd32 = _count_compiles_final_two_emitters_scan_cache_default(
        lambda: simulate_dynamic_ei_coupling(dp32, 40, 0.1, key, dtype="float32")
    )
    assert cd32 == 0
    _assert_tree_equal(d32, d32_rep)


# --- hh_batch_scan_cache_default ---
# Regression tests: repeated ``simulate_hh_batch`` calls reuse the compiled batch kernel.


def _count_compiles_hh_batch_scan_cache_default(fn):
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


def _mode_kwargs_hh_batch_scan_cache_default(mode: str):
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


def _assert_outputs_equal_hh_batch_scan_cache_default(a: dict, b: dict) -> None:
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
        params, kw = _mode_kwargs_hh_batch_scan_cache_default(mode)
        out1, _ = _count_compiles_hh_batch_scan_cache_default(lambda: simulate_hh_batch(params, **kw))
        out2, c2 = _count_compiles_hh_batch_scan_cache_default(lambda: simulate_hh_batch(params, **kw))
        out3, c3 = _count_compiles_hh_batch_scan_cache_default(lambda: simulate_hh_batch(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal_hh_batch_scan_cache_default(out1, out2)
    _assert_outputs_equal_hh_batch_scan_cache_default(out1, out3)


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
        out_a, _ = _count_compiles_hh_batch_scan_cache_default(
            lambda: simulate_hh_batch(params, batch={"I_ext": i_ext_b, "edge_weight": w_b}, **base_kw)
        )
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike"

        # Different I_ext -> 0 extra compiles, distinct output.
        out_i, c_i = _count_compiles_hh_batch_scan_cache_default(
            lambda: simulate_hh_batch(
                params, batch={"I_ext": i_ext_b + np.float32(5.0), "edge_weight": w_b}, **base_kw
            )
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight -> 0 extra compiles, distinct output.
        out_w, c_w = _count_compiles_hh_batch_scan_cache_default(
            lambda: simulate_hh_batch(
                params, batch={"I_ext": i_ext_b, "edge_weight": w_b * np.float32(5.0)}, **base_kw
            )
        )
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

        # Different params -> 0 extra compiles, distinct output.
        params_b = make_hh_params(("E",) * (n - 4) + ("Ig",) * 4, overrides={"E": {"Cm_uF_cm2": 1.5}})
        out_p, c_p = _count_compiles_hh_batch_scan_cache_default(
            lambda: simulate_hh_batch(params_b, batch={"I_ext": i_ext_b, "edge_weight": w_b}, **base_kw)
        )
        assert c_p == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

        # Different receptor_e_rev -> 0 extra compiles, distinct output.
        out_r, c_r = _count_compiles_hh_batch_scan_cache_default(
            lambda: simulate_hh_batch(
                params,
                batch={"I_ext": i_ext_b, "edge_weight": w_b},
                **{**base_kw, "receptor_e_rev": (-80.0,)},
            )
        )
        assert c_r == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_r["V_mV"]))

        # Different dt_ms -> distinct output.
        out_dt, _ = _count_compiles_hh_batch_scan_cache_default(
            lambda: simulate_hh_batch(
                params,
                batch={"I_ext": i_ext_b, "edge_weight": w_b},
                **{**base_kw, "dt_ms": 0.2},
            )
        )
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

        # Different batch size B=2 -> distinct shape and matching rows.
        out_b2, _ = _count_compiles_hh_batch_scan_cache_default(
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
        out_nz, _ = _count_compiles_hh_batch_scan_cache_default(
            lambda: simulate_hh_batch(
                params, batch={"noise_gain": gains_z}, I_ext=i_ext_b[0], edge_weight=w, **noise_kw
            )
        )
        assert not np.array_equal(np.asarray(out_nz["ou"][0]), np.asarray(out_nz["ou"][1]))
        assert np.all(np.asarray(out_nz["ou"][0]) == 0.0)

        # Different morphology (4-comp vs 6-comp) -> distinct shape and output.
        _, mkw4 = _mode_kwargs_hh_batch_scan_cache_default("multi_dense")
        _, mkw6 = _mode_kwargs_hh_batch_scan_cache_default("multi_hines_levels")
        out_m4, _ = _count_compiles_hh_batch_scan_cache_default(lambda: simulate_hh_batch(params, **mkw4))
        out_m6, _ = _count_compiles_hh_batch_scan_cache_default(lambda: simulate_hh_batch(params, **mkw6))
        assert out_m4["V_mV"].shape == (b, n_steps, n, 4)
        assert out_m6["V_mV"].shape == (b, n_steps, n, 6)

        # Same morphology shape, different geometry (radius_um) -> 0 extra compiles, distinct output.
        morph_alt = HHMorphology(
            parents=(-1, 0, 1, 2),
            length_um=(10.0, 10.0, 10.0, 10.0),
            radius_um=(2.0, 1.0, 1.0, 1.0),
            ra_ohmcm=5000.0,
        )
        out_m4_alt, c_m4_alt = _count_compiles_hh_batch_scan_cache_default(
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
    _assert_outputs_equal_hh_batch_scan_cache_default(ref_batch, after_batch)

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
    _assert_outputs_equal_hh_batch_scan_cache_default(ref_batch, after_serial)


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
    _assert_outputs_equal_hh_batch_scan_cache_default(out64, out64_b)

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


# --- hh_scan_cache_default ---
# Regression tests: repeated ``simulate_hh`` calls reuse the compiled scan kernel.


def _count_compiles_hh_scan_cache_default(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["v"])
    return out, _COMPILES["n"] - before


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


def _mode_kwargs_hh_scan_cache_default(mode: str):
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


def _assert_outputs_equal_hh_scan_cache_default(a: dict, b: dict) -> None:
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
        params, kw = _mode_kwargs_hh_scan_cache_default(mode)
        out1, _ = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **kw))
        out2, c2 = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **kw))
        out3, c3 = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal_hh_scan_cache_default(out1, out2)
    _assert_outputs_equal_hh_scan_cache_default(out1, out3)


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
        out_a, _ = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **base_kw))
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so edge weights act"

        # Different I_ext -> 0 extra compiles, distinct output.
        i_ext_15 = jnp.full((n_steps, n), 15.0, dtype=jnp.float32)
        jax.block_until_ready(i_ext_15)
        out_i, c_i = _count_compiles_hh_scan_cache_default(
            lambda: simulate_hh(params, **{**base_kw, "I_ext": i_ext_15})
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight -> 0 extra compiles, distinct output.
        edges_w = {**edges, "edge_weight": edges["edge_weight"] * np.float32(5.0)}
        out_w, c_w = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **{**base_kw, **edges_w}))
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

        # Different cell params -> 0 extra compiles, distinct output.
        params_b = make_hh_params(("E",) * (n - 4) + ("Ig",) * 4, overrides={"E": {"Cm_uF_cm2": 1.5}})
        out_p, c_p = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params_b, **base_kw))
        assert c_p == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

        # Different receptor_e_rev -> 0 extra compiles, distinct output.
        out_r, c_r = _count_compiles_hh_scan_cache_default(
            lambda: simulate_hh(params, **{**base_kw, "receptor_e_rev": (-80.0,)})
        )
        assert c_r == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_r["V_mV"]))

        # Different noise_gain -> 0 extra compiles, distinct output.
        out_g, c_g = _count_compiles_hh_scan_cache_default(
            lambda: simulate_hh(params, **{**base_kw, "noise_gain": 2.5})
        )
        assert c_g == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_g["V_mV"]))

        # Different receptor_s0 -> 0 extra compiles, distinct output.
        out_s, c_s = _count_compiles_hh_scan_cache_default(
            lambda: simulate_hh(params, **{**base_kw, "receptor_s0": 0.4})
        )
        assert c_s == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_s["V_mV"]))

        # Different dt_ms -> distinct output (0 extra compiles if dt_ms is traced, else recompiled).
        out_dt, _ = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **{**base_kw, "dt_ms": 0.2}))
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

        # Multi-comp dynamic array change (edge_weight_uS) -> 0 extra compiles, distinct output.
        _, mkw = _mode_kwargs_hh_scan_cache_default("multi_dense")
        out_m1, _ = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **mkw))
        mkw2 = {**mkw, "edge_weight_uS": mkw["edge_weight_uS"] * np.float32(5.0)}
        out_m2, c_m2 = _count_compiles_hh_scan_cache_default(lambda: simulate_hh(params, **mkw2))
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
    _assert_outputs_equal_hh_scan_cache_default(ref, after)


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
    _assert_outputs_equal_hh_scan_cache_default(out64, out64_b)

    # Also check multi-compartment x64 vs float32 separation.
    morph = reference_4comp_morphology()
    mkw = dict(n_steps=n_steps, dt_ms=0.025, morphology=morph, I_ext=jnp.asarray(i_ext), record_v=True, **rec, **edges)
    mout64 = simulate_hh(params64, **mkw)
    mout32 = simulate_hh(params32, **mkw)
    assert mout64["V_mV"].dtype == jnp.float64
    assert mout32["V_mV"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(mout64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(mout32["V_mV"])))


# --- izh_hom_hdp_scan_cache_default ---
# Regression tests: repeated Izhikevich homeostatic and HDP scan emitter calls reuse compiled kernels.


def _count_compiles_izh_hom_hdp_scan_cache_default(fn):
    before = _COMPILES["n"]
    out = fn()
    leaves = jax.tree_util.tree_leaves(out)
    for leaf in leaves:
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
            break
    return out, _COMPILES["n"] - before


def _edge_fixture_izh_hom_hdp_scan_cache_default(
    n: int = 16,
    *,
    n_edges: int = 48,
    max_delay: int = 0,
    custom_vq: bool = False,
    dtype=jnp.float32,
):
    rng = np.random.default_rng(7)
    inh = np.arange(n) >= (n - 4)
    if n_edges > 0:
        pre = rng.integers(0, n, size=n_edges, dtype=np.int32)
        post = rng.integers(0, n, size=n_edges, dtype=np.int32)
        weight = (rng.uniform(0.5, 2.5, size=n_edges) * np.where(inh[pre], -1.0, 1.0)).astype(
            np.float32
        )
        rec = rng.integers(0, 2, size=n_edges, dtype=np.int32)
        tau = np.where(rec == 0, 2.0, 5.0).astype(np.float32)
        if max_delay > 0:
            delay = rng.integers(0, max_delay + 1, size=n_edges, dtype=np.int32)
            delay[0] = max_delay
        else:
            delay = np.zeros(n_edges, dtype=np.int32)
    else:
        pre = np.zeros((0,), dtype=np.int32)
        post = np.zeros((0,), dtype=np.int32)
        weight = np.zeros((0,), dtype=np.float32)
        rec = np.zeros((0,), dtype=np.int32)
        tau = np.zeros((0,), dtype=np.float32)
        delay = np.zeros((0,), dtype=np.int32)

    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=dtype),
        u0=jnp.full((n,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((n,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.full((n,), 6.0, dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.zeros((n, n), dtype=dtype),
        source_scale=jnp.ones((n,), dtype=dtype),
        labels=tuple("VIP" if (custom_vq and i) else ("PV" if i else "E") for i in inh),
        layer_labels=("L4",) * n,
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )
    edges = EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(weight, dtype),
        receptor_index=jnp.asarray(rec, jnp.int32),
        tau_ms=jnp.asarray(tau, dtype),
        delay_steps=jnp.asarray(delay, jnp.int32) if max_delay > 0 else None,
    )
    return params, edges


def _pop_kwargs(params: IzhikevichParams, edges: EdgeList, dtype=jnp.float32) -> dict:
    e_mask = jnp.asarray([lbl.startswith("E") for lbl in params.labels], dtype=dtype)
    m_ei = (e_mask[edges.pre] > 0.5) & (e_mask[edges.post] < 0.5)
    return dict(
        h_state_locality="population",
        h_state_dim=2,
        controller_B=jnp.asarray([[0.5, 0.1], [-0.1, 0.4]], dtype=dtype),
        controller_lambda=0.45,
        controller_tau_H_s=0.2,
        controller_tau_theta_s=2.0,
        controller_rate_setpoint_E_hz=5.0,
        controller_rate_setpoint_I_hz=15.0,
        controller_theta_S_init=(1.1, 0.9),
        m_ei_edge_mask=m_ei.astype(dtype),
        e_neuron_mask=e_mask,
    )


def _hom_case(mode: str):
    n = 16
    n_steps = 60
    dt_ms = 0.5
    key = jax.random.PRNGKey(3)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    noise_arr = jax.random.normal(jax.random.PRNGKey(9), (n_steps, n), dtype=jnp.float32)

    if mode == "hom_plain":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "hom_schedule_mask_init_noise":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "r_final": jnp.full((n,), 0.08, dtype=jnp.float32),
        }
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            r_star=0.06,
            k_gain=1.2,
        )
    if mode == "hom_noise_chain":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(11), chain_steps, n, jnp.float32)
        assert noise_block_plan(chain_steps) is not None or chain_steps >= 64
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain
        )
    if mode == "hom_custom_vq":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, custom_vq=True)
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params, edges, n_steps, dt_ms, key
        )
    if mode == "hom_plastic_record_w":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            eta=0.02,
            tau_x_ms=80.0,
            w_min=-8.0,
            w_max=8.0,
            record_weight_trace=True,
        )
    if mode == "hom_plastic_no_w_trace":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "r_trace": jnp.full((n,), 0.04, dtype=jnp.float32),
            "w": edges.weight,
            "x": jnp.full((n,), 0.1, dtype=jnp.float32),
        }
        return lambda: simulate_edge_recurrent_izhikevich_homeostatic(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            eta=0.02,
            tau_x_ms=80.0,
            record_weight_trace=False,
        )
    raise ValueError(f"Unknown hom mode: {mode}")


def _hdp_case(mode: str):
    n = 16
    n_steps = 64
    dt_ms = 0.5
    key = jax.random.PRNGKey(5)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    noise_arr = jax.random.normal(jax.random.PRNGKey(17), (n_steps, n), dtype=jnp.float32)

    if mode == "hdp_node_plain":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            beta=0.02,
            gamma=0.05,
            delta=0.001,
            K_HDP=0.5,
        )
    if mode == "hdp_node_no_plastic":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            K_HDP=0.0,
            K_w_ctrl=0.0,
            record_weight_trace=False,
        )
    if mode == "hdp_node_signed_quadratic":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            alpha=0.01,
            beta=0.02,
            gamma=0.05,
            delta=0.001,
            C_spike=0.05,
            K_HDP=0.5,
            K_ctrl=0.1,
            K_w_ctrl=0.05,
            rho_passive=0.01,
            barrier_c=0.01,
            barrier_d=0.1,
            H_boost_gain=0.2,
            hdp_rule="signed_quadratic",
            record_dH_components=True,
            record_edge_current=True,
        )
    if mode == "hdp_node_hebbian_product":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        pmask = (jnp.arange(edges.n_edges) % 2 == 0).astype(jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            gamma=0.05,
            K_HDP=0.2,
            hdp_rule="hebbian_product",
            plasticity_mask=pmask,
        )
    if mode == "hdp_node_custom_vq":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, custom_vq=True)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, n_steps, dt_ms, key, alpha=0.01, K_HDP=0.5
        )
    if mode == "hdp_node_vector_h":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        readout = jnp.asarray([0.7, 0.3], dtype=jnp.float32)
        coupling = jnp.asarray([[-0.05, 0.02], [0.01, -0.04]], dtype=jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            h_state_dim=2,
            h_state_readout=readout,
            h_state_coupling=coupling,
            H_min=jnp.asarray([0.1, 0.2], dtype=jnp.float32),
            H_max=jnp.asarray([10.0, 8.0], dtype=jnp.float32),
            C_spike=jnp.asarray([0.02, 0.01], dtype=jnp.float32),
            rho_passive=jnp.asarray([0.01, 0.02], dtype=jnp.float32),
            barrier_c=jnp.asarray([0.01, 0.02], dtype=jnp.float32),
            barrier_d=jnp.asarray([0.05, 0.04], dtype=jnp.float32),
            alpha=0.01,
            gamma=0.05,
            K_HDP=0.5,
            record_dH_components=True,
        )
    if mode == "hdp_node_strided_subset":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        h_idx = jnp.asarray([0, 3, 7, 12], dtype=jnp.int32)
        w_idx = jnp.asarray([1, 5, 10, 20, 30], dtype=jnp.int32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            alpha=0.01,
            K_HDP=0.5,
            record_stride=4,
            record_h_subset=h_idx,
            record_w_subset=w_idx,
        )
    if mode == "hdp_node_strided_unaligned":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, n_steps, dt_ms, key, alpha=0.01, K_HDP=0.5, record_stride=3
        )
    if mode == "hdp_node_noise_chain":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(19), chain_steps, n, jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain, alpha=0.01, K_HDP=0.5
        )
    if mode == "hdp_node_delayed":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, max_delay=3)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "H_final": jnp.ones((n,), dtype=jnp.float32),
            "w_final": edges.weight,
            "delay_state": jnp.zeros((4, n), dtype=jnp.float32),
            "continuation_step_offset": jnp.int32(5),
        }
        step_idx = jnp.arange(5, 5 + n_steps, dtype=jnp.int32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            step_indices=step_idx,
            alpha=0.01,
            gamma=0.05,
            K_HDP=0.5,
            record_dH_components=True,
            record_edge_current=True,
        )
    if mode == "hdp_node_delayed_noise_chain":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, max_delay=3)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(23), chain_steps, n, jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain, alpha=0.01, K_HDP=0.5
        )
    if mode == "hdp_boundary_plain":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            enable_boundary_stabilization=True,
            K_HDP=0.5,
            K_w_ctrl=0.05,
            record_boundary_components=True,
            record_edge_current=True,
        )
    if mode == "hdp_boundary_delayed_no_w":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, max_delay=3)
        pmask = (jnp.arange(edges.n_edges) % 2 == 0).astype(jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            enable_boundary_stabilization=True,
            hdp_rule="signed_quadratic",
            plasticity_mask=pmask,
            K_HDP=0.5,
            record_weight_trace=False,
        )
    if mode == "hdp_population_plain":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        pk = _pop_kwargs(params, edges)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params, edges, n_steps, dt_ms, key, record_weight_trace=True, **pk
        )
    if mode == "hdp_population_delayed_no_w":
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, max_delay=3)
        pk = _pop_kwargs(params, edges)
        return lambda: simulate_edge_recurrent_izhikevich_hdp(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            record_weight_trace=False,
            record_stride=4,
            **pk,
        )
    raise ValueError(f"Unknown hdp mode: {mode}")
HOM_MODES = [
    "hom_plain",
    "hom_schedule_mask_init_noise",
    "hom_noise_chain",
    "hom_custom_vq",
    "hom_plastic_record_w",
    "hom_plastic_no_w_trace",
]
HDP_MODES = [
    "hdp_node_plain",
    "hdp_node_no_plastic",
    "hdp_node_signed_quadratic",
    "hdp_node_hebbian_product",
    "hdp_node_custom_vq",
    "hdp_node_vector_h",
    "hdp_node_strided_subset",
    "hdp_node_strided_unaligned",
    "hdp_node_noise_chain",
    "hdp_node_delayed",
    "hdp_node_delayed_noise_chain",
    "hdp_boundary_plain",
    "hdp_boundary_delayed_no_w",
    "hdp_population_plain",
    "hdp_population_delayed_no_w",
]


@pytest.mark.parametrize("mode", HOM_MODES)
def test_homeostatic_reuses_compiled_scan(mode: str):
    """Repeated simulate_edge_recurrent_izhikevich_homeostatic calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _hom_case(mode)
        out1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(fn)
        out2, c2 = _count_compiles_izh_hom_hdp_scan_cache_default(fn)
        out3, c3 = _count_compiles_izh_hom_hdp_scan_cache_default(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} times"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} times"
        _assert_tree_equal(out1, out2)
        _assert_tree_equal(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


@pytest.mark.parametrize("mode", HDP_MODES)
def test_hdp_reuses_compiled_scan(mode: str):
    """Repeated simulate_edge_recurrent_izhikevich_hdp calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _hdp_case(mode)
        out1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(fn)
        out2, c2 = _count_compiles_izh_hom_hdp_scan_cache_default(fn)
        out3, c3 = _count_compiles_izh_hom_hdp_scan_cache_default(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} times"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} times"
        _assert_tree_equal(out1, out2)
        _assert_tree_equal(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_dynamic_inputs_never_hit_stale_cache_or_recompile():
    """Changing runtime arrays, weights, cell params, dt_ms, and rates yields distinct outputs with 0 extra compiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        n, n_steps = 16, 40
        key = jax.random.PRNGKey(21)
        params, edges = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)
        # Pre-warm eager scalar ops used by _noise_coef / dt division outside jit.
        jax.block_until_ready(jnp.float32(1.0) * jnp.float32(1.0))

        # Homeostatic non-plastic
        edges_w3 = replace(edges, weight=edges.weight * 3.0)
        h1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(params, edges, n_steps, 0.5, key)
        )
        h2, ch_w = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges_w3, n_steps, 0.5, key
            )
        )
        assert ch_w == 0 and not np.array_equal(np.asarray(h1[0]), np.asarray(h2[0]))

        h3, ch_k = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.5, key, k_gain=3.0
            )
        )
        assert ch_k == 0 and not np.array_equal(np.asarray(h1[3]["g_bias"]), np.asarray(h3[3]["g_bias"]))

        h4, ch_dt = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.25, key
            )
        )
        assert ch_dt == 0 and not np.array_equal(np.asarray(h1[0]), np.asarray(h4[0]))

        # Homeostatic plastic
        hp1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.5, key, eta=0.02
            )
        )
        hp2, chp_eta = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_homeostatic(
                params, edges, n_steps, 0.5, key, eta=0.1
            )
        )
        assert chp_eta == 0 and not np.array_equal(
            np.asarray(hp1[3]["w_final"]), np.asarray(hp2[3]["w_final"])
        )

        # HDP node
        edges_w25 = replace(edges, weight=edges.weight * 2.5)
        h_idx1 = jnp.asarray([0, 1, 2], dtype=jnp.int32)
        h_idx2 = jnp.asarray([4, 5, 6], dtype=jnp.int32)
        d1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=0.5, K_ctrl=0.1
            )
        )
        d2, cd_w = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges_w25,
                n_steps,
                0.5,
                key,
                alpha=0.01,
                gamma=0.05,
                K_HDP=0.5,
                K_ctrl=0.1,
            )
        )
        assert cd_w == 0 and not np.array_equal(np.asarray(d1[0]), np.asarray(d2[0]))

        d3, cd_kh = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=2.0, K_ctrl=0.1
            )
        )
        assert cd_kh == 0 and not np.array_equal(
            np.asarray(d1[3]["w_final"]), np.asarray(d3[3]["w_final"])
        )

        d4, cd_dt = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.25, key, alpha=0.01, gamma=0.05, K_HDP=0.5, K_ctrl=0.1
            )
        )
        assert cd_dt == 0 and not np.array_equal(np.asarray(d1[0]), np.asarray(d4[0]))

        d5, cd_al = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params, edges, n_steps, 0.5, key, alpha=0.05, gamma=0.05, K_HDP=0.5, K_ctrl=0.1
            )
        )
        assert cd_al == 0 and not np.array_equal(
            np.asarray(d1[3]["H_final"]), np.asarray(d5[3]["H_final"])
        )

        # Subset indices of the same length reuse the compiled kernel without stale values.
        s1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                alpha=0.01,
                K_HDP=0.5,
                record_h_subset=h_idx1,
            )
        )
        s2, cs_idx = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                alpha=0.01,
                K_HDP=0.5,
                record_h_subset=h_idx2,
            )
        )
        assert cs_idx == 0 and not np.array_equal(
            np.asarray(s1[3]["H_trace"]), np.asarray(s2[3]["H_trace"])
        )

        # HDP boundary
        b1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                enable_boundary_stabilization=True,
                r_bar_init=30.0,
                g_H=0.2,
                K_HDP=0.5,
            )
        )
        b2, cb_gh = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(
                params,
                edges,
                n_steps,
                0.5,
                key,
                enable_boundary_stabilization=True,
                r_bar_init=30.0,
                g_H=1.5,
                K_HDP=0.5,
            )
        )
        assert cb_gh == 0 and not np.array_equal(
            np.asarray(b1[3]["I_H_trace"]), np.asarray(b2[3]["I_H_trace"])
        )

        # HDP population
        pk = _pop_kwargs(params, edges)
        pk2 = dict(pk)
        pk2["controller_B"] = pk["controller_B"] * 3.0
        p1, _ = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk)
        )
        p2, cp_b = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk2)
        )
        assert cp_b == 0 and not np.array_equal(
            np.asarray(p1[3]["theta_S_final"]), np.asarray(p2[3]["theta_S_final"])
        )
        # Population static floats (lambda_, tau_H_s, ...) live in cfg.pop_scalars
        # to preserve exact 0.0 XLA constant-folding parity; changing them must
        # never hit a stale cache and must reuse the new entry on repeat.
        pk3 = dict(pk)
        pk3["controller_lambda"] = 1.5
        p3, _ = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk3)
        )
        p3b, cp_lam_rep = _count_compiles_izh_hom_hdp_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich_hdp(params, edges, n_steps, 0.5, key, **pk3)
        )
        assert cp_lam_rep == 0
        assert not np.array_equal(np.asarray(p1[3]["H_final"]), np.asarray(p3[3]["H_final"]))
        _assert_tree_equal(p3, p3b)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_traced_grad_does_not_leak_into_plain_calls_izh_hom_hdp_scan_cache_default():
    """jax.grad through both emitters yields finite gradients and leaves plain calls bit-identical."""
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(31)
    p, e = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n)

    # Homeostatic non-plastic
    ref_h = simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, k_gain=1.0)
    g_h = jax.grad(
        lambda d, kg: jnp.mean(
            simulate_edge_recurrent_izhikevich_homeostatic(
                replace(p, drive=d), e, n_steps, 0.5, key, k_gain=kg
            )[0]
        ),
        argnums=(0, 1),
    )(p.drive, jnp.float32(1.0))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_h)
    _assert_tree_equal(ref_h, simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, k_gain=1.0))

    # Homeostatic plastic
    ref_hp = simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, eta=0.02)
    g_hp = jax.grad(
        lambda w: jnp.mean(
            simulate_edge_recurrent_izhikevich_homeostatic(
                p, replace(e, weight=w), n_steps, 0.5, key, eta=0.02
            )[3]["w_final"]
        )
    )(e.weight)
    assert np.all(np.isfinite(np.asarray(g_hp)))
    _assert_tree_equal(ref_hp, simulate_edge_recurrent_izhikevich_homeostatic(p, e, n_steps, 0.5, key, eta=0.02))

    # HDP node
    ref_d = simulate_edge_recurrent_izhikevich_hdp(
        p, e, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=0.5
    )
    g_d = jax.grad(
        lambda d, al: jnp.mean(
            simulate_edge_recurrent_izhikevich_hdp(
                replace(p, drive=d), e, n_steps, 0.5, key, alpha=al, gamma=0.05, K_HDP=0.5
            )[3]["H_final"]
        ),
        argnums=(0, 1),
    )(p.drive, jnp.float32(0.01))
    assert all(np.all(np.isfinite(np.asarray(x))) for x in g_d)
    _assert_tree_equal(
        ref_d,
        simulate_edge_recurrent_izhikevich_hdp(
            p, e, n_steps, 0.5, key, alpha=0.01, gamma=0.05, K_HDP=0.5
        ),
    )

    # HDP boundary
    ref_b = simulate_edge_recurrent_izhikevich_hdp(
        p, e, n_steps, 0.5, key, enable_boundary_stabilization=True, g_H=0.22
    )
    g_b = jax.grad(
        lambda gh: jnp.mean(
            simulate_edge_recurrent_izhikevich_hdp(
                p, e, n_steps, 0.5, key, enable_boundary_stabilization=True, g_H=gh
            )[0]
        )
    )(jnp.float32(0.22))
    assert np.all(np.isfinite(np.asarray(g_b)))
    _assert_tree_equal(
        ref_b,
        simulate_edge_recurrent_izhikevich_hdp(
            p, e, n_steps, 0.5, key, enable_boundary_stabilization=True, g_H=0.22
        ),
    )

    # HDP population
    pk = _pop_kwargs(p, e)
    ref_pop = simulate_edge_recurrent_izhikevich_hdp(p, e, n_steps, 0.5, key, **pk)
    g_pop = jax.grad(
        lambda b_mat: jnp.mean(
            simulate_edge_recurrent_izhikevich_hdp(
                p, e, n_steps, 0.5, key, **{**pk, "controller_B": b_mat}
            )[3]["theta_S_final"]
        )
    )(pk["controller_B"])
    assert np.all(np.isfinite(np.asarray(g_pop)))
    _assert_tree_equal(ref_pop, simulate_edge_recurrent_izhikevich_hdp(p, e, n_steps, 0.5, key, **pk))


@pytest.mark.x64
def test_x64_and_float32_stay_separate_izh_hom_hdp_scan_cache_default():
    """Switching between float64 and float32 preserves output dtypes and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(41)

    p64, e64 = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, dtype=jnp.float64)
    p32, e32 = _edge_fixture_izh_hom_hdp_scan_cache_default(n=n, dtype=jnp.float32)

    h64 = simulate_edge_recurrent_izhikevich_homeostatic(p64, e64, n_steps, 0.5, key, dtype="float64", eta=0.02)
    h32 = simulate_edge_recurrent_izhikevich_homeostatic(p32, e32, n_steps, 0.5, key, dtype="float32", eta=0.02)
    assert h64[0].dtype == jnp.float64 and h32[0].dtype == jnp.float32
    _assert_tree_equal(
        h64,
        simulate_edge_recurrent_izhikevich_homeostatic(p64, e64, n_steps, 0.5, key, dtype="float64", eta=0.02),
    )

    d64 = simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", alpha=0.01, K_HDP=0.5)
    d32 = simulate_edge_recurrent_izhikevich_hdp(p32, e32, n_steps, 0.5, key, dtype="float32", alpha=0.01, K_HDP=0.5)
    assert d64[0].dtype == jnp.float64 and d32[0].dtype == jnp.float32
    _assert_tree_equal(
        d64,
        simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", alpha=0.01, K_HDP=0.5),
    )

    pk64 = _pop_kwargs(p64, e64, dtype=jnp.float64)
    pk32 = _pop_kwargs(p32, e32, dtype=jnp.float32)
    pop64 = simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", **pk64)
    pop32 = simulate_edge_recurrent_izhikevich_hdp(p32, e32, n_steps, 0.5, key, dtype="float32", **pk32)
    assert pop64[0].dtype == jnp.float64 and pop32[0].dtype == jnp.float32
    _assert_tree_equal(
        pop64,
        simulate_edge_recurrent_izhikevich_hdp(p64, e64, n_steps, 0.5, key, dtype="float64", **pk64),
    )


# --- izh_scan_cache_default ---
# Regression tests: repeated Izhikevich scan emitter calls reuse compiled kernels.


def _count_compiles_izh_scan_cache_default(fn):
    before = _COMPILES["n"]
    out = fn()
    leaves = jax.tree_util.tree_leaves(out)
    for leaf in leaves:
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
            break
    return out, _COMPILES["n"] - before


def _assert_tree_equal_izh_scan_cache_default(a, b):
    ta, da = jax.tree_util.tree_flatten(a)
    tb, db = jax.tree_util.tree_flatten(b)
    assert da == db, f"pytree structure mismatch: {da} != {db}"
    for xa, xb in zip(ta, tb):
        if xa is None or xb is None:
            assert xa is None and xb is None
        else:
            np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))


def _edge_fixture_izh_scan_cache_default(
    n: int = 16,
    *,
    n_edges: int = 48,
    max_delay: int = 0,
    custom_vq: bool = False,
    dtype=jnp.float32,
):
    rng = np.random.default_rng(7)
    inh = np.arange(n) >= (n - 4)
    if n_edges > 0:
        pre = rng.integers(0, n, size=n_edges, dtype=np.int32)
        post = rng.integers(0, n, size=n_edges, dtype=np.int32)
        weight = (rng.uniform(0.5, 2.5, size=n_edges) * np.where(inh[pre], -1.0, 1.0)).astype(
            np.float32
        )
        rec = rng.integers(0, 2, size=n_edges, dtype=np.int32)
        tau = np.where(rec == 0, 2.0, 5.0).astype(np.float32)
        if max_delay > 0:
            delay = rng.integers(0, max_delay + 1, size=n_edges, dtype=np.int32)
            delay[0] = max_delay
        else:
            delay = np.zeros(n_edges, dtype=np.int32)
    else:
        pre = np.zeros((0,), dtype=np.int32)
        post = np.zeros((0,), dtype=np.int32)
        weight = np.zeros((0,), dtype=np.float32)
        rec = np.zeros((0,), dtype=np.int32)
        tau = np.zeros((0,), dtype=np.float32)
        delay = np.zeros((0,), dtype=np.int32)

    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=dtype),
        u0=jnp.full((n,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((n,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.full((n,), 6.0, dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.zeros((n, n), dtype=dtype),
        source_scale=jnp.ones((n,), dtype=dtype),
        labels=tuple("VIP" if (custom_vq and i) else ("PV" if i else "E") for i in inh),
        layer_labels=("L4",) * n,
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )
    edges = EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(weight, dtype),
        receptor_index=jnp.asarray(rec, jnp.int32),
        tau_ms=jnp.asarray(tau, dtype),
        delay_steps=jnp.asarray(delay, jnp.int32) if max_delay > 0 else None,
    )
    return params, edges


def _eig_fixture(n: int = 16, *, custom_vq: bool = False, dtype=jnp.float32):
    rng = np.random.default_rng(13)
    inh = np.arange(n) >= (n - 4)
    w = rng.uniform(0.0, 1.5, size=(n, n)) * np.where(inh[None, :], -1.0, 1.0)
    np.fill_diagonal(w, 0.0)
    v_lin = jnp.where(inh, 4.1, 5.0).astype(dtype) if custom_vq else None
    v_const = jnp.where(inh, 108.0, 140.0).astype(dtype) if custom_vq else None
    return IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=dtype),
        u0=jnp.full((n,), -13.0, dtype=dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.where(inh, -0.1 if custom_vq else 0.2, 0.2).astype(dtype),
        c=jnp.full((n,), -65.0, dtype=dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.full((n,), 6.0, dtype=dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.asarray(w, dtype=dtype),
        source_scale=jnp.ones((n,), dtype=dtype),
        labels=tuple("VIP" if (custom_vq and i) else ("PV" if i else "E") for i in inh),
        layer_labels=("L4",) * n,
        source_calibration_status="uncalibrated_izhikevich_native_current",
        v_lin=v_lin,
        v_const=v_const,
    )


def _edge_case(mode: str):
    n = 16
    n_steps = 60
    dt_ms = 0.5
    key = jax.random.PRNGKey(3)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)
    noise_arr = jax.random.normal(jax.random.PRNGKey(9), (n_steps, n), dtype=jnp.float32)

    if mode == "d0_plain":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "d0_schedule_mask_traces":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
        }
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            record_edge_current=True,
            record_current_trace=True,
            record_u_trace=True,
        )
    if mode == "d0_no_record_zero_noise":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0)
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            noise_scale=0.0,
            record_v=False,
            record_sources=False,
        )
    if mode == "d0_no_edges":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, n_edges=0, max_delay=0)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "d0_custom_vq":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0, custom_vq=True)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "d0_noise_chain":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0)
        # Ensure at least two noise blocks when plan is available.
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(11), chain_steps, n, jnp.float32)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain
        )
    if mode == "dpos_plain":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
        return lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, dt_ms, key)
    if mode == "dpos_schedule_mask_traces":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
        init = {
            "v": jnp.full((n,), -64.0, dtype=jnp.float32),
            "u": jnp.full((n,), -12.0, dtype=jnp.float32),
            "prev_spikes": jnp.zeros((n,), dtype=jnp.float32),
            "syn_state": jnp.zeros((edges.n_edges,), dtype=jnp.float32),
            "delay_state": jnp.zeros((4, n), dtype=jnp.float32),
            "continuation_step_offset": jnp.int32(5),
        }
        step_idx = jnp.arange(5, 5 + n_steps, dtype=jnp.int32)
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_schedule=noise_arr,
            init_state=init,
            step_indices=step_idx,
            record_edge_current=True,
            record_current_trace=True,
            record_u_trace=True,
        )
    if mode == "dpos_no_record":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, n_steps, dt_ms, key, record_v=False, record_sources=False
        )
    if mode == "dpos_noise_chain":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
        chain_steps = 256
        chain = chain_noise(jax.random.PRNGKey(11), chain_steps, n, jnp.float32)
        assert noise_block_plan(chain_steps) is not None or chain_steps >= 64
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, chain_steps, dt_ms, key, noise_schedule=chain
        )
    if mode == "event_d0":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, n_steps, dt_ms, key, edge_delivery="event", event_plan=plan
        )
    if mode == "event_dpos":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            edge_delivery="event",
            event_plan=plan,
            drive_schedule=sched,
            silence_mask=mask,
            record_current_trace=True,
            record_u_trace=True,
        )
    if mode == "event_no_edges":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, n_edges=0, max_delay=0)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params, edges, n_steps, dt_ms, key, edge_delivery="event", event_plan=plan
        )
    if mode == "event_no_record_zero_noise":
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
        plan = _izhikevich_event_plan(params, edges, "float32", dt_ms)
        return lambda: simulate_edge_recurrent_izhikevich(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            edge_delivery="event",
            event_plan=plan,
            noise_scale=0.0,
            record_v=False,
            record_sources=False,
        )
    raise AssertionError(f"unknown mode: {mode}")


def _eig_case(mode: str):
    n = 16
    n_steps = 60
    key = jax.random.PRNGKey(5)
    sched = jnp.full((n_steps, n), 1.5, dtype=jnp.float32)
    mask = jnp.ones((n,), dtype=jnp.float32).at[0].set(0.0)

    if mode == "default_plain":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(params, n_steps, 0.5, key)
    if mode == "default_schedule_mask_zero_noise":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(
            params, n_steps, 0.5, key, drive_schedule=sched, silence_mask=mask, noise_scale=0.0
        )
    if mode == "default_custom_vq":
        params = _eig_fixture(n=n, custom_vq=True)
        return lambda: simulate_eig_izhikevich(params, n_steps, 0.5, key)
    if mode == "default_surrogate":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(params, n_steps, 0.5, key, surrogate_beta=2.0)
    if mode == "net_m_plain":
        params = _eig_fixture(n=n)
        return lambda: simulate_eig_izhikevich(
            params, n_steps, 1.0, key, noise_scale=0.0, update_order="net_m"
        )
    if mode == "net_m_schedule_mask_custom_vq":
        params = _eig_fixture(n=n, custom_vq=True)
        return lambda: simulate_eig_izhikevich(
            params,
            n_steps,
            1.0,
            key,
            drive_schedule=sched,
            silence_mask=mask,
            noise_scale=0.0,
            update_order="net_m",
        )
    raise AssertionError(f"unknown mode: {mode}")
EDGE_MODES = [
    "d0_plain",
    "d0_schedule_mask_traces",
    "d0_no_record_zero_noise",
    "d0_no_edges",
    "d0_custom_vq",
    "d0_noise_chain",
    "dpos_plain",
    "dpos_schedule_mask_traces",
    "dpos_no_record",
    "dpos_noise_chain",
    "event_d0",
    "event_dpos",
    "event_no_edges",
    "event_no_record_zero_noise",
]
EIG_MODES = [
    "default_plain",
    "default_schedule_mask_zero_noise",
    "default_custom_vq",
    "default_surrogate",
    "net_m_plain",
    "net_m_schedule_mask_custom_vq",
]


@pytest.mark.parametrize("mode", EDGE_MODES)
def test_edge_recurrent_reuses_compiled_scan(mode: str):
    """Repeated simulate_edge_recurrent_izhikevich calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _edge_case(mode)
        out1, _ = _count_compiles_izh_scan_cache_default(fn)
        out2, c2 = _count_compiles_izh_scan_cache_default(fn)
        out3, c3 = _count_compiles_izh_scan_cache_default(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} times"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} times"
        _assert_tree_equal_izh_scan_cache_default(out1, out2)
        _assert_tree_equal_izh_scan_cache_default(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


@pytest.mark.parametrize("mode", EIG_MODES)
def test_eig_reuses_compiled_scan(mode: str):
    """Repeated simulate_eig_izhikevich calls compile 0 times on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        fn = _eig_case(mode)
        out1, _ = _count_compiles_izh_scan_cache_default(fn)
        out2, c2 = _count_compiles_izh_scan_cache_default(fn)
        out3, c3 = _count_compiles_izh_scan_cache_default(fn)
        assert c2 == 0, f"{mode}: run 2 compiled {c2} times"
        assert c3 == 0, f"{mode}: run 3 compiled {c3} times"
        _assert_tree_equal_izh_scan_cache_default(out1, out2)
        _assert_tree_equal_izh_scan_cache_default(out1, out3)
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_dynamic_inputs_never_hit_stale_cache_or_recompile_izh_scan_cache_default():
    """Changing runtime arrays, weights, params, dt_ms, or options yields distinct outputs with 0 extra compiles."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        n, n_steps = 16, 40
        key = jax.random.PRNGKey(21)

        # Edge zero-delay: weights, drive, dt_ms, noise_scale.
        params, edges = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0)
        v1, _ = _count_compiles_izh_scan_cache_default(lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key))
        edges_w = replace(edges, weight=edges.weight * 3.0)
        v2, cw = _count_compiles_izh_scan_cache_default(lambda: simulate_edge_recurrent_izhikevich(params, edges_w, n_steps, 0.5, key))
        assert cw == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v2[0]))

        params_d = replace(params, drive=params.drive + 2.0)
        v3, cd = _count_compiles_izh_scan_cache_default(lambda: simulate_edge_recurrent_izhikevich(params_d, edges, n_steps, 0.5, key))
        assert cd == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v3[0]))

        # Pre-warm eager scalar f32 multiply used by _noise_coef when dt_ms != DT_REF_MS.
        jax.block_until_ready(jnp.float32(1.0) * jnp.float32(1.0))
        v4, cdt = _count_compiles_izh_scan_cache_default(lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.25, key))
        assert cdt == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v4[0]))
        v4b, cdt2 = _count_compiles_izh_scan_cache_default(lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.1, key))
        assert cdt2 == 0
        assert not np.array_equal(np.asarray(v4[0]), np.asarray(v4b[0]))

        v5, cn = _count_compiles_izh_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich(params, edges, n_steps, 0.5, key, noise_scale=1.5)
        )
        assert cn == 0
        assert not np.array_equal(np.asarray(v1[0]), np.asarray(v5[0]))

        # Edge delayed: weights and event plan change.
        p_del, e_del = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
        d1, _ = _count_compiles_izh_scan_cache_default(lambda: simulate_edge_recurrent_izhikevich(p_del, e_del, n_steps, 0.5, key))
        e_del_w = replace(e_del, weight=e_del.weight * 2.5)
        d2, cdw = _count_compiles_izh_scan_cache_default(lambda: simulate_edge_recurrent_izhikevich(p_del, e_del_w, n_steps, 0.5, key))
        assert cdw == 0
        assert not np.array_equal(np.asarray(d1[0]), np.asarray(d2[0]))

        plan1 = _izhikevich_event_plan(p_del, e_del, "float32", 0.5)
        plan2 = _izhikevich_event_plan(p_del, e_del_w, "float32", 0.5)
        ev1, _ = _count_compiles_izh_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich(
                p_del, e_del, n_steps, 0.5, key, edge_delivery="event", event_plan=plan1
            )
        )
        ev2, cev = _count_compiles_izh_scan_cache_default(
            lambda: simulate_edge_recurrent_izhikevich(
                p_del, e_del_w, n_steps, 0.5, key, edge_delivery="event", event_plan=plan2
            )
        )
        assert cev == 0
        assert not np.array_equal(np.asarray(ev1[0]), np.asarray(ev2[0]))

        # Dense EIG: W, drive, dt_ms, surrogate_beta, scalar option update_order.
        ep = _eig_fixture(n=n)
        g1, _ = _count_compiles_izh_scan_cache_default(lambda: simulate_eig_izhikevich(ep, n_steps, 0.5, key))
        ep_w = replace(ep, W=ep.W * 2.0)
        g2, cgw = _count_compiles_izh_scan_cache_default(lambda: simulate_eig_izhikevich(ep_w, n_steps, 0.5, key))
        assert cgw == 0
        assert not np.array_equal(np.asarray(g1[0]), np.asarray(g2[0]))

        g3, cgdt = _count_compiles_izh_scan_cache_default(lambda: simulate_eig_izhikevich(ep, n_steps, 0.25, key))
        assert cgdt == 0
        assert not np.array_equal(np.asarray(g1[0]), np.asarray(g3[0]))

        # spike_sigmoid_beta is a straight-through estimator: primal spikes are unchanged,
        # while the gradient depends on surrogate_beta.
        def _grad_sb(beta: float):
            return jax.grad(
                lambda d: jnp.mean(
                    simulate_eig_izhikevich(
                        replace(ep, drive=d), n_steps, 0.5, key, surrogate_beta=beta
                    )[1]
                )
            )(ep.drive)

        sb1, _ = _count_compiles_izh_scan_cache_default(lambda: _grad_sb(1.0))
        sb2, csb = _count_compiles_izh_scan_cache_default(lambda: _grad_sb(4.0))
        assert csb == 0
        assert not np.array_equal(np.asarray(sb1), np.asarray(sb2))

        nm_v, nm_s, _ = simulate_eig_izhikevich(ep, n_steps, 1.0, key, noise_scale=0.0, update_order="net_m")
        def_v, def_s, _ = simulate_eig_izhikevich(ep, n_steps, 1.0, key, noise_scale=0.0, update_order="default")
        assert not np.array_equal(np.asarray(nm_v), np.asarray(def_v)) or not np.array_equal(
            np.asarray(nm_s), np.asarray(def_s)
        )
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_traced_grad_does_not_leak_into_plain_calls_izh_scan_cache_default():
    """jax.grad through both emitters yields finite gradients and leaves plain calls bit-identical."""
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(31)

    p0, e0 = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0)
    ref0 = simulate_edge_recurrent_izhikevich(p0, e0, n_steps, 0.5, key)
    grad0 = jax.grad(
        lambda d: jnp.mean(
            simulate_edge_recurrent_izhikevich(replace(p0, drive=d), e0, n_steps, 0.5, key)[0]
        )
    )(p0.drive)
    assert np.all(np.isfinite(np.asarray(grad0)))
    _assert_tree_equal_izh_scan_cache_default(ref0, simulate_edge_recurrent_izhikevich(p0, e0, n_steps, 0.5, key))

    pd, ed = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3)
    refd = simulate_edge_recurrent_izhikevich(pd, ed, n_steps, 0.5, key)
    gradd = jax.grad(
        lambda w: jnp.mean(
            simulate_edge_recurrent_izhikevich(pd, replace(ed, weight=w), n_steps, 0.5, key)[0]
        )
    )(ed.weight)
    assert np.all(np.isfinite(np.asarray(gradd)))
    _assert_tree_equal_izh_scan_cache_default(refd, simulate_edge_recurrent_izhikevich(pd, ed, n_steps, 0.5, key))

    pe = _eig_fixture(n=n)
    refe = simulate_eig_izhikevich(pe, n_steps, 0.5, key, surrogate_beta=2.0)
    grade = jax.grad(
        lambda d: jnp.mean(
            simulate_eig_izhikevich(replace(pe, drive=d), n_steps, 0.5, key, surrogate_beta=2.0)[1]
        )
    )(pe.drive)
    assert np.all(np.isfinite(np.asarray(grade)))
    _assert_tree_equal_izh_scan_cache_default(refe, simulate_eig_izhikevich(pe, n_steps, 0.5, key, surrogate_beta=2.0))


@pytest.mark.x64
def test_x64_and_float32_stay_separate_izh_scan_cache_default():
    """Switching between float64 and float32 preserves output dtypes and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    n, n_steps = 8, 25
    key = jax.random.PRNGKey(41)

    p64, e64 = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0, dtype=jnp.float64)
    p32, e32 = _edge_fixture_izh_scan_cache_default(n=n, max_delay=0, dtype=jnp.float32)
    out64 = simulate_edge_recurrent_izhikevich(p64, e64, n_steps, 0.5, key, dtype="float64")
    out32 = simulate_edge_recurrent_izhikevich(p32, e32, n_steps, 0.5, key, dtype="float32")
    assert out64[0].dtype == jnp.float64 and out32[0].dtype == jnp.float32
    _assert_tree_equal_izh_scan_cache_default(
        out64,
        simulate_edge_recurrent_izhikevich(p64, e64, n_steps, 0.5, key, dtype="float64"),
    )

    pd64, ed64 = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3, dtype=jnp.float64)
    pd32, ed32 = _edge_fixture_izh_scan_cache_default(n=n, max_delay=3, dtype=jnp.float32)
    d64 = simulate_edge_recurrent_izhikevich(pd64, ed64, n_steps, 0.5, key, dtype="float64")
    d32 = simulate_edge_recurrent_izhikevich(pd32, ed32, n_steps, 0.5, key, dtype="float32")
    assert d64[0].dtype == jnp.float64 and d32[0].dtype == jnp.float32
    _assert_tree_equal_izh_scan_cache_default(
        d64,
        simulate_edge_recurrent_izhikevich(pd64, ed64, n_steps, 0.5, key, dtype="float64"),
    )

    eg64 = _eig_fixture(n=n, dtype=jnp.float64)
    eg32 = _eig_fixture(n=n, dtype=jnp.float32)
    g64 = simulate_eig_izhikevich(eg64, n_steps, 0.5, key, dtype="float64")
    g32 = simulate_eig_izhikevich(eg32, n_steps, 0.5, key, dtype="float32")
    assert g64[0].dtype == jnp.float64 and g32[0].dtype == jnp.float32
    _assert_tree_equal_izh_scan_cache_default(g64, simulate_eig_izhikevich(eg64, n_steps, 0.5, key, dtype="float64"))


# --- lif_edge_scan_cache_default ---
# Regression tests: repeated ``simulate_lif_edge`` calls reuse the compiled scan kernel.


def _count_compiles_lif_edge_scan_cache_default(fn):
    before = _COMPILES["n"]
    out = fn()
    jax.block_until_ready(out["V"])
    return out, _COMPILES["n"] - before


def _as_f32(params):
    return params._replace(
        **{f: jnp.asarray(getattr(params, f), jnp.float32) for f in params._fields[:-1]}
    )


def _fixture_lif_edge_scan_cache_default(n: int = 16, n_steps: int = 100, *, n_edges: int = 48):
    labels = ("simple",) * (n - 4) + ("complex",) * 4
    params = _as_f32(make_lif_params(labels))
    rng = np.random.default_rng(7)
    pre = rng.integers(0, n, size=n_edges, dtype=np.int32)
    post = rng.integers(0, n, size=n_edges, dtype=np.int32)
    sign = np.where(rng.random(n_edges) < 0.75, 1.0, -1.0)
    weight = (rng.uniform(0.5, 2.5, size=n_edges) * sign).astype(np.float32)
    delay = rng.integers(1, 5, size=n_edges, dtype=np.int32)
    edges = {
        "edge_pre": pre,
        "edge_post": post,
        "edge_weight": weight,
        "edge_delay_steps": delay,
    }
    return params, edges, pre, post, n, n_steps


def _event_order_args(n: int, n_steps: int):
    # 4 groups of 4 cells each (uniform depth D=4 for clean fixture).
    groups = np.repeat(np.arange(n // 4, dtype=np.int64), 4)
    li_pre = []
    li_post = []
    li_w = []
    for g in range(n // 4):
        base = 4 * g
        for i in range(4):
            for j in range(4):
                if i != j:
                    li_pre.append(base + i)
                    li_post.append(base + j)
                    li_w.append(4.0)
    blocks = local_inhibition_blocks(
        groups,
        li_pre=np.asarray(li_pre, dtype=np.int64),
        li_post=np.asarray(li_post, dtype=np.int64),
        li_weight=np.asarray(li_w, dtype=np.float64),
    )
    ng = int(blocks["members"].shape[0])
    depth = int(blocks["members"].shape[1])
    visit = np.broadcast_to(
        np.arange(depth, dtype=np.int32)[None, None, :],
        (n_steps, ng, depth),
    ).copy()
    return groups, blocks, visit


def _mode_kwargs_lif_edge_scan_cache_default(mode: str):
    params, edges, pre, post, n, n_steps = _fixture_lif_edge_scan_cache_default()
    e_len = int(edges["edge_pre"].shape[0])
    rng = np.random.default_rng(11)
    kw: dict = dict(
        n_steps=n_steps,
        dt_ms=0.5,
        I_ext_pA=jnp.full((n,), 4.0, dtype=jnp.float32),
        **edges,
    )
    if mode == "plain":
        pass
    elif mode == "record_v":
        kw["record_v"] = True
        kw["I_ext_pA"] = jnp.full((n_steps, n), 4.0, dtype=jnp.float32)
    elif mode == "no_edges":
        kw = {k: v for k, v in kw.items() if not k.startswith("edge_")}
    elif mode == "tau_syn":
        params = _as_f32(
            make_lif_params(
                ("simple",) * (n - 4) + ("complex",) * 4,
                overrides={"simple": {"tau_syn_ms": 0.5}, "complex": {"tau_syn_ms": 0.5}},
            )
        )
        kw["record_v"] = True
    elif mode == "feed":
        kw["feed_current"] = jnp.asarray(
            rng.uniform(0.0, 6.0, size=(n_steps, n)).astype(np.float32)
        )
        kw["feed_arrivals"] = jnp.asarray(
            rng.integers(0, 3, size=(n_steps, n)).astype(np.float32)
        )
        kw["record_v"] = True
    elif mode == "feed_tau_syn":
        params = _as_f32(
            make_lif_params(
                ("simple",) * (n - 4) + ("complex",) * 4,
                overrides={"simple": {"tau_syn_ms": 0.5}, "complex": {"tau_syn_ms": 0.5}},
            )
        )
        kw["feed_current"] = jnp.asarray(
            rng.uniform(0.0, 6.0, size=(n_steps, n)).astype(np.float32)
        )
        kw["feed_arrivals"] = jnp.asarray(
            rng.integers(0, 3, size=(n_steps, n)).astype(np.float32)
        )
        kw["record_v"] = True
    elif mode == "edge_group":
        kw["edge_group"] = np.arange(e_len, dtype=np.int32) % 8
        kw["record_v"] = True
    elif mode == "cap_whole":
        kw["local_inhibition_rounds"] = 2
        kw["local_inhibition_order"] = "descending"
        kw["record_v"] = True
    elif mode == "cap_grouped":
        kw["local_inhibition_rounds"] = 1
        kw["local_inhibition_order"] = "ascending"
        kw["local_inhibition_groups"] = jnp.asarray(np.repeat(np.arange(n // 4), 4), jnp.int32)
        kw["record_v"] = True
    elif mode == "event_order":
        groups, blocks, visit = _event_order_args(n, n_steps)
        kw["feed_current"] = jnp.asarray(
            rng.uniform(0.0, 8.0, size=(n_steps, n)).astype(np.float32)
        )
        kw["feed_arrivals"] = jnp.asarray(
            rng.integers(0, 3, size=(n_steps, n)).astype(np.float32)
        )
        kw["local_inhibition_rounds"] = 2
        kw["local_inhibition_order"] = "ascending"
        kw["local_inhibition_groups"] = jnp.asarray(groups, jnp.int32)
        kw["local_inhibition_resolution"] = "event_order"
        kw["local_inhibition_blocks"] = blocks
        kw["local_inhibition_visit_order"] = jnp.asarray(visit, jnp.int32)
        kw["record_v"] = True
    elif mode == "hdp_pcl_stdp":
        eg = np.arange(e_len, dtype=np.int32) % 8
        kw["edge_group"] = eg
        kw["edge_weight"] = np.abs(kw["edge_weight"]).astype(np.float32)
        kw["hdp_rule"] = "pcl_stdp"
        kw["hdp_rule_params"] = pcl_rule_params(
            tau=np.full(e_len, 7.0),
            w_max=np.full(e_len, 3.0),
            eta=np.full(e_len, 0.0385),
            f=np.full(e_len, 0.33),
            lam=np.full(e_len, 10.0),
            norm=np.full(e_len, 1.0),
            group=eg,
            n_groups=8,
        )
        kw["plasticity_mask"] = np.ones(e_len, dtype=np.float32)
        kw["H0"] = jnp.ones((n,), dtype=jnp.float32)
        kw["record_v"] = True
    elif mode == "hdp_ephaptic":
        pos = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
        kern = ephaptic_kernel(pos, sigma=1.5, cutoff=3.0)
        kw["hdp_rule"] = EPHAPTIC_RULE_NAME
        kw["hdp_rule_params"] = ephaptic_rule_params(kern, alpha=0.05, v_rest=0.0)
        kw["record_v"] = True
    elif mode == "init_state_plain":
        kw["record_v"] = True
        first = simulate_lif_edge(params, **{**kw, "return_state": True})
        kw["init_state"] = first["lif_state"]
    elif mode == "init_state_rule":
        eg = np.arange(e_len, dtype=np.int32) % 8
        kw["edge_group"] = eg
        kw["edge_weight"] = np.abs(kw["edge_weight"]).astype(np.float32)
        kw["hdp_rule"] = "pcl_stdp"
        kw["hdp_rule_params"] = pcl_rule_params(
            tau=np.full(e_len, 7.0),
            w_max=np.full(e_len, 3.0),
            eta=np.full(e_len, 0.0385),
            f=np.full(e_len, 0.33),
            lam=np.full(e_len, 10.0),
            norm=np.full(e_len, 1.0),
            group=eg,
            n_groups=8,
        )
        kw["record_v"] = True
        first = simulate_lif_edge(params, **{**kw, "return_state": True})
        kw["init_state"] = first["lif_state"]
    elif mode == "init_state_ephaptic":
        pos = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
        kern = ephaptic_kernel(pos, sigma=1.5, cutoff=3.0)
        kw["hdp_rule"] = EPHAPTIC_RULE_NAME
        kw["hdp_rule_params"] = ephaptic_rule_params(kern, alpha=0.05, v_rest=0.0)
        kw["record_v"] = True
        first = simulate_lif_edge(params, **{**kw, "return_state": True})
        kw["init_state"] = first["lif_state"]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return params, kw


def _assert_outputs_equal_lif_edge_scan_cache_default(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    is_cpu = jax.default_backend() == "cpu"
    for key, va in a.items():
        vb = b[key]
        if isinstance(va, dict):
            _assert_outputs_equal_lif_edge_scan_cache_default(va, vb)
        elif isinstance(va, (jax.Array, np.ndarray)):
            arr_a, arr_b = np.asarray(va), np.asarray(vb)
            if arr_a.dtype == bool or is_cpu:
                np.testing.assert_array_equal(arr_a, arr_b, err_msg=f"mismatch on {key}")
            else:
                atol = 1e-10 if arr_a.dtype == np.float64 else 1e-4
                rtol = 1e-12 if arr_a.dtype == np.float64 else 1e-5
                np.testing.assert_allclose(
                    arr_a, arr_b, rtol=rtol, atol=atol, err_msg=f"mismatch on {key}"
                )
        else:
            assert va == vb, f"mismatch on {key}: {va!r} != {vb!r}"


@pytest.mark.parametrize(
    "mode",
    [
        "plain",
        "record_v",
        "no_edges",
        "tau_syn",
        "feed",
        "feed_tau_syn",
        "edge_group",
        "cap_whole",
        "cap_grouped",
        "event_order",
        "hdp_pcl_stdp",
        "hdp_ephaptic",
        "init_state_plain",
        "init_state_rule",
        "init_state_ephaptic",
    ],
)
def test_simulate_lif_edge_default_reuses_compiled_scan(mode):
    """Repeated calls with persistent compilation cache off incur 0 backend compiles on runs 2 and 3."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, kw = _mode_kwargs_lif_edge_scan_cache_default(mode)
        out1, _ = _count_compiles_lif_edge_scan_cache_default(lambda: simulate_lif_edge(params, **kw))
        out2, c2 = _count_compiles_lif_edge_scan_cache_default(lambda: simulate_lif_edge(params, **kw))
        out3, c3 = _count_compiles_lif_edge_scan_cache_default(lambda: simulate_lif_edge(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal_lif_edge_scan_cache_default(out1, out2)
    _assert_outputs_equal_lif_edge_scan_cache_default(out1, out3)


def test_simulate_lif_edge_changed_arrays_params_and_rules_never_hit_stale_cache():
    """Changing dynamic arrays, scalars, rule params, or rules never replays stale values."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, edges, _, _, n, n_steps = _fixture_lif_edge_scan_cache_default()
        base_kw = dict(
            n_steps=n_steps,
            dt_ms=0.5,
            I_ext_pA=jnp.full((n,), 4.0, dtype=jnp.float32),
            record_v=True,
            **edges,
        )
        out_a, _ = _count_compiles_lif_edge_scan_cache_default(lambda: simulate_lif_edge(params, **base_kw))
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so weights/rules act"

        # Different I_ext_pA -> 0 extra compiles, distinct output.
        out_i, c_i = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(
                params, **{**base_kw, "I_ext_pA": jnp.full((n,), 2.0, dtype=jnp.float32)}
            )
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight -> 0 extra compiles, distinct output.
        edges_w = {**edges, "edge_weight": edges["edge_weight"] * np.float32(2.5)}
        out_w, c_w = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(params, **{**base_kw, **edges_w})
        )
        assert c_w == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_w["V_mV"]))

        # Different cell params -> 0 extra compiles, distinct output.
        params_b = _as_f32(
            make_lif_params(
                ("simple",) * (n - 4) + ("complex",) * 4,
                overrides={"simple": {"tau_m_ms": 25.0}},
            )
        )
        out_p, c_p = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(params_b, **base_kw)
        )
        assert c_p == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_p["V_mV"]))

        # Different dt_ms -> distinct output.
        out_dt = simulate_lif_edge(params, **{**base_kw, "dt_ms": 0.25})
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_dt["V_mV"]))

        # Different tau_syn_ms (filter decay) -> 0 extra compiles between nonzero values, distinct output.
        params_s1 = _as_f32(
            make_lif_params(
                ("simple",) * (n - 4) + ("complex",) * 4,
                overrides={"simple": {"tau_syn_ms": 0.5}, "complex": {"tau_syn_ms": 0.5}},
            )
        )
        params_s2 = _as_f32(
            make_lif_params(
                ("simple",) * (n - 4) + ("complex",) * 4,
                overrides={"simple": {"tau_syn_ms": 2.0}, "complex": {"tau_syn_ms": 2.0}},
            )
        )
        out_s1, _ = _count_compiles_lif_edge_scan_cache_default(lambda: simulate_lif_edge(params_s1, **base_kw))
        out_s2, c_s2 = _count_compiles_lif_edge_scan_cache_default(lambda: simulate_lif_edge(params_s2, **base_kw))
        assert c_s2 == 0
        assert not np.array_equal(np.asarray(out_s1["V_mV"]), np.asarray(out_s2["V_mV"]))

        # Different feed_current / feed_arrivals -> 0 extra compiles, distinct output.
        f_cur1 = jnp.full((n_steps, n), 1.0, dtype=jnp.float32)
        f_cur2 = jnp.full((n_steps, n), 3.0, dtype=jnp.float32)
        f_arr = jnp.ones((n_steps, n), dtype=jnp.float32)
        out_f1, _ = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(params, feed_current=f_cur1, feed_arrivals=f_arr, **base_kw)
        )
        out_f2, c_f2 = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(params, feed_current=f_cur2, feed_arrivals=f_arr, **base_kw)
        )
        assert c_f2 == 0
        assert not np.array_equal(np.asarray(out_f1["V_mV"]), np.asarray(out_f2["V_mV"]))

        # Different cap_order scalar option -> distinct output.
        out_asc = simulate_lif_edge(
            params, local_inhibition_rounds=1, local_inhibition_order="ascending", **base_kw
        )
        out_desc = simulate_lif_edge(
            params, local_inhibition_rounds=1, local_inhibition_order="descending", **base_kw
        )
        assert not np.array_equal(np.asarray(out_asc["spikes"]), np.asarray(out_desc["spikes"]))

        # Different local_inhibition_groups values -> 0 extra compiles, distinct output.
        grp1 = jnp.asarray(np.repeat(np.arange(n // 4), 4), jnp.int32)
        grp2 = jnp.asarray(np.tile(np.arange(n // 4), 4), jnp.int32)
        out_g1, _ = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(
                params, local_inhibition_rounds=1, local_inhibition_groups=grp1, **base_kw
            )
        )
        out_g2, c_g2 = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(
                params, local_inhibition_rounds=1, local_inhibition_groups=grp2, **base_kw
            )
        )
        assert c_g2 == 0
        assert not np.array_equal(np.asarray(out_g1["spikes"]), np.asarray(out_g2["spikes"]))

        # Ephaptic rule array params (weight) change -> 0 extra compiles, distinct output.
        pos = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
        kern1 = ephaptic_kernel(pos, sigma=1.5, cutoff=3.0)
        kern2 = {**kern1, "weight": kern1["weight"] * 4.0}
        out_ep1, _ = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern1, alpha=0.05, v_rest=0.0),
                **base_kw,
            )
        )
        out_ep2, c_ep2 = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern2, alpha=0.05, v_rest=0.0),
                **base_kw,
            )
        )
        assert c_ep2 == 0
        assert not np.array_equal(np.asarray(out_ep1["b_final"]), np.asarray(out_ep2["b_final"]))

        # Replacing a registered rule under the SAME name must not hit the old compiled kernel.
        rule_name = "_b21_test_replace_rule"
        desc_a = HDPRuleDescriptor(name=rule_name, h_coords=("H",), theta_targets=("edge_weight",))
        desc_b = HDPRuleDescriptor(name=rule_name, h_coords=("H",), theta_targets=("edge_weight",))

        def _step_a(ctx):
            return HDPRuleUpdate(dH=jnp.ones_like(ctx.H) * 0.1)

        def _step_b(ctx):
            return HDPRuleUpdate(dH=jnp.ones_like(ctx.H) * 0.5)

        saved = _hdp_rule_mod._REGISTRY.get(rule_name)
        try:
            _hdp_rule_mod._REGISTRY[rule_name] = (desc_a, _step_a)
            out_ra = simulate_lif_edge(params, hdp_rule=rule_name, **base_kw)
            _hdp_rule_mod._REGISTRY[rule_name] = (desc_b, _step_b)
            out_rb = simulate_lif_edge(params, hdp_rule=rule_name, **base_kw)
        finally:
            if saved is None:
                _hdp_rule_mod._REGISTRY.pop(rule_name, None)
            else:
                _hdp_rule_mod._REGISTRY[rule_name] = saved
        assert not np.array_equal(np.asarray(out_ra["H_final"]), np.asarray(out_rb["H_final"]))

        # Traced scalar param in rule_params -> 0 extra compiles, distinct output.
        tr_name = "_b21_test_scale_rule"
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
        out_sc1, _ = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(
                params, hdp_rule=tr_name, hdp_rule_params={"scale": jnp.float32(0.1)}, **base_kw
            )
        )
        out_sc2, c_sc2 = _count_compiles_lif_edge_scan_cache_default(
            lambda: simulate_lif_edge(
                params, hdp_rule=tr_name, hdp_rule_params={"scale": jnp.float32(0.4)}, **base_kw
            )
        )
        assert c_sc2 == 0
        assert not np.array_equal(np.asarray(out_sc1["H_final"]), np.asarray(out_sc2["H_final"]))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)


def test_simulate_lif_edge_traced_call_does_not_leak_into_plain_call():
    """Running simulate_lif_edge under jax.grad leaves subsequent plain calls bit-identical."""
    params, edges, _, _, n, _ = _fixture_lif_edge_scan_cache_default(n=8, n_steps=25)
    kw = dict(n_steps=25, dt_ms=0.5, record_v=True, **edges)
    i_ext = jnp.full((n,), 2.0, dtype=jnp.float32)
    ref = simulate_lif_edge(params, I_ext_pA=i_ext, **kw)

    grad_i = jax.grad(
        lambda x: jnp.mean(simulate_lif_edge(params, I_ext_pA=x, **kw)["V_mV"])
    )(i_ext)
    assert np.all(np.isfinite(np.asarray(grad_i)))

    grad_v0 = jax.grad(
        lambda v: jnp.mean(simulate_lif_edge(params, I_ext_pA=i_ext, V0_mV=v, **kw)["V_mV"])
    )(jnp.zeros((n,), dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(grad_v0)))

    after = simulate_lif_edge(params, I_ext_pA=i_ext, **kw)
    _assert_outputs_equal_lif_edge_scan_cache_default(ref, after)


@pytest.mark.x64
def test_simulate_lif_edge_x64_and_float32_stay_separate():
    """Switching between float64 and float32 preserves exact output dtype and repeat equality."""
    assert jax.config.read("jax_enable_x64"), "fixture must enable x64"
    labels = ("simple",) * 8
    n = len(labels)
    params64 = make_lif_params(labels)
    params32 = _as_f32(params64)
    kw = dict(
        n_steps=25,
        dt_ms=0.5,
        I_ext_pA=jnp.full((n,), 2.0, dtype=jnp.float32),
        record_v=True,
    )
    out64 = simulate_lif_edge(params64, **kw)
    out32 = simulate_lif_edge(params32, **kw)
    assert out64["V_mV"].dtype == jnp.float64
    assert out32["V_mV"].dtype == jnp.float32
    assert out64["V"].dtype == jnp.float64
    assert out32["V"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out64["V_mV"])))
    assert np.all(np.isfinite(np.asarray(out32["V_mV"])))

    out64_b = simulate_lif_edge(params64, **kw)
    _assert_outputs_equal_lif_edge_scan_cache_default(out64, out64_b)


def test_simulate_lif_edge_accepts_lif_network_params():
    """LIFNetworkParams normalizes to LIFParams inside simulate_lif_edge and matches bit-identically."""
    labels = ("E",) * 4 + ("PV",) * 4
    n = len(labels)
    net_params = lif_network_params_from_labels(labels, dtype="float32")
    lif_params = net_params.to_lif_params()
    kw = dict(
        n_steps=20,
        dt_ms=0.5,
        edge_pre=jnp.array([0, 1, 4, 5], dtype=jnp.int32),
        edge_post=jnp.array([2, 3, 0, 1], dtype=jnp.int32),
        edge_weight=jnp.array([1.5, 1.0, -0.8, -0.6], dtype=jnp.float32),
        edge_delay_steps=jnp.array([1, 2, 1, 2], dtype=jnp.int32),
        I_ext_pA=jnp.full((n,), 2.0, dtype=jnp.float32),
        record_v=True,
    )
    ref = simulate_lif_edge(lif_params, **kw)
    got, c_got = _count_compiles_lif_edge_scan_cache_default(lambda: simulate_lif_edge(net_params, **kw))
    _assert_outputs_equal_lif_edge_scan_cache_default(ref, got)
    assert c_got == 0
