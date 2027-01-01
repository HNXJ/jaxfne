"""Regression tests: repeated ``simulate_lif_edge`` calls reuse the compiled scan kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import hdp_rule as _hdp_rule_mod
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
from jaxfne.pcl_topology import local_inhibition_blocks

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


def _as_f32(params):
    return params._replace(
        **{f: jnp.asarray(getattr(params, f), jnp.float32) for f in params._fields[:-1]}
    )


def _fixture(n: int = 16, n_steps: int = 100, *, n_edges: int = 48):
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


def _mode_kwargs(mode: str):
    params, edges, pre, post, n, n_steps = _fixture()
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


def _assert_outputs_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    is_cpu = jax.default_backend() == "cpu"
    for key, va in a.items():
        vb = b[key]
        if isinstance(va, dict):
            _assert_outputs_equal(va, vb)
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
        params, kw = _mode_kwargs(mode)
        out1, _ = _count_compiles(lambda: simulate_lif_edge(params, **kw))
        out2, c2 = _count_compiles(lambda: simulate_lif_edge(params, **kw))
        out3, c3 = _count_compiles(lambda: simulate_lif_edge(params, **kw))
    finally:
        jax.config.update("jax_enable_compilation_cache", prev)

    assert c2 == 0, f"expected 0 compiles on run 2 ({mode}), got {c2}"
    assert c3 == 0, f"expected 0 compiles on run 3 ({mode}), got {c3}"
    _assert_outputs_equal(out1, out2)
    _assert_outputs_equal(out1, out3)


def test_simulate_lif_edge_changed_arrays_params_and_rules_never_hit_stale_cache():
    """Changing dynamic arrays, scalars, rule params, or rules never replays stale values."""
    prev = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    try:
        params, edges, _, _, n, n_steps = _fixture()
        base_kw = dict(
            n_steps=n_steps,
            dt_ms=0.5,
            I_ext_pA=jnp.full((n,), 4.0, dtype=jnp.float32),
            record_v=True,
            **edges,
        )
        out_a, _ = _count_compiles(lambda: simulate_lif_edge(params, **base_kw))
        assert bool(np.any(np.asarray(out_a["spikes"]))), "fixture must spike so weights/rules act"

        # Different I_ext_pA -> 0 extra compiles, distinct output.
        out_i, c_i = _count_compiles(
            lambda: simulate_lif_edge(
                params, **{**base_kw, "I_ext_pA": jnp.full((n,), 2.0, dtype=jnp.float32)}
            )
        )
        assert c_i == 0
        assert not np.array_equal(np.asarray(out_a["V_mV"]), np.asarray(out_i["V_mV"]))

        # Different edge_weight -> 0 extra compiles, distinct output.
        edges_w = {**edges, "edge_weight": edges["edge_weight"] * np.float32(2.5)}
        out_w, c_w = _count_compiles(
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
        out_p, c_p = _count_compiles(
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
        out_s1, _ = _count_compiles(lambda: simulate_lif_edge(params_s1, **base_kw))
        out_s2, c_s2 = _count_compiles(lambda: simulate_lif_edge(params_s2, **base_kw))
        assert c_s2 == 0
        assert not np.array_equal(np.asarray(out_s1["V_mV"]), np.asarray(out_s2["V_mV"]))

        # Different feed_current / feed_arrivals -> 0 extra compiles, distinct output.
        f_cur1 = jnp.full((n_steps, n), 1.0, dtype=jnp.float32)
        f_cur2 = jnp.full((n_steps, n), 3.0, dtype=jnp.float32)
        f_arr = jnp.ones((n_steps, n), dtype=jnp.float32)
        out_f1, _ = _count_compiles(
            lambda: simulate_lif_edge(params, feed_current=f_cur1, feed_arrivals=f_arr, **base_kw)
        )
        out_f2, c_f2 = _count_compiles(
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
        out_g1, _ = _count_compiles(
            lambda: simulate_lif_edge(
                params, local_inhibition_rounds=1, local_inhibition_groups=grp1, **base_kw
            )
        )
        out_g2, c_g2 = _count_compiles(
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
        out_ep1, _ = _count_compiles(
            lambda: simulate_lif_edge(
                params,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=ephaptic_rule_params(kern1, alpha=0.05, v_rest=0.0),
                **base_kw,
            )
        )
        out_ep2, c_ep2 = _count_compiles(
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
        out_sc1, _ = _count_compiles(
            lambda: simulate_lif_edge(
                params, hdp_rule=tr_name, hdp_rule_params={"scale": jnp.float32(0.1)}, **base_kw
            )
        )
        out_sc2, c_sc2 = _count_compiles(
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
    params, edges, _, _, n, _ = _fixture(n=8, n_steps=25)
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
    _assert_outputs_equal(ref, after)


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
    _assert_outputs_equal(out64, out64_b)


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
    got, c_got = _count_compiles(lambda: simulate_lif_edge(net_params, **kw))
    _assert_outputs_equal(ref, got)
    assert c_got == 0
