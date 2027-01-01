"""Regression tests for shared compile cache on event, homeostatic, and HDP routes."""

from __future__ import annotations

import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jf
from jaxfne import compilation_registry
from jaxfne._model import Model
from jaxfne._model_simulate import _SHARED_COMPILED_CACHE, _clear_shared_compiled_cache


def _compiled_elsewhere_warnings(
    caught: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning)
        and "was compiled again for another Model" in str(w.message)
    ]


def _base_model(n: int = 24) -> Model:
    cfg = (
        jf.build_laminar_column(n=n, ei_profile="canonical")
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m", "source"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    return jf.construct(cfg)


def _variant_models(n_variants: int = 4, n: int = 24) -> list[Model]:
    base = _base_model(n=n)
    em_base = base.params["emitter"]
    ed_base = base.params["edge_list"]
    models: list[Model] = []
    for idx in range(n_variants):
        scale = 1.0 + 0.5 * idx
        em_mod = replace(
            em_base,
            drive=em_base.drive + jnp.asarray(1.5 * idx, dtype=em_base.drive.dtype),
            source_scale=em_base.source_scale * jnp.asarray(1.0 + 0.25 * idx, dtype=em_base.source_scale.dtype),
        )
        ed_mod = replace(
            ed_base,
            weight=ed_base.weight * jnp.asarray(scale, dtype=ed_base.weight.dtype),
        )
        models.append(
            Model(
                cfg=base.cfg,
                params={**base.params, "emitter": em_mod, "edge_list": ed_mod},
                static=dict(base.static),
            )
        )
    return models


@pytest.mark.parametrize(
    "case,cache_prefix,rt_kwargs",
    [
        (
            "event",
            "simulate_recurrent_event",
            {"recurrent_backend": "edge_list", "edge_delivery": "event"},
        ),
        (
            "homeostatic",
            "simulate_homeostatic",
            {
                "recurrent_backend": "edge_list",
                "enable_homeostasis": True,
                "homeostasis_params": {"k_gain": 1.0, "r_star": 0.05},
            },
        ),
        (
            "homeostatic_plastic",
            "simulate_homeostatic",
            {
                "recurrent_backend": "edge_list",
                "enable_homeostasis": True,
                "homeostasis_params": {"k_gain": 1.0, "r_star": 0.05, "eta": 0.01},
            },
        ),
        (
            "homeostatic_size_scaled",
            "simulate_homeostatic",
            {
                "recurrent_backend": "edge_list",
                "enable_homeostasis": True,
                "homeostasis_params": {
                    "k_gain": 1.0,
                    "r_star": 0.05,
                    "k_gain_size_scaled": True,
                },
            },
        ),
        (
            "hdp_builtin",
            "simulate_hdp",
            {
                "recurrent_backend": "edge_list",
                "enable_hdp": True,
                "hdp_params": {
                    "alpha": 0.05,
                    "gamma": 0.5,
                    "K_ctrl": 0.15,
                    "K_HDP": 0.02,
                    "tau_0_ms": 10.0,
                },
            },
        ),
        (
            "hdp_registered",
            "simulate_hdp",
            {
                "recurrent_backend": "edge_list",
                "enable_hdp": True,
                "hdp_params": {
                    "hdp_rule": "synthetic_presyn_gain",
                    "hdp_rule_params": {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0},
                },
            },
        ),
    ],
)
def test_multi_model_uses_shared_compile_cache_zero_warnings_and_parity(
    case: str, cache_prefix: str, rt_kwargs: dict
):
    models = _variant_models(n_variants=4, n=24)
    rt_jit = jf.RuntimeConfig(jit=True, recompilation_guard="warning", **rt_kwargs)
    rt_eager = jf.RuntimeConfig(jit=False, **rt_kwargs)
    sim_jit = jf.Simulation(duration_ms=20.0, dt_ms=0.5, seed=0, runtime=rt_jit)
    sim_eager = jf.Simulation(duration_ms=20.0, dt_ms=0.5, seed=0, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [m.simulate(sim_jit) for m in models]

    again = _compiled_elsewhere_warnings(caught)
    assert len(again) == 0, (
        f"Expected 0 compiled_elsewhere warnings for {case}, "
        f"got {len(again)}: {[str(w.message) for w in again]}"
    )

    shared = [
        k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == cache_prefix
    ]
    assert len(shared) == 1, (
        f"Expected 1 shared {cache_prefix} entry for 4 distinct models ({case}), got {len(shared)}"
    )

    refs = [m.simulate(sim_eager) for m in models]
    for out, ref, m in zip(outs, refs, models):
        assert out.metadata["runtime"]["jit"] is True
        assert any(k[0] == cache_prefix for k in m._compiled_cache)
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out.spikes), np.asarray(ref.spikes))

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i].V_m), np.asarray(outs[j].V_m))

    if cache_prefix == "simulate_homeostatic":
        diags_j = [np.asarray(m.last_homeostasis_diagnostics()["g_bias"]) for m in models]
        for i in range(len(diags_j)):
            for j in range(i + 1, len(diags_j)):
                assert not np.array_equal(diags_j[i], diags_j[j])
    elif cache_prefix == "simulate_hdp":
        diags_h = [np.asarray(m.last_hdp_diagnostics()["H_trace"]) for m in models]
        assert any(not np.array_equal(diags_h[i], diags_h[j]) for i in range(len(diags_h)) for j in range(i + 1, len(diags_h)))


def test_hdp_shared_cache_passes_initial_state_as_traced_args():
    base = _base_model(n=24)
    n_edges = int(base.params["edge_list"].n_edges)
    models = []
    for idx in range(4):
        models.append(
            Model(
                cfg=base.cfg,
                params={
                    **base.params,
                    "hdp_initial_H": jnp.full((24,), 1.0 + 0.25 * idx, dtype=jnp.float32),
                    "hdp_initial_w": jnp.full((n_edges,), 0.2 + 0.1 * idx, dtype=jnp.float32),
                },
                static=dict(base.static),
            )
        )
    hp = {"alpha": 0.05, "gamma": 0.5, "K_ctrl": 0.15, "K_HDP": 0.02, "tau_0_ms": 10.0}
    sim_jit = jf.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        seed=0,
        runtime=jf.RuntimeConfig(
            recurrent_backend="edge_list",
            jit=True,
            recompilation_guard="exception",
            enable_hdp=True,
            hdp_params=hp,
        ),
    )
    sim_eager = jf.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        seed=0,
        runtime=jf.RuntimeConfig(
            recurrent_backend="edge_list",
            jit=False,
            enable_hdp=True,
            hdp_params=hp,
        ),
    )
    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [m.simulate(sim_jit) for m in models]
    assert _compiled_elsewhere_warnings(caught) == []
    shared = [k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_hdp"]
    assert len(shared) == 1

    h_finals = [np.asarray(m.last_hdp_diagnostics()["H_final"]) for m in models]
    for i in range(len(h_finals)):
        for j in range(i + 1, len(h_finals)):
            assert not np.array_equal(h_finals[i], h_finals[j])

    for out, m in zip(outs, models):
        ref = m.simulate(sim_eager)
        np.testing.assert_allclose(np.asarray(out.V_m), np.asarray(ref.V_m), rtol=1e-5, atol=1e-5)


def test_hdp_shared_cache_separates_emitter_labels():
    base = _base_model(n=24)
    em_a = base.params["emitter"]
    em_b = replace(em_a, labels=("E",) * 24)
    m_a = base
    m_b = Model(cfg=base.cfg, params={**base.params, "emitter": em_b}, static=dict(base.static))
    hp = {
        "alpha": 0.0,
        "beta": 0.05,
        "K_HDP": 0.0,
        "tau_0_ms": 20.0,
        "size_scale_by_cell_type": {"E": 2.0, "PV": 1.0, "SST": 1.0, "VIP": 1.0},
    }
    sim_jit = jf.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        seed=0,
        runtime=jf.RuntimeConfig(
            recurrent_backend="edge_list",
            jit=True,
            recompilation_guard="exception",
            enable_hdp=True,
            hdp_params=hp,
        ),
    )
    sim_eager = jf.Simulation(
        duration_ms=20.0,
        dt_ms=0.5,
        seed=0,
        runtime=jf.RuntimeConfig(
            recurrent_backend="edge_list",
            jit=False,
            enable_hdp=True,
            hdp_params=hp,
        ),
    )
    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    m_a.simulate(sim_jit)
    h_a = np.asarray(m_a.last_hdp_diagnostics()["H_final"]).copy()
    m_b.simulate(sim_jit)
    h_b = np.asarray(m_b.last_hdp_diagnostics()["H_final"]).copy()

    m_a.simulate(sim_eager)
    ref_a = np.asarray(m_a.last_hdp_diagnostics()["H_final"]).copy()
    m_b.simulate(sim_eager)
    ref_b = np.asarray(m_b.last_hdp_diagnostics()["H_final"]).copy()

    assert not np.array_equal(h_a, h_b)
    np.testing.assert_allclose(h_a, ref_a, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(h_b, ref_b, rtol=1e-5, atol=1e-5)


def test_shared_cache_private_copy_guards_inplace_mutation():
    base = _base_model(n=24)
    noise = np.full((24,), 0.2, dtype=np.float32)
    r_star = np.full((24,), 0.05, dtype=np.float32)
    rule_params = {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0}
    cases = [
        (
            "event",
            lambda: jf.RuntimeConfig(
                recurrent_backend="edge_list",
                jit=True,
                edge_delivery="event",
                hdp_params={"noise_scale": noise},
            ),
            lambda: noise.__setitem__(slice(None), 0.9),
            lambda: jf.RuntimeConfig(
                recurrent_backend="edge_list",
                jit=True,
                edge_delivery="event",
                hdp_params={"noise_scale": np.full((24,), 0.2, dtype=np.float32)},
            ),
        ),
        (
            "homeo",
            lambda: jf.RuntimeConfig(
                recurrent_backend="edge_list",
                jit=True,
                enable_homeostasis=True,
                homeostasis_params={"k_gain": 1.0, "r_star": r_star, "noise_scale": 0.2},
            ),
            lambda: r_star.__setitem__(slice(None), 0.5),
            lambda: jf.RuntimeConfig(
                recurrent_backend="edge_list",
                jit=True,
                enable_homeostasis=True,
                homeostasis_params={
                    "k_gain": 1.0,
                    "r_star": np.full((24,), 0.05, dtype=np.float32),
                    "noise_scale": 0.2,
                },
            ),
        ),
        (
            "hdp",
            lambda: jf.RuntimeConfig(
                recurrent_backend="edge_list",
                jit=True,
                enable_hdp=True,
                hdp_params={
                    "hdp_rule": "synthetic_presyn_gain",
                    "hdp_rule_params": rule_params,
                    "noise_scale": 0.2,
                },
            ),
            lambda: rule_params.update(k_h=0.5, k_w=5.0),
            lambda: jf.RuntimeConfig(
                recurrent_backend="edge_list",
                jit=True,
                enable_hdp=True,
                hdp_params={
                    "hdp_rule": "synthetic_presyn_gain",
                    "hdp_rule_params": {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0},
                    "noise_scale": 0.2,
                },
            ),
        ),
    ]
    for name, make_rt, mutate, make_fresh in cases:
        _clear_shared_compiled_cache()
        ref = np.asarray(
            jf.simulate(base, duration_ms=20.0, dt_ms=0.5, seed=3, runtime=make_fresh()).V_m
        )
        _clear_shared_compiled_cache()
        rt = make_rt()
        first = np.asarray(jf.simulate(base, duration_ms=20.0, dt_ms=0.5, seed=3, runtime=rt).V_m)
        mutate()
        edited = np.asarray(jf.simulate(base, duration_ms=20.0, dt_ms=0.5, seed=3, runtime=rt).V_m)
        assert not np.array_equal(first, edited), f"{name}: mutation must change output"
        jax.clear_caches()
        again = np.asarray(
            jf.simulate(base, duration_ms=20.0, dt_ms=0.5, seed=3, runtime=make_fresh()).V_m
        )
        np.testing.assert_array_equal(again, ref)
