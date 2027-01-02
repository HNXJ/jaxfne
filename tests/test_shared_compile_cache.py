"""Tests of shared compile cache, merged from 3 files; each part starts with its old file name."""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jf
import jaxfne as jtfne
from jaxfne import compilation_registry
from jaxfne import neuronal_tensor as nt
from jaxfne._model import Model
from jaxfne._model_simulate import (
    _SHARED_COMPILED_CACHE,
    _clear_shared_compiled_cache,
    _simulate_param_dict_candidate_batch_arrays,
    simulate_adex_seed_batch,
    simulate_lif_seed_batch,
)
from jaxfne.emitters_lif import LIFNetworkParams
from jaxfne.fields.proxy import project_laminar_sources

# --- batch_shared_compile_cache_b61 ---
# Regression tests for shared compile cache across batched simulation routes.


def _compiled_elsewhere_warnings(
    caught: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning)
        and "was compiled again for another Model" in str(w.message)
    ]


def _base_edge_model(n: int = 16) -> Model:
    cfg = (
        jtfne.build_laminar_column(n=n, ei_profile="canonical")
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m", "source"], n_contacts=8)
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    return jtfne.construct(cfg)


def _variant_edge_models(n_variants: int = 4, n: int = 16) -> list[Model]:
    base = _base_edge_model(n=n)
    em_base = base.params["emitter"]
    ed_base = base.params["edge_list"]
    pos_base = base.params.get("positions")
    models: list[Model] = []
    for idx in range(n_variants):
        scale = 1.0 + 0.5 * idx
        em_mod = replace(
            em_base,
            drive=em_base.drive + jnp.asarray(1.5 * idx, dtype=em_base.drive.dtype),
            source_scale=em_base.source_scale
            * jnp.asarray(1.0 + 0.25 * idx, dtype=em_base.source_scale.dtype),
        )
        ed_mod = replace(
            ed_base,
            weight=ed_base.weight * jnp.asarray(scale, dtype=ed_base.weight.dtype),
        )
        params = {**base.params, "emitter": em_mod, "edge_list": ed_mod}
        if pos_base is not None:
            params["positions"] = pos_base + jnp.asarray(0.01 * idx, dtype=pos_base.dtype)
        models.append(Model(cfg=base.cfg, params=params, static=dict(base.static)))
    return models


def _variant_edge_zero_delay_models(n_variants: int = 4, n: int = 16) -> list[Model]:
    models = _variant_edge_models(n_variants=n_variants, n=n)
    out: list[Model] = []
    for m in models:
        em = m.params["emitter"]
        ed = m.params["edge_list"]
        # Zero-delay placeholder-W edge_list is the eligible sparse candidate-batch contract.
        em_z = replace(em, W=jnp.zeros((0, 0), dtype=em.W.dtype))
        ed_z = replace(ed, delay_steps=jnp.zeros_like(ed.delay_steps))
        out.append(
            Model(cfg=m.cfg, params={**m.params, "emitter": em_z, "edge_list": ed_z}, static=dict(m.static))
        )
    return out


def _variant_dense_models(n_variants: int = 4, n: int = 8) -> list[Model]:
    cfg = (
        jtfne.configuration()
        .network(name="dense_batch", kind="isolated_neuron", n=n, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="p", modes=["spikes", "V_m", "source"], n_contacts=8)
    )
    base = jtfne.construct(cfg)
    em_base = base.params["emitter"]
    pos_base = base.params.get("positions")
    models: list[Model] = []
    for idx in range(n_variants):
        w_base = em_base.W
        w_mod = w_base + jnp.asarray(0.05 * (idx + 1), dtype=w_base.dtype)
        em_mod = replace(
            em_base,
            W=w_mod,
            drive=em_base.drive + jnp.asarray(2.0 * (idx + 1), dtype=em_base.drive.dtype),
            source_scale=em_base.source_scale
            * jnp.asarray(1.0 + 0.3 * idx, dtype=em_base.source_scale.dtype),
        )
        params = {**base.params, "emitter": em_mod}
        if pos_base is not None:
            params["positions"] = pos_base + jnp.asarray(0.01 * idx, dtype=pos_base.dtype)
        models.append(Model(cfg=base.cfg, params=params, static=dict(base.static)))
    return models


def _variant_adex_models(n_variants: int = 4, n_neurons: int = 8) -> list[Model]:
    cfg = (
        jtfne.Configuration()
        .network(name="adex_batch", n=n_neurons, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex", adex_decay="exp")
        .runtime(seed=0)
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
        .connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            mechanism="AMPA",
            weight=0.4,
            probability=1.0,
            delay_ms=1.0,
        )
    )
    base = jtfne.construct(cfg)
    em_base = base.params["emitter"]
    st_base = base.static["adex"]
    w_base = np.asarray(st_base["weight_nS"], dtype=np.float64)
    models: list[Model] = []
    for idx in range(n_variants):
        st_mod = {
            **st_base,
            "weight_nS": (w_base * (1.0 + 0.75 * idx)).copy(),
            "triple_drive_pA": (
                np.linspace(450.0, 650.0, n_neurons, dtype=np.float64) + 80.0 * idx
            ).copy(),
        }
        em_mod = em_base._replace(
            C_pF=em_base.C_pF + jnp.asarray(10.0 * idx, dtype=em_base.C_pF.dtype),
            EL_mV=em_base.EL_mV + jnp.asarray(0.5 * idx, dtype=em_base.EL_mV.dtype),
        )
        models.append(
            Model(
                cfg=base.cfg,
                params={**base.params, "emitter": em_mod},
                static={**base.static, "adex": st_mod},
            )
        )
    return models


def _variant_lif_models(
    n_variants: int = 4,
    n_e: int = 8,
    n_i: int = 4,
    *,
    local_inhibition: list[dict] | None = None,
) -> list[Model]:
    n = n_e + n_i
    conns = [
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="E",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="E",
            target_layer="L4",
            target_neuron_type="PV",
            mechanism="AMPA",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
        nt.InterConnection(
            source_layer="L4",
            source_neuron_type="PV",
            target_layer="L4",
            target_neuron_type="E",
            mechanism="GABA_A",
            static=nt.StaticParams(dT_ms=1.0),
            delay_ms=1.0,
        ),
    ]
    tensor = nt.NeuronalTensor(
        name="lif-batch-shared-test",
        areas=[
            nt.Area(
                name="V1",
                layers=[
                    nt.Layer(
                        name="L4",
                        n_neurons=n,
                        neuron_types=[
                            nt.NeuronType.make("E"),
                            nt.NeuronType.make("PV"),
                        ],
                    )
                ],
                inter_connections=conns,
            )
        ],
    )
    base = jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, dt_ms=0.5, duration_ms=10.0, emitter="lif"),
    )
    em_base = base.params["emitter"]
    assert isinstance(em_base, LIFNetworkParams)
    from jaxfne._edge_class_storage import materialize_edge_list_arrays

    ed_base = base.params["edge_list"]
    if ed_base.weight_storage != "per_edge":
        ed_base = materialize_edge_list_arrays(
            ed_base, presynaptic_sign=np.asarray(em_base.sign, dtype=float)
        )
    static = dict(base.static)
    if local_inhibition is not None:
        lif_static = dict(static.get("lif", {}))
        lif_static["local_inhibition"] = list(local_inhibition)
        lif_static["local_inhibition_group_of_neuron"] = [0] * n
        static["lif"] = lif_static
    models: list[Model] = []
    for idx in range(n_variants):
        drive_vec = jnp.linspace(1.7, 3.0, n, dtype=em_base.drive.dtype) + jnp.asarray(
            0.35 * idx, dtype=em_base.drive.dtype
        )
        em_mod = replace(em_base, drive=drive_vec)
        ed_mod = replace(
            ed_base,
            weight=ed_base.weight * jnp.asarray(1.0 + 0.3 * idx, dtype=ed_base.weight.dtype),
        )
        models.append(
            Model(
                cfg=base.cfg,
                params={**base.params, "emitter": em_mod, "edge_list": ed_mod},
                static=dict(static),
            )
        )
    return models


@pytest.mark.parametrize(
    "case,rt_kwargs",
    [
        ("dense", {"recurrent_backend": "dense"}),
        ("edge_list", {"recurrent_backend": "edge_list"}),
        (
            "edge_list_receptor",
            {"recurrent_backend": "edge_list", "synaptic_kernel": "receptor_exponential"},
        ),
        (
            "homeostatic",
            {
                "recurrent_backend": "edge_list",
                "enable_homeostasis": True,
                "homeostasis_params": {"k_gain": 1.0, "r_star": 0.05},
            },
        ),
        (
            "homeostatic_size_scaled",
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
def test_simulate_batch_shared_cache_across_models(case: str, rt_kwargs: dict):
    models = _variant_dense_models(4, n=8) if case == "dense" else _variant_edge_models(4, n=16)
    rt_jit = jtfne.RuntimeConfig(
        jit=True, vmap=True, recompilation_guard="exception", **rt_kwargs
    )
    rt_eager = jtfne.RuntimeConfig(jit=False, vmap=True, **rt_kwargs)
    sim_jit = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=1, runtime=rt_jit)
    sim_eager = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=1, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [m.simulate_batch(sim_jit, n_seeds=2) for m in models]

    assert _compiled_elsewhere_warnings(caught) == []
    shared = [
        k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_batch"
    ]
    assert len(shared) == 1, f"Expected 1 shared simulate_batch entry for {case}, got {len(shared)}"

    refs = [m.simulate_batch(sim_eager, n_seeds=2) for m in models]
    for out, ref, m in zip(outs, refs, models):
        assert any(k[0] == "simulate_batch" for k in m._compiled_cache)
        np.testing.assert_allclose(np.asarray(out["V_m"]), np.asarray(ref["V_m"]), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out["spikes"]), np.asarray(ref["spikes"]))
        np.testing.assert_allclose(
            np.asarray(out["sources"]), np.asarray(ref["sources"]), rtol=1e-5, atol=1e-5
        )

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i]["V_m"]), np.asarray(outs[j]["V_m"]))

    _clear_shared_compiled_cache()
    with pytest.raises(ValueError, match="compiled 2 times"):
        models[0].simulate_batch(sim_jit, n_seeds=2)


@pytest.mark.parametrize("with_poisson", [False, True])
def test_simulate_adex_seed_batch_shared_cache_across_models(with_poisson: bool):
    models = _variant_adex_models(4, n_neurons=8)
    rt = jtfne.RuntimeConfig(
        jit=True, vmap=False, recurrent_backend="edge_list", recompilation_guard="exception"
    )
    drive = (
        {
            "rate_hz": 200.0,
            "n_sources": 5,
            "weight_nS": 0.5,
            "mechanism": "AMPA",
            "target_cell_types": ["E"],
            "delay_ms": 0.5,
            "seed": 0,
        }
        if with_poisson
        else None
    )
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=rt, poisson_drive=drive)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [simulate_adex_seed_batch(m, sim, [1, 2]) for m in models]

    assert _compiled_elsewhere_warnings(caught) == []
    shared = [
        k
        for k in _SHARED_COMPILED_CACHE
        if isinstance(k, tuple) and k and k[0] == "simulate_adex_seed_batch"
    ]
    assert len(shared) == 1

    # Fresh isolated compile per model verifies zero stale closures.
    for out, m in zip(outs, models):
        assert any(k[0] == "simulate_adex_seed_batch" for k in m._compiled_cache)
        compilation_registry.reset()
        fresh_model = Model(cfg=m.cfg, params=dict(m.params), static=dict(m.static))
        ref = simulate_adex_seed_batch(fresh_model, sim, [1, 2])
        np.testing.assert_allclose(np.asarray(out["V_m"]), np.asarray(ref["V_m"]), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out["spikes"]), np.asarray(ref["spikes"]))

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i]["V_m"]), np.asarray(outs[j]["V_m"]))

    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    simulate_adex_seed_batch(models[0], sim, [1, 2])
    _clear_shared_compiled_cache()
    with pytest.raises(ValueError, match="compiled 2 times"):
        simulate_adex_seed_batch(models[1], sim, [1, 2])


@pytest.mark.parametrize(
    "with_poisson,local_inhibition",
    [
        (False, None),
        (True, None),
        (False, [{"order": "ascending", "rounds": 2, "resolution": "whole_step"}]),
    ],
)
def test_simulate_lif_seed_batch_shared_cache_across_models(
    with_poisson: bool, local_inhibition: list[dict] | None
):
    models = _variant_lif_models(4, local_inhibition=local_inhibition)
    rt = jtfne.RuntimeConfig(
        jit=True, vmap=False, recurrent_backend="edge_list", recompilation_guard="exception"
    )
    drive = {"rate_hz": 120.0, "amplitude": 1.5} if with_poisson else None
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, runtime=rt, poisson_drive=drive)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [simulate_lif_seed_batch(m, sim, [11, 12]) for m in models]

    assert _compiled_elsewhere_warnings(caught) == []
    shared = [
        k
        for k in _SHARED_COMPILED_CACHE
        if isinstance(k, tuple) and k and k[0] == "simulate_lif_seed_batch"
    ]
    assert len(shared) == 1

    for out, m in zip(outs, models):
        assert any(k[0] == "simulate_lif_seed_batch" for k in m._compiled_cache)
        compilation_registry.reset()
        fresh_model = Model(cfg=m.cfg, params=dict(m.params), static=dict(m.static))
        ref = simulate_lif_seed_batch(fresh_model, sim, [11, 12])
        np.testing.assert_allclose(np.asarray(out["V_m"]), np.asarray(ref["V_m"]), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out["spikes"]), np.asarray(ref["spikes"]))

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i]["V_m"]), np.asarray(outs[j]["V_m"]))

    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    simulate_lif_seed_batch(models[0], sim, [11, 12])
    _clear_shared_compiled_cache()
    with pytest.raises(ValueError, match="compiled 2 times"):
        simulate_lif_seed_batch(models[1], sim, [11, 12])


def test_simulate_lif_candidate_batch_shared_cache_across_models():
    models = _variant_lif_models(4)
    rt = jtfne.RuntimeConfig(
        jit=True, vmap=False, recurrent_backend="edge_list", recompilation_guard="exception"
    )
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=0, runtime=rt)
    values_b = {"drive_gain": [0.9, 1.1], "synaptic_gain": [0.8, 1.2]}

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [
            _simulate_param_dict_candidate_batch_arrays(
                m, sim, ("drive_gain", "synaptic_gain"), values_b, [0, 1], record_v=True
            )
            for m in models
        ]

    assert _compiled_elsewhere_warnings(caught) == []
    shared = [
        k
        for k in _SHARED_COMPILED_CACHE
        if isinstance(k, tuple) and k and k[0] == "simulate_lif_param_dict_candidate_batch"
    ]
    assert len(shared) == 1

    for out, m in zip(outs, models):
        assert out is not None
        assert any(k[0] == "simulate_lif_param_dict_candidate_batch" for k in m._compiled_cache)
        compilation_registry.reset()
        fresh_model = Model(cfg=m.cfg, params=dict(m.params), static=dict(m.static))
        ref = _simulate_param_dict_candidate_batch_arrays(
            fresh_model, sim, ("drive_gain", "synaptic_gain"), values_b, [0, 1], record_v=True
        )
        assert ref is not None
        np.testing.assert_allclose(np.asarray(out[1]), np.asarray(ref[1]), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out[2]), np.asarray(ref[2]))

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i][1]), np.asarray(outs[j][1]))

    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    _simulate_param_dict_candidate_batch_arrays(
        models[0], sim, ("drive_gain", "synaptic_gain"), values_b, [0, 1], record_v=True
    )
    _clear_shared_compiled_cache()
    with pytest.raises(ValueError, match="compiled 2 times"):
        _simulate_param_dict_candidate_batch_arrays(
            models[1], sim, ("drive_gain", "synaptic_gain"), values_b, [0, 1], record_v=True
        )


@pytest.mark.parametrize(
    "use_edge_list,record_fields",
    [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ],
)
def test_simulate_param_dict_candidate_batch_shared_cache_across_models(
    use_edge_list: bool, record_fields: bool
):
    models = (
        _variant_edge_zero_delay_models(4, n=16)
        if use_edge_list
        else _variant_dense_models(4, n=8)
    )
    rt = jtfne.RuntimeConfig(
        jit=True,
        recurrent_backend="edge_list" if use_edge_list else "dense",
        recompilation_guard="exception",
    )
    sim = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=0,
        runtime=rt,
        record_sources=True,
        record_fields=record_fields,
    )
    values_b = {"drive_gain": [0.9, 1.15], "source_scale": [0.8, 1.3]}

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [
            _simulate_param_dict_candidate_batch_arrays(
                m, sim, ("drive_gain", "source_scale"), values_b, [1, 2]
            )
            for m in models
        ]

    assert _compiled_elsewhere_warnings(caught) == []
    shared = [
        k
        for k in _SHARED_COMPILED_CACHE
        if isinstance(k, tuple) and k and k[0] == "simulate_param_dict_candidate_batch"
    ]
    assert len(shared) == 1

    for out, m in zip(outs, models):
        assert out is not None
        assert any(k[0] == "simulate_param_dict_candidate_batch" for k in m._compiled_cache)
        compilation_registry.reset()
        fresh_model = Model(cfg=m.cfg, params=dict(m.params), static=dict(m.static))
        ref = _simulate_param_dict_candidate_batch_arrays(
            fresh_model, sim, ("drive_gain", "source_scale"), values_b, [1, 2]
        )
        assert ref is not None
        np.testing.assert_allclose(np.asarray(out[1]), np.asarray(ref[1]), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(out[2]), np.asarray(ref[2]))
        np.testing.assert_allclose(np.asarray(out[3]), np.asarray(ref[3]), rtol=1e-5, atol=1e-5)
        if record_fields:
            assert out[4] is not None and ref[4] is not None
            np.testing.assert_allclose(
                np.asarray(out[4].lfp_proxy),
                np.asarray(ref[4].lfp_proxy),
                rtol=1e-5,
                atol=1e-5,
            )

    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            assert not np.array_equal(np.asarray(outs[i][1]), np.asarray(outs[j][1]))
            if record_fields:
                assert not np.array_equal(
                    np.asarray(outs[i][4].lfp_proxy), np.asarray(outs[j][4].lfp_proxy)
                )

    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    _simulate_param_dict_candidate_batch_arrays(
        models[0], sim, ("drive_gain", "source_scale"), values_b, [1, 2]
    )
    _clear_shared_compiled_cache()
    with pytest.raises(ValueError, match="compiled 2 times"):
        _simulate_param_dict_candidate_batch_arrays(
            models[1], sim, ("drive_gain", "source_scale"), values_b, [1, 2]
        )


def test_static_input_changes_key_distinct_shared_entries():
    """Distinct closed-over static values (AdEx edge topology, candidate col_h) get distinct keys."""
    adex_a, adex_b = _variant_adex_models(2, n_neurons=8)
    st_b = dict(adex_b.static["adex"])
    pre_mod = np.asarray(st_b["pre"]).copy()
    pre_mod[0] = (pre_mod[0] + 1) % 8
    st_b["pre"] = pre_mod
    adex_b = Model(cfg=adex_b.cfg, params=dict(adex_b.params), static={**adex_b.static, "adex": st_b})

    rt_adex = jtfne.RuntimeConfig(
        jit=True, vmap=False, recurrent_backend="edge_list", recompilation_guard="exception"
    )
    sim_adex = jtfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=rt_adex)
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    simulate_adex_seed_batch(adex_a, sim_adex, [1, 2])
    simulate_adex_seed_batch(adex_b, sim_adex, [1, 2])
    adex_keys = [
        k
        for k in _SHARED_COMPILED_CACHE
        if isinstance(k, tuple) and k and k[0] == "simulate_adex_seed_batch"
    ]
    assert len(adex_keys) == 2

    m_a, m_b = _variant_dense_models(2, n=8)
    m_b = Model(
        cfg=m_b.cfg,
        params={**m_b.params, "column_height_mm": 2.5},
        static=dict(m_b.static),
    )
    rt_d = jtfne.RuntimeConfig(jit=True, recurrent_backend="dense", recompilation_guard="exception")
    sim_d = jtfne.Simulation(
        duration_ms=10.0, dt_ms=0.5, seed=0, runtime=rt_d, record_sources=True, record_fields=True
    )
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    _simulate_param_dict_candidate_batch_arrays(
        m_a, sim_d, ("drive_gain",), {"drive_gain": [0.9, 1.1]}, [1, 2]
    )
    _simulate_param_dict_candidate_batch_arrays(
        m_b, sim_d, ("drive_gain",), {"drive_gain": [0.9, 1.1]}, [1, 2]
    )
    cand_keys = [
        k
        for k in _SHARED_COMPILED_CACHE
        if isinstance(k, tuple) and k and k[0] == "simulate_param_dict_candidate_batch"
    ]
    assert len(cand_keys) == 2


def test_simulate_batch_private_copy_isolates_caller_mutation():
    models = _variant_edge_models(2, n=16)
    mask = np.ones(int(models[0].params["edge_list"].weight.shape[0]), dtype=np.float32)
    hdp_params = {
        "hdp_rule": "synthetic_presyn_gain",
        "hdp_rule_params": {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0},
        "plasticity_mask": mask,
    }
    rt = jtfne.RuntimeConfig(
        jit=True,
        vmap=True,
        recurrent_backend="edge_list",
        recompilation_guard="exception",
        enable_hdp=True,
        hdp_params=hdp_params,
    )
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=1, runtime=rt)
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    out_orig = models[0].simulate_batch(sim, n_seeds=2)

    # Mutate caller array after compiling; a fresh key with the original values must still exist,
    # and re-running with mutated mask produces a distinct shared entry without corrupting the first.
    mask[:] = 0.0
    out_mut = models[1].simulate_batch(sim, n_seeds=2)
    shared = [
        k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_batch"
    ]
    assert len(shared) == 2

    mask[:] = 1.0
    out_restored = models[0].simulate_batch(sim, n_seeds=2)
    np.testing.assert_allclose(
        np.asarray(out_restored["V_m"]), np.asarray(out_orig["V_m"]), rtol=1e-6, atol=1e-6
    )
    assert not np.array_equal(np.asarray(out_orig["V_m"]), np.asarray(out_mut["V_m"]))


def test_simulate_batch_per_edge_delays_compile_and_separate_keys():
    """Models with delay_storage='per_edge' resolve concrete delays and key distinct values."""
    base_a, base_b = _variant_edge_models(2, n=16)
    ed_a = base_a.params["edge_list"]
    delays_a = np.zeros(int(ed_a.pre.shape[0]), dtype=np.int32)
    delays_a[0] = 1
    delays_b = delays_a.copy()
    delays_b[0] = 2
    model_a = Model(
        cfg=base_a.cfg,
        params={
            **base_a.params,
            "edge_list": replace(ed_a, delay_steps=jnp.asarray(delays_a), delay_storage="per_edge"),
        },
        static=dict(base_a.static),
    )
    model_b = Model(
        cfg=base_b.cfg,
        params={
            **base_b.params,
            "edge_list": replace(
                base_b.params["edge_list"],
                delay_steps=jnp.asarray(delays_b),
                delay_storage="per_edge",
            ),
        },
        static=dict(base_b.static),
    )
    rt = jtfne.RuntimeConfig(
        jit=True, vmap=True, recurrent_backend="edge_list", recompilation_guard="exception"
    )
    sim = jtfne.Simulation(duration_ms=10.0, dt_ms=0.5, seed=1, runtime=rt)
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    out_a = model_a.simulate_batch(sim, n_seeds=2)
    out_b = model_b.simulate_batch(sim, n_seeds=2)
    shared = [
        k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_batch"
    ]
    assert len(shared) == 2
    assert out_a["V_m"].shape == out_b["V_m"].shape


def test_simulate_adex_seed_batch_zero_delay_shared_cache_across_models():
    """AdEx models with delay-0 edges (intra_step_rounds / edge0_weight_nS) share one compile."""
    cfg = (
        jtfne.Configuration()
        .network(name="adex_delay0_batch", n=8, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex", adex_decay="exp")
        .runtime(seed=0)
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
        .connections(
            name="ee0",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            mechanism="AMPA",
            weight=0.5,
            probability=1.0,
            delay_ms=0.0,
            intra_step_rounds=2,
        )
    )
    base = jtfne.construct(cfg)
    em_base = base.params["emitter"]
    st_base = base.static["adex"]
    w_base = np.asarray(st_base["weight_nS"], dtype=np.float64)
    models: list[Model] = []
    for idx in range(2):
        st_mod = {
            **st_base,
            "weight_nS": (w_base * (1.0 + 3.0 * idx)).copy(),
            "triple_drive_pA": (
                np.linspace(550.0, 750.0, 8, dtype=np.float64) + 120.0 * idx
            ).copy(),
        }
        em_mod = em_base._replace(
            C_pF=em_base.C_pF + jnp.asarray(10.0 * idx, dtype=em_base.C_pF.dtype),
        )
        models.append(
            Model(
                cfg=base.cfg,
                params={**base.params, "emitter": em_mod},
                static={**base.static, "adex": st_mod},
            )
        )
    rt = jtfne.RuntimeConfig(
        jit=True, vmap=False, recurrent_backend="edge_list", recompilation_guard="exception"
    )
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.1, seed=0, runtime=rt)
    compilation_registry.reset()
    compilation_registry.set_mode("exception")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outs = [simulate_adex_seed_batch(m, sim, [1, 2]) for m in models]

    assert _compiled_elsewhere_warnings(caught) == []
    shared = [
        k
        for k in _SHARED_COMPILED_CACHE
        if isinstance(k, tuple) and k and k[0] == "simulate_adex_seed_batch"
    ]
    assert len(shared) == 1
    assert not np.array_equal(np.asarray(outs[0]["V_m"]), np.asarray(outs[1]["V_m"]))

    for out, m in zip(outs, models):
        ref = m.simulate(sim)
        np.testing.assert_allclose(
            np.asarray(out["V_m"][0]), np.asarray(ref.V_m), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_array_equal(np.asarray(out["spikes"][0]), np.asarray(ref.spikes))


# --- final3_shared_compile_cache_b56 ---
# Regression tests for shared compile cache on event, homeostatic, and HDP routes.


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


# --- checkpoint_restore_b49 ---
# Regression tests for Model.checkpoint()/Model.restore() fidelity (B49).


def _column_cfg(*, dtype: str = "float32", height_mm: float | None = None):
    layers = ["uniform_3d"] if height_mm is not None else ["L2/3", "L4", "L5"]
    cfg = (
        jtfne.Configuration()
        .runtime(seed=1, dtype=dtype, duration_ms=10.0, dt_ms=0.5)
        .column(name="c", layers=layers, n=60)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity(p_connect=0.0)
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m", "sources", "fields"])
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .mechanisms(name="ampa", kind="exponential", params={"tau_ms": 2.0, "receptor": "AMPA"})
        .connections(
            name="rec",
            source={},
            target={},
            mechanism="ampa",
            weight=0.03,
            max_in_degree=8,
            spatial_sigma=0.1,
        )
    )
    if height_mm is not None:
        cfg = cfg.uniform3d(height_mm=height_mm)
    return cfg


def _strict_json_loads(text: str):
    def _reject_constant(val: str):
        raise ValueError(f"Non-RFC-8259 JSON constant: {val}")

    return json.loads(text, parse_constant=_reject_constant)


@pytest.mark.x64
def test_x64_compact_tables_preserve_float64_precision(tmp_path):
    cfg = _column_cfg(dtype="float64")
    model = jtfne.construct(cfg)
    el = model.params["edge_list"]
    tau_tbl = jnp.asarray([2.0 + 1e-12, 5.0 - 2e-12], dtype=jnp.float64)
    w_mag = jnp.asarray(0.03 + 1e-12, dtype=jnp.float64)
    w_tbl = jnp.asarray([0.03 + 3e-12, 0.05 - 4e-12], dtype=jnp.float64)
    el_f64 = replace(
        el,
        mechanism_tau_table=tau_tbl,
        weight_magnitude=w_mag,
        mechanism_weight_magnitude_table=w_tbl,
    )
    model = replace(model, params={**model.params, "edge_list": el_f64})

    path = tmp_path / "ck_f64"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg(dtype="float64"))
    rel = restored.params["edge_list"]

    assert rel.mechanism_tau_table.dtype == jnp.float64
    assert rel.weight_magnitude.dtype == jnp.float64
    assert rel.mechanism_weight_magnitude_table.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(rel.mechanism_tau_table), np.asarray(tau_tbl))
    np.testing.assert_array_equal(np.asarray(rel.weight_magnitude), np.asarray(w_mag))
    np.testing.assert_array_equal(
        np.asarray(rel.mechanism_weight_magnitude_table), np.asarray(w_tbl)
    )


@pytest.mark.x64
def test_x64_legacy_json_only_v2_compact_tables_preserve_float64(tmp_path):
    cfg = _column_cfg(dtype="float64")
    model = jtfne.construct(cfg)
    path = tmp_path / "ck_legacy_f64"
    model.checkpoint(str(path))

    tau_vals = [2.0 + 1e-12, 5.0 - 2e-12]
    w_mag_val = 0.03 + 1e-12
    w_tbl_vals = [0.03 + 3e-12, 0.05 - 4e-12]

    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["edge_mechanism_tau_table"] = tau_vals
    meta["edge_weight_magnitude"] = w_mag_val
    meta["edge_mechanism_weight_magnitude_table"] = w_tbl_vals
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Strip any npz compact table arrays so restore exercises the JSON fallback.
    npz_path = path.with_suffix(".npz")
    strip = {
        "edge_mechanism_tau_table",
        "edge_weight_magnitude",
        "edge_mechanism_weight_magnitude_table",
    }
    with np.load(str(npz_path)) as z:
        keep = {k: z[k] for k in z.files if k not in strip}
    np.savez(str(npz_path), **keep)

    assert jax.config.read("jax_enable_x64")
    restored = Model.restore(str(path), _column_cfg(dtype="float64"))
    rel = restored.params["edge_list"]

    assert rel.mechanism_tau_table.dtype == jnp.float64
    assert rel.weight_magnitude.dtype == jnp.float64
    assert rel.mechanism_weight_magnitude_table.dtype == jnp.float64
    np.testing.assert_array_equal(
        np.asarray(rel.mechanism_tau_table), np.asarray(tau_vals, dtype=np.float64)
    )
    np.testing.assert_array_equal(
        np.asarray(rel.weight_magnitude), np.asarray(w_mag_val, dtype=np.float64)
    )
    np.testing.assert_array_equal(
        np.asarray(rel.mechanism_weight_magnitude_table),
        np.asarray(w_tbl_vals, dtype=np.float64),
    )


def test_multi_element_weight_magnitude_roundtrips(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    el = model.params["edge_list"]
    w_mag = jnp.asarray([0.01, 0.02, 0.03], dtype=jnp.float32)
    model = replace(model, params={**model.params, "edge_list": replace(el, weight_magnitude=w_mag)})

    path = tmp_path / "ck_multi_wm"
    model.checkpoint(str(path))
    meta = _strict_json_loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert isinstance(meta["edge_weight_magnitude"], list)
    assert len(meta["edge_weight_magnitude"]) == 3

    restored = Model.restore(str(path), _column_cfg())
    got = restored.params["edge_list"].weight_magnitude
    assert got.shape == (3,)
    assert got.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(got), np.asarray(w_mag))


def test_nonfinite_weight_magnitude_is_strict_json_safe(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    el = model.params["edge_list"]
    w_mag = jnp.asarray([0.01, float("nan"), float("inf")], dtype=jnp.float32)
    model = replace(model, params={**model.params, "edge_list": replace(el, weight_magnitude=w_mag)})

    path = tmp_path / "ck_nonfinite_wm"
    with pytest.warns(UserWarning, match="non-finite"):
        model.checkpoint(str(path))
    meta = _strict_json_loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["edge_weight_magnitude"] == [pytest.approx(0.01), None, None]

    restored = Model.restore(str(path), _column_cfg())
    got = np.asarray(restored.params["edge_list"].weight_magnitude)
    assert got.shape == (3,)
    assert math.isnan(float(got[1]))
    assert math.isinf(float(got[2])) and float(got[2]) > 0.0


def test_scalar_and_len1_weight_magnitude_shapes_preserved(tmp_path):
    cfg = _column_cfg()
    base = jtfne.construct(cfg)
    for shape in ((), (1,)):
        w_mag = jnp.full(shape, 0.04, dtype=jnp.float32)
        el = replace(base.params["edge_list"], weight_magnitude=w_mag)
        model = replace(base, params={**base.params, "edge_list": el})
        path = tmp_path / f"ck_wm_{len(shape)}d"
        model.checkpoint(str(path))
        meta = _strict_json_loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert isinstance(meta["edge_weight_magnitude"], float)
        restored = Model.restore(str(path), _column_cfg())
        got = restored.params["edge_list"].weight_magnitude
        assert got.shape == shape
        np.testing.assert_array_equal(np.asarray(got), np.asarray(w_mag))


@pytest.mark.parametrize("height_mm", [None, 2.4])
def test_column_height_mm_preserved_and_field_matches(tmp_path, height_mm):
    cfg = _column_cfg(height_mm=height_mm)
    model = jtfne.construct(cfg)
    assert "column_height_mm" in model.params
    expected_height = float(model.params["column_height_mm"])

    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    sig_before = model.simulate(sim)
    field_proj_before = project_laminar_sources(
        sources=sig_before.sources,
        positions=model.params["positions"],
        n_contacts=int(model.static.get("n_contacts", 16)),
        column_height_mm=model.params.get("column_height_mm"),
    )

    path = tmp_path / f"ck_h_{height_mm}"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg(height_mm=height_mm))

    assert "column_height_mm" in restored.params
    assert restored.params["column_height_mm"] == expected_height

    sig_after = restored.simulate(sim)
    field_proj_after = project_laminar_sources(
        sources=sig_after.sources,
        positions=restored.params["positions"],
        n_contacts=int(restored.static.get("n_contacts", 16)),
        column_height_mm=restored.params.get("column_height_mm"),
    )
    for attr in ("source_proxy", "phi_e_proxy", "csd_proxy", "lfp_proxy", "kernel"):
        np.testing.assert_array_equal(
            np.asarray(getattr(sig_before.field, attr)),
            np.asarray(getattr(sig_after.field, attr)),
        )
        np.testing.assert_array_equal(
            np.asarray(getattr(field_proj_before, attr)),
            np.asarray(getattr(field_proj_after, attr)),
        )

    # Non-vacuous check: dropping column_height_mm alters the projected field.
    field_proj_dropped = project_laminar_sources(
        sources=sig_before.sources,
        positions=model.params["positions"],
        n_contacts=int(model.static.get("n_contacts", 16)),
        column_height_mm=None,
    )
    assert not np.allclose(
        np.asarray(field_proj_before.source_proxy),
        np.asarray(field_proj_dropped.source_proxy),
    )


def test_hdp_initial_state_preserved_bit_identically(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    n_neurons = model.params["emitter"].n_neurons
    n_edges = model.params["edge_list"].n_edges
    h0 = jnp.linspace(0.5, 1.5, n_neurons, dtype=jnp.float32)
    w0 = jnp.linspace(0.01, 0.05, n_edges, dtype=jnp.float32)
    model = model.with_hdp_initial_state(H0=h0, w0=w0)

    path = tmp_path / "ck_hdp_both"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg())

    assert "hdp_initial_H" in restored.params
    assert "hdp_initial_w" in restored.params
    assert restored.params["hdp_initial_H"].dtype == jnp.float32
    assert restored.params["hdp_initial_w"].dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_H"]), np.asarray(h0))
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_w"]), np.asarray(w0))

    # H0-only does not inject a spurious hdp_initial_w key.
    model_h_only = jtfne.construct(cfg).with_hdp_initial_state(H0=h0)
    path_h = tmp_path / "ck_hdp_h"
    model_h_only.checkpoint(str(path_h))
    restored_h = Model.restore(str(path_h), _column_cfg())
    assert "hdp_initial_H" in restored_h.params
    assert "hdp_initial_w" not in restored_h.params
    np.testing.assert_array_equal(np.asarray(restored_h.params["hdp_initial_H"]), np.asarray(h0))


@pytest.mark.x64
def test_x64_hdp_initial_state_preserved_float64(tmp_path):
    cfg = _column_cfg(dtype="float64")
    model = jtfne.construct(cfg)
    n_neurons = model.params["emitter"].n_neurons
    n_edges = model.params["edge_list"].n_edges
    h0 = jnp.linspace(0.5, 1.5, n_neurons, dtype=jnp.float64) + 1e-12
    w0 = jnp.linspace(0.01, 0.05, n_edges, dtype=jnp.float64) + 2e-12
    model = model.with_hdp_initial_state(H0=h0, w0=w0)

    path = tmp_path / "ck_hdp_f64"
    model.checkpoint(str(path))
    restored = Model.restore(str(path), _column_cfg(dtype="float64"))

    assert restored.params["hdp_initial_H"].dtype == jnp.float64
    assert restored.params["hdp_initial_w"].dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_H"]), np.asarray(h0))
    np.testing.assert_array_equal(np.asarray(restored.params["hdp_initial_w"]), np.asarray(w0))


def test_old_v2_checkpoint_without_optional_keys_restores(tmp_path):
    cfg = _column_cfg()
    model = jtfne.construct(cfg)
    path = tmp_path / "ck_old_v2"
    model.checkpoint(str(path))

    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("column_height_mm", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    npz_path = path.with_suffix(".npz")
    strip = {
        "hdp_initial_H",
        "hdp_initial_w",
        "edge_mechanism_tau_table",
        "edge_weight_magnitude",
        "edge_mechanism_weight_magnitude_table",
    }
    with np.load(str(npz_path)) as z:
        keep = {k: z[k] for k in z.files if k not in strip}
    np.savez(str(npz_path), **keep)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        restored = Model.restore(str(path), _column_cfg())

    assert "column_height_mm" not in restored.params
    assert "hdp_initial_H" not in restored.params
    assert "hdp_initial_w" not in restored.params
