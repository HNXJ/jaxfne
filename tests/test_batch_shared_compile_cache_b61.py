"""Regression tests for shared compile cache across batched simulation routes."""

from __future__ import annotations

import warnings
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import compilation_registry, neuronal_tensor as nt
from jaxfne._model import Model
from jaxfne._model_simulate import (
    _SHARED_COMPILED_CACHE,
    _clear_shared_compiled_cache,
    _simulate_param_dict_candidate_batch_arrays,
    simulate_adex_seed_batch,
    simulate_lif_seed_batch,
)
from jaxfne.emitters_lif import LIFNetworkParams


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
