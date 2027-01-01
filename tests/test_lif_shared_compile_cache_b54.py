"""Regression tests for shared LIF compile cache and LIF safety fixes."""

from __future__ import annotations

import warnings
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import compilation_registry, neuronal_tensor as nt
from jaxfne._model import Model
from jaxfne._model_simulate import _SHARED_COMPILED_CACHE
from jaxfne._model_tune import _dense_recurrent_weight_host
from jaxfne.emitters import materialize_dense_W_from_edge_list
from jaxfne.emitters_lif import LIFNetworkParams


def _lif_model(
    n_e: int = 8,
    n_i: int = 4,
    *,
    drive_mv: float = 2.5,
    local_inhibition: list[dict] | None = None,
) -> Model:
    """Build a spiking two-population E/I LIF model with recurrent edges."""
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
        name="lif-shared-cache-test",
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
    model = jtfne.construct(
        tensor,
        nt.RuntimeConfiguration(seed=0, dt_ms=0.5, duration_ms=20.0, emitter="lif"),
    )
    emitter = model.params["emitter"]
    assert isinstance(emitter, LIFNetworkParams)
    # Heterogeneous supra-threshold drive avoids lockstep clipping at v_min_mV
    # so synaptic_gain changes both trajectories and population spike rates.
    drive_vec = jnp.linspace(float(drive_mv) - 0.8, float(drive_mv) + 0.5, n, dtype=emitter.drive.dtype)
    emitter = replace(emitter, drive=drive_vec)
    params = dict(model.params)
    params["emitter"] = emitter

    from jaxfne._edge_class_storage import materialize_edge_list_arrays

    edges = params["edge_list"]
    if edges.weight_storage != "per_edge":
        params["edge_list"] = materialize_edge_list_arrays(
            edges, presynaptic_sign=np.asarray(emitter.sign, dtype=float)
        )

    static = dict(model.static)
    if local_inhibition is not None:
        lif_static = dict(static.get("lif", {}))
        lif_static["local_inhibition"] = list(local_inhibition)
        lif_static["local_inhibition_group_of_neuron"] = [0] * n
        static["lif"] = lif_static

    return Model(cfg=model.cfg, params=params, static=static)


def _compiled_elsewhere_warnings(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning)
        and "was compiled again for another Model" in str(w.message)
    ]


@pytest.mark.parametrize("parameter", ["drive_gain", "synaptic_gain"])
def test_lif_serial_tune_uses_shared_compile_cache_zero_warnings_and_parity(parameter: str):
    model = _lif_model(n_e=8, n_i=4, drive_mv=2.5)
    assert int(model.params["edge_list"].n_edges) > 0
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="warning")
    sim = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=3, runtime=rt)

    # Non-vacuous check: baseline model spikes.
    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.objective().loss("rate_loss", target=25.0, metric="spike_rate_hz_mean")
    bounds = (0.5, 2.5)

    compilation_registry.reset()
    compilation_registry.set_mode("warning")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_serial = model.tune(
            objective=obj,
            parameter=parameter,
            bounds=bounds,
            steps=6,
            seed=5,
            simulation=sim,
            batch_candidates=False,
        )

    again = _compiled_elsewhere_warnings(caught)
    assert len(again) == 0, (
        f"Expected 0 compiled_elsewhere warnings for serial {parameter} tune, "
        f"got {len(again)}: {[str(w.message) for w in again[:3]]}"
    )

    lif_shared = [k for k in _SHARED_COMPILED_CACHE if isinstance(k, tuple) and k and k[0] == "simulate_lif"]
    assert len(lif_shared) == 1, f"Expected 1 shared simulate_lif entry, got {len(lif_shared)}"

    scores_serial = [h["score"] for h in res_serial.summary["candidate_history"]]
    assert all(s is not None and np.isfinite(s) for s in scores_serial)
    assert len(set(round(float(s), 9) for s in scores_serial)) > 1, "Scores must vary across candidates"

    res_batch = model.tune(
        objective=obj,
        parameter=parameter,
        bounds=bounds,
        steps=6,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )
    scores_batch = [h["score"] for h in res_batch.summary["candidate_history"]]
    assert res_serial.summary["best_parameter_value"] == res_batch.summary["best_parameter_value"]
    assert scores_serial == scores_batch


def test_lif_shared_cache_no_stale_closure_across_weights_drive_and_params():
    base = _lif_model(n_e=8, n_i=4, drive_mv=2.5)
    edges_a = base.params["edge_list"]
    edges_b = replace(edges_a, weight=edges_a.weight * 2.5)
    em_a = base.params["emitter"]
    em_b = replace(em_a, drive=em_a.drive * 1.4, v_thresh_mV=em_a.v_thresh_mV + 0.5)

    model_a = Model(cfg=base.cfg, params={**base.params, "edge_list": edges_a, "emitter": em_a}, static=base.static)
    model_b = Model(cfg=base.cfg, params={**base.params, "edge_list": edges_b, "emitter": em_b}, static=base.static)
    model_w_only = Model(cfg=base.cfg, params={**base.params, "edge_list": edges_b, "emitter": em_a}, static=base.static)

    rt_jit = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True, recompilation_guard="exception")
    rt_eager = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=False)
    sim_jit = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=1, runtime=rt_jit)
    sim_eager = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=1, runtime=rt_eager)

    compilation_registry.reset()
    compilation_registry.set_mode("exception")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_a = model_a.simulate(sim_jit)
        out_w = model_w_only.simulate(sim_jit)
        out_b = model_b.simulate(sim_jit)

    assert _compiled_elsewhere_warnings(caught) == []

    ref_a = model_a.simulate(sim_eager)
    ref_w = model_w_only.simulate(sim_eager)
    ref_b = model_b.simulate(sim_eager)

    np.testing.assert_array_equal(np.asarray(out_a.V_m), np.asarray(ref_a.V_m))
    np.testing.assert_array_equal(np.asarray(out_a.spikes), np.asarray(ref_a.spikes))
    np.testing.assert_array_equal(np.asarray(out_w.V_m), np.asarray(ref_w.V_m))
    np.testing.assert_array_equal(np.asarray(out_w.spikes), np.asarray(ref_w.spikes))
    np.testing.assert_array_equal(np.asarray(out_b.V_m), np.asarray(ref_b.V_m))
    np.testing.assert_array_equal(np.asarray(out_b.spikes), np.asarray(ref_b.spikes))

    assert not np.array_equal(np.asarray(out_a.V_m), np.asarray(out_w.V_m))
    assert not np.array_equal(np.asarray(out_a.V_m), np.asarray(out_b.V_m))
    assert not np.array_equal(np.asarray(out_w.V_m), np.asarray(out_b.V_m))


def test_lif_inhibition_spec_without_rounds_does_not_keyerror():
    from jaxfne._model_simulate import (
        _simulate_lif,
        _simulate_lif_param_dict_candidate_batch_arrays,
    )

    model = _lif_model(
        n_e=8,
        n_i=4,
        drive_mv=2.5,
        local_inhibition=[{"order": "ascending"}],
    )
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=0, runtime=rt)

    with pytest.raises(ValueError, match="cap_groups is set but cap_rounds is None"):
        _simulate_lif(model, sim, rt)

    with pytest.raises(ValueError, match="cap_groups is set but cap_rounds is None"):
        _simulate_lif_param_dict_candidate_batch_arrays(
            model, sim, ("drive_gain",), [[0.8, 1.2]], [0, 0]
        )


def test_dense_recurrent_weight_host_supports_lif_network_params():
    model = _lif_model(n_e=6, n_i=2, drive_mv=2.5)
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    assert isinstance(emitter, LIFNetworkParams)
    assert edges.n_edges > 0

    w_host = _dense_recurrent_weight_host(model)
    expected = np.asarray(
        materialize_dense_W_from_edge_list(
            edges,
            emitter.n_neurons,
            dtype=emitter.drive.dtype,
            presynaptic_sign=emitter.sign,
        ),
        dtype=float,
    )
    assert w_host.shape == (emitter.n_neurons, emitter.n_neurons)
    np.testing.assert_array_equal(w_host, expected)
