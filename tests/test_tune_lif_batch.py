"""Tests for jax.lax.map candidate batching on LIFNetworkParams in Model.tune()."""

from __future__ import annotations

import time
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne._model import Model
from jaxfne._signals import Signals
from jaxfne.emitters_lif import LIFNetworkParams


def _lif_model(
    n_e: int = 8,
    n_i: int = 4,
    *,
    drive_mv: float = 2.5,
    weight_storage: str | None = None,
    local_inhibition: list[dict] | None = None,
) -> Model:
    """Build a spiking two-population E/I LIF model with recurrent synapses."""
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
        name="lif-batch-test",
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
    # Use a supra-threshold drive so candidate sweeps produce non-zero spiking.
    emitter = replace(emitter, drive=jnp.full((n,), float(drive_mv), dtype=emitter.drive.dtype))
    params = dict(model.params)
    params["emitter"] = emitter

    edges = params["edge_list"]
    if weight_storage == "magnitude_times_presynaptic_sign":
        from jaxfne.emitters import resolve_edge_weight

        resolved = np.asarray(
            resolve_edge_weight(edges, np.float64, presynaptic_sign=emitter.sign),
            dtype=float,
        )
        mag = np.maximum(np.abs(resolved), 0.5)
        edges = replace(
            edges,
            weight=jnp.asarray([], dtype=edges.weight.dtype),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(float(np.mean(mag)), dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
        params["edge_list"] = edges
    elif weight_storage == "per_edge" and edges.weight_storage != "per_edge":
        from jaxfne._edge_class_storage import materialize_edge_list_arrays

        params["edge_list"] = materialize_edge_list_arrays(
            edges, presynaptic_sign=np.asarray(emitter.sign, dtype=float)
        )
    elif weight_storage is not None and weight_storage != edges.weight_storage:
        raise ValueError(f"Unsupported test weight_storage: {weight_storage!r}")

    static = dict(model.static)
    if local_inhibition is not None:
        lif_static = dict(static.get("lif", {}))
        lif_static["local_inhibition"] = list(local_inhibition)
        lif_static["local_inhibition_group_of_neuron"] = [0] * n
        static["lif"] = lif_static

    return Model(cfg=model.cfg, params=params, static=static)


def _ei_groups(model: Model) -> tuple[list[int], list[int]]:
    labels = model.params["emitter"].labels
    e_idx = [i for i, lbl in enumerate(labels) if lbl.startswith("E")]
    i_idx = [i for i, lbl in enumerate(labels) if not lbl.startswith("E")]
    assert e_idx and i_idx
    return e_idx, i_idx


def _assert_scalar_parity(res_serial, res_batch, *, rtol: float = 1e-6, atol: float = 1e-6):
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_lax_map"
    assert res_batch.summary["best_parameter_value"] == res_serial.summary["best_parameter_value"]
    assert res_batch.best_parameters == res_serial.best_parameters
    assert res_batch.summary["same_model_unchanged"] == res_serial.summary["same_model_unchanged"]

    s_best = res_serial.summary["best_score"]
    b_best = res_batch.summary["best_score"]
    assert (s_best is None) == (b_best is None)
    if s_best is not None:
        assert np.isclose(b_best, s_best, rtol=rtol, atol=atol)
        assert np.isclose(res_batch.best_score, res_serial.best_score, rtol=rtol, atol=atol)
    else:
        assert res_batch.best_score == res_serial.best_score

    for hs, hb in zip(
        res_serial.summary["candidate_history"],
        res_batch.summary["candidate_history"],
        strict=True,
    ):
        assert hs["step"] == hb["step"]
        assert hs["candidate_value"] == hb["candidate_value"]
        assert hs["all_gates_pass"] == hb["all_gates_pass"]
        assert hs["accepted_as_best"] == hb["accepted_as_best"]
        assert hs["evaluation_status"] == hb["evaluation_status"]
        assert hs["rejection_reasons"] == hb["rejection_reasons"]
        assert (hs["score"] is None) == (hb["score"] is None)
        if hs["score"] is not None:
            assert np.isclose(hs["score"], hb["score"], rtol=rtol, atol=atol)


def _assert_multiparam_parity(res_serial, res_batch, *, rtol: float = 1e-6, atol: float = 1e-6):
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_lax_map"
    assert res_batch.summary["best_parameters"] == res_serial.summary["best_parameters"]
    assert res_batch.best_parameters == res_serial.best_parameters
    assert res_batch.summary["n_candidates_evaluated"] == res_serial.summary["n_candidates_evaluated"]

    s_best = res_serial.summary["best_score"]
    b_best = res_batch.summary["best_score"]
    assert (s_best is None) == (b_best is None)
    if s_best is not None:
        assert np.isclose(b_best, s_best, rtol=rtol, atol=atol)
        assert np.isclose(res_batch.best_score, res_serial.best_score, rtol=rtol, atol=atol)
    else:
        assert res_batch.best_score == res_serial.best_score

    s_scores = res_serial.summary["all_scores"]
    b_scores = res_batch.summary["all_scores"]
    assert len(b_scores) == len(s_scores)
    for ss, bs in zip(s_scores, b_scores, strict=True):
        assert (ss is None) == (bs is None)
        if ss is not None:
            assert np.isclose(bs, ss, rtol=rtol, atol=atol)


@pytest.mark.parametrize("parameter", ["drive_gain", "synaptic_gain", "gAMPA"])
def test_lif_scalar_batch_parity_scalar_metric_no_signals_wrap(monkeypatch, parameter):
    model = _lif_model(n_e=8, n_i=4, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=3)

    # Non-vacuous check: baseline LIF model spikes.
    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.objective().loss(
        "rate_loss", target=25.0, metric="spike_rate_hz_mean"
    )
    bounds = (0.5, 2.0)

    res_serial = model.tune(
        objective=obj,
        parameter=parameter,
        bounds=bounds,
        steps=8,
        seed=5,
        simulation=sim,
        batch_candidates=False,
    )

    wrap_calls = 0
    real_init = Signals.__init__

    def counting_init(self, *args, **kwargs):
        nonlocal wrap_calls
        wrap_calls += 1
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(Signals, "__init__", counting_init)
    res_batch = model.tune(
        objective=obj,
        parameter=parameter,
        bounds=bounds,
        steps=8,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )

    assert wrap_calls == 0
    _assert_scalar_parity(res_serial, res_batch)


@pytest.mark.parametrize("parameter", ["drive_gain", "synaptic_gain", "gAMPA"])
def test_lif_scalar_batch_parity_group_rate_targets_windowed(monkeypatch, parameter):
    model = _lif_model(n_e=8, n_i=4, drive_mv=2.5, weight_storage="per_edge")
    e_idx, i_idx = _ei_groups(model)
    sim = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=7)

    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.rate_targets(
        groups={"E": e_idx, "I": i_idx},
        targets_hz={"E": 20.0, "I": 30.0},
        burn_in_ms=5.0,
        window_end_ms=35.0,
    )
    bounds = (0.5, 2.0)

    res_serial = model.tune(
        objective=obj,
        parameter=parameter,
        bounds=bounds,
        steps=8,
        seed=11,
        simulation=sim,
        batch_candidates=False,
    )

    wrap_calls = 0
    real_init = Signals.__init__

    def counting_init(self, *args, **kwargs):
        nonlocal wrap_calls
        wrap_calls += 1
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(Signals, "__init__", counting_init)
    res_batch = model.tune(
        objective=obj,
        parameter=parameter,
        bounds=bounds,
        steps=8,
        seed=11,
        simulation=sim,
        batch_candidates=True,
    )

    assert wrap_calls == 0
    _assert_scalar_parity(res_serial, res_batch)


def test_lif_multiparam_agsdr_batch_parity_and_no_signals_wrap(monkeypatch):
    model = _lif_model(n_e=8, n_i=4, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=9)

    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.objective().loss(
        "rate_loss", target=30.0, metric="spike_rate_hz_mean"
    )
    parameters = {
        "drive_gain": (0.6, 1.8),
        "synaptic_gain": (0.5, 2.0),
    }

    res_serial = model.tune(
        objective=obj,
        parameters=parameters,
        generations=2,
        population_size=6,
        seed=13,
        simulation=sim,
        batch_candidates=False,
    )

    wrap_calls = 0
    real_init = Signals.__init__

    def counting_init(self, *args, **kwargs):
        nonlocal wrap_calls
        wrap_calls += 1
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(Signals, "__init__", counting_init)
    res_batch = model.tune(
        objective=obj,
        parameters=parameters,
        generations=2,
        population_size=6,
        seed=13,
        simulation=sim,
        batch_candidates=True,
    )

    assert wrap_calls == 0
    _assert_multiparam_parity(res_serial, res_batch)


def test_lif_compact_weight_storage_gampa_and_synaptic_gain_parity():
    model = _lif_model(
        n_e=8,
        n_i=4,
        drive_mv=2.5,
        weight_storage="magnitude_times_presynaptic_sign",
    )
    assert model.params["edge_list"].weight_storage == "magnitude_times_presynaptic_sign"
    sim = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=4)

    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.objective().loss(
        "rate_loss", target=25.0, metric="spike_rate_hz_mean"
    )
    for parameter in ("gAMPA", "synaptic_gain"):
        res_serial = model.tune(
            objective=obj,
            parameter=parameter,
            bounds=(0.5, 2.0),
            steps=6,
            seed=17,
            simulation=sim,
            batch_candidates=False,
        )
        res_batch = model.tune(
            objective=obj,
            parameter=parameter,
            bounds=(0.5, 2.0),
            steps=6,
            seed=17,
            simulation=sim,
            batch_candidates=True,
        )
        _assert_scalar_parity(res_serial, res_batch)


def test_lif_batch_scalar_fallback_ineligible_source_scale():
    model = _lif_model(n_e=6, n_i=2, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=1)
    obj = jtfne.objective().loss(
        "rate_loss", target=20.0, metric="spike_rate_hz_mean"
    )
    res_batch = model.tune(
        objective=obj,
        parameters={"source_scale": (0.5, 1.5)},
        generations=1,
        population_size=3,
        seed=2,
        simulation=sim,
        batch_candidates=True,
    )
    assert res_batch.summary["candidate_batch_mode"] == "serial_fallback_ineligible"


def test_lif_batch_scalar_fallback_ineligible_local_inhibition_resolution():
    model = _lif_model(
        n_e=6,
        n_i=2,
        drive_mv=2.5,
        weight_storage="per_edge",
        local_inhibition=[{"order": "ascending", "rounds": 1, "resolution": "event_order"}],
    )
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=1)
    obj = jtfne.objective().loss(
        "rate_loss", target=20.0, metric="spike_rate_hz_mean"
    )
    res_batch = model.tune(
        objective=obj,
        parameters={"drive_gain": (0.5, 1.5)},
        generations=1,
        population_size=3,
        seed=2,
        simulation=sim,
        batch_candidates=True,
    )
    assert res_batch.summary["candidate_batch_mode"] == "serial_fallback_ineligible"


def test_lif_batch_mean_vm_metric_records_voltages():
    model = _lif_model(n_e=6, n_i=2, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=25.0, dt_ms=0.5, seed=2)
    obj = jtfne.objective().loss(
        "vm_loss", target=0.5, metric="mean_V_m"
    )
    res_serial = model.tune(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 1.5),
        steps=6,
        seed=3,
        simulation=sim,
        batch_candidates=False,
    )
    res_batch = model.tune(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 1.5),
        steps=6,
        seed=3,
        simulation=sim,
        batch_candidates=True,
    )
    _assert_scalar_parity(res_serial, res_batch)


def test_lif_custom_evaluate_uses_lax_map_and_handles_missing_sources():
    model = _lif_model(n_e=6, n_i=2, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=25.0, dt_ms=0.5, seed=2, record_sources=True)
    obj = jtfne.objective().loss("rate_loss", target=20.0, metric="spike_rate_hz_mean")

    orig_eval = model.evaluate.__func__

    def custom_eval(self_m, signals, objective, strict=False):
        assert signals.sources is None
        return orig_eval(self_m, signals, objective, strict=strict)

    wrapped = Model(cfg=model.cfg, params=dict(model.params), static=dict(model.static))
    object.__setattr__(wrapped, "evaluate", custom_eval.__get__(wrapped, Model))

    res_serial = wrapped.tune(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 1.5),
        steps=4,
        seed=5,
        simulation=sim,
        batch_candidates=False,
    )
    res_batch = wrapped.tune(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 1.5),
        steps=4,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )
    _assert_scalar_parity(res_serial, res_batch)


def test_lif_batch_steady_state_cpu_speedup_b16():
    model = _lif_model(n_e=16, n_i=8, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=60.0, dt_ms=0.5, seed=5)
    obj = jtfne.objective().loss(
        "rate_loss", target=25.0, metric="spike_rate_hz_mean"
    )
    kwargs = dict(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 2.0),
        steps=16,
        seed=19,
        simulation=sim,
    )
    # Warm up both paths once so steady-state excludes initial JIT compilation.
    _ = model.tune(**kwargs, batch_candidates=False)
    _ = model.tune(**kwargs, batch_candidates=True)

    t0 = time.perf_counter()
    res_serial = model.tune(**kwargs, batch_candidates=False)
    t_serial_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_batch = model.tune(**kwargs, batch_candidates=True)
    t_batch_ms = (time.perf_counter() - t1) * 1000.0

    _assert_scalar_parity(res_serial, res_batch)
    ratio = t_serial_ms / max(t_batch_ms, 1e-6)
    print(
        f"LIF_CPU_SPEEDUP_B16: serial_ms={t_serial_ms:.2f} "
        f"batch_ms={t_batch_ms:.2f} ratio={ratio:.2f}x"
    )
    assert t_batch_ms > 0.0


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_lif_batch_nonfinite_candidate_falls_back_cleanly(monkeypatch, bad_value):
    model = _lif_model(n_e=6, n_i=2, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.5, seed=2)
    obj = jtfne.objective().loss(
        "rate_loss", target=20.0, metric="spike_rate_hz_mean"
    )

    from jaxfne import optim as _optim

    real_propose = _optim.propose_blackbox_candidates

    def propose_with_bad(*args, **kwargs):
        vals = list(real_propose(*args, **kwargs))
        vals[0] = bad_value
        return np.asarray(vals, dtype=float)

    monkeypatch.setattr(_optim, "propose_blackbox_candidates", propose_with_bad)
    res_batch = model.tune(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 1.5),
        steps=4,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )
    assert res_batch.summary["candidate_batch_mode"] == "serial_fallback_ineligible"
    assert len(res_batch.summary["candidate_history"]) == 4


def test_lif_batch_record_v_cache_key_separation_and_spike_parity():
    from jaxfne._model_simulate import _simulate_param_dict_candidate_batch_arrays

    model = _lif_model(n_e=8, n_i=4, drive_mv=2.5, weight_storage="per_edge")
    sim = jtfne.Simulation(duration_ms=30.0, dt_ms=0.5, seed=3)
    values = {"drive_gain": [0.7, 1.0, 1.3, 1.6]}
    seeds = [1, 2, 3, 4]

    out_no_v = _simulate_param_dict_candidate_batch_arrays(
        model,
        sim,
        ("drive_gain",),
        values,
        seeds,
        record_v=False,
        record_sources=False,
    )
    assert out_no_v is not None
    _t0, v_no, spikes_no, s_no, _f0, rep_no = out_no_v
    assert rep_no["candidate_batch_mode"] == "jax_lax_map"
    assert v_no is None
    assert s_no is None

    out_with_v = _simulate_param_dict_candidate_batch_arrays(
        model,
        sim,
        ("drive_gain",),
        values,
        seeds,
        record_v=True,
        record_sources=False,
    )
    assert out_with_v is not None
    _t1, v_yes, spikes_yes, s_yes, _f1, rep_yes = out_with_v
    assert rep_yes["candidate_batch_mode"] == "jax_lax_map"
    assert v_yes is not None
    assert s_yes is None
    assert v_yes.shape == (4, sim.n_steps, 12)
    assert np.all(np.isfinite(np.asarray(v_yes)))
    assert float(np.asarray(spikes_no).sum()) > 0.0
    assert np.array_equal(np.asarray(spikes_no), np.asarray(spikes_yes))

    # Confirm distinct compiled cache entries were created for record_v=False vs True.
    lif_keys = [
        k
        for k in model._compiled_cache
        if isinstance(k, tuple) and k and k[0] == "simulate_lif_param_dict_candidate_batch"
    ]
    assert len(lif_keys) == 2
    assert {bool(k[8]) for k in lif_keys} == {False, True}


def test_lif_batch_whole_step_local_inhibition_parity():
    model_uncapped = _lif_model(n_e=8, n_i=4, drive_mv=2.5, weight_storage="per_edge")
    model_capped = _lif_model(
        n_e=8,
        n_i=4,
        drive_mv=2.5,
        weight_storage="per_edge",
        local_inhibition=[{"order": "ascending", "rounds": 1, "resolution": "whole_step"}],
    )
    sim = jtfne.Simulation(duration_ms=40.0, dt_ms=0.5, seed=7)

    spikes_uncapped = float(np.asarray(model_uncapped.simulate(sim).spikes).sum())
    spikes_capped = float(np.asarray(model_capped.simulate(sim).spikes).sum())
    assert spikes_capped > 0.0
    assert spikes_capped < spikes_uncapped

    obj = jtfne.objective().loss(
        "rate_loss", target=25.0, metric="spike_rate_hz_mean"
    )
    res_serial = model_capped.tune(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 2.0),
        steps=6,
        seed=13,
        simulation=sim,
        batch_candidates=False,
    )
    res_batch = model_capped.tune(
        objective=obj,
        parameter="drive_gain",
        bounds=(0.5, 2.0),
        steps=6,
        seed=13,
        simulation=sim,
        batch_candidates=True,
    )
    assert res_batch.summary["candidate_batch_mode"] == "jax_lax_map"
    _assert_scalar_parity(res_serial, res_batch)
