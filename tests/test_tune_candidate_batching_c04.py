"""C04 (T-F5-tune): Model.tune(batch_candidates=True) equivalence, R39 parity & fallbacks."""

from __future__ import annotations

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._model_tune import CANDIDATE_BATCH_STATUS
from jaxfne.optim.core import _candidate_sim_seed


def _dense_model(n: int = 16):
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=n, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="laminar_probe", modes=["spikes", "V_m", "LFP"])
    )
    return jtfne.construct(cfg)


def test_c04_candidate_batch_status_preserves_keywords():
    assert "adaptive" in CANDIDATE_BATCH_STATUS
    assert "serial" in CANDIDATE_BATCH_STATUS


@pytest.mark.parametrize("parameter", ["source_scale", "drive_gain", "synaptic_gain", "gAMPA"])
def test_c04_batched_vs_serial_parity_across_scalar_parameters(parameter):
    model = _dense_model(16)
    obj = jtfne.objective().loss("rate_loss", target=12.0, metric="spike_rate_hz_mean")
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=3)

    res_serial = model.tune(obj, optimizer="AGSDR", steps=6, seed=7, simulation=sim, parameter=parameter)
    res_batch = model.tune(
        obj, optimizer="AGSDR", steps=6, seed=7, simulation=sim, parameter=parameter, batch_candidates=True
    )
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_vmap"
    assert res_batch.summary["best_parameter_value"] == res_serial.summary["best_parameter_value"]
    assert np.isclose(res_batch.best_score, res_serial.best_score, rtol=1e-6, atol=1e-6)
    for hs, hb in zip(res_serial.summary["candidate_history"], res_batch.summary["candidate_history"], strict=True):
        assert hs["candidate_value"] == hb["candidate_value"]
        assert hs["all_gates_pass"] == hb["all_gates_pass"]
        assert np.isclose(hs["score"], hb["score"], rtol=1e-6, atol=1e-6)


def test_c04_random_search_batched_vs_serial_parity():
    model = _dense_model(16)
    obj = jtfne.objective().loss("rate_loss", target=12.0, metric="spike_rate_hz_mean")
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=3)

    res_serial = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=6, seed=7, simulation=sim, parameter="drive_gain"
    )
    res_batch = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=7,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_vmap"
    assert res_batch.summary["best_parameter_value"] == res_serial.summary["best_parameter_value"]
    assert np.isclose(res_batch.best_score, res_serial.best_score, rtol=1e-6, atol=1e-6)
    for hs, hb in zip(res_serial.summary["candidate_history"], res_batch.summary["candidate_history"], strict=True):
        assert hs["candidate_value"] == hb["candidate_value"]
        assert hs["all_gates_pass"] == hb["all_gates_pass"]
        assert np.isclose(hs["score"], hb["score"], rtol=1e-6, atol=1e-6)


def test_c04_seed_and_candidate_order_invariance():
    model = _dense_model(12)
    obj = jtfne.objective().loss("rate_loss", target=10.0, metric="spike_rate_hz_mean")
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=1)

    r_seed1 = model.tune(obj, optimizer="RANDOM_SEARCH", steps=5, seed=10, simulation=sim, parameter="drive_gain", batch_candidates=True)
    r_seed2 = model.tune(obj, optimizer="RANDOM_SEARCH", steps=5, seed=11, simulation=sim, parameter="drive_gain", batch_candidates=True)
    assert _candidate_sim_seed(10, 0, 0) != _candidate_sim_seed(11, 0, 0)
    assert r_seed1.summary["candidate_values"] != r_seed2.summary["candidate_values"]

    # Deterministic repeatability for identical seed.
    r_repeat = model.tune(obj, optimizer="RANDOM_SEARCH", steps=5, seed=10, simulation=sim, parameter="drive_gain", batch_candidates=True)
    assert r_seed1.summary["candidate_scores"] == r_repeat.summary["candidate_scores"]


def test_c04_r39_optax_gradient_paths_unchanged():
    model = _dense_model(12)
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=0)
    obj_lin = jtfne.objective().loss("lfp_rms", target=0.1, metric="lfp_rms_proxy")
    spec = jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_differentiable")
    r_ser = model.tune(obj_lin, optimizer=spec, steps=3, seed=0, simulation=sim, parameter="source_scale")
    r_bat = model.tune(obj_lin, optimizer=spec, steps=3, seed=0, simulation=sim, parameter="source_scale", batch_candidates=True)
    assert r_ser.summary["tuning_status"] == r_bat.summary["tuning_status"]
    assert np.isclose(r_ser.best_score, r_bat.best_score, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize(
    "sim_kw, param",
    [
        ({"poisson_drive": {"rate_hz": 100.0, "amplitude": 2.0, "target": "all", "seed": 1}}, "drive_gain"),
        ({"ablation": "disconnected_null"}, "drive_gain"),
        ({}, "drive_scale_a"),
        ({"runtime": jtfne.RuntimeConfig(recurrent_backend="edge_list")}, "drive_gain"),
    ],
)
def test_c04_ineligible_routes_fall_back_honestly_to_serial(sim_kw, param):
    model = _dense_model(12)
    obj = jtfne.objective().loss("rate_loss", target=10.0, metric="spike_rate_hz_mean")
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=0, **sim_kw)
    res = model.tune(obj, optimizer="AGSDR", steps=4, seed=2, simulation=sim, parameter=param, batch_candidates=True)
    assert res.summary["candidate_batch_mode"] == "serial_fallback_ineligible"
    assert len(res.summary["candidate_history"]) == 4


@pytest.mark.parametrize("record_fields", [False, True])
@pytest.mark.parametrize("steps", [1, 3, 7])
def test_b31_batched_vs_serial_exact_parity_edge_sizes_and_fields(record_fields, steps):
    model = _dense_model(16)
    obj = (
        jtfne.objective()
        .loss("rate_loss", target=12.0, metric="spike_rate_hz_mean")
        .loss("count_loss", target=10.0, metric="spike_count_total", weight=0.01)
        .loss("vm_loss", target=-65.0, metric="mean_V_m", weight=0.1)
        .loss("src_loss", target=0.1, metric="source_proxy_abs_mean", weight=0.5)
        .loss("csd_loss", target=0.1, metric="csd_proxy_abs_mean", weight=0.5)
        .loss("lfp_loss", target=0.1, metric="lfp_proxy_abs_mean", weight=0.5)
        .loss("kappa_loss", target=0.0, metric="kappa_synchrony", weight=1.0)
        .regularizer("rate_reg", metric="spike_rate_hz_mean", target=10.0, weight=0.05)
        .gate("rate_gate", metric="spike_rate_hz_mean", threshold=500.0, criterion="below")
    )
    sim = jtfne.Simulation(
        duration_ms=20.0, dt_ms=0.2, seed=3, record_fields=record_fields, record_sources=True
    )

    res_serial = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=steps, seed=13, simulation=sim, parameter="drive_gain"
    )
    res_batch = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=steps,
        seed=13,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_vmap"
    assert res_batch.summary["best_parameter_value"] == res_serial.summary["best_parameter_value"]
    assert res_batch.summary["same_model_unchanged"] == res_serial.summary["same_model_unchanged"]
    assert np.isclose(res_batch.best_score, res_serial.best_score, rtol=1e-6, atol=1e-5)
    for hs, hb in zip(
        res_serial.summary["candidate_history"], res_batch.summary["candidate_history"], strict=True
    ):
        assert hs["candidate_value"] == hb["candidate_value"]
        assert hs["all_gates_pass"] == hb["all_gates_pass"]
        assert hs["evaluation_status"] == hb["evaluation_status"]
        assert hs["rejection_reasons"] == hb["rejection_reasons"]
        assert np.isclose(hs["score"], hb["score"], rtol=1e-6, atol=1e-5)


def test_b31_compute_metrics_batch_matches_compute_all_metrics_and_skips_unused():
    from jaxfne._model_simulate import (
        _simulate_scalar_candidate_batch,
        _simulate_scalar_candidate_batch_arrays,
    )
    from jaxfne._signals import (
        _KNOWN_METRICS,
        _compute_all_metrics,
        _compute_metrics_batch,
        _objective_referenced_metrics,
    )

    model = _dense_model(16)
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=5, record_fields=True, record_sources=True)
    candidates = [0.6, 1.0, 1.5, 2.0, 2.4]
    seeds = [_candidate_sim_seed(5, 0, i) for i in range(len(candidates))]

    packed = _simulate_scalar_candidate_batch_arrays(model, sim, "drive_gain", candidates, seeds)
    assert packed is not None
    sigs = _simulate_scalar_candidate_batch(model, sim, "drive_gain", candidates, seeds)
    assert sigs is not None
    time_ms_b, voltages_b, spikes_b, _sources_b, field_b, _rt_rep = packed

    obj_rate = jtfne.objective().loss("r", target=12.0, metric="spike_rate_hz_mean")
    needed_rate = _objective_referenced_metrics(obj_rate)
    assert needed_rate == frozenset({"spike_rate_hz_mean"})
    rate_only = _compute_metrics_batch(time_ms_b, voltages_b, spikes_b, field_b, needed_rate)
    assert all(set(row.keys()) == {"spike_rate_hz_mean"} for row in rate_only)

    all_batch = _compute_metrics_batch(time_ms_b, voltages_b, spikes_b, field_b, _KNOWN_METRICS)
    for i, sig in enumerate(sigs):
        ref = _compute_all_metrics(sig)
        for key in _KNOWN_METRICS:
            a, b = ref[key], all_batch[i][key]
            assert (a is None) == (b is None), f"None mismatch for {key} at idx={i}"
            if a is not None:
                if key == "spike_count_total":
                    assert a == b, f"{key} mismatch at idx={i}: {a} vs {b}"
                else:
                    assert np.isclose(a, b, rtol=1e-6, atol=1e-5), f"{key} mismatch at idx={i}: {a} vs {b}"


def test_b31_custom_evaluate_and_partial_unavailable_metrics(monkeypatch):
    model = _dense_model(12)
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=2, record_fields=False, record_sources=True)
    # Field metric requested with record_fields=False -> metric_unavailable, gates_pass=True, score=0.0
    obj_unavail = jtfne.objective().loss("lfp_only", target=0.1, metric="lfp_proxy_abs_mean")
    r_ser = model.tune(obj_unavail, optimizer="RANDOM_SEARCH", steps=3, seed=4, simulation=sim, parameter="drive_gain")
    r_bat = model.tune(
        obj_unavail, optimizer="RANDOM_SEARCH", steps=3, seed=4, simulation=sim, parameter="drive_gain", batch_candidates=True
    )
    assert r_bat.summary["candidate_batch_mode"] == "jax_vmap"
    assert r_bat.best_score == r_ser.best_score
    assert r_bat.summary["candidate_scores"] == r_ser.summary["candidate_scores"]

    # Overridden evaluate must bypass the fast path and still run custom logic.
    calls = []
    orig_eval = type(model).evaluate

    def wrapped_eval(self, signals, objective, readout=None, strict=False, state_diagnostics=None):
        calls.append(1)
        return orig_eval(self, signals, objective, readout=readout, strict=strict, state_diagnostics=state_diagnostics)

    monkeypatch.setattr(type(model), "evaluate", wrapped_eval)
    obj = jtfne.objective().loss("rate", target=10.0, metric="spike_rate_hz_mean")
    r_custom = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=3, seed=4, simulation=sim, parameter="drive_gain", batch_candidates=True
    )
    assert r_custom.summary["candidate_batch_mode"] == "jax_vmap"
    assert len(calls) == 3


def test_b31_zero_diff_rate_only_cpu_parity_across_batches():
    model = _dense_model(16)
    obj = jtfne.objective().loss("rate_loss", target=12.0, metric="spike_rate_hz_mean")
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=3, record_fields=False, record_sources=True)
    for steps in (1, 5, 16):
        r_ser = model.tune(obj, optimizer="RANDOM_SEARCH", steps=steps, seed=7, simulation=sim, parameter="drive_gain")
        r_bat = model.tune(
            obj, optimizer="RANDOM_SEARCH", steps=steps, seed=7, simulation=sim, parameter="drive_gain", batch_candidates=True
        )
        assert r_bat.summary["candidate_batch_mode"] == "jax_vmap"
        assert r_bat.summary["best_parameter_value"] == r_ser.summary["best_parameter_value"]
        assert abs(r_bat.best_score - r_ser.best_score) == 0.0
        for hs, hb in zip(r_ser.summary["candidate_history"], r_bat.summary["candidate_history"], strict=True):
            assert hs["candidate_value"] == hb["candidate_value"]
            assert abs(hs["score"] - hb["score"]) == 0.0
