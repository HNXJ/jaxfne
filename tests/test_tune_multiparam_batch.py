"""Tests for population-level batch_candidates=True in multi-parameter Model.tune()."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._edge_class_storage import materialize_edge_list_arrays
from jaxfne._model import Model
from jaxfne.emitters import EdgeList


def _dense_model(n: int = 20) -> Model:
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=n, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="laminar_probe", modes=["spikes", "V_m", "LFP"])
    )
    return jtfne.construct(cfg)


def _placeholder_edge_model(
    n: int = 32,
    *,
    max_in_degree: int = 8,
    weight_storage: str = "per_edge",
    seed: int = 1,
) -> Model:
    """Build a spiking placeholder-W zero-delay edge_list Izhikevich model."""
    from scripts.perf.w10_allocation_map import build_config

    cfg = build_config(
        n=n,
        p_connect=0.0,
        max_in_degree=max_in_degree,
        duration_ms=25.0,
        dt_ms=0.2,
        seed=seed,
    )
    model = jtfne.construct(cfg)
    emitter = model.params["emitter"]
    assert emitter.W.shape == (0, 0)
    emitter = replace(emitter, drive=jnp.full_like(emitter.drive, 12.0))
    edges: EdgeList = model.params["edge_list"]
    if weight_storage == "per_edge":
        edges = materialize_edge_list_arrays(
            edges, presynaptic_sign=np.asarray(emitter.sign, dtype=float)
        )
    elif weight_storage != "magnitude_times_presynaptic_sign":
        raise ValueError(f"Unsupported test weight_storage: {weight_storage!r}")
    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _assert_multiparam_parity(
    res_serial, res_batch, *, rtol: float = 1e-5, atol: float = 1e-5
) -> None:
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_vmap"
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
        if np.isfinite(ss):
            assert np.isclose(bs, ss, rtol=rtol, atol=atol)
        else:
            assert bs == ss

    for es, eb in zip(
        res_serial.summary["candidate_evaluations"],
        res_batch.summary["candidate_evaluations"],
        strict=True,
    ):
        assert es["parameters"] == eb["parameters"]
        assert es["accepted"] == eb["accepted"]
        assert es["score_status"] == eb["score_status"]
        assert (es["score"] is None) == (eb["score"] is None)
        if es["score"] is not None:
            assert np.isclose(eb["score"], es["score"], rtol=rtol, atol=atol)

    for gs, gb in zip(
        res_serial.summary["generation_records"],
        res_batch.summary["generation_records"],
        strict=True,
    ):
        assert gs["generation"] == gb["generation"]
        assert gs["best_parameters"] == gb["best_parameters"]
        assert gs["generation_best_parameters"] == gb["generation_best_parameters"]
        assert gs["theta_center"] == gb["theta_center"]


@pytest.mark.parametrize("backend", ["dense", "edge_list"])
@pytest.mark.parametrize(
    "parameters",
    [
        {"source_scale": (0.5, 2.0), "drive_gain": (0.6, 2.2)},
        {"drive_gain": (0.6, 2.2), "synaptic_gain": (0.5, 2.0)},
    ],
)
@pytest.mark.parametrize("common_random_numbers", [False, True])
def test_multiparam_batch_parity_generic_objective(backend, parameters, common_random_numbers):
    model = _dense_model(20) if backend == "dense" else _placeholder_edge_model(32)
    sim = jtfne.Simulation(
        duration_ms=30.0,
        dt_ms=0.2,
        seed=5,
        record_fields=True,
        record_sources=True,
    )
    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = (
        jtfne.objective()
        .loss("rate_loss", target=25.0, metric="spike_rate_hz_mean")
        .loss("src_loss", target=0.1, metric="source_proxy_abs_mean", weight=0.5)
    )
    res_serial = model.tune(
        obj,
        optimizer="AGSDR",
        parameters=parameters,
        generations=3,
        population_size=4,
        seed=17,
        simulation=sim,
        common_random_numbers=common_random_numbers,
        batch_candidates=False,
    )
    res_batch = model.tune(
        obj,
        optimizer="AGSDR",
        parameters=parameters,
        generations=3,
        population_size=4,
        seed=17,
        simulation=sim,
        common_random_numbers=common_random_numbers,
        batch_candidates=True,
    )
    _assert_multiparam_parity(res_serial, res_batch)
    assert len(set(res_batch.summary["all_scores"])) > 1


@pytest.mark.parametrize("backend", ["dense", "edge_list"])
def test_multiparam_batch_parity_synaptic_gain_gampa(backend):
    if backend == "dense":
        base_model = _dense_model(20)
        em = base_model.params["emitter"]
        em_driven = replace(em, drive=em.drive * jnp.asarray(2.0, dtype=em.drive.dtype))
        model = Model(
            cfg=base_model.cfg,
            params={**base_model.params, "emitter": em_driven},
            static=dict(base_model.static),
        )
        n_e, n_total = 16, 20
        duration_ms, window_end_ms = 80.0, 75.0
    else:
        model = _placeholder_edge_model(32, weight_storage="per_edge")
        n_e, n_total = 24, 32
        duration_ms, window_end_ms = 35.0, 30.0
    sim = jtfne.Simulation(
        duration_ms=duration_ms,
        dt_ms=0.2,
        seed=5,
        record_fields=False,
        record_sources=True,
    )
    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.rate_targets(
        groups={"E": list(range(n_e)), "I": list(range(n_e, n_total))},
        targets_hz={"E": 15.0, "I": 30.0},
        weights={"E": 1.0, "I": 0.5},
        burn_in_ms=5.0,
        window_end_ms=window_end_ms,
    )
    parameters = {"synaptic_gain": (0.5, 2.0), "gAMPA": (0.5, 2.0)}
    res_serial = model.tune(
        obj,
        optimizer="AGSDR",
        parameters=parameters,
        generations=3,
        population_size=4,
        seed=19,
        simulation=sim,
        batch_candidates=False,
    )
    res_batch = model.tune(
        obj,
        optimizer="AGSDR",
        parameters=parameters,
        generations=3,
        population_size=4,
        seed=19,
        simulation=sim,
        batch_candidates=True,
    )
    _assert_multiparam_parity(res_serial, res_batch)
    assert res_batch.best_parameters == res_serial.best_parameters
    assert res_batch.best_score == res_serial.best_score
    assert res_batch.summary["best_score"] == res_serial.summary["best_score"]
    assert len(set(res_batch.summary["all_scores"])) > 1


@pytest.mark.parametrize("backend", ["dense", "edge_list"])
def test_multiparam_batch_parity_group_rate_targets_multigroup(backend):
    if backend == "dense":
        model = _dense_model(20)
        n_e, n_total = 16, 20
    else:
        model = _placeholder_edge_model(32)
        n_e, n_total = 24, 32

    sim = jtfne.Simulation(
        duration_ms=35.0,
        dt_ms=0.2,
        seed=3,
        record_fields=False,
        record_sources=True,
    )
    probe = model.simulate(sim)
    assert float(np.asarray(probe.spikes).sum()) > 0.0

    obj = jtfne.rate_targets(
        groups={"E": list(range(n_e)), "I": list(range(n_e, n_total))},
        targets_hz={"E": 15.0, "I": 30.0},
        weights={"E": 1.0, "I": 0.5},
        burn_in_ms=5.0,
        window_end_ms=30.0,
    )
    parameters = {"drive_gain": (0.6, 2.2), "synaptic_gain": (0.5, 2.0)}
    res_serial = model.tune(
        obj,
        optimizer="AGSDR",
        parameters=parameters,
        generations=3,
        population_size=5,
        seed=23,
        simulation=sim,
        batch_candidates=False,
    )
    res_batch = model.tune(
        obj,
        optimizer="AGSDR",
        parameters=parameters,
        generations=3,
        population_size=5,
        seed=23,
        simulation=sim,
        batch_candidates=True,
    )
    _assert_multiparam_parity(res_serial, res_batch)
    assert len(set(res_batch.summary["all_scores"])) > 1


def test_multiparam_batch_calls_vmap_once_per_generation(monkeypatch):
    import jaxfne._model_simulate as sim_mod

    model = _dense_model(20)
    sim = jtfne.Simulation(
        duration_ms=25.0,
        dt_ms=0.2,
        seed=2,
        record_fields=False,
        record_sources=True,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 12.0, "I": 28.0},
    )
    counts = {"param_dict_batch": 0, "device_get_in_loop": 0, "group_rates": 0}
    orig_fn = sim_mod._simulate_param_dict_candidate_batch_arrays
    orig_device_get = jax.device_get
    import jaxfne._signals as sig_mod

    orig_group_rates = sig_mod._compute_group_rates_batch

    def spy_batch(*args, **kwargs):
        counts["param_dict_batch"] += 1
        return orig_fn(*args, **kwargs)

    def spy_device_get(*args, **kwargs):
        if counts["param_dict_batch"] > 0:
            counts["device_get_in_loop"] += 1
        return orig_device_get(*args, **kwargs)

    def spy_group_rates(*args, **kwargs):
        counts["group_rates"] += 1
        return orig_group_rates(*args, **kwargs)

    monkeypatch.setattr(sim_mod, "_simulate_param_dict_candidate_batch_arrays", spy_batch)
    monkeypatch.setattr(jax, "device_get", spy_device_get)
    monkeypatch.setattr(sig_mod, "_compute_group_rates_batch", spy_group_rates)

    n_gen, n_pop = 4, 6
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 2.2), "synaptic_gain": (0.5, 2.0)},
        generations=n_gen,
        population_size=n_pop,
        seed=11,
        simulation=sim,
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert res.summary["n_candidates_evaluated"] == n_gen * n_pop
    assert counts["param_dict_batch"] == n_gen
    assert counts["group_rates"] == n_gen
    assert counts["device_get_in_loop"] == n_gen


def test_multiparam_batch_fallbacks_cleanly_to_serial(monkeypatch):
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=1, record_fields=False)
    obj = jtfne.objective().loss("rate_loss", target=20.0, metric="spike_rate_hz_mean")

    # 1. Compact weight storage + gAMPA must fall back cleanly to serial.
    m_compact = _placeholder_edge_model(24, weight_storage="magnitude_times_presynaptic_sign")
    r_compact_ser = m_compact.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.8, 1.5), "gAMPA": (0.8, 1.5)},
        generations=2,
        population_size=3,
        seed=5,
        simulation=sim,
        batch_candidates=False,
    )
    r_compact_bat = m_compact.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.8, 1.5), "gAMPA": (0.8, 1.5)},
        generations=2,
        population_size=3,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )
    assert r_compact_bat.summary["candidate_batch_mode"] == "serial_fallback_ineligible"
    assert r_compact_bat.best_parameters == r_compact_ser.best_parameters

    # 2. Compact weight storage + drive_gain/synaptic_gain stays eligible for vmap.
    r_compact_ok = m_compact.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.8, 1.5), "synaptic_gain": (0.8, 1.5)},
        generations=2,
        population_size=3,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )
    assert r_compact_ok.summary["candidate_batch_mode"] == "jax_vmap"

    # 3. Handle path falls back cleanly to serial.
    m_dense = _dense_model(16)
    handles = jtfne.list_parameters(m_dense)
    edge_or_cell = [h["path"] for h in handles if h["path"].startswith("cells.")][:1]
    assert edge_or_cell, "fixture must expose at least one cells.* handle"
    h_name = edge_or_cell[0]
    r_handle = m_dense.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.8, 1.5), h_name: (0.01, 0.05)},
        generations=1,
        population_size=2,
        seed=3,
        simulation=sim,
        batch_candidates=True,
    )
    assert r_handle.summary["candidate_batch_mode"] == "serial_fallback_ineligible"

    # 4. inner_optimizer (two-level AGSDR + Optax path) runs without error.
    optax = pytest.importorskip("optax")
    mat_spec = jtfne.matrix_parameter(mask="excitatory_to_all", bounds=(0.5, 2.0))
    opt_spec = jtfne.agsdr(
        parameters={"gAMPA_w": mat_spec},
        inner_optimizer=optax.adam(learning_rate=1e-2),
        inner_steps=1,
        generations=1,
        population_size=2,
    )
    r_inner = m_dense.tune(
        obj,
        optimizer=opt_spec,
        simulation=sim,
        seed=3,
        batch_candidates=True,
    )
    assert r_inner.summary["tuning_status"] != "multiparameter_agsdr_error"

    # 5. Custom overridden evaluate() falls back to serial and is called per candidate.
    eval_calls: list[int] = []
    orig_eval = type(m_dense).evaluate

    def wrapped_eval(self, signals, objective, readout=None, strict=False, state_diagnostics=None):
        eval_calls.append(1)
        return orig_eval(
            self,
            signals,
            objective,
            readout=readout,
            strict=strict,
            state_diagnostics=state_diagnostics,
        )

    monkeypatch.setattr(type(m_dense), "evaluate", wrapped_eval)
    r_custom = m_dense.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.8, 1.5), "synaptic_gain": (0.8, 1.5)},
        generations=2,
        population_size=3,
        seed=5,
        simulation=sim,
        batch_candidates=True,
    )
    assert r_custom.summary["candidate_batch_mode"] == "serial_fallback_ineligible"
    assert len(eval_calls) == 6


def test_simulate_param_dict_candidate_batch_arrays_guards():
    from jaxfne._model_simulate import _simulate_param_dict_candidate_batch_arrays

    model = _dense_model(16)
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=0, record_fields=False)

    # Duplicate param_names rejected cleanly.
    assert (
        _simulate_param_dict_candidate_batch_arrays(
            model,
            sim,
            ("drive_gain", "drive_gain"),
            {"drive_gain": [0.8, 1.2]},
            [1, 2],
        )
        is None
    )
    # Empty param_names rejected cleanly.
    assert _simulate_param_dict_candidate_batch_arrays(model, sim, (), {}, []) is None
    # Unknown parameter rejected cleanly.
    assert (
        _simulate_param_dict_candidate_batch_arrays(
            model,
            sim,
            ("drive_scale_a",),
            {"drive_scale_a": [0.8, 1.2]},
            [1, 2],
        )
        is None
    )
    # Missing key in values_b rejected cleanly.
    assert (
        _simulate_param_dict_candidate_batch_arrays(
            model,
            sim,
            ("drive_gain", "synaptic_gain"),
            {"drive_gain": [0.8, 1.2]},
            [1, 2],
        )
        is None
    )
    # Seed length mismatch raises ValueError.
    with pytest.raises(ValueError, match="seeds length"):
        _simulate_param_dict_candidate_batch_arrays(
            model,
            sim,
            ("drive_gain", "synaptic_gain"),
            {"drive_gain": [0.8, 1.2], "synaptic_gain": [0.9, 1.1]},
            [1],
        )


def test_multiparam_batch_group_rate_overflow_fails_candidate(monkeypatch):
    """Finite spikes whose mean rate overflows float32 to inf (None) fail cleanly."""
    import jaxfne._model_simulate as sim_mod

    model = _dense_model(16)
    sim = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.2,
        seed=3,
        record_fields=False,
        record_sources=True,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(12)), "I": list(range(12, 16))},
        targets_hz={"E": 12.0, "I": 25.0},
        weights={"E": 1.0, "I": 0.5},
    )
    n_steps = sim.n_steps
    time_ms = jnp.arange(n_steps, dtype=jnp.float32) * jnp.asarray(sim.dt_ms, dtype=jnp.float32)
    voltages_b = jnp.zeros((2, n_steps, 16), dtype=jnp.float32)
    sources_b = jnp.zeros((2, n_steps, 16), dtype=jnp.float32)
    spikes_np = np.zeros((2, n_steps, 16), dtype=np.float32)
    spikes_np[0, :, :12] = np.float32(1e36)
    spikes_np[0, :, 12:] = np.float32(0.005)
    spikes_np[1, :, :12] = np.float32(0.002)
    spikes_np[1, :, 12:] = np.float32(0.005)
    spikes_b = jnp.asarray(spikes_np, dtype=jnp.float32)

    def fake_arrays(*args, **kwargs):
        return time_ms, voltages_b, spikes_b, sources_b, None, {"effective_jit": True}

    monkeypatch.setattr(sim_mod, "_simulate_param_dict_candidate_batch_arrays", fake_arrays)
    res = model.tune(
        obj,
        optimizer="AGSDR",
        parameters={"drive_gain": (0.6, 2.0), "synaptic_gain": (0.6, 2.0)},
        generations=1,
        population_size=2,
        seed=7,
        simulation=sim,
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    e0, e1 = res.summary["candidate_evaluations"]
    assert e0["score"] is None
    assert e0["accepted"] is False
    assert e0["rejection_reasons"] == ["failed_objective_gates", "non_finite_loss"]
    assert e1["score"] is not None
    assert e1["accepted"] is True

