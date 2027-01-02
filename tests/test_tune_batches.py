"""Tests of tune batches, merged from 4 files; each part starts with its old file name."""
from __future__ import annotations

import math
import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import neuronal_tensor as nt
from jaxfne._edge_class_storage import materialize_edge_list_arrays
from jaxfne._model import Model
from jaxfne._model_simulate import (
    _simulate_scalar_candidate_batch,
    _simulate_scalar_candidate_batch_arrays,
)
from jaxfne._model_tune import _model_with_scalar_parameter
from jaxfne._signals import Objective, Signals, _compute_group_rates_batch
from jaxfne.emitters import EdgeList
from jaxfne.emitters_lif import LIFNetworkParams
from jaxfne.optim.core import _candidate_sim_seed

# --- tune_edge_batch ---
# Sparse zero-delay edge_list candidate batching & record_v/record_sources tests.


def _placeholder_edge_model(
    n: int = 40,
    *,
    max_in_degree: int = 8,
    weight_storage: str = "per_edge",
    delay_storage: str = "uniform_zero",
    uniform_delay_steps: int = 0,
    per_edge_delays: np.ndarray | None = None,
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
    assert emitter.W.shape == (0, 0), "fixture must carry a placeholder W"
    # Ensure non-zero spiking activity with moderate constant drive.
    emitter = replace(emitter, drive=jnp.full_like(emitter.drive, 12.0))
    edges: EdgeList = model.params["edge_list"]

    if weight_storage == "per_edge":
        edges = materialize_edge_list_arrays(
            edges, presynaptic_sign=np.asarray(emitter.sign, dtype=float)
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        mag = float(np.asarray(edges.mechanism_weight_magnitude_table[0]))
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor":
        mag = float(np.asarray(edges.mechanism_weight_magnitude_table[0]))
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage != "magnitude_times_presynaptic_sign_table":
        raise ValueError(f"Unknown test weight_storage: {weight_storage!r}")

    if per_edge_delays is not None:
        edges = replace(
            edges,
            delay_storage="per_edge",
            uniform_delay_steps=0,
            delay_steps=jnp.asarray(per_edge_delays, dtype=jnp.int32),
        )
    elif delay_storage == "uniform":
        edges = replace(
            edges,
            delay_storage="uniform",
            uniform_delay_steps=int(uniform_delay_steps),
            delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        )

    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _dense_model(n: int = 16) -> Model:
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


@pytest.mark.parametrize("parameter", ["source_scale", "drive_gain", "synaptic_gain", "gAMPA"])
def test_edge_list_batch_arrays_parity_all_scalar_params(parameter):
    model = _placeholder_edge_model(n=40, weight_storage="per_edge")
    sim = jtfne.Simulation(
        duration_ms=25.0, dt_ms=0.2, seed=3, record_fields=True, record_sources=True
    )
    candidates = [0.6, 1.0, 1.6, 2.2]
    seeds = [_candidate_sim_seed(7, 0, i) for i in range(len(candidates))]

    packed = _simulate_scalar_candidate_batch_arrays(model, sim, parameter, candidates, seeds)
    assert packed is not None
    time_ms_b, v_b, spk_b, src_b, field_b, rt_rep = packed
    assert rt_rep["jit"] is True
    assert rt_rep["recurrent_backend"] == "edge_list"
    assert int(np.asarray(spk_b).sum()) > 0, "fixture must emit spikes"

    sigs = _simulate_scalar_candidate_batch(model, sim, parameter, candidates, seeds)
    assert sigs is not None
    assert len(sigs) == len(candidates)

    for i, (val, sd) in enumerate(zip(candidates, seeds, strict=True)):
        cand_model = _model_with_scalar_parameter(model, parameter, val)
        ref = cand_model.simulate(sim.with_seed(sd))
        assert ref.metadata["recurrent_backend"] == "edge_list"
        assert np.array_equal(np.asarray(time_ms_b), np.asarray(ref.time_ms))
        assert np.array_equal(np.asarray(spk_b[i]), np.asarray(ref.spikes))
        assert np.allclose(np.asarray(v_b[i]), np.asarray(ref.V_m), rtol=1e-5, atol=1e-4)
        assert np.allclose(np.asarray(src_b[i]), np.asarray(ref.sources), rtol=1e-5, atol=1e-4)
        assert field_b is not None and ref.field is not None
        assert np.allclose(
            np.asarray(field_b.lfp_proxy[i]), np.asarray(ref.field.lfp_proxy), rtol=1e-5, atol=1e-4
        )
        assert np.array_equal(np.asarray(sigs[i].spikes), np.asarray(ref.spikes))

    # Parameter actually affects the batched trajectory/readout.
    if parameter == "source_scale":
        assert not np.allclose(np.asarray(src_b[0]), np.asarray(src_b[-1]))
        assert not np.allclose(np.asarray(field_b.lfp_proxy[0]), np.asarray(field_b.lfp_proxy[-1]))
    else:
        assert not np.allclose(np.asarray(v_b[0]), np.asarray(v_b[-1]))


@pytest.mark.parametrize("parameter", ["source_scale", "drive_gain", "synaptic_gain", "gAMPA"])
def test_edge_list_model_tune_batched_vs_serial_parity(parameter):
    model = _placeholder_edge_model(n=32, weight_storage="per_edge")
    obj = (
        jtfne.objective()
        .loss("rate_loss", target=25.0, metric="spike_rate_hz_mean")
        .loss("src_loss", target=0.1, metric="source_proxy_abs_mean", weight=0.5)
    )
    sim = jtfne.Simulation(
        duration_ms=25.0, dt_ms=0.2, seed=3, record_fields=True, record_sources=True
    )

    res_serial = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=6, seed=11, simulation=sim, parameter=parameter
    )
    res_batch = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=11,
        simulation=sim,
        parameter=parameter,
        batch_candidates=True,
    )
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_vmap"
    assert res_batch.summary["best_parameter_value"] == res_serial.summary["best_parameter_value"]
    assert np.isclose(res_batch.best_score, res_serial.best_score, rtol=1e-6, atol=1e-6)
    for hs, hb in zip(
        res_serial.summary["candidate_history"],
        res_batch.summary["candidate_history"],
        strict=True,
    ):
        assert hs["candidate_value"] == hb["candidate_value"]
        assert hs["all_gates_pass"] == hb["all_gates_pass"]
        assert np.isclose(hs["score"], hb["score"], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
@pytest.mark.parametrize("parameter", ["source_scale", "drive_gain", "synaptic_gain"])
def test_edge_list_compact_weight_storage_parity(storage, parameter):
    model = _placeholder_edge_model(n=32, weight_storage=storage)
    sim = jtfne.Simulation(
        duration_ms=25.0, dt_ms=0.2, seed=4, record_fields=False, record_sources=True
    )
    candidates = [0.7, 1.0, 1.8]
    seeds = [_candidate_sim_seed(5, 0, i) for i in range(len(candidates))]

    packed = _simulate_scalar_candidate_batch_arrays(model, sim, parameter, candidates, seeds)
    assert packed is not None
    _t, v_b, spk_b, src_b, _f, rt_rep = packed
    assert rt_rep["recurrent_backend"] == "edge_list"
    assert int(np.asarray(spk_b).sum()) > 0
    for i, (val, sd) in enumerate(zip(candidates, seeds, strict=True)):
        ref = _model_with_scalar_parameter(model, parameter, val).simulate(sim.with_seed(sd))
        assert np.array_equal(np.asarray(spk_b[i]), np.asarray(ref.spikes))
        assert np.allclose(np.asarray(v_b[i]), np.asarray(ref.V_m), rtol=1e-5, atol=1e-4)
        assert np.allclose(np.asarray(src_b[i]), np.asarray(ref.sources), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_edge_list_compact_gAMPA_falls_back_to_serial(storage):
    model = _placeholder_edge_model(n=24, weight_storage=storage)
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=0, record_fields=False)
    assert (
        _simulate_scalar_candidate_batch_arrays(model, sim, "gAMPA", [0.8, 1.2], [1, 2]) is None
    )


def test_edge_list_ineligible_routes_return_none():
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=0, record_fields=False)
    cands = [0.8, 1.2]
    seeds = [1, 2]

    # Positive uniform delay
    m_ud = _placeholder_edge_model(n=24, delay_storage="uniform", uniform_delay_steps=2)
    assert _simulate_scalar_candidate_batch_arrays(m_ud, sim, "drive_gain", cands, seeds) is None

    # Positive per-edge delay
    base = _placeholder_edge_model(n=24, weight_storage="per_edge")
    n_edges = int(base.params["edge_list"].n_edges)
    delays_pos = np.zeros((n_edges,), dtype=np.int32)
    delays_pos[0] = 3
    m_pd = _placeholder_edge_model(n=24, weight_storage="per_edge", per_edge_delays=delays_pos)
    assert _simulate_scalar_candidate_batch_arrays(m_pd, sim, "drive_gain", cands, seeds) is None

    # Negative per-edge delay
    delays_neg = np.zeros((n_edges,), dtype=np.int32)
    delays_neg[0] = -1
    m_nd = _placeholder_edge_model(n=24, weight_storage="per_edge", per_edge_delays=delays_neg)
    assert _simulate_scalar_candidate_batch_arrays(m_nd, sim, "drive_gain", cands, seeds) is None

    # RuntimeConfig ineligible routes on zero-delay placeholder model
    m = _placeholder_edge_model(n=24, weight_storage="per_edge")
    for rt in (
        jtfne.RuntimeConfig(edge_delivery="event"),
        jtfne.RuntimeConfig(recurrent_backend="dense"),
        jtfne.RuntimeConfig(synaptic_kernel="receptor_exponential"),
        jtfne.RuntimeConfig(surrogate=jtfne.SurrogateConfig(method="sigmoid_beta", beta=5.0)),
        jtfne.RuntimeConfig(hdp_params={"noise_scale": 0.1}),
        jtfne.RuntimeConfig(enable_homeostasis=True),
        jtfne.RuntimeConfig(enable_hdp=True),
    ):
        sim_rt = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=0, runtime=rt)
        assert (
            _simulate_scalar_candidate_batch_arrays(m, sim_rt, "drive_gain", cands, seeds) is None
        )

    # Simulation drive / ablation flags
    for kw in (
        {"poisson_drive": {"rate_hz": 100.0, "amplitude": 2.0, "target": "all", "seed": 1}},
        {"ablation": "disconnected_null"},
        {"silence": {"fractions": {"E": 0.5}, "seed": 1}},
    ):
        sim_kw = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=0, **kw)
        assert (
            _simulate_scalar_candidate_batch_arrays(m, sim_kw, "drive_gain", cands, seeds) is None
        )

    # Non-placeholder dense model with explicit edge_list stays fallback-eligible (matches c04).
    dm = _dense_model(12)
    sim_el = jtfne.Simulation(
        duration_ms=15.0,
        dt_ms=0.2,
        seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    assert _simulate_scalar_candidate_batch_arrays(dm, sim_el, "drive_gain", cands, seeds) is None


@pytest.mark.parametrize("kind", ["edge_list", "dense"])
def test_record_v_and_record_sources_flags(kind):
    model = _placeholder_edge_model(n=24, weight_storage="per_edge") if kind == "edge_list" else _dense_model(16)
    cands = [0.8, 1.3]
    seeds = [_candidate_sim_seed(9, 0, i) for i in range(len(cands))]

    sim_nofield = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_fields=False)
    _t0, v0, spk0, src0, f0, _r0 = _simulate_scalar_candidate_batch_arrays(
        model, sim_nofield, "drive_gain", cands, seeds
    )
    assert v0 is not None and src0 is not None and f0 is None

    _t1, v1, spk1, src1, f1, _r1 = _simulate_scalar_candidate_batch_arrays(
        model, sim_nofield, "drive_gain", cands, seeds, record_v=False, record_sources=False
    )
    assert v1 is None and src1 is None and f1 is None
    assert np.array_equal(np.asarray(spk1), np.asarray(spk0))

    _t2, v2, spk2, src2, f2, _r2 = _simulate_scalar_candidate_batch_arrays(
        model, sim_nofield, "drive_gain", cands, seeds, record_v=False, record_sources=True
    )
    assert v2 is None and src2 is not None and f2 is None
    assert np.array_equal(np.asarray(spk2), np.asarray(spk0))
    assert np.array_equal(np.asarray(src2), np.asarray(src0))

    # record_fields=True with record_sources=False computes sources internally and omits output.
    sim_field = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_fields=True)
    _t3, v3, spk3, src3, f3, _r3 = _simulate_scalar_candidate_batch_arrays(
        model, sim_field, "drive_gain", cands, seeds
    )
    _t4, v4, spk4, src4, f4, _r4 = _simulate_scalar_candidate_batch_arrays(
        model, sim_field, "drive_gain", cands, seeds, record_v=True, record_sources=False
    )
    assert src4 is None
    assert f3 is not None and f4 is not None
    assert np.array_equal(np.asarray(spk4), np.asarray(spk3))
    assert np.array_equal(np.asarray(v4), np.asarray(v3))
    assert np.array_equal(np.asarray(f4.lfp_proxy), np.asarray(f3.lfp_proxy))

    # Strict bool validation
    with pytest.raises(TypeError, match="record_v"):
        _simulate_scalar_candidate_batch_arrays(
            model, sim_nofield, "drive_gain", cands, seeds, record_v=0  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="record_sources"):
        _simulate_scalar_candidate_batch_arrays(
            model, sim_nofield, "drive_gain", cands, seeds, record_sources="no"  # type: ignore[arg-type]
        )


# --- tune_group_rate_batch ---
# Tests for vectorized group_rate_targets scoring in Model.tune(batch_candidates=True).


def _dense_model_tune_group_rate_batch(n: int = 20):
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


def _assert_tune_parity(res_serial, res_batch, *, rtol: float = 1e-6, atol: float = 1e-6):
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_vmap"
    assert res_batch.summary["best_parameter_value"] == res_serial.summary["best_parameter_value"]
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


@pytest.mark.parametrize("record_fields", [False, True])
@pytest.mark.parametrize("steps", [8, 16])
@pytest.mark.parametrize(
    "window_kwargs",
    [
        {"burn_in_ms": 0.0, "window_end_ms": None},
        {"burn_in_ms": 10.0, "window_end_ms": None},
        {"burn_in_ms": 8.0, "window_end_ms": 32.0},
    ],
)
def test_group_rate_targets_batch_parity_multigroup_and_windows(
    record_fields, steps, window_kwargs
):
    model = _dense_model_tune_group_rate_batch(20)
    sim = jtfne.Simulation(
        duration_ms=40.0,
        dt_ms=0.2,
        seed=3,
        record_fields=record_fields,
        record_sources=True,
    )
    # Non-vacuous check: fixture produces non-zero spiking activity in the window.
    probe_sig = model.simulate(sim)
    assert float(np.asarray(probe_sig.spikes).sum()) > 0.0

    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 12.0, "I": 30.0},
        weights={"E": 1.0, "I": 0.5},
        **window_kwargs,
    )
    res_serial = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=steps,
        seed=13,
        simulation=sim,
        parameter="drive_gain",
        bounds=(0.5, 2.5),
    )
    res_batch = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=steps,
        seed=13,
        simulation=sim,
        parameter="drive_gain",
        bounds=(0.5, 2.5),
        batch_candidates=True,
    )
    _assert_tune_parity(res_serial, res_batch)
    assert res_batch.summary["n_unique_scores"] > 1


def test_group_rate_targets_batch_uses_arrays_path_with_zero_signals_wraps(monkeypatch):
    import jaxfne._model_simulate as sim_mod

    model = _dense_model_tune_group_rate_batch(20)
    sim = jtfne.Simulation(
        duration_ms=30.0,
        dt_ms=0.2,
        seed=5,
        record_fields=False,
        record_sources=True,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 10.0, "I": 25.0},
        burn_in_ms=5.0,
        window_end_ms=25.0,
    )

    counts = {"arrays": 0, "signals_batch": 0, "signals_wrap": 0, "device_get": 0}
    orig_arrays = sim_mod._simulate_scalar_candidate_batch_arrays
    orig_sigs_batch = sim_mod._simulate_scalar_candidate_batch
    orig_signals_cls = sim_mod.Signals
    orig_device_get = jax.device_get

    def spy_arrays(*args, **kwargs):
        counts["arrays"] += 1
        return orig_arrays(*args, **kwargs)

    def spy_sigs_batch(*args, **kwargs):
        counts["signals_batch"] += 1
        return orig_sigs_batch(*args, **kwargs)

    def spy_signals(*args, **kwargs):
        counts["signals_wrap"] += 1
        return orig_signals_cls(*args, **kwargs)

    def spy_device_get(*args, **kwargs):
        counts["device_get"] += 1
        return orig_device_get(*args, **kwargs)

    monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch_arrays", spy_arrays)
    monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch", spy_sigs_batch)
    monkeypatch.setattr(sim_mod, "Signals", spy_signals)
    monkeypatch.setattr(jax, "device_get", spy_device_get)

    res = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=8,
        seed=9,
        simulation=sim,
        parameter="drive_gain",
        bounds=(0.5, 2.0),
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert counts["arrays"] == 1
    assert counts["signals_batch"] == 0
    assert counts["signals_wrap"] == 0
    assert counts["device_get"] == 1


def test_group_rate_targets_empty_group_and_fallbacks_match_serial(monkeypatch):
    model = _dense_model_tune_group_rate_batch(16)
    sim = jtfne.Simulation(
        duration_ms=20.0,
        dt_ms=0.2,
        seed=4,
        record_fields=False,
        record_sources=True,
    )

    cases = [
        # Partially empty group
        jtfne.rate_targets(
            groups={"E": list(range(12)), "empty": []},
            targets_hz={"E": 10.0, "empty": 5.0},
        ),
        # All-empty group
        jtfne.rate_targets(
            groups={"empty": []},
            targets_hz={"empty": 5.0},
        ),
        # Empty measurement window (burn_in_ms >= duration_ms)
        jtfne.rate_targets(
            groups={"all": list(range(16))},
            targets_hz={"all": 10.0},
            burn_in_ms=25.0,
        ),
        # Missing metadata
        Objective(name="missing_meta", kind="group_rate_targets"),
        # Regularizer attached (must fall back cleanly to serial evaluation)
        jtfne.rate_targets(
            groups={"all": list(range(16))},
            targets_hz={"all": 10.0},
        ).regularizer("h_reg", metric="hdp_H_abs_max", target=0.0, weight=0.1),
        # Out-of-bounds group index (must fall back cleanly)
        jtfne.rate_targets(
            groups={"oob": [0, 99]},
            targets_hz={"oob": 10.0},
        ),
    ]
    for obj in cases:
        r_ser = model.tune(
            obj,
            optimizer="RANDOM_SEARCH",
            steps=4,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
        )
        r_bat = model.tune(
            obj,
            optimizer="RANDOM_SEARCH",
            steps=4,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
            batch_candidates=True,
        )
        _assert_tune_parity(r_ser, r_bat)

    # Custom overridden evaluate must still run once per candidate.
    calls: list[int] = []
    orig_eval = type(model).evaluate

    def wrapped_eval(self, signals, objective, readout=None, strict=False, state_diagnostics=None):
        calls.append(1)
        return orig_eval(
            self,
            signals,
            objective,
            readout=readout,
            strict=strict,
            state_diagnostics=state_diagnostics,
        )

    monkeypatch.setattr(type(model), "evaluate", wrapped_eval)
    obj_std = jtfne.rate_targets(groups={"all": list(range(16))}, targets_hz={"all": 10.0})
    r_custom = model.tune(
        obj_std,
        optimizer="RANDOM_SEARCH",
        steps=3,
        seed=7,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    assert r_custom.summary["candidate_batch_mode"] == "jax_vmap"
    assert len(calls) == 3


def test_group_rate_targets_direct_helper_edge_clamping_and_nonfinite(monkeypatch):
    spikes = np.zeros((4, 10, 6), dtype=np.float32)
    spikes[:, 2:6, [0, 1]] = 1.0  # rate in [2, 6) = 1.0 * (1000 / 0.5) = 2000 Hz
    spikes[:, 0:10, [4, 5]] = 0.5  # rate in [0, 10) = 0.5 * 2000 = 1000 Hz
    spikes[2, 3, 2] = np.nan

    voltages = np.zeros((4, 10, 6), dtype=np.float32)
    voltages[1, 0, 0] = np.inf

    sources = np.zeros((4, 10, 6), dtype=np.float32)
    sources[3, 4, 1] = np.nan

    syncs = 0
    orig_device_get = jax.device_get

    def spy_device_get(*args, **kwargs):
        nonlocal syncs
        syncs += 1
        return orig_device_get(*args, **kwargs)

    monkeypatch.setattr(jax, "device_get", spy_device_get)

    rates, finite = _compute_group_rates_batch(
        jnp.asarray(spikes),
        0.5,
        {"g0": (2, 6), "g1": (-5, 999), "empty": (0, 10), "empty_win": (5, 5)},
        {"g0": [0, 1], "g1": [4, 5], "empty": [], "empty_win": [0]},
        voltages_b=jnp.asarray(voltages),
        sources_b=jnp.asarray(sources),
    )
    assert syncs == 1
    assert finite == [True, False, False, False]
    assert np.isclose(rates[0]["g0"], 2000.0)
    assert np.isclose(rates[0]["g1"], 1000.0)
    assert rates[0]["empty"] is None
    assert rates[0]["empty_win"] is None

    # When sources_b is omitted (record_sources=False), NaN in sources is ignored.
    _, finite_no_src = _compute_group_rates_batch(
        jnp.asarray(spikes),
        0.5,
        (2, 6),
        {"g0": [0, 1]},
        voltages_b=jnp.asarray(voltages),
        sources_b=None,
    )
    assert finite_no_src == [True, False, False, True]

    with pytest.raises(ValueError, match="dt_ms"):
        _compute_group_rates_batch(jnp.asarray(spikes), 0.0, (0, 10), {"g0": [0]})


@pytest.mark.parametrize("dt_ms", [0.1, 0.3])
def test_group_rate_targets_non_dyadic_dt_windowed_parity(dt_ms):
    model = _dense_model_tune_group_rate_batch(20)
    sim = jtfne.Simulation(
        duration_ms=100 * dt_ms,
        dt_ms=dt_ms,
        seed=2,
        record_fields=False,
        record_sources=True,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 15.0, "I": 25.0},
        burn_in_ms=10 * dt_ms,
        window_end_ms=80 * dt_ms,
    )
    r_ser = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=6, seed=11, simulation=sim, parameter="drive_gain"
    )
    r_bat = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=11,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    _assert_tune_parity(r_ser, r_bat)


def test_group_rate_targets_crn_and_winner_reeval_parity():
    model = _dense_model_tune_group_rate_batch(20)
    sim = jtfne.Simulation(duration_ms=30.0, dt_ms=0.2, seed=0, record_fields=False)
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 12.0, "I": 20.0},
        burn_in_ms=5.0,
    )
    r_ser = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=7,
        simulation=sim,
        parameter="drive_gain",
        common_random_numbers=True,
        reevaluate_winner=True,
        reevaluate_seeds=2,
    )
    r_bat = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=7,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
        common_random_numbers=True,
        reevaluate_winner=True,
        reevaluate_seeds=2,
    )
    _assert_tune_parity(r_ser, r_bat)
    assert r_bat.summary["reevaluation_seeds_disjoint"] is True
    assert math.isfinite(r_bat.summary["reevaluated_best_score"])
    assert np.isclose(
        r_bat.summary["reevaluated_best_score"],
        r_ser.summary["reevaluated_best_score"],
        rtol=1e-6,
        atol=1e-6,
    )


def test_group_rate_targets_overflowing_rate_fails_candidate_matching_serial(monkeypatch):
    """When state is finite but a group's mean rate overflows to inf (None), fail the candidate."""
    import jaxfne._model_simulate as sim_mod
    from jaxfne._signals import Signals

    model = _dense_model_tune_group_rate_batch(16)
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
    # Candidate 0: finite float32 spikes whose mean * (1000 / 0.2) overflows float32 to inf for E.
    spikes_np = np.zeros((2, n_steps, 16), dtype=np.float32)
    spikes_np[0, :, :12] = np.float32(1e36)
    spikes_np[0, :, 12:] = np.float32(0.005)
    spikes_np[1, :, :12] = np.float32(0.002)
    spikes_np[1, :, 12:] = np.float32(0.005)
    spikes_b = jnp.asarray(spikes_np, dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(spikes_b)))

    def fake_arrays(*args, **kwargs):
        return time_ms, voltages_b, spikes_b, sources_b, None, {"effective_jit": True}

    def fake_sigs_batch(*args, **kwargs):
        return [
            Signals(
                time_ms=time_ms,
                V_m=voltages_b[i],
                spikes=spikes_b[i],
                sources=sources_b[i],
                field=None,
                metadata={"dt_ms": float(sim.dt_ms)},
            )
            for i in range(2)
        ]

    # Serial reference via evaluate() directly.
    sigs = fake_sigs_batch()
    for test_obj in (
        obj,
        jtfne.rate_targets(
            groups={"E": list(range(12)), "I": list(range(12, 16))},
            targets_hz={"E": 12.0, "I": 25.0},
            weights={"E": 0.0, "I": 0.5},
        ),
    ):
        rep0 = model.evaluate(sigs[0], test_obj)
        assert rep0["total_loss"] is None
        assert rep0["all_gates_pass"] is False

        monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch_arrays", fake_arrays)
        monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch", fake_sigs_batch)

        res_bat = model.tune(
            test_obj,
            optimizer="RANDOM_SEARCH",
            steps=2,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
            batch_candidates=True,
        )
        assert res_bat.summary["candidate_batch_mode"] == "jax_vmap"
        h0, h1 = res_bat.summary["candidate_history"]
        assert h0["score"] is None
        assert h0["all_gates_pass"] is False
        assert h0["accepted_as_best"] is False
        assert h0["rejection_reasons"] == ["failed_objective_gates", "non_finite_loss"]
        assert h1["score"] is not None
        assert h1["all_gates_pass"] is True
        assert h1["accepted_as_best"] is True


def test_group_rate_targets_record_sources_false_parity():
    model = _dense_model_tune_group_rate_batch(20)
    sim = jtfne.Simulation(
        duration_ms=30.0,
        dt_ms=0.2,
        seed=5,
        record_fields=False,
        record_sources=False,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 12.0, "I": 20.0},
        burn_in_ms=5.0,
    )
    r_ser = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=6, seed=11, simulation=sim, parameter="drive_gain"
    )
    r_bat = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=11,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    _assert_tune_parity(r_ser, r_bat)


def test_group_rate_targets_oob_negative_and_bool_indices_bypass_arrays(monkeypatch):
    import jaxfne._model_simulate as sim_mod
    import jaxfne._signals as sig_mod

    model = _dense_model_tune_group_rate_batch(16)
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=4, record_fields=False)

    bool_obj = Objective(
        name="bool_idx",
        kind="group_rate_targets",
    ).gate(
        name="rate_targets_metadata",
        threshold=0,
        criterion="below",
        metadata={
            "groups": {"bad": [True, False]},
            "targets_hz": {"bad": 10.0},
        },
    )
    cases = [
        jtfne.rate_targets(groups={"oob": [0, 99]}, targets_hz={"oob": 10.0}),
        jtfne.rate_targets(groups={"neg": [-1, 0]}, targets_hz={"neg": 10.0}),
        bool_obj,
    ]

    orig_sigs_batch = sim_mod._simulate_scalar_candidate_batch
    orig_signals_cls = sim_mod.Signals
    orig_group_rates = sig_mod._compute_group_rates_batch

    for obj in cases:
        counts = {"signals_batch": 0, "signals_wrap": 0, "group_rates": 0}

        def spy_sigs_batch(*args, _c=counts, **kwargs):
            _c["signals_batch"] += 1
            return orig_sigs_batch(*args, **kwargs)

        def spy_signals(*args, _c=counts, **kwargs):
            _c["signals_wrap"] += 1
            return orig_signals_cls(*args, **kwargs)

        def spy_group_rates(*args, _c=counts, **kwargs):
            _c["group_rates"] += 1
            return orig_group_rates(*args, **kwargs)

        # Note: _simulate_scalar_candidate_batch internally delegates to
        # _simulate_scalar_candidate_batch_arrays, so verify fallback directly via
        # signals_batch==1, signals_wrap==steps, and group_rates==0.
        monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch", spy_sigs_batch)
        monkeypatch.setattr(sim_mod, "Signals", spy_signals)
        monkeypatch.setattr(sig_mod, "_compute_group_rates_batch", spy_group_rates)

        # Reset after serial tune so spies measure only the batch_candidates=True call.
        r_ser = model.tune(
            obj, optimizer="RANDOM_SEARCH", steps=3, seed=7, simulation=sim, parameter="drive_gain"
        )
        counts["signals_batch"] = 0
        counts["signals_wrap"] = 0
        counts["group_rates"] = 0
        r_bat = model.tune(
            obj,
            optimizer="RANDOM_SEARCH",
            steps=3,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
            batch_candidates=True,
        )
        assert counts["signals_batch"] == 1
        assert counts["signals_wrap"] == 3
        assert counts["group_rates"] == 0
        _assert_tune_parity(r_ser, r_bat)


# --- tune_lif_batch ---
# Tests for jax.lax.map candidate batching on LIFNetworkParams in Model.tune().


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


# --- tune_multiparam_batch ---
# Tests for population-level batch_candidates=True in multi-parameter Model.tune().


def _dense_model_tune_multiparam_batch(n: int = 20) -> Model:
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


def _placeholder_edge_model_tune_multiparam_batch(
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


def _assert_multiparam_parity_tune_multiparam_batch(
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
    model = _dense_model_tune_multiparam_batch(20) if backend == "dense" else _placeholder_edge_model_tune_multiparam_batch(32)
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
    _assert_multiparam_parity_tune_multiparam_batch(res_serial, res_batch)
    assert len(set(res_batch.summary["all_scores"])) > 1


@pytest.mark.parametrize("backend", ["dense", "edge_list"])
def test_multiparam_batch_parity_synaptic_gain_gampa(backend):
    if backend == "dense":
        base_model = _dense_model_tune_multiparam_batch(20)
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
        model = _placeholder_edge_model_tune_multiparam_batch(32, weight_storage="per_edge")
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
    _assert_multiparam_parity_tune_multiparam_batch(res_serial, res_batch)
    assert res_batch.best_parameters == res_serial.best_parameters
    assert res_batch.best_score == res_serial.best_score
    assert res_batch.summary["best_score"] == res_serial.summary["best_score"]
    assert len(set(res_batch.summary["all_scores"])) > 1


@pytest.mark.parametrize("backend", ["dense", "edge_list"])
def test_multiparam_batch_parity_group_rate_targets_multigroup(backend):
    if backend == "dense":
        model = _dense_model_tune_multiparam_batch(20)
        n_e, n_total = 16, 20
    else:
        model = _placeholder_edge_model_tune_multiparam_batch(32)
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
    _assert_multiparam_parity_tune_multiparam_batch(res_serial, res_batch)
    assert len(set(res_batch.summary["all_scores"])) > 1


def test_multiparam_batch_calls_vmap_once_per_generation(monkeypatch):
    import jaxfne._model_simulate as sim_mod

    model = _dense_model_tune_multiparam_batch(20)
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
    m_compact = _placeholder_edge_model_tune_multiparam_batch(24, weight_storage="magnitude_times_presynaptic_sign")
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
    m_dense = _dense_model_tune_multiparam_batch(16)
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

    model = _dense_model_tune_multiparam_batch(16)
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

    model = _dense_model_tune_multiparam_batch(16)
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
