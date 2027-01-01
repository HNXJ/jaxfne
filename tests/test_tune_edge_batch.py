"""Sparse zero-delay edge_list candidate batching & record_v/record_sources tests."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._edge_class_storage import materialize_edge_list_arrays
from jaxfne._model import Model
from jaxfne._model_simulate import (
    _simulate_scalar_candidate_batch,
    _simulate_scalar_candidate_batch_arrays,
)
from jaxfne._model_tune import _model_with_scalar_parameter
from jaxfne.emitters import EdgeList
from jaxfne.optim.core import _candidate_sim_seed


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
