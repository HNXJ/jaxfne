"""Regression tests for compact-storage gAMPA scaling and tune batch recording flags."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._edge_class_storage import materialize_edge_list_arrays
from jaxfne._model import Model
from jaxfne._model_tune import _model_with_scalar_parameter
from jaxfne.emitters import EdgeList, resolve_edge_weight, resolve_receptor_index


def _build_edge_model(
    n: int = 32,
    *,
    max_in_degree: int = 8,
    weight_storage: str = "per_edge",
    seed: int = 1,
) -> Model:
    from scripts.perf.w10_allocation_map import build_config

    cfg = build_config(
        n=n,
        p_connect=0.0,
        max_in_degree=max_in_degree,
        duration_ms=20.0,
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
    elif weight_storage == "magnitude_times_presynaptic_sign_table":
        assert edges.weight_storage == "magnitude_times_presynaptic_sign"
        assert edges.mechanism_weight_magnitude_table is not None
    elif weight_storage == "magnitude_times_presynaptic_sign_multitable":
        ri = np.asarray(resolve_receptor_index(edges), dtype=np.int32)
        half = ri.size // 2
        ri_mixed = ri.copy()
        ri_mixed[:half] = 0
        ri_mixed[half:] = 1
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri_mixed, dtype=jnp.uint8),
            receptor_index_storage="per_edge_uint8",
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray([0.03, 0.05], dtype=edges.weight.dtype),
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
        sign_arr = np.asarray(emitter.sign)
        pre_arr = np.asarray(edges.pre, dtype=np.int32)
        ri_signed = np.where(sign_arr[pre_arr] > 0, 0, 1).astype(np.uint8)
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri_signed, dtype=jnp.uint8),
            receptor_index_storage="per_edge_uint8",
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor_negative_mag":
        mag = -float(np.asarray(edges.mechanism_weight_magnitude_table[0]))
        sign_arr = np.asarray(emitter.sign)
        pre_arr = np.asarray(edges.pre, dtype=np.int32)
        ri_signed = np.where(sign_arr[pre_arr] > 0, 0, 1).astype(np.uint8)
        edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri_signed, dtype=jnp.uint8),
            receptor_index_storage="per_edge_uint8",
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(mag, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    else:
        raise ValueError(f"Unknown weight_storage fixture: {weight_storage!r}")

    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _to_per_edge_weights_only(model: Model) -> Model:
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    resolved = resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=emitter.sign)
    pe_edges = replace(
        edges,
        weight=resolved,
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    params = dict(model.params)
    params["edge_list"] = pe_edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


_ALL_COMPACT_STORAGES = [
    "magnitude_times_presynaptic_sign_table",
    "magnitude_times_presynaptic_sign_multitable",
    "magnitude_times_presynaptic_sign_scalar",
    "sign_from_receptor",
    "sign_from_receptor_negative_mag",
]


@pytest.mark.parametrize("storage", _ALL_COMPACT_STORAGES)
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_compact_gampa_matches_per_edge_and_preserves_inhibitory_weights(storage, scale):
    model = _build_edge_model(n=32, weight_storage=storage, seed=2)
    ref_model = _to_per_edge_weights_only(model)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign)
    edges0 = model.params["edge_list"]
    orig_tau_storage = edges0.tau_storage
    orig_delay_storage = edges0.delay_storage
    orig_ri_storage = edges0.receptor_index_storage

    base_w = np.asarray(resolve_edge_weight(edges0, edges0.weight.dtype, presynaptic_sign=sign))
    exc_mask = base_w > 0
    inh_mask = base_w < 0
    assert np.any(exc_mask), "fixture must include excitatory edges"
    assert np.any(inh_mask), "fixture must include inhibitory edges"

    scaled_compact = _model_with_scalar_parameter(model, "gAMPA", scale)
    scaled_ref = _model_with_scalar_parameter(ref_model, "gAMPA", scale)

    edges_c = scaled_compact.params["edge_list"]
    edges_r = scaled_ref.params["edge_list"]

    w_c = np.asarray(resolve_edge_weight(edges_c, edges_c.weight.dtype, presynaptic_sign=sign))
    w_r = np.asarray(resolve_edge_weight(edges_r, edges_r.weight.dtype, presynaptic_sign=sign))
    expected_w = np.where(base_w > 0, base_w * np.float32(scale), base_w)

    np.testing.assert_array_equal(w_c[inh_mask], base_w[inh_mask])
    np.testing.assert_array_equal(w_c, w_r)
    assert not np.array_equal(w_c[exc_mask], base_w[exc_mask])
    np.testing.assert_allclose(w_c, expected_w, rtol=1e-6, atol=0.0)

    # gAMPA on compact weights materializes per_edge signed weights while preserving
    # unrelated compact attributes (tau, delay, receptor_index).
    assert edges_c.weight_storage == "per_edge"
    assert edges_c.weight_magnitude is None
    assert edges_c.mechanism_weight_magnitude_table is None
    assert edges_c.tau_storage == orig_tau_storage
    assert edges_c.delay_storage == orig_delay_storage
    assert edges_c.receptor_index_storage == orig_ri_storage

    # Full simulation parity with equivalent per_edge gAMPA.
    sim = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=5, record_sources=True)
    sig_c = scaled_compact.simulate(sim)
    sig_r = scaled_ref.simulate(sim)
    np.testing.assert_array_equal(np.asarray(sig_c.spikes), np.asarray(sig_r.spikes))
    np.testing.assert_array_equal(np.asarray(sig_c.V_m), np.asarray(sig_r.V_m))
    np.testing.assert_array_equal(np.asarray(sig_c.sources), np.asarray(sig_r.sources))


@pytest.mark.parametrize("storage", _ALL_COMPACT_STORAGES)
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_compact_synaptic_gain_still_scales_both_e_and_i_and_keeps_storage(storage, scale):
    model = _build_edge_model(n=32, weight_storage=storage, seed=2)
    edges0 = model.params["edge_list"]
    orig_storage = edges0.weight_storage
    sign = np.asarray(model.params["emitter"].sign)
    base_w = np.asarray(resolve_edge_weight(edges0, edges0.weight.dtype, presynaptic_sign=sign))
    exc_mask = base_w > 0
    inh_mask = base_w < 0
    assert np.any(exc_mask) and np.any(inh_mask)

    scaled = _model_with_scalar_parameter(model, "synaptic_gain", scale)
    edges_s = scaled.params["edge_list"]
    assert edges_s.weight_storage == orig_storage
    w_s = np.asarray(resolve_edge_weight(edges_s, edges_s.weight.dtype, presynaptic_sign=sign))
    assert not np.array_equal(w_s[exc_mask], base_w[exc_mask])
    assert not np.array_equal(w_s[inh_mask], base_w[inh_mask])
    np.testing.assert_allclose(w_s, base_w * scale, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("parameter", ["synaptic_gain", "gAMPA"])
def test_compact_empty_edge_list_and_missing_metadata(parameter):
    base = _build_edge_model(n=16, weight_storage="per_edge", seed=1)
    empty_edges = EdgeList(
        pre=jnp.zeros((0,), dtype=jnp.int32),
        post=jnp.zeros((0,), dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.zeros((0,), dtype=jnp.int32),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        weight_storage="sign_from_receptor",
        weight_magnitude=None,
    )
    empty_model = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": empty_edges},
        static=dict(base.static),
    )
    if parameter == "synaptic_gain":
        with pytest.raises(ValueError, match="magnitude"):
            _model_with_scalar_parameter(empty_model, parameter, 1.5)
    else:
        with pytest.raises(ValueError, match="weight_magnitude"):
            _model_with_scalar_parameter(empty_model, parameter, 1.5)

    non_empty_missing = replace(
        base.params["edge_list"],
        weight=jnp.zeros((0,), dtype=jnp.float32),
        weight_storage="sign_from_receptor",
        weight_magnitude=None,
    )
    missing_model = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": non_empty_missing},
        static=dict(base.static),
    )
    with pytest.raises(ValueError, match="weight_magnitude"):
        _model_with_scalar_parameter(missing_model, parameter, 1.5)


def test_tune_batch_wires_record_v_and_record_sources(monkeypatch):
    import jaxfne._model_simulate as sim_mod
    from jaxfne._signals import _compute_metrics_batch

    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=16, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="laminar_probe", modes=["spikes", "V_m", "LFP"])
    )
    model = jtfne.construct(cfg)

    seen_flags: list[tuple[bool, bool]] = []
    orig_arrays = sim_mod._simulate_scalar_candidate_batch_arrays

    def spy_arrays(*args, **kwargs):
        seen_flags.append((kwargs.get("record_v", True), kwargs.get("record_sources", True)))
        return orig_arrays(*args, **kwargs)

    monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch_arrays", spy_arrays)

    # 1. group_rate_targets with record_sources=False: must keep record_v=True for nonfinite parity.
    obj_gr = jtfne.rate_targets(
        groups={"E": list(range(12)), "I": list(range(12, 16))},
        targets_hz={"E": 10.0, "I": 20.0},
    )
    sim_nosrc = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_sources=False)
    r_ser = model.tune(obj_gr, optimizer="RANDOM_SEARCH", steps=4, seed=3, simulation=sim_nosrc, parameter="drive_gain")
    seen_flags.clear()
    r_bat = model.tune(obj_gr, optimizer="RANDOM_SEARCH", steps=4, seed=3, simulation=sim_nosrc, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(True, False)]
    assert np.isclose(r_bat.best_score, r_ser.best_score, rtol=1e-6, atol=1e-6)

    # 2. group_rate_targets with record_sources=True: keeps both True.
    sim_src = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_sources=True)
    seen_flags.clear()
    r_bat_src = model.tune(obj_gr, optimizer="RANDOM_SEARCH", steps=4, seed=3, simulation=sim_src, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(True, True)]
    assert r_bat_src.summary["candidate_batch_mode"] == "jax_vmap"

    # 3. Generic rate-only metric: skips both record_v and record_sources.
    obj_rate = jtfne.objective().loss("rate", target=12.0, metric="spike_rate_hz_mean")
    r_ser_r = model.tune(obj_rate, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain")
    seen_flags.clear()
    r_bat_r = model.tune(obj_rate, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(False, False)]
    assert r_bat_r.summary["candidate_batch_mode"] == "jax_vmap"
    assert np.isclose(r_bat_r.best_score, r_ser_r.best_score, rtol=1e-6, atol=1e-6)

    # 4. Generic mean_V_m metric: keeps record_v=True, skips record_sources.
    obj_vm = jtfne.objective().loss("vm", target=-60.0, metric="mean_V_m")
    r_ser_v = model.tune(obj_vm, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain")
    seen_flags.clear()
    r_bat_v = model.tune(obj_vm, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_src, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(True, False)]
    assert r_bat_v.summary["candidate_batch_mode"] == "jax_vmap"
    assert np.isclose(r_bat_v.best_score, r_ser_v.best_score, rtol=1e-5, atol=1e-5)

    # 5. Generic field metric with record_fields=True: skips returned V_m and sources.
    sim_fld = jtfne.Simulation(duration_ms=20.0, dt_ms=0.2, seed=2, record_fields=True, record_sources=True)
    obj_fld = jtfne.objective().loss("src_proxy", target=0.1, metric="source_proxy_abs_mean")
    r_ser_f = model.tune(obj_fld, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_fld, parameter="drive_gain")
    seen_flags.clear()
    r_bat_f = model.tune(obj_fld, optimizer="RANDOM_SEARCH", steps=4, seed=5, simulation=sim_fld, parameter="drive_gain", batch_candidates=True)
    assert seen_flags == [(False, False)]
    assert r_bat_f.summary["candidate_batch_mode"] == "jax_vmap"
    assert np.isclose(r_bat_f.best_score, r_ser_f.best_score, rtol=1e-5, atol=1e-5)

    # 6. _compute_metrics_batch fails loudly when mean_V_m is requested without voltages_b.
    time_ms = jnp.arange(10, dtype=jnp.float32) * 0.2
    spikes_b = jnp.zeros((2, 10, 16), dtype=jnp.float32)
    with pytest.raises(ValueError, match="voltages_b"):
        _compute_metrics_batch(time_ms, None, spikes_b, None, frozenset({"mean_V_m"}))
