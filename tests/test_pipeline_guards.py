"""Regression guards for jaxfne._pipeline continuation, preflight, and checkpointing."""

from __future__ import annotations

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import _pipeline
from jaxfne._noise_blocks import NoiseChain, chain_noise
from jaxfne.emitters import EdgeList
from jaxfne._model import Model


def _edge_model(n: int = 6, *, delays: int = 0) -> Model:
    cfg = jtfne.suite2_net1_config(seed=1, n=n, duration_ms=10.0, dt_ms=0.5)
    model = jtfne.construct(cfg)
    if delays != 0:
        edges = model.params["edge_list"]
        ds = jnp.full((edges.n_edges,), delays, dtype=jnp.int32)
        model = replace(
            model,
            params={
                **model.params,
                "edge_list": replace(edges, delay_steps=ds, delay_storage="per_edge"),
            },
        )
    return model


def _dense_only_model(n: int = 6) -> Model:
    cfg = (
        jtfne.Configuration()
        .network(n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="izhikevich")
        .field()
        .probe(name="p")
        .runtime(seed=1, dt_ms=0.5, duration_ms=10.0, recurrent_backend="dense")
    )
    model = jtfne.construct(cfg)
    params = {k: v for k, v in model.params.items() if k != "edge_list"}
    model = Model(cfg=model.cfg, params=params, static=dict(model.static))
    assert model.params.get("edge_list") is None
    return model


def _compact_edge_model(n: int = 6) -> Model:
    model = _edge_model(n=n)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)
    pre = np.arange(n, dtype=np.int32)
    post = (pre + 1) % n
    ri = np.where(sign[pre] > 0, 0, 1).astype(np.uint8)
    edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
        weight_storage="magnitude_times_presynaptic_sign",
        weight_magnitude=jnp.asarray(0.05, dtype=jnp.float32),
        mechanism_weight_magnitude_table=None,
    )
    params = dict(model.params)
    params["emitter"] = replace(emitter, W=jnp.zeros((0, 0), dtype=jnp.float32))
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


# --- run_continuation_strided with NoiseChain --------------------------------


def test_run_continuation_strided_accepts_noise_chain(monkeypatch):
    total = 12
    n_neurons = 4
    chain = chain_noise(jax.random.PRNGKey(7), total, n_neurons, jnp.float32, 0, None)
    assert isinstance(chain, NoiseChain)
    seen_types: list[type] = []

    def fake_step(state, xs_t):
        sched_t, _key_t, _t_idx, noise_t = xs_t
        return state, (sched_t + noise_t,)

    real_run = _pipeline.run_continuation

    def spy_run(step_fn, state, drive_schedule, noise_rows=None, *, unroll=1):
        seen_types.append(type(noise_rows))
        return real_run(step_fn, state, drive_schedule, noise_rows, unroll=unroll)

    monkeypatch.setattr(_pipeline, "run_continuation", spy_run)

    dyn = _pipeline.DynamicState(
        v=jnp.zeros((n_neurons,), dtype=jnp.float32),
        u=jnp.zeros((n_neurons,), dtype=jnp.float32),
        prev_spikes=jnp.zeros((n_neurons,), dtype=jnp.float32),
        syn_state=jnp.zeros((0,), dtype=jnp.float32),
        H=jnp.ones((n_neurons,), dtype=jnp.float32),
        w=jnp.zeros((0,), dtype=jnp.float32),
        theta_S=jnp.zeros((0,), dtype=jnp.float32),
        aux=jnp.zeros((0,), dtype=jnp.float32),
        b=jnp.zeros((n_neurons,), dtype=jnp.float32),
    )
    init = _pipeline.ContinuationState(dynamic=dyn, prng_key=jax.random.PRNGKey(0))
    sched = jnp.arange(total * n_neurons, dtype=jnp.float32).reshape(total, n_neurons)

    end_chain, kept_chain, idx_chain = _pipeline.run_continuation_strided(
        fake_step, init, sched, stride=5, noise_rows=chain
    )
    end_dense, kept_dense, idx_dense = _pipeline.run_continuation_strided(
        fake_step, init, sched, stride=5, noise_rows=chain.dense()
    )

    assert seen_types[:3] == [NoiseChain, NoiseChain, NoiseChain]
    assert np.array_equal(np.asarray(idx_chain), np.asarray(idx_dense))
    assert np.allclose(np.asarray(kept_chain[0]), np.asarray(kept_dense[0]))
    assert end_chain.step_index == end_dense.step_index == total
    assert end_chain.chunk_index == end_dense.chunk_index == 1


# --- compile_step_fn rejects unwired recording flags -------------------------


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"kernel": "hdp", "record_current_trace": True}, "record_current_trace"),
        ({"kernel": "hdp", "record_u_trace": True}, "record_u_trace"),
        (
            {
                "kernel": "hdp",
                "hdp_rule": "synthetic_presyn_gain",
                "hdp_rule_params": {"k_h": 0.05, "k_w": 0.04, "gamma": 0.0},
                "record_edge_current": True,
            },
            "record_edge_current",
        ),
        (
            {
                "kernel": "hdp",
                "hdp_rule": "synthetic_presyn_gain",
                "hdp_rule_params": {"k_h": 0.05, "k_w": 0.04, "gamma": 0.0},
                "record_current_trace": True,
            },
            "record_current_trace",
        ),
        (
            {
                "kernel": "hdp",
                "hdp_rule": "synthetic_presyn_gain",
                "hdp_rule_params": {"k_h": 0.05, "k_w": 0.04, "gamma": 0.0},
                "record_u_trace": True,
            },
            "record_u_trace",
        ),
        ({"kernel": "baseline", "record_stride": 2}, "record_stride"),
        ({"kernel": "baseline", "record_stride": True}, "record_stride"),
        ({"kernel": "baseline", "record_h_subset": jnp.array([0])}, "record_h_subset"),
        ({"kernel": "baseline", "record_w_subset": jnp.array([0])}, "record_w_subset"),
        ({"kernel": "baseline", "record_dH_components": True}, "record_dH_components"),
    ],
)
def test_compile_step_fn_rejects_unwired_recording_flags(kwargs, match):
    model = _edge_model()
    with pytest.raises(ValueError, match=match):
        _pipeline.compile_step_fn(model, dt_ms=0.5, **kwargs)


# --- memory_report without dynamic_state_from_model or H assumption ----------


def test_memory_report_supports_dense_only_model():
    model = _dense_only_model(n=6)
    sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(recurrent_backend="dense"),
    )
    rep = _pipeline.memory_report(model, sim)
    assert rep["n_neurons"] == 6
    assert rep["n_edges"] == 0
    assert rep["components"]["delay"] == 0
    # v, u, prev_spikes, H, b (5 arrays of length 6, float32)
    assert rep["components"]["dynamic"] == 5 * 6 * 4


def test_memory_report_compact_model_does_not_materialize_edge_weights(monkeypatch):
    from jaxfne import emitters

    model = _compact_edge_model(n=6)
    n_edges = int(model.params["edge_list"].n_edges)
    assert n_edges == 6
    assert model.params["edge_list"].weight.size == 0

    def forbid(*_args, **_kwargs):
        raise AssertionError("memory_report must not materialize edge weights")

    monkeypatch.setattr(_pipeline, "dynamic_state_from_model", forbid)
    monkeypatch.setattr(emitters, "_resolved_edge_weight", forbid)

    sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    rep = _pipeline.memory_report(model, sim)
    assert rep["n_edges"] == n_edges
    # v, u, prev_spikes, H, b (5*6) + syn_state, w (2*6) = 42 float32 elements
    assert rep["components"]["dynamic"] == 42 * 4


def test_memory_report_h_trace_matches_population_and_registered_shapes():
    n = 6
    model = _edge_model(n=n)
    pop_sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(
            recurrent_backend="edge_list",
            enable_hdp=True,
            hdp_params={"h_state_locality": "population", "h_state_dim": 2},
        ),
    )
    pop_rep = _pipeline.memory_report(model, pop_sim)
    # 20 steps, population H_shape=(2,), float32
    assert pop_rep["components"]["recording.H_trace"] == 20 * 2 * 4

    reg_sim = jtfne.simulation(
        duration_ms=10.0,
        dt_ms=0.5,
        seed=1,
        runtime=jtfne.RuntimeConfig(
            recurrent_backend="edge_list",
            enable_hdp=True,
            hdp_params={"hdp_rule": "trace_stdp"},
        ),
    )
    reg_rep = _pipeline.memory_report(model, reg_sim)
    # trace_stdp has h_shape=(2,) -> (n_neurons, 2)
    assert reg_rep["components"]["recording.H_trace"] == 20 * n * 2 * 4


# --- restore_state guards ----------------------------------------------------


def test_restore_state_refuses_float64_without_x64(tmp_path):
    if bool(jax.config.read("jax_enable_x64")):
        pytest.skip("requires jax_enable_x64=False")
    ckpt = tmp_path / "f64_ckpt"
    np.savez(ckpt.with_suffix(".npz"), **{"0": np.array([1.0, 2.0], dtype=np.float64)})
    ckpt.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_v1",
                "n_leaves": 1,
                "leaf_dtypes": ["float64"],
                "static": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="float64"):
        _pipeline.restore_state(ckpt)


def test_restore_state_rejects_mismatched_leaf_dtypes_length(tmp_path):
    ckpt = tmp_path / "bad_len"
    np.savez(
        ckpt.with_suffix(".npz"),
        **{"0": np.array([1.0], dtype=np.float32), "1": np.array([2.0], dtype=np.float32)},
    )
    ckpt.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_v1",
                "n_leaves": 2,
                "leaf_dtypes": ["float32"],
                "static": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leaf_dtypes"):
        _pipeline.restore_state(ckpt)


def test_restore_state_rejects_non_jax_dtype(tmp_path):
    ckpt = tmp_path / "bad_dt"
    np.savez(ckpt.with_suffix(".npz"), **{"0": np.array(["a", "b"])})
    ckpt.with_suffix(".json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_v1",
                "n_leaves": 1,
                "leaf_dtypes": ["<U1"],
                "static": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported JAX dtype"):
        _pipeline.restore_state(ckpt)


# --- Safe LOW guards ---------------------------------------------------------


def test_dynamic_state_explicit_locality_not_overridden_by_hdp_params():
    model = _edge_model(n=6)
    dyn = _pipeline.dynamic_state_from_model(
        model,
        h_state_dim=2,
        h_state_locality="node",
        hdp_params={"h_state_locality": "population", "h_state_dim": 5},
    )
    assert dyn.H.shape == (6, 2)


def test_compile_step_fn_rejects_bool_h_state_dim():
    model = _edge_model(n=6)
    with pytest.raises(ValueError, match="h_state_dim"):
        _pipeline.compile_step_fn(model, dt_ms=0.5, h_state_dim=True)


def test_validate_continuation_delay_state_does_not_call_np_asarray():
    class _ShapeOnlyDelayState:
        def __init__(self, shape: tuple[int, int]):
            self.shape = shape

        def __array__(self, *_args, **_kwargs):
            raise AssertionError("validate_continuation_delay_state must inspect .shape directly")

    model = _edge_model(n=6, delays=2)
    state = _pipeline.continuation_state_from_model(model, seed=0)
    ok_state = state._replace(delay_state=_ShapeOnlyDelayState(tuple(state.delay_state.shape)))
    _pipeline.validate_continuation_delay_state(model, ok_state, continuing=True)

    bad_state = state._replace(delay_state=_ShapeOnlyDelayState((1, 6)))
    with pytest.raises(ValueError, match="delay_state must have shape"):
        _pipeline.validate_continuation_delay_state(model, bad_state, continuing=True)


def test_delay_buffer_shape_rejects_negative_delay():
    model = _edge_model(n=6, delays=-1)
    with pytest.raises(ValueError, match="non-negative"):
        _pipeline._delay_buffer_shape(model)


def test_scan_network_legacy_empty_schedule_raises_value_error():
    model = _edge_model(n=6)
    dyn = _pipeline.dynamic_state_from_model(model)
    sched = jnp.zeros((0, 6), dtype=jnp.float32)
    keys = jnp.zeros((0, 2), dtype=jnp.uint32)

    def noop_step(state, xs_t):
        return state, ()

    with pytest.raises(ValueError, match="n_steps > 0"):
        _pipeline.scan_network(noop_step, dyn, sched, keys)
