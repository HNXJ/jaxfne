"""A compiled function kept for reuse never reads the caller's own containers.

A cached function is keyed by the values of its settings, but it is traced again whenever JAX drops
its compiled code (``jax.clear_caches()``) or a trace context changes. If it closed over the caller's
dict or NumPy array, an in-place edit by the caller would be read by that retrace, and a later call
with the original values would hit the old key and run with the edited ones.
"""

from __future__ import annotations

import dataclasses

import jax
import numpy as np
import pytest

import jaxfne as jt
from jaxfne._model_simulate import _clear_shared_compiled_cache, _private_copy

N = 20
RULE = {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0}


@pytest.fixture(autouse=True)
def _fresh_cache():
    _clear_shared_compiled_cache()
    yield
    _clear_shared_compiled_cache()


def _model():
    return jt.construct(jt.suite2_net1_config(seed=11, n=N, duration_ms=50.0, dt_ms=0.5))


def _runtime(rule_params, noise_scale):
    return jt.RuntimeConfig(
        recurrent_backend="edge_list",
        enable_hdp=True,
        hdp_params={
            "hdp_rule": "synthetic_presyn_gain",
            "hdp_rule_params": rule_params,
            "noise_scale": noise_scale,
        },
    )


def _plain_runtime(noise_scale):
    return jt.RuntimeConfig(
        recurrent_backend="edge_list", hdp_params={"noise_scale": noise_scale}, jit=True
    )


def _final(model, kind, runtime):
    if kind == "step":
        s, st = jt.simulate(
            model, duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False,
            return_state=True,
        )
    else:
        sim = jt.simulation(duration_ms=40.0, dt_ms=0.5, seed=5, runtime=runtime)
        s, st = jt.simulate(model, sim, jt.SpikeTrainInput({0: [3.0]}, n_neurons=N), return_state=True)
    return np.concatenate(
        [np.asarray(s.V_m).ravel(), np.asarray(st.dynamic.w).ravel(), np.asarray(st.dynamic.H).ravel()]
    )


def _rule_case():
    rule = dict(RULE)
    return _runtime(rule, 0.2), rule, lambda rule: rule.update(k_w=5.0, k_h=0.5)


def _noise_case():
    noise = np.full((N,), 0.2, np.float32)
    return _runtime(dict(RULE), noise), noise, lambda noise: noise.__setitem__(slice(None), 0.9)


@pytest.mark.parametrize("kind", ["step", "forced"])
@pytest.mark.parametrize("make", [_rule_case, _noise_case], ids=["rule_params", "noise_scale_array"])
def test_a_retraced_segment_does_not_read_an_edited_container(kind, make):
    model = _model()
    reference = _final(model, kind, make()[0])
    _clear_shared_compiled_cache()
    runtime, container, edit = make()
    first = _final(model, kind, runtime)
    edit(container)
    edited = _final(model, kind, runtime)
    assert not np.array_equal(first, edited)  # the edit is a real change (a negative control)
    jax.clear_caches()  # the cached functions are traced again on their next call
    again = _final(model, kind, make()[0])  # original values, new container: hits the first key
    np.testing.assert_array_equal(again, reference)


def test_a_retraced_plain_entry_does_not_read_an_edited_noise_scale():
    model = _model()

    def run(runtime):
        return np.asarray(
            jt.simulate(model, duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False).V_m
        )

    reference = run(_plain_runtime(np.full((N,), 0.2, np.float32)))
    _clear_shared_compiled_cache()
    noise = np.full((N,), 0.2, np.float32)
    runtime = _plain_runtime(noise)
    first = run(runtime)
    noise[:] = 0.9
    assert not np.array_equal(first, run(runtime))
    jax.clear_caches()
    np.testing.assert_array_equal(run(_plain_runtime(np.full((N,), 0.2, np.float32))), reference)


_HDP_BASE = {
    "K_HDP": 0.01, "K_ctrl": 0.15, "K_w_ctrl": 0.001, "tau_0_ms": 20.0, "alpha": 0.01,
    "barrier_c": 0.01, "barrier_d": 0.01, "noise_scale": 0.2,
}


def _rt(**kw):
    return jt.RuntimeConfig(recurrent_backend="edge_list", jit=True, **kw)


def _registered(**extra):
    return {"hdp_rule": "synthetic_presyn_gain", "hdp_rule_params": dict(RULE), "noise_scale": 0.2, **extra}


def _fill(value):
    return lambda container: container.__setitem__(slice(None), value)


def _event_noise():
    noise = np.full((N,), 0.2, np.float32)
    return _rt(edge_delivery="event", hdp_params={"noise_scale": noise}), noise, _fill(0.9)


def _homeostasis(**given):
    arr = np.full((N,), given.pop("value"), np.float32)
    key = given.pop("key")
    base = {**jt.RuntimeConfig().homeostasis_params, "noise_scale": 0.2, key: arr}
    return _rt(enable_homeostasis=True, homeostasis_params=base), arr, _fill(0.9 if key == "noise_scale" else 0.5)


def _size_scale():
    labels = sorted(set(_model().params["emitter"].labels))
    sizes = {label: 1.0 for label in labels}
    runtime = _rt(enable_hdp=True, hdp_params={**_HDP_BASE, "size_scale_by_cell_type": sizes})
    return runtime, sizes, lambda d: d.update({label: 0.5 for label in labels})


def _plasticity_mask():
    n_edges = int(_model().params["edge_list"].n_edges)
    mask = np.ones(n_edges, np.float32)
    return _rt(enable_hdp=True, hdp_params=_registered(plasticity_mask=mask)), mask, _fill(0)


def _plain_rule():
    hp = _registered()
    return _rt(enable_hdp=True, hdp_params=hp), hp["hdp_rule_params"], lambda d: d.update(k_w=5.0, k_h=0.5)


def _plain_v(model, runtime):
    return np.asarray(
        jt.simulate(model, duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False).V_m
    )


def _forced_v(model, runtime):
    sim = jt.simulation(duration_ms=40.0, dt_ms=0.5, seed=5, runtime=runtime)
    return np.asarray(jt.simulate(model, sim, jt.SpikeTrainInput({0: [3.0]}, n_neurons=N)).V_m)


_PER_MODEL_CASES = {
    "event_noise_array": (_event_noise, _plain_v),
    "homeostasis_noise_array": (lambda: _homeostasis(key="noise_scale", value=0.2), _plain_v),
    "homeostasis_r_star_array": (lambda: _homeostasis(key="r_star", value=0.05), _plain_v),
    "hdp_size_scale_dict": (_size_scale, _plain_v),
    "hdp_plasticity_mask": (_plasticity_mask, _plain_v),
    "hdp_rule_params": (_plain_rule, _plain_v),
    "forced_plasticity_mask": (_plasticity_mask, _forced_v),
}


@pytest.mark.parametrize("case", list(_PER_MODEL_CASES))
def test_a_retraced_per_model_entry_does_not_read_an_edited_container(case):
    # These entries live in the Model's own cache, so the reference run needs another Model: on the
    # same one it would leave an entry that the later calls hit.
    make, run = _PER_MODEL_CASES[case]
    reference = run(_model(), make()[0])
    jax.clear_caches()
    model = _model()
    runtime, container, edit = make()
    first = run(model, runtime)
    edit(container)
    assert not np.array_equal(first, run(model, runtime))  # the edit is a real change
    jax.clear_caches()  # the cached functions are traced again on their next call
    np.testing.assert_array_equal(run(model, make()[0]), reference)


def _lif_model():
    from jaxfne import neuronal_tensor as nt

    tensor = nt.NeuronalTensor(
        name="lif-route",
        areas=[nt.Area(
            name="V1",
            layers=[nt.Layer(
                name="L4", n_neurons=6,
                neuron_types=[nt.NeuronType.make("E"), nt.NeuronType.make("PV")])],
            inter_connections=[nt.InterConnection(
                source_layer="L4", source_neuron_type="E", target_layer="L4",
                target_neuron_type="E", mechanism="AMPA", static=nt.StaticParams(dT_ms=5.0),
                delay_ms=1.0)],
        )],
    )
    return jt.construct(tensor, nt.RuntimeConfiguration(seed=0, dt_ms=0.5, emitter="lif", duration_ms=20.0))


def test_a_retraced_lif_entry_does_not_read_an_edited_rule_parameter():
    from jaxfne.hdp_rules_pcl import rule_params

    def make():
        n_edges = int(_lif_model().params["edge_list"].n_edges)
        params = rule_params(
            tau=np.full(n_edges, 10.0), w_max=np.full(n_edges, 5.0), eta=np.full(n_edges, 0.5),
            f=np.full(n_edges, 1.0), lam=np.full(n_edges, 1.0), norm=np.zeros(n_edges),
            group=np.zeros(n_edges, dtype=np.int32), n_groups=1,
        )
        runtime = _rt(enable_hdp=True, hdp_params={"hdp_rule": "pcl_stdp", "hdp_rule_params": params})
        return runtime, params, lambda p: p.__setitem__("eta", p["eta"] * 0.0 + 2.0)

    def run(model, runtime):
        sim = jt.Simulation(
            duration_ms=20.0, dt_ms=0.5, seed=1, poisson_drive={"rate_hz": 50.0, "amplitude": 100.0},
            runtime=runtime,
        )
        return np.asarray(model.simulate(sim).V_m)

    reference = run(_lif_model(), make()[0])
    jax.clear_caches()
    model = _lif_model()
    runtime, params, edit = make()
    first = run(model, runtime)
    edit(params)
    assert not np.array_equal(first, run(model, runtime))  # the edit is a real change
    jax.clear_caches()
    np.testing.assert_array_equal(run(model, make()[0]), reference)


def test_a_retraced_adex_entry_does_not_read_an_edited_edge_gain_schedule():
    cfg = (
        jt.Configuration()
        .network(name="adex60", n=60, cell_types={"E": 0.8, "PV": 0.1, "SOM": 0.1})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
        .connections(name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"},
                     probability=0.2, weight=0.5, mechanism="ampa", delay_ms=2.0, sampling="bernoulli")
        .connections(name="e_som", source={"cell_type": "E"}, target={"cell_type": "SOM"},
                     probability=0.2, weight=1.0, mechanism="ampa", delay_ms=1.3, sampling="bernoulli")
        .connections(name="som_e", source={"cell_type": "SOM"}, target={"cell_type": "E"},
                     probability=0.2, weight=1.0, mechanism="gaba", delay_ms=1.5, sampling="bernoulli")
        .connectivity(edge_seed=11)
    )
    n_steps = 2000

    def make():
        schedule = np.full(n_steps, 1.0)
        sim = jt.Simulation(
            duration_ms=200.0, dt_ms=0.1, runtime=jt.RuntimeConfig(jit=True),
            poisson_drive={
                "n_sources": 560, "rate_hz": 4.0, "weight_nS": 2.5, "mechanism": "ampa",
                "target_cell_types": ["E", "PV", "SOM"], "delay_ms": 2.0, "seed": 7,
            },
            edge_gain={"pre": "E", "post": "E", "schedule": schedule},
        )
        return sim, schedule

    def run(model, sim):
        return np.asarray(model.simulate(sim).V_m)

    reference = run(jt.construct(cfg), make()[0])
    jax.clear_caches()
    model = jt.construct(cfg)
    sim, schedule = make()
    first = run(model, sim)
    schedule[:] = 6.0
    assert not np.array_equal(first, run(model, sim))  # the edit is a real change
    jax.clear_caches()
    np.testing.assert_array_equal(run(model, make()[0]), reference)


def test_a_retraced_dense_entry_does_not_read_an_edited_noise_scale():
    # The dense entry is shared by every Model: its settings are a copy of the caller's.
    model = _model()

    def run(runtime):
        return np.asarray(
            jt.simulate(model, duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False).V_m
        )

    def dense(noise):
        return jt.RuntimeConfig(recurrent_backend="dense", hdp_params={"noise_scale": noise}, jit=True)

    reference = run(dense(np.full((N,), 0.2, np.float32)))
    _clear_shared_compiled_cache()
    noise = np.full((N,), 0.2, np.float32)
    runtime = dense(noise)
    first = run(runtime)
    noise[:] = 0.9
    assert not np.array_equal(first, run(runtime))  # the edit is a real change
    jax.clear_caches()
    np.testing.assert_array_equal(run(dense(np.full((N,), 0.2, np.float32))), reference)


def _numpy_delay_model():
    model = _model()
    edges = model.params["edge_list"]
    delays = np.random.default_rng(0).integers(0, 7, int(edges.n_edges)).astype(np.int32)
    object.__setattr__(
        model, "params",
        {**model.params, "edge_list": dataclasses.replace(edges, delay_steps=delays, delay_storage="per_edge")},
    )
    return model, delays


def test_a_retraced_step_segment_does_not_read_edited_per_edge_delays():
    runtime = jt.RuntimeConfig(recurrent_backend="edge_list", hdp_params={"noise_scale": 0.2})

    def run(model):
        sig, state = jt.simulate(
            model, duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False,
            return_state=True,
        )
        return np.concatenate([np.asarray(sig.V_m).ravel(), np.asarray(state.dynamic.w).ravel()])

    reference = run(_numpy_delay_model()[0])
    _clear_shared_compiled_cache()
    model, delays = _numpy_delay_model()
    first = run(model)
    delays[:] = 0
    assert not np.array_equal(first, run(model))  # the edit is a real change
    jax.clear_caches()
    np.testing.assert_array_equal(run(_numpy_delay_model()[0]), reference)


def test_private_copy_separates_dicts_lists_and_arrays_and_keeps_the_rest():
    arr = np.arange(3)
    tree = {"a": [arr, (1, 2.0)], "b": {"c": arr}, "s": "x", "n": None}
    out = _private_copy(tree)
    assert out["a"][0] is not arr and out["b"]["c"] is not arr
    arr[0] = 99
    assert out["a"][0][0] == 0 and out["b"]["c"][0] == 0
    assert out["a"][1] == (1, 2.0) and out["s"] == "x" and out["n"] is None
