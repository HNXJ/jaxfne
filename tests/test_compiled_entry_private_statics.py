"""Compiled entries keep private settings, and spikes do not depend on what is recorded."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import emitters
from jaxfne._model_simulate import _clear_shared_compiled_cache, _private_copy
from jaxfne._pipeline import continuation_noise_schedule
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    simulate_edge_recurrent_izhikevich as kernel,
)
import jaxfne as jt


# A compiled function kept for reuse never reads the caller's own containers.
#
# A cached function is keyed by the values of its settings, but it is traced again whenever JAX drops
# its compiled code (``jax.clear_caches()``) or a trace context changes. If it closed over the caller's
# dict or NumPy array, an in-place edit by the caller would be read by that retrace, and a later call
# with the original values would hit the old key and run with the edited ones.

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


def _batch_v(model, runtime):
    runtime = dataclasses.replace(runtime, vmap=True)
    sim = jt.Simulation(duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False)
    out = np.asarray(model.simulate_batch(sim, n_seeds=2)["V_m"])
    assert getattr(model, "_compiled_cache", None), "simulate_batch did not populate _compiled_cache"
    return out


def _plain_batch_noise():
    noise = np.full((N,), 0.2, np.float32)
    return _rt(hdp_params={"noise_scale": noise}), noise, _fill(0.9)


_BATCH_CASES = {
    "hdp_rule_params": _plain_rule,
    "hdp_plasticity_mask": _plasticity_mask,
    "homeostasis_r_star_array": lambda: _homeostasis(key="r_star", value=0.05),
    "homeostasis_noise_array": lambda: _homeostasis(key="noise_scale", value=0.2),
    "plain_noise_array": _plain_batch_noise,
}


@pytest.mark.parametrize("case", list(_BATCH_CASES))
def test_a_retraced_simulate_batch_does_not_read_an_edited_container(case):
    make = _BATCH_CASES[case]
    reference = _batch_v(_model(), make()[0])
    jax.clear_caches()
    model = _model()
    runtime, container, edit = make()
    first = _batch_v(model, runtime)
    edit(container)
    assert not np.array_equal(first, _batch_v(model, runtime))  # the edit is a real change
    jax.clear_caches()
    np.testing.assert_array_equal(_batch_v(model, make()[0]), reference)


def test_a_retraced_lif_seed_batch_does_not_read_an_edited_rule_parameter():
    from jaxfne._model_simulate import simulate_lif_seed_batch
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
            duration_ms=20.0, dt_ms=0.5, seed=0, poisson_drive={"rate_hz": 50.0, "amplitude": 100.0},
            runtime=runtime,
        )
        return np.asarray(simulate_lif_seed_batch(model, sim, [1, 2])["V_m"])

    reference = run(_lif_model(), make()[0])
    jax.clear_caches()
    model = _lif_model()
    runtime, params, edit = make()
    first = run(model, runtime)
    edit(params)
    assert not np.array_equal(first, run(model, runtime))  # the edit is a real change
    jax.clear_caches()
    np.testing.assert_array_equal(run(model, make()[0]), reference)


def _outer_jit_cases():
    return [
        "homeostasis_disconnected_null",
        "hdp_disconnected_null",
        "registered_hdp_disconnected_null",
        "hdp_with_H0",
        "registered_hdp_with_H0",
    ]


@pytest.mark.parametrize("case", _outer_jit_cases())
def test_first_jit_call_does_not_capture_a_tracer_for_later_plain_calls(case):
    model = _model()
    ablation = None
    if case == "homeostasis_disconnected_null":
        runtime = _rt(enable_homeostasis=True, homeostasis_params={**jt.RuntimeConfig().homeostasis_params, "noise_scale": 0.2})
        ablation = "disconnected_null"
    elif case == "hdp_disconnected_null":
        runtime = _rt(enable_hdp=True, hdp_params=dict(_HDP_BASE))
        ablation = "disconnected_null"
    elif case == "registered_hdp_disconnected_null":
        runtime = _rt(enable_hdp=True, hdp_params=_registered())
        ablation = "disconnected_null"
    elif case == "hdp_with_H0":
        model = model.with_hdp_initial_state(H0=np.full((N,), 1.2, np.float32))
        runtime = _rt(enable_hdp=True, hdp_params=dict(_HDP_BASE))
    elif case == "registered_hdp_with_H0":
        model = model.with_hdp_initial_state(H0=np.full((N,), 1.2, np.float32))
        runtime = _rt(enable_hdp=True, hdp_params=_registered())
    else:
        raise AssertionError(case)

    sim = jt.Simulation(
        duration_ms=40.0, dt_ms=0.5, seed=3, runtime=runtime, record_fields=False, ablation=ablation
    )
    reference = np.asarray(jt.simulate(model, sim).V_m)
    model = _model()
    if case in ("hdp_with_H0", "registered_hdp_with_H0"):
        model = model.with_hdp_initial_state(H0=np.full((N,), 1.2, np.float32))
    try:
        jax.jit(lambda s: s * jnp.mean(jt.simulate(model, sim).V_m))(2.0)
    except jax.errors.ConcretizationTypeError:
        pass  # homeostasis/HDP metadata reads diagnostics on the host after the run
    assert getattr(model, "_compiled_cache", None), "the jit run did not populate _compiled_cache"
    plain = np.asarray(jt.simulate(model, sim).V_m)
    np.testing.assert_array_equal(plain, reference)


# Switching a recording flag off must not change the simulated spikes.
#
# Under jit, XLA fuses ``current_native`` into the voltage update differently when the source proxy
# (which also reads it) is not recorded; the one-ulp difference in ``dv`` flips a threshold crossing
# later in a long run. ``_izhikevich_dv_du`` takes ``current_native`` through an optimization barrier
# so the update is the same program whichever outputs are kept.

DT = 0.5


def _network(n, seed):
    """Random E/I graph, 20 edges per cell, lognormal weights, mixed 2/5 ms receptors."""
    rng = np.random.default_rng(seed)
    e = n * 20
    excit = rng.random(n) < 0.8
    pre = rng.integers(0, n, e, dtype=np.int32)
    post = rng.integers(0, n, e, dtype=np.int32)
    rec = (~excit[pre]).astype(np.int32)
    scale = 20.0 / (e / n)
    w = rng.lognormal(-0.125, 0.5, e).astype(np.float32)
    w *= np.where(rec == 0, np.float32(2.0 * scale), np.float32(-3.2 * scale))
    def full(v):
        return jnp.full((n,), v, jnp.float32)

    params = IzhikevichParams(
        a=full(0.02), b=full(0.2), c=full(-65.0), d=full(8.0),
        drive=jnp.asarray(4.0 + 1.5 * np.random.default_rng(5).random(n), jnp.float32),
        sign=jnp.asarray(np.where(excit, 1.0, -1.0), jnp.float32), W=jnp.zeros((0, 0), jnp.float32),
        v0=full(-65.0), u0=full(-13.0), source_scale=full(1.0),
        labels=tuple("E" if x else "PV" for x in excit),
    )
    edges = EdgeList(
        pre=jnp.asarray(pre), post=jnp.asarray(post), weight=jnp.asarray(w),
        receptor_index=jnp.asarray(rec), tau_ms=jnp.asarray(np.where(rec == 0, 2.0, 5.0), jnp.float32),
        delay_steps=jnp.zeros((0,), jnp.int32), delay_storage="uniform_zero",
    )
    return params, edges


def _spikes(params, edges, n_steps, key, **flags):
    noise = continuation_noise_schedule(key, n_steps, params.v0.shape[0], jnp.float32)
    # Every recorded output leaves the jit (as in Model.simulate): returning only the spikes would
    # let XLA drop the other outputs and hide the difference.
    run = jax.jit(lambda p, nz: kernel(p, edges, n_steps, DT, key, noise_schedule=nz, **flags)[:3])
    return np.asarray(run(params, noise)[1])


@pytest.mark.parametrize("seed", [1, 2])
def test_recording_flags_do_not_change_the_spikes(seed):
    n, n_steps = 1000, 2000
    params, edges = _network(n, 0)
    key = jax.random.PRNGKey(seed)
    ref = _spikes(params, edges, n_steps, key)
    assert ref.sum() > 10_000  # the run is active, so a threshold flip would show
    for flags in ({"record_sources": False}, {"record_v": False}, {"record_v": False, "record_sources": False}):
        got = _spikes(params, edges, n_steps, key, **flags)
        first = np.nonzero((ref != got).any(axis=1))[0][:1]
        assert not first.size, f"{flags}: spikes differ from step {first[0]}"


# The barrier is missing before JAX 0.4.33 and has no differentiation rule through 0.5.2. The
# stand-ins below reproduce both on the installed JAX, which has the rule.


@jax.custom_jvp
def _barrier_without_rule(x):
    return x


@_barrier_without_rule.defjvp
def _no_rule(primals, tangents):
    raise NotImplementedError("Differentiation rule for 'optimization_barrier' not implemented")


def _dv_du_current_grad():
    one = jnp.float32(1.0)
    return jax.grad(lambda c: emitters._izhikevich_dv_du(-65.0 * one, -13.0 * one, c, 0.02, 0.2)[0])(
        jnp.float32(3.0)
    )


def test_barrier_without_a_differentiation_rule_is_wrapped():
    with pytest.raises(NotImplementedError):  # the stand-in fails as the old JAX does
        jax.grad(_barrier_without_rule)(jnp.float32(2.0))
    chosen = emitters._select_optimization_barrier(_barrier_without_rule)
    assert chosen is not _barrier_without_rule
    x = jnp.float32(2.0)
    assert float(chosen(x)) == 2.0
    assert float(jax.grad(lambda y: 3.0 * chosen(y) ** 2)(x)) == 12.0
    assert float(jax.jvp(chosen, (x,), (jnp.float32(0.5),))[1]) == 0.5
    assert float(jax.jit(jax.grad(lambda y: 3.0 * chosen(y) ** 2))(x)) == 12.0


def test_missing_barrier_is_the_identity():
    chosen = emitters._select_optimization_barrier(None)
    x = jnp.arange(3.0)
    np.testing.assert_array_equal(np.asarray(chosen(x)), np.asarray(x))


def test_a_barrier_that_differentiates_is_used_as_it_is():
    native = getattr(jax.lax, "optimization_barrier", None)
    if native is None:
        pytest.skip("this JAX has no optimization_barrier")
    try:
        jax.grad(native)(jnp.float32(1.0))
    except Exception:
        pytest.skip("this JAX has no differentiation rule for optimization_barrier")
    assert emitters._select_optimization_barrier(native) is native


@pytest.mark.parametrize("stand_in", ["no_rule", "missing"])
def test_izhikevich_step_runs_and_differentiates_without_a_usable_barrier(monkeypatch, stand_in):
    params, edges = _network(50, 0)
    key = jax.random.PRNGKey(1)
    noise = continuation_noise_schedule(key, 100, 50, jnp.float32)

    def run(scale):
        p = dataclasses.replace(params, drive=params.drive * scale)
        return kernel(p, edges, 100, DT, key, noise_schedule=noise)[0]

    reference = np.asarray(jax.jit(run)(1.0))
    ref_grad = float(jax.jit(jax.grad(lambda s: jnp.mean(run(s))))(1.0))
    if stand_in == "no_rule":
        monkeypatch.setattr(jax.lax, "optimization_barrier", _barrier_without_rule)
    else:
        monkeypatch.delattr(jax.lax, "optimization_barrier")
    got = np.asarray(jax.jit(run)(1.0))
    got_grad = float(jax.jit(jax.grad(lambda s: jnp.mean(run(s))))(1.0))
    np.testing.assert_allclose(got, reference, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-3)
    assert float(_dv_du_current_grad()) == 1.0
