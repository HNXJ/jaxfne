"""Repeated calls reuse compiled functions and never take stale weights or settings from them.

Continuation segments, forced-spike segments, AdEx chunks and the PRNG chain used to compile again on
every call (each built a new closure or ``jax.jit``). The counts below are XLA backend compiles seen
through ``jax.monitoring``. The ``simulate_batch`` loop over seeds (``vmap=False``) is not covered: it
stays eager, because compiling it changes the last bit, and it still compiles a few small programs on
every call.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import monitoring

import jaxfne as jt
from jaxfne import _model_simulate as ms
from jaxfne import _noise_blocks as nb
from jaxfne import hdp_rule
from jaxfne._model_simulate import _clear_shared_compiled_cache
from jaxfne._noise_blocks import chain_noise
from jaxfne._pipeline import _advance_prng_key
from jaxfne.emitters_adex import simulate_adex_chunks
from jaxfne.validation import _holds_tracer

DT = 0.5
_COMPILES = {"n": 0}


@pytest.fixture(autouse=True, params=["dense_noise", "noise_blocks"])
def noise_form(request, monkeypatch):
    """Small runs hold their noise as an array and large ones as step keys; both pass through the cached functions.

    The runs here have 20 to 50 steps, so blocks need a shorter block as well as no size limit. The
    cache key does not carry these patched constants, so each form starts and ends with an empty cache.
    """
    if request.param == "noise_blocks":
        monkeypatch.setattr(nb, "NOISE_DENSE_MAX_VALUES", 0)
        monkeypatch.setattr(nb, "NOISE_BLOCK_STEPS", 10)
    _clear_shared_compiled_cache()
    yield request.param
    _clear_shared_compiled_cache()


def _count(event, duration, **kwargs):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES["n"] += 1


monitoring.register_event_duration_secs_listener(_count)


def _compiles(fn):
    before = _COMPILES["n"]
    out = fn()
    return out, _COMPILES["n"] - before


def _net(seed=11, n=20):
    return jt.construct(jt.suite2_net1_config(seed=seed, n=n, duration_ms=50.0, dt_ms=DT))


def _column(n, seed):
    cfg = (
        jt.Configuration()
        .runtime(duration_ms=50, dt_ms=DT, seed=seed)
        .column("V1", layers=["L2/3", "L4"], n=n)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m"])
    )
    return jt.construct(cfg)


_HDP = {
    "K_HDP": 0.01, "K_ctrl": 0.15, "K_w_ctrl": 0.001, "tau_0_ms": 20.0, "alpha": 0.01,
    "barrier_c": 0.01, "barrier_d": 0.01, "noise_scale": 0.2,
}
_REG = {
    "hdp_rule": "synthetic_presyn_gain",
    "hdp_rule_params": {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0},
    "noise_scale": 0.2,
}


def _runtime(**kw):
    return jt.RuntimeConfig(recurrent_backend="edge_list", **kw)


def _segments(model, runtime, n_segments=3, ms=10.0):
    """Run chained segments; return the per-segment V hashes' arrays and the compiles of each."""
    state, volts, counts = None, [], []
    for i in range(n_segments):
        kw = {} if state is None else {"continuation": state}

        def run(i=i, kw=kw):
            return jt.simulate(
                model, duration_ms=ms, dt_ms=DT, seed=3 + i, runtime=runtime,
                record_sources=True, record_fields=False, return_state=True, **kw,
            )

        (sig, state), n = _compiles(run)
        volts.append(np.asarray(sig.V_m))
        counts.append(n)
    return volts, counts


def _equal_runs(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize(
    "runtime",
    [
        _runtime(),
        _runtime(enable_hdp=True, hdp_params=dict(_HDP)),
        _runtime(enable_hdp=True, hdp_params=dict(_REG)),
    ],
    ids=["plain", "hdp", "registered_rule"],
)
def test_continuation_segments_after_the_first_compile_nothing(runtime):
    _, counts = _segments(_net(), runtime)
    assert counts[1:] == [0, 0]


def test_ensemble_continuation_segments_after_the_first_compile_nothing():
    ens = jt.connect(_column(20, 1), _column(16, 2), namespace=("A", "B"))
    # each 50-step segment starts later in the run
    _, counts = _segments(ens, _runtime(), n_segments=4, ms=25.0)
    assert counts[1:] == [0, 0, 0]


def test_prng_chain_second_call_compiles_nothing():
    _advance_prng_key(jax.random.PRNGKey(0), 37)
    _, n = _compiles(lambda: _advance_prng_key(jax.random.PRNGKey(1), 37))
    assert n == 0


def test_noise_window_equals_the_exact_length_chain():
    counts = [5, 3]
    key_args = (None, 1300, 8, jnp.float32, 7, counts)
    # a window deep inside a chain longer than one bucket, and the same chain cut at its end
    exact = chain_noise(*key_args).dense()
    for start, length in ((1250, 50), (0, 50), (700, 600)):
        window = chain_noise(*key_args, window=(start, length)).dense()
        assert np.array_equal(np.asarray(window), np.asarray(exact[start : start + length]))


def test_new_weights_are_not_taken_from_the_cache():
    runtime = _runtime()
    a, b = _net(11), _net(12)
    _segments(a, runtime)
    got_b, _ = _segments(b, runtime)  # same structure as a: a cache hit
    _clear_shared_compiled_cache()
    fresh_b, _ = _segments(b, runtime)
    assert _equal_runs(got_b, fresh_b)
    _clear_shared_compiled_cache()
    got_a, _ = _segments(a, runtime)
    assert not _equal_runs(got_a, got_b)  # the two models differ, so the check is not vacuous


def test_new_settings_are_not_taken_from_the_cache():
    model = _net()
    low = _runtime(enable_hdp=True, hdp_params={**_HDP, "noise_scale": 0.2})
    high = _runtime(enable_hdp=True, hdp_params={**_HDP, "noise_scale": 0.6})
    got_low, _ = _segments(model, low)
    got_high, _ = _segments(model, high)
    _clear_shared_compiled_cache()
    fresh_high, _ = _segments(model, high)
    assert _equal_runs(got_high, fresh_high)
    assert not _equal_runs(got_low, got_high)


def _forced_segments(model, runtime, spike_ms, n_segments=3):
    n = int(model.params["emitter"].n_neurons)
    state, volts, counts = None, [], []
    for i in range(n_segments):
        kw = {} if state is None else {"continuation": state}

        def run(i=i, kw=kw):
            return jt.simulate(
                model,
                jt.simulation(duration_ms=10.0, dt_ms=DT, seed=5 + i, runtime=runtime),
                jt.SpikeTrainInput({0: [spike_ms + i]}, n_neurons=n),
                return_state=True,
                **kw,
            )

        (sig, state), c = _compiles(run)
        volts.append(np.asarray(sig.V_m))
        counts.append(c)
    return volts, counts


def test_forced_spike_segments_after_the_first_compile_nothing():
    runtime = _runtime(enable_hdp=True, hdp_params=dict(_REG))
    _, counts = _forced_segments(_net(seed=11, n=10), runtime, 3.0)
    assert counts[1:] == [0, 0]


def test_forced_spike_times_are_not_taken_from_the_cache():
    model = _net(seed=11, n=10)
    runtime = _runtime(enable_hdp=True, hdp_params=dict(_REG))
    early, _ = _forced_segments(model, runtime, 1.0)
    late, _ = _forced_segments(model, runtime, 4.0)
    _clear_shared_compiled_cache()
    fresh_late, _ = _forced_segments(model, runtime, 4.0)
    assert _equal_runs(late, fresh_late)
    assert not _equal_runs(early, late)


def _adex_model(weight):
    cfg = (
        jt.configuration()
        .network(name="V1", n=40, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_e", source={"cell_type": "E"}, target={"cell_type": "E"}, probability=0.5,
            weight=weight, mechanism="AMPA", delay_ms=0.5,
        )
    )
    return jt.construct(cfg)


def _adex_sim():
    return jt.simulation(
        duration_ms=15.0, dt_ms=0.1,
        poisson_drive={
            "n_sources": 4, "rate_hz": 300.0, "weight_nS": 2.0, "mechanism": "AMPA",
            "target_cell_types": ["E", "PV"], "delay_ms": 0.4, "seed": 5,
        },
    )


def _adex_stream(model, chunk_steps):
    gen = simulate_adex_chunks(model, _adex_sim(), chunk_steps=chunk_steps, record_v=True)
    chunks, counts = [], []
    while True:
        try:
            chunk, n = _compiles(lambda: next(gen))
        except StopIteration:
            break
        chunks.append(chunk)
        counts.append(n)
    return chunks, counts


def test_adex_chunks_of_one_length_compile_once():
    chunks, counts = _adex_stream(_adex_model(60.0), 30)
    assert len(chunks) == 5
    assert counts[1:] == [0, 0, 0, 0]


def test_adex_chunks_with_a_shorter_last_chunk_match_one_pass():
    def stream(chunk_steps):
        chunks, _ = _adex_stream(_adex_model(60.0), chunk_steps)
        return chunks

    once = stream(150)
    chunked = stream(40)  # 40 + 40 + 40 + 30 steps: the last chunk has a length of its own
    assert [c["step_stop"] - c["step_start"] for c in chunked] == [40, 40, 40, 30]
    assert np.array_equal(
        np.concatenate([c["V_mV"] for c in chunked], axis=0), once[0]["V_mV"]
    )
    assert np.array_equal(
        np.concatenate([c["spikes"] for c in chunked], axis=0), once[0]["spikes"]
    )
    assert np.any(once[0]["spikes"])  # the comparison is not between empty runs


def _segment_entries():
    return [k for k in ms._SHARED_COMPILED_CACHE if k[0] == "continuation_segment"]


def _continuation_v(model, runtime):
    sig, _ = jt.simulate(
        model, duration_ms=15.0, dt_ms=DT, seed=3, runtime=runtime,
        record_sources=True, record_fields=False, return_state=True,
    )
    return sig.V_m


def test_traced_noise_scale_runs_through_a_continuation_segment():
    # Gradients and vmap over a noise scale worked before the segments were cached: a traced setting
    # has no value to key on and must not be kept.
    model = _net()
    _clear_shared_compiled_cache()

    def loss(s):
        return jnp.mean(_continuation_v(model, _runtime(hdp_params={"noise_scale": s})))

    value, grad = jax.value_and_grad(loss)(0.05)
    assert np.isfinite(float(grad)) and float(grad) != 0.0
    cell_grad = jax.grad(loss)(jnp.full((20,), 0.3))  # a noise scale per cell
    assert cell_grad.shape == (20,) and np.all(np.isfinite(np.asarray(cell_grad)))
    assert np.any(np.asarray(cell_grad) != 0.0)
    scales = jnp.asarray([0.1, 0.2])
    batched = jax.vmap(
        lambda s: _continuation_v(model, _runtime(hdp_params={"noise_scale": s}))
    )(scales)
    assert _segment_entries() == []  # nothing holding a tracer was kept
    # the traced runs equal the runs of concrete values
    np.testing.assert_allclose(float(value), float(loss(0.05)), rtol=1e-6)
    for i, s in enumerate((0.1, 0.2)):
        concrete = _continuation_v(model, _runtime(hdp_params={"noise_scale": s}))
        np.testing.assert_allclose(np.asarray(batched[i]), np.asarray(concrete), atol=1e-5)
    assert not np.array_equal(np.asarray(batched[0]), np.asarray(batched[1]))  # the scales matter
    assert len(_segment_entries()) == 3  # the three concrete values are kept, one function each


def test_compiled_segments_kept_are_bounded(monkeypatch):
    monkeypatch.setattr(ms, "_SEGMENT_CACHE_MAX", 3)
    model = _net()
    _clear_shared_compiled_cache()

    def run(scale):
        return _compiles(
            lambda: _continuation_v(model, _runtime(hdp_params={"noise_scale": scale}))
        )[1]

    scales = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for s in scales:
        run(s)
    assert len(_segment_entries()) == 3
    assert run(scales[-1]) == 0  # the most recent are still there
    assert run(scales[0]) > 0  # the oldest was dropped and compiles again
    assert len(_segment_entries()) == 3


def test_the_segment_cache_survives_threads_using_it_at_once():
    import sys
    import threading

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    _clear_shared_compiled_cache()
    errors = []

    def use(t):
        try:
            for i in range(4000):
                key = ("continuation_segment", (i * (t + 1)) % 60)
                if ms._segment_cache_get(key) is None:
                    ms._segment_cache_put(key, i)
                if t == 0:  # entries of the other routes are added without the segment lock
                    ms._SHARED_COMPILED_CACHE[("simulate_other", i % 7)] = i
        except Exception as exc:  # noqa: BLE001 - any error from the bookkeeping fails the test
            errors.append(repr(exc))

    threads = [threading.Thread(target=use, args=(t,)) for t in range(4)]
    try:
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    finally:
        sys.setswitchinterval(interval)
        _clear_shared_compiled_cache()
    assert errors == []


def test_a_rule_registered_again_under_its_name_is_not_taken_from_the_cache(monkeypatch):
    registry = hdp_rule._REGISTRY
    descriptor, step = registry["synthetic_presyn_gain"]
    model = _net()
    runtime = _runtime(enable_hdp=True, hdp_params=dict(_REG))
    _clear_shared_compiled_cache()
    before, _ = _segments(model, runtime, n_segments=2)

    def strong(ctx):
        return dataclasses.replace(step(ctx), d_theta={"edge_weight": -50 * jnp.ones_like(ctx.w)})

    monkeypatch.setitem(registry, "synthetic_presyn_gain", (descriptor, strong))
    after, _ = _segments(model, runtime, n_segments=2)
    _clear_shared_compiled_cache()
    fresh, _ = _segments(model, runtime, n_segments=2)
    assert _equal_runs(after, fresh)
    assert not _equal_runs(before, after)  # the replaced rule acts, so the check is not vacuous


def _per_edge_delays(model):
    edges = model.params["edge_list"]
    delays = jnp.asarray(np.random.default_rng(0).integers(0, 7, int(edges.n_edges)), jnp.int32)
    object.__setattr__(
        model, "params",
        {**model.params, "edge_list": dataclasses.replace(edges, delay_steps=delays, delay_storage="per_edge")},
    )
    return model


def _forced_v(model, runtime):
    n = int(model.params["emitter"].n_neurons)
    sig, _ = jt.simulate(
        model,
        jt.simulation(duration_ms=10.0, dt_ms=DT, seed=5, runtime=runtime),
        jt.SpikeTrainInput({0: [3.0]}, n_neurons=n),
        return_state=True,
    )
    return sig.V_m


def _jit_first_routes():
    reg = _runtime(enable_hdp=True, hdp_params=dict(_REG))
    ensemble = jt.connect(_column(20, 1), _column(16, 2), namespace=("A", "B"))
    return {
        "plain": (_net(), _runtime(), _continuation_v),
        "per_edge_delays": (_per_edge_delays(_net()), _runtime(), _continuation_v),
        "hdp": (_net(), _runtime(enable_hdp=True, hdp_params=dict(_HDP)), _continuation_v),
        "registered_rule": (_net(), reg, _continuation_v),
        "ensemble": (ensemble, _runtime(), _continuation_v),
        "forced": (_net(n=10), reg, _forced_v),
        "forced_per_edge_delays": (_per_edge_delays(_net(n=10)), reg, _forced_v),
    }


@pytest.mark.parametrize("route", list(_jit_first_routes()))
def test_a_segment_first_run_under_jit_leaves_no_tracer_in_the_cache(route):
    # Everything the cached function reads must be an argument or a value in its key: a jnp array
    # built from constants while tracing is a tracer, and a later plain call with the same key would
    # raise UnexpectedTracerError.
    model, runtime, run = _jit_first_routes()[route]
    _clear_shared_compiled_cache()
    reference = np.asarray(run(model, runtime))
    _clear_shared_compiled_cache()
    try:
        jax.jit(lambda s: s * jnp.mean(run(model, runtime)))(2.0)
    except jax.errors.ConcretizationTypeError:
        pass  # an HDP run reads its diagnostics on the host after the segment, which a trace refuses
    assert _segment_entries(), "the jit run did not reach the cached segment, so the check is vacuous"
    np.testing.assert_array_equal(np.asarray(run(model, runtime)), reference)


def test_the_prng_chain_run_under_jit_first_equals_the_plain_chain():
    key = jax.random.PRNGKey(4)
    under_jit = jax.jit(lambda k: _advance_prng_key(k, 53))(key)
    plain = _advance_prng_key(key, 53)
    for a, b in zip(under_jit, plain):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    window = chain_noise(None, 1300, 8, jnp.float32, 7, [5, 3], window=(1250, 50))
    under_jit = jax.jit(lambda: window.dense())()
    np.testing.assert_array_equal(np.asarray(under_jit), np.asarray(window.dense()))


def test_an_adex_stream_started_under_jit_does_not_change_the_next_stream():
    # The scan cache lives in one stream, so a stream that fails under jit takes nothing with it.
    model = _adex_model(60.0)
    reference, _ = _adex_stream(model, 30)

    def first_chunk(s):
        gen = simulate_adex_chunks(model, _adex_sim(), chunk_steps=30, record_v=True)
        return s * jnp.sum(next(gen)["V_mV"])

    try:
        jax.jit(first_chunk)(2.0)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        pass  # the chunks are NumPy arrays, which a trace cannot make
    again, _ = _adex_stream(model, 30)
    assert len(again) == len(reference) == 5
    for a, b in zip(again, reference):
        np.testing.assert_array_equal(a["V_mV"], b["V_mV"])
        np.testing.assert_array_equal(a["spikes"], b["spikes"])


def _plain_v(model, runtime, ablation=None):
    return jt.simulate(
        model, duration_ms=15.0, dt_ms=DT, seed=3, runtime=runtime, ablation=ablation,
        record_fields=False,
    ).V_m


def _plain_e_silence_v(model, runtime):
    return _plain_v(model, runtime, ablation="E_silence")


def _plain_forced_v(model, runtime):
    n = int(model.params["emitter"].n_neurons)
    sim = jt.simulation(duration_ms=10.0, dt_ms=DT, seed=5, runtime=runtime)
    return jt.simulate(model, sim, jt.SpikeTrainInput({0: [3.0]}, n_neurons=n)).V_m


def _plain_routes():
    reg = _runtime(jit=True, enable_hdp=True, hdp_params=dict(_REG))
    return {
        "plain": (_net, _runtime(jit=True), _plain_v),
        "plain_e_silence": (_net, _runtime(jit=True), _plain_e_silence_v),
        "dense": (_net, jt.RuntimeConfig(recurrent_backend="dense", jit=True), _plain_v),
        "receptor_exponential": (_net, _runtime(jit=True, synaptic_kernel="receptor_exponential"), _plain_v),
        "homeostasis": (_net, _runtime(jit=True, enable_homeostasis=True), _plain_v),
        "hdp": (_net, _runtime(jit=True, enable_hdp=True, hdp_params=dict(_HDP)), _plain_v),
        "registered_rule": (_net, reg, _plain_v),
        "forced": (lambda: _net(n=10), reg, _plain_forced_v),
        "event": (_net, _runtime(jit=True, edge_delivery="event"), _plain_v),
    }


@pytest.mark.parametrize("route", ["ensemble_segment", "plain", "hdp", "registered_rule", "event"])
def test_the_runs_here_draw_their_noise_in_the_named_form(noise_form, monkeypatch, route):
    drawn = []
    rows = nb.NoiseChain.rows

    def spy(self, keys_block):
        drawn.append(int(keys_block[0].shape[0]))
        return rows(self, keys_block)

    monkeypatch.setattr(nb.NoiseChain, "rows", spy)
    if route == "ensemble_segment":
        make, runtime, run = lambda: _jit_first_routes()["ensemble"][0], _runtime(), _continuation_v
    else:
        make, runtime, run = _plain_routes()[route]
    run(make(), runtime)  # 30 steps
    if noise_form == "noise_blocks":
        assert drawn and max(drawn) < 30
    else:
        assert all(n >= 30 for n in drawn)


@pytest.mark.parametrize("route", list(_plain_routes()))
def test_a_plain_first_run_under_jit_keeps_no_tracer_on_the_model(route):
    # The first plain run of a Model inside jit used to store its silence mask as a tracer, and
    # every later plain call on that Model raised UnexpectedTracerError.
    make, runtime, run = _plain_routes()[route]
    _clear_shared_compiled_cache()
    reference = np.asarray(run(make(), runtime))
    model = make()
    try:
        jax.jit(lambda s: s * jnp.mean(run(model, runtime)))(2.0)
    except jax.errors.ConcretizationTypeError:
        pass  # an HDP run reads its diagnostics on the host after the run, which a trace refuses
    assert model._silence_masks, "the jit run did not reach the silence mask, so the check is vacuous"
    assert not _holds_tracer(*model._silence_masks.values())
    np.testing.assert_array_equal(np.asarray(run(model, runtime)), reference)
