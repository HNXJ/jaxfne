"""Izhikevich edge-list route: event-driven spike delivery (RuntimeConfig(edge_delivery="event"))."""

from __future__ import annotations

import copy
import pickle
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._noise_blocks import NoiseChain, chain_noise, noise_block_plan
from jaxfne._runtime_config import RuntimeConfig
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    _izhikevich_event_plan,
    simulate_edge_recurrent_izhikevich,
)
from jaxfne.validation import _holds_tracer

DT_MS = 0.5


def _net(n=120, seed=0, n_delay=1, taus=(2.0, 5.0), fan_out=6, hub=False, dtype=jnp.float64, drive=5.5):
    """E/I network on an explicit edge list: signed per-edge weights, receptor-indexed time constants,
    integer delays in ``[0, n_delay)`` and, with ``hub``, one cell that reaches every other cell."""
    rng = np.random.default_rng(seed)
    inh = np.arange(n) >= int(0.8 * n)
    pre = np.repeat(np.arange(n), fan_out)
    post = rng.integers(0, n, pre.size)
    if hub:
        pre = np.concatenate([pre, np.zeros(n, np.int64)])
        post = np.concatenate([post, np.arange(n)])
    keep = pre != post
    pre, post = pre[keep], post[keep]
    rec = rng.integers(0, len(taus), pre.size)
    weight = rng.uniform(0.5, 3.0, pre.size) * np.where(inh[pre], -1.0, 1.0)
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype),
        u0=jnp.full((n,), -13.0, dtype),
        a=jnp.where(inh, 0.1, 0.02).astype(dtype),
        b=jnp.full((n,), 0.2, dtype),
        c=jnp.full((n,), -65.0, dtype),
        d=jnp.where(inh, 2.0, 8.0).astype(dtype),
        drive=jnp.full((n,), drive, dtype),
        sign=jnp.where(inh, -1.0, 1.0).astype(dtype),
        W=jnp.zeros((n, n), dtype),
        source_scale=jnp.ones((n,), dtype),
        labels=tuple("PV" if i else "E" for i in inh),
        layer_labels=("L4",) * n,
        source_calibration_status="uncalibrated_izhikevich_native_current",
    )
    edges = EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(weight, dtype),
        receptor_index=jnp.asarray(rec, jnp.int32),
        tau_ms=jnp.asarray(np.asarray(taus)[rec], dtype),
        delay_steps=jnp.asarray(rng.integers(0, n_delay, pre.size), jnp.int32),
    )
    return params, edges


def _run(params, edges, n_steps, delivery, dtype="float64", **kw):
    return simulate_edge_recurrent_izhikevich(
        params, edges, n_steps, DT_MS, jax.random.PRNGKey(4), dtype=dtype, edge_delivery=delivery, **kw
    )


def _assert_same_run(params, edges, n_steps, **kw):
    ref = _run(params, edges, n_steps, "all_edges", **kw)
    got = _run(params, edges, n_steps, "event", **kw)
    assert np.asarray(ref[1]).sum() > 20, "fixture must spike"
    assert np.array_equal(np.asarray(ref[1]), np.asarray(got[1]))
    # Rounding differences of 1e-16 grow with the network's own dynamics (they pass 1e-6 mV within
    # a few hundred steps here), so the traces agree to 1e-3 while every spike is the same.
    np.testing.assert_allclose(np.asarray(got[0]), np.asarray(ref[0]), atol=1e-3, rtol=0)
    np.testing.assert_allclose(np.asarray(got[2]), np.asarray(ref[2]), atol=1e-3, rtol=0)
    return ref, got


@pytest.mark.x64
@pytest.mark.parametrize(
    "kw",
    [
        {},  # zero delays, two time constants
        {"n_delay": 5, "taus": (2.0, 5.0, 20.0)},  # mixed delays, three receptors
        {"hub": True, "n_delay": 3, "taus": (2.0, 100.0)},  # one cell with a fan-out far above the rest
    ],
    ids=["zero_delay", "mixed_delays_3tau", "uneven_fanout_hub"],
)
def test_kernel_event_equals_all_edges_in_float64(kw):
    params, edges = _net(**kw)
    _assert_same_run(params, edges, 500)


@pytest.mark.x64
def test_burst_runs_the_all_edges_tier_and_drops_no_spike():
    """A synchronous pulse makes more cells spike than the largest capacity tier holds."""
    n = 200
    params, edges = _net(n=n, fan_out=40, n_delay=3)
    plan = _izhikevich_event_plan(params, edges, "float64", DT_MS)
    assert plan.info["tiers"], "fixture must have capacity tiers"
    pulse = np.zeros((300, n))
    pulse[20] = 60.0
    ref, got = _assert_same_run(params, edges, 300, drive_schedule=jnp.asarray(pulse))
    per_step = np.asarray(ref[1]).sum(axis=1)
    assert per_step.max() > max(plan.info["tiers"]), "the burst must overflow every tier"
    assert per_step.min() <= min(plan.info["tiers"]), "ordinary steps must use a small tier"


@pytest.mark.x64
def test_state_is_kept_per_target_and_time_constant():
    params, edges = _net(n_delay=3, taus=(2.0, 5.0, 20.0))
    final = _run(params, edges, 40, "event")[3]
    assert final["event_syn_state"].shape == (120, 3)
    for per_edge in ("syn_state", "presynaptic_drive_trace", "edge_current_trace"):
        assert per_edge not in final
    plan = _izhikevich_event_plan(params, edges, "float64", DT_MS)
    assert plan.info["n_time_constants"] == 3 and plan.info["n_sources"] <= 120 * 3


@pytest.mark.x64
def test_silence_mask_and_drive_schedule_are_honoured():
    params, edges = _net(n_delay=2)
    mask = jnp.asarray((np.arange(120) % 5 != 0).astype(np.float64))
    sched = jnp.asarray(np.random.default_rng(2).uniform(0.0, 2.0, (300, 120)))
    _assert_same_run(params, edges, 300, silence_mask=mask, drive_schedule=sched)


@pytest.mark.parametrize("n_steps", [240, 233], ids=["whole_blocks", "blocks_and_remainder"])
def test_noise_blocks_give_the_event_kernel_the_dense_noise_rows(n_steps):
    """A run of two or more noise blocks draws its rows inside the scan: the same rows as the array."""
    params, edges = _net(n=60, dtype=jnp.float32, n_delay=2)
    chain = chain_noise(jax.random.PRNGKey(7), n_steps, 60, jnp.float32)
    assert isinstance(chain, NoiseChain) and noise_block_plan(n_steps) is not None
    sched = jnp.asarray(np.random.default_rng(2).uniform(0.0, 2.0, (n_steps, 60)), jnp.float32)
    for drive in (None, sched):  # the drive rows ride the same scan as the noise rows
        blocked = _run(
            params, edges, n_steps, "event", dtype="float32", noise_schedule=chain, drive_schedule=drive
        )
        dense = _run(
            params, edges, n_steps, "event", dtype="float32", noise_schedule=chain.dense(), drive_schedule=drive
        )
        assert np.asarray(dense[1]).sum() > 20, "fixture must spike"
        for a, b in zip(blocked[:3], dense[:3]):
            assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.x64
def test_route_with_a_block_remainder_equals_default():
    model = _model()
    ref = model.simulate(_sim("all_edges", steps=233))
    got = model.simulate(_sim("event", steps=233))
    assert np.asarray(ref.spikes).sum() > 50, "fixture must spike"
    assert np.array_equal(np.asarray(got.spikes), np.asarray(ref.spikes))


@pytest.mark.x64
def test_edge_free_network_runs():
    params, edges = _net(n=10, fan_out=0)
    assert edges.n_edges == 0
    ref = _run(params, edges, 60, "all_edges")
    got = _run(params, edges, 60, "event")
    assert np.array_equal(np.asarray(ref[1]), np.asarray(got[1]))


def test_float32_keeps_the_rate():
    """float32 sums part from the default by rounding; the run stays the same dynamical object."""
    params, edges = _net(n=150, dtype=jnp.float32, n_delay=3)
    ref = np.asarray(_run(params, edges, 800, "all_edges", dtype="float32")[1])
    got = np.asarray(_run(params, edges, 800, "event", dtype="float32")[1])
    assert ref.sum() > 50
    assert abs(int(got.sum()) - int(ref.sum())) <= 0.1 * ref.sum()


def test_kernel_refuses_what_it_cannot_realize():
    params, edges = _net(n=30, dtype=jnp.float32)
    with pytest.raises(ValueError, match="record_edge_current"):
        _run(params, edges, 5, "event", dtype="float32", record_edge_current=True)
    with pytest.raises(ValueError, match="init_state or step_indices"):
        _run(params, edges, 5, "event", dtype="float32", init_state={"v": params.v0})
    with pytest.raises(ValueError, match="init_state or step_indices"):
        _run(params, edges, 5, "event", dtype="float32", step_indices=jnp.arange(5))
    with pytest.raises(ValueError, match="edge_delivery must be"):
        _run(params, edges, 5, "sparse", dtype="float32")
    plan = _izhikevich_event_plan(params, edges, "float32", DT_MS)
    with pytest.raises(ValueError, match="only with edge_delivery='event'"):
        _run(params, edges, 5, "all_edges", dtype="float32", event_plan=plan)
    other, _ = _net(n=31, dtype=jnp.float32)
    with pytest.raises(ValueError, match="built for 30 neurons"):
        _run(other, edges, 5, "event", dtype="float32", event_plan=plan)

    jitted = jax.jit(lambda e: _run(params, e, 5, "event", dtype="float32")[1])
    with pytest.raises(ValueError, match="must be concrete"):
        jitted(edges)


def test_more_than_sixteen_time_constants_are_refused():
    params, edges = _net(n=60, dtype=jnp.float32, taus=tuple(range(1, 18)), fan_out=20)
    with pytest.raises(ValueError, match="at most 16"):
        _run(params, edges, 5, "event", dtype="float32")


def test_a_plan_with_traced_edges_is_refused_not_a_zero_gradient():
    """The plan holds the weights it was built from, so a traced weight would reach no output."""
    params, edges = _net(n=30, dtype=jnp.float32)
    plan = _izhikevich_event_plan(params, edges, "float32", DT_MS)

    def total_v(w):
        run = _run(params, replace(edges, weight=w), 20, "event", dtype="float32", event_plan=plan)
        return jnp.sum(run[0])

    with pytest.raises(ValueError, match="event_plan.*concrete"):
        jax.grad(total_v)(edges.weight)
    with pytest.raises(ValueError, match="event_plan.*concrete"):
        jax.jit(total_v)(edges.weight)


def test_a_plan_is_used_only_at_the_step_and_dtype_it_was_built_for():
    params, edges = _net(n=30, dtype=jnp.float32)
    plan = _izhikevich_event_plan(params, edges, "float32", DT_MS)
    key = jax.random.PRNGKey(4)
    with pytest.raises(ValueError, match="dt_ms"):
        simulate_edge_recurrent_izhikevich(
            params, edges, 5, DT_MS / 2, key, dtype="float32", edge_delivery="event", event_plan=plan
        )
    ok = _run(params, edges, 5, "event", dtype="float32", event_plan=plan)
    assert np.array_equal(np.asarray(ok[1]), np.asarray(_run(params, edges, 5, "event", dtype="float32")[1]))


@pytest.mark.x64
def test_a_plan_is_not_used_at_another_dtype():
    params, edges = _net(n=30, dtype=jnp.float64)
    plan = _izhikevich_event_plan(params, edges, "float64", DT_MS)
    with pytest.raises(ValueError, match="dtype"):
        _run(params, edges, 5, "event", dtype="float32", event_plan=plan)


def test_a_plan_is_refused_for_different_edges():
    params, edges = _net(n=30, dtype=jnp.float32, n_delay=3)
    plan = _izhikevich_event_plan(params, edges, "float32", DT_MS)
    other_weight = replace(edges, weight=edges.weight * 1.5)
    other_delay = replace(edges, delay_steps=(edges.delay_steps + 1) % 3)
    other_tau = replace(edges, tau_ms=edges.tau_ms * 2.0)
    other_post = replace(edges, post=(edges.post + 1) % 30)
    for bad in (other_weight, other_delay, other_tau, other_post):
        with pytest.raises(ValueError, match="event_plan"):
            _run(params, bad, 5, "event", dtype="float32", event_plan=plan)
    ok = _run(params, edges, 5, "event", dtype="float32", event_plan=plan)
    assert np.array_equal(np.asarray(ok[1]), np.asarray(_run(params, edges, 5, "event", dtype="float32")[1]))


def test_a_plan_is_refused_for_different_presynaptic_sign():
    params, edges = _net(n=30, dtype=jnp.float32)
    mag_edges = replace(
        edges,
        weight=jnp.zeros((0,), jnp.float32),
        weight_storage="magnitude_times_presynaptic_sign",
        weight_magnitude=jnp.asarray(1.5, jnp.float32),
    )
    plan = _izhikevich_event_plan(params, mag_edges, "float32", DT_MS)
    flipped = replace(params, sign=-params.sign)
    with pytest.raises(ValueError, match="event_plan"):
        _run(flipped, mag_edges, 5, "event", dtype="float32", event_plan=plan)
    ok = _run(params, mag_edges, 5, "event", dtype="float32", event_plan=plan)
    assert np.array_equal(np.asarray(ok[1]), np.asarray(_run(params, mag_edges, 5, "event", dtype="float32")[1]))


def test_the_plan_builds_under_an_outer_jit_with_concrete_edges():
    """Edges and parameters closed over by a jit are concrete: the tables are built, none a tracer."""
    params, edges = _net(n=40, dtype=jnp.float32, n_delay=3)
    eager = _run(params, edges, 30, "event", dtype="float32")
    jitted = jax.jit(lambda: _run(params, edges, 30, "event", dtype="float32"))()
    for a, b in zip(eager[:3], jitted[:3]):
        assert np.array_equal(np.asarray(a), np.asarray(b))

    cache: dict = {}
    jax.jit(lambda: _run(
        params, edges, 5, "event", dtype="float32",
        event_plan=_izhikevich_event_plan(params, edges, "float32", DT_MS, cache=cache),
    )[1])()
    (plan,) = cache.values()
    assert not _holds_tracer(plan.src_pre, plan.src_lag, plan.decay)
    reused = _run(params, edges, 30, "event", dtype="float32", event_plan=plan)
    assert np.array_equal(np.asarray(reused[1]), np.asarray(eager[1]))


# ---- Model.simulate ----------------------------------------------------------------------


def _model(n=150):
    return jtfne.construct(
        jtfne.configuration().network(n=n, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy").probe(name="p", n_contacts=4))


def _sim(delivery="all_edges", steps=300, dtype="float64", **rt):
    runtime = RuntimeConfig(recurrent_backend="edge_list", edge_delivery=delivery, dtype=dtype, **rt)
    return jtfne.Simulation(duration_ms=steps * DT_MS, dt_ms=DT_MS, seed=3, runtime=runtime, record_fields=False)


@pytest.mark.x64
def test_route_event_equals_default_and_records_delivery():
    model = _model()
    ref = model.simulate(_sim())
    got = model.simulate(_sim("event"))
    assert np.asarray(ref.spikes).sum() > 50, "fixture must spike"
    assert np.array_equal(np.asarray(got.spikes), np.asarray(ref.spikes))
    np.testing.assert_allclose(np.asarray(got.V_m), np.asarray(ref.V_m), atol=1e-6, rtol=0)
    assert "edge_delivery" not in ref.metadata
    rec = got.metadata["edge_delivery"]
    assert rec["mode"] == "event" and rec["n_time_constants"] == 2 and rec["tiers"]
    assert got.metadata["recurrent_backend"] == "edge_list"


@pytest.mark.x64
def test_route_reuses_tables_and_compiled_function():
    model = _model(60)
    model.simulate(_sim("event", steps=80, jit=True))
    n_plans, n_fns = len(model._event_plans), len(model._compiled_cache)
    assert n_plans == 1 and n_fns == 1
    a = model.simulate(_sim("event", steps=80, jit=True))
    assert (len(model._event_plans), len(model._compiled_cache)) == (n_plans, n_fns)
    eager = model.simulate(_sim("event", steps=80, jit=False))
    assert np.array_equal(np.asarray(a.spikes), np.asarray(eager.spikes))


@pytest.mark.x64
def test_the_plan_hash_holds_the_weights():
    """Two edge lists that differ only in a weight are two plans, and each runs as the default does."""
    params, edges = _net(n=60)
    heavier = replace(edges, weight=edges.weight * 1.5)
    cache: dict = {}
    first = _izhikevich_event_plan(params, edges, "float64", DT_MS, cache=cache)
    second = _izhikevich_event_plan(params, heavier, "float64", DT_MS, cache=cache)
    assert second is not first and second.fingerprint != first.fingerprint and len(cache) == 2
    assert _izhikevich_event_plan(params, edges, "float64", DT_MS, cache=cache) is first
    for plan, e in ((first, edges), (second, heavier)):
        ref = _run(params, e, 300, "all_edges")
        got = _run(params, e, 300, "event", event_plan=plan)
        assert np.asarray(ref[1]).sum() > 20 and np.array_equal(np.asarray(ref[1]), np.asarray(got[1]))


def _edit_weights(model, factor):
    """Scale the weights of a constructed model (its edge list stores one magnitude, not per-edge weights)."""
    edges = model.params["edge_list"]
    field = "weight_magnitude" if edges.weight_magnitude is not None else "mechanism_weight_magnitude_table"
    edited = replace(edges, **{field: getattr(edges, field) * factor})
    object.__setattr__(model, "params", {**model.params, "edge_list": edited})


@pytest.mark.x64
def test_edited_weights_reach_the_compiled_event_function():
    """The compile key carries the plan's hash: the function closes over that plan's tables."""
    model = _model()
    first = model.simulate(_sim("event", steps=300, jit=True))
    _edit_weights(model, 2.5)
    got = model.simulate(_sim("event", steps=300, jit=True))
    ref = model.simulate(_sim("all_edges", steps=300, jit=True))
    assert not np.array_equal(np.asarray(first.spikes), np.asarray(got.spikes)), "the edit must act"
    assert np.array_equal(np.asarray(got.spikes), np.asarray(ref.spikes))
    assert len(model._event_plans) == 2


def _column(n, seed):
    cfg = (
        jtfne.Configuration()
        .runtime(duration_ms=50, dt_ms=DT_MS, seed=seed)
        .column("V1", layers=["L2/3", "L4"], n=n)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


@pytest.mark.x64
def test_ensemble_members_keep_their_noise_domains_on_the_event_route():
    """Each member draws its own noise rows from the run seed: the same as the default route, for
    every seed, on one Model whose compiled event function is reused."""
    model = jtfne.connect(_column(20, 1), _column(16, 2), namespace=("A", "B"))
    spikes = {}
    for seed in (3, 4):
        runs = {}
        for delivery in ("all_edges", "event"):
            runtime = RuntimeConfig(recurrent_backend="edge_list", edge_delivery=delivery, dtype="float64", jit=True)
            sim = jtfne.Simulation(duration_ms=150.0, dt_ms=DT_MS, seed=seed, runtime=runtime, record_fields=False)
            runs[delivery] = np.asarray(model.simulate(sim).spikes)
        assert runs["all_edges"].sum() > 50, "fixture must spike"
        assert np.array_equal(runs["event"], runs["all_edges"])
        spikes[seed] = runs["event"]
    assert not np.array_equal(spikes[3], spikes[4]), "the seed must act"


def test_model_pickles_after_an_event_run_and_rebuilds_its_tables():
    """The kept delivery tables hold local closures: they are left out of a pickled or copied Model."""
    model = _model(40)
    sim = _sim("event", steps=30, dtype="float32", jit=False)
    ref = model.simulate(sim)
    assert model._event_plans, "the run must have kept its tables"
    for clone in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        assert not getattr(clone, "_event_plans", None)
        assert np.array_equal(np.asarray(clone.simulate(sim).spikes), np.asarray(ref.spikes))
        assert clone._event_plans
    assert model._event_plans, "pickling must not touch the original"


@pytest.mark.x64
def test_route_disconnected_null_ablation_matches_default():
    model = _model(60)
    sim = jtfne.Simulation(duration_ms=60.0, dt_ms=DT_MS, seed=3, ablation="disconnected_null",
                           runtime=RuntimeConfig(recurrent_backend="edge_list", dtype="float64"), record_fields=False)
    ref = model.simulate(sim)
    got = model.simulate(jtfne.Simulation(
        duration_ms=60.0, dt_ms=DT_MS, seed=3, ablation="disconnected_null", record_fields=False,
        runtime=RuntimeConfig(recurrent_backend="edge_list", dtype="float64", edge_delivery="event")))
    assert np.array_equal(np.asarray(ref.spikes), np.asarray(got.spikes))


def test_route_refuses_the_routes_that_do_not_realize_event():
    model = _model(40)
    hdp = {**RuntimeConfig().hdp_params, "K_HDP": 0.5, "K_ctrl": 0.2, "alpha": 0.1}
    cases = {
        "the dense Izhikevich backend": dict(recurrent_backend="dense"),
        "the homeostasis kernel": dict(recurrent_backend="edge_list", enable_homeostasis=True),
        "the HDP kernel": dict(recurrent_backend="edge_list", enable_hdp=True, hdp_params=hdp),
        "the receptor_exponential synaptic kernel": dict(
            recurrent_backend="edge_list", synaptic_kernel="receptor_exponential"),
    }
    for route, kw in cases.items():
        sim = jtfne.Simulation(duration_ms=5.0, dt_ms=DT_MS, runtime=RuntimeConfig(edge_delivery="event", **kw))
        with pytest.raises(ValueError, match=route.replace("(", r"\(").replace(")", r"\)")):
            model.simulate(sim)
    sim = _sim("event", steps=10, dtype="float32")
    with pytest.raises(ValueError, match="the continuation path"):
        model.simulate(sim, return_state=True)
    with pytest.raises(ValueError, match="plain Izhikevich edge-list simulate route"):
        model.simulate_batch(sim, n_seeds=2)
    with pytest.raises(ValueError, match="emitter family"):
        jtfne.construct(
            jtfne.configuration().network(n=8, cell_types={"E": 1.0}).emitter(family="lif")
            .field(domain="laminar_column", conductivity="proxy").probe(name="p", n_contacts=4)
        ).simulate(jtfne.Simulation(duration_ms=2.0, dt_ms=DT_MS, runtime=RuntimeConfig(edge_delivery="event")))


def test_default_delivery_is_all_edges_and_the_value_is_validated():
    assert RuntimeConfig().edge_delivery == "all_edges"
    with pytest.raises(ValueError, match="edge_delivery must be"):
        RuntimeConfig(edge_delivery="sparse")
