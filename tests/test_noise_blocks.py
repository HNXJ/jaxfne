"""Block-wise noise draws are bit-identical to the dense chain schedule and use less memory.

``continuation_noise_schedule`` draws the whole ``(n_steps, n_neurons)`` Gaussian array before the
time scan; ``NoiseChain`` draws it a block of steps at a time inside the scan from the same per-step
keys. Rows, and so spikes, voltages and sources, must not change for any block size, any last
partial block, ensembles, delayed edges and every kernel that takes ``noise_schedule``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import _noise_blocks as nb
from jaxfne import _pipeline
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    simulate_edge_recurrent_izhikevich as izh,
    simulate_edge_recurrent_izhikevich_homeostatic as homeo,
    simulate_edge_recurrent_izhikevich_hdp as hdp,
)
from jaxfne._hdp_registrable_kernel import simulate_edge_recurrent_izhikevich_hdp_registered as reg

DT = 0.5
KEY = jax.random.PRNGKey(17)


@pytest.fixture(autouse=True)
def blocks_at_any_size(monkeypatch):
    """The networks here are small: without the size limit they draw their noise in blocks too."""
    monkeypatch.setattr(nb, "NOISE_DENSE_MAX_VALUES", 0)


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(nb, "NOISE_BLOCK_STEPS", 7)


def _params(n):
    o = jnp.ones((n,))
    return IzhikevichParams(
        a=0.02 * o, b=0.2 * o, c=-65.0 * o, d=8.0 * o, drive=6.0 * o, sign=o, W=jnp.zeros((n, n)),
        v0=-65.0 * o, u0=-13.0 * o, source_scale=o, labels=tuple("E" for _ in range(n)),
        layer_labels=tuple("L4" for _ in range(n)), source_calibration_status="x",
    )


def _edges(n, delay):
    rng = np.random.default_rng(0)
    e = 4 * n
    return EdgeList(
        pre=jnp.asarray(rng.integers(0, n, e), jnp.int32),
        post=jnp.asarray(rng.integers(0, n, e), jnp.int32),
        weight=jnp.asarray(rng.normal(0, 0.3, e).astype(np.float32)),
        receptor_index=jnp.zeros((e,), jnp.int32),
        tau_ms=jnp.full((e,), 5.0),
        delay_steps=jnp.full((e,), delay, jnp.int32) if delay else None,
        delay_storage="per_edge" if delay else "uniform_zero",
        source_calibration_status="x",
    )


def _chain(n_steps, n, counts=None):
    return nb.chain_noise(KEY, n_steps, n, jnp.float32, 5, counts)


@pytest.mark.parametrize("n_steps", [13, 14, 40, 41, 63, 98])
def test_plan_covers_every_step(small_blocks, n_steps):
    plan = nb.noise_block_plan(n_steps)
    if plan is None:
        assert n_steps < 14
        return
    block, n_blocks, rem = plan
    assert block * n_blocks + rem == n_steps and 0 <= rem < block


def test_plan_prefers_a_divisor_and_keeps_a_remainder_otherwise(small_blocks):
    assert nb.noise_block_plan(40) == (8, 5, 0)
    assert nb.noise_block_plan(41)[2] != 0  # prime: the last block is shorter


def test_dense_rows_equal_continuation_noise_schedule():
    ref = _pipeline.continuation_noise_schedule(KEY, 37, 9, jnp.float32)
    np.testing.assert_array_equal(np.asarray(_chain(37, 9).dense()), np.asarray(ref))


def test_ensemble_dense_rows_are_the_member_schedules_side_by_side():
    chain = nb.chain_noise(KEY, 25, 7, jnp.float32, 5, [4, 3])
    from jaxfne._construct_connectivity import ensemble_member_seed

    parts = [
        _pipeline.continuation_noise_schedule(
            jax.random.PRNGKey(ensemble_member_seed(5, m, 2)), 25, c, jnp.float32
        )
        for m, c in enumerate((4, 3))
    ]
    np.testing.assert_array_equal(np.asarray(chain.dense()), np.asarray(jnp.concatenate(parts, axis=1)))


def test_window_is_the_row_slice():
    chain = _chain(30, 6)
    np.testing.assert_array_equal(np.asarray(chain.window(11, 9).dense()), np.asarray(chain.dense())[11:20])


def test_size_mismatch_fails_closed():
    with pytest.raises(ValueError, match="model_sizes sum to"):
        nb.chain_noise(KEY, 20, 8, jnp.float32, 5, [4, 3])


@pytest.mark.parametrize("n_steps", [13, 40, 41, 97])
@pytest.mark.parametrize("counts", [None, [4, 2]])
def test_scan_with_noise_equals_the_dense_scan(small_blocks, n_steps, counts):
    n = 6
    chain = _chain(n_steps, n, counts)
    drive = jnp.linspace(0.0, 1.0, n_steps * n).reshape(n_steps, n)
    idx = jnp.arange(n_steps, dtype=jnp.int32)

    def step(c, xs):
        i, d, z, absent = xs
        assert absent is None
        c2 = 0.9 * c + 0.1 * z + d
        return c2, (c2, jnp.where(z > 0, 1.0, 0.0), i)

    ref = jax.lax.scan(step, jnp.zeros(n), (idx, drive, chain.dense(), None))
    got = jax.jit(lambda: nb.scan_with_noise(step, jnp.zeros(n), (idx, drive, chain, None)))()
    for a, b in zip(jax.tree_util.tree_leaves(ref), jax.tree_util.tree_leaves(got)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_blocks_are_drawn_inside_the_scan_not_up_front(small_blocks):
    """The jaxpr of the blocked scan holds no (n_steps, n) random draw outside the outer scan."""
    n_steps, n = 40, 6
    chain = _chain(n_steps, n)
    jaxpr = jax.make_jaxpr(lambda: nb.scan_with_noise(lambda c, xs: (c + xs[0], c.sum()), jnp.zeros(n), (chain,)))()
    outer = [e for e in jaxpr.jaxpr.eqns if e.primitive.name not in {"scan", "while"}]
    assert not any(v.aval.shape == (n_steps, n) for e in outer for v in e.outvars)


def _run(kernel, kw, edges, n_steps, chain, dense):
    p = _params(8)
    out_chain = kernel(p, edges, n_steps, DT, KEY, noise_schedule=chain, noise_scale=0.5, **kw)
    out_dense = kernel(p, edges, n_steps, DT, KEY, noise_schedule=dense, noise_scale=0.5, **kw)
    return out_chain, out_dense


def _same(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb)
    for x, y in zip(la, lb):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


HDP_KW = {"K_HDP": 0.01, "K_ctrl": 0.15, "K_w_ctrl": 0.001, "tau_0_ms": 20.0, "alpha": 0.01}
REG_KW = {"hdp_rule": "synthetic_presyn_gain", "hdp_rule_params": {"k_h": 0.01, "k_w": 0.02, "gamma": 0.0}}


@pytest.mark.parametrize("n_steps", [40, 41])
@pytest.mark.parametrize("delay", [0, 3])
@pytest.mark.parametrize(
    "kernel,kw",
    [(izh, {}), (homeo, {"k_gain": 1.0}), (homeo, {"k_gain": 1.0, "eta": 0.001}), (hdp, HDP_KW), (reg, REG_KW)],
    ids=["izhikevich", "homeostatic", "homeostatic_plastic", "hdp", "hdp_registered"],
)
def test_kernels_give_the_dense_result(small_blocks, kernel, kw, delay, n_steps):
    chain = _chain(n_steps, 8)
    assert isinstance(chain, nb.NoiseChain) and nb.noise_block_plan(n_steps) is not None
    out_chain, out_dense = _run(kernel, kw, _edges(8, delay), n_steps, chain, chain.dense())
    _same(out_chain, out_dense)


def test_strided_hdp_run_keeps_its_dense_scan(small_blocks):
    chain = _chain(40, 8)
    out_chain, out_dense = _run(hdp, {**HDP_KW, "record_stride": 4}, _edges(8, 0), 40, chain, chain.dense())
    _same(out_chain, out_dense)


def test_wrong_shape_chain_is_refused(small_blocks):
    with pytest.raises(ValueError, match="noise_schedule must have shape"):
        izh(_params(8), _edges(8, 0), 40, DT, KEY, noise_schedule=_chain(40, 7))


@pytest.mark.parametrize("n_steps", [40, 41])  # a block size divides 40; 41 keeps a short last block
@pytest.mark.parametrize("extra", [6, -3])
def test_inputs_of_another_length_than_the_chain_are_refused(small_blocks, n_steps, extra):
    n = 4
    chain = _chain(n_steps, n)
    drive = jnp.zeros((n_steps + extra, n))

    def step(c, xs):
        d, z = xs
        return c + d + z, c

    with pytest.raises(ValueError, match="disagrees"):
        nb.scan_with_noise(step, jnp.zeros(n), (drive, chain))
    with pytest.raises(ValueError):  # the plain scan refuses the same input
        jax.lax.scan(step, jnp.zeros(n), (drive, chain.dense()))
    fit = jnp.zeros((n_steps, n))
    with pytest.raises(ValueError, match="disagrees"):
        nb.scan_with_noise(step, jnp.zeros(n), (fit, chain), length=n_steps - 1)
    # the control: inputs of the chain's length run
    _, ys = nb.scan_with_noise(step, jnp.zeros(n), (fit, chain), length=n_steps)
    assert ys.shape == (n_steps, n)


def _temp_bytes(n_steps, n, blocked):
    p, e = _params(n), _edges(n, 0)

    def f():
        chain = nb.chain_noise(KEY, n_steps, n, jnp.float32)
        ns = chain if blocked else chain.dense()
        return izh(p, e, n_steps, DT, KEY, noise_schedule=ns, noise_scale=0.5,
                   record_v=False, record_sources=False)[1]

    return jax.jit(f).lower().compile().memory_analysis().temp_size_in_bytes


def test_blocked_noise_cuts_the_peak_buffer():
    n_steps, n = 1000, 2000
    dense_bytes = n_steps * n * 4
    dense = _temp_bytes(n_steps, n, blocked=False)
    blocked = _temp_bytes(n_steps, n, blocked=True)
    assert dense >= dense_bytes  # the dense schedule is one buffer of n_steps * n floats
    assert blocked <= dense - 0.8 * dense_bytes


@pytest.mark.parametrize("ensemble", [False, True])
def test_model_routes_give_the_dense_result(monkeypatch, ensemble):
    """Model.simulate with blocked noise equals the same run with the blocked path switched off."""

    def col(name, n, seed):
        cfg = (
            jtfne.Configuration()
            .runtime(duration_ms=40, dt_ms=DT, seed=seed)
            .column(name, layers=["L2/3", "L4"], n=n)
            .cell_types({"E": 0.8, "PV": 0.2})
            .connectivity()
            .set_emitter(family="izhikevich")
            .probes(["spikes", "V_m"])
        )
        return jtfne.construct(cfg)

    model = jtfne.connect(col("V1", 20, 0), col("V2", 16, 1), namespace=("A", "B")) if ensemble else col("V1", 30, 0)
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list", jit=True)

    def sim():
        return jtfne.simulate(model, duration_ms=105.5, dt_ms=DT, seed=3, runtime=rt,
                              record_sources=True, record_fields=False)

    blocked = sim()
    monkeypatch.setattr(nb, "NOISE_BLOCK_STEPS", 10**9)  # no run reaches two blocks: dense array
    model._compiled_cache.clear() if hasattr(model, "_compiled_cache") else None
    from jaxfne import _model_simulate

    _model_simulate._SHARED_COMPILED_CACHE.clear()
    dense = sim()
    for name in ("V_m", "spikes", "sources"):
        np.testing.assert_array_equal(np.asarray(getattr(blocked, name)), np.asarray(getattr(dense, name)))
    assert np.asarray(blocked.spikes).any()


def test_continuation_segments_of_an_ensemble_give_the_dense_result(monkeypatch):
    def col(name, n, seed):
        cfg = (
            jtfne.Configuration()
            .runtime(duration_ms=40, dt_ms=DT, seed=seed)
            .column(name, layers=["L2/3", "L4"], n=n)
            .cell_types({"E": 0.8, "PV": 0.2})
            .connectivity()
            .set_emitter(family="izhikevich")
            .probes(["spikes", "V_m"])
        )
        return jtfne.construct(cfg)

    model = jtfne.connect(col("V1", 12, 0), col("V2", 10, 1), namespace=("A", "B"))
    rt = jtfne.RuntimeConfig(recurrent_backend="edge_list")

    def chained():
        outs, state = [], None
        for i in range(3):
            kw = {} if state is None else {"continuation": state}
            sig, state = jtfne.simulate(model, duration_ms=53.5, dt_ms=DT, seed=3 + i, runtime=rt,
                                        record_sources=True, record_fields=False, return_state=True, **kw)
            outs.append(sig)
        return outs, state

    monkeypatch.setattr(nb, "NOISE_BLOCK_STEPS", 10)  # 107 steps per segment (prime)
    blocked, st_b = chained()
    monkeypatch.setattr(nb, "NOISE_BLOCK_STEPS", 10**9)
    dense, st_d = chained()
    for a, b in zip(blocked, dense):
        for name in ("V_m", "spikes", "sources"):
            np.testing.assert_array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name)))
    np.testing.assert_array_equal(np.asarray(st_b.dynamic.v), np.asarray(st_d.dynamic.v))


def test_small_schedules_stay_dense_and_large_ones_are_drawn_in_blocks(monkeypatch):
    """Blocks save memory on large runs only, and make a small uncompiled run compile longer on every call."""
    from jaxfne._model_simulate import _chain_noise_schedule

    monkeypatch.undo()
    limit = nb.NOISE_DENSE_MAX_VALUES
    assert not nb.draws_in_blocks(1000, 100)  # 0.4 MB of noise: a small run
    assert nb.draws_in_blocks(4000, 20_000)  # 320 MB of noise: a large one
    assert isinstance(_chain_noise_schedule(KEY, 1000, limit // 1000, jnp.float32), jax.Array)
    assert isinstance(_chain_noise_schedule(KEY, 1000, limit // 1000 + 1, jnp.float32), nb.NoiseChain)
    members = [limit // 2000, limit // 2000]
    assert isinstance(_pipeline._ensemble_segment_schedule(members, 5, 200, 1000, jnp.float32), jax.Array)
    members[1] += 1
    assert isinstance(_pipeline._ensemble_segment_schedule(members, 5, 200, 1000, jnp.float32), nb.NoiseChain)
