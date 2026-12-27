"""Switching a recording flag off must not change the simulated spikes.

Under jit, XLA fuses ``current_native`` into the voltage update differently when the source proxy
(which also reads it) is not recorded; the one-ulp difference in ``dv`` flips a threshold crossing
later in a long run. ``_izhikevich_dv_du`` takes ``current_native`` through an optimization barrier
so the update is the same program whichever outputs are kept.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import emitters
from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    simulate_edge_recurrent_izhikevich as kernel,
)
from jaxfne._pipeline import continuation_noise_schedule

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
