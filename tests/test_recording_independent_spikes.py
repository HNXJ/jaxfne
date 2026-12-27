"""Switching a recording flag off must not change the simulated spikes.

Under jit, XLA fuses ``current_native`` into the voltage update differently when the source proxy
(which also reads it) is not recorded; the one-ulp difference in ``dv`` flips a threshold crossing
later in a long run. ``_izhikevich_dv_du`` takes ``current_native`` through an optimization barrier
so the update is the same program whichever outputs are kept.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
