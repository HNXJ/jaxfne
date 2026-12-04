"""C03 spikes-only allocation & host-transfer tests on Izhikevich edge kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    _simulate_edge_recurrent_izhikevich_delayed,
    simulate_edge_recurrent_izhikevich,
)


def _toy_params(n: int = 8, *, delayed: bool = True) -> tuple[IzhikevichParams, EdgeList]:
    params = IzhikevichParams(
        a=jnp.full(n, 0.02, dtype=jnp.float32),
        b=jnp.full(n, 0.2, dtype=jnp.float32),
        c=jnp.full(n, -65.0, dtype=jnp.float32),
        d=jnp.full(n, 8.0, dtype=jnp.float32),
        v0=jnp.full(n, -65.0, dtype=jnp.float32),
        u0=jnp.full(n, -13.0, dtype=jnp.float32),
        drive=jnp.full(n, 10.0, dtype=jnp.float32),
        sign=jnp.ones(n, dtype=jnp.float32),
        W=jnp.zeros((n, n), dtype=jnp.float32),
        source_scale=jnp.ones(n, dtype=jnp.float32),
        labels=("E",) * n,
    )
    edges = EdgeList(
        pre=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        post=jnp.array([1, 2, 3, 0], dtype=jnp.int32),
        weight=jnp.ones(4, dtype=jnp.float32),
        receptor_index=jnp.zeros(4, dtype=jnp.int32),
        tau_ms=jnp.full(4, 5.0, dtype=jnp.float32),
        delay_steps=jnp.array([1, 2, 1, 2], dtype=jnp.int32) if delayed else None,
    )
    return params, edges


@pytest.mark.parametrize("delayed", [False, True])
def test_c03_spikes_only_bitwise_parity_and_byte_reduction(delayed: bool):
    params, edges = _toy_params(16, delayed=delayed)
    fn = _simulate_edge_recurrent_izhikevich_delayed if delayed else simulate_edge_recurrent_izhikevich
    key = jax.random.PRNGKey(11)
    v_full, s_full, src_full, _ = fn(params, edges, 60, 0.5, key)
    v_spk, s_spk, src_spk, _ = fn(params, edges, 60, 0.5, key, record_v=False, record_sources=False)
    assert v_spk is None and src_spk is None
    np.testing.assert_array_equal(np.asarray(s_spk), np.asarray(s_full))
    full_bytes = int(np.asarray(v_full).nbytes + np.asarray(s_full).nbytes + np.asarray(src_full).nbytes)
    spk_bytes = int(np.asarray(s_spk).nbytes)
    assert spk_bytes * 3 == full_bytes  # Exact -66.7% output array size.


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("kw", [{"record_v": 1}, {"record_sources": "no"}])
def test_c03_non_bool_recording_flags_raise_type_error(delayed: bool, kw: dict):
    params, edges = _toy_params(4, delayed=delayed)
    fn = _simulate_edge_recurrent_izhikevich_delayed if delayed else simulate_edge_recurrent_izhikevich
    with pytest.raises(TypeError, match="must be a bool"):
        fn(params, edges, 10, 0.5, jax.random.PRNGKey(0), **kw)
