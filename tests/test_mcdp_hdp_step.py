"""MCDP as an outer-loop HDP step, simple form (Hamm 2026-10-20, P-039): W' = clip(W + eta * xi * W * m)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from jaxfne.optim.gsdr import mcdp_hdp_step

W = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32)
M = np.array([-1.5, 0.25, 1.0, 2.0], dtype=np.float32)


def test_step_is_eta_xi_w_m():
    key = jax.random.PRNGKey(3)
    xi = np.asarray(jax.random.normal(key, W.shape, dtype=W.dtype))
    assert np.all(xi != 0), "fixture must draw non-zero noise"
    out = np.asarray(mcdp_hdp_step(W, M, key, eta=0.3))
    assert_allclose(out, np.clip(W + 0.3 * xi * W * M, 0.0, None), rtol=1e-6)


def test_factors_change_the_update():
    key = jax.random.PRNGKey(3)
    a = np.asarray(mcdp_hdp_step(W, M, key, eta=0.3))
    b = np.asarray(mcdp_hdp_step(W, 2.0 * M, key, eta=0.3))
    assert not np.allclose(a, b)


def test_zero_eta_and_zero_factors_are_identity():
    key = jax.random.PRNGKey(0)
    assert_allclose(np.asarray(mcdp_hdp_step(W, M, key, eta=0.0)), W)
    assert_allclose(np.asarray(mcdp_hdp_step(W, np.zeros_like(M), key, eta=0.3)), W)


def test_seed_changes_the_update():
    a = np.asarray(mcdp_hdp_step(W, M, jax.random.PRNGKey(1), eta=0.3))
    b = np.asarray(mcdp_hdp_step(W, M, jax.random.PRNGKey(2), eta=0.3))
    assert not np.allclose(a, b)


def test_w_max_bounds_the_weights():
    out = np.asarray(mcdp_hdp_step(W, 50.0 * M, jax.random.PRNGKey(5), eta=1.0, w_max=3.0))
    assert out.min() >= 0.0 and out.max() <= 3.0
    unclipped = W + 1.0 * np.asarray(jax.random.normal(jax.random.PRNGKey(5), W.shape)) * W * 50.0 * M
    assert unclipped.max() > 3.0 or unclipped.min() < 0.0, "fixture must hit a bound"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(eta=-0.1),
        dict(eta=0.1, w_max=0.0),
        dict(eta=0.1, w_max=-1.0),
        dict(eta=float("nan")),
        dict(eta=float("inf")),
        dict(eta=0.1, w_max=float("nan")),
        dict(eta=0.1, w_max=float("inf")),
        dict(eta=True),
        dict(eta=np.bool_(True)),
        dict(eta=np.array(True)),
        dict(eta=jnp.bool_(True)),
        dict(eta="0.1"),
        dict(eta=b"12"),
        dict(eta=bytearray(b"12")),
        dict(eta=1 + 2j),
        dict(eta=10**400),
        dict(eta=None),
        dict(eta=0.1, w_max=True),
        dict(eta=0.1, w_max=np.bool_(True)),
        dict(eta=0.1, w_max=np.array(True)),
        dict(eta=0.1, w_max=jnp.bool_(True)),
        dict(eta=0.1, w_max="3.0"),
        dict(eta=0.1, w_max=b"12"),
        dict(eta=0.1, w_max=bytearray(b"12")),
        dict(eta=0.1, w_max=1 + 2j),
        dict(eta=0.1, w_max=10**400),
    ],
)
def test_refuses_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        mcdp_hdp_step(W, M, jax.random.PRNGKey(0), **kwargs)


def test_refuses_non_floating_weights_and_invalid_mcdp_dtype():
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError):
        mcdp_hdp_step(np.array([1, 2, 3, 4], dtype=np.int32), M, key, eta=0.1)
    with pytest.raises(ValueError):
        mcdp_hdp_step(np.array([True, False, True, False]), M, key, eta=0.1)
    with pytest.raises(ValueError):
        mcdp_hdp_step(np.array([1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j]), M, key, eta=0.1)
    with pytest.raises(ValueError):
        mcdp_hdp_step(W, np.array([1 + 2j, 0.0, 0.0, 0.0]), key, eta=0.1)
    with pytest.raises(ValueError):
        mcdp_hdp_step(W, np.array([True, False, True, False]), key, eta=0.1)


def test_zero_eta_with_nonfinite_mcdp_does_not_poison_weights_or_grad():
    key = jax.random.PRNGKey(0)
    m_bad = jnp.array([np.nan, np.inf, -np.inf, 1.0], dtype=jnp.float32)
    w = jnp.asarray(W)
    out = mcdp_hdp_step(w, m_bad, key, eta=0.0)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert_allclose(np.asarray(out), W)

    out_cap = mcdp_hdp_step(w, m_bad, key, eta=0.0, w_max=2.0)
    assert bool(jnp.all(jnp.isfinite(out_cap)))
    assert_allclose(np.asarray(out_cap), np.clip(W, 0.0, 2.0))

    gw, gm = jax.grad(lambda w_, m_: jnp.sum(mcdp_hdp_step(w_, m_, key, eta=0.0)), argnums=(0, 1))(
        w, m_bad
    )
    assert bool(jnp.all(jnp.isfinite(gw)))
    assert bool(jnp.all(jnp.isfinite(gm)))


def test_refuses_shape_mismatch():
    with pytest.raises(ValueError):
        mcdp_hdp_step(W, M[:3], jax.random.PRNGKey(0), eta=0.1)
