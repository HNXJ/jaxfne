"""make_edge_list_from_dense: the NumPy path for concrete input equals the JAX path bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters import EdgeList, make_edge_list_from_dense

FIELDS = ("pre", "post", "weight", "receptor_index", "tau_ms")


def _reference_jax(weights, threshold=1e-12, dtype="float32"):
    """The conversion as it ran in JAX before the NumPy path."""
    jdtype = jnp.float64 if dtype == "float64" else jnp.float32
    W = jnp.asarray(weights, dtype=jdtype)
    post, pre = jnp.nonzero(jnp.abs(W) > jnp.asarray(threshold, dtype=jdtype))
    signed_weight = W[post, pre].astype(jdtype)
    receptor_index = (signed_weight < 0).astype(jnp.int32)
    tau_ms = jnp.where(receptor_index == 0, jnp.asarray(2.0, dtype=jdtype), jnp.asarray(5.0, dtype=jdtype)).astype(jdtype)
    return EdgeList(pre=pre.astype(jnp.int32), post=post.astype(jnp.int32), weight=signed_weight,
                    receptor_index=receptor_index, tau_ms=tau_ms)


def _dense(n=40, seed=0, density=0.2):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, n)) * (rng.random((n, n)) < density)
    W[1, 2] = 1e-13   # below the default threshold
    W[3, 3] = 1e-12   # at the threshold: dropped (strict >)
    W[4, 5] = np.nan  # dropped: NaN > threshold is False
    W[6, 7] = -0.0
    return W


def _same(a, b):
    for name in FIELDS:
        x, y = getattr(a, name), getattr(b, name)
        assert isinstance(x, jax.Array), name
        assert x.dtype == y.dtype, (name, x.dtype, y.dtype)
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=name)


@pytest.mark.parametrize("source", ["numpy", "jax"])
@pytest.mark.parametrize("threshold", [1e-12, 0.5, 0.0])
def test_concrete_input_matches_the_jax_path_float32(source, threshold):
    W = _dense()
    arg = W if source == "numpy" else jnp.asarray(W)
    _same(make_edge_list_from_dense(arg, threshold=threshold), _reference_jax(arg, threshold))


@pytest.mark.x64
@pytest.mark.parametrize("threshold", [1e-12, 0.5])
def test_concrete_input_matches_the_jax_path_float64(threshold):
    W = _dense(seed=3)
    got = make_edge_list_from_dense(W, threshold=threshold, dtype="float64")
    assert got.weight.dtype == jnp.float64
    _same(got, _reference_jax(W, threshold, "float64"))
    _same(make_edge_list_from_dense(jnp.asarray(W), threshold=threshold, dtype="float64"),
          _reference_jax(W, threshold, "float64"))


@pytest.mark.parametrize("threshold", [0.0, 1e-45, -1e-42, -1.0, 1e-12])
def test_subnormal_entries_are_flushed_like_the_jax_path_float32(threshold):
    W = np.array([[0.0, 1e-40, 0.5], [-1e-42, 1.0, -1e-40], [-2.0, 3e-39, 0.0]])
    _same(make_edge_list_from_dense(W, threshold=threshold), _reference_jax(W, threshold))
    _same(make_edge_list_from_dense(W, threshold=1e-41), _reference_jax(W, 1e-41))


@pytest.mark.x64
@pytest.mark.parametrize("threshold", [0.0, -1e-312, -1.0, 1e-12])
def test_subnormal_entries_are_flushed_like_the_jax_path_float64(threshold):
    W = np.array([[0.0, 1e-310, 0.5], [-1e-312, 1.0, -1e-310], [-2.0, 3e-309, 0.0]])
    _same(make_edge_list_from_dense(W, threshold=threshold, dtype="float64"),
          _reference_jax(W, threshold, "float64"))


def test_empty_and_dense_extremes():
    _same(make_edge_list_from_dense(np.zeros((5, 5))), _reference_jax(np.zeros((5, 5))))
    _same(make_edge_list_from_dense(np.ones((3, 3))), _reference_jax(np.ones((3, 3))))
    assert make_edge_list_from_dense(np.zeros((5, 5))).n_edges == 0


def test_float64_input_rounds_to_float32_like_jax():
    W = np.array([[0.0, 1.0 + 2**-40], [-1.0 - 2**-40, 0.0]])
    _same(make_edge_list_from_dense(W), _reference_jax(W))


def test_concrete_input_does_not_dispatch_jax_nonzero(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("jnp.nonzero ran for a concrete weight matrix")

    monkeypatch.setattr(jnp, "nonzero", boom)
    got = make_edge_list_from_dense(_dense())
    assert got.n_edges > 0


def test_traced_input_keeps_the_jax_path():
    # jnp.nonzero needs a static size under jit: the traced route still raises as before.
    with pytest.raises(jax.errors.ConcretizationTypeError):
        jax.jit(lambda w: make_edge_list_from_dense(w).weight)(jnp.ones((3, 3)))
