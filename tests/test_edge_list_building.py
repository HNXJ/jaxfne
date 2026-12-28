"""Edge lists: conversion from dense matrices and refusal of duplicate edges."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne._construct_core import _reject_duplicate_explicit_edges
from jaxfne.emitters import EdgeList
from jaxfne.emitters import make_edge_list_from_dense


# make_edge_list_from_dense: the NumPy path for concrete input equals the JAX path bit for bit.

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


# Duplicate explicit-edge rejection: packed-key fast path agrees with the general path.

MESSAGE = "duplicate executable synaptic identities"


def _edges(pre, post, receptor=None):
    pre = np.asarray(pre, dtype=np.int64)
    n = pre.shape[0]
    rec = np.zeros(n, dtype=np.int64) if receptor is None else np.asarray(receptor, dtype=np.int64)
    # Plain NumPy columns: identities beyond int32 cannot live in default JAX arrays.
    return EdgeList(
        pre=pre,
        post=np.asarray(post, dtype=np.int64),
        weight=jnp.ones(n),
        receptor_index=rec,
        tau_ms=jnp.ones(n),
    )


def _forbid_unique(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("np.unique(axis=0) slow path ran on an edge list without duplicates")

    monkeypatch.setattr(np, "unique", boom)


def test_unique_edges_skip_the_slow_path(monkeypatch):
    rng = np.random.default_rng(0)
    ident = np.unique(rng.integers(0, 50 * 50, 800))
    el = _edges(ident // 50, ident % 50)
    _forbid_unique(monkeypatch)
    _reject_duplicate_explicit_edges(el)
    _reject_duplicate_explicit_edges(el, exempt_ranges=[(0, 10)])


def test_parallel_edges_with_distinct_receptors_are_valid(monkeypatch):
    el = _edges([0, 0, 1, 1], [2, 2, 3, 3], [0, 1, 0, 1])
    _forbid_unique(monkeypatch)
    _reject_duplicate_explicit_edges(el)


def test_negative_identities_pack_without_the_slow_path(monkeypatch):
    el = _edges([-5, 4, 0, -1], [3, -2, 0, -1], [0, 0, 7, 0])
    _forbid_unique(monkeypatch)
    _reject_duplicate_explicit_edges(el)


def test_identities_too_wide_to_pack_fall_back_and_stay_valid():
    big = 2**62  # span exceeds int64: the key would overflow, so the general path decides
    el = _edges([-big, big, 0, -1], [big, -big, 0, -1], [0, 0, 7, 0])
    _reject_duplicate_explicit_edges(el)


@pytest.mark.parametrize("offset", [0, 2**61, -(2**61)])
def test_duplicate_raises_with_exact_message(offset):
    el = _edges([1 + offset, 2, 1 + offset], [5, 6, 5])
    with pytest.raises(ValueError) as exc:
        _reject_duplicate_explicit_edges(el)
    assert str(exc.value) == (
        "explicit NeuronalTensor connectivity produced duplicate "
        "executable synaptic identities; identity is "
        "(pre, post, receptor_index)"
    )


def test_duplicate_with_wide_identities_still_raises():
    big = 2**62
    el = _edges([big, -big, big], [-big, big, -big])
    with pytest.raises(ValueError, match=MESSAGE):
        _reject_duplicate_explicit_edges(el)


def test_exempt_block_rules_are_unchanged():
    both = _edges([0, 0], [1, 1])
    with pytest.raises(ValueError, match=MESSAGE):
        _reject_duplicate_explicit_edges(both, exempt_ranges=[(0, 1)])
    _reject_duplicate_explicit_edges(both, exempt_ranges=[(0, 2)])
    with pytest.raises(ValueError, match=MESSAGE):
        _reject_duplicate_explicit_edges(both)
    # repeat across two exempt blocks is an accident
    with pytest.raises(ValueError, match=MESSAGE):
        _reject_duplicate_explicit_edges(both, exempt_ranges=[(0, 1), (1, 2)])


def test_zero_and_one_edge_return_quietly():
    _reject_duplicate_explicit_edges(_edges([], []))
    _reject_duplicate_explicit_edges(_edges([3], [4]))


def test_packed_key_matches_general_path_on_random_lists():
    rng = np.random.default_rng(7)
    for trial in range(60):
        n = int(rng.integers(2, 40))
        hi = int(rng.integers(2, 12))
        pre = rng.integers(0, hi, n)
        post = rng.integers(0, hi, n)
        rec = rng.integers(0, 3, n)
        has_dup = len({(a, b, c) for a, b, c in zip(pre, post, rec)}) < n
        el = _edges(pre, post, rec)
        if has_dup:
            with pytest.raises(ValueError, match=MESSAGE):
                _reject_duplicate_explicit_edges(el)
        else:
            _reject_duplicate_explicit_edges(el)
