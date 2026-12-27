"""Duplicate explicit-edge rejection: packed-key fast path agrees with the general path."""

import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne._construct_core import _reject_duplicate_explicit_edges
from jaxfne.emitters import EdgeList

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
