"""GDSS tests for large-N construct_adex_model and vectorized connectivity (C01/C02)."""

from __future__ import annotations

import jax
import numpy as np
import pytest

import jaxfne as jf
from jaxfne._construct_adex import _delay_steps_from_ms_array, adex_kernel_args
from jaxfne.connectivity import (
    _candidate_pairs,
    _candidate_pairs_bernoulli,
    _candidate_pairs_fixed_indegree,
    _candidate_pairs_multinomial,
    compile_connection_rules,
    delay_steps_from_ms,
)


def _ref_sparse_density(
    pre_ids: list[int],
    post_ids: list[int],
    probability: float,
    allow_self: bool,
    key: jax.Array,
) -> list[tuple[int, int]]:
    n_pre, n_post = len(pre_ids), len(post_ids)
    total = n_pre * n_post
    n_target = min(int(round(float(probability) * total)), total)
    if n_target <= 0:
        return []
    seen: set[tuple[int, int]] = set()
    k = key
    attempts = 0
    max_attempts = 40 * n_target + 100
    while len(seen) < n_target and attempts < max_attempts:
        k, sub = jax.random.split(k)
        draw = max((n_target - len(seen)) * 2, 16)
        pre_pick = np.asarray(jax.random.randint(sub, (draw,), 0, n_pre))
        post_pick = np.asarray(
            jax.random.randint(jax.random.fold_in(sub, 1), (draw,), 0, n_post)
        )
        for a, b in zip(pre_pick, post_pick):
            pr, po = pre_ids[int(a)], post_ids[int(b)]
            if not allow_self and pr == po:
                continue
            seen.add((pr, po))
            if len(seen) >= n_target:
                break
        attempts += draw
    return sorted(seen)


@pytest.mark.parametrize("allow_self", [False, True])
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_candidate_pairs_sparse_bit_identical(allow_self: bool, seed: int):
    pre_ids = [105, 102, 109, 101, 104, 107, 103, 108, 106, 100]
    post_ids = [103, 107, 100, 105, 102, 111, 112]
    key = jax.random.PRNGKey(seed)
    got = _candidate_pairs(
        pre_ids, post_ids, probability=0.25, allow_self=allow_self, key=key
    )
    want = _ref_sparse_density(
        pre_ids, post_ids, probability=0.25, allow_self=allow_self, key=key
    )
    assert got == want


def test_candidate_pairs_all_modes_parity_and_determinism():
    pre_ids = list(range(10, 26))
    post_ids = list(range(14, 30))
    key = jax.random.PRNGKey(123)

    # Dense-regime density (n_target * 2 > total)
    all_pairs = [(a, b) for a in pre_ids for b in post_ids if a != b]
    n_target = min(int(round(0.7 * len(pre_ids) * len(post_ids))), len(pre_ids) * len(post_ids))
    take = min(n_target, len(all_pairs))
    idx = np.asarray(jax.random.choice(key, len(all_pairs), shape=(take,), replace=False))
    want_dense = sorted(all_pairs[int(i)] for i in idx)
    got_dense = _candidate_pairs(pre_ids, post_ids, probability=0.7, allow_self=False, key=key)
    assert got_dense == want_dense

    # Bernoulli parity (single tile)
    u = np.asarray(jax.random.uniform(jax.random.fold_in(key, 0), (len(pre_ids), len(post_ids))))
    want_bern = sorted(
        (pre_ids[int(a)], post_ids[int(b)])
        for a, b in np.argwhere(u < 0.3)
        if pre_ids[int(a)] != post_ids[int(b)]
    )
    got_bern = _candidate_pairs_bernoulli(pre_ids, post_ids, probability=0.3, allow_self=False, key=key)
    assert got_bern == want_bern

    # Fixed in-degree determinism and exact per-post degree
    got_fi = _candidate_pairs_fixed_indegree(pre_ids, post_ids, in_degree=4, allow_self=False, key=key)
    assert got_fi == _candidate_pairs_fixed_indegree(pre_ids, post_ids, in_degree=4, allow_self=False, key=key)
    assert got_fi == sorted(got_fi)
    assert len(got_fi) == 4 * len(post_ids)

    # Multinomial parity (allow_self=True -> exact flat choice)
    k_mult = int(np.floor(2.5 * len(post_ids) + 0.5))
    flat = np.asarray(jax.random.choice(key, len(pre_ids) * len(post_ids), shape=(k_mult,), replace=True))
    want_mult = sorted((pre_ids[int(f // len(post_ids))], post_ids[int(f % len(post_ids))]) for f in flat)
    got_mult = _candidate_pairs_multinomial(pre_ids, post_ids, probability=2.5, allow_self=True, key=key)
    assert got_mult == want_mult


def test_delay_steps_from_ms_array_parity_and_refusals():
    dt = 0.1
    assert _delay_steps_from_ms_array(np.array([], dtype=np.float64), dt).shape == (0,)
    vals = np.array([0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 1.5, 2.04], dtype=np.float64)
    got = _delay_steps_from_ms_array(vals, dt)
    want = np.array([delay_steps_from_ms(float(v), dt) for v in vals], dtype=np.int32)
    np.testing.assert_array_equal(got, want)

    for bad in (np.array([0.5, -0.1]), np.array([0.5, np.nan]), np.array([0.5, 0.01])):
        with pytest.raises(ValueError):
            _delay_steps_from_ms_array(bad, dt)

    # Error-ordering parity: first offending element determines the message.
    with pytest.raises(ValueError, match="rounds to 0 steps"):
        _delay_steps_from_ms_array(np.array([0.01, -0.1], dtype=np.float64), dt)
    with pytest.raises(ValueError, match="finite and >= 0"):
        _delay_steps_from_ms_array(np.array([-0.1, 0.01], dtype=np.float64), dt)


def test_compile_connection_rules_matrix_weights_parity():
    neurons = [
        {"neuron_id": i, "area": "A", "layer": "L1", "cell_type": "E" if i < 4 else "PV"}
        for i in range(8)
    ]
    mat = np.arange(16, dtype=np.float64).reshape(4, 4) * 0.25
    rules = [
        {
            "name": "E_to_PV",
            "source": {"cell_type": "E"},
            "target": {"cell_type": "PV"},
            "mechanism": "AMPA",
            "probability": 0.5,
            "weight": {"mode": "matrix", "array": mat},
            "delay_ms": 1.0,
        }
    ]
    mechs = [{"name": "AMPA", "kind": "receptor", "params": {"tau_ms": 5.0, "reversal_mV": 0.0}}]
    res = compile_connection_rules(neurons, rules, mechs, seed=3)
    assert int(res.edge_pre.shape[0]) == 8
    for p, q, w in zip(res.edge_pre.tolist(), res.edge_post.tolist(), res.edge_weight.tolist()):
        assert w == pytest.approx(mat[p, q - 4])


def test_static_adex_compact_dtypes_and_x64_preservation():
    cfg = (
        jf.Configuration()
        .network(n=40, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
        .connections(
            name="E_to_PV",
            source={"cell_type": "E"},
            target={"cell_type": "PV"},
            mechanism="AMPA",
            probability=0.5,
            weight=0.25,
            delay_ms=1.5,
        )
        .connectivity(edge_seed=0)
    )
    m32 = jf.construct(cfg)
    st32 = m32.static["adex"]
    assert st32["pre"].dtype == np.int32
    assert st32["post"].dtype == np.int32
    assert st32["receptor"].dtype == np.int32
    assert st32["rule_id"].dtype == np.int32
    assert st32["weight_nS"].dtype == np.float32
    assert st32["delay_ms"].dtype == np.float64
    ka32 = adex_kernel_args(m32, dt_ms=0.1)
    assert ka32["edge_delay_steps"].dtype == np.int32

    prev_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", True)
        ka64 = adex_kernel_args(m32, dt_ms=0.1, dtype="float64")
        assert ka64["params"].C_pF.dtype == jax.numpy.float64
        neurons = m32.static["neuron_metadata"]
        res64 = compile_connection_rules(
            neurons,
            cfg.metadata["circuit"]["connections"],
            cfg.metadata["circuit"]["mechanisms"],
            dtype="float64",
        )
        assert res64.edge_weight.dtype == jax.numpy.float64
        assert res64.edge_delay_ms.dtype == jax.numpy.float64
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
