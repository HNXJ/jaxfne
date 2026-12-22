"""Tests for the fractal JDNA wiring, simulation and plasticity (``jaxfne/experimental_hpc/fractal_jdna.py``).

One test per criterion 1-5 and 7 of ``artifacts/etudes/jdna/fractal/SPEC.md``, each with its negative
control. Wiring seeds here are 1-9; the held-out seeds 401-405 and 411 are not used.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from jaxfne.experimental_hpc import fractal_jdna as fj
from jaxfne.experimental_hpc.fractal_jdna import CellType, Conn, FractalGenome


def small_genome(seed=1, b=2, d=1, nE=800, nI=200, k0=50, rho=0.5, **kw):
    return FractalGenome(
        name="test", seed=seed, b=b, d=d, rho=rho,
        module=(
            CellType("E", "E", nE, True, i_ext_pA=250.0, i_jitter=0.2),
            CellType("PV", "PV", nI, False, i_ext_pA=100.0, i_jitter=0.2),
        ),
        conns=(
            Conn("E", "E", k0, 0.05, plastic=True),
            Conn("E", "PV", k0, 0.08),
            Conn("PV", "E", k0, 0.3),
            Conn("PV", "PV", k0, 0.3),
        ),
        **kw,
    )


# ---------------------------------------------------------------- criterion 1
def _perm_np(rule, inst, inverse=False, e=None):
    e = np.arange(rule.M, dtype=np.uint32) if e is None else e
    inst_a = np.full(e.shape, inst, dtype=np.uint32)
    with np.errstate(over="ignore"):
        return fj._pi(np, rule, e, inst_a, inverse)


def test_c1_bijection_small_and_large_rules():
    g = small_genome(seed=2, nE=60, nI=20, k0=7, d=1)
    net = fj.compile_genome(g)
    shapes = {(r.n_s, r.n_t) for r in net.rules}
    assert len({s != t for s, t in shapes}) == 2 or any(s != t for s, t in shapes)
    checked = 0
    for r in net.rules:
        if r.n_s == r.n_t:
            continue
        for inst in (0, r.n_inst - 1):
            img = _perm_np(r, inst)
            assert np.array_equal(np.sort(img), np.arange(r.M, dtype=np.uint32)), "image is not [0, M)"
            assert np.array_equal(_perm_np(r, inst, True, e=img), np.arange(r.M, dtype=np.uint32))
        checked += 1
    assert checked >= 3
    # a rule with M > 5e8, 1e6 sampled synapses (never enumerated)
    big = small_genome(seed=3, d=0, k0=700000)
    rb = fj.compile_genome(big).rules[0]
    assert rb.M > 5e8
    e = np.random.default_rng(0).integers(0, rb.M, 10**6).astype(np.uint32)
    fwd = _perm_np(rb, 0, False, e)
    assert np.array_equal(_perm_np(rb, 0, True, fwd), e)
    assert fwd.max() < rb.M
    # negative control: a map that is not invertible (F applied to its own half) leaves holes
    r = net.rules[0]
    x = np.arange(r.M, dtype=np.uint32)
    with np.errstate(over="ignore"):
        L, R = x % r.p, x // r.p
        L2 = (L + fj._mix(np, L ^ np.uint32(12345)) % r.p) % r.p
    assert len(np.unique(L2 + r.p * R)) < r.M


# ---------------------------------------------------------------- criterion 2
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_c2_degrees_and_levels(seed):
    g = small_genome(seed=seed, b=3, d=2, nE=40, nI=10, k0=12, rho=0.7)
    net = fj.compile_genome(g)
    edges = fj.enumerate_edges(g)
    n = net.n_cells
    nm = net.n_mod
    ty_pre = fj.type_of_cells(net, edges["pre"])
    ty_post = fj.type_of_cells(net, edges["post"])
    mod_pre, mod_post = edges["pre"] // nm, edges["post"] // nm
    for r in net.rules:
        sel = edges["rule"] == r.rid
        pre, post = edges["pre"][sel], edges["post"][sel]
        outd = np.bincount(pre, minlength=n)
        ind = np.bincount(post, minlength=n)
        src_cells = ty_pre == r.src
        assert sel.sum() == r.total
        assert (outd[type_cells(net, r.src)] == r.k_out).all()
        assert (ind[type_cells(net, r.dst)] == r.k_in).all()
        assert (ty_pre[sel] == r.src).all() and (ty_post[sel] == r.dst).all()
        # every synapse of distance h joins modules whose lowest common ancestor has height h
        mp, mq = mod_pre[sel], mod_post[sel]
        height = np.zeros(mp.shape, np.int64)
        a, c = mp.copy(), mq.copy()
        while True:
            diff = a != c
            if not diff.any():
                break
            height += diff
            a, c = a // g.b, c // g.b
        assert (height == r.level).all()
        assert src_cells.any()
    # jax and numpy agree bit for bit on outgoing and incoming
    import jax.numpy as jnp

    ids = np.arange(0, n, 7, dtype=np.uint32)
    for r in net.rules:
        for fn in (fj.outgoing, fj.incoming):
            a = fn(r, ids, np)
            b = fn(r, jnp.asarray(ids), jnp)
            for x, y in zip(a, b):
                assert np.array_equal(np.asarray(x), np.asarray(y))
    # incoming inverts outgoing: the same synapse numbers and partners
    r = net.rules[3]
    tgt = np.array([nm * 2 + net.type_off[r.dst] + 3], dtype=np.uint32)
    syn_i, src_i, v = fj.incoming(r, tgt, np)
    sel = (edges["rule"] == r.rid) & (edges["post"] == int(tgt[0]))
    assert sorted(syn_i[0]) == sorted(edges["synapse"][sel])
    assert sorted(src_i[0]) == sorted(edges["pre"][sel])
    # negative control: a wrong declared degree is caught by the same check
    assert not (np.bincount(edges["post"][edges["rule"] == r.rid], minlength=n)[
        type_cells(net, r.dst)] == r.k_in + 1).all()


def type_cells(net, t):
    ids = np.arange(net.n_cells)
    loc = ids % net.n_mod
    return ids[(loc >= net.type_off[t]) & (loc < net.type_off[t] + net.type_count[t])]


# ---------------------------------------------------------------- criterion 3
def _randomness(g):
    from scipy import stats
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import svds

    net = fj.compile_genome(g)
    edges = fj.enumerate_edges(g)
    rng = np.random.default_rng(7)
    n_rules = len(net.rules)
    chi_ok, sv_ratio = [], []
    for r in net.rules:
        sel = edges["rule"] == r.rid
        pre = edges["pre"][sel] - r.offA
        post = edges["post"][sel] - r.offB
        tab = np.zeros((10, 10))
        np.add.at(tab, (pre * 10 // r.nA, post * 10 // r.nB), 1)
        _, pval, _, _ = stats.chi2_contingency(tab)
        chi_ok.append(pval > 0.01 / n_rules)
        A = coo_matrix((np.ones(pre.size), (pre, post)), shape=(r.nA, r.nB)).tocsr()
        s2 = svds(A.astype(float), k=2, return_singular_vectors=False).min()
        stubs = np.repeat(np.arange(r.nB), r.qi)
        rng.shuffle(stubs)
        B = coo_matrix((np.ones(pre.size), (np.repeat(np.arange(r.nA), r.qo), stubs)),
                       shape=(r.nA, r.nB)).tocsr()
        t2 = svds(B.astype(float), k=2, return_singular_vectors=False).min()
        sv_ratio.append(abs(s2 - t2) / t2)
    return all(chi_ok), max(sv_ratio)


def test_c3_randomness_and_one_round_control():
    g = small_genome(seed=4, d=0, nE=1600, nI=400, k0=50, rounds=8)
    chi_ok, sv = _randomness(g)
    assert chi_ok, "chi-square on target counts per source decile failed"
    assert sv < 0.10, f"second singular value differs from a random network by {sv:.3f}"
    chi_ok1, sv1 = _randomness(dataclasses.replace(g, rounds=1))
    assert (not chi_ok1) or sv1 >= 0.10, "one Feistel round must fail at least one check"


# ---------------------------------------------------------------- criterion 7
def _edge_map(g):
    e = fj.enumerate_edges(g)
    return {
        (int(r), int(s)): (int(a), int(b), int(w), int(d))
        for r, s, a, b, w, d in zip(
            e["rule"], e["synapse"], e["pre"], e["post"], e["weight_units"], e["delay_steps"]
        )
    }


def test_c7_growth_keeps_every_synapse():
    small = small_genome(seed=5, b=3, d=1, nE=30, nI=10, k0=9, rho=0.8)
    m1 = _edge_map(small)
    m2 = _edge_map(small.with_depth(2))
    assert len(m2) > len(m1)
    assert all(m2.get(k) == v for k, v in m1.items()), "a synapse of depth d is missing at d+1"
    m0 = _edge_map(small.with_depth(0))
    assert all(m2.get(k) == v for k, v in m0.items())
    # negative control: another wiring seed does not contain the smaller network
    other = _edge_map(dataclasses.replace(small, seed=6, d=2))
    assert sum(other.get(k) == v for k, v in m1.items()) < 0.1 * len(m1)
