"""Tests for the fractal JDNA wiring, simulation and plasticity (``jaxfne/experimental_hpc/fractal_jdna.py``).

One test per criterion 1-5 and 7 of ``artifacts/etudes/jdna/fractal/SPEC.md``, each with its negative
control. The held-out seeds 401-405 and 411 are not used.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from pathlib import Path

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
def _degree_violations(g, net, edges):
    """Every way an edge list departs from the declared degrees, types and tree distances."""
    bad = []
    n, nm = net.n_cells, net.n_mod
    ty_pre = fj.type_of_cells(net, edges["pre"])
    ty_post = fj.type_of_cells(net, edges["post"])
    mod_pre, mod_post = edges["pre"] // nm, edges["post"] // nm
    for r in net.rules:
        sel = edges["rule"] == r.rid
        pre, post = edges["pre"][sel], edges["post"][sel]
        if sel.sum() != r.total:
            bad.append((r.rid, "count"))
        if not (np.bincount(pre, minlength=n)[type_cells(net, r.src)] == r.k_out).all():
            bad.append((r.rid, "out-degree"))
        if not (np.bincount(post, minlength=n)[type_cells(net, r.dst)] == r.k_in).all():
            bad.append((r.rid, "in-degree"))
        if not ((ty_pre[sel] == r.src).all() and (ty_post[sel] == r.dst).all()):
            bad.append((r.rid, "types"))
        # a synapse of distance h joins modules whose lowest common ancestor has height h
        height = np.zeros(pre.shape, np.int64)
        a, c = mod_pre[sel].copy(), mod_post[sel].copy()
        while (a != c).any():
            height += a != c
            a, c = a // g.b, c // g.b
        if not (height == r.level).all():
            bad.append((r.rid, "level"))
    return bad


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_c2_degrees_and_levels(seed):
    g = small_genome(seed=seed, b=3, d=2, nE=40, nI=10, k0=12, rho=0.7)
    net = fj.compile_genome(g)
    edges = fj.enumerate_edges(g)
    assert _degree_violations(g, net, edges) == []
    # negative controls: the check flags a moved target and a source from the wrong tree distance
    r = net.rules[3]
    sel = np.nonzero(edges["rule"] == r.rid)[0]
    moved = {k: v.copy() for k, v in edges.items()}
    tc = type_cells(net, r.dst)
    cur = moved["post"][sel[0]]
    moved["post"][sel[0]] = tc[0] if tc[0] != cur else tc[1]
    assert any(what == "in-degree" for _, what in _degree_violations(g, net, moved))
    far = {k: v.copy() for k, v in edges.items()}
    rl1 = next(x for x in net.rules if x.level == 1)
    i = np.nonzero(far["rule"] == rl1.rid)[0][0]
    far["pre"][i] = (far["pre"][i] + net.n_mod * g.b) % net.n_cells  # one block of b modules away
    assert any(what == "level" for _, what in _degree_violations(g, net, far))
    # jax and numpy agree bit for bit on outgoing and incoming
    import jax.numpy as jnp

    ids = np.arange(0, net.n_cells, 7, dtype=np.uint32)
    for r in net.rules:
        for fn in (fj.outgoing, fj.incoming):
            a = fn(r, ids, np)
            b = fn(r, jnp.asarray(ids), jnp)
            for x, y in zip(a, b):
                assert np.array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("b,d,region_levels", [(2, 2, 0), (3, 2, 0), (4, 2, 0), (3, 2, 1)])
def test_incoming_equals_enumerated_edges_for_every_target(b, d, region_levels):
    """``incoming`` returns exactly the edges that ``outgoing`` enumerated, for every rule and target.
    Defect caught: a wrong sibling digit in ``incoming`` (invisible at b = 2, where k = b - k)."""
    g = small_genome(seed=3, b=b, d=d, nE=12, nI=4, k0=10, rho=0.8, region_levels=region_levels)
    net = fj.compile_genome(g)
    ed = fj.enumerate_edges(g)
    for r in net.rules:
        tg = type_cells(net, r.dst).astype(np.uint32)
        syn, par, ok = fj.incoming(r, tg, np)
        assert ok.all()
        sel = ed["rule"] == r.rid
        want = np.lexsort((ed["pre"][sel], ed["synapse"][sel], ed["post"][sel]))
        got_post = np.repeat(tg.astype(np.int64), syn.shape[1])
        got = np.lexsort((par.reshape(-1), syn.reshape(-1).astype(np.int64), got_post))
        assert np.array_equal(ed["post"][sel][want], got_post[got])
        assert np.array_equal(ed["synapse"][sel][want], syn.reshape(-1).astype(np.int64)[got])
        assert np.array_equal(ed["pre"][sel][want], par.reshape(-1).astype(np.int64)[got])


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


def test_first_level_drops_only_the_levels_below_it():
    base = small_genome(seed=5, b=3, d=2, nE=30, nI=10, k0=9, rho=0.8)
    longer = dataclasses.replace(
        base, conns=(dataclasses.replace(base.conns[0], first_level=1), *base.conns[1:])
    )
    full, cut = _edge_map(base), _edge_map(longer)
    n_conns = len(base.conns)
    dropped = {k: v for k, v in full.items() if k not in cut}
    assert dropped and all(rid == 0 for rid, _ in dropped)  # rule 0: connection 0 at level 0
    assert sum(rid % n_conns == 0 for rid, _ in cut) > 0  # its higher levels are there
    assert all(full[k] == v for k, v in cut.items())  # and every synapse kept is unchanged
    with pytest.raises(ValueError, match="first_level"):
        fj.compile_genome(
            dataclasses.replace(base, conns=(dataclasses.replace(base.conns[0], first_level=-1),))
        )


def _x64():
    """x64 comes from the ``x64`` marker (conftest); the context is a no-op placeholder."""
    import contextlib

    return contextlib.nullcontext()


# ---------------------------------------------------------------- criteria 4 and 5 helpers
def sim_genome(seed=11, b=3, d=2, nE=180, nI=45, **kw):
    """2025 cells (nine modules of 180 E + 45 PV, b = 3), three delays (levels 0-2), E->E plastic,
    unequal receptor decay times (3 and 9 ms)."""
    kw.setdefault("receptor_tau_ms", (3.0, 9.0))
    g = small_genome(seed=seed, b=b, d=d, nE=nE, nI=nI, k0=50, rho=0.5, **kw)
    return dataclasses.replace(
        g,
        a_plus=0.01,
        a_minus=0.0105,
        module=(
            CellType("E", "E", nE, True, i_ext_pA=400.0, i_jitter=0.25),
            CellType("PV", "PV", nI, False, i_ext_pA=200.0, i_jitter=0.25),
        ),
        conns=(
            Conn("E", "E", 50, 0.6, plastic=True, w_max_nS=1.8),
            Conn("E", "PV", 50, 0.6),
            Conn("PV", "E", 50, 1.0),
            Conn("PV", "PV", 50, 1.0),
        ),
    )


def reference_run(g, sim, n_steps, plastic, byte=False):
    """Float64 NumPy edge-list simulation: ``adex_step`` for the cells, the definition of the module
    docstring (stage C comment block) for delivery, traces and plasticity."""
    import jax

    from jaxfne.emitters_adex import adex_step

    net = sim.net
    ed = fj.enumerate_edges(g)
    pre, post, rec, dly = ed["pre"], ed["post"], ed["receptor"], ed["delay_steps"]
    W = ed["weight_units"].astype(np.float64)
    wmax = np.zeros(W.shape)
    is_pl = np.zeros(W.shape, bool)
    bsc = np.ones(W.shape)
    wkey = np.zeros(W.shape, np.uint32)
    for r in net.rules:
        if r.plastic:
            sel = ed["rule"] == r.rid
            is_pl[sel] = True
            wmax[sel] = r.w_max_units
            bsc[sel] = r.byte_scale
            wkey[sel] = r.wkey
    if byte:  # weights held as bytes (value = byte * byte_scale), updated by stochastic rounding
        W = np.where(is_pl, W // bsc, W)
        def deliver(e):
            return np.where(is_pl[e], W[e] * bsc[e], np.rint(W[e]))

        def update(e, a, trace, t, direction, rate=0.0, part=1.0):
            delta = (np.float32(a * 255.0) * trace.astype(np.float32)).astype(np.float32)
            delta = (delta - np.float32(rate) * W[e].astype(np.float32)) * np.float32(part)
            salt = fj._mix(np, np.uint32((t * 2 + direction) & 0xFFFFFFFF) + wkey[e])
            u = (fj._mix(np, ed["synapse"][e].astype(np.uint32) ^ salt) >> 8).astype(np.float32)
            u = u * np.float32(2.0**-24)
            W[e] = np.clip(W[e] + np.floor(delta + u), 0, 255)
    else:
        def deliver(e):
            return np.rint(W[e])

        def update(e, a, trace, t, direction, rate=0.0, part=1.0):
            W[e] = np.clip(W[e] + part * ((a * wmax[e]) * trace - rate * W[e]), 0.0, wmax[e])
    N, L = net.n_cells, net.ring_len
    params = sim.adex_params()
    stepf = jax.jit(lambda V, w, ref, cur: adex_step((V, w, ref), cur, params, g.dt_ms, "default"))
    decay = np.exp(-g.dt_ms / np.asarray(g.receptor_tau_ms))
    rev = np.asarray(g.receptor_reversal_mV)
    dtr = np.exp(-g.dt_ms / g.tau_trace_ms)
    scale = 2.0 ** -g.frac_bits
    ring = np.zeros((L, N, 2))
    gc = np.zeros((N, 2))
    V, w, ref = np.asarray(params.EL_mV), np.zeros(N), np.zeros(N, np.int32)
    x = np.zeros(N)
    spikes = np.zeros((n_steps, N), bool)
    Vrec = np.zeros((n_steps, N))
    for t in range(n_steps):
        gc = gc * decay[None, :] + ring[t % L] * scale
        ring[t % L] = 0.0
        cur = np.sum(gc * (rev[None, :] - V[:, None]), axis=1) + sim.i_ext
        (V, w, ref), spk = stepf(V, w, ref, cur)
        V, w, ref, spk = np.asarray(V), np.asarray(w), np.asarray(ref), np.asarray(spk)
        spikes[t], Vrec[t] = spk, V
        e = np.nonzero(spk[pre])[0]
        np.add.at(ring, ((t + dly[e]) % L, post[e], rec[e]), deliver(e))
        xd = x * dtr
        if plastic and g.instar_rate > 0:  # only at postsynaptic spikes that follow an own spike closely
            e = np.nonzero(spk[post] & is_pl & (xd[post] >= g.instar_gate))[0]
            part = np.where(xd[pre[e]] >= g.instar_source, 1.0, g.instar_slow)
            update(e, g.a_plus, np.minimum(xd[pre[e]], 1.0), t, 1, g.instar_rate, part)
        elif plastic:
            e = np.nonzero(spk[pre] & is_pl)[0]  # depression
            update(e, -g.a_minus, xd[post[e]], t, 0)
            e = np.nonzero(spk[post] & is_pl)[0]  # potentiation
            update(e, g.a_plus, xd[pre[e]], t, 1)
        x = xd + spk
    return spikes, Vrec, W, ed


# ---------------------------------------------------------------- criterion 4
def _run_vs_simulate_adex(g, n_steps, dtype, i_ext=None):
    """The fractal simulator and ``simulate_adex`` on the enumerated edge list, same currents."""
    from jaxfne.emitters_adex import simulate_adex

    sim = fj.FractalSim(
        g, fj.SimConfig(dtype=dtype, record_spikes=True, record_v=True, block=64, max_spikes=2000)
    )
    if i_ext is not None:
        sim.i_ext = i_ext  # same currents for a different wiring: only the wiring then differs
    _, out = sim.run(sim.init(), n_steps)
    ed = fj.enumerate_edges(g)
    ref = simulate_adex(
        sim.adex_params(), n_steps=n_steps, dt_ms=g.dt_ms,
        edge_pre=ed["pre"], edge_post=ed["post"], edge_weight_nS=ed["weight_nS"],
        edge_receptor=ed["receptor"], edge_delay_steps=ed["delay_steps"],
        receptor_reversal_mV=g.receptor_reversal_mV, receptor_tau_ms=g.receptor_tau_ms,
        decay="exp", I_ext_pA=sim.i_ext, record_v=True,
    )
    return (
        {k: np.asarray(v) for k, v in out.items()},
        np.asarray(ref["spikes"]), np.asarray(ref["V_mV"]), ed, sim.i_ext,
    )


@pytest.mark.x64
def test_c4_same_simulation_as_simulate_adex():
    n_steps = 2000  # 200 ms at dt 0.1 ms
    g = sim_genome(seed=11)
    out, rs, rv, ed, i_ext = _run_vs_simulate_adex(g, n_steps, "float64")
    assert len(set(ed["delay_steps"])) >= 3 and set(ed["receptor"]) == {0, 1}
    assert out["spikes"].sum() > 2000, "network silent: the test would prove nothing"
    assert out["overflow_spikes"].sum() == 0 and out["overflow_range"].sum() == 0
    assert np.array_equal(out["spikes"], rs), "spikes differ from simulate_adex"
    assert np.abs(out["V"] - rv).max() < 1e-3
    # negative control: another wiring seed with the SAME currents gives other spikes, so the
    # wiring alone decides the spikes (the earlier control also changed the currents)
    out2, _, _, _, _ = _run_vs_simulate_adex(dataclasses.replace(g, seed=12), n_steps, "float64", i_ext)
    assert not np.array_equal(out2["spikes"], rs)
    assert (out2["spikes"] != rs).sum() > 20


def test_c4_float32_against_simulate_adex_in_float32():
    """Float32 against float32 on this network (measured): spikes identical for all 2000 steps and
    the voltages bit-identical (max |dV| = 0 mV): integer ring sums are exact in float32 here."""
    n_steps = 2000
    g = sim_genome(seed=11)
    out, rs, rv, _, _ = _run_vs_simulate_adex(g, n_steps, "float32")
    assert out["spikes"].sum() > 2000
    diff = np.nonzero((out["spikes"] != rs).any(axis=1))[0]
    first = int(diff[0]) if diff.size else n_steps
    vd = np.abs(out["V"][:first] - rv[:first]).max() if first else 0.0
    print(f"float32: spikes agree for {first} of {n_steps} steps; max |dV| before = {vd:.3g} mV")
    assert first == n_steps
    assert vd < 1e-6


# ---------------------------------------------------------------- criterion 5
@pytest.mark.x64
def test_c5_plasticity_matches_numpy_reference_and_bytes_are_unbiased():
    n_steps = 2000
    g = sim_genome(seed=13)  # b = 3: incoming() uses sibling digits 1 and 2

    def sim_run(g, mode, dtype="float64"):
        s = fj.FractalSim(
            g, fj.SimConfig(dtype=dtype, plasticity=mode, record_spikes=True, block=64, max_spikes=2000)
        )
        return s, *s.run(s.init(), n_steps)

    sim, st, out = sim_run(g, "float")
    rs, _, Wref, ed = reference_run(g, sim, n_steps, plastic=True)
    assert np.array_equal(np.asarray(out["spikes"]), rs), "spikes differ from the reference"
    W0 = ed["weight_units"].astype(np.float64)
    for r in sim.net.rules:
        if not r.plastic:
            continue
        sel = ed["rule"] == r.rid
        Wsim = np.asarray(st["W"][r.rid], dtype=np.float64)[ed["synapse"][sel]]
        assert np.allclose(Wsim, Wref[sel], rtol=1e-5, atol=1e-9)
        moved = np.abs(Wref[sel] - W0[sel]).max()
        assert moved > 0.01 * r.w_max_units, "weights barely moved: the test would prove nothing"
    # negative control: a simulation with another a_plus must NOT match the reference weights
    sim2, st2, _ = sim_run(dataclasses.replace(g, a_plus=2 * g.a_plus), "float")
    r0 = next(r for r in sim.net.rules if r.plastic)
    sel = ed["rule"] == r0.rid
    W2 = np.asarray(st2["W"][r0.rid], dtype=np.float64)[ed["synapse"][sel]]
    assert not np.allclose(W2, Wref[sel], rtol=1e-5, atol=1e-9)
    # byte weights against a NumPy reference that holds bytes and rounds with the same hash
    simb, stb, outb = sim_run(g, "byte")
    rsb, _, Bref, _ = reference_run(g, simb, n_steps, plastic=True, byte=True)
    assert np.array_equal(np.asarray(outb["spikes"]), rsb), "byte spikes differ from the reference"
    for r in simb.net.rules:
        if r.plastic:
            sel = ed["rule"] == r.rid
            got = np.asarray(stb["W"][r.rid], dtype=np.float64)[ed["synapse"][sel]]
            assert np.array_equal(got, Bref[sel]), "bytes differ from the reference"
            assert (Bref[sel] != W0[sel] // r.byte_scale).any()
    # bytes with stochastic rounding: the mean weight change agrees with the float run (float32)
    changes = {}
    for mode in ("float", "byte"):
        s = fj.FractalSim(g, fj.SimConfig(dtype="float32", plasticity=mode, block=64, max_spikes=2000))
        s0 = s.init()
        w0 = {k: np.asarray(v, np.float64) * (r_scale(s, k) if mode == "byte" else 1.0)
              for k, v in s0["W"].items()}
        s1, _ = s.run(s0, n_steps)
        d = []
        for k, v in s1["W"].items():
            wn = np.asarray(v, np.float64) * (r_scale(s, k) if mode == "byte" else 1.0)
            d.append((wn - w0[k]) / next(r.w_max_units for r in s.net.rules if r.rid == k))
        changes[mode] = np.concatenate(d)
    cf, cb = changes["float"], changes["byte"]
    se = np.sqrt(cf.var() / cf.size + cb.var() / cb.size)
    assert abs(cf.mean() - cb.mean()) < 3 * se, (cf.mean(), cb.mean(), se)
    assert abs(cf.mean()) > 3 * se, "mean change not distinguishable from zero"


# ---------------------------------------------------------------- the gated rule (instar_rate > 0)
def _plastic_weights(sim, st, ed):
    """Final plastic weights of a run in the order of the edge list, and which edges they are."""
    out, plastic = np.zeros(len(ed["pre"])), np.zeros(len(ed["pre"]), bool)
    for r in sim.net.rules:
        if r.plastic:
            sel = ed["rule"] == r.rid
            plastic |= sel
            out[sel] = np.asarray(st["W"][r.rid], np.float64)[ed["synapse"][sel]]
    return out[plastic], plastic


@pytest.mark.x64
@pytest.mark.parametrize("mode", ["float", "byte"])
@pytest.mark.parametrize("partner", [{}, dict(instar_source=1.5, instar_slow=0.1)], ids=["plain", "slow_below_a_source_trace"])
def test_gated_rule_matches_the_numpy_reference(mode, partner):
    """Spikes and weights equal the edge-list reference; other gates, source traces and the additive rule do not (controls).

    With a trace time of 100 ms about a third of the E spikes pass a gate of 1, and most source traces exceed the cap of 1.
    """
    base = sim_genome(seed=13, tau_trace_ms=100.0)
    g = dataclasses.replace(base, instar_rate=0.1, instar_gate=1.0, **partner)

    def go(g):
        s = fj.FractalSim(
            g, fj.SimConfig(dtype="float64", plasticity=mode, record_spikes=True, block=64, max_spikes=2000)
        )
        return s, *s.run(s.init(), 2000)

    sim, st, out = go(g)
    spikes, _, W, ed = reference_run(g, sim, 2000, plastic=True, byte=mode == "byte")
    assert np.array_equal(np.asarray(out["spikes"]), spikes)

    def same(st):
        got, plastic = _plastic_weights(sim, st, ed)
        return np.array_equal(got, W[plastic]) if mode == "byte" else np.allclose(got, W[plastic], rtol=1e-5, atol=1e-6)

    assert same(st)
    start, _ = _plastic_weights(sim, sim.init(), ed)
    assert (np.abs(_plastic_weights(sim, st, ed)[0] - start) > 0).mean() > 0.05, "weights barely moved"
    changed = [dict(instar_gate=0.0), dict(instar_gate=1.4), dict(instar_source=2.5, instar_slow=0.1), dict(instar_source=1.5, instar_slow=0.5)]
    for other in (base, *(dataclasses.replace(g, **c) for c in changed)):
        assert not same(go(other)[1])


@pytest.mark.parametrize("trace,rest", [(0.7, 3.5), (3.0, 5.0), (0.0, 0.0)])
def test_gated_rule_rests_at_the_capped_presynaptic_trace(trace, rest):
    """One cell pair at a time: the byte settles at 255 * a_plus / instar_rate * min(trace, 1), from below and above.

    The target is 5 bytes. The spread of a byte is about one step, so it stays near its rest and never below 0.
    """
    import jax
    import jax.numpy as jnp

    g = dataclasses.replace(sim_genome(b=2, d=0), a_plus=0.5 / 255, instar_rate=0.1)
    sim = fj.FractalSim(g, fj.SimConfig(plasticity="byte", block=64))
    r = next(r for r in sim.net.rules if r.plastic)
    post = r.offB  # one receiver that has just spiked; all of its sources have the same trace
    ids = jnp.full((64,), post, jnp.uint32)
    syn = np.asarray(fj.incoming(r, np.asarray([post], np.uint32), np)[0]).reshape(-1)
    xd = jnp.full((sim.N,), trace, jnp.float32).at[post].set(0.5)

    def settle(start):
        def f(W, t):
            W = sim._pass2([r], ids, jnp.int32(1), jnp.int32(1), W, xd, t, "byte")
            return W, W[r.rid][syn]

        W = {r.rid: jnp.full((r.total,), start, jnp.uint8)}
        W, path = jax.lax.scan(f, W, jnp.arange(4000, dtype=jnp.int32))
        return np.asarray(W[r.rid]), np.asarray(path, np.float64)

    for start in (0, 40):
        end, path = settle(start)
        assert path[1000:].mean() == pytest.approx(rest, abs=0.06)
        assert path[1000:].max() <= 5
        others = np.setdiff1d(np.arange(r.total), syn)
        assert (end[others] == start).all(), "a synapse of a silent receiver changed"


@pytest.mark.parametrize("mode", ["float", "byte"])
def test_gated_rule_opens_at_the_gate_and_stops_at_w_max(mode):
    """One update of one receiver: a trace equal to the gate counts, a lower one does not, and no weight passes ``w_max``."""
    import jax.numpy as jnp

    def step(gate, own, a_plus, rate, start):
        g = dataclasses.replace(sim_genome(b=2, d=0), a_plus=a_plus, instar_rate=rate, instar_gate=gate)
        sim = fj.FractalSim(g, fj.SimConfig(plasticity=mode, block=64))
        r = next(r for r in sim.net.rules if r.plastic)
        top = 255 if mode == "byte" else r.w_max_units
        syn = np.asarray(fj.incoming(r, np.asarray([r.offB], np.uint32), np)[0]).reshape(-1)
        xd = jnp.ones((sim.N,), jnp.float32).at[r.offB].set(own)
        W = {r.rid: jnp.full((r.total,), int(start * top), jnp.uint8 if mode == "byte" else sim.init()["W"][r.rid].dtype)}
        ids = jnp.full((64,), r.offB, jnp.uint32)
        return np.asarray(sim._pass2([r], ids, jnp.int32(1), jnp.int32(1), W, xd, jnp.int32(0), mode)[r.rid], np.float64)[syn], int(start * top), top

    for gate, own, opens in ((0.5, 0.5, True), (0.0, 0.0, True), (0.5, 0.49, False)):
        w, start, top = step(gate, own, 0.1, 0.1, 0.5)  # moves by 0.05 of the way to w_max
        assert (w > start).all() if opens else (w == start).all()
        assert (w < top).all()
    w, _, top = step(0.0, 0.0, 5.0, 0.001, 0.9)
    assert (w == top).all()


@pytest.mark.parametrize("mode", ["float", "byte"])
def test_a_source_below_its_trace_moves_the_weight_by_the_slow_part_only(mode):
    """One receiver: a source trace equal to ``instar_source`` counts as reached; below it a step, up or down, is ``instar_slow`` times as large."""
    import jax
    import jax.numpy as jnp

    def moved(start, a_plus=0.1, **new):
        """Mean single step from ``start`` as a fraction of w_max; many steps, so that the rounding of a byte averages out."""
        g = dataclasses.replace(sim_genome(b=2, d=0), a_plus=a_plus, instar_rate=0.1, **new)
        sim = fj.FractalSim(g, fj.SimConfig(plasticity=mode, block=64))
        r = next(r for r in sim.net.rules if r.plastic)
        top = 255 if mode == "byte" else r.w_max_units
        syn = np.asarray(fj.incoming(r, np.asarray([r.offB], np.uint32), np)[0]).reshape(-1)
        xd = jnp.full((sim.N,), 0.5, jnp.float32).at[r.offB].set(0.5)
        ids, begin = jnp.full((64,), r.offB, jnp.uint32), int(start * top)
        W = {r.rid: jnp.full((r.total,), begin, jnp.uint8 if mode == "byte" else sim.init()["W"][r.rid].dtype)}
        _, after = jax.lax.scan(
            lambda c, t: (c, sim._pass2([r], ids, jnp.int32(1), jnp.int32(1), W, xd, t, mode)[r.rid][syn]), 0, jnp.arange(8000, dtype=jnp.int32)
        )
        return (np.asarray(after, np.float64).mean() - begin) / top

    for start in (0.2, 0.8):
        full = 0.1 * (0.5 - start)  # towards half of w_max
        assert moved(start) == pytest.approx(full, rel=0.03)
        assert moved(start, instar_source=0.5, instar_slow=0.1) == pytest.approx(full, rel=0.03)
        assert moved(start, instar_source=0.51, instar_slow=0.1) == pytest.approx(0.1 * full, rel=0.06)
        assert moved(start, instar_source=0.51, instar_slow=0.01) == pytest.approx(0.01 * full, rel=0.15)  # below a tenth of a byte
        assert moved(start, instar_source=0.51, instar_slow=0.0) == 0.0
    # The full step of 0.41 would pass w_max from 0.9: it is made smaller first and clipped after that.
    assert moved(0.9, a_plus=1.0, instar_source=0.51, instar_slow=0.1) == pytest.approx(0.041, rel=0.06)


def test_gated_rule_changes_nothing_while_no_cell_passes_the_gate():
    def run(gate):
        g = dataclasses.replace(sim_genome(seed=13, tau_trace_ms=100.0), instar_rate=0.1, instar_gate=gate)
        s = fj.FractalSim(g, fj.SimConfig(plasticity="byte", block=64, max_spikes=2000))
        st = s.init()
        before = {k: np.array(v) for k, v in st["W"].items()}
        after, out = s.run(st, 1000)
        assert int(out["n_spikes"].sum()) > 1000
        return all(np.array_equal(before[k], np.asarray(v)) for k, v in after["W"].items())

    assert run(50.0)
    assert not run(1.0)


def test_genome_text_names_the_gated_rule_only_when_it_is_used():
    """The text of a genome is its identity, so a genome without the rule keeps the text it had before."""
    g = small_genome()
    assert list(g.to_dict()) == [
        "name", "seed", "b", "d", "rho", "module", "conns", "delay_base_steps", "delay_per_level_steps", "dt_ms",
        "receptor_tau_ms", "receptor_reversal_mV", "frac_bits", "w_jitter", "rounds", "a_plus", "a_minus",
        "tau_trace_ms", "region_levels",
    ]
    both = {"instar_rate", "instar_gate"}  # with the rule on the gate is always named, default or not
    for new, named in ((dict(instar_rate=0.1), both), (dict(instar_rate=0.1, instar_gate=0.3), both), (dict(instar_gate=0.3), {"instar_gate"})):
        h = dataclasses.replace(g, **new)
        assert set(h.to_dict()) - set(g.to_dict()) == named
        assert FractalGenome.from_json(h.to_json()) == h
    assert FractalGenome.from_json(g.to_json()) == g
    slow = dict(instar_source=1.0, instar_slow=0.01)
    for new, named in ((dict(instar_rate=0.1, **slow), both | set(slow)), (slow, set(slow)), (dict(instar_source=1.0), set(slow)), (dict(instar_slow=0.5), set(slow))):
        h = dataclasses.replace(g, **new)
        assert set(h.to_dict()) - set(g.to_dict()) == named
        assert FractalGenome.from_json(h.to_json()) == h


@pytest.mark.parametrize(
    "bad",
    [dict(instar_source=x) for x in (-1.0, float("nan"), float("inf"))]
    + [dict(instar_slow=x) for x in (-0.1, 1.1, float("nan"))]
    + [dict(instar_rate=x) for x in (-0.1, 1.1, float("nan"))] + [dict(instar_rate=0.1, instar_gate=x) for x in (-1.0, float("nan"), float("inf"))],
)
def test_gated_rule_refuses_values_outside_its_range(bad):
    with pytest.raises(ValueError, match="instar"):
        fj.compile_genome(dataclasses.replace(small_genome(), **bad))


# ---------------------------------------------------------------- byte rounding
def _round_bias(step_fn, delta, n):
    """Mean of (new - cur) - delta over n synapses at one step, and its standard error."""
    import jax.numpy as jnp

    syn = jnp.arange(n, dtype=jnp.uint32) * jnp.uint32(2654435761) + jnp.uint32(12345)
    cur = jnp.full((n,), 100.0, jnp.float32)
    new = step_fn(cur, jnp.full((n,), delta, jnp.float32), syn)
    err = np.asarray(new - cur, np.float64) - delta
    frac = delta - np.floor(delta)
    return err.mean(), np.sqrt(frac * (1 - frac) / n)


def test_byte_rounding_bias_is_below_the_stated_detection_limit():
    """Rounding bias per update, measured per synapse set with the exact variance of floor(delta + u).

    With n = 2e6 updates per delta the standard error is at most 0.5 / sqrt(2e6) = 3.5e-4 byte, so a
    bias of 0.005 byte is 14 standard errors away and the 4-standard-error limit is 1.4e-3 byte.
    Defect caught: an offset of +0.005 added to ``u`` (checked below with the detector itself).
    """
    import jax.numpy as jnp

    n = 2_000_000
    deltas = (0.3, 0.012, 0.9, -0.3, -0.012, -2.7, 1.5)
    good = lambda cur, d, s: fj._byte_step(cur, d, s, 7, 0, 99)  # noqa: E731
    for delta in deltas:
        bias, se = _round_bias(good, delta, n)
        assert abs(bias) < 4 * se + 1e-9, (delta, bias, se)
    biased = lambda cur, d, s: fj._byte_step(cur, d + 0.005, s, 7, 0, 99)  # noqa: E731
    bias, se = _round_bias(biased, 0.3, n)
    assert abs(bias) > 4 * se, "the detector cannot see a bias of 0.005 byte"
    # the stream differs between steps and directions (no reuse of one uniform)
    syn = jnp.arange(1000, dtype=jnp.uint32)
    cur = jnp.full((1000,), 100.0, jnp.float32)
    d = jnp.full((1000,), 0.5, jnp.float32)
    a = np.asarray(fj._byte_step(cur, d, syn, 7, 0, 99))
    assert not np.array_equal(a, np.asarray(fj._byte_step(cur, d, syn, 8, 0, 99)))
    assert not np.array_equal(a, np.asarray(fj._byte_step(cur, d, syn, 7, 1, 99)))


# ---------------------------------------------------------------- compiled rules against hand numbers
def test_compiled_rules_match_hand_written_numbers():
    """Hand computation for b = 3, d = 2, rho = 0.5, module 40 E + 20 PV, k0 = 24 everywhere,
    delay 5 + 7 h steps, weights 0.05 / 0.08 / 0.3 / 0.3 nS.

    In-degree per level (level 0: one group; levels 1, 2: b - 1 = 2 sibling groups):
    E->E and PV->PV 24, 12, 6; E->PV 24, 12, 8 (units of 2 cells: 12 -> 24; 3 -> 6; 1.5 units
    rounds to 2 -> 4 per sibling); PV->E 24, 12, 6. Out-degree = in-degree * n_dst / n_src.
    Weight units are round(w * 65536): 3277, 5243, 19661, 19661."""
    g = FractalGenome(
        name="hand", seed=9, b=3, d=2, rho=0.5,
        module=(CellType("E", "E", 40, True), CellType("PV", "PV", 20, False)),
        conns=(Conn("E", "E", 24, 0.05, plastic=True), Conn("E", "PV", 24, 0.08),
               Conn("PV", "E", 24, 0.3), Conn("PV", "PV", 24, 0.3)),
        delay_base_steps=5, delay_per_level_steps=7,
    )
    net = fj.compile_genome(g)
    expect = {  # (level, conn): (k_in, k_out, receptor, weight_units)
        (0, 0): (24, 24, 0, 3277), (0, 1): (24, 12, 0, 5243), (0, 2): (24, 48, 1, 19661),
        (0, 3): (24, 24, 1, 19661),
        (1, 0): (12, 12, 0, 3277), (1, 1): (12, 6, 0, 5243), (1, 2): (12, 24, 1, 19661),
        (1, 3): (12, 12, 1, 19661),
        (2, 0): (6, 6, 0, 3277), (2, 1): (8, 4, 0, 5243), (2, 2): (6, 12, 1, 19661),
        (2, 3): (6, 6, 1, 19661),
    }
    assert len(net.rules) == len(expect)
    ed = fj.enumerate_edges(g)
    for r in net.rules:
        k_in, k_out, rec, wu = expect[(r.level, r.conn)]
        assert (r.k_in, r.k_out, r.receptor, r.weight_units) == (k_in, k_out, rec, wu), r
        assert r.delay == 5 + 7 * r.level
        sel = ed["rule"] == r.rid
        assert (ed["delay_steps"][sel] == 5 + 7 * r.level).all()
        assert (ed["receptor"][sel] == rec).all()
        # realised weights: uniform in [0.5, 1.5) of the nominal, mean at the nominal within 2 %
        w = ed["weight_units"][sel].astype(float)
        lo, hi = (0.5 * wu - 1, 1.5 * wu + r.byte_scale)
        assert w.min() >= lo and w.max() <= hi, (r.rid, w.min(), w.max(), wu)
        assert abs(w.mean() / wu - 1.0) < 0.02, (r.rid, w.mean() / wu)
    # the report lists the same degrees (and the rounding of E->PV at level 2)
    got = {(x.level, x.conn): x.realized for x in net.in_degrees}
    assert got == {k: v[0] for k, v in expect.items()}
    assert {(x.level, x.conn): x.wanted for x in net.in_degrees} == {k: 24 / 2 ** k[0] for k in expect}


def test_dropped_levels_are_reported_with_wanted_and_realized_degree():
    g = small_genome(seed=2, b=3, d=2, nE=12, nI=4, k0=3, rho=0.3)
    net = fj.compile_genome(g)
    dropped = [x for x in net.in_degrees if not x.kept]
    assert dropped and all(x.realized == 0 and 0 < x.wanted < 3 for x in dropped)
    kept = {(x.level, x.conn) for x in net.in_degrees if x.kept}
    assert kept == {(r.level, r.conn) for r in net.rules}
    assert {x.wanted for x in net.in_degrees if x.level == 2} == {3 * 0.3**2}


# ---------------------------------------------------------------- external drive and initial voltage
def _drive_np(cell, t, seed, thr):
    with np.errstate(over="ignore"):
        return fj._drive_counts(np, cell, np.asarray(t, np.uint32), seed, thr)


def test_drive_statistics_and_seed_independence():
    n_cells, T, rate, dt = 1000, 400, 4000.0, 0.1
    p = rate * dt * 1e-3 / 4.0
    thr = np.uint32(np.floor(p * 2.0**32))
    cell = np.arange(n_cells, dtype=np.uint32)
    C = np.stack([_drive_np(cell, t, 1, thr) for t in range(T)]).astype(np.float64)
    n = C.size
    mean_exp, var_exp = 4 * p, 4 * p * (1 - p)
    assert abs(C.mean() - mean_exp) < 4 * np.sqrt(var_exp / n)
    assert abs(C.var() - var_exp) < 4 * var_exp * np.sqrt(2.0 / n) * 2
    X = C - mean_exp
    for lag in (1, 2, 3):  # steps
        z = (X[lag:] * X[:-lag]).mean() / var_exp * np.sqrt((T - lag) * n_cells)
        assert abs(z) < 4.5, ("step lag", lag, z)
    for lag in (1, 2, 7, 100):  # cells
        z = (X[:, lag:] * X[:, :-lag]).mean() / var_exp * np.sqrt(T * (n_cells - lag))
        assert abs(z) < 4.5, ("cell lag", lag, z)
    # the rate in the simulator is the genome's: threshold from rate * dt / 4 trials
    g = small_genome(seed=1, b=2, d=0, nE=50, nI=10)
    g = dataclasses.replace(g, module=(
        CellType("E", "E", 50, True, ext_rate_hz=4000.0, ext_weight_nS=0.2),
        CellType("PV", "PV", 10, False, ext_rate_hz=2000.0, ext_weight_nS=0.1)), conns=())
    sim = fj.FractalSim(g, fj.SimConfig())
    assert abs(sim.ext_thr[0] / 2.0**32 * 4 / (g.dt_ms * 1e-3) - 4000.0) < 1.0
    assert abs(sim.ext_thr[-1] / 2.0**32 * 4 / (g.dt_ms * 1e-3) - 2000.0) < 1.0


def test_drive_streams_of_different_seeds_are_uncorrelated_at_small_lags():
    """Seeds 1, 5, 6, 9 through the drive hash alone."""
    n_cells, T, thr = 2000, 60, np.uint32(0.1 * 2.0**32)
    cell = np.arange(n_cells, dtype=np.uint32)
    seeds = (1, 5, 6, 9)
    S = {s: np.stack([_drive_np(cell, t, s, thr) for t in range(T)]).astype(np.float64) for s in seeds}
    var = 4 * 0.1 * 0.9
    zmax = 0.0
    for a in seeds:
        for b in seeds:
            for lag in range(5):
                if a == b and lag == 0:
                    continue
                x, y = S[a][lag:] - 0.4, S[b][: T - lag] - 0.4
                zmax = max(zmax, abs((x * y).mean() / var * np.sqrt(x.size)))
    assert zmax < 4.5, zmax
    # negative control: the earlier hash (salt = 4 t + seed) makes seed 5 at step t equal seed 1 at t + 1
    def old(t, seed):
        with np.errstate(over="ignore"):
            salt = fj._mix(np, np.asarray(t * 4 + seed, np.uint32))
            return sum((fj._mix(np, cell * np.uint32(0x9E3779B1) + fj._mix(np, salt + np.uint32(j))) < thr
                        ).astype(np.int64) for j in range(4))
    assert np.array_equal(old(3, 5), old(4, 1))
    assert not np.array_equal(_drive_np(cell, 3, 5, thr), _drive_np(cell, 4, 1, thr))


def test_sim_step_uses_the_hashed_drive_and_spread_voltages_cover_the_range():
    g = small_genome(seed=5, b=2, d=0, nE=300, nI=100)
    g = dataclasses.replace(
        g,
        module=(CellType("E", "E", 300, True, ext_rate_hz=4000.0, ext_weight_nS=0.5),
                CellType("PV", "PV", 100, False, ext_rate_hz=1000.0, ext_weight_nS=0.25)),
        conns=(), receptor_tau_ms=(1e-3, 1e-3),  # g forgets within a step: g[:, 0] / w is the count
    )
    sim = fj.FractalSim(g, fj.SimConfig(v_init="spread"))
    st = sim.init()
    thr = sim.ext_thr
    cell = np.arange(sim.N, dtype=np.uint32)
    v0 = np.asarray(st["V"], np.float64)
    el, vt = np.asarray(sim._param_cols["EL_mV"]), np.asarray(sim._param_cols["VT_mV"])
    assert (v0 >= el).all() and (v0 < vt).all()
    assert len(np.unique(v0)) > 0.95 * sim.N
    for ti in range(2):
        m = sim.type_index == ti
        frac = (v0[m] - el[m]) / (vt[m] - el[m])
        assert abs(frac.mean() - 0.5) < 0.08 and frac.min() < 0.1 and frac.max() > 0.9
    for t in range(5):
        st, _ = sim.run(st, 1)
        count = np.rint(np.asarray(st["g"][:, 0]) / np.where(sim.type_index == 0, 0.5, 0.25))
        assert np.array_equal(count.astype(np.int32), _drive_np(cell, t, g.seed, thr)), t


# ---------------------------------------------------------------- the spike cap and the delivery counter
def test_spike_cap_overflow_is_exactly_the_number_of_undelivered_spikes():
    n_steps, B, cap_in = 300, 2, 4
    g = sim_genome(seed=11)
    sim = fj.FractalSim(g, fj.SimConfig(dtype="float32", record_spikes=True, block=B, max_spikes=cap_in))
    _, out = sim.run(sim.init(), n_steps)
    spk = np.asarray(out["spikes"])
    cap = -(-cap_in // B) * B
    n_by_type = np.stack([spk[:, sim.type_index == s].sum(1) for s in range(2)], axis=1)
    expected = np.maximum(n_by_type - cap, 0).sum(1)
    assert expected.sum() > 20, "cap never reached: the test would prove nothing"
    assert np.array_equal(np.asarray(out["overflow_spikes"]), expected)
    # deliveries are those of the processed spikes only: min(n, cap) per type times its out-degree
    k_out = [sum(r.k_out for r in sim.net.rules if r.src == s) for s in range(2)]
    ev = (np.minimum(n_by_type, cap) * np.asarray(k_out)).sum(1)
    assert np.array_equal(np.asarray(out["events"]), ev)
    assert (ev <= sim.events_bound).all()


def test_delivery_counter_is_bounded_by_max_spikes_and_refused_beyond_int32():
    g = FractalGenome.load(
        Path(__file__).resolve().parents[1] / "artifacts/etudes/jdna/fractal/genome_v2.json"
    )
    net = fj.compile_genome(g)
    k_out = [sum(r.k_out for r in net.rules if r.src == s) for s in range(2)]
    assert sum(32768 * k for k in k_out) < 2**31  # the default cap of run_scale.py is safe
    with pytest.raises(ValueError, match="int32"):
        fj.FractalSim(g, fj.SimConfig(max_spikes=10**6))


def test_shipped_genome_round_trip_and_size():
    """Genome v2 (a few hundred bytes of numbers) compiles to >= 1e9 synapses, >= 5e8 plastic (no run)."""
    path = Path(__file__).resolve().parents[1] / "artifacts/etudes/jdna/fractal/genome_v2.json"
    g = FractalGenome.load(path)
    assert FractalGenome.from_json(g.to_json()) == g
    net = fj.compile_genome(g)
    assert net.n_cells == 1_024_000
    assert net.n_synapses >= 10**9
    assert {(r.level, r.delay) for r in net.rules} == {(0, 5), (1, 10), (2, 15), (3, 20), (4, 25), (5, 30)}
    assert sum(r.total for r in net.rules if r.plastic) >= 5 * 10**8
    # the wanted in-degree is reported before rounding: 270 * 0.6**2 = 97.2 E->E synapses from level 2, 96 made
    e_to_e = {x.level: x for x in net.in_degrees if x.conn == 0}
    assert [e_to_e[h].wanted for h in range(6)] == pytest.approx([270 * 0.6**h for h in range(6)], rel=1e-12)
    assert e_to_e[2].realized == 96
    assert len(g.to_json().encode()) < 4000


def r_scale(sim, rid):
    return next(r.byte_scale for r in sim.net.rules if r.rid == rid)


# ---------------------------------------------------------------- second review: keys, weights, counters
def _two_equal_rules_genome(**kw):
    return FractalGenome(
        name="twins", seed=3, b=3, d=1, rho=0.5,
        module=(CellType("E", "E", 40, True), CellType("PV", "PV", 20, False)),
        conns=(Conn("E", "E", 24, 0.05), Conn("E", "E", 24, 0.05)), **kw,
    )


def test_wiring_keys_differ_between_modules_sibling_groups_and_equal_rules():
    """Permutations of two instances agree on about one synapse by chance (M * 1/M); identical keys
    would agree on all M. Defects caught: the instance number dropped from ``_instance_key``; the rule
    id dropped from the rule key."""
    net = fj.compile_genome(_two_equal_rules_genome())
    r0, r1 = net.rules[0], net.rules[1]  # level 0, same shape, rid 0 and 1
    assert (r0.n_s, r0.n_t, r0.M) == (r1.n_s, r1.n_t, r1.M) and r0.rid != r1.rid
    agree = lambda a, b: int((a == b).sum())  # noqa: E731
    limit = 12  # chance is ~1; 12 is far in the tail
    assert agree(_perm_np(r0, 0), _perm_np(r0, 1)) <= limit  # two modules (level 0, instances 0, 1)
    assert agree(_perm_np(r0, 0), _perm_np(r1, 0)) <= limit  # two rules of equal shape
    rl1 = next(r for r in net.rules if r.level == 1)  # level 1: instances 0 and 1 are k = 1, 2 of one block
    assert rl1.G == 2
    assert agree(_perm_np(rl1, 0), _perm_np(rl1, 1)) <= limit  # two sibling groups
    assert agree(_perm_np(rl1, 0), _perm_np(rl1, 2)) <= limit  # two target blocks
    assert agree(_perm_np(r0, 0), _perm_np(r0, 0)) == r0.M  # the test can see equality


def test_weights_spread_differ_between_rules_and_wmax_by_hand():
    g = FractalGenome(
        name="w", seed=4, b=3, d=1, rho=0.5,
        module=(CellType("E", "E", 40, True), CellType("PV", "PV", 20, False)),
        conns=(Conn("E", "PV", 40, 0.08), Conn("E", "PV", 40, 0.08),
               Conn("E", "E", 24, 0.05, plastic=True),
               Conn("E", "E", 24, 0.05, plastic=True, w_max_nS=0.06)),
    )
    net = fj.compile_genome(g)
    ed = fj.enumerate_edges(g)
    wu = 5243  # round(0.08 * 65536)
    sel0 = (ed["rule"] == 0)
    w0 = ed["weight_units"][sel0] / wu
    assert abs(w0.std() / w0.mean() - 0.2887) < 0.012, w0.std() / w0.mean()  # uniform on [0.5, 1.5)
    assert w0.min() < 0.51 and w0.max() > 1.49 and abs(w0.mean() - 1.0) < 0.01
    w1 = ed["weight_units"][ed["rule"] == 1]
    syn_eq = (ed["synapse"][sel0] == ed["synapse"][ed["rule"] == 1]).all()
    assert syn_eq and (ed["weight_units"][sel0] == w1).mean() < 0.02  # rules draw their own weights
    # w_max by hand: default 3 x 0.05 nS -> round(0.15 * 65536 / 255) = 39 units per byte, 9945 in all;
    # explicit 0.06 nS -> round(0.06 * 65536 / 255) = 15 units per byte, 3825 in all (0.0584 nS)
    rd = next(r for r in net.rules if r.conn == 2 and r.level == 0)
    rx = next(r for r in net.rules if r.conn == 3 and r.level == 0)
    assert (rd.byte_scale, rd.w_max_units) == (39, 9945)
    assert (rx.byte_scale, rx.w_max_units) == (15, 3825)


def test_counters_equal_counts_from_the_recorded_spikes():
    n_steps = 400
    g = sim_genome(seed=11)
    sim = fj.FractalSim(g, fj.SimConfig(dtype="float32", record_spikes=True, block=64, max_spikes=2000))
    st, out = sim.run(sim.init(), n_steps)
    spk = np.asarray(out["spikes"])
    assert spk.sum() > 500
    types = sim.type_index
    per_type = np.stack([spk[:, types == s].sum(1) for s in range(2)], axis=1)
    assert np.array_equal(np.asarray(out["n_spikes"]), per_type)
    assert per_type[:, 0].sum() != per_type[:, 1].sum()  # types cannot be swapped unseen
    assert np.array_equal(np.asarray(st["cell_counts"]), spk.sum(0))
    mod = spk.reshape(n_steps, sim.net.n_modules, sim.net.n_mod)
    want = np.stack(
        [mod[:, :, o : o + c].sum(axis=(0, 2)) for o, c in zip(sim.net.type_off, sim.net.type_count)], axis=1
    )
    assert np.array_equal(np.asarray(st["mod_counts"]), want)
    # accumulated over chunks, not reset: a second call continues the counts
    st2, out2 = sim.run(st, 100)
    assert np.asarray(st2["mod_counts"]).sum() == want.sum() + int(np.asarray(out2["n_spikes"]).sum())


def test_overflow_range_fires_on_a_negative_sum_and_bound_uses_the_rounded_cap():
    g = FractalGenome(
        name="hand", seed=9, b=3, d=2, rho=0.5,
        module=(CellType("E", "E", 40, True), CellType("PV", "PV", 20, False)),
        conns=(Conn("E", "E", 24, 0.05, plastic=True), Conn("E", "PV", 24, 0.08),
               Conn("PV", "E", 24, 0.3), Conn("PV", "PV", 24, 0.3)),
        delay_base_steps=5, delay_per_level_steps=7,
    )
    # out-degrees by hand (see test_compiled_rules_match_hand_written_numbers): E 64, PV 126;
    # max_spikes 9 with block 8 is a cap of 16 per type, so at most 16 * (64 + 126) = 3040 events
    sim = fj.FractalSim(g, fj.SimConfig(max_spikes=9, block=8))
    assert sim.events_bound == 3040
    _, out = sim.run(sim.init(), 1)
    assert int(np.asarray(out["overflow_range"]).sum()) == 0
    st = sim.init()
    st["ring"] = st["ring"].at[3].set(-5)  # slot of step 0, cell 1, receptor 1
    _, out = sim.run(st, 1)
    assert int(np.asarray(out["overflow_range"])[0]) == 1


def test_source_block_k_digits_below_by_hand_at_b3():
    """b = 3, d = 1, level 1: group k of a target in module m draws from module (m - k) mod 3, and a
    source in module m sends group k to module (m + k) mod 3. Defect: direction reversed in both."""
    g = FractalGenome(
        name="dir", seed=2, b=3, d=1, rho=0.5,
        module=(CellType("E", "E", 20, True),), conns=(Conn("E", "E", 12, 0.05),),
    )
    net = fj.compile_genome(g)
    r = next(x for x in net.rules if x.level == 1)
    qi, qo = r.qi, r.qo
    assert r.G == 2 and r.k_in == 2 * qi
    nm = net.n_mod
    for m, (m1, m2) in {0: (2, 1), 1: (0, 2), 2: (1, 0)}.items():  # modules of group k = 1, 2
        tgt = np.array([m * nm + 5], np.uint32)
        _, src, ok = fj.incoming(r, tgt, np)
        assert ok.all()
        assert (src[0, :qi] // nm == m1).all() and (src[0, qi:] // nm == m2).all(), (m, src[0] // nm)
    for m, (m1, m2) in {0: (1, 2), 1: (2, 0), 2: (0, 1)}.items():
        _, dst, ok = fj.outgoing(r, np.array([m * nm + 7], np.uint32), np)
        assert (dst[0, :qo] // nm == m1).all() and (dst[0, qo:] // nm == m2).all(), (m, dst[0] // nm)


def test_default_rounds_and_large_synapse_numbers_in_the_last_modules_of_v2():
    assert FractalGenome.__dataclass_fields__["rounds"].default == 8
    g2 = FractalGenome.load(Path(__file__).resolve().parents[1] / "artifacts/etudes/jdna/fractal/genome_v2.json")
    assert all(r.rounds == 8 for r in fj.compile_genome(g2).rules)
    # no rule of v2 has 2**28 synapses (the largest has 2.2e8), so use the same genome with E->E at k0 = 400:
    # its level-0 rule has 3.3e8 synapses
    g = dataclasses.replace(g2, conns=(dataclasses.replace(g2.conns[0], k0=400), *g2.conns[1:]))
    net = fj.compile_genome(g)
    rng = np.random.default_rng(5)
    biggest = 0
    with np.errstate(over="ignore"):
        for r in net.rules:
            last = net.n_cells - net.n_mod * 2 + np.arange(net.n_mod * 2)  # the last two modules
            src = last[(last % net.n_mod >= r.offA) & (last % net.n_mod < r.offA + r.nA)]
            src = rng.choice(src, 6, replace=False).astype(np.uint32)
            syn, par, ok = fj.outgoing(r, src, np)
            assert ok.all() and syn.max() < r.total
            biggest = max(biggest, int(syn.max()))
            pick = rng.integers(0, syn.shape[1], 25)
            for i, s in enumerate(src):
                tg = par[i, pick]
                syn_i, src_i, _ = fj.incoming(r, tg, np)
                hit = (syn_i == syn[i, pick][:, None]) & (src_i == s)
                assert hit.any(axis=1).all(), (r.rid, "incoming does not return the outgoing synapse")
    assert biggest > 2**28, "no synapse number above 2**28 was exercised"


def test_in_degree_report_has_a_row_for_a_connection_below_its_first_level():
    g = _two_equal_rules_genome()
    g = dataclasses.replace(g, conns=(dataclasses.replace(g.conns[0], first_level=5), g.conns[1]))
    net = fj.compile_genome(g)  # d = 1: levels 0 and 1 are both below first_level 5
    rows = [x for x in net.in_degrees if x.conn == 0]
    assert [(x.level, x.realized, x.kept, x.reason) for x in rows] == [
        (0, 0, False, "below first_level"), (1, 0, False, "below first_level")]
    assert rows[0].wanted == 24 and rows[1].wanted == 12
    assert not any(r.conn == 0 for r in net.rules)
    assert {x.level for x in net.in_degrees if x.conn == 1 and x.kept} == {0, 1}


def test_drive_salt_pairs_of_seeds_are_not_shifted_copies():
    """200 seeds x 40,000 steps: salts coincide only by chance and never in two consecutive steps.
    Defect: salt = mix(t C + base(seed)), under which seed 503 at step 5329 equals seed 920 at step 7."""
    steps = np.arange(40_000, dtype=np.uint32)
    seeds = list(range(1, 201))  # held-out seeds 401-405 are not touched
    with np.errstate(over="ignore"):
        salts = np.concatenate([_drive_salt_np(steps, s) for s in seeds])
    owner = np.repeat(np.arange(len(seeds)), steps.size)
    where = np.tile(steps.astype(np.int64), len(seeds))
    order = np.argsort(salts, kind="stable")
    ss = salts[order]
    dup = np.nonzero(ss[1:] == ss[:-1])[0]
    hits = {(int(owner[order[i]]), int(where[order[i]]), int(owner[order[i + 1]]), int(where[order[i + 1]]))
            for i in dup}
    assert len(hits) < 4 * (salts.size**2 / 2 / 2.0**32)  # chance: 7.4e3 for 8e6 salts, 4x margin
    assert not any((a, t + 1, b, u + 1) in hits for a, t, b, u in hits), "a shifted copy: two in a row"
    with np.errstate(over="ignore"):
        assert _drive_salt_np(np.asarray([5329], np.uint32), 503) != _drive_salt_np(np.asarray([7], np.uint32), 920)

    def old(t, s):  # the formula of the first review fix
        base = fj._mix_int((s * 0x9E3779B1 + 0xD1B54A35) % 2**32)
        with np.errstate(over="ignore"):
            return fj._mix(np, t * np.uint32(0x85EBCA6B) + np.uint32(base))
    assert old(np.asarray([5329], np.uint32), 503) == old(np.asarray([7], np.uint32), 920)


def _drive_salt_np(t, seed):
    return fj._drive_salt(np, t, seed)


# ---------------------------------------------------------------- regions: the top levels of the tree
def _synapses(g, n_regions):
    """Synapses inside each of ``n_regions`` equal regions, as one multiset per region of (rule, source,
    target, weight, delay) with the cells numbered inside the region; and all synapses between regions."""
    net, e = fj.compile_genome(g), fj.enumerate_edges(g)
    per = net.n_cells // n_regions
    pre, post = e["pre"], e["post"]
    rows = np.stack([e["rule"], pre % per, post % per, e["weight_units"], e["delay_steps"]], axis=1)
    inside = [
        Counter(map(tuple, rows[(pre // per == r) & (post // per == r)].tolist())) for r in range(n_regions)
    ]
    far = pre // per != post // per
    # a pair of regions and the cells inside each, without the rule and the delay: both name the level
    between = Counter(zip((pre // per)[far].tolist(), (post // per)[far].tolist(),
                          (pre % per)[far].tolist(), (post % per)[far].tolist()))
    return inside, between


def _kept(small, large):
    return 1.0 - sum((small - large).values()) / sum(small.values())


@pytest.mark.parametrize("region_levels", [1, 2])
def test_a_region_that_grows_keeps_its_synapses_whatever_the_other_regions_do(region_levels):
    """Three or nine regions of 3 modules grow to 9 modules each. Defects caught: the global number of an
    instance in the wiring key, or of a synapse in the weight hash; a wrong number of regions."""
    n, d = 3**region_levels, region_levels + 1
    g = small_genome(seed=5, b=3, d=d, nE=30, nI=10, k0=9, rho=0.8, region_levels=region_levels)
    small, small_between = _synapses(g, n)
    large, large_between = _synapses(g.with_depth(d + 1), n)
    assert [_kept(a, c) for a, c in zip(small, large)] == [1.0] * n
    assert all(sum(c.values()) > sum(a.values()) for a, c in zip(small, large))
    # regions are not copies of each other
    assert max(_kept(small[0], small[1]), _kept(small[1], small[2])) < 0.05
    # synapses between regions are not kept: regions are joined at their final size
    assert sum(small_between.values()) > 1000 and _kept(small_between, large_between) < 0.1
    # negative control: without regions only the first block of modules keeps its synapses
    plain = dataclasses.replace(g, region_levels=0)
    small, large = _synapses(plain, n)[0], _synapses(plain.with_depth(d + 1), n)[0]
    kept = [_kept(a, c) for a, c in zip(small, large)]
    assert kept[0] == 1.0 and max(kept[1:]) < 0.05


def test_regions_keep_degrees_levels_and_the_first_region():
    g = small_genome(seed=2, b=3, d=2, nE=40, nI=10, k0=12, rho=0.7, region_levels=1)
    net = fj.compile_genome(g)
    assert _degree_violations(g, net, fj.enumerate_edges(g)) == []
    assert [r.regions for r in net.rules if r.conn == 0] == [3, 3, 1]  # level 2 joins the regions
    # the first region, and every synapse between regions, are those of the genome without regions
    plain = dataclasses.replace(g, region_levels=0)
    (first, second, _), between = _synapses(g, 3)
    (first0, second0, _), between0 = _synapses(plain, 3)
    assert first == first0 and between == between0 and _kept(second, second0) < 0.05
    import jax.numpy as jnp

    ids = np.arange(0, net.n_cells, 7, dtype=np.uint32)
    for r in net.rules:
        for fn in (fj.outgoing, fj.incoming):
            a, c = fn(r, ids, np), fn(r, jnp.asarray(ids), jnp)
            assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, c))
            w = fj.initial_weight_units(r, a[0].reshape(-1), np)
            assert np.array_equal(w, np.asarray(fj.initial_weight_units(r, c[0].reshape(-1), jnp)))


def test_hash_numbers_are_distinct_and_do_not_depend_on_the_size_of_a_region():
    ids = {per: fj._key_index(np, np.arange(9 * per, dtype=np.uint32), 9 * per, 9).reshape(9, per) for per in (4, 36)}
    assert np.array_equal(ids[4], ids[36][:, :4])
    assert len(np.unique(ids[36])) == ids[36].size and np.array_equal(ids[36][0], np.arange(36))
    # the last item of the largest array a rule may have: no wrap in uint32
    total = 3 * (2**31 // 3)
    last = int(fj._key_index(np, np.array([total - 1], np.uint32), total, 3)[0])
    assert last == 2 * (2**32 // 3) + total // 3 - 1 < 2**32


@pytest.mark.parametrize("region_levels", [1, 0])
def test_cells_of_a_region_run_the_same_when_the_other_region_grows(region_levels):
    """Two regions of 2 modules grow to 4 modules each, with a rho at which nothing joins them. Drive,
    current spread, first voltages, weights and byte rounding of the second region stay as they were.
    ``region_levels = 0`` is the negative control."""
    g = small_genome(seed=8, b=2, d=2, nE=180, nI=45, k0=50, rho=0.05, region_levels=region_levels, a_plus=0.05)
    g = dataclasses.replace(
        g, module=tuple(dataclasses.replace(c, ext_rate_hz=3000.0, ext_weight_nS=1.0) for c in g.module)
    )
    spikes, weights = [], []
    for d in (2, 3):
        sim = fj.FractalSim(g.with_depth(d), fj.SimConfig(plasticity="byte", v_init="spread", record_spikes=True))
        assert {r.level for r in sim.net.rules} == {0, 1}
        state, out = sim.run(sim.init(), 1000)
        first = sim.N // 2
        spikes.append(np.asarray(out["spikes"])[:, first : first + 2 * sim.net.n_mod])
        r0 = sim.net.rules[0]
        w = np.asarray(state["W"][r0.rid])[r0.total // 2 :][: 2 * r0.M]
        w0 = np.asarray(sim.initial_weights(r0.rid))[r0.total // 2 :][: 2 * r0.M]
        assert (w != w0).mean() > 0.05, "no weight changed: the test would prove nothing"
        weights.append(w)
    assert spikes[0].sum() > 1000, "region silent: the test would prove nothing"
    same = np.array_equal(*spikes) and np.array_equal(*weights)
    assert same == bool(region_levels)


@pytest.mark.parametrize("region_levels", [-1, 3])
def test_region_levels_outside_the_tree_are_refused(region_levels):
    with pytest.raises(ValueError, match="region_levels"):
        fj.compile_genome(small_genome(b=2, d=2, region_levels=region_levels))
