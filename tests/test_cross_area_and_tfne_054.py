"""Tests of cross area and tfne 054, merged from 4 files; each part starts with its old file name."""

from dataclasses import replace

import numpy as np
import pytest

import jaxfne
import jaxfne as jtfne
from jaxfne.fields import (
    cross_area_coherence,
    multi_area_spectrolaminar_readout,
    population_rate,
)
from jaxfne.tfne import (
    TFNEError,
    _emit_rulestmt,
    normalize,
    parse,
    realize,
    resolve,
    to_configuration,
    to_neuronal_tensor,
)

# --- cross_area_observations_054 ---
# 0.5.4 item 3: local vs inter-area observations as declared operators.
#
# Per-area Q/Phi (`population_rate`, `multi_area_spectrolaminar_readout`)
# plus cross-area coupling (`cross_area_coherence`: magnitude-squared
# coherence with cross-spectrum phase); all computed in the observation
# layer (`jaxfne.fields`), never plotting-side. Adversarial silence
# (zero/constant inputs) is a declared `valid=False`, not a silent NaN.
DT_MS = 0.5
FS = 1000.0 / DT_MS


def _sine(freq_hz, t, phase=0.0):
    return np.sin(2.0 * np.pi * freq_hz * t / FS + phase)


def test_population_rate_exact_and_refusals():
    spikes = np.ones((100, 8), dtype=np.float32)
    assert np.allclose(np.asarray(population_rate(spikes, DT_MS)), 1000.0 / DT_MS)
    assert np.allclose(np.asarray(population_rate(np.zeros((50, 3)), DT_MS)), 0.0)
    with pytest.raises(ValueError):
        population_rate(np.ones((10, 4)), 0.0)
    with pytest.raises(ValueError):
        population_rate(np.ones(10))
    bad = np.ones((10, 4))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        population_rate(bad, DT_MS)


def test_coherence_identical_sines_is_one():
    t = np.arange(4000)
    out = cross_area_coherence(_sine(10.0, t), _sine(10.0, t), DT_MS)
    # Identical signals cohere everywhere: check the 10 Hz bin, not argmax.
    peak = int(np.argmin(np.abs(out["freq_hz"] - 10.0)))
    assert float(out["freq_hz"][peak]) == pytest.approx(10.0, abs=2.0)
    assert float(out["coherence"][peak]) > 0.99
    assert bool(out["valid"][peak])


def test_cross_phase_tracks_delay():
    t = np.arange(4000)
    d_ms, f = 5.0, 10.0
    d_steps = int(round(d_ms / DT_MS))
    x = _sine(f, t)
    y = np.concatenate([np.zeros(d_steps), x[: len(t) - d_steps]])
    out = cross_area_coherence(x, y, DT_MS)
    peak = int(np.argmax(out["coherence"]))
    # csd(x, y) angle = phi_y - phi_x = -2*pi*f*d for a pure delay.
    assert float(out["cross_phase_rad"][peak]) == pytest.approx(
        -2.0 * np.pi * f * d_ms / 1000.0, abs=0.3
    )


def test_coherence_independent_noise_is_low():
    rng = np.random.default_rng(0)
    out = cross_area_coherence(rng.normal(size=4000), rng.normal(size=4000), DT_MS)
    assert float(np.max(out["coherence"])) < 0.7


def test_silent_inputs_declared_not_nan():
    out = cross_area_coherence(np.zeros(500), np.zeros(500), DT_MS)
    assert not bool(out["valid"].any())
    assert np.allclose(np.asarray(out["coherence"]), 0.0)
    assert np.allclose(np.asarray(out["cross_phase_rad"]), 0.0)
    const = cross_area_coherence(np.ones(500), np.ones(500), DT_MS)
    assert not bool(const["valid"].any())


def test_coherence_refusals():
    with pytest.raises(ValueError):
        cross_area_coherence(np.ones(100), np.ones(50), DT_MS)
    bad = np.ones(100)
    bad[3] = np.nan
    with pytest.raises(ValueError):
        cross_area_coherence(bad, np.ones(100), DT_MS)
    with pytest.raises(ValueError):
        cross_area_coherence(np.ones(7), np.ones(7), DT_MS)


@pytest.mark.parametrize("t", [288, 1000, 2000, 4608, 10000])
def test_coherence_uses_at_least_eight_segments(t):
    # T-12: one Welch segment gives coherence 1 at every bin; K segments bias
    # independent noise to about 1/K. nperseg = min(1024, 2T // 9) keeps K >= 8.
    rng = np.random.default_rng(t)
    out = cross_area_coherence(rng.standard_normal(t), rng.standard_normal(t), DT_MS)
    seg = out["nperseg"]
    assert seg == min(1024, (2 * t) // 9)
    k = (t - seg // 2) // (seg - seg // 2)
    assert k >= 8, f"T={t}: {k} segments"
    median = float(np.median(np.asarray(out["coherence"])[np.asarray(out["valid"])]))
    assert median < 0.25, f"T={t}: independent noise reads median coherence {median:.3f}"


def test_coherence_refuses_below_288_samples():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="T >= 288"):
        cross_area_coherence(rng.standard_normal(287), rng.standard_normal(287), DT_MS)


def test_coherence_refuses_when_welch_fails(monkeypatch):
    # No periodogram fallback: one segment gives coherence 1 at every bin (T-12).
    from jaxfne.vis import core as _core

    def _raise(x, fs_hz, *, nperseg=256, freq_max_hz=None):
        raise ValueError("forced Welch failure")

    monkeypatch.setattr(_core, "welch_psd", _raise)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="single periodogram carries no coherence"):
        cross_area_coherence(rng.standard_normal(300), rng.standard_normal(300), DT_MS)


def test_ensemble_per_area_and_cross_observations():
    def _col(name, n, seed):
        cfg = (
            jtfne.Configuration()
            .runtime(duration_ms=150, dt_ms=DT_MS, seed=seed, recurrent_backend="edge_list")
            .column(name, layers=["L2/3", "L4"], n=n)
            .cell_types({"E": 0.8, "PV": 0.2})
            .connectivity()
            .set_emitter(family="izhikevich")
            .probes(["spikes", "V_m"], n_contacts=8)
        )
        return jtfne.construct(cfg)

    m1, m2 = _col("V1", 12, 0), _col("V2", 8, 1)
    ens = jtfne.connect(m1, m2, namespace=("A", "B"))
    # 150 ms = 300 samples: cross_area_coherence needs T >= 288 (T-12).
    sig = jtfne.simulate(ens, duration_ms=150.0, dt_ms=DT_MS, seed=7)
    spikes = np.asarray(sig.V_m) * 0.0 + np.asarray(sig.spikes)
    r0 = np.asarray(population_rate(spikes[:, :12], DT_MS))
    r1 = np.asarray(population_rate(spikes[:, 12:], DT_MS))
    assert r0.shape == r1.shape == (300,)
    assert bool(np.isfinite(r0).all()) and bool(np.isfinite(r1).all())
    neurons = {"area": np.array(["A/V1"] * 12 + ["A/V2"] * 8)}
    ros = multi_area_spectrolaminar_readout(np.asarray(sig.V_m), neurons, dt_ms=DT_MS)
    assert set(ros) == {"A/V1", "A/V2"}
    assert all(bool(np.isfinite(np.asarray(r["relative_power"])).all()) for r in ros.values())
    out = cross_area_coherence(r0, r1, DT_MS)
    assert bool(np.isfinite(np.asarray(out["coherence"])).all())
    assert out["cross_phase_rad"].shape == out["freq_hz"].shape


# --- cross_area_plasticity_054 ---
# 0.5.4 item 4: cross-area plasticity owned by the projection.
#
# `ensemble_edge_ownership` maps merged edge indices to member ranges and
# per-rule cross ranges (W_12, W_21 separately). A `plasticity_mask` built
# from those ranges scopes HDP to the cross-area projection (or freezes
# it) with the 0.5.3 disable/replay semantics: masked edges are carried
# exactly, replay is bit-identical.
GAINS = {
    "K_HDP": 0.2,
    "K_ctrl": 0.3,
    "K_w_ctrl": 0.002,
    "alpha": 0.05,
    "tau_0_ms": 5.0,
    "noise_scale": 0.0,
}


def _col(name, n, seed):
    cfg = (
        jtfne.Configuration()
        .runtime(duration_ms=40, dt_ms=DT_MS, seed=seed, recurrent_backend="edge_list")
        .column(name, layers=["L2/3", "L4"], n=n)
        .cell_types({"E": 0.8, "PV": 0.2})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m"], n_contacts=8)
    )
    return jtfne.construct(cfg)


def _ens():
    m1, m2 = _col("V1", 12, 0), _col("V2", 8, 1)
    return jtfne.connect(
        m1,
        m2,
        namespace=("A", "B"),
        edges=[
            dict(
                source={"model": 0, "area": "V1", "cell_type": "E"},
                target={"model": 1, "area": "V2"},
                probability=0.3,
                weight=0.5,
                sign="excitatory",
            ),
            dict(
                source={"model": 1, "area": "V2", "cell_type": "E"},
                target={"model": 0, "area": "V1"},
                probability=0.3,
                weight=0.5,
                sign="excitatory",
            ),
        ],
    )


def _run_masked(ens, mask):
    hp = dict(GAINS, plasticity_mask=np.asarray(mask, dtype=np.float32))
    model = replace(ens, cfg=ens.cfg.runtime(enable_hdp=True, hdp_params=hp))
    sig = jtfne.simulate(model, duration_ms=40.0, dt_ms=DT_MS, seed=7)
    return model, sig, np.asarray(model.last_hdp_diagnostics()["w_final"])


def test_ownership_ranges_and_fail_closed():
    ens = _ens()
    own = jtfne.ensemble_edge_ownership(ens)
    n = int(ens.params["edge_list"].n_edges)
    lo0, hi0 = own["member_ranges"][0]
    assert (lo0, hi0) == (0, hi0)
    (lo1, hi1), (c0lo, c0hi), (c1lo, c1hi) = (
        own["member_ranges"][1],
        own["cross_ranges"][0],
        own["cross_ranges"][1],
    )
    assert hi0 == lo1 and hi1 == c0lo and c0hi == c1lo and c1hi == n
    assert c0hi > c0lo and c1hi > c1lo  # both directions wired
    with pytest.raises(ValueError):
        jtfne.ensemble_edge_ownership(_col("V1", 12, 0))


def test_cross_only_mask_freezes_members():
    ens = _ens()
    own = jtfne.ensemble_edge_ownership(ens)
    n = int(ens.params["edge_list"].n_edges)
    w0 = np.asarray(ens.params["edge_list"].weight)
    mask = np.zeros(n)
    for lo, hi in own["cross_ranges"]:
        mask[lo:hi] = 1.0
    _, sig, wf = _run_masked(ens, mask)
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
    mid = np.zeros(n, dtype=bool)
    for lo, hi in own["member_ranges"]:
        mid[lo:hi] = True
    assert bool(np.array_equal(wf[mid], w0[mid]))  # frozen exactly
    assert bool((np.abs(wf[~mid] - w0[~mid]) > 0).any())  # W_12/W_21 moved


def test_member_only_mask_freezes_cross():
    ens = _ens()
    own = jtfne.ensemble_edge_ownership(ens)
    n = int(ens.params["edge_list"].n_edges)
    w0 = np.asarray(ens.params["edge_list"].weight)
    mask = np.zeros(n)
    for lo, hi in own["member_ranges"]:
        mask[lo:hi] = 1.0
    _, _, wf = _run_masked(ens, mask)
    x = np.zeros(n, dtype=bool)
    for lo, hi in own["cross_ranges"]:
        x[lo:hi] = True
    assert bool(np.array_equal(wf[x], w0[x]))  # cross frozen exactly
    assert bool((np.abs(wf[~x] - w0[~x]) > 0).any())  # members moved


def test_zero_mask_disables_and_replay_is_exact():
    ens = _ens()
    n = int(ens.params["edge_list"].n_edges)
    w0 = np.asarray(ens.params["edge_list"].weight)
    _, sig1, wf1 = _run_masked(ens, np.zeros(n))
    assert bool(np.array_equal(wf1, w0))
    _, sig2, wf2 = _run_masked(ens, np.zeros(n))
    assert bool(np.array_equal(np.asarray(sig1.V_m), np.asarray(sig2.V_m)))
    assert bool(np.array_equal(wf1, wf2))


# --- tfne_hierarchical_flat_054 ---
# 0.5.4 item 2: hierarchical <-> flattened identity.
#
# A nested program (areas composed of layers, composed with a cross rule)
# and a flat program (leaf pairs composed directly, same leaf multiset in
# the same realized order, same rules and frontiers) give the same realized
# values and bit-identical runs. This closes agent-native step 2
# (canonical TFNE -> JaxFNE compilation and `I`) for composed models: the
# hierarchy is a scoping device, not a numerical one.
HIER = """
O[ff] := [mechanism = AMPA; weight = 0.5; $L.out>$R.in];
out[V1] := [L4];
in[V2] := [L4];
L4 := [C = {E}; N = 4];
L5 := [C = {E}; N = 2];
V1 := L4 O L5;
V2 := L4 O L5;
V := V1 O[ff] V2;
x : V : y
"""
FLAT = """
O[ff] := [mechanism = AMPA; weight = 0.5; $L.out>$R.in];
out[A] := [X1];
in[B] := [X3];
X1 := [C = {E}; N = 4];
X2 := [C = {E}; N = 2];
X3 := [C = {E}; N = 4];
X4 := [C = {E}; N = 2];
A := X1 O X2;
B := X3 O X4;
C := A O[ff] B;
x : C : y
"""


def _run(prog):
    program = parse(prog)
    realized = realize(resolve(program), program, seed=0)
    model = jaxfne.construct(
        to_configuration(realized, duration_ms=5.0, dt_ms=0.5).runtime(
            recurrent_backend="edge_list"
        )
    )
    sig = jaxfne.simulate(model, duration_ms=5.0, dt_ms=0.5, seed=3)
    return realized, model, sig


def _suffix(path):
    return path.split(".")[-2] + "/" + path.split(".")[-1]


def test_hierarchical_flat_same_realized_values():
    rh, _, _ = _run(HIER)
    rf, _, _ = _run(FLAT)
    assert rh.s["n_neurons"] == rf.s["n_neurons"] == 12
    # same leaf multiset in the same order, modulo the area prefix:
    # V.V1.L4 ~ C.A.X1, V.V1.L5 ~ C.A.X2, V.V2.L4 ~ C.B.X3, V.V2.L5 ~ C.B.X4.
    kinds_h = [p.split(".")[-1] for p in rh.s["neuron_paths"]]
    assert kinds_h == ["L4"] * 4 + ["L5"] * 2 + ["L4"] * 4 + ["L5"] * 2
    kinds_f = [p.split(".")[-1] for p in rf.s["neuron_paths"]]
    assert kinds_f == ["X1"] * 4 + ["X2"] * 2 + ["X3"] * 4 + ["X4"] * 2
    for key in ("edge_pre", "edge_post", "edge_weight", "edge_mechanism"):
        assert np.array_equal(np.asarray(rh.s[key]), np.asarray(rf.s[key])), key


def test_hierarchical_flat_runs_bit_identical():
    _, mh, sh = _run(HIER)
    _, mf, sf = _run(FLAT)
    el_h, el_f = mh.params["edge_list"], mf.params["edge_list"]
    assert np.array_equal(np.asarray(el_h.pre), np.asarray(el_f.pre))
    assert np.array_equal(np.asarray(el_h.post), np.asarray(el_f.post))
    assert np.array_equal(np.asarray(el_h.weight), np.asarray(el_f.weight))
    assert np.array_equal(np.asarray(sh.V_m), np.asarray(sf.V_m))
    assert np.array_equal(np.asarray(sh.spikes), np.asarray(sf.spikes))


# --- tfne_per_statement_delay_054 ---
# 0.5.4 item 1c: per-statement delay in S12 rule bodies.
#
# Each inter-area projection in a rule body declares its own delay
# (`[delay=MS]`, alone or with `[mech=...]` in either order), overriding
# the rule default for that statement's projections only. Delays are ms at
# the grammar level and realize to steps at construction (0.5.2 rule).
PROG = """
O[ff] := [mechanism = AMPA; weight = 0.5; delay = 1.0; {L4}>{L4} [delay=2.0]; {L4}>L5 [mech=AMPA, delay=4.0]; {L5}>L4 [delay=3.0, mech=AMPA]];
L4 := [C = {E}; N = 2];
L5 := [C = {E}; N = 1];
V1 := L4 O L5;
V2 := L4 O L5;
V := V1 O[ff] V2;
x : V : y
"""


def _stmts():
    return parse(PROG).rules["ff"].body


def test_statement_delay_parses():
    d0, d1, d2 = _stmts()
    assert d0.delay == 2.0 and d0.mechanism is None
    assert (d1.mechanism, d1.delay) == ("AMPA", 4.0)
    assert (d2.mechanism, d2.delay) == ("AMPA", 3.0)


def test_statement_delay_refusals():
    for bad in (
        "[delay=-1.0]",
        "[delay=abc]",
        "[delay=2.0, delay=3.0]",
        "[mech=AMPA, mech=GABA_A]",
        "[speed=2.0]",
    ):
        with pytest.raises(TFNEError):
            parse(
                "O[r] := [mechanism = AMPA; $L>$R " + bad + "];\n"
                "L := [C = {E}; N = 1];\n"
                "A := L; B := L;\nV := A O[r] B;\nx : V : y\n"
            )


def test_statement_delay_overrides_rule_default():
    explicit = resolve(parse(PROG))
    delays = {(r.pre_label, r.post_label): r.delay for r in explicit.relations}
    assert delays[("{L4}", "{L4}")] == 2.0
    assert delays[("{L4}", "L5")] == 4.0
    assert delays[("{L5}", "L4")] == 3.0
    # a silent statement keeps the rule default (None = default at this stage):
    prog2 = PROG.replace("{L5}>L4 [delay=3.0, mech=AMPA]", "{L5}>L4 [mech=AMPA]")
    explicit2 = resolve(parse(prog2))
    delays2 = {(r.pre_label, r.post_label): r.delay for r in explicit2.relations}
    assert delays2[("{L5}", "L4")] is None


def test_statement_delay_reaches_tensor_and_steps():
    program = parse(PROG)
    explicit = resolve(program)
    realized = realize(explicit, program, seed=0)
    tensor = to_neuronal_tensor(explicit)
    area_delays = sorted(
        {c.delay_ms for c in tensor.area_connections}
        | {c.delay_ms for a in tensor.areas for c in a.inter_connections}
    )
    assert area_delays == [2.0, 3.0, 4.0]
    model = jaxfne.construct(
        to_configuration(realized, duration_ms=5.0, dt_ms=DT_MS).runtime(
            recurrent_backend="edge_list"
        )
    )
    steps = sorted(set(np.asarray(model.params["edge_list"].delay_steps).tolist()))
    assert steps == [4, 6, 8]


def test_meta_statement_delay_reaches_tensor():
    prog = """
O[m] := [mechanism = AMPA; weight = 0.5; $L.out>$R.in [delay=5.0]];
out[UP] := [L4];
in[DN] := [L5];
L4 := [C = {E}; N = 2];
L5 := [C = {E}; N = 1];
UP := L4 O L5;
DN := L4 O L5;
V := UP O[m] DN;
x : V : y
"""
    explicit = resolve(parse(prog))
    tensor = to_neuronal_tensor(explicit)
    delays = {c.delay_ms for c in tensor.area_connections} | {
        c.delay_ms for a in tensor.areas for c in a.inter_connections
    }
    assert delays == {5.0}


def test_statement_emit_roundtrip_stable():
    first = normalize(parse(PROG))
    assert normalize(parse(first)) == first
    assert _emit_rulestmt(_stmts()[1]) == "{L4} > L5 [mech=AMPA, delay=4.0]"


def test_relation_origin_reports_the_compiled_statement_delay():
    """A projection's origin reports the delay that compiles: its own
    [delay=...], not the rule default (`delay = 1.0` in PROG)."""
    program = parse(PROG)
    explicit = resolve(program)
    realized = realize(explicit, program, seed=0)
    assert len(explicit.relations) == 3
    assert all(rel.delay is not None for rel in explicit.relations)
    origins = realized.I["rule_origins"]
    for rel in explicit.relations:
        assert origins[rel.key]["params"]["delay"] == rel.delay
    assert sorted(o["params"]["delay"] for o in origins.values()) == [2.0, 3.0, 4.0]
