"""Tests of jdna guards, merged from 2 files; each part starts with its old file name."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from jaxfne.experimental_hpc import fractal_jdna as fj
from jaxfne.experimental_hpc.fractal_jdna import (
    CellType,
    Conn,
    FractalGenome,
    FractalSim,
    SimConfig,
)
from jaxfne.jdna import (
    AreaGenome,
    ConnectionRuleGenome,
    LayerGenome,
    PseudoGenome,
    compress_to_jdna,
    develop,
    expand_area_connection_rules,
    genome_rules_hash,
    jdna_compression_report,
    pseudogenome_from_dict,
    validate_genome,
)
from jaxfne.jdna.genome import _allocate_counts, _canonical, _check_realized_constraints
from jaxfne.neuronal_tensor import (
    Area,
    AreaConnection,
    Geometry3D,
    InterConnection,
    Layer,
    NeuronalTensor,
    NeuronType,
    PlasticParams,
    Pose3D,
    StaticParams,
)

# --- fractal_jdna_guards ---
# Guard and boundary tests for ``jaxfne/experimental_hpc/fractal_jdna.py``.


def _base_genome(**kw) -> FractalGenome:
    defaults = dict(
        name="guard_test",
        seed=1,
        b=2,
        d=1,
        rho=0.5,
        module=(
            CellType("E", "E", 40, True, i_ext_pA=200.0, i_jitter=0.1),
            CellType("PV", "PV", 20, False, i_ext_pA=100.0, i_jitter=0.1),
        ),
        conns=(
            Conn("E", "E", 8, 0.05, plastic=True),
            Conn("E", "PV", 8, 0.08),
        ),
    )
    defaults.update(kw)
    return FractalGenome(**defaults)


# ---------------------------------------------------------------- H2: CellType drive/current
@pytest.mark.parametrize(
    "field,val",
    [
        ("ext_rate_hz", -1.0),
        ("ext_rate_hz", float("nan")),
        ("ext_rate_hz", float("inf")),
        ("ext_rate_hz", float("-inf")),
        ("ext_rate_hz", True),
        ("ext_weight_nS", -0.01),
        ("ext_weight_nS", float("nan")),
        ("ext_weight_nS", float("inf")),
        ("ext_weight_nS", True),
        ("i_ext_pA", float("nan")),
        ("i_ext_pA", float("inf")),
        ("i_ext_pA", float("-inf")),
        ("i_ext_pA", True),
        ("i_jitter", -0.1),
        ("i_jitter", float("nan")),
        ("i_jitter", float("inf")),
        ("i_jitter", False),
    ],
)
def test_celltype_rejects_invalid_drive_and_current(field, val):
    g = _base_genome()
    bad_cell = dataclasses.replace(g.module[0], **{field: val})
    with pytest.raises(ValueError, match=field):
        fj.compile_genome(dataclasses.replace(g, module=(bad_cell, g.module[1])))


def test_celltype_allows_negative_current_and_zero_drive():
    g = _base_genome()
    ok_cell = dataclasses.replace(
        g.module[0], i_ext_pA=-50.0, i_jitter=0.0, ext_rate_hz=0.0, ext_weight_nS=0.0
    )
    net = fj.compile_genome(dataclasses.replace(g, module=(ok_cell, g.module[1])))
    assert net.n_synapses > 0


# ---------------------------------------------------------------- M7: genome numerical guards
@pytest.mark.parametrize(
    "field,val,match",
    [
        ("dt_ms", 0.0, "dt_ms"),
        ("dt_ms", -0.1, "dt_ms"),
        ("dt_ms", float("nan"), "dt_ms"),
        ("dt_ms", float("inf"), "dt_ms"),
        ("dt_ms", True, "dt_ms"),
        ("tau_trace_ms", 0.0, "tau_trace_ms"),
        ("tau_trace_ms", -5.0, "tau_trace_ms"),
        ("tau_trace_ms", float("nan"), "tau_trace_ms"),
        ("tau_trace_ms", float("inf"), "tau_trace_ms"),
        ("tau_trace_ms", False, "tau_trace_ms"),
        ("receptor_tau_ms", (5.0,), "receptor_tau_ms"),
        ("receptor_tau_ms", (5.0, 5.0, 5.0), "receptor_tau_ms"),
        ("receptor_tau_ms", (0.0, 5.0), "receptor_tau_ms"),
        ("receptor_tau_ms", (5.0, -1.0), "receptor_tau_ms"),
        ("receptor_tau_ms", (float("nan"), 5.0), "receptor_tau_ms"),
        ("receptor_tau_ms", (5.0, float("inf")), "receptor_tau_ms"),
        ("receptor_tau_ms", (True, 5.0), "receptor_tau_ms"),
        ("receptor_reversal_mV", (0.0,), "receptor_reversal_mV"),
        ("receptor_reversal_mV", (0.0, -80.0, 10.0), "receptor_reversal_mV"),
        ("receptor_reversal_mV", (float("nan"), -80.0), "receptor_reversal_mV"),
        ("receptor_reversal_mV", (0.0, float("inf")), "receptor_reversal_mV"),
        ("receptor_reversal_mV", (False, -80.0), "receptor_reversal_mV"),
        ("a_plus", -0.001, "a_plus"),
        ("a_plus", float("nan"), "a_plus"),
        ("a_plus", float("inf"), "a_plus"),
        ("a_plus", True, "a_plus"),
        ("a_minus", -0.001, "a_minus"),
        ("a_minus", float("nan"), "a_minus"),
        ("a_minus", float("inf"), "a_minus"),
        ("a_minus", False, "a_minus"),
        ("rho", 0.0, "rho"),
        ("rho", -0.5, "rho"),
        ("rho", 1.5, "rho"),
        ("rho", float("nan"), "rho"),
        ("rho", float("inf"), "rho"),
        ("rho", True, "rho"),
        ("w_jitter", -0.1, "w_jitter"),
        ("w_jitter", 1.0, "w_jitter"),
        ("w_jitter", float("nan"), "w_jitter"),
        ("w_jitter", True, "w_jitter"),
        ("instar_rate", True, "instar"),
        ("instar_gate", False, "instar"),
        ("instar_source", False, "instar"),
        ("instar_slow", True, "instar"),
    ],
)
def test_genome_rejects_invalid_float_and_tuple_fields(field, val, match):
    with pytest.raises(ValueError, match=match):
        fj.compile_genome(_base_genome(**{field: val}))


@pytest.mark.parametrize(
    "field,val",
    [
        ("k0", -1.0),
        ("k0", float("nan")),
        ("k0", float("inf")),
        ("k0", True),
        ("rho", -0.1),
        ("rho", float("nan")),
        ("rho", float("inf")),
        ("rho", True),
        ("weight_nS", -0.05),
        ("weight_nS", float("nan")),
        ("weight_nS", float("inf")),
        ("weight_nS", True),
        ("w_max_nS", 0.0),
        ("w_max_nS", -0.1),
        ("w_max_nS", float("nan")),
        ("w_max_nS", float("inf")),
        ("w_max_nS", True),
    ],
)
def test_conn_rejects_invalid_float_fields(field, val):
    g = _base_genome()
    bad_conn = dataclasses.replace(g.conns[0], **{field: val})
    with pytest.raises(ValueError, match=field):
        fj.compile_genome(dataclasses.replace(g, conns=(bad_conn, g.conns[1])))


def test_conn_rho_above_one_remains_allowed():
    g = _base_genome(
        b=2,
        d=2,
        conns=(Conn("E", "E", 4, 0.05, rho=2.0, first_level=1),),
    )
    net = fj.compile_genome(g)
    assert [r.level for r in net.rules] == [1, 2]
    assert [r.k_in for r in net.rules] == [8, 16]


# ---------------------------------------------------------------- M7: uint32 weight overflow bounds
def test_compile_genome_refuses_weight_uint32_overflow():
    g = _base_genome()
    # Non-plastic: lo + span overflows uint32
    static_big = dataclasses.replace(g.conns[1], weight_nS=1e5)
    with pytest.raises(ValueError, match="uint32"):
        fj.compile_genome(dataclasses.replace(g, conns=(static_big,)))
    # Plastic: 255 * byte_scale overflows uint32
    plastic_wmax_big = dataclasses.replace(g.conns[0], weight_nS=0.05, w_max_nS=1e5)
    with pytest.raises(ValueError, match="uint32"):
        fj.compile_genome(dataclasses.replace(g, conns=(plastic_wmax_big,)))
    # Plastic: lo + span < 2**32 and 255 * byte_scale < 2**32, yet lo + span + byte_scale // 2 >= 2**32
    edge_conn = dataclasses.replace(g.conns[0], weight_nS=43650.0, w_max_nS=65000.0)
    wu = int(round(43650.0 * 2**16))
    lo = int(round(wu * 0.5))
    span = int(round(wu))
    bscale = int(round(65000.0 * 2**16 / 255.0))
    assert lo + span < 2**32 and 255 * bscale < 2**32 and lo + span + bscale // 2 >= 2**32
    with pytest.raises(ValueError, match="uint32"):
        fj.compile_genome(dataclasses.replace(g, conns=(edge_conn,)))
    # Huge frac_bits raises ValueError rather than OverflowError
    with pytest.raises(ValueError):
        fj.compile_genome(_base_genome(frac_bits=1100))


# ---------------------------------------------------------------- M7: SimConfig validation
@pytest.mark.parametrize(
    "kw,match",
    [
        ({"block": 0}, "block"),
        ({"block": -4}, "block"),
        ({"block": True}, "block"),
        ({"block": 8.0}, "block"),
        ({"max_spikes": -1}, "max_spikes"),
        ({"max_spikes": False}, "max_spikes"),
        ({"max_spikes": 16.0}, "max_spikes"),
        ({"dtype": "int32"}, "dtype"),
        ({"dtype": "float16"}, "dtype"),
        ({"dtype": "bfloat16"}, "dtype"),
        ({"dtype": "complex64"}, "dtype"),
        ({"dtype": "bool"}, "dtype"),
        ({"dtype": "not_a_dtype"}, "dtype"),
    ],
)
def test_simconfig_rejects_invalid_values(kw, match):
    with pytest.raises(ValueError, match=match):
        FractalSim(_base_genome(), SimConfig(**kw))


def test_simconfig_allows_max_spikes_zero():
    g = _base_genome(
        module=(
            CellType("E", "E", 40, True, i_ext_pA=800.0),
            CellType("PV", "PV", 20, False, i_ext_pA=100.0),
        ),
        conns=(Conn("E", "E", 8, 0.05),),
    )
    sim = FractalSim(g, SimConfig(max_spikes=0, block=8))
    _, out = sim.run(sim.init(), 400)
    assert int(np.asarray(out["n_spikes"]).sum()) > 0
    assert int(np.asarray(out["overflow_spikes"]).sum()) == int(np.asarray(out["n_spikes"]).sum())
    assert int(np.asarray(out["events"]).sum()) == 0


@pytest.mark.parametrize("plasticity", ["byte", "float"])
def test_simconfig_allows_max_spikes_zero_plastic(plasticity):
    g = _base_genome(
        module=(
            CellType("E", "E", 40, True, i_ext_pA=800.0),
            CellType("PV", "PV", 20, False, i_ext_pA=100.0),
        ),
        conns=(Conn("E", "E", 8, 0.05, plastic=True),),
    )
    sim = FractalSim(g, SimConfig(max_spikes=0, block=8, plasticity=plasticity))
    st0 = sim.init()
    before = {k: np.array(v) for k, v in st0["W"].items()}
    st1, out = sim.run(st0, 400)
    assert int(np.asarray(out["n_spikes"]).sum()) > 0
    assert int(np.asarray(out["overflow_spikes"]).sum()) == int(np.asarray(out["n_spikes"]).sum())
    assert int(np.asarray(out["events"]).sum()) == 0
    assert all(np.array_equal(before[k], np.asarray(st1["W"][k])) for k in before)


def test_huge_int_rejected_without_overflow_error():
    huge = 10**400
    g = _base_genome()
    for field in ("dt_ms", "tau_trace_ms", "a_plus", "a_minus", "rho", "w_jitter",
                  "instar_rate", "instar_gate", "instar_source", "instar_slow"):
        with pytest.raises(ValueError):
            fj.compile_genome(_base_genome(**{field: huge}))
    for field in ("i_ext_pA", "i_jitter", "ext_rate_hz", "ext_weight_nS"):
        bad_cell = dataclasses.replace(g.module[0], **{field: huge})
        with pytest.raises(ValueError, match=field):
            fj.compile_genome(dataclasses.replace(g, module=(bad_cell, g.module[1])))
    for field in ("k0", "weight_nS", "rho", "w_max_nS"):
        bad_conn = dataclasses.replace(g.conns[0], **{field: huge})
        with pytest.raises(ValueError, match=field):
            fj.compile_genome(dataclasses.replace(g, conns=(bad_conn,)))
    with pytest.raises(ValueError, match="receptor_tau_ms"):
        fj.compile_genome(_base_genome(receptor_tau_ms=(huge, 5.0)))
    with pytest.raises(ValueError, match="receptor_reversal_mV"):
        fj.compile_genome(_base_genome(receptor_reversal_mV=(0.0, -huge)))


def test_huge_weight_jitter_and_empty_conns_frac_bits_overflow():
    g = _base_genome(frac_bits=0, w_jitter=0.9)
    huge_static = dataclasses.replace(g.conns[1], weight_nS=1e308)
    with pytest.raises(ValueError, match="uint32"):
        fj.compile_genome(dataclasses.replace(g, conns=(huge_static,)))
    with pytest.raises(ValueError, match="frac_bits"):
        fj.compile_genome(_base_genome(conns=(), frac_bits=1100))
    with pytest.raises(ValueError, match="frac_bits"):
        FractalSim(_base_genome(conns=(), frac_bits=1100))


# ---------------------------------------------------------------- M8: initial_weights guard
def test_initial_weights_refuses_non_plastic_rule():
    sim = FractalSim(_base_genome(), SimConfig(plasticity="byte"))
    static_rule = next(r for r in sim.net.rules if not r.plastic)
    with pytest.raises(ValueError, match="plastic"):
        sim.initial_weights(static_rule.rid)
    plastic_rule = next(r for r in sim.net.rules if r.plastic)
    w = sim.initial_weights(plastic_rule.rid)
    assert w.dtype == np.uint8 and w.shape == (plastic_rule.total,)


@pytest.mark.x64
def test_initial_weights_float64_preserved_in_init():
    import jax.numpy as jnp

    sim = FractalSim(_base_genome(), SimConfig(plasticity="float", dtype="float64"))
    st = sim.init()
    plastic_rule = next(r for r in sim.net.rules if r.plastic)
    assert st["W"][plastic_rule.rid].dtype == jnp.float64


# ---------------------------------------------------------------- LOW: int fields & n_regions
@pytest.mark.parametrize(
    "field,val",
    [
        ("seed", True),
        ("seed", 1.0),
        ("seed", 1.5),
        ("b", True),
        ("b", 2.0),
        ("d", False),
        ("d", 1.0),
        ("delay_base_steps", True),
        ("delay_base_steps", 5.0),
        ("delay_per_level_steps", False),
        ("delay_per_level_steps", 5.0),
        ("frac_bits", True),
        ("frac_bits", 16.0),
        ("frac_bits", -1),
        ("rounds", True),
        ("rounds", 8.0),
        ("region_levels", False),
        ("region_levels", 0.0),
    ],
)
def test_genome_rejects_bool_and_float_for_integer_fields(field, val):
    with pytest.raises(ValueError, match=field):
        fj.compile_genome(_base_genome(**{field: val}))


@pytest.mark.parametrize("bad_count", [True, False, 20.0, 20.5])
def test_celltype_rejects_bool_and_float_count(bad_count):
    g = _base_genome()
    bad_cell = dataclasses.replace(g.module[0], count=bad_count)
    with pytest.raises(ValueError, match="count"):
        fj.compile_genome(dataclasses.replace(g, module=(bad_cell, g.module[1])))


@pytest.mark.parametrize("bad_fl", [True, False, 0.0, 1.5])
def test_conn_rejects_bool_and_float_first_level(bad_fl):
    g = _base_genome()
    bad_conn = dataclasses.replace(g.conns[0], first_level=bad_fl)
    with pytest.raises(ValueError, match="first_level"):
        fj.compile_genome(dataclasses.replace(g, conns=(bad_conn,)))


@pytest.mark.parametrize("kw", [{"region_levels": -1}, {"region_levels": True}, {"region_levels": 1.0}, {"b": True}, {"b": 2.0}])
def test_n_regions_guards_invalid_values(kw):
    g = _base_genome(**kw)
    with pytest.raises(ValueError, match="region"):
        _ = g.n_regions


def test_n_regions_positive_control():
    assert _base_genome(b=3, d=2, region_levels=2).n_regions == 9


# --- jdna_genome_guards ---
# Guard tests for JDNA PseudoGenome validation, development, compression, and reporting.


def _simple_genome(**overrides) -> PseudoGenome:
    layer = LayerGenome(
        name="L1",
        n_neurons=20,
        depth_band=(0.0, 1.0),
        cell_type_fractions={"E": 0.8, "PV": 0.2},
    )
    area = AreaGenome(name="A", layers=(layer,))
    defaults = {"name": "g", "areas": (area,), "mechanism_tau_ms": {"AMPA": 2.0}}
    defaults.update(overrides)
    return PseudoGenome(**defaults)


def _simple_tensor(
    *,
    emitter: str | None = None,
    emitter_params: dict | None = None,
    geom_value_tag: str = "relative",
    pose_value_tag: str = "relative",
    inter_connections: tuple[InterConnection, ...] = (),
    area_connections: tuple[AreaConnection, ...] = (),
    neuron_types: list[NeuronType] | None = None,
) -> NeuronalTensor:
    nts = neuron_types if neuron_types is not None else [
        NeuronType.make("E", fraction=0.8, emitter=emitter, emitter_params=emitter_params),
        NeuronType.make("PV", fraction=0.2, emitter=emitter),
    ]
    layer = Layer(
        name="L1",
        neuron_types=nts,
        geometry=Geometry3D(
            distribution="uniform_random",
            x_range=(0.0, 1.0),
            y_range=(0.0, 1.0),
            z_range=(0.0, 1.0),
            value_tag=geom_value_tag,
        ),
        n_neurons=20,
    )
    area = Area(
        name="A",
        layers=[layer],
        inter_connections=list(inter_connections),
        pose=Pose3D(plane="xy", rotation_deg=0.0, translation=(0.0, 0.0, 0.0), value_tag=pose_value_tag),
    )
    return NeuronalTensor(areas=[area], area_connections=list(area_connections), name="src")


# ---------------------------------------------------------------------------
# H1: conflicting static parameters in compress_to_jdna
# ---------------------------------------------------------------------------
def test_h1_compress_rejects_conflicting_dt_ms():
    c1 = InterConnection("L1", "E", "L1", "PV", "AMPA", static=StaticParams(dT_ms=2.0))
    c2 = InterConnection("L1", "E", "L1", "E", "AMPA", static=StaticParams(dT_ms=5.0))
    t = _simple_tensor(inter_connections=(c1, c2))
    with pytest.raises(ValueError, match="dT_ms.*AMPA"):
        compress_to_jdna(t)


def test_h1_compress_rejects_conflicting_reversal_potentials():
    c1 = InterConnection(
        "L1", "E", "L1", "PV", "AMPA",
        static=StaticParams(dT_ms=2.0, reversal_potentials_mV={"AMPA": 0.0}),
    )
    c2 = InterConnection(
        "L1", "E", "L1", "E", "AMPA",
        static=StaticParams(dT_ms=2.0, reversal_potentials_mV={"AMPA": -10.0}),
    )
    t = _simple_tensor(inter_connections=(c1, c2))
    with pytest.raises(ValueError, match="reversal_potentials_mV.*AMPA"):
        compress_to_jdna(t)


def test_h1_compress_accepts_matching_static_within_tol():
    c1 = InterConnection(
        "L1", "E", "L1", "PV", "AMPA",
        static=StaticParams(dT_ms=2.0, reversal_potentials_mV={"AMPA": 0.0}),
    )
    c2 = InterConnection(
        "L1", "E", "L1", "E", "AMPA",
        static=StaticParams(dT_ms=2.0 + 5e-13, reversal_potentials_mV={"AMPA": 5e-13}),
    )
    g = compress_to_jdna(_simple_tensor(inter_connections=(c1, c2)))
    assert math.isclose(g.mechanism_tau_ms["AMPA"], 2.0, rel_tol=0.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# H2: conflicting emitter and emitter_params in compress_to_jdna
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("e1,e2", [
    ("adex", "lif"),
    (None, "adex"),
    ("adex", None),
])
def test_h2_compress_rejects_conflicting_emitter(e1, e2):
    nts = [
        NeuronType.make("E", fraction=0.8, emitter=e1),
        NeuronType.make("PV", fraction=0.2, emitter=e2),
    ]
    with pytest.raises(ValueError, match="emitter"):
        compress_to_jdna(_simple_tensor(neuron_types=nts))


def test_h2_compress_rejects_conflicting_emitter_params():
    l1 = Layer(
        name="L1",
        neuron_types=[NeuronType.make("E", fraction=1.0, emitter="adex", emitter_params={"b_pA": 10.0})],
        geometry=Geometry3D("uniform_random", (0.0, 1.0), (0.0, 1.0), (0.0, 0.5)),
        n_neurons=10,
    )
    l2 = Layer(
        name="L2",
        neuron_types=[NeuronType.make("E", fraction=1.0, emitter="adex", emitter_params={"b_pA": 25.0})],
        geometry=Geometry3D("uniform_random", (0.0, 1.0), (0.0, 1.0), (0.5, 1.0)),
        n_neurons=10,
    )
    t = NeuronalTensor(areas=[Area(name="A", layers=[l1, l2])], name="src")
    with pytest.raises(ValueError, match="emitter_params"):
        compress_to_jdna(t)


def test_h2_compress_rejects_partial_emitter_params():
    l1 = Layer(
        name="L1",
        neuron_types=[NeuronType.make("E", fraction=1.0, emitter="adex", emitter_params={"b_pA": 10.0})],
        geometry=Geometry3D("uniform_random", (0.0, 1.0), (0.0, 1.0), (0.0, 0.5)),
        n_neurons=10,
    )
    l2 = Layer(
        name="L2",
        neuron_types=[NeuronType.make("E", fraction=1.0, emitter="adex", emitter_params=None)],
        geometry=Geometry3D("uniform_random", (0.0, 1.0), (0.0, 1.0), (0.5, 1.0)),
        n_neurons=10,
    )
    t = NeuronalTensor(areas=[Area(name="A", layers=[l1, l2])], name="src")
    with pytest.raises(ValueError, match="emitter_params"):
        compress_to_jdna(t)


# ---------------------------------------------------------------------------
# H3: parallel rules, rule count mismatch, None vs non-None in report
# ---------------------------------------------------------------------------
def test_h3_report_compares_parallel_rules_without_overwriting():
    c1 = InterConnection("L1", "E", "L1", "PV", "AMPA", static=StaticParams(dT_ms=2.0), plastic=PlasticParams(w_mech=1.0))
    c2 = InterConnection("L1", "E", "L1", "PV", "AMPA", static=StaticParams(dT_ms=2.0), plastic=PlasticParams(w_mech=5.0))
    src = _simple_tensor(inter_connections=(c1, c2))
    g_match = compress_to_jdna(src)
    rep_ok = jdna_compression_report(src, g_match, dev_seed=0)
    assert rep_ok["rules_match"] is True
    assert rep_ok["rule_count_mismatches"] == 0
    assert rep_ok["max_weight_err"] == 0.0

    # Alter first parallel rule (which would be overwritten by a single-value dict).
    area_g = g_match.areas[0]
    r0, r1 = area_g.inter_connections
    bad_g = dataclasses.replace(
        g_match,
        areas=(dataclasses.replace(area_g, inter_connections=(dataclasses.replace(r0, w_mech=9.0), r1)),),
    )
    # Sorted parallel comparison pairs (1, 5) with (5, 9) -> max err 4.0
    # (a single-value dict overwriting r0 with r1 would report 0.0).
    rep_bad = jdna_compression_report(src, bad_g, dev_seed=0)
    assert rep_bad["max_weight_err"] == pytest.approx(4.0)


def test_h3_report_flags_rule_count_mismatch():
    c1 = InterConnection("L1", "E", "L1", "PV", "AMPA", static=StaticParams(dT_ms=2.0), plastic=PlasticParams(w_mech=1.0))
    c2 = InterConnection("L1", "E", "L1", "PV", "AMPA", static=StaticParams(dT_ms=2.0), plastic=PlasticParams(w_mech=2.0))
    src = _simple_tensor(inter_connections=(c1, c2))
    g_one = _simple_genome(
        areas=(AreaGenome(name="A", layers=(LayerGenome("L1", 20, (0.0, 1.0), {"E": 0.8, "PV": 0.2}),),
                          inter_connections=(ConnectionRuleGenome("L1", "E", "L1", "PV", "AMPA", w_mech=2.0),)),),
    )
    rep = jdna_compression_report(src, g_one, dev_seed=0)
    assert rep["rules_match"] is False
    assert rep["rule_count_mismatches"] == 1


def test_h3_report_flags_none_vs_declared_probability_and_delay():
    c = InterConnection(
        "L1", "E", "L1", "PV", "AMPA",
        static=StaticParams(dT_ms=2.0),
        probability=None,
        delay_ms=None,
    )
    src = _simple_tensor(inter_connections=(c,))
    g = _simple_genome(
        areas=(AreaGenome(
            name="A",
            layers=(LayerGenome("L1", 20, (0.0, 1.0), {"E": 0.8, "PV": 0.2}),),
            inter_connections=(ConnectionRuleGenome("L1", "E", "L1", "PV", "AMPA", probability=0.5, delay_ms=2.0),),
        ),),
    )
    rep = jdna_compression_report(src, g, dev_seed=0)
    assert math.isinf(rep["max_prob_err"])
    assert math.isinf(rep["max_delay_err"])
    assert rep["rules_match"] is False


# ---------------------------------------------------------------------------
# H4: fraction_jitter_sigma validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_sigma", [float("nan"), float("inf"), float("-inf"), True, False, "0.1", -0.01])
def test_h4_develop_rejects_invalid_fraction_jitter_sigma(bad_sigma):
    g = _simple_genome()
    with pytest.raises(ValueError, match="fraction_jitter_sigma"):
        develop(g, seed=0, development_parameters={"fraction_jitter_sigma": bad_sigma})


# ---------------------------------------------------------------------------
# M9: compress_to_jdna rejects calibrated value_tag explicitly
# ---------------------------------------------------------------------------
def test_m9_compress_rejects_calibrated_geometry_value_tag():
    t = _simple_tensor(geom_value_tag="calibrated")
    with pytest.raises(ValueError, match=r"value_tag.*relative"):
        compress_to_jdna(t)


def test_m9_compress_rejects_calibrated_pose_value_tag():
    t = _simple_tensor(pose_value_tag="calibrated")
    with pytest.raises(ValueError, match=r"value_tag.*relative"):
        compress_to_jdna(t)


# ---------------------------------------------------------------------------
# M10: bool/str rejected in _unit_float, decay, traversal_ms
# ---------------------------------------------------------------------------
def _rule_genome(**rule_overrides) -> PseudoGenome:
    l_a = LayerGenome("L", 10, (0.0, 1.0), {"E": 1.0})
    rule = {
        "kind": "exponential_distance",
        "positions": {"A": 0.0, "B": 1.0},
        "p_max": 0.5,
        "decay": 0.5,
        "traversal_ms": 5.0,
        "source": {"layer": "L", "neuron_type": "E"},
        "targets": [{"layer": "L", "neuron_type": "E"}],
        "mechanism": "AMPA",
    }
    rule.update(rule_overrides)
    return PseudoGenome(
        name="g",
        areas=(AreaGenome("A", (l_a,)), AreaGenome("B", (l_a,))),
        area_connection_rules=(rule,),
        mechanism_tau_ms={"AMPA": 2.0},
    )


@pytest.mark.parametrize("field,bad", [
    ("p_max", True),
    ("p_max", "0.5"),
    ("p_min", True),
    ("p_min", "0.1"),
    ("decay", True),
    ("decay", "0.5"),
    ("traversal_ms", False),
    ("traversal_ms", "5.0"),
    ("positions", {"A": False, "B": 1.0}),
    ("positions", {"A": "0.0", "B": 1.0}),
])
def test_m10_expand_rules_rejects_bool_and_str(field, bad):
    with pytest.raises(ValueError):
        expand_area_connection_rules(_rule_genome(**{field: bad}))


# ---------------------------------------------------------------------------
# M11: strict ints and finite real scalars
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_n", [True, False, 10.0, 10.5, "10"])
def test_m11_n_neurons_rejects_non_strict_int(bad_n):
    raw = {
        "name": "g",
        "areas": [{"name": "A", "layers": [{
            "name": "L1", "n_neurons": bad_n, "depth_band": [0.0, 1.0],
            "cell_type_fractions": {"E": 1.0},
        }]}],
    }
    with pytest.raises(ValueError, match="n_neurons"):
        pseudogenome_from_dict(raw)

    g = PseudoGenome(
        name="g",
        areas=(AreaGenome("A", (LayerGenome("L1", bad_n, (0.0, 1.0), {"E": 1.0}),)),),
    )
    with pytest.raises(ValueError, match="n_neurons"):
        validate_genome(g)


@pytest.mark.parametrize("bad_val", [True, "0.5", float("nan"), float("inf")])
def test_m11_validate_genome_rejects_non_finite_or_bool_str_scalars(bad_val):
    g_depth = PseudoGenome("g", areas=(AreaGenome("A", (LayerGenome("L1", 10, (bad_val, 1.0), {"E": 1.0}),)),))
    with pytest.raises(ValueError, match="depth_band"):
        validate_genome(g_depth)

    g_frac = PseudoGenome("g", areas=(AreaGenome("A", (LayerGenome("L1", 10, (0.0, 1.0), {"E": bad_val}),)),))
    with pytest.raises(ValueError, match="fraction"):
        validate_genome(g_frac)

    g_tol = PseudoGenome("g", areas=(AreaGenome("A", (LayerGenome(
        "L1", 10, (0.0, 1.0), {"E": 1.0}, fraction_tolerance={"E": (bad_val, 1.0)},
    ),)),))
    with pytest.raises(ValueError, match="tolerance"):
        validate_genome(g_tol)

    g_tau = _simple_genome(mechanism_tau_ms={"AMPA": bad_val})
    with pytest.raises(ValueError, match="mechanism_tau_ms"):
        validate_genome(g_tau)

    g_rot = PseudoGenome("g", areas=(AreaGenome(
        "A", (LayerGenome("L1", 10, (0.0, 1.0), {"E": 1.0}),),
        pose={"rotation_deg": bad_val},
    ),))
    with pytest.raises(ValueError, match="rotation_deg"):
        validate_genome(g_rot)

    g_tr = PseudoGenome("g", areas=(AreaGenome(
        "A", (LayerGenome("L1", 10, (0.0, 1.0), {"E": 1.0}),),
        pose={"translation": (bad_val, 0.0, 0.0)},
    ),))
    with pytest.raises(ValueError, match="translation"):
        validate_genome(g_tr)


@pytest.mark.parametrize("bad_rs", [0.0, -1.0, float("nan"), float("inf"), True, "1.0"])
def test_m11_relative_sizes_must_be_finite_and_positive(bad_rs):
    g = PseudoGenome("g", areas=(AreaGenome("A", (LayerGenome(
        "L1", 10, (0.0, 1.0), {"E": 1.0}, relative_sizes={"E": bad_rs},
    ),)),))
    with pytest.raises(ValueError, match="relative_sizes"):
        validate_genome(g)


@pytest.mark.parametrize("bad_tr", ["000", {"x": 0}, 123, (0.0, 1.0)])
def test_m11_pose_translation_must_be_3_element_list_or_tuple(bad_tr):
    g = PseudoGenome("g", areas=(AreaGenome(
        "A", (LayerGenome("L1", 10, (0.0, 1.0), {"E": 1.0}),),
        pose={"translation": bad_tr},
    ),))
    with pytest.raises(ValueError, match="translation"):
        validate_genome(g)


@pytest.mark.parametrize("bad_tau", [True, False, "2.0"])
def test_m11_from_dict_mechanism_tau_rejects_bool_str(bad_tau):
    raw = {
        "name": "g",
        "areas": [{"name": "A", "layers": [{
            "name": "L1", "n_neurons": 10, "depth_band": [0.0, 1.0],
            "cell_type_fractions": {"E": 1.0},
        }]}],
        "mechanism_tau_ms": {"AMPA": bad_tau},
    }
    with pytest.raises(ValueError, match="mechanism_tau_ms"):
        pseudogenome_from_dict(raw)


# ---------------------------------------------------------------------------
# M12: validate_genome validates probability, delay_ms, in_degree, sampling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [
    {"probability": 0.0},
    {"probability": 1.5},
    {"probability": True},
    {"delay_ms": -1.0},
    {"delay_ms": True},
    {"sampling": "bogus"},
    {"in_degree": 0},
    {"in_degree": True},
    {"probability": 0.5, "in_degree": 3},
    {"sampling": "fixed_indegree"},
    {"sampling": "bernoulli", "in_degree": 3},
])
def test_m12_validate_genome_checks_area_connection_rule_fields(extra):
    layer = LayerGenome("L1", 20, (0.0, 1.0), {"E": 1.0})
    entry = {
        "source_area": "A", "source_layer": "L1", "source_neuron_type": "E",
        "target_area": "A", "target_layer": "L1", "target_neuron_type": "E",
        "mechanism": "AMPA",
        **extra,
    }
    g = PseudoGenome("g", areas=(AreaGenome("A", (layer,)),), area_connections=(entry,))
    with pytest.raises(ValueError):
        validate_genome(g)


@pytest.mark.parametrize("extra", [
    {"probability": 0.0},
    {"probability": 1.5},
    {"delay_ms": -1.0},
    {"sampling": "bogus"},
    {"in_degree": 0},
    {"probability": 0.5, "in_degree": 3},
    {"sampling": "fixed_indegree"},
    {"sampling": "bernoulli", "in_degree": 3},
])
def test_m12_validate_genome_checks_inter_connection_rule_fields(extra):
    layer = LayerGenome("L1", 20, (0.0, 1.0), {"E": 1.0})
    rule = ConnectionRuleGenome("L1", "E", "L1", "E", "AMPA", **extra)
    g = PseudoGenome("g", areas=(AreaGenome("A", (layer,), inter_connections=(rule,)),))
    with pytest.raises(ValueError):
        validate_genome(g)


# ---------------------------------------------------------------------------
# M13: _allocate_counts renormalizes base for large n
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("frac", [0.3333331, 0.3333336])
def test_m13_allocate_counts_large_n_exact_sum(frac):
    import jax

    layer = LayerGenome(
        name="L1",
        n_neurons=10_000_000,
        depth_band=(0.0, 1.0),
        cell_type_fractions={"A": frac, "B": frac, "C": frac},
    )
    counts = _allocate_counts(layer, 0.0, jax.random.PRNGKey(0))
    assert sum(counts.values()) == 10_000_000


# ---------------------------------------------------------------------------
# M14: compress_to_jdna rejects duplicate nt.name and bad fractions
# ---------------------------------------------------------------------------
def test_m14_compress_rejects_duplicate_neuron_type_name():
    nts = [NeuronType.make("E", fraction=0.5), NeuronType.make("E", fraction=0.5)]
    with pytest.raises(ValueError, match="duplicate neuron type"):
        compress_to_jdna(_simple_tensor(neuron_types=nts))


def test_m14_compress_rejects_mixed_none_fractions():
    nts = [NeuronType.make("E", fraction=0.8), NeuronType.make("PV", fraction=None)]
    with pytest.raises(ValueError, match="mixes None"):
        compress_to_jdna(_simple_tensor(neuron_types=nts))


@pytest.mark.parametrize("bad_frac", [-0.2, float("nan"), float("inf"), True])
def test_m14_compress_rejects_negative_or_nonfinite_fractions(bad_frac):
    nt_e = NeuronType.make("E", fraction=0.5)
    object.__setattr__(nt_e, "fraction", bad_frac)
    nt_pv = NeuronType.make("PV", fraction=0.5)
    with pytest.raises(ValueError, match="fraction"):
        compress_to_jdna(_simple_tensor(neuron_types=[nt_e, nt_pv]))


# ---------------------------------------------------------------------------
# M15: jdna_compression_report empty and mismatched layers
# ---------------------------------------------------------------------------
def test_m15_report_handles_empty_and_mismatched_layers(monkeypatch):
    from jaxfne.jdna import genome as gn

    empty_t = NeuronalTensor(areas=[], area_connections=[], name="empty")
    g = _simple_genome()
    rep_mismatch = jdna_compression_report(empty_t, g, dev_seed=0)
    assert rep_mismatch["layers_match"] is False
    assert rep_mismatch["max_layer_count_err"] == 20

    monkeypatch.setattr(gn, "develop", lambda *_a, **_kw: empty_t)
    rep_empty = jdna_compression_report(empty_t, PseudoGenome(name="empty", areas=()), dev_seed=0)
    assert rep_empty["layers_match"] is True
    assert rep_empty["max_layer_count_err"] == 0


# ---------------------------------------------------------------------------
# LOW guards
# ---------------------------------------------------------------------------
def test_low_canonical_handles_numpy_scalars_and_rejects_key_collisions():
    out = _canonical({"i": np.int64(3), "f": np.float32(1.5), "b": np.bool_(True)})
    assert type(out["i"]) is int and out["i"] == 3
    assert type(out["f"]) is float and out["f"] == 1.5
    assert type(out["b"]) is bool and out["b"] is True

    with pytest.raises(ValueError, match="colliding"):
        _canonical({1: "a", "1": "b"})


def test_low_genome_rules_hash_rejects_nan():
    g = _simple_genome(development_parameters={"x": float("nan")})
    with pytest.raises(ValueError):
        genome_rules_hash(g)


@pytest.mark.parametrize("overrides", [
    {"positions": ["A", "B"]},
    {"positions": {1: 0.0, "1": 1.0}},
    {"source": "not-a-mapping"},
    {"source": {"layer": "L"}},
    {"targets": []},
    {"targets": "LE"},
    {"targets": [{"layer": "L"}]},
])
def test_low_expand_rules_validates_container_shapes(overrides):
    with pytest.raises(ValueError):
        expand_area_connection_rules(_rule_genome(**overrides))


@pytest.mark.parametrize("bad_seed", [True, False, 1.5, "0"])
def test_low_develop_rejects_non_strict_int_seed(bad_seed):
    with pytest.raises(ValueError, match="seed"):
        develop(_simple_genome(), seed=bad_seed)


def test_compress_to_jdna_preserves_integer_in_degree_for_fixed_indegree():
    c = InterConnection(
        "L1", "E", "L1", "PV", "AMPA",
        static=StaticParams(dT_ms=2.0),
        sampling="fixed_indegree",
        in_degree=4,
    )
    ac = AreaConnection(
        "A", "L1", "E", "A", "L1", "PV",
        mechanism="AMPA",
        static=StaticParams(dT_ms=2.0),
        sampling="fixed_indegree",
        in_degree=5,
    )
    src = _simple_tensor(inter_connections=(c,), area_connections=(ac,))
    g = compress_to_jdna(src)
    assert type(g.areas[0].inter_connections[0].in_degree) is int
    assert g.areas[0].inter_connections[0].in_degree == 4
    assert type(g.area_connections[0]["in_degree"]) is int
    assert g.area_connections[0]["in_degree"] == 5
    rep = jdna_compression_report(src, g, dev_seed=0)
    assert rep["rules_match"] is True


def test_report_canonicalizes_numpy_scalars():
    src = _simple_tensor()
    g = _simple_genome(development_parameters={"fraction_jitter_sigma": np.float32(0.0)})
    rep = jdna_compression_report(src, g, dev_seed=0)
    assert rep["genome_bytes"] > 0


# ---------------------------------------------------------------------------
# Pinned behaviors preserved
# ---------------------------------------------------------------------------
def test_pinned_behaviors_preserved():
    # validate_genome does not require mechanism_tau_ms
    g = _simple_genome(mechanism_tau_ms={})
    validate_genome(g)

    # area_connections omitting mechanism defaults to monotonic_cable_synapse
    g_conn = _simple_genome(
        area_connections=({
            "source_area": "A", "source_layer": "L1", "source_neuron_type": "E",
            "target_area": "A", "target_layer": "L1", "target_neuron_type": "PV",
        },),
        mechanism_tau_ms={"monotonic_cable_synapse": 1.0},
    )
    t = develop(g_conn, seed=0)
    assert t.area_connections[0].mechanism == "monotonic_cable_synapse"

    # _check_realized_constraints requires >= 1 cell when frac > 0.0
    from types import SimpleNamespace as NS

    decl = NS(areas=[NS(name="A", layers=[NS(
        name="L1", n_neurons=10,
        cell_type_fractions={"E": 0.99, "PV": 0.01},
        fraction_tolerance={"E": (0.9, 1.0), "PV": (0.0, 0.1)},
    )])])
    realized = NS(areas=[NS(name="A", layers=[NS(
        name="L1", n_neurons=10,
        neuron_types=[NS(name="E", fraction=1.0), NS(name="PV", fraction=0.0)],
    )])])
    with pytest.raises(ValueError, match="PV"):
        _check_realized_constraints(decl, realized)

    # genome_rules_hash omits empty/None optional keys (matches pinned canonical prefix)
    assert genome_rules_hash(g) == genome_rules_hash(
        PseudoGenome(name=g.name, areas=g.areas, mechanism_tau_ms={}, emitter=None, emitter_params={})
    )


# ---------------------------------------------------------------------------
# Scalar-guard matrix and genome.py contract regressions
# ---------------------------------------------------------------------------
def _odd_scalar_matrix():
    import jax.numpy as jnp

    return [
        True,
        False,
        np.bool_(True),
        np.array(True),
        jnp.bool_(True),
        10**400,
        1 + 2j,
        b"12",
        bytearray(b"12"),
        np.str_("0.5"),
        np.bytes_(b"0.5"),
        np.array("0.5"),
        np.array(0.5, dtype=object),
        np.object_(True),
        np.object_("0.5"),
    ]


@pytest.mark.parametrize("bad", _odd_scalar_matrix())
def test_probability_rejects_odd_scalars_with_value_error(bad):
    layer = LayerGenome("L1", 20, (0.0, 1.0), {"E": 1.0})
    entry = {
        "source_area": "A", "source_layer": "L1", "source_neuron_type": "E",
        "target_area": "A", "target_layer": "L1", "target_neuron_type": "E",
        "mechanism": "AMPA",
        "probability": bad,
    }
    g = PseudoGenome(
        "g",
        areas=(AreaGenome("A", (layer,)),),
        area_connections=(entry,),
        mechanism_tau_ms={"AMPA": 2.0},
    )
    with pytest.raises(ValueError):
        validate_genome(g)


@pytest.mark.parametrize("bad", _odd_scalar_matrix())
def test_positive_gain_rejects_odd_scalars_with_value_error(bad):
    from jaxfne.jdna.genome import _positive_gain

    with pytest.raises(ValueError, match="w_mech must be finite and > 0"):
        _positive_gain("rule", bad)


def test_positive_gain_accepts_numpy_real_scalars():
    from jaxfne.jdna.genome import _positive_gain

    assert _positive_gain("rule", np.float32(2.5)) == 2.5
    assert type(_positive_gain("rule", np.float32(2.5))) is float
    assert _positive_gain("rule", np.int64(3)) == 3.0
    assert type(_positive_gain("rule", np.int64(3))) is float


@pytest.mark.parametrize("bad_range", [
    [1.0, True],
    [True, 1.0],
    [1.0, 0.0],
    (0.0,),
    (0.0, 0.5, 1.0),
    "01",
    b"01",
    bytearray(b"01"),
    (0.0, 10**400),
    (0.0, 1 + 2j),
    (b"0", 1.0),
    (bytearray(b"0"), 1.0),
    (np.array(True), 1.0),
    (np.str_("0.0"), 1.0),
    (np.bytes_(b"0.0"), 1.0),
    (np.array("0.0"), 1.0),
    (np.array(0.5, dtype=object), 1.0),
    (np.object_(True), 1.0),
])
@pytest.mark.parametrize("key", ["x_range", "y_range"])
def test_geometry_xy_range_validated_in_validate_and_develop(key, bad_range):
    layer = LayerGenome(
        name="L1",
        n_neurons=10,
        depth_band=(0.0, 1.0),
        cell_type_fractions={"E": 1.0},
        geometry={"distribution": "uniform_random", key: bad_range, "value_tag": "relative"},
    )
    g = PseudoGenome("g", areas=(AreaGenome("A", (layer,)),))
    with pytest.raises(ValueError, match=key):
        validate_genome(g)
    with pytest.raises(ValueError, match=key):
        develop(g, seed=0)


def test_geometry_xy_range_allows_collapsed_axis():
    layer = LayerGenome(
        name="L1",
        n_neurons=10,
        depth_band=(0.0, 1.0),
        cell_type_fractions={"E": 1.0},
        geometry={"distribution": "uniform_random", "x_range": (0.5, 0.5), "y_range": (0.0, 1.0), "value_tag": "relative"},
    )
    g = PseudoGenome("g", areas=(AreaGenome("A", (layer,)),))
    validate_genome(g)
    t = develop(g, seed=0)
    assert t.areas[0].layers[0].geometry.x_range == (0.5, 0.5)


@pytest.mark.parametrize("bad", _odd_scalar_matrix())
def test_compress_fraction_tolerance_margin_rejects_odd_scalars(bad):
    t = _simple_tensor()
    with pytest.raises(ValueError, match="fraction_tolerance_margin"):
        compress_to_jdna(t, fraction_tolerance_margin=bad)


def test_bytearray_rejected_as_sequence_in_genome_checks():
    with pytest.raises(ValueError, match="targets"):
        expand_area_connection_rules(_rule_genome(targets=bytearray(b"LE")))

    raw_band = {
        "name": "g",
        "areas": [{"name": "A", "layers": [{
            "name": "L1", "n_neurons": 10, "depth_band": bytearray(b"01"),
            "cell_type_fractions": {"E": 1.0},
        }]}],
    }
    with pytest.raises(ValueError, match="depth_band"):
        pseudogenome_from_dict(raw_band)

    raw_tol = {
        "name": "g",
        "areas": [{"name": "A", "layers": [{
            "name": "L1", "n_neurons": 10, "depth_band": [0.0, 1.0],
            "cell_type_fractions": {"E": 1.0},
            "fraction_tolerance": {"E": bytearray(b"01")},
        }]}],
    }
    with pytest.raises(ValueError, match="tolerance band"):
        pseudogenome_from_dict(raw_tol)

    g_band = PseudoGenome("g", areas=(AreaGenome("A", (
        LayerGenome("L1", 10, bytearray(b"01"), {"E": 1.0}),  # type: ignore[arg-type]
    )),))
    with pytest.raises(ValueError, match="depth_band"):
        validate_genome(g_band)

    g_tol = PseudoGenome("g", areas=(AreaGenome("A", (
        LayerGenome("L1", 10, (0.0, 1.0), {"E": 1.0}, fraction_tolerance={"E": bytearray(b"01")}),  # type: ignore[dict-item]
    )),))
    with pytest.raises(ValueError, match="tolerance band"):
        validate_genome(g_tol)


def test_expand_area_connection_rules_skips_underflowed_zero_probability():
    g = _rule_genome(p_max=0.5, decay=1e-10, p_min=0.0)
    assert expand_area_connection_rules(g) == []
    validate_genome(g)


def test_colliding_str_keys_rejected_in_genome_tables():
    g_tau = _simple_genome(mechanism_tau_ms={1: 2.0, "1": 3.0})
    with pytest.raises(ValueError, match="colliding"):
        genome_rules_hash(g_tau)
    with pytest.raises(ValueError, match="colliding"):
        validate_genome(g_tau)
    with pytest.raises(ValueError, match="colliding"):
        develop(g_tau, seed=0)

    g_rev = _simple_genome(
        mechanism_tau_ms={"1": 2.0},
        mechanism_reversal_mV={1: 0.0, "1": -70.0},
    )
    with pytest.raises(ValueError, match="colliding"):
        genome_rules_hash(g_rev)
    with pytest.raises(ValueError, match="colliding"):
        validate_genome(g_rev)

    g_em = _simple_genome(
        emitter="adex",
        emitter_params={1: {"b_pA": 1.0}, "1": {"b_pA": 2.0}},
    )
    with pytest.raises(ValueError, match="colliding"):
        genome_rules_hash(g_em)
    with pytest.raises(ValueError, match="colliding"):
        validate_genome(g_em)

    base_raw = {
        "name": "g",
        "areas": [{"name": "A", "layers": [{
            "name": "L1", "n_neurons": 10, "depth_band": [0.0, 1.0],
            "cell_type_fractions": {"E": 1.0},
        }]}],
    }
    with pytest.raises(ValueError, match="colliding"):
        pseudogenome_from_dict({**base_raw, "mechanism_tau_ms": {1: 2.0, "1": 3.0}})
    with pytest.raises(ValueError, match="colliding"):
        pseudogenome_from_dict({**base_raw, "mechanism_reversal_mV": {1: 0.0, "1": -70.0}})
    with pytest.raises(ValueError, match="colliding"):
        pseudogenome_from_dict({**base_raw, "emitter": "adex", "emitter_params": {1: {"b_pA": 1.0}, "1": {"b_pA": 2.0}}})


def test_finite_guard_on_hash_serialization_and_optional_fields():
    from jaxfne.jdna.genome import _area_to_dict, _area_to_dict_outer

    g_bad_tau = _simple_genome(mechanism_tau_ms={"AMPA": True})
    with pytest.raises(ValueError, match="mechanism_tau_ms"):
        genome_rules_hash(g_bad_tau)
    with pytest.raises(ValueError, match="mechanism_tau_ms"):
        _area_to_dict_outer(g_bad_tau)

    g_bad_rev = _simple_genome(mechanism_reversal_mV={"AMPA": True})
    with pytest.raises(ValueError, match="mechanism_reversal_mV"):
        genome_rules_hash(g_bad_rev)

    g_bad_wref = _simple_genome(weight_reference_n=True)
    with pytest.raises(ValueError, match="weight_reference_n"):
        genome_rules_hash(g_bad_wref)

    layer = LayerGenome("L1", 10, (0.0, 1.0), {"E": 1.0}, drive={"E": True})
    with pytest.raises(ValueError, match="drive"):
        _area_to_dict(AreaGenome("A", (layer,)))


def test_project_box_simplex_and_allocate_counts_handle_huge_finite_values():
    from jaxfne.jdna.genome import _project_box_simplex

    p1 = _project_box_simplex([1e308, -1e308, 0.5], [0.1, 0.1, 0.1], [0.5, 0.5, 0.5])
    assert math.isclose(sum(p1), 1.0, abs_tol=1e-9)
    assert all(0.1 <= x <= 0.5 for x in p1)
    assert math.isclose(p1[0], 0.5, abs_tol=1e-9)
    assert math.isclose(p1[1], 0.1, abs_tol=1e-9)
    assert math.isclose(p1[2], 0.4, abs_tol=1e-9)

    p2 = _project_box_simplex([1e308, -1e308], [0.0, 0.0], [0.6, 0.6])
    assert math.isclose(sum(p2), 1.0, abs_tol=1e-9)
    assert math.isclose(p2[0], 0.6, abs_tol=1e-9)
    assert math.isclose(p2[1], 0.4, abs_tol=1e-9)

    p3 = _project_box_simplex([1e308, 1e308], [0.0, 0.0], [1.0, 1.0])
    assert math.isclose(sum(p3), 1.0, abs_tol=1e-9)
    assert math.isclose(p3[0], 0.5, abs_tol=1e-9)

    layer = LayerGenome(
        name="L1",
        n_neurons=100,
        depth_band=(0.0, 1.0),
        cell_type_fractions={"E": 0.75, "PV": 0.25},
        fraction_tolerance={"E": (0.7, 0.8), "PV": (0.2, 0.3)},
    )
    g = PseudoGenome("huge-sigma", areas=(AreaGenome("A", (layer,)),))
    t = develop(g, seed=0, development_parameters={"fraction_jitter_sigma": 1e308})
    counts = {nt.name: round(100 * nt.fraction) for nt in t.areas[0].layers[0].neuron_types}
    assert sum(counts.values()) == 100
    assert 70 <= counts["E"] <= 80
    assert 20 <= counts["PV"] <= 30


def test_report_flags_sampling_in_degree_and_dt_mismatches():
    c_src = InterConnection(
        "L1", "E", "L1", "PV", "AMPA",
        static=StaticParams(dT_ms=2.0),
        sampling="fixed_indegree",
        in_degree=4,
    )
    src = _simple_tensor(inter_connections=(c_src,))

    # Mismatched sampling
    g_samp = _simple_genome(
        areas=(AreaGenome(
            "A",
            (LayerGenome("L1", 20, (0.0, 1.0), {"E": 0.8, "PV": 0.2}),),
            inter_connections=(ConnectionRuleGenome("L1", "E", "L1", "PV", "AMPA", sampling="multinomial", in_degree=4),),
        ),),
    )
    rep_samp = jdna_compression_report(src, g_samp, dev_seed=0)
    assert rep_samp["rules_match"] is False
    assert rep_samp["sampling_mismatches"] == 1

    # Mismatched in_degree
    g_deg = _simple_genome(
        areas=(AreaGenome(
            "A",
            (LayerGenome("L1", 20, (0.0, 1.0), {"E": 0.8, "PV": 0.2}),),
            inter_connections=(ConnectionRuleGenome("L1", "E", "L1", "PV", "AMPA", sampling="fixed_indegree", in_degree=6),),
        ),),
    )
    rep_deg = jdna_compression_report(src, g_deg, dev_seed=0)
    assert rep_deg["rules_match"] is False
    assert rep_deg["max_in_degree_err"] == 2.0

    # Mismatched dT_ms
    g_dt = _simple_genome(
        areas=(AreaGenome(
            "A",
            (LayerGenome("L1", 20, (0.0, 1.0), {"E": 0.8, "PV": 0.2}),),
            inter_connections=(ConnectionRuleGenome("L1", "E", "L1", "PV", "AMPA", sampling="fixed_indegree", in_degree=4),),
        ),),
        mechanism_tau_ms={"AMPA": 5.0},
    )
    rep_dt = jdna_compression_report(src, g_dt, dev_seed=0)
    assert rep_dt["rules_match"] is False
    assert rep_dt["max_dt_ms_err"] == 3.0
