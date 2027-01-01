"""Guard and boundary tests for ``jaxfne/experimental_hpc/fractal_jdna.py``."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from jaxfne.experimental_hpc import fractal_jdna as fj
from jaxfne.experimental_hpc.fractal_jdna import CellType, Conn, FractalGenome, FractalSim, SimConfig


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
