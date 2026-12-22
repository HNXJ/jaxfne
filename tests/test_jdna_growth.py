"""Growing a genome leaves the circuit it already declared unchanged.

The oracle is the small genome run alone. An edge weighs ``w_mech / sqrt(N)`` with N
the whole network, so an appended area scales every existing weight by
``sqrt(N0 / N1)`` unless the genome declares ``weight_reference_n``.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

import jaxfne as J
from jaxfne.emitters import resolve_edge_weight
from jaxfne.jdna import (
    develop,
    genome_rules_hash,
    load_pseudogenome,
    phenotype_sha256,
    pseudogenome_from_dict,
    save_pseudogenome,
)

ROUTES = ("izhikevich", "rate", "lif", "adex")
N0 = 40


def _area(name, n):
    def rule(src, tgt, mech, gain):
        return {"source_layer": "L", "source_neuron_type": src, "target_layer": "L",
                "target_neuron_type": tgt, "mechanism": mech, "probability": 0.3,
                "delay_ms": 1.0, "w_mech": gain}
    return {"name": name,
            "layers": [{"name": "L", "n_neurons": n, "depth_band": [0.0, 1.0],
                        "cell_type_fractions": {"E": 0.8, "PV": 0.2},
                        "fraction_tolerance": {"E": [0.7, 0.9], "PV": [0.1, 0.3]}}],
            "inter_connections": [rule("E", "PV", "AMPA", 3.0), rule("PV", "E", "GABA_A", 7.0)]}


def _raw(*areas, **top):
    return {"name": "growth", "areas": [copy.deepcopy(a) for a in areas],
            "development_parameters": {"fraction_jitter_sigma": 0.05},
            "mechanism_tau_ms": {"AMPA": 2.0, "GABA_A": 5.0},
            "mechanism_reversal_mV": {"AMPA": 0.0, "GABA_A": -80.0}, **top}


def _link(source, target, **extra):
    return {"source_area": source, "source_layer": "L", "source_neuron_type": "E",
            "target_area": target, "target_layer": "L", "target_neuron_type": "E",
            "mechanism": "AMPA", "probability": 0.2, "delay_ms": 5.0, "w_mech": 2.0, **extra}


def _model(raw, route):
    tensor = develop(pseudogenome_from_dict({**raw, "emitter": route}), seed=1)
    return J.construct(tensor, J.RuntimeConfiguration(seed=3, duration_ms=60.0, dt_ms=0.1, emitter=route))


def _edges(model, areas=("A",)):
    """Edges among the named areas, which come first in the network."""
    static = model.static.get("adex")
    if static is not None:
        pre, post, w = static["pre"], static["post"], static["weight_nS"]
    else:
        el = model.params["edge_list"]
        pre, post = el.pre, el.post
        w = resolve_edge_weight(el, el.weight.dtype,
                                presynaptic_sign=getattr(model.params["emitter"], "sign", None))
    n = sum(r["area"] in areas for r in model.neuron_table())
    keep = (np.asarray(pre) < n) & (np.asarray(post) < n)
    return tuple(np.asarray(x)[keep] for x in (pre, post, w))


@pytest.mark.parametrize("route", ROUTES)
def test_a_reference_size_keeps_existing_weights_when_the_network_grows(route):
    """N1 = 97 makes the factor irrational, so the two weights round separately."""
    alone, grown = _raw(_area("A", N0)), _raw(_area("A", N0), _area("B", 57), area_connections=[_link("A", "B")])
    (pre0, post0, bare0), (pre1, post1, bare1) = (_edges(_model(r, route)) for r in (alone, grown))
    assert len(pre0) > 50 and np.array_equal(pre0, pre1) and np.array_equal(post0, post1)
    # Positive control: undeclared, growth weakens every synapse by sqrt(N0 / N1).
    np.testing.assert_allclose(bare1 / bare0, math.sqrt(N0 / 97), rtol=1e-6)
    ref0, ref1 = (_edges(_model({**r, "weight_reference_n": 25}, route))[2] for r in (alone, grown))
    np.testing.assert_allclose(ref1, ref0, rtol=2.0**-22)
    assert {round(abs(float(w)), 5) for w in ref0} == {round(3 / 5, 5), round(7 / 5, 5)}


@pytest.mark.parametrize("route", ROUTES)
def test_a_fourfold_network_reproduces_the_original_circuit(route):
    """sqrt(4x) = 2 sqrt(x) is exact in binary, so the weights match bit for bit.

    The compiled kernel may round V differently at another network size (seen: 1.1e-5 mV on adex).
    """
    drive = {"E": 400.0} if route == "adex" else {"E": 12.0}
    a, b = _area("A", N0), _area("B", 3 * N0)
    a["layers"][0]["drive"] = drive
    small, large = _raw(a), _raw(a, b, area_connections=[_link("A", "B")])

    def run(raw):
        model = _model(raw, route)
        signals = J.simulate(model, seed=0)
        return (_edges(model)[2], np.asarray(signals.V_m)[:, :N0], np.asarray(signals.spikes)[:, :N0])

    alone, grown, undeclared = (run(r) for r in (
        {**small, "weight_reference_n": N0}, {**large, "weight_reference_n": N0}, large))
    assert np.ptp(alone[1]) > 0 and (route == "rate" or alone[2].sum() > 0)
    assert np.array_equal(alone[0], grown[0]) and np.array_equal(alone[2], grown[2])
    np.testing.assert_allclose(grown[1], alone[1], rtol=0, atol=1e-3)
    # Positive control: without the field V moves a thousand times further than that.
    assert np.abs(undeclared[1] - alone[1]).max() > 1


@pytest.mark.parametrize("route,kept", [("adex", True), ("izhikevich", False), ("lif", False), ("rate", False)])
def test_poisson_input_survives_growth_only_where_it_is_drawn_per_neuron(route, kept):
    """The documented scope: adex keys each neuron's input, the others draw one array."""
    v = []
    for raw in (_raw(_area("A", N0)), _raw(_area("A", N0), _area("B", 3 * N0))):
        model = _model({**raw, "weight_reference_n": N0}, route)
        if route == "adex":
            ampa = next(r for r in model.static["adex"]["receptor_names"] if r.startswith("AMPA"))
            drive = {"target_cell_types": ["E"], "n_sources": 100, "rate_hz": 20.0, "weight_nS": 0.8,
                     "mechanism": ampa, "delay_ms": 1.0, "seed": 5}
        else:
            drive = {"rate_hz": 50.0, "amplitude": 100.0}
        v.append(np.asarray(J.simulate(model, seed=0 if route == "adex" else 4, poisson_drive=drive).V_m)[:, :N0])
    assert np.ptp(v[0]) > 0 and np.isfinite(v).all() and np.allclose(*v, rtol=0, atol=1e-3) is kept


def test_the_reference_size_scales_every_gain_declared_or_not():
    """N counts every layer, and an undeclared w_mech means 1 (the shipped canonical genome declares none)."""
    rule = {"kind": "exponential_distance", "positions": {"A": 0.0, "B": 1.0}, "p_max": 0.5, "decay": 1.0,
            "traversal_ms": 5.0, "source": {"layer": "L", "neuron_type": "PV"},
            "targets": [{"layer": "L", "neuron_type": "PV"}], "mechanism": "GABA_A", "w_mech": 6.0}
    a, bare = _area("A", 12), _link("A", "B")
    a["layers"][0]["depth_band"] = [0.0, 0.5]
    a["layers"].append({**a["layers"][0], "name": "M", "n_neurons": 8, "depth_band": [0.5, 1.0]})
    del a["inter_connections"][0]["w_mech"], bare["w_mech"]
    raw = _raw(a, _area("B", 30), area_connections=[_link("A", "B"), bare], area_connection_rules=[rule])
    tensor = develop(pseudogenome_from_dict({**raw, "weight_reference_n": 2.0}), seed=0)
    assert [c.plastic.w_mech for c in tensor.area_connections] == [10.0, 5.0, 30.0, 30.0]
    assert [c.plastic.w_mech for a in tensor.areas for c in a.inter_connections] == [5.0, 35.0, 15.0, 35.0]


def test_an_undeclared_reference_size_changes_nothing(tmp_path):
    raw = _raw(_area("A", 20))
    bare, ref = (pseudogenome_from_dict(r) for r in (raw, {**raw, "weight_reference_n": 20}))
    assert bare.weight_reference_n is None and genome_rules_hash(bare) != genome_rules_hash(ref)
    assert phenotype_sha256(develop(bare)) == phenotype_sha256(develop(ref))  # N_ref = N: factor 1
    for g, declared in ((bare, False), (ref, True)):
        path = tmp_path / f"{declared}.json"
        save_pseudogenome(g, path)
        assert ("weight_reference_n" in path.read_text(encoding="utf-8")) is declared
        assert genome_rules_hash(load_pseudogenome(path)) == genome_rules_hash(g)


@pytest.mark.parametrize("bad", [0, -4.0, float("nan"), float("inf"), "20", True, 5e-324, 1e300,
                                 pytest.param(10**400, id="beyond-float")])
def test_an_invalid_reference_size_is_refused(bad):
    with pytest.raises(ValueError, match="weight_reference_n"):
        develop(pseudogenome_from_dict({**_raw(_area("A", 20)), "weight_reference_n": bad}))


def test_growth_keeps_edges_within_areas_and_redraws_links_between_them():
    """The documented limit: a link's random stream follows its place in the rule list."""
    before = _raw(_area("A", 20), _area("B", 30), area_connections=[_link("A", "B")])
    after = _raw(_area("A", 20), _area("B", 30), _area("C", 25), area_connections=[_link("A", "B")])
    sets = []
    for raw in (before, after):
        pre, post, _ = _edges(_model(raw, "adex"), areas=("A", "B"))
        pairs = set(zip(pre.tolist(), post.tolist()))
        links = {(a, b) for a, b in pairs if a < 20 <= b}
        sets.append((pairs - links, links))
    (within0, links0), (within1, links1) = sets
    assert within0 == within1 and len(within0) > 50
    assert links0 != links1 and min(len(links0), len(links1)) > 50
