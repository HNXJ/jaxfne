"""Growing a genome leaves the circuit it already declared unchanged.

The oracle is the small genome run alone. An edge weighs ``w_mech / sqrt(N)`` with N
the whole network, so an appended area scales every existing weight by
``sqrt(N0 / N1)`` unless the genome declares ``weight_reference_n``. Links between areas
are redrawn unless it declares ``connection_streams = "endpoints"``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math

import jax
import numpy as np
import pytest

import jaxfne as J
from jaxfne._construct_connectivity import _compile_connection_rules
from jaxfne.connectivity import _rule_key, compile_connection_rules
from jaxfne.emitters import resolve_edge_weight
from jaxfne.jdna import (
    develop,
    genome_rules_hash,
    load_pseudogenome,
    phenotype_sha256,
    pseudogenome_from_dict,
    save_pseudogenome,
)
from jaxfne.neuronal_tensor import (
    PlasticParams,
    load_neuronal_tensor,
    merge_neuronal_tensors,
    save_neuronal_tensor,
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


def _model(raw, route, seed=3):
    tensor = develop(pseudogenome_from_dict({**raw, "emitter": route}), seed=1)
    return J.construct(tensor, J.RuntimeConfiguration(seed=seed, duration_ms=60.0, dt_ms=0.1, emitter=route))


def _edges(model, areas=("A",)):
    """Edges (pre, post, weight, delay) among the named areas, which come first in the network."""
    static = model.static.get("adex") or model.static.get("adex2comp")
    if static is not None:
        pre, post, w, delay = (static[k] for k in ("pre", "post", "weight_nS", "delay_ms"))
    else:
        el = model.params["edge_list"]
        pre, post, delay = el.pre, el.post, el.delay_steps
        w = resolve_edge_weight(el, el.weight.dtype,
                                presynaptic_sign=getattr(model.params["emitter"], "sign", None))
    n = sum(r["area"] in areas for r in model.neuron_table())
    keep = (np.asarray(pre) < n) & (np.asarray(post) < n)
    return tuple(np.asarray(x)[keep] for x in (pre, post, w, delay))


@pytest.mark.parametrize("route", ROUTES)
def test_a_reference_size_keeps_existing_weights_when_the_network_grows(route):
    """N1 = 97 makes the factor irrational, so the two weights round separately."""
    alone, grown = _raw(_area("A", N0)), _raw(_area("A", N0), _area("B", 57), area_connections=[_link("A", "B")])
    (pre0, post0, bare0, _), (pre1, post1, bare1, _) = (_edges(_model(r, route)) for r in (alone, grown))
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
    """The default: a link's random stream follows its place in the rule list."""
    before = _raw(_area("A", 20), _area("B", 30), area_connections=[_link("A", "B")])
    after = _raw(_area("A", 20), _area("B", 30), _area("C", 25), area_connections=[_link("A", "B")])
    sets = []
    for raw in (before, after):
        pre, post, *_ = _edges(_model(raw, "adex"), areas=("A", "B"))
        pairs = set(zip(pre.tolist(), post.tolist()))
        links = {(a, b) for a, b in pairs if a < 20 <= b}
        sets.append((pairs - links, links))
    (within0, links0), (within1, links1) = sets
    assert within0 == within1 and len(within0) > 50
    assert links0 != links1 and min(len(links0), len(links1)) > 50


ENDPOINTS = {"connection_streams": "endpoints"}


@pytest.mark.parametrize("route", (*ROUTES, "adex2comp"))
def test_endpoint_streams_keep_every_edge_when_the_network_grows(route):
    """Area C has rules of its own and only receives, so A and B must run as they did without it."""
    a, b = _area("A", N0), _area("B", N0)
    a["layers"][0]["drive"] = {"E": 400.0 if route.startswith("adex") else 12.0}
    links = [_link("A", "B"), _link("B", "A", w_mech=5.0, delay_ms=3.0)]
    top = {"weight_reference_n": 2 * N0}
    if route == "adex2comp":
        top["emitter_params"] = {ct: {"alpha_soma": 0.5, "g_c_nS": 10.0} for ct in ("E", "PV")}
    small = _raw(a, b, area_connections=links, **top)
    large = _raw(a, b, _area("C", 6 * N0), **top,
                 area_connections=[_link("A", "C"), links[0], _link("B", "C"), links[1]])

    def run(raw):
        model = _model(raw, route)
        signals = J.simulate(model, seed=0)
        return _edges(model, ("A", "B")), *(np.asarray(x)[:, :2 * N0] for x in (signals.V_m, signals.spikes))

    (edges0, v0, s0), (edges1, v1, s1) = (run({**r, **ENDPOINTS}) for r in (small, large))
    crossing = (edges0[0] < N0) != (edges0[1] < N0)
    assert crossing.sum() > 300 and (~crossing).sum() > 100
    for x, y in zip(edges0, edges1):
        assert np.array_equal(x, y)
    assert np.ptp(v0) > 0 and (route == "rate" or s0.sum() > 0)
    assert np.array_equal(s0, s1)
    np.testing.assert_allclose(v1, v0, rtol=0, atol=1e-3)
    # Positive control: undeclared, C's own rules and links redraw the links of A and B.
    pairs = [set(zip(*(x.tolist() for x in _edges(_model(r, route), ("A", "B"))[:2]))) for r in (small, large)]
    assert pairs[0] != pairs[1]


def test_endpoint_streams_follow_the_construct_seed_and_not_the_rule_order():
    a, b = _area("A", N0), _area("B", N0)
    links = [_link("A", "B"), _link("B", "A", delay_ms=3.0), _link("A", "B", target_neuron_type="PV", w_mech=4.0)]
    turned = [copy.deepcopy(x) for x in (a, b)]
    for area in turned:
        area["inter_connections"].reverse()

    def edge_sets(seed=3, **top):
        return [set(zip(*(x.tolist() for x in _edges(_model(raw, "adex", seed), ("A", "B")))))
                for raw in (_raw(a, b, area_connections=links, **top),
                            _raw(*turned, area_connections=links[::-1], **top))]

    declared, by_place = edge_sets(**ENDPOINTS), edge_sets()
    assert declared[0] == declared[1] and len(declared[0]) > 300
    assert by_place[0] != by_place[1]
    assert edge_sets(seed=4, **ENDPOINTS)[0] != declared[0]


def test_endpoint_streams_are_independent_of_each_other():
    """Equal draws from two rules would double synapses; chance overlap of two K-pair draws is K^2/M."""
    n = 100
    links = [_link("A", "B"), _link("A", "B", w_mech=4.0), _link("B", "A", w_mech=8.0)]
    raw = _raw(_area("A", n), _area("B", n), area_connections=links, weight_reference_n=1.0,
               development_parameters={})
    drawn = []
    for top in (ENDPOINTS, {}):
        pre, post, w, _ = _edges(_model({**raw, **top}, "adex"), ("A", "B"))
        drawn.append([{(int(i) % n, int(j) % n) for i, j in zip(pre[w == g], post[w == g])}
                      for g in (2.0, 4.0, 8.0)])
    m = 80 * 80
    for sets in drawn:
        k = {len(s) for s in sets}
        assert k == {round(0.2 * m)}
        mean, var = 0.2**2 * m, 0.2**2 * 0.8**2 * m
        for x, y in ((0, 1), (0, 2), (1, 2)):
            assert abs(len(sets[x] & sets[y]) - mean) < 5 * math.sqrt(var)


def test_a_label_always_gives_the_same_key():
    # Another derivation would silently redraw every labelled circuit.
    with jax.default_prng_impl("threefry2x32"):
        assert _rule_key(jax.random.PRNGKey(3), 0, "abc").tolist() == [1179789041, 2101374753]


def _derived(**extra):
    """A distance rule linking the E cells of A and B both ways, at 5 ms."""
    return {"kind": "exponential_distance", "positions": {"A": 0.0, "B": 1.0}, "p_max": 0.5, "decay": 1.0,
            "traversal_ms": 5.0, "source": {"layer": "L", "neuron_type": "E"},
            "targets": [{"layer": "L", "neuron_type": "E"}], "mechanism": "AMPA", **extra}


def test_endpoint_streams_name_the_list_both_ends_the_mechanism_and_a_counter(tmp_path):
    a = _area("A", 20)
    a["inter_connections"].append(copy.deepcopy(a["inter_connections"][0]))
    raw = _raw(a, _area("B", 30), area_connections=[_link("A", "B")], area_connection_rules=[_derived()])
    bare, keyed = (pseudogenome_from_dict(r) for r in (raw, {**raw, **ENDPOINTS}))
    tensor = develop(keyed)
    inter, link, rule = "inter_connections", "area_connections", "area_connection_rules"
    assert [json.loads(c.stream) for c in tensor.areas[0].inter_connections] == [
        [inter, "A", "L", "E", "A", "L", "PV", "AMPA", 0], [inter, "A", "L", "PV", "A", "L", "E", "GABA_A", 0],
        [inter, "A", "L", "E", "A", "L", "PV", "AMPA", 1]]
    assert [json.loads(c.stream) for c in tensor.area_connections] == [
        [link, "A", "L", "E", "B", "L", "E", "AMPA", 0], [rule, "A", "L", "E", "B", "L", "E", "AMPA", 0],
        [rule, "B", "L", "E", "A", "L", "E", "AMPA", 0]]
    # Saved only when declared, by the genome and by the tensor.
    assert bare.connection_streams is None and genome_rules_hash(bare) != genome_rules_hash(keyed)
    assert '"stream"' not in json.dumps(develop(bare).to_dict())
    path = tmp_path / "keyed.json"
    save_pseudogenome(keyed, path)
    assert genome_rules_hash(load_pseudogenome(path)) == genome_rules_hash(keyed)
    save_neuronal_tensor(tensor, path)
    loaded = load_neuronal_tensor(path)
    assert phenotype_sha256(loaded) == phenotype_sha256(tensor)
    assert [c.stream for c in loaded.area_connections] == [c.stream for c in tensor.area_connections]


def test_appending_an_explicit_link_keeps_the_pairs_of_a_derived_one():
    """Same ends and mechanism; the delay tells the derived link (5 ms) from the explicit one (3 ms)."""
    pairs = []
    for links in ([], [_link("A", "B", delay_ms=3.0, w_mech=4.0)]):
        raw = _raw(_area("A", N0), _area("B", N0), area_connections=links,
                   area_connection_rules=[_derived()], **ENDPOINTS)
        pre, post, _, delay = _edges(_model(raw, "adex"), ("A", "B"))
        keep = (pre < N0) & (post >= N0) & np.isclose(delay, 5.0)
        pairs.append(set(zip(pre[keep].tolist(), post[keep].tolist())))
    assert pairs[0] == pairs[1] and len(pairs[0]) > 100


def _linked(**link):
    raw = _raw(_area("A", 20), _area("B", 20), area_connections=[_link("A", "B", **link)], weight_reference_n=40)
    return develop(pseudogenome_from_dict({**raw, **ENDPOINTS}))


def _labels(tensor):
    return [c.stream for a in tensor.areas for c in a.inter_connections] + [
        c.stream for c in tensor.area_connections]


@pytest.mark.parametrize("route", ("lif", "adex"))
def test_merging_two_labelled_tensors_suffixes_the_repeated_labels(route):
    tensor = _linked()

    def pairs(t):
        model = J.construct(t, J.RuntimeConfiguration(seed=3, duration_ms=5.0, dt_ms=0.1, emitter=route))
        pre, post, w, delay = _edges(model, [a.name for a in t.areas])
        return dict(zip(zip(pre.tolist(), post.tolist(), delay.tolist()), w.tolist()))

    alone, both = pairs(tensor), pairs(merge_neuronal_tensors([tensor, tensor]))
    first = {e for e in both if max(e[:2]) < 40}
    second = {(a - 40, b - 40, d) for a, b, d in both if min(a, b) >= 40}
    assert first == set(alone) and len(alone) > 100 and len(first) + len(second) == len(both)
    assert second and second != first
    # The reference size belongs to the genome: twice the cells weaken each synapse by sqrt(2).
    np.testing.assert_allclose([both[e] / alone[e] for e in alone], math.sqrt(0.5), rtol=1e-6)


def test_merge_renames_only_the_labels_of_earlier_tensors():
    tensor = _linked()
    names = _labels(tensor)
    merged = _labels(merge_neuronal_tensors([tensor, tensor, tensor]))
    assert sorted(merged) == sorted([*names, *(f"{n}_1" for n in names), *(f"{n}_2" for n in names)])
    # A suffix never takes a label the same input already has.
    link = tensor.area_connections[0]
    own = dataclasses.replace(tensor, area_connections=[
        dataclasses.replace(link, stream="s"), dataclasses.replace(link, stream="s_1"),
        dataclasses.replace(link, stream=None)])
    assert [c.stream for c in merge_neuronal_tensors([own, own]).area_connections] == [
        "s", "s_1", None, "s_2", "s_1_1", None]
    first = dataclasses.replace(tensor, area_connections=own.area_connections[:1])
    assert [c.stream for c in merge_neuronal_tensors([first, own]).area_connections] == [
        "s", "s_2", "s_1", None]
    # An input whose labels are free comes back as it was given.
    area = dataclasses.replace(tensor.areas[0], inter_connections=tuple(tensor.areas[0].inter_connections))
    assert merge_neuronal_tensors([dataclasses.replace(tensor, areas=[area])]).areas[0] == area
    # One input that repeats a label is still refused.
    twice = dataclasses.replace(tensor, area_connections=[
        link, dataclasses.replace(link, target_neuron_type="PV")])
    with pytest.raises(ValueError, match="stream.*already"):
        J.construct(merge_neuronal_tensors([tensor, twice]),
                    J.RuntimeConfiguration(seed=3, duration_ms=5.0, dt_ms=0.1, emitter="lif"))


def test_weight_and_delay_spreads_follow_the_label():
    tensor = _linked()
    link = dataclasses.replace(tensor.area_connections[0], delay_std_ms=1.0,
                               plastic=PlasticParams(w_mech=2.0, w_std=0.5))
    links = [dataclasses.replace(link, stream="x"),
             dataclasses.replace(link, target_neuron_type="PV", stream="y")]
    drawn = []
    for order in (links, links[::-1]):
        model = J.construct(dataclasses.replace(tensor, area_connections=order),
                            J.RuntimeConfiguration(seed=3, duration_ms=5.0, dt_ms=0.1, emitter="lif"))
        pre, post, w, delay = _edges(model, ("A", "B"))
        crossing = (pre < 20) & (post >= 20)
        assert len(np.unique(w[crossing])) > 20 and len(np.unique(delay[crossing])) > 5
        drawn.append(set(zip(*(x.tolist() for x in (pre, post, w, delay)))))
    assert drawn[0] == drawn[1]


@pytest.mark.parametrize("bad", ["position", "", 1, True, ["endpoints"]])
def test_an_unknown_connection_streams_value_is_refused(bad):
    with pytest.raises(ValueError, match="connection_streams"):
        develop(pseudogenome_from_dict({**_raw(_area("A", 20)), "connection_streams": bad}))


def test_a_stream_that_would_be_ignored_or_shared_is_refused():
    tensor = develop(pseudogenome_from_dict({**_raw(_area("A", 20), _area("B", 20), area_connections=[
        _link("A", "B")]), **ENDPOINTS}))
    link, inner = tensor.area_connections[0], tensor.areas[0].inter_connections[0]
    for conn in (link, inner):
        for bad in ("", 3, True, "\ud800"):
            with pytest.raises(ValueError, match="stream"):
                dataclasses.replace(conn, stream=bad)
    # One label on two rules would draw the same pairs for both.
    twice = dataclasses.replace(tensor, area_connections=[
        link, dataclasses.replace(link, target_neuron_type="PV")])
    for route in ("lif", "adex"):
        with pytest.raises(ValueError, match="stream.*already"):
            J.construct(twice, J.RuntimeConfiguration(seed=3, duration_ms=5.0, dt_ms=0.1, emitter=route))
    for names in (("r", "s"), ("r", "r")):
        rules = [{"name": n, "source": {}, "target": {}, "mechanism": "m", "stream": "x"} for n in names]
        with pytest.raises(ValueError, match="stream='x', already"):
            compile_connection_rules([{"neuron_id": i} for i in range(4)], rules, [{"name": "m"}])
    with pytest.raises(ValueError, match="stream must be a non-empty string"):
        compile_connection_rules([{"neuron_id": 0}], [{"name": "r", "stream": ""}], [])
    with pytest.raises(ValueError, match="stream.*mechanism"):
        _compile_connection_rules([{"name": "r", "source": {}, "target": {}, "stream": "s"}],
                                  ["A"] * 4, ["L"] * 4, ["E"] * 4, [1.0] * 4, 4, None, 0)
