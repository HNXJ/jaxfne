"""The .connections() selector->edge compiler.

`Configuration.connections(...)` is no longer a declaration-only fence: construct()
compiles each rule into real edges in the EdgeList, honoring area/layer/cell_type
selectors, probability, weight, and sign.
"""
from collections import Counter

import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._construct_connectivity import _all_connection_rules_declare_resolvable_mechanism


def _two_area_base():
    layers = {"L1": 10, "L2": 25, "L3": 20, "L4": 10, "L5": 20, "L6": 15}
    return (
        jtfne.Configuration()
        .areas(["V1", "V2"])
        .population(N=100, neurons=dict(layers), name="V1")
        .population(N=100, neurons=dict(layers), name="V2")
    )


def _build(cfg):
    cfg = (cfg.set_emitter("izhikevich", "cortical_eig")
              .probes(["spikes", "V_m"]).field(domain="laminar_column", conductivity="proxy"))
    model = jtfne.construct(cfg)
    el = model.params["edge_list"]
    pre = np.asarray(el.pre)
    post = np.asarray(el.post)
    w = np.asarray(el.weight)
    rows = model.neuron_table()
    return (
        model,
        pre,
        post,
        w,
        np.asarray([row["area"] for row in rows]),
        np.asarray([row["layer"] for row in rows]),
        np.asarray([row["cell_type"] for row in rows]),
    )


def _ff_rule(cfg, *, probability=1.0, weight=0.5, sign="excitatory"):
    return cfg.connections(
        name="ff", source={"area": "V1", "layers": ["L2", "L3"], "cell_type": "E"},
        target={"area": "V2", "layers": ["L4"]},
        probability=probability, weight=weight, sign=sign,
    )


def test_connections_probability_one_full_routing():
    model, pre, post, w, area, layer, cell = _build(_ff_rule(_two_area_base()))
    cross = (area[pre] == "V1") & (area[post] == "V2")
    assert int(cross.sum()) > 0
    assert set(layer[pre[cross]]) <= {"L2", "L3"}      # source L2/3
    assert set(layer[post[cross]]) == {"L4"}           # target L4
    assert set(cell[pre[cross]]) == {"E"}              # source E only
    # full connectivity: every source-E in L2/3 connects to every V2-L4 target
    n_src = int(((area == "V1") & np.isin(layer, ["L2", "L3"]) & (cell == "E")).sum())
    n_tgt = int(((area == "V2") & (layer == "L4")).sum())
    assert int(cross.sum()) == n_src * n_tgt


def test_connections_probability_zero_no_edges():
    model, pre, post, w, area, layer, cell = _build(_ff_rule(_two_area_base(), probability=0.0))
    cross = (area[pre] == "V1") & (area[post] == "V2")
    assert int(cross.sum()) == 0


def test_connections_probability_half_is_partial():
    model, pre, post, w, area, layer, cell = _build(_ff_rule(_two_area_base(), probability=0.5))
    cross = (area[pre] == "V1") & (area[post] == "V2")
    n_src = int(((area == "V1") & np.isin(layer, ["L2", "L3"]) & (cell == "E")).sum())
    n_tgt = int(((area == "V2") & (layer == "L4")).sum())
    full = n_src * n_tgt
    assert 0 < int(cross.sum()) < full                 # strictly between none and full


def test_connections_sign_excitatory_positive():
    model, pre, post, w, area, layer, cell = _build(_ff_rule(_two_area_base(), sign="excitatory"))
    cross = (area[pre] == "V1") & (area[post] == "V2")
    assert bool((w[cross] > 0).all())


def test_connections_sign_inhibitory_negative():
    model, pre, post, w, area, layer, cell = _build(_ff_rule(_two_area_base(), sign="inhibitory"))
    cross = (area[pre] == "V1") & (area[post] == "V2")
    assert bool((w[cross] < 0).all())


def test_connections_sign_signed_uses_presynaptic_sign():
    # source selector spans all cell types; "signed" -> weight sign follows pre neuron
    cfg = _two_area_base().connections(
        name="mixed", source={"area": "V1", "layers": ["L2", "L3"]},
        target={"area": "V2", "layers": ["L4"]}, probability=1.0, weight=0.5, sign="signed")
    model, pre, post, w, area, layer, cell = _build(cfg)
    cross = (area[pre] == "V1") & (area[post] == "V2")
    # excitatory presyn -> positive weight, inhibitory presyn -> negative
    assert bool((w[cross][cell[pre[cross]] == "E"] > 0).all())
    inh = cell[pre[cross]] != "E"
    if inh.any():
        assert bool((w[cross][inh] < 0).all())


def test_connections_status_flips_to_compiled():
    model, *_ = _build(_ff_rule(_two_area_base()))
    rule = model.cfg.metadata["circuit"]["connections"][-1]
    assert rule["status"] == "compiled"
    assert rule["compiled_n_edges"] > 0


def test_connections_no_match_marked_compiled_no_edges():
    # target a non-existent area -> rule compiles to zero edges, flagged honestly
    cfg = _two_area_base().connections(
        name="ghost", source={"area": "V1"}, target={"area": "V9"}, probability=1.0)
    model, pre, post, w, area, layer, cell = _build(cfg)
    rule = model.cfg.metadata["circuit"]["connections"][-1]
    assert rule["status"] == "compiled_no_matching_edges"
    assert rule["compiled_n_edges"] == 0


@pytest.mark.parametrize("compiler", ["sign_only", "mechanism_aware"])
def test_connections_all_is_a_name_not_a_wildcard(compiler):
    """P-047: a selector value is matched as a name; "all" names no cell type, and {} selects every cell.

    Runs on both rule compilers: construct() takes the mechanism-aware one when every rule names a
    declared mechanism, else the sign-only one.
    """
    def rule(target):
        cfg, kw = _two_area_base(), {}
        if compiler == "mechanism_aware":
            cfg = cfg.mechanisms(name="ampa", kind="AMPA", tau_ms=2.0, sign="excitatory")
            kw = {"mechanism": "ampa", "weight": 0.5, "sign": "excitatory"}
        cfg = cfg.connections(
            name="r", source={"area": "V1", "cell_type": "E"}, target=target, probability=1.0, **kw)
        model, pre, post, w, area, layer, cell = _build(cfg)
        circuit = model.cfg.metadata["circuit"]
        took_mechanism_path = _all_connection_rules_declare_resolvable_mechanism(
            circuit["connections"], circuit.get("mechanisms", []))
        assert took_mechanism_path == (compiler == "mechanism_aware"), "fixture must reach the named compiler"
        return circuit["connections"][-1], area, cell

    literal, _, cell = rule({"cell_type": "all"})
    assert "all" not in set(cell), "fixture: no cell type is named 'all'"
    assert literal["status"] == "compiled_no_matching_edges"
    assert literal["compiled_n_edges"] == 0
    every, area, cell = rule({})
    assert every["status"] == "compiled"
    n_src = int(((area == "V1") & (cell == "E")).sum())
    # every other cell of both areas is a target: n_src * (N - 1), the self-pair left out
    assert every["compiled_n_edges"] == n_src * (len(area) - 1), "{} must select every cell as a target"


COMPILERS = ["sign_only", "mechanism_aware"]


def _compile_rule(compiler, source, target):
    """Compile one probability-1 rule on the named compiler; return its metadata row and the fired edges."""
    cfg, kw = _two_area_base(), {}
    if compiler == "mechanism_aware":
        cfg = cfg.mechanisms(name="ampa", kind="AMPA", tau_ms=2.0, sign="excitatory")
        kw = {"mechanism": "ampa", "weight": 0.5, "sign": "excitatory"}
    cfg = cfg.connections(name="r", source=source, target=target, probability=1.0, **kw)
    model, pre, post, w, area, layer, cell = _build(cfg)
    circuit = model.cfg.metadata["circuit"]
    took_mechanism_path = _all_connection_rules_declare_resolvable_mechanism(
        circuit["connections"], circuit.get("mechanisms", []))
    assert took_mechanism_path == (compiler == "mechanism_aware"), "fixture must reach the named compiler"
    return circuit["connections"][-1]


# P-079: one selector contract on both rule compilers. Each valid form names the edge count that both
# compilers must realize on the two-area fixture (source: the E cells of V1).
_SRC = {"area": "V1", "cell_type": "E"}
_VALID_SELECTORS = {
    "any": {},
    "area": {"area": "V2"},
    "layer_singular": {"area": "V2", "layer": "L4"},
    "layers_plural": {"area": "V2", "layers": ["L2", "L3"]},
    "cell_type_singular": {"area": "V2", "cell_type": "E"},
    "cell_types_plural": {"area": "V2", "cell_types": ["E", "PV"]},
    "cell_types_plural_name": {"area": "V2", "cell_types": "E"},
}


@pytest.mark.parametrize("form", sorted(_VALID_SELECTORS))
def test_valid_selectors_realize_the_same_rule_on_both_compilers(form):
    rows = {c: _compile_rule(c, _SRC, _VALID_SELECTORS[form]) for c in COMPILERS}
    counts = {c: r["compiled_n_edges"] for c, r in rows.items()}
    assert counts["sign_only"] > 0, "fixture: the form must select cells"
    assert counts["sign_only"] == counts["mechanism_aware"], counts
    assert {r["status"] for r in rows.values()} == {"compiled"}


_INVALID_SELECTORS = {
    "unknown_key": ({"bogus": 1}, "unknown"),
    "misspelled_key": ({"cell_typ": "E"}, "unknown"),
    "singular_with_plural_layer": ({"layer": "L4", "layers": ["L5"]}, "both"),
    "singular_with_plural_cell_type": ({"cell_type": "E", "cell_types": ["PV"]}, "both"),
}


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize("form", sorted(_INVALID_SELECTORS))
@pytest.mark.parametrize("side", ["source", "target"])
def test_invalid_selectors_are_refused_on_both_compilers(compiler, form, side):
    """A selector key no compiler reads, or one key declared twice, is refused, never dropped."""
    bad, word = _INVALID_SELECTORS[form]
    source, target = (bad, {"area": "V2"}) if side == "source" else (_SRC, bad)
    with pytest.raises(ValueError, match=word) as err:
        _compile_rule(compiler, source, target)
    assert f"r.{side}" in str(err.value), "the message must name the rule and the side"


@pytest.mark.parametrize("compiler", COMPILERS)
def test_model_key_outside_an_ensemble_is_refused(compiler):
    """``model`` selects a member of a ``connect`` ensemble; on a single model no compiler reads it."""
    with pytest.raises(ValueError, match="unknown"):
        _compile_rule(compiler, {"model": 0, "area": "V1"}, {"area": "V2"})


def _rule_pairs(compiler, source, target):
    """The V1 -> V2 edges one probability-1 rule realizes on the named compiler, as (pre, post) pairs.

    The fixture has no other V1 -> V2 edge (``test_connections_probability_zero_no_edges``)."""
    cfg, kw = _two_area_base(), {}
    if compiler == "mechanism_aware":
        cfg = cfg.mechanisms(name="ampa", kind="AMPA", tau_ms=2.0, sign="excitatory")
        kw = {"mechanism": "ampa", "weight": 0.5, "sign": "excitatory"}
    cfg = cfg.connections(name="r", source=source, target=target, probability=1.0, **kw)
    model, pre, post, w, area, layer, cell = _build(cfg)
    circuit = model.cfg.metadata["circuit"]
    took_mechanism_path = _all_connection_rules_declare_resolvable_mechanism(
        circuit["connections"], circuit.get("mechanisms", []))
    assert took_mechanism_path == (compiler == "mechanism_aware"), "fixture must reach the named compiler"
    cross = (area[pre] == "V1") & (area[post] == "V2")
    return frozenset(zip(pre[cross].tolist(), post[cross].tolist()))


# P-079 part 2 (ruled 2026-12-01: tolerate on both where the form is syntax for a selector that is
# already valid). Each entry pairs a form with its canonical selector; both must realize the same
# edges, on both compilers.
_EQUIVALENT_FORMS = {
    "list_under_singular_cell_type": ({"area": "V2", "cell_type": ["E", "PV"]},
                                      {"area": "V2", "cell_types": ["E", "PV"]}),
    "list_under_singular_layer": ({"area": "V2", "layer": ["L4", "L5"]},
                                  {"area": "V2", "layers": ["L4", "L5"]}),
    "plural_none_beside_singular_layer": ({"area": "V2", "layer": "L4", "layers": None},
                                          {"area": "V2", "layer": "L4"}),
    "plural_none_beside_singular_cell_type": ({"area": "V2", "cell_type": "E", "cell_types": None},
                                              {"area": "V2", "cell_type": "E"}),
    "singular_none_beside_plural_layer": ({"area": "V2", "layer": None, "layers": ["L4"]},
                                          {"area": "V2", "layers": ["L4"]}),
    "singular_none_beside_plural_cell_type": ({"area": "V2", "cell_type": None, "cell_types": ["E"]},
                                              {"area": "V2", "cell_types": ["E"]}),
}


@pytest.mark.parametrize("form", sorted(_EQUIVALENT_FORMS))
def test_equivalent_selector_forms_realize_the_same_edges_on_both_compilers(form):
    variant, canonical = _EQUIVALENT_FORMS[form]
    edges = {(c, name): _rule_pairs(c, _SRC, sel)
             for c in COMPILERS for name, sel in (("variant", variant), ("canonical", canonical))}
    reference = edges[("sign_only", "canonical")]
    assert reference, "fixture: the canonical selector must realize edges"
    assert all(e == reference for e in edges.values()), {k: len(v) for k, v in edges.items()}


def _v2_l4_ids():
    model, pre, post, w, area, layer, cell = _build(_two_area_base())
    ids = np.flatnonzero((area == "V2") & (layer == "L4")).tolist()
    assert ids, "fixture: V2 has L4 cells"
    return ids


@pytest.mark.parametrize("extra, canonical", [
    ({}, {"area": "V2", "layer": "L4"}),
    ({"cell_type": "E"}, {"area": "V2", "layer": "L4", "cell_type": "E"}),
], ids=["ids_alone", "ids_and_cell_type"])
def test_ids_select_the_same_cells_on_both_compilers(extra, canonical):
    """``ids`` lists neuron ids (the row index of ``neuron_table()``); other keys narrow it (AND)."""
    variant = {"ids": _v2_l4_ids(), **extra}
    edges = {(c, name): _rule_pairs(c, _SRC, sel)
             for c in COMPILERS for name, sel in (("ids", variant), ("canonical", canonical))}
    reference = edges[("sign_only", "canonical")]
    assert reference, "fixture: the canonical selector must realize edges"
    assert all(e == reference for e in edges.values()), {k: len(v) for k, v in edges.items()}


def test_ids_on_the_source_side_select_the_same_cells_on_both_compilers():
    model, pre, post, w, area, layer, cell = _build(_two_area_base())
    src_ids = np.flatnonzero((area == "V1") & (layer == "L4")).tolist()
    target = {"area": "V2", "layer": "L5"}
    edges = {(c, name): _rule_pairs(c, sel, target)
             for c in COMPILERS for name, sel in (("ids", {"ids": src_ids}), ("canonical", {"area": "V1", "layer": "L4"}))}
    reference = edges[("sign_only", "canonical")]
    assert reference, "fixture: the canonical selector must realize edges"
    assert all(e == reference for e in edges.values()), {k: len(v) for k, v in edges.items()}


@pytest.mark.parametrize("compiler", COMPILERS)
def test_empty_ids_select_no_cell(compiler):
    """An empty ``ids`` list is a declared, empty selection: no cell, not every cell."""
    row = _compile_rule(compiler, _SRC, {"ids": []})
    assert (row["status"], row["compiled_n_edges"]) == ("compiled_no_matching_edges", 0)


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize("bad_ids", [["not-an-id"], [100.7], ["100"], "100", [True], 100])
def test_malformed_ids_are_refused(compiler, bad_ids):
    with pytest.raises((ValueError, TypeError)):
        _compile_rule(compiler, {"ids": bad_ids}, {"area": "V2"})


@pytest.mark.parametrize("name", ["L2", "L3", "L2/3", "L23"])
def test_superficial_layer_names_select_the_same_cells_on_both_compilers(name):
    target = {"area": "V2", "layers": [name]}
    assert _rule_pairs("sign_only", _SRC, target) == _rule_pairs("mechanism_aware", _SRC, target)


def _custom_two_area(v2_layers, v1_layers=None):
    v1_l = v1_layers or {"L1": 10, "L2": 25, "L3": 20, "L4": 10, "L5": 20, "L6": 15}
    return (
        jtfne.Configuration()
        .areas(["V1", "V2"])
        .population(N=sum(v1_l.values()), neurons=dict(v1_l), name="V1")
        .population(N=sum(v2_layers.values()), neurons=dict(v2_layers), name="V2")
    )


def _compile_on(compiler, cfg, source, target, *, probability=1.0):
    c, kw = cfg, {}
    if compiler == "mechanism_aware":
        c = c.mechanisms(name="ampa", kind="AMPA", tau_ms=2.0, sign="excitatory")
        kw = {"mechanism": "ampa", "weight": 0.5, "sign": "excitatory"}
    c = c.connections(name="r", source=source, target=target, probability=probability, **kw)
    model, pre, post, w, area, layer, cell = _build(c)
    circuit = model.cfg.metadata["circuit"]
    took_mech = _all_connection_rules_declare_resolvable_mechanism(
        circuit["connections"], circuit.get("mechanisms", [])
    )
    assert took_mech == (compiler == "mechanism_aware")
    return model, pre, post, area, layer, cell


@pytest.mark.parametrize("v2_layers, sel_layer, expected_layers", [
    ({"L2": 12, "L3": 10, "L4": 8}, "L2", {"L2"}),
    ({"L2": 12, "L3": 10, "L4": 8}, "L2/3", {"L2", "L3"}),
    ({"L2/3": 18, "L4": 8}, "L2", {"L2/3"}),
    ({"L2/3": 18, "L4": 8}, "L3", {"L2/3"}),
    ({"L2": 10, "L3": 10, "L2/3": 10, "L4": 8}, "L2", {"L2"}),
    ({"L2": 10, "L3": 10, "L2/3": 10, "L4": 8}, "L2/3", {"L2/3"}),
    ({"L2": 12, "L3": 10, "L4": 8}, "L9", set()),
    ({"L4": 12, "L5": 10}, "L2/3", set()),
], ids=[
    "split_L2_exact", "split_L23_fallback",
    "merged_L2_fallback", "merged_L3_fallback",
    "mixed_repr_L2_exact", "mixed_repr_L23_exact",
    "absent_nonsuperficial_empty", "no_superficial_empty",
])
def test_area_local_layer_resolution_table_both_compilers(v2_layers, sel_layer, expected_layers):
    """Hamm's 6-row table + absent-label contract on both rule compilers (O-LAYERS 1a)."""
    cfg = _custom_two_area(v2_layers)
    edges_by_compiler = {}
    for comp in COMPILERS:
        _, pre, post, area, layer, _ = _compile_on(comp, cfg, _SRC, {"area": "V2", "layers": [sel_layer]})
        cross = (area[pre] == "V1") & (area[post] == "V2")
        assert set(layer[post[cross]]) == expected_layers
        edges_by_compiler[comp] = Counter(zip(pre[cross].tolist(), post[cross].tolist()))
    assert edges_by_compiler["sign_only"] == edges_by_compiler["mechanism_aware"]


def test_area_local_mixed_areas_without_area_filter_both_compilers():
    """Mixed areas (split V1 + merged V2) with no ``area`` key resolve area-by-area (O-LAYERS 1a)."""
    cfg = (
        jtfne.Configuration()
        .areas(["V1", "V2"])
        .population(N=40, neurons={"L2": 15, "L3": 15, "L4": 10}, name="V1")
        .population(N=30, neurons={"L2/3": 20, "L4": 10}, name="V2")
        .connectivity(p_connect=0.0)
    )
    src = {"area": "V1", "layer": "L4", "cell_type": "E"}
    tgt = {"layers": ["L2"]}  # spans both V1 (split) and V2 (merged)
    edges_by_compiler = {}
    for comp in COMPILERS:
        _, pre, post, area, layer, _ = _compile_on(comp, cfg, src, tgt)
        # V1 L4 E -> V1 (split) must hit L2 only (not L3); -> V2 (merged) must hit L2/3.
        rule_edges = (area[pre] == "V1") & (layer[pre] == "L4")
        v1_post = rule_edges & (area[post] == "V1")
        v2_post = rule_edges & (area[post] == "V2")
        assert set(layer[post[v1_post]]) == {"L2"}
        assert set(layer[post[v2_post]]) == {"L2/3"}
        edges_by_compiler[comp] = Counter(zip(pre[rule_edges].tolist(), post[rule_edges].tolist()))
    assert edges_by_compiler["sign_only"] == edges_by_compiler["mechanism_aware"]


@pytest.mark.parametrize("compiler", COMPILERS)
def test_identical_seed_realized_edge_multiset_parity_on_merged_vs_split_alias(compiler):
    """Under identical seeds, ``L2/3`` and ``['L2', 'L3']`` realize the exact same edge multiset."""
    cfg_base = _two_area_base().runtime(seed=7)
    _, pre_a, post_a, area_a, _, _ = _compile_on(
        compiler, cfg_base, _SRC, {"area": "V2", "layers": ["L2/3"]}, probability=0.5,
    )
    _, pre_b, post_b, area_b, _, _ = _compile_on(
        compiler, cfg_base, _SRC, {"area": "V2", "layers": ["L2", "L3"]}, probability=0.5,
    )
    ca = (area_a[pre_a] == "V1") & (area_a[post_a] == "V2")
    cb = (area_b[pre_b] == "V1") & (area_b[post_b] == "V2")
    assert int(ca.sum()) > 0
    assert Counter(zip(pre_a[ca].tolist(), post_a[ca].tolist())) == Counter(
        zip(pre_b[cb].tolist(), post_b[cb].tolist())
    )


def test_connections_layer_merged_scheme_tolerant():
    # selector "L2/3" must match split L2/L3 columns (and vice versa)
    cfg = _two_area_base().connections(
        name="ff", source={"area": "V1", "layers": ["L2/3"], "cell_type": "E"},
        target={"area": "V2", "layers": ["L4"]}, probability=1.0, weight=0.5, sign="excitatory")
    model, pre, post, w, area, layer, cell = _build(cfg)
    cross = (area[pre] == "V1") & (area[post] == "V2")
    assert int(cross.sum()) > 0
    assert set(layer[pre[cross]]) <= {"L2", "L3"}
