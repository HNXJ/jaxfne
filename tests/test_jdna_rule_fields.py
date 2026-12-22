"""JDNA declarations reach the realized circuit or are refused, never dropped.

Within-area rules accept the quantities between-area entries accept
(probability, delay_ms, w_mech, sampling, in_degree); a genome can declare its
emitter, per-type emitter parameters, per-layer drive and reversal potentials,
so a genome alone reaches the conductance (adex) route.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

import jaxfne as J
from jaxfne.augment import AugmentationSpec, ThetaC, augment
from jaxfne.jdna import (
    develop,
    genome_rules_hash,
    load_pseudogenome,
    phenotype_sha256,
    pseudogenome_from_dict,
    save_pseudogenome,
)
from jaxfne.neuronal_tensor import InterConnection, load_neuronal_tensor, save_neuronal_tensor
from jaxfne.vis.pseudogenome_viewer import (
    collect_pseudogenome_development_data,
    render_pseudogenome_development_viewer,
)


def _rule(src, tgt, mech, **extra):
    return {"source_layer": "L", "source_neuron_type": src, "target_layer": "L",
            "target_neuron_type": tgt, "mechanism": mech, **extra}


def _raw(*, n=100, rule_extra=None, layer_extra=None, **top):
    layer = {"name": "L", "n_neurons": n, "depth_band": [0.0, 1.0],
             "cell_type_fractions": {"E": 0.8, "PV": 0.2}, **(layer_extra or {})}
    return {
        "name": "g-rule-fields",
        "areas": [{"name": "A", "layers": [layer], "inter_connections": [
            _rule("E", "PV", "AMPA", **(rule_extra or {})),
            _rule("PV", "E", "GABA_A", **(rule_extra or {}))]}],
        "mechanism_tau_ms": {"AMPA": 2.0, "GABA_A": 5.0},
        **top,
    }


def _adex_raw(**kw):
    rule_extra = {"delay_ms": 1.0, "probability": 0.3, **kw.pop("rule_extra", {})}
    top = {"emitter": "adex", "mechanism_reversal_mV": {"AMPA": 0.0, "GABA_A": -80.0}, **kw}
    return _raw(rule_extra=rule_extra, **top)


def _model(raw, *, dt_ms=0.5, emitter="izhikevich", seed=3):
    tensor = develop(pseudogenome_from_dict(raw), seed=0)
    return J.construct(tensor, J.RuntimeConfiguration(
        seed=seed, duration_ms=50.0, dt_ms=dt_ms, emitter=emitter))


# --- within-area rule fields reach the realized edges ----------------------- #


def test_within_area_probability_thins_the_realized_edges():
    full = len(_model(_raw()).edge_table())
    thin = len(_model(_raw(rule_extra={"probability": 0.1})).edge_table())
    assert full == 2 * 80 * 20
    # Binomial(3200, 0.1): mean 320, sd 17; the bound is 5 sd.
    assert abs(thin - 320) < 85


def test_within_area_delay_and_gain_reach_the_realized_edges():
    base = _model(_raw()).edge_table()
    delayed = _model(_raw(rule_extra={"delay_ms": 5.0})).params["edge_list"]
    assert set(np.asarray(delayed.delay_steps).tolist()) == {10}
    gained = _model(_raw(rule_extra={"w_mech": 3.0})).edge_table()
    w0 = np.array([e["weight"] for e in base])
    w3 = np.array([e["weight"] for e in gained])
    np.testing.assert_allclose(w3, 3.0 * w0, rtol=1e-6)


def test_within_area_in_degree_is_exact_per_target_cell():
    edges = _model(_raw(rule_extra={"in_degree": 4})).edge_table()
    fan_in = np.bincount([e["post"] for e in edges], minlength=100)
    assert set(fan_in.tolist()) == {4}


def test_within_area_sampling_changes_the_realized_fan_in():
    raw = _raw(rule_extra={"in_degree": 4, "sampling": "multinomial"})
    fan_in = np.bincount([e["post"] for e in _model(raw).edge_table()], minlength=100)
    # A mean of 4 per target, not exactly 4 as without the declared sampling.
    assert fan_in.sum() == 400 and len(set(fan_in.tolist())) > 1


@pytest.mark.parametrize("key", ["probability", "delay_ms", "w_mech", "in_degree"])
@pytest.mark.parametrize("value", ["1", True, float("nan")])
def test_rule_values_that_are_not_finite_numbers_are_refused(key, value):
    with pytest.raises(ValueError, match=f"{key} must be a finite number"):
        pseudogenome_from_dict(_raw(rule_extra={key: value}))


@pytest.mark.parametrize("key", ["probability", "delay_ms", "w_mech", "in_degree"])
def test_equal_rule_values_give_one_genome_hash(key):
    hashes = {genome_rules_hash(pseudogenome_from_dict(_raw(rule_extra={key: v})))
              for v in (1, 1.0, np.float32(1.0), np.int64(1))}
    assert len(hashes) == 1


@pytest.mark.parametrize("extra,match", [
    ({"probability": 0.0}, "probability must be in"),
    ({"probability": 1.5}, "probability must be in"),
    ({"delay_ms": -1.0}, "delay_ms must be finite"),
    ({"w_mech": 0.0}, "w_mech must be finite and > 0"),
    ({"probability": 0.5, "in_degree": 3}, "in_degree"),
])
def test_invalid_within_area_values_are_refused(extra, match):
    with pytest.raises(ValueError, match=match):
        develop(pseudogenome_from_dict(_raw(rule_extra=extra)), seed=0)


# --- unknown keys are refused at every level --------------------------------- #


@pytest.mark.parametrize("path,key", [
    ((), "mechanism_tau"),
    (("areas", 0), "layer"),
    (("areas", 0, "layers", 0), "n_neuron"),
    (("areas", 0, "layers", 0, "geometry"), "xrange"),
    (("areas", 0, "layers", 0, "geometry"), "z_range"),
    (("areas", 0, "pose"), "rotation"),
    (("areas", 0, "inter_connections", 0), "prob"),
    (("area_connections", 0), "conduction_velocity_m_per_s"),
    (("area_connection_rules", 0), "pmin"),
    (("area_connection_rules", 0, "source"), "area"),
    (("area_connection_rules", 0, "targets", 0), "area"),
])
def test_unknown_genome_key_is_refused(path, key):
    raw = copy.deepcopy(_raw())
    layer = raw["areas"][0]["layers"][0]
    layer["geometry"] = {}
    raw["areas"][0]["pose"] = {}
    raw["areas"].append({"name": "B", "layers": [copy.deepcopy(layer)]})
    ends = {"source_layer": "L", "source_neuron_type": "E",
            "target_layer": "L", "target_neuron_type": "E"}
    raw["area_connections"] = [
        {"source_area": "A", "target_area": "B", "mechanism": "AMPA", **ends}]
    raw["area_connection_rules"] = [{
        "kind": "exponential_distance", "positions": {"A": 0.0, "B": 1.0}, "p_max": 0.5,
        "decay": 0.5, "traversal_ms": 5.0, "source": {"layer": "L", "neuron_type": "E"},
        "targets": [{"layer": "L", "neuron_type": "E"}], "mechanism": "AMPA"}]
    develop(pseudogenome_from_dict(raw), seed=0)  # the genome is valid without the key
    node = raw
    for step in path:
        node = node[step]
    node[key] = 1.0
    with pytest.raises(ValueError, match=f"unknown key.*{key}"):
        develop(pseudogenome_from_dict(raw), seed=0)


@pytest.mark.parametrize("where", ["geometry", "pose"])
def test_value_tag_that_development_would_overwrite_is_refused(where):
    raw = _raw()
    node = raw["areas"][0] if where == "pose" else raw["areas"][0]["layers"][0]
    node[where] = {"value_tag": "relative"}
    develop(pseudogenome_from_dict(raw), seed=0)
    node[where] = {"value_tag": "calibrated"}
    with pytest.raises(ValueError, match="value_tag"):
        develop(pseudogenome_from_dict(raw), seed=0)


def test_provenance_notes_are_admitted():
    note = {"provenance": {"source": "x"}, "mechanism_tau_ms_provenance": "why 2 ms"}
    g = pseudogenome_from_dict(_raw(**note))
    assert genome_rules_hash(g) == genome_rules_hash(pseudogenome_from_dict(_raw()))


# --- identity ---------------------------------------------------------------- #


def test_every_declared_field_changes_the_genome_hash():
    plain = genome_rules_hash(pseudogenome_from_dict(_raw()))
    variants = [
        _raw(rule_extra={"probability": 0.1}), _raw(rule_extra={"delay_ms": 5.0}),
        _raw(rule_extra={"w_mech": 3.0}), _raw(rule_extra={"in_degree": 4}),
        _raw(rule_extra={"sampling": "bernoulli"}), _raw(layer_extra={"drive": {"E": 5.0}}),
        _raw(emitter="adex"), _raw(emitter="adex", emitter_params={"E": {"b_pA": 0.0}}),
        _raw(mechanism_reversal_mV={"AMPA": 0.0}),
    ]
    hashes = [genome_rules_hash(pseudogenome_from_dict(r)) for r in variants]
    assert len({plain, *hashes}) == len(variants) + 1


def test_undeclared_fields_keep_the_genome_hash():
    # Value read on dev 2ce867dc, before the fields existed (n=20 probe genome).
    layer = {"name": "L", "n_neurons": 20, "depth_band": [0.0, 1.0],
             "cell_type_fractions": {"E": 0.8, "PV": 0.2}}
    raw = {"name": "g", "areas": [{"name": "A", "layers": [layer], "inter_connections": [
        _rule("E", "PV", "AMPA"), _rule("PV", "E", "GABA_A")]}],
        "mechanism_tau_ms": {"AMPA": 2.0, "GABA_A": 5.0}}
    assert genome_rules_hash(pseudogenome_from_dict(raw)).startswith("a0c3c7a4415d")


def test_genome_and_tensor_roundtrip_keep_the_new_fields(tmp_path):
    g = pseudogenome_from_dict(_adex_raw(
        layer_extra={"drive": {"E": 400.0}}, emitter_params={"E": {"b_pA": 10.0}}))
    save_pseudogenome(g, tmp_path / "g.json")
    assert load_pseudogenome(tmp_path / "g.json") == g
    t = develop(g, seed=0)
    save_neuronal_tensor(t, tmp_path / "t.json")
    back = load_neuronal_tensor(tmp_path / "t.json")
    assert phenotype_sha256(back) == phenotype_sha256(t)
    assert back.areas[0].inter_connections[0].probability == 0.3


def test_tensor_without_probability_serializes_without_the_key():
    t = develop(pseudogenome_from_dict(_raw()), seed=0)
    assert "probability" not in t.to_dict()["areas"][0]["inter_connections"][0]


@pytest.mark.parametrize("other", [
    {"max_in_degree": 3}, {"in_degree": 3}, {"footprint": {"size": (1.0, 1.0)}}])
def test_inter_connection_probability_excludes_other_samplers(other):
    with pytest.raises(ValueError, match="probability"):
        InterConnection("L", "E", "L", "E", "AMPA", probability=0.5, **other)


def test_theta_c_scales_a_declared_within_area_probability():
    tensor = develop(pseudogenome_from_dict(_raw(rule_extra={"probability": 0.4})), seed=0)
    varied, _ = augment(tensor, AugmentationSpec(transforms=(ThetaC(probability_factor=0.5),)))
    assert [c.probability for c in varied.areas[0].inter_connections] == [0.2, 0.2]


def test_viewer_data_carries_every_declared_rule_field():
    raw = _raw(rule_extra={"probability": 0.4, "delay_ms": 2.0}, layer_extra={"drive": {"E": 5.0}})
    area = collect_pseudogenome_development_data(pseudogenome_from_dict(raw))["genome_rules"]["areas"][0]
    assert area["inter_connections"][0]["probability"] == 0.4
    assert area["inter_connections"][0]["delay_ms"] == 2.0
    assert area["layers"][0]["drive"] == {"E": 5.0}


def test_viewer_edges_match_the_models_edge_table():
    raw = _raw(rule_extra={"probability": 0.4, "delay_ms": 2.0})
    shown = collect_pseudogenome_development_data(
        pseudogenome_from_dict(raw), construct_seed=3)["developments"][0]
    rows = _model(raw, seed=3).edge_table()
    assert len(rows) == shown["n_edges"] > 0
    for column in ("pre", "post", "weight", "tau_ms", "delay_steps"):
        np.testing.assert_allclose(shown[column], [r[column] for r in rows], rtol=1e-6)
    # Not vacuous: both signs, both time constants and the declared delay occur.
    assert shown["weight"].min() < 0 < shown["weight"].max()
    assert set(shown["tau_ms"].tolist()) == {2.0, 5.0} and set(shown["delay_steps"].tolist()) == {4}


def _two_area_raw(area_extra):
    raw = _raw(n=20)
    raw["areas"].append({**copy.deepcopy(raw["areas"][0]), "name": "B"})
    raw["area_connections"] = [{
        "source_area": "A", "source_layer": "L", "source_neuron_type": "E",
        "target_area": "B", "target_layer": "L", "target_neuron_type": "E",
        "mechanism": "AMPA", **area_extra}]
    return raw


@pytest.mark.parametrize("area_extra,all_to_all", [
    ({}, True), ({"probability": 0.1}, False), ({"sampling": "multinomial"}, False),
    ({"in_degree": 3}, False)])
def test_viewer_claims_full_pairing_only_when_every_rule_is_all_to_all(
        tmp_path, area_extra, all_to_all):
    genome = pseudogenome_from_dict(_two_area_raw(area_extra))
    path, _ = render_pseudogenome_development_viewer(genome, output_path=tmp_path / "v.html")
    text = path.read_text(encoding="utf-8")
    assert ("p=1.0" in text) is all_to_all
    assert "N=40 " in text and "N=1000" not in text


def test_viewer_develops_a_declared_emitter_and_refuses_the_adex_routes():
    shown = collect_pseudogenome_development_data(pseudogenome_from_dict(_raw(emitter="rate")))
    assert shown["developments"][0]["n_edges"] > 0
    for emitter in ("adex", "adex2comp"):
        with pytest.raises(ValueError, match=f"viewer.*the {emitter} route"):
            collect_pseudogenome_development_data(pseudogenome_from_dict(_adex_raw(emitter=emitter)))


# --- a genome alone reaches the conductance route ---------------------------- #


def test_genome_reaches_the_adex_kernel_with_its_declared_values():
    raw = _adex_raw(layer_extra={"drive": {"E": 400.0}}, emitter_params={"E": {"b_pA": 10.0}})
    model = _model(raw, dt_ms=0.1, emitter="adex")
    types = np.array([r["cell_type"] for r in model.neuron_table()])
    b = np.asarray(model.params["emitter"].b_pA)
    assert set(b[types == "E"].tolist()) == {10.0} and set(b[types == "PV"].tolist()) == {0.0}
    # Binomial(3200, 0.3): mean 960, sd 26; the bound is 5 sd.
    assert abs(len(model.static["adex"]["pre"]) - 960) < 130
    # Without a stochastic drive the adex run takes no seed of its own.
    spikes = np.asarray(J.simulate(model, seed=0).get("spk"))
    # 400 pA is above the E rheobase, and PV has no drive of its own.
    assert spikes[:, types == "E"].sum() > 0
    quiet = _model(_adex_raw(), dt_ms=0.1, emitter="adex")
    silent = np.asarray(J.simulate(quiet, seed=0).get("spk"))
    assert silent.sum() == 0


@pytest.mark.parametrize("change,match", [
    ({"emitter": "nope"}, "nope"),
    ({"emitter_params": {"E": {"not_a_field": 1.0}}}, "not_a_field"),
    ({"emitter_params": {"SOM": {"b_pA": 1.0}}}, "SOM"),
    ({"layer_extra": {"drive": {"SOM": 1.0}}}, "SOM"),
    ({"layer_extra": {"relative_sizes": {"SOM": 1.0}}}, "SOM"),
    ({"layer_extra": {"drive": {"E": float("nan")}}}, "drive"),
    ({"mechanism_reversal_mV": {"AMPA": 0.0, "GABAA": -80.0}}, "GABAA"),
    ({"mechanism_reversal_mV": {"AMPA": float("inf")}}, "mechanism_reversal_mV"),
])
def test_invalid_adex_declarations_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        develop(pseudogenome_from_dict(_adex_raw(**change)), seed=0)


def test_emitter_params_without_emitter_are_refused():
    with pytest.raises(ValueError, match="emitter_params"):
        develop(pseudogenome_from_dict(_raw(emitter_params={"E": {"b_pA": 1.0}})), seed=0)


def test_runtime_must_agree_with_the_declared_emitter():
    with pytest.raises(ValueError, match="adex"):
        _model(_adex_raw(), dt_ms=0.1, emitter="izhikevich")
