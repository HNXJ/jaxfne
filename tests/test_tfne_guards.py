"""Focused guard tests for TFNE lexing, normalization, resolution, and bridges."""

from __future__ import annotations

import math

import pytest

from jaxfne.tfne import (
    Cross,
    Ordered,
    Project,
    TFNEAmbiguousExpansion,
    TFNEError,
    TFNEInvalidProportion,
    TFNEMissingPolicy,
    TFNEProjectionRedundant,
    _allocate_counts,
    _validate_geometry_body,
    compose_delay_metadata,
    normalize,
    parse,
    realize,
    resolve,
    to_configuration,
    to_neuronal_tensor,
)


# --------------------------------------------------------------------------- #
# H1: implicit leaves and N-less objects must not raise UnboundLocalError
# --------------------------------------------------------------------------- #


def test_h1_implicit_and_nless_objects_resolve_without_unbound_local():
    prog = parse("A := [C = {E}];\nx : A O B : y\n")
    explicit = resolve(prog)
    assert explicit.nodes["A"].counts == {"E": 1}
    assert explicit.nodes["A"].proportions == {"E": 1.0}
    assert explicit.nodes["B"].counts == {"cell": 1}
    assert explicit.nodes["B"].proportions == {"cell": 1.0}


# --------------------------------------------------------------------------- #
# H2: scientific notation lexing and normalize -> parse round-trip
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "lit, expected",
    [
        ("1e-5", 1e-5),
        ("1E-5", 1e-5),
        ("1e+6", 1e6),
        ("2.5e-3", 2.5e-3),
        ("-3.5e-4", -3.5e-4),
        ("4e2", 400.0),
    ],
)
def test_h2_scientific_notation_lexes_and_round_trips(lit, expected):
    src = (
        f"O[k] := [direction = >; mechanism = AMPA; weight = {lit}];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\n"
        "x : A O[k] B : y\n"
    )
    prog = parse(src)
    assert prog.rules["k"].params["weight"] == pytest.approx(expected)
    nf = normalize(prog)
    replayed = parse(nf)
    assert replayed.rules["k"].params["weight"] == pytest.approx(expected)
    assert normalize(replayed) == nf


@pytest.mark.parametrize("bad", ["1e", "1e+", "1e-", "1E", "-2e", "-2e+", "-2e-"])
def test_h2_malformed_exponent_rejected(bad):
    src = f"O[k] := [direction = >; weight = {bad}];\nx : A : y\n"
    with pytest.raises(TFNEError):
        parse(src)


# --------------------------------------------------------------------------- #
# H3: _emit_expr preserves precedence and associativity on normalize -> parse
# --------------------------------------------------------------------------- #


def test_h3_emit_expr_preserves_right_nested_ordered_and_project():
    p_ord = parse(
        "O[k] := [direction = >; mechanism = AMPA];\n"
        "O[j] := [direction = >; mechanism = AMPA];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A O[k] (B O[j] C) : y\n"
    )
    assert isinstance(p_ord.system.body, Ordered)
    assert isinstance(p_ord.system.body.right, Ordered)
    nf_ord = normalize(p_ord)
    re_ord = parse(nf_ord)
    assert isinstance(re_ord.system.body, Ordered)
    assert isinstance(re_ord.system.body.right, Ordered)
    assert re_ord.system.body.rule == "k"
    assert re_ord.system.body.right.rule == "j"
    assert normalize(re_ord) == nf_ord

    p_proj = parse(
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : (A O B) > C : y\n"
    )
    assert isinstance(p_proj.system.body, Project)
    assert isinstance(p_proj.system.body.left, Ordered)
    nf_proj = normalize(p_proj)
    re_proj = parse(nf_proj)
    assert isinstance(re_proj.system.body, Project)
    assert isinstance(re_proj.system.body.left, Ordered)
    assert normalize(re_proj) == nf_proj

    p_proj_r = parse(
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A > (B X C) : y\n"
    )
    assert isinstance(p_proj_r.system.body, Project)
    assert isinstance(p_proj_r.system.body.right, Cross)
    nf_proj_r = normalize(p_proj_r)
    re_proj_r = parse(nf_proj_r)
    assert isinstance(re_proj_r.system.body, Project)
    assert isinstance(re_proj_r.system.body.right, Cross)
    assert normalize(re_proj_r) == nf_proj_r


def test_h3_cross_parens_still_refused_by_s11():
    src = (
        "X[k] := [direction = <>; mechanism = AMPA];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A X[k] (B X[k] C) : y\n"
    )
    p = parse(src)
    assert isinstance(p.system.body, Cross)
    assert isinstance(p.system.body.right, Cross)
    nf = normalize(p)
    re_p = parse(nf)
    assert isinstance(re_p.system.body, Cross)
    assert isinstance(re_p.system.body.right, Cross)
    with pytest.raises(TFNEAmbiguousExpansion, match="E_AMBIGUOUS_EXPANSION"):
        resolve(re_p)


# --------------------------------------------------------------------------- #
# H4: to_configuration separates distinct (mechanism, tau_ms) pairs
# --------------------------------------------------------------------------- #


def test_h4_to_configuration_distinguishes_custom_mechanism_tau_ms():
    src = (
        "O[r1] := [direction = >; mechanism = CUSTOM; tau_ms = 2.0; weight = 0.5];\n"
        "O[r2] := [direction = >; mechanism = CUSTOM; tau_ms = 8.0; weight = 0.5];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\nC := [C = {E}; N = 1];\n"
        "x : A O[r1] B O[r2] C : y\n"
    )
    prog = parse(src)
    exp = resolve(prog)
    real = realize(exp, prog, seed=0)
    cfg = to_configuration(real, duration_ms=10.0, dt_ms=0.1)
    mechs = {m["name"]: m["params"]["tau_ms"] for m in cfg.metadata["circuit"]["mechanisms"]}
    conns = cfg.metadata["circuit"]["connections"]
    assert len(mechs) == 2
    assert set(mechs.values()) == {2.0, 8.0}
    conn_taus = {mechs[c["mechanism"]] for c in conns}
    assert conn_taus == {2.0, 8.0}


# --------------------------------------------------------------------------- #
# M1: _allocate_counts / _object_props validation
# --------------------------------------------------------------------------- #


def test_m1_duplicate_c_members_rejected():
    with pytest.raises(TFNEInvalidProportion, match="duplicate"):
        resolve(parse("A := [C = {E, E}; N = 2];\nx : A : y\n"))


def test_m1_negative_and_zero_map_counts_rejected():
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E, PV}; N = {E: -1, PV: 2}];\nx : A : y\n"))
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E, PV}; N = {E: 0, PV: 0}];\nx : A : y\n"))


def test_m1_missing_proportion_member_raises_typed_error():
    with pytest.raises((TFNEInvalidProportion, TFNEMissingPolicy)):
        _allocate_counts(["E", "PV"], {"E": 1.0}, 4, "A")
    with pytest.raises((TFNEInvalidProportion, TFNEMissingPolicy)):
        _allocate_counts(["E", "PV"], {"E": 1.0}, {"E": 2, "PV": 2}, "A")


@pytest.mark.parametrize("bad_n", [True, False, 1.5, float("inf"), float("nan")])
def test_m1_bad_scalar_and_map_n_rejected(bad_n):
    with pytest.raises(TFNEInvalidProportion):
        _allocate_counts(["E"], None, bad_n, "A")
    with pytest.raises(TFNEInvalidProportion):
        _allocate_counts(["E"], None, {"E": bad_n}, "A")


def test_m1_object_props_rejects_non_integral_n():
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E}; N = 2.5];\nx : A : y\n"))
    with pytest.raises(TFNEInvalidProportion):
        resolve(parse("A := [C = {E}; N = {E: 2.5}];\nx : A : y\n"))


# --------------------------------------------------------------------------- #
# M2: to_neuronal_tensor handles x_range tuple, surfaces errors, checks conflict
# --------------------------------------------------------------------------- #


def test_m2_to_neuronal_tensor_preserves_range_and_checks_conflicts():
    # Build an ExplicitModel with a tuple x_range directly (matching _tfne_geometry_domains).
    base = resolve(parse("L1 := [C = {E}; N = 2];\nV1 := L1;\nx : V1 : y\n"))
    base.nodes["V1.L1"].geometry = {"x_range": (0.1, 0.9), "z0": 0.2, "z1": 0.6}
    tensor = to_neuronal_tensor(base)
    geo = tensor.areas[0].layers[0].geometry
    assert geo.x_range == (0.1, 0.9)
    assert geo.z_range == (0.2, 0.6)

    # Invalid geometry must raise TFNEError instead of silently falling back.
    bad = resolve(parse("L1 := [C = {E}; N = 2];\nV1 := L1;\nx : V1 : y\n"))
    bad.nodes["V1.L1"].geometry = {"x_range": ("bad", "val")}
    with pytest.raises(TFNEError):
        to_neuronal_tensor(bad)

    # Conflicting geometry across leaves in the same layer must raise TFNEError.
    conflict = resolve(
        parse(
            "L1 := [C = {E}; N = 1; G = [x0 = 0.0; x1 = 0.5]];\n"
            "L2 := [C = {E}; N = 1; G = [x0 = 0.5; x1 = 1.0]];\n"
            "V1 := {L1; L2};\nx : V1 : y\n"
        )
    )
    with pytest.raises(TFNEError, match="E_GEOMETRY_AMBIGUOUS"):
        to_neuronal_tensor(conflict)

    # Conflicting distribution across leaves in the same layer must raise TFNEError.
    dist_conflict = resolve(
        parse(
            "L1 := [C = {E}; N = 1; G = [distribution = uniform_random]];\n"
            "L2 := [C = {E}; N = 1; G = [distribution = grid]];\n"
            "V1 := {L1; L2};\nx : V1 : y\n"
        )
    )
    with pytest.raises(TFNEError, match="E_GEOMETRY_AMBIGUOUS"):
        to_neuronal_tensor(dist_conflict)


# --------------------------------------------------------------------------- #
# M3: to_neuronal_tensor restricts member-path scopes to selected cell type
# --------------------------------------------------------------------------- #


def test_m3_to_neuronal_tensor_member_path_restricts_cell_type():
    src = (
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 4];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 4];\n"
        "x : A[E] > B[PV] : y\n"
    )
    tensor = to_neuronal_tensor(resolve(parse(src)))
    conns = list(tensor.area_connections)
    assert len(conns) == 1
    assert conns[0].source_neuron_type == "E"
    assert conns[0].target_neuron_type == "PV"


# Note: M4 (refusing ruledef.kind != kind) is deferred because existing
# tests/test_tfne_algebra.py:1112-1123 invokes O[k] in X[k] position.


# --------------------------------------------------------------------------- #
# M5: _replicate_instance shares guards and PrefixApply preserves frontiers
# --------------------------------------------------------------------------- #


def test_m5_replicate_special_missing_base_raises_tfne_error():
    src = "S := MISSING[k];\nV := S^2;\nx : V : y\n"
    with pytest.raises(TFNEError, match="undefined"):
        resolve(parse(src))


def test_m5_prefix_apply_preserves_composite_frontiers():
    src = (
        "O[k] := [direction = >; mechanism = AMPA; weight = 0.5];\n"
        "A := [C = {E}; N = 1];\nB := [C = {E}; N = 1];\n"
        "SEG := A O B;\n"
        "V := O[k](SEG^2);\n"
        "x : V : y\n"
    )
    exp = resolve(parse(src))
    assert len(exp.relations) == 1
    rel = exp.relations[0]
    assert rel.pre_scopes == ("V.SEG.1.B",)
    assert rel.post_scopes == ("V.SEG.2.A",)


# --------------------------------------------------------------------------- #
# M6: projection redundancy catches member-path selections
# --------------------------------------------------------------------------- #


def test_m6_redundant_member_selection_projection_caught():
    src = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A O[k] B; A[E] > B[E]};\n"
        "x : V : y\n"
    )
    with pytest.raises(TFNEProjectionRedundant, match="E_PROJECTION_REDUNDANT"):
        resolve(parse(src))

    # Same member route generated by rule and bare projection must be refused.
    same_member = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A; B; A[E] O[k] B[E]; A[E] > B[E]};\n"
        "x : V : y\n"
    )
    with pytest.raises(TFNEProjectionRedundant, match="E_PROJECTION_REDUNDANT"):
        resolve(parse(same_member))

    # Member rule with coarser whole-leaf bare projection still overlaps.
    coarser = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A; B; A[E] O[k] B[E]; A > B};\n"
        "x : V : y\n"
    )
    with pytest.raises(TFNEProjectionRedundant, match="E_PROJECTION_REDUNDANT"):
        resolve(parse(coarser))


def test_m6_disjoint_member_selection_projection_allowed():
    src = (
        "O[k] := [direction = >];\n"
        "A := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "B := [C = {E, PV}; P = {E: 0.5, PV: 0.5}; N = 2];\n"
        "V := {A; B; A[E] O[k] B[E]; A[PV] > B[PV]};\n"
        "x : V : y\n"
    )
    exp = resolve(parse(src))
    assert len(exp.relations) == 2


def test_m1_programmatic_bool_or_nonreal_proportion_rejected():
    from jaxfne.tfne import ObjDef, Program, System

    for bad_p in (True, False, "0.5"):
        prog = Program(
            defs={"A": ObjDef(name="A", kind="props", body={"C": {"set": ["E"]}, "P": {"map": {"E": bad_p}}, "N": 2})},
            rules={},
            system=System(x=None, x_type=None, body=parse("x : A : y").system.body, y=None, y_type=None),
        )
        with pytest.raises(TFNEInvalidProportion):
            resolve(prog)


# --------------------------------------------------------------------------- #
# M7: cyclic object definitions raise TFNEError instead of RecursionError
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "src",
    [
        "A := B;\nB := A;\nx : A : y\n",
        "A := A;\nx : A : y\n",
        "A := A^2;\nx : A : y\n",
    ],
)
def test_m7_cyclic_object_definitions_raise_tfne_error(src):
    with pytest.raises(TFNEError, match="[Cc]yclic"):
        resolve(parse(src))


# --------------------------------------------------------------------------- #
# Safe LOW checks
# --------------------------------------------------------------------------- #


def test_low_delay_bool_rejected():
    from jaxfne.tfne import _validate_tfne_delay_ms

    with pytest.raises(TFNEError, match="E_DELAY_OUT_OF_RANGE"):
        _validate_tfne_delay_ms("k", True)
    with pytest.raises(TFNEError, match="E_DELAY_OUT_OF_RANGE"):
        _validate_tfne_delay_ms("k", False)


@pytest.mark.parametrize("bad_prob", [True, False, {"a": 1}, "bad"])
def test_low_rule_connection_params_probability_rejected(bad_prob):
    from jaxfne.tfne import _rule_connection_params

    with pytest.raises(TFNEError):
        _rule_connection_params({"probability": bad_prob}, "k")


@pytest.mark.parametrize(
    "geo",
    [
        {"x_range": "01"},
        {"x_range": (0.1, 0.5, 0.9)},
        {"x_range": (0.1,)},
        {"x_range": (False, True)},
        {"x0": False, "x1": 1.0},
        {"x0": 0.0, "x1": True},
    ],
)
def test_low_validate_geometry_body_rejects_bad_types(geo):
    with pytest.raises(TFNEInvalidProportion):
        _validate_geometry_body("L1", geo)


def test_low_compose_delay_metadata_validates_keys_and_numbers():
    # Mismatched keys
    with pytest.raises(TFNEError):
        compose_delay_metadata([{"declared_ms": {"r0": 1.0}, "realized_steps": {}, "dt_ms": 0.1}])
    # Non-positive / non-finite / bool dt_ms
    for bad_dt in (0.0, -0.1, math.nan, math.inf, True):
        with pytest.raises(TFNEError):
            compose_delay_metadata([{"declared_ms": {}, "realized_steps": {}, "dt_ms": bad_dt}])
    # Negative / non-finite / bool ms
    for bad_ms in (-1.0, math.nan, math.inf, True):
        with pytest.raises(TFNEError):
            compose_delay_metadata(
                [{"declared_ms": {"r0": bad_ms}, "realized_steps": {"r0": 1}, "dt_ms": 0.1}]
            )
