"""Regression and guard tests for jaxfne._construct_connectivity."""

from dataclasses import replace
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._construct_connectivity import (
    _apply_edge_sign_policy,
    _compile_connection_rules,
    _concat_edge_lists,
    _connect_merge_positions,
    _interarea_W,
)
from jaxfne.emitters import EdgeList, resolve_edge_weight


def _col(name, n, seed, *, layers=("L2/3", "L4"), dt_ms=0.5):
    cfg = (
        jtfne.Configuration()
        .runtime(duration_ms=20, dt_ms=dt_ms, seed=seed, recurrent_backend="edge_list")
        .column(name, layers=list(layers), n=n)
        .cell_types({"E": 0.7, "PV": 0.3})
        .connectivity()
        .set_emitter(family="izhikevich")
        .probes(["spikes", "V_m"])
    )
    return jtfne.construct(cfg)


def _edge_list(n_edges, *, dtype=jnp.float32, status="calibrated_test", value=0.25):
    pre = jnp.arange(n_edges, dtype=jnp.int32)
    post = (jnp.arange(n_edges, dtype=jnp.int32) + 1) % max(n_edges, 1)
    w = jnp.full((n_edges,), value, dtype=dtype)
    ri = jnp.zeros((n_edges,), dtype=jnp.int32)
    tau = jnp.full((n_edges,), 2.0, dtype=dtype)
    ds = jnp.zeros((n_edges,), dtype=jnp.int32)
    return EdgeList(
        pre=pre,
        post=post,
        weight=w,
        receptor_index=ri,
        tau_ms=tau,
        delay_steps=ds,
        source_calibration_status=status,
    )


# --- H1: connect() with magnitude_times_presynaptic_sign ----------------------


def test_connect_materializes_magnitude_times_presynaptic_sign_members():
    m0 = _col("V1", 10, 0)
    m1 = _col("V2", 8, 1)
    mags = (0.25, 0.4)
    members = []
    expected_w = []
    for m, mag in zip((m0, m1), mags):
        el = m.params["edge_list"]
        n_e = int(el.n_edges)
        assert n_e > 0
        sign = np.asarray(m.params["emitter"].sign, dtype=np.float32)
        compact = EdgeList(
            pre=el.pre,
            post=el.post,
            weight=jnp.zeros((0,), dtype=jnp.float32),
            receptor_index=el.receptor_index,
            tau_ms=el.tau_ms,
            tau_storage=el.tau_storage,
            delay_steps=el.delay_steps,
            delay_storage=el.delay_storage,
            uniform_delay_steps=el.uniform_delay_steps,
            receptor_index_storage=el.receptor_index_storage,
            mechanism_tau_table=el.mechanism_tau_table,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(mag, dtype=jnp.float32),
            source_calibration_status=el.source_calibration_status,
        )
        members.append(replace(m, params={**m.params, "edge_list": compact}))
        expected_w.append(mag * sign[np.asarray(el.pre, dtype=np.int32)])

    ens = jtfne.connect(members[0], members[1], namespace=("A", "B"))
    el_out = ens.params["edge_list"]
    actual_w = np.asarray(
        resolve_edge_weight(el_out, jnp.float32, presynaptic_sign=ens.params["emitter"].sign),
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual_w, np.concatenate(expected_w), rtol=1e-6, atol=1e-6)


# --- H2: nested ensemble cross_model ownership --------------------------------


def test_connect_nested_ensemble_rewrites_cross_model_scope_both_orders():
    m0, m1, m2 = _col("V1", 10, 0), _col("V2", 8, 1), _col("V3", 6, 2)
    r01 = dict(
        name="v1_to_v2",
        source={"model": 0, "area": "V1", "cell_type": "E"},
        target={"model": 1, "area": "V2"},
        probability=0.5,
        weight=0.3,
        sign="excitatory",
    )
    m01 = jtfne.connect(m0, m1, namespace=("A", "B"), edges=[r01])
    assert m01.cfg.metadata["ensemble"]["cross_model_edges"] > 0
    m01_conns_before = [dict(r) for r in m01.cfg.metadata["circuit"]["connections"]]

    ens_left = jtfne.connect(m01, m2, namespace=("AB", "C"))
    ens_right = jtfne.connect(m2, m01, namespace=("C", "AB"))
    # Rewriting scope for the merged ensemble must not mutate the input nested member.
    assert m01.cfg.metadata["circuit"]["connections"] == m01_conns_before
    assert any(r.get("scope") == "cross_model" for r in m01.cfg.metadata["circuit"]["connections"])

    for ens, sizes in (
        (ens_left, (m01.params["edge_list"].n_edges, m2.params["edge_list"].n_edges)),
        (ens_right, (m2.params["edge_list"].n_edges, m01.params["edge_list"].n_edges)),
    ):
        own = jtfne.ensemble_edge_ownership(ens)
        assert own["member_ranges"] == [(0, sizes[0]), (sizes[0], sizes[0] + sizes[1])]
        assert own["cross_ranges"] == []

    left_conns = ens_left.cfg.metadata["circuit"]["connections"]
    inherited = [r for r in left_conns if r.get("name") == "v1_to_v2"]
    assert len(inherited) == 1
    assert inherited[0]["scope"] == "member_ensemble"

    # Adding a new top-level cross edge must count only the new rule in cross_ranges.
    r_left = dict(
        name="ab_to_c",
        source={"model": 0, "cell_type": "E"},
        target={"model": 1, "area": "V3"},
        probability=1.0,
        weight=0.2,
        sign="excitatory",
    )
    r_right = dict(
        name="c_to_ab",
        source={"model": 0, "area": "V3", "cell_type": "E"},
        target={"model": 1},
        probability=1.0,
        weight=0.2,
        sign="excitatory",
    )
    ens_left_x = jtfne.connect(m01, m2, namespace=("AB", "C"), edges=[r_left])
    ens_right_x = jtfne.connect(m2, m01, namespace=("C", "AB"), edges=[r_right])

    for ens in (ens_left_x, ens_right_x):
        own = jtfne.ensemble_edge_ownership(ens)
        assert len(own["cross_ranges"]) == 1
        lo, hi = own["cross_ranges"][0]
        assert hi - lo == ens.cfg.metadata["ensemble"]["cross_model_edges"]
        assert hi == int(ens.params["edge_list"].n_edges)


# --- M6: _compile_connection_rules validation before skip ---------------------


def _compile_one(rule, *, dt_ms=0.5, default_seed=0, n=4):
    return _compile_connection_rules(
        [rule],
        ["V1"] * n,
        ["L4"] * n,
        ["E"] * n,
        np.ones(n, dtype=np.float32),
        n,
        jnp.float32,
        default_seed,
        dt_ms=dt_ms,
    )


@pytest.mark.parametrize(
    "bad_p",
    [True, False, np.bool_(True), np.bool_(False), -0.1, 1.1, float("nan"), float("inf"), 10**400, "bad"],
)
def test_compile_connection_rules_rejects_bad_probability(bad_p):
    with pytest.raises(ValueError, match="probability"):
        _compile_one({"name": "r", "source": {}, "target": {}, "probability": bad_p})
    with pytest.raises(ValueError, match="probability"):
        _compile_one(
            {"name": "r", "source": {"area": "NONE"}, "target": {}, "probability": bad_p}
        )


@pytest.mark.parametrize(
    "bad_w",
    [True, False, np.bool_(True), np.bool_(False), float("nan"), float("inf"), 10**400, "bad"],
)
def test_compile_connection_rules_rejects_bad_weight(bad_w):
    with pytest.raises(ValueError, match="weight"):
        _compile_one({"name": "r", "source": {}, "target": {}, "weight": bad_w})
    with pytest.raises(ValueError, match="weight"):
        _compile_one(
            {"name": "r", "source": {}, "target": {}, "probability": 0.0, "weight": bad_w}
        )
    with pytest.raises(ValueError, match="weight"):
        _compile_one(
            {"name": "r", "source": {"area": "NONE"}, "target": {}, "weight": bad_w}
        )


@pytest.mark.parametrize(
    "bad_delay",
    [-1.0, float("nan"), float("inf"), 0.01, True, np.bool_(True), np.bool_(False), 10**400, "bad"],
)
def test_compile_connection_rules_validates_delay_before_skip(bad_delay):
    # Empty selector
    with pytest.raises(ValueError):
        _compile_one({"name": "r", "source": {"area": "NONE"}, "target": {}, "delay_ms": bad_delay})
    # Zero probability
    with pytest.raises(ValueError):
        _compile_one({"name": "r", "source": {}, "target": {}, "probability": 0.0, "delay_ms": bad_delay})


# --- M7: density fallback multiedge warning -----------------------------------


def test_compile_connection_rules_density_fallback_warns_multiedges(monkeypatch):
    import jaxfne._construct_connectivity as mod

    monkeypatch.setattr(mod, "_CONNECTIONS_EXACT_PRODUCT_CAP", 4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _compile_one({"name": "big", "source": {}, "target": {}, "probability": 0.5, "sampling": "density"})
    msgs = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert any("multiedge" in m.lower() or "replacement" in m.lower() or "duplicate" in m.lower() for m in msgs)


# --- M13: _concat_edge_lists dtype cast & calibration reconciliation ----------


def test_concat_edge_lists_casts_weight_dtype():
    a = _edge_list(2, dtype=jnp.float16, status="cal_a", value=0.5)
    b = _edge_list(2, dtype=jnp.float32, status="cal_a", value=0.25)
    out = _concat_edge_lists(a, b)
    assert out.weight.dtype == jnp.float16
    np.testing.assert_allclose(np.asarray(out.weight), [0.5, 0.5, 0.25, 0.25])


def test_concat_edge_lists_reconciles_calibration_status():
    e_a = _edge_list(0, status="default_a")
    e_b = _edge_list(0, status="default_b")
    n_a = _edge_list(2, status="cal_a")
    n_b_same = _edge_list(2, status="cal_a")
    n_b_diff = _edge_list(2, status="cal_b")

    assert _concat_edge_lists(e_a, n_b_diff).source_calibration_status == "cal_b"
    assert _concat_edge_lists(n_a, e_b).source_calibration_status == "cal_a"
    assert _concat_edge_lists(n_a, n_b_same).source_calibration_status == "cal_a"
    assert _concat_edge_lists(n_a, n_b_diff).source_calibration_status == "mixed_uncalibrated_proxy"
    assert _concat_edge_lists(e_a, e_b).source_calibration_status == "default_a"


# --- Safe LOW guards ----------------------------------------------------------


@pytest.mark.parametrize("bad_sign", ["bogus", "", 123])
def test_apply_edge_sign_policy_rejects_unknown_sign(bad_sign):
    with pytest.raises(ValueError, match="sign"):
        _apply_edge_sign_policy(bad_sign, np.array([1.0]), np.array([0]), np.array([1.0]))


def test_apply_edge_sign_policy_valid_values():
    sign_int = np.array([1.0, -1.0])
    pre = np.array([0, 1])
    mag = np.array([-2.0, 3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy("excitatory", mag, pre, sign_int), [2.0, 3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy("inhibitory", mag, pre, sign_int), [-2.0, -3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy("signed", mag, pre, sign_int), [2.0, -3.0])
    np.testing.assert_array_equal(_apply_edge_sign_policy(None, mag, pre, sign_int), [2.0, -3.0])


def test_connect_merge_positions_rejects_invalid_layout():
    m0, m1 = _col("V1", 4, 0), _col("V2", 4, 1)
    with pytest.raises(ValueError, match="layout"):
        _connect_merge_positions((m0, m1), "vertical", jnp.float32)


def test_interarea_w_guards():
    area = ["V1"] * 4 + ["V4"] * 4
    layer = ["L2"] * 2 + ["L4"] * 2 + ["L4"] * 2 + ["L5"] * 2
    cell = ["E"] * 8
    base_args = (area, layer, cell, 8, jnp.float32, 0)

    with pytest.raises(ValueError, match="duplicate"):
        _interarea_W(
            {"source_area": "V1", "target_area": "V4", "layer_to_layer_map": [("L2", "L4"), ("L2", "L5")]},
            *base_args,
        )
    for bad_p in (True, np.bool_(True), np.bool_(False), -0.1, 1.5, float("nan"), float("inf"), 10**400):
        with pytest.raises(ValueError):
            _interarea_W({"p_feedforward": bad_p}, *base_args)
        with pytest.raises(ValueError):
            _interarea_W({"p_feedback": bad_p}, *base_args)
    for bad_range in (
        (),
        [],
        False,
        0,
        "12",
        b"12",
        {1: 2, 3: 4},
        (1.0,),
        (2.0, 1.0),
        (0.0, float("inf")),
        (0.0, 10**400),
        (True, 1.0),
        (np.bool_(False), 1.0),
    ):
        with pytest.raises(ValueError):
            _interarea_W({"feedforward_weight_range": bad_range}, *base_args)
        with pytest.raises(ValueError):
            _interarea_W({"feedback_weight_range": bad_range}, *base_args)
    with pytest.raises(ValueError, match="seed"):
        _interarea_W({"seed": -1}, *base_args)
    with pytest.raises(ValueError, match="seed"):
        _interarea_W({}, area, layer, cell, 8, jnp.float32, -1)
    with pytest.raises(ValueError, match="seed"):
        _interarea_W({}, area, layer, cell, 8, jnp.float32, True)


@pytest.mark.parametrize("bad_seed", [-1, True, np.bool_(True), np.bool_(False)])
def test_compile_connection_rules_rejects_negative_or_bool_seed(bad_seed):
    with pytest.raises(ValueError, match="seed"):
        _compile_one({"name": "r", "source": {}, "target": {}}, default_seed=bad_seed)
    with pytest.raises(ValueError, match="seed"):
        _compile_one({"name": "r", "source": {}, "target": {}, "seed": bad_seed}, default_seed=0)


def test_connect_column_height_mm_none_handled():
    m0 = _col("V1", 6, 0)
    m1 = _col("V2", 6, 1)
    m0_h = replace(m0, params={**m0.params, "column_height_mm": 2.0})
    m1_none = replace(m1, params={**m1.params, "column_height_mm": None})
    with pytest.raises(ValueError, match="refusing to merge laminar"):
        jtfne.connect(m0_h, m1_none, namespace=("A", "B"))

    m0_none = replace(m0, params={**m0.params, "column_height_mm": None})
    ens = jtfne.connect(m0_none, m1_none, namespace=("A", "B"))
    assert "column_height_mm" not in ens.params


_SCALAR_GUARD_MATRIX = (
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    10**400,
    1 + 2j,
    np.array(1 + 2j),
    b"12",
    bytearray(b"12"),
    np.str_("0.5"),
    np.array("0.5"),
    np.bytes_(b"0.5"),
    np.array(b"0.5"),
    np.array(True, dtype=object),
    np.array("0.5", dtype=object),
    np.array([1.0]),
    np.array([True]),
    np.array(["0.5"]),
    np.array([b"0.5"]),
)


@pytest.mark.parametrize("bad", _SCALAR_GUARD_MATRIX)
def test_require_finite_prob_and_real_reject_scalar_matrix(bad):
    from jaxfne._construct_connectivity import _require_finite_prob, _require_finite_real

    with pytest.raises(ValueError, match="probability"):
        _require_finite_prob(bad, "probability")
    with pytest.raises(ValueError, match="weight"):
        _require_finite_real(bad, "weight")
