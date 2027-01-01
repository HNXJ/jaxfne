"""Regression tests for compact weight_storage sibling bugs."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._edge_class_storage import (
    audit_edge_list_storage,
    weight_matches_presynaptic_sign_magnitude,
    weight_matches_sign_receptor_magnitude,
)
from jaxfne._model import Model
from jaxfne._model_tune import CANDIDATE_BATCH_STATUS, _candidate_state_evidence
from jaxfne.emitters import (
    EdgeList,
    _izhikevich_event_edges_fingerprint,
    resolve_edge_weight,
)
from jaxfne.protocol_e_integration.e1_execution import build_e1_configuration
from jaxfne.protocol_e_integration.e2_execution import hierarchy_fingerprint


def _small_edge_model(
    *,
    weight_storage: str = "magnitude_times_presynaptic_sign_table",
    n: int = 8,
    seed: int = 1,
    magnitude: float = 0.05,
    table: tuple[float, ...] = (0.04, 0.06),
) -> Model:
    cfg = (
        jtfne.Configuration()
        .runtime(seed=seed, dtype="float32", duration_ms=10.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="c", layers=["L4"], n=n)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    model = jtfne.construct(cfg)
    emitter = model.params["emitter"]
    sign = np.asarray(emitter.sign, dtype=np.float32)

    pre = np.array([i for i in range(n)], dtype=np.int32)
    post = np.array([(i + 1) % n for i in range(n)], dtype=np.int32)
    ri = np.where(sign[pre] > 0, 0, 1).astype(np.uint8)
    base_edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray(table, dtype=jnp.float32),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "sign_from_receptor":
        edges = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    elif weight_storage == "per_edge":
        tmp = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(magnitude, dtype=jnp.float32),
        )
        w = resolve_edge_weight(tmp, jnp.float32, presynaptic_sign=emitter.sign)
        edges = replace(
            base_edges,
            weight=w,
            weight_storage="per_edge",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=None,
        )
    else:
        raise ValueError(f"Unknown weight_storage: {weight_storage!r}")

    params = dict(model.params)
    params["edge_list"] = edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


def _to_per_edge_weights_only(model: Model) -> Model:
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    resolved = resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=emitter.sign)
    new_edges = replace(
        edges,
        weight=resolved,
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    params = dict(model.params)
    params["edge_list"] = new_edges
    return Model(cfg=model.cfg, params=params, static=dict(model.static))


# ---------------------------------------------------------------------------
# 1. jaxfne/optim/optax_loops.py: _tune_matrix_agsdr_optax compact edge_list
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_optax_matrix_loop_resolves_and_updates_compact_edge_list(monkeypatch, weight_storage):
    optax = pytest.importorskip("optax")
    from jaxfne import core as jcore
    from jaxfne.core import MatrixParameterSpec
    from jaxfne.optim.core import _resolve_optimizer
    from jaxfne.optim.optax_loops import _tune_matrix_agsdr_optax

    # Build a 2-neuron dense model (W0 size == 4) to pass the initial placeholder check.
    cfg = (
        jtfne.Configuration()
        .runtime(seed=0, dtype="float32", duration_ms=5.0, dt_ms=0.5, recurrent_backend="dense")
        .column(name="c", layers=["L4"], n=2)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    dense_model = jtfne.construct(cfg)
    emitter0 = dense_model.params["emitter"]
    sign0 = np.asarray(emitter0.sign, dtype=np.float32)

    pre = np.array([0, 0, 1, 1], dtype=np.int32)
    post = np.array([0, 1, 0, 1], dtype=np.int32)
    ri = np.where(sign0[pre] > 0, 0, 1).astype(np.uint8)
    base_edges = EdgeList(
        pre=jnp.asarray(pre, dtype=jnp.int32),
        post=jnp.asarray(post, dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jnp.float32),
        receptor_index=jnp.asarray(ri, dtype=jnp.uint8),
        tau_ms=jnp.zeros((0,), dtype=jnp.float32),
        delay_steps=jnp.zeros((0,), dtype=jnp.int32),
        tau_storage="sign_from_receptor",
        delay_storage="uniform_zero",
        uniform_delay_steps=0,
        receptor_index_storage="per_edge_uint8",
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        compact_edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray([0.04, 0.06], dtype=jnp.float32),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        compact_edges = replace(
            base_edges,
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(0.05, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )
    else:
        compact_edges = replace(
            base_edges,
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(0.05, dtype=jnp.float32),
            mechanism_weight_magnitude_table=None,
        )

    expected_init_w = np.asarray(
        resolve_edge_weight(compact_edges, jnp.float32, presynaptic_sign=emitter0.sign),
        dtype=np.float32,
    )
    ph_emitter = replace(emitter0, W=jnp.zeros((0, 0), dtype=jnp.float32))
    ph_model = Model(
        cfg=dense_model.cfg.runtime(recurrent_backend="edge_list"),
        params={**dense_model.params, "emitter": ph_emitter, "edge_list": compact_edges},
        static=dict(dense_model.static),
    )

    seen_inner_edges: list[EdgeList] = []

    orig_model_with_params = jcore._model_with_parameters
    orig_simulate = Model.simulate

    def _fake_model_with_params(m, scalars, specs):
        _ = orig_model_with_params
        return ph_model

    def _capture_simulate(self, sim, *args, **kwargs):
        if "edge_list" in self.params:
            seen_inner_edges.append(self.params["edge_list"])
        return orig_simulate(self, sim, *args, **kwargs)

    monkeypatch.setattr(jcore, "_model_with_parameters", _fake_model_with_params)
    monkeypatch.setattr(Model, "simulate", _capture_simulate)

    # Ensure W0 entries are non-zero so scale bounds [0.5, 2.0] span a non-degenerate range.
    nonzero_W = jnp.asarray([[0.2, 0.2], [-0.2, -0.2]], dtype=jnp.float32)
    dense_model = Model(
        cfg=dense_model.cfg,
        params={**dense_model.params, "emitter": replace(emitter0, W=nonzero_W)},
        static=dict(dense_model.static),
    )

    param_specs = {"W_scale": MatrixParameterSpec(mask="all", bounds=(0.5, 2.0))}
    obj = jtfne.rate_targets(groups={"all": [0, 1]}, targets_hz={"all": 20.0})
    sim = jtfne.Simulation(duration_ms=5.0, dt_ms=0.5, seed=0)
    spec = _resolve_optimizer("AGSDR")

    result = _tune_matrix_agsdr_optax(
        model=dense_model,
        objective=obj,
        parameters=param_specs,
        param_specs=param_specs,
        scalar_bounds={"W_scale": (0.5, 2.0)},
        inner_optimizer=optax.adam(0.02),
        inner_steps=2,
        inner_objective=None,
        spec=spec,
        generations=1,
        population_size=1,
        seed=3,
        strict=False,
        simulation=sim,
        base_report={},
    )

    fallbacks = result.summary["fallback_counts"]
    assert fallbacks["candidate_refinement_failed"] == 0
    assert fallbacks["inner_loop_step_failed"] == 0
    assert seen_inner_edges, "inner loop should have run simulate() on edge_list"

    out_edges = result.model.params["edge_list"]
    assert out_edges.weight_storage == "per_edge"
    assert out_edges.weight_magnitude is None
    assert out_edges.mechanism_weight_magnitude_table is None
    assert tuple(np.asarray(out_edges.weight).shape) == (4,)
    assert out_edges.tau_storage == "sign_from_receptor"
    assert out_edges.delay_storage == "uniform_zero"
    assert out_edges.receptor_index_storage == "per_edge_uint8"
    assert np.all(np.isfinite(np.asarray(out_edges.weight)))
    assert not np.array_equal(np.asarray(out_edges.weight), expected_init_w)


# ---------------------------------------------------------------------------
# 2. jaxfne/protocol_e_integration/e2_execution.py: hierarchy_fingerprint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_hierarchy_fingerprint_matches_per_edge_for_compact_weights(weight_storage):
    base = jtfne.construct(build_e1_configuration())
    emitter = base.params["emitter"]
    edges = base.params["edge_list"]
    sign = np.asarray(emitter.sign, dtype=np.float32)
    n_edges = int(edges.n_edges)

    if weight_storage == "magnitude_times_presynaptic_sign_table":
        compact_edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=None,
            mechanism_weight_magnitude_table=jnp.asarray([0.03, 0.05], dtype=edges.weight.dtype),
        )
    elif weight_storage == "magnitude_times_presynaptic_sign_scalar":
        compact_edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            weight_storage="magnitude_times_presynaptic_sign",
            weight_magnitude=jnp.asarray(0.03, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )
    else:
        ri = np.where(sign[np.asarray(edges.pre, dtype=np.int32)] > 0, 0, 1).astype(np.int32)
        compact_edges = replace(
            edges,
            weight=jnp.zeros((0,), dtype=edges.weight.dtype),
            receptor_index=jnp.asarray(ri, dtype=jnp.int32),
            weight_storage="sign_from_receptor",
            weight_magnitude=jnp.asarray(0.03, dtype=edges.weight.dtype),
            mechanism_weight_magnitude_table=None,
        )

    compact_model = Model(
        cfg=base.cfg,
        params={**base.params, "edge_list": compact_edges},
        static=dict(base.static),
    )
    per_edge_model = _to_per_edge_weights_only(compact_model)
    assert int(per_edge_model.params["edge_list"].weight.shape[0]) == n_edges

    fp_compact = hierarchy_fingerprint(compact_model)
    fp_per_edge = hierarchy_fingerprint(per_edge_model)
    assert fp_compact == fp_per_edge


# ---------------------------------------------------------------------------
# 3. jaxfne/emitters.py: _izhikevich_event_edges_fingerprint fail-closed
# ---------------------------------------------------------------------------


def test_event_edges_fingerprint_raises_when_sign_from_receptor_magnitude_missing():
    model = _small_edge_model(weight_storage="sign_from_receptor")
    bad_edges = replace(model.params["edge_list"], weight_magnitude=None)
    with pytest.raises(ValueError, match="weight_magnitude"):
        _izhikevich_event_edges_fingerprint(bad_edges, 8, jnp.float32, 0.5)


def test_event_edges_fingerprint_raises_when_presynaptic_sign_magnitudes_missing():
    model = _small_edge_model(weight_storage="magnitude_times_presynaptic_sign_scalar")
    bad_edges = replace(
        model.params["edge_list"],
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    with pytest.raises(ValueError, match="weight_magnitude"):
        _izhikevich_event_edges_fingerprint(bad_edges, 8, jnp.float32, 0.5)


# ---------------------------------------------------------------------------
# 4. jaxfne/util.py: validate_model and model_diff on compact weight_storage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_validate_model_clean_compact_models(weight_storage):
    model = _small_edge_model(weight_storage=weight_storage)
    assert jtfne.validate_model(model) == []


def test_validate_model_flags_nonfinite_compact_magnitudes():
    m_table = _small_edge_model(weight_storage="magnitude_times_presynaptic_sign_table")
    bad_table = replace(
        m_table.params["edge_list"],
        mechanism_weight_magnitude_table=jnp.asarray([float("nan"), 0.06], dtype=jnp.float32),
    )
    m_bad_table = Model(
        cfg=m_table.cfg, params={**m_table.params, "edge_list": bad_table}, static=dict(m_table.static)
    )
    assert any("non-finite" in w for w in jtfne.validate_model(m_bad_table))

    m_scalar = _small_edge_model(weight_storage="magnitude_times_presynaptic_sign_scalar")
    bad_scalar = replace(
        m_scalar.params["edge_list"],
        weight_magnitude=jnp.asarray(float("inf"), dtype=jnp.float32),
    )
    m_bad_scalar = Model(
        cfg=m_scalar.cfg, params={**m_scalar.params, "edge_list": bad_scalar}, static=dict(m_scalar.static)
    )
    assert any("non-finite" in w for w in jtfne.validate_model(m_bad_scalar))

    m_sfr = _small_edge_model(weight_storage="sign_from_receptor")
    bad_sfr = replace(
        m_sfr.params["edge_list"],
        weight_magnitude=jnp.asarray(float("nan"), dtype=jnp.float32),
    )
    m_bad_sfr = Model(
        cfg=m_sfr.cfg, params={**m_sfr.params, "edge_list": bad_sfr}, static=dict(m_sfr.static)
    )
    assert any("non-finite" in w for w in jtfne.validate_model(m_bad_sfr))


def test_validate_model_flags_missing_compact_magnitude_metadata():
    m_sfr = _small_edge_model(weight_storage="sign_from_receptor")
    bad_sfr = replace(m_sfr.params["edge_list"], weight_magnitude=None)
    m_bad_sfr = Model(
        cfg=m_sfr.cfg, params={**m_sfr.params, "edge_list": bad_sfr}, static=dict(m_sfr.static)
    )
    assert jtfne.validate_model(m_bad_sfr)

    m_ps = _small_edge_model(weight_storage="magnitude_times_presynaptic_sign_scalar")
    bad_ps = replace(
        m_ps.params["edge_list"],
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )
    m_bad_ps = Model(
        cfg=m_ps.cfg, params={**m_ps.params, "edge_list": bad_ps}, static=dict(m_ps.static)
    )
    assert jtfne.validate_model(m_bad_ps)


@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_model_diff_handles_compact_weights_without_nan(weight_storage):
    # Use unequal E/PV counts so resolved mean edge weight is strictly non-zero.
    model = _small_edge_model(weight_storage=weight_storage, magnitude=0.05, table=(0.04, 0.08))
    assert jtfne.model_diff(model, model) == {}

    pe_model = _to_per_edge_weights_only(model)
    assert jtfne.model_diff(model, pe_model) == {}

    if weight_storage == "magnitude_times_presynaptic_sign_table":
        scaled_edges = replace(
            model.params["edge_list"],
            mechanism_weight_magnitude_table=jnp.asarray([0.20, 0.08], dtype=jnp.float32),
        )
    else:
        scaled_edges = replace(
            model.params["edge_list"],
            weight_magnitude=jnp.asarray(0.20, dtype=jnp.float32),
        )
    other = Model(
        cfg=model.cfg, params={**model.params, "edge_list": scaled_edges}, static=dict(model.static)
    )
    if weight_storage == "magnitude_times_presynaptic_sign_table":
        diff = jtfne.model_diff(model, other)
        assert "mean_edge_weight" in diff
        assert np.all(np.isfinite(diff["mean_edge_weight"]))
    else:
        # With balanced E/PV counts, mean is 0 for both scales; check non-NaN and test unbalanced.
        assert jtfne.model_diff(model, other) == {}
        unbal = _small_edge_model(weight_storage=weight_storage, n=10, magnitude=0.05)
        e0 = unbal.params["emitter"]
        unbal_sign = jnp.ones_like(e0.sign)
        unbal_edges = unbal.params["edge_list"]
        if weight_storage == "sign_from_receptor":
            unbal_edges = replace(
                unbal_edges,
                receptor_index=jnp.zeros_like(unbal_edges.receptor_index),
            )
        unbal = Model(
            cfg=unbal.cfg,
            params={
                **unbal.params,
                "emitter": replace(e0, sign=unbal_sign),
                "edge_list": unbal_edges,
            },
            static=dict(unbal.static),
        )
        unbal_big = Model(
            cfg=unbal.cfg,
            params={
                **unbal.params,
                "edge_list": replace(
                    unbal.params["edge_list"],
                    weight_magnitude=jnp.asarray(0.20, dtype=jnp.float32),
                ),
            },
            static=dict(unbal.static),
        )
        diff = jtfne.model_diff(unbal, unbal_big)
        assert "mean_edge_weight" in diff
        assert np.allclose(diff["mean_edge_weight"], [0.05, 0.20], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. jaxfne/_edge_class_storage.py: fail-closed predicates & audit
# ---------------------------------------------------------------------------


def test_edge_class_storage_predicates_fail_closed_on_missing_metadata():
    sfr = _small_edge_model(weight_storage="sign_from_receptor").params["edge_list"]
    assert weight_matches_sign_receptor_magnitude(sfr) is True
    assert weight_matches_sign_receptor_magnitude(replace(sfr, weight_magnitude=None)) is False

    ps_scalar = _small_edge_model(
        weight_storage="magnitude_times_presynaptic_sign_scalar"
    ).params["edge_list"]
    sign = np.ones((8,), dtype=np.float64)
    assert weight_matches_presynaptic_sign_magnitude(ps_scalar, sign) is True
    assert (
        weight_matches_presynaptic_sign_magnitude(
            replace(ps_scalar, weight_magnitude=None, mechanism_weight_magnitude_table=None),
            sign,
        )
        is False
    )


def test_audit_edge_list_storage_resolves_sign_from_receptor_without_presynaptic_sign():
    sfr = _small_edge_model(weight_storage="sign_from_receptor").params["edge_list"]
    audit = audit_edge_list_storage(sfr, presynaptic_sign=None)
    assert audit["redundancy"]["weight"]["size"] == int(sfr.n_edges)
    assert audit["redundancy"]["weight"]["n_unique"] == 2
    assert audit["weight_sign_receptor_compatible"] is True

    bad_sfr = replace(sfr, weight_magnitude=None)
    bad_audit = audit_edge_list_storage(bad_sfr, presynaptic_sign=None)
    assert bad_audit["weight_sign_receptor_compatible"] is False


# ---------------------------------------------------------------------------
# 6. jaxfne/_model_tune.py: _candidate_state_evidence & CANDIDATE_BATCH_STATUS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weight_storage",
    [
        "magnitude_times_presynaptic_sign_table",
        "magnitude_times_presynaptic_sign_scalar",
        "sign_from_receptor",
    ],
)
def test_candidate_state_evidence_resolves_compact_weights(weight_storage):
    compact_model = _small_edge_model(weight_storage=weight_storage)
    pe_model = _to_per_edge_weights_only(compact_model)

    ev_compact = _candidate_state_evidence(compact_model, None)
    ev_pe = _candidate_state_evidence(pe_model, None)
    assert ev_compact["W0"]["shape"] == [int(compact_model.params["edge_list"].n_edges)]
    assert ev_compact["W0"] == ev_pe["W0"]


def test_candidate_batch_status_reflects_zero_delay_edge_list_support():
    assert "zero-delay edge_list" in CANDIDATE_BATCH_STATUS
    assert "adaptive" in CANDIDATE_BATCH_STATUS
    assert "serial" in CANDIDATE_BATCH_STATUS
