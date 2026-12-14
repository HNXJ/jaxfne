"""0.4.17-E E4: observation-chain composition implementation tests."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne.protocol_e_integration.e4_execution as e4x
from jaxfne.fields.proxy import project_laminar_sources
from jaxfne.protocol_e_integration.e2_execution import build_e2_model
from jaxfne.protocol_e_integration.e3_execution import run_e3_kernel
from jaxfne.protocol_e_integration.e4_execution import (
    aggregate_q_by_hierarchy,
    apply_e4_probe,
    build_hierarchy_aware_source_table_summary,
    freeze_e3_trajectory,
    materialize_phi_ref,
    run_all_primary_observations,
    run_e4_neural_only,
    verify_field_linearity,
    verify_zero_source_operators,
    write_e4_execution_receipt,
)
from jaxfne.protocol_e_integration.e4_protocol import (
    load_e4_spec,
    validate_e4_spec,
)


def test_e4_neural_only_matches_e3_null():
    spec = load_e4_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    e3 = run_e3_kernel(
        model,
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
        seed=11,
        mode="E3-null",
    )
    e4 = run_e4_neural_only(
        model,
        seed=11,
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
    )
    assert np.array_equal(e3["V_m"], e4.V_m)
    assert np.array_equal(e3["sources"], e4.Q)
    assert np.array_equal(e3["H_K_trace"], e4.H_K)


def test_e4_q_conservation_under_hierarchy_aggregation():
    spec = load_e4_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    traj = freeze_e3_trajectory(
        model,
        seed=11,
        mode="E3-null",
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
    )
    _, conservation = aggregate_q_by_hierarchy(traj)
    assert conservation["passed"]


def test_e4_probe_factorization_shared_phi_distinct_y():
    spec = load_e4_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    traj = freeze_e3_trajectory(
        model,
        seed=11,
        mode="E3-null",
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
    )
    field = materialize_phi_ref(traj, spec)
    shallow = apply_e4_probe(traj, field, "lfp_contact_shallow", spec=spec)
    deep = apply_e4_probe(traj, field, "lfp_contact_deep", spec=spec)
    assert shallow.phi_ref_hash == deep.phi_ref_hash
    assert shallow.q_hash_before == shallow.q_hash_after == traj.cause_hashes["Q"]
    assert not np.array_equal(shallow.Y, deep.Y)


def test_e4_zero_source_and_linearity_operators():
    spec = load_e4_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    traj = freeze_e3_trajectory(
        model,
        seed=11,
        mode="E3-null",
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
    )
    assert verify_zero_source_operators(traj, spec=spec)["passed"]
    assert verify_field_linearity(traj, spec=spec)["passed"]


def test_e4_all_primary_observations_preserve_q():
    spec = load_e4_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    traj = freeze_e3_trajectory(
        model,
        seed=11,
        mode="E3-null",
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
    )
    obs = run_all_primary_observations(traj, spec=spec)
    assert obs["cause_hashes_unchanged"]
    table = build_hierarchy_aware_source_table_summary(traj)
    assert table["conservation"]["passed"]


def test_e4_dynamic_diagnostic_observation_runs():
    spec = load_e4_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    traj = freeze_e3_trajectory(
        model,
        seed=11,
        mode="E3-dynamic",
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
    )
    obs = run_all_primary_observations(traj, spec=spec)
    assert obs["cause_hashes_unchanged"]
    assert float(np.max(np.abs(traj.H_K - 1.0))) > 0.0


def test_e4_run_gates_and_write_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "jaxfne.protocol_e_integration.e4_execution.E4_EXECUTION_RECEIPT_PATH",
        tmp_path / "e4_execution_receipt.json",
    )
    receipt = write_e4_execution_receipt()
    assert receipt["checkpoint"] == "E4"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])
    assert receipt["source_of_truth_hashes"]["Q"]
    assert receipt["e3_dynamic_observation_diagnostic"]["observation_completed"] is True
    assert len(receipt["semantic_status_table"]) == 9


def test_e4_frozen_execution_receipt_on_disk():
    from jaxfne.protocol_e_integration.e4_execution import load_e4_execution_receipt

    receipt = load_e4_execution_receipt()
    validate_e4_spec()
    assert receipt["status"] == "FROZEN"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])


# P-071 D4: G6 tests additivity on independent, non-proportional sources and homogeneity at a negative scale,
# each against the float32 rounding bound (excess <= 1). Before 2026-11-29 it combined 0.7 Q and 0.3 Q, a
# homogeneity-only check that a positively homogeneous nonlinearity passed.


@pytest.fixture(scope="module")
def e4_null():
    spec = load_e4_spec()
    sim = spec["simulation_policy"]
    traj = freeze_e3_trajectory(
        build_e2_model(zero_delays=False), seed=11, mode="E3-null",
        n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"]),
    )
    params = {**e4x._field_params(spec, "lfp_ref"), "column_height_mm": traj.column_height_mm}
    q1 = jnp.asarray(traj.Q, dtype=jnp.float32)
    assert q1.ndim == 2 and float(jnp.max(jnp.abs(q1))) > 0, "fixture: Q must be a nonzero [T, N] trace"
    rng = np.random.default_rng(20261125)
    q2 = jnp.asarray(rng.standard_normal(q1.shape) * float(jnp.std(q1)), dtype=jnp.float32)
    corr = np.corrcoef(np.ravel(q1), np.ravel(q2))[0, 1]
    assert abs(corr) < 0.1, f"fixture: q2 must not be proportional to Q (corr {corr:.3f})"
    return spec, traj, jnp.asarray(traj.positions, dtype=jnp.float32), params, q1, q2


def test_e4_field_operator_is_additive_on_independent_sources(e4_null):
    _, _, pos, params, q1, q2 = e4_null
    assert e4x._additivity_excess(lambda q: project_laminar_sources(q, pos, **params), q1, q2) <= 1.0


def test_additivity_check_fails_on_a_homogeneous_nonlinearity(e4_null):
    """Known negative: q -> F(|q|) is positively homogeneous, not additive on mixed-sign sources."""
    _, _, pos, params, q1, q2 = e4_null
    assert e4x._additivity_excess(lambda q: project_laminar_sources(jnp.abs(q), pos, **params), q1, q2) > 1e3


def test_bound_excess_fails_on_a_nan_source(e4_null):
    """P-071 review: a NaN must not drop out of the max (NaN > 0 is False) and read as a pass."""
    _, _, pos, params, q1, q2 = e4_null
    def op(q):
        return project_laminar_sources(q, pos, **params)
    q_nan = q1.at[3, 5].set(jnp.nan)
    assert e4x._additivity_excess(op, q1, q2) <= 1.0, "fixture: the clean source must pass"
    assert e4x._additivity_excess(op, q_nan, q2) == float("inf")
    assert e4x._homogeneity_excess(op, q_nan, e4x.LINEARITY_SCALE) == float("inf")


def test_e4_field_operator_is_homogeneous_at_a_negative_scale(e4_null):
    _, _, pos, params, q1, _ = e4_null
    def op(q):
        return project_laminar_sources(q, pos, **params)
    assert e4x._homogeneity_excess(op, q1, e4x.LINEARITY_SCALE) <= 1.0


def test_homogeneity_check_fails_on_a_homogeneous_nonlinearity(e4_null):
    """Known negative: F(|q|) at a = -0.75 gives 0.75 F(|q|) against -0.75 F(|q|)."""
    _, _, pos, params, q1, _ = e4_null
    def op(q):
        return project_laminar_sources(jnp.abs(q), pos, **params)
    assert e4x._homogeneity_excess(op, q1, e4x.LINEARITY_SCALE) > 1e3


def test_bound_excess_rejects_a_planted_relative_error_above_rounding(e4_null):
    """Known negative near the bound: a 1e-3 relative perturbation of op(q1 + q2) exceeds float32 rounding."""
    _, _, pos, params, q1, q2 = e4_null
    def real(q):
        return project_laminar_sources(q, pos, **params)
    def op(q):  # perturbs only the call on the sum q1 + q2
        f = real(q)
        perturbed = q is not q1 and q is not q2
        return dataclasses.replace(f, phi_e_proxy=f.phi_e_proxy * (1 + 1e-3)) if perturbed else f
    assert e4x._additivity_excess(real, q1, q2) <= 1.0, "fixture: the unperturbed operator must pass"
    assert e4x._additivity_excess(op, q1, q2) > 1.0


def test_e4_linearity_gate_detects_a_homogeneous_nonlinearity(e4_null, monkeypatch):
    spec, traj, *_ = e4_null
    real = e4x.project_laminar_sources
    monkeypatch.setattr(e4x, "project_laminar_sources", lambda q, p, **kw: real(jnp.abs(q), p, **kw))
    g6 = verify_field_linearity(traj, spec=spec)
    assert g6["additivity_excess"] > 1.0 and g6["homogeneity_excess"] > 1.0
    assert not g6["passed"]


def test_e4_linearity_gate_passes_the_real_operator(e4_null):
    spec, traj, *_ = e4_null
    g6 = verify_field_linearity(traj, spec=spec)
    assert abs(g6["independent_source_correlation"]) < 0.1, "fixture: the second source must be independent"
    assert g6["passed"] and g6["additivity_excess"] <= 1.0 and g6["homogeneity_excess"] <= 1.0
