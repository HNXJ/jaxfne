"""Tests of protocol e, merged from 4 files; each part starts with its old file name."""
from __future__ import annotations

import json

import numpy as np

import jaxfne as jtfne
from jaxfne.protocol_e_integration.e1_execution import (
    build_e1_configuration,
    build_edge_provenance_table,
    build_identity_map,
    identity_round_trip_ok,
    load_e1_execution_receipt,
    verify_connectivity_ownership,
    write_e1_execution_receipt,
)
from jaxfne.protocol_e_integration.e1_protocol import (
    load_e1_spec,
    validate_e1_spec,
)
from jaxfne.protocol_e_integration.e2_execution import (
    assert_no_compile_drift,
    attach_provenance_class_delays,
    build_e2_model,
    build_typed_delay_table,
    delay_step_occupancy,
    hierarchy_fingerprint,
    load_e2_execution_receipt,
    verify_delay_ownership,
    verify_delayed_continuation,
    write_e2_execution_receipt,
)
from jaxfne.protocol_e_integration.e2_protocol import (
    load_e2_spec,
    validate_e2_spec,
)
from jaxfne.protocol_e_integration.e3_execution import (
    build_h_k0,
    build_owner_mask,
    h_k_owner_euler_reference,
    load_e3_execution_receipt,
    owner_flat_indices,
    run_e2_reference_kernel,
    run_e3_kernel,
    verify_e3_continuation,
    verify_non_owner_h_k_support,
    write_e3_execution_receipt,
)
from jaxfne.protocol_e_integration.e3_protocol import (
    load_e3_spec,
    validate_e3_spec,
)
from jaxfne.protocol_e_integration.e5_execution import (
    compute_delta_r,
    compute_evidence_gates,
    run_e5_arm_kernel,
    run_e5_arm_trajectory,
    write_e5_receipts,
)
from jaxfne.protocol_e_integration.e5_protocol import (
    load_e5_spec,
    validate_e5_spec,
)

# --- protocol_e_e1_implementation ---
# 0.4.17-E E1: hierarchy/runtime implementation tests.


def test_e1_build_configuration_compiles():
    cfg = build_e1_configuration(include_inter_area=True)
    model = jtfne.construct(cfg)
    table = model.neuron_table()
    assert len(table) == 80
    assert sorted({r["area"] for r in table}) == ["A1", "A2"]


def test_e1_identity_round_trip():
    model = jtfne.construct(build_e1_configuration())
    table = model.neuron_table()
    identity = build_identity_map(table)
    assert len(identity) == len(table)
    assert identity_round_trip_ok(identity)
    for i, row in enumerate(table):
        assert int(row["neuron_id"]) == i
        assert identity[i]["flat_index"] == i
        assert identity[i]["area"] == row["area"]
        assert identity[i]["layer"] == row["layer"]
        assert identity[i]["cell_type"] == row["cell_type"]


def test_e1_edge_provenance_classes_and_ff_fb_semantics():
    model = jtfne.construct(build_e1_configuration())
    provenance = build_edge_provenance_table(model)
    g3 = verify_connectivity_ownership(provenance)
    assert g3["passed"]
    classes = set(g3["edge_class_counts"])
    assert classes == {"local_A1", "local_A2", "FF_A1_to_A2", "FB_A2_to_A1"}
    for row in provenance:
        if row["edge_class"] == "FF_A1_to_A2":
            assert row["pre_area"] == "A1"
            assert row["pre_layer"] in ("L2", "L3")
            assert row["pre_cell_type"] == "E"
            assert row["post_area"] == "A2"
            assert row["post_layer"] == "L4"
        if row["edge_class"] == "FB_A2_to_A1":
            assert row["pre_area"] == "A2"
            assert row["pre_layer"] == "L5"
            assert row["pre_cell_type"] == "E"
            assert row["post_area"] == "A1"
            assert row["post_layer"] in ("L2", "L3")


def test_e1_zero_delay_explicit_connectivity():
    model = jtfne.construct(build_e1_configuration())
    delays = np.asarray(model.params["edge_list"].delay_steps, dtype=np.int32)
    assert np.all(delays == 0)
    cc = model.cfg.metadata["connectivity_compilation"]
    assert cc["connectivity_mode"] == "explicit"
    assert cc["default_edge_count"] == 0


def test_e1_g6_inter_area_disabled_baseline():
    full = jtfne.construct(build_e1_configuration(include_inter_area=True))
    baseline = jtfne.construct(build_e1_configuration(include_inter_area=False))
    assert build_identity_map(full.neuron_table()) == build_identity_map(baseline.neuron_table())
    prov = build_edge_provenance_table(baseline)
    assert not any(r["pre_area"] != r["post_area"] for r in prov)
    assert {r["edge_class"] for r in prov} <= {"local_A1", "local_A2"}


def test_e1_finite_reproducible_simulation():
    model = jtfne.construct(build_e1_configuration())
    sim = jtfne.Simulation(duration_ms=100.0, dt_ms=0.5, seed=11)
    a = model.simulate(sim)
    b = model.simulate(sim)
    va = np.asarray(a.V_m)
    vb = np.asarray(b.V_m)
    assert np.isfinite(va).all()
    assert np.array_equal(va, vb)


def test_e1_run_gates_and_write_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "jaxfne.protocol_e_integration.e1_execution.E1_EXECUTION_RECEIPT_PATH",
        tmp_path / "e1_execution_receipt.json",
    )
    receipt = write_e1_execution_receipt()
    assert receipt["checkpoint"] == "E1"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])
    assert receipt["edge_provenance_summary"]["n_edges"] > 0
    loaded = json.loads((tmp_path / "e1_execution_receipt.json").read_text(encoding="utf-8"))
    assert loaded["schema"].endswith("e1_execution_receipt.v1")


def test_e1_validate_spec_passes():
    validate_e1_spec()


def test_e1_frozen_spec_unchanged():
    spec = load_e1_spec()
    assert spec["status"] == "FROZEN"
    assert spec["rbs"]["enabled"] is False
    assert int(spec["connectivity"]["delay_steps"]) == 0


def test_e1_frozen_execution_receipt_present():
    receipt = load_e1_execution_receipt()
    assert receipt["status"] == "FROZEN"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])


# --- protocol_e_e2_implementation ---
# 0.4.17-E E2: typed delayed-coupling implementation tests.


def test_e2_build_model_attaches_provenance_delays():
    spec = load_e2_spec()
    model = build_e2_model(zero_delays=False)
    counts = assert_no_compile_drift(model, spec)
    assert counts["FF_A1_to_A2"] == 140
    g3 = verify_delay_ownership(model, spec)
    assert g3["passed"]


def test_e2_zero_delay_matches_e1_via_e2_path():
    load_e2_spec()
    zero = build_e2_model(zero_delays=True)
    e1 = jtfne.construct(build_e1_configuration())
    sim = jtfne.Simulation(
        duration_ms=100.0,
        dt_ms=0.5,
        seed=11,
        runtime=jtfne.RuntimeConfig(
            dtype="float32",
            recurrent_backend="edge_list",
            enable_hdp=False,
            hdp_params={"noise_scale": 0.0},
        ),
    )
    a = e1.simulate(sim)
    b = zero.simulate(sim)
    assert np.array_equal(np.asarray(a.V_m), np.asarray(b.V_m))
    assert np.array_equal(np.asarray(a.spikes), np.asarray(b.spikes))


def test_e2_hierarchy_fingerprint_unchanged_by_delay_attachment():
    spec = load_e2_spec()
    base = jtfne.construct(build_e1_configuration())
    assert_no_compile_drift(base, spec)
    pre = hierarchy_fingerprint(base)
    delayed = attach_provenance_class_delays(
        jtfne.construct(build_e1_configuration()),
        {row["edge_class"]: int(row["delay_steps"]) for row in spec["delay_values"]["classes"]},
    )
    post = hierarchy_fingerprint(delayed)
    assert pre["identity_digest"] == post["identity_digest"]
    assert pre["provenance_digest"] == post["provenance_digest"]
    assert pre["edge_topology_digest"] == post["edge_topology_digest"]


def test_e2_delayed_continuation_primary_and_inflight():
    model = build_e2_model(zero_delays=False)
    primary = verify_delayed_continuation(
        model, total_ms=1000.0, split_ms=400.0, dt_ms=0.5, seed=11
    )
    inflight = verify_delayed_continuation(
        model, total_ms=1000.0, split_ms=120.0, dt_ms=0.5, seed=11
    )
    assert primary["passed"]
    assert inflight["passed"]
    assert primary["event_timing_exact"]
    assert inflight["event_timing_exact"]


def test_e2_typed_delay_table_matches_frozen_counts():
    spec = load_e2_spec()
    model = build_e2_model(zero_delays=False)
    counts = assert_no_compile_drift(model, spec)
    table = build_typed_delay_table(model, spec, actual_counts=counts)
    assert len(table) == 4
    by_class = {row["edge_class"]: row for row in table}
    assert by_class["local_A1"]["actual_edges"] == 334
    assert by_class["FB_A2_to_A1"]["delay_steps"] == 8


def test_e2_run_gates_and_write_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "jaxfne.protocol_e_integration.e2_execution.E2_EXECUTION_RECEIPT_PATH",
        tmp_path / "e2_execution_receipt.json",
    )
    receipt = write_e2_execution_receipt()
    assert receipt["checkpoint"] == "E2"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])
    assert receipt["delay_step_occupancy"]["N_d8"] == 140


def test_e2_validate_spec_passes():
    validate_e2_spec()


def test_e2_frozen_execution_receipt_present():
    receipt = load_e2_execution_receipt()
    assert receipt["status"] == "FROZEN"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])
    assert "p_local" in receipt
    assert "E1-receipt-derived" in receipt["p_local"]["provenance"]


# --- protocol_e_e3_implementation ---
# 0.4.17-E E3: sparse owned H_K RBS composition implementation tests.


def test_e3_null_matches_e2_delayed_reference_kernel():
    spec = load_e3_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    e2 = run_e2_reference_kernel(
        model, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"]), seed=11
    )
    e3 = run_e3_kernel(
        model,
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
        seed=11,
        mode="E3-null",
    )
    assert np.array_equal(e2["V_m"], e3["V_m"])
    assert np.array_equal(e2["spikes"], e3["spikes"])
    assert np.array_equal(e2["sources"], e3["sources"])


def test_e3_non_owner_h_k_fixed_at_reference():
    spec = load_e3_spec()
    sim = spec["simulation_policy"]
    owners = owner_flat_indices(spec)
    model = build_e2_model(zero_delays=False)
    dyn = run_e3_kernel(
        model,
        n_steps=int(sim["n_steps"]),
        dt_ms=float(sim["dt_ms"]),
        seed=11,
        mode="E3-dynamic",
    )
    g3 = verify_non_owner_h_k_support(
        dyn["H_K_trace"], owners, int(model.params["emitter"].n_neurons)
    )
    assert g3["passed"]
    assert g3["max_abs_H_minus_1_non_owners"] == 0.0


def test_e3_owner_h_k_follows_d2a_euler_recurrence():
    spec = load_e3_spec()
    sim = spec["simulation_policy"]
    dt_ms = float(sim["dt_ms"])
    n_steps = int(sim["n_steps"])
    tau_k = float(spec["rbs_primitive"]["dynamics_F_H"]["dynamic_mode"]["tau_K_ms"])
    h0 = float(spec["rbs_primitive"]["initial_perturbation"]["H_K0_dynamic"])
    ref = h_k_owner_euler_reference(h0, n_steps, dt_ms=dt_ms, tau_k_ms=tau_k)
    model = build_e2_model(zero_delays=False)
    dyn = run_e3_kernel(model, n_steps=n_steps, dt_ms=dt_ms, seed=11, mode="E3-dynamic")
    owners = owner_flat_indices(spec)
    for oid in owners:
        assert np.max(np.abs(dyn["H_K_trace"][:, oid] - ref)) == 0.0


def test_e3_delay_table_unchanged_from_e2():
    model = build_e2_model(zero_delays=False)
    occ = delay_step_occupancy(model)
    assert occ["2"] == 651
    assert occ["4"] == 140
    assert occ["8"] == 140


def test_e3_continuation_inflight_120ms_dynamic():
    spec = load_e3_spec()
    sim = spec["simulation_policy"]
    dt_ms = float(sim["dt_ms"])
    split_steps = int(round(120.0 / dt_ms))
    model = build_e2_model(zero_delays=False)
    g7 = verify_e3_continuation(
        model,
        total_steps=int(sim["n_steps"]),
        split_steps=split_steps,
        dt_ms=dt_ms,
        seed=11,
        mode="E3-dynamic",
    )
    assert g7["passed"]
    assert g7["H_K_bit_exact"]
    assert g7["delay_state_bit_exact"]
    assert abs((g7["H_K_at_split_ms"] - 1.0) - 0.2 * np.exp(-1.2)) < 0.01


def test_e3_owner_mask_and_h_k0_builders():
    owners = owner_flat_indices()
    n = 80
    mask = np.asarray(build_owner_mask(n, owners))
    assert np.all(mask[owners] > 0.5)
    assert np.all(mask[np.setdiff1d(np.arange(n), owners)] < 0.5)
    h_dyn = np.asarray(build_h_k0(n, owners, mode="E3-dynamic", h_k0_dynamic=1.2))
    h_null = np.asarray(build_h_k0(n, owners, mode="E3-null", h_k0_dynamic=1.2))
    assert np.all(h_dyn[owners] == 1.2)
    assert np.all(h_dyn[np.setdiff1d(np.arange(n), owners)] == 1.0)
    assert np.all(h_null == 1.0)


def test_e3_run_gates_and_write_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "jaxfne.protocol_e_integration.e3_execution.E3_EXECUTION_RECEIPT_PATH",
        tmp_path / "e3_execution_receipt.json",
    )
    receipt = write_e3_execution_receipt()
    assert receipt["checkpoint"] == "E3"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])
    assert receipt["rbs_owner"]["flat_indices"] == [70, 71, 72, 73, 74, 75, 76]
    assert receipt["rbs_primitive"]["semantic_type"] == "effective_K_associated_recovery"
    assert (
        receipt["rbs_primitive"]["non_owner_H_K_semantics"]
        == "fixed reference coordinate H_K=1; F1 recurrence masked off outside owner_mask"
    )
    on_disk = json.loads((tmp_path / "e3_execution_receipt.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "FROZEN"


def test_e3_frozen_execution_receipt_on_disk():
    receipt = load_e3_execution_receipt()
    validate_e3_spec()
    assert receipt["status"] == "FROZEN"
    assert all(receipt["gates"][g]["passed"] for g in receipt["gates"])


# --- protocol_e_e5_implementation ---
# 0.4.17-E E5: causal perturbation implementation tests.


def test_e5_n0_equals_n1_when_gamma_h_disabled():
    spec = load_e5_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    n0 = run_e5_arm_kernel(
        model, arm="N0", seed=11, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"])
    )
    n1 = run_e5_arm_kernel(
        model, arm="N1", seed=11, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"])
    )
    assert np.array_equal(n0["V_m"], n1["V_m"])
    assert np.array_equal(n0["spikes"], n1["spikes"])
    assert np.array_equal(n0["sources"], n1["sources"])


def test_e5_n1_and_d_share_h_k_trajectory():
    spec = load_e5_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    n1 = run_e5_arm_kernel(
        model, arm="N1", seed=11, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"])
    )
    d = run_e5_arm_kernel(
        model, arm="D", seed=11, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"])
    )
    assert np.array_equal(n1["H_K_trace"], d["H_K_trace"])
    assert not np.array_equal(n1["V_m"], d["V_m"])


def test_e5_observation_preserves_q_hash():
    spec = load_e5_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    run = run_e5_arm_trajectory(
        model, arm="D", seed=11, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"])
    )
    assert run.observation["cause_hashes_unchanged"]


def test_e5_delta_r_and_evidence_gates_structure():
    spec = load_e5_spec()
    sim = spec["simulation_policy"]
    model = build_e2_model(zero_delays=False)
    n1 = run_e5_arm_trajectory(
        model, arm="N1", seed=11, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"])
    )
    d = run_e5_arm_trajectory(
        model, arm="D", seed=11, n_steps=int(sim["n_steps"]), dt_ms=float(sim["dt_ms"])
    )
    from jaxfne.protocol_e_integration.e3_execution import owner_flat_indices
    from jaxfne.protocol_e_integration.e5_execution import _population_indices

    pop = _population_indices(d.traj.identity_map, owner_flat_indices())
    delta = compute_delta_r(d, n1, pop=pop)
    gates = compute_evidence_gates(delta)
    assert "G_O" in gates and "d_propagation" in gates
    assert delta["Delta_Q"]["L2_norm_difference"] > 0.0


def test_e5_run_and_write_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "jaxfne.protocol_e_integration.e5_execution.E5_EXECUTION_RECEIPT_PATH",
        tmp_path / "e5_execution_receipt.json",
    )
    monkeypatch.setattr(
        "jaxfne.protocol_e_integration.e5_execution.E5_INTERPRETATION_RECEIPT_PATH",
        tmp_path / "e5_interpretation_receipt.json",
    )
    out = write_e5_receipts()
    assert out["raw"]["design"]["trajectory_count"] == 9
    assert all(g["passed"] for g in out["raw"]["quality_gates"].values())
    assert out["interpretation"]["aggregate_classification"] in {
        "NO_EFFECT",
        "LOCAL_EXPRESSION",
        "HIERARCHICAL_PROPAGATION",
        "UNRESOLVED",
    }
    assert out["raw"]["sanity_checks"]["N0_equals_N1_neural"][0]["N0_equals_N1_V_m_bit_exact"]


def test_e5_frozen_receipts_on_disk():
    from jaxfne.protocol_e_integration.e5_execution import (
        load_e5_execution_receipt,
        load_e5_interpretation_receipt,
    )

    validate_e5_spec()
    raw = load_e5_execution_receipt()
    interp = load_e5_interpretation_receipt()
    assert raw["status"] == "FROZEN"
    assert len(raw["trajectories"]) == 9
    assert interp["feature_freeze"]["policy"].startswith("hard")
    assert all(raw["quality_gates"][g]["passed"] for g in raw["quality_gates"])
