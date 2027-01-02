"""Tests of protocol d, merged from 6 files; each part starts with its old file name."""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters import (
    EdgeList,
    IzhikevichParams,
    _advance_h_a_trace,
    _advance_h_k_activity_coupled,
    _izhikevich_dv_du,
    _izhikevich_dv_du_recovery_h_k,
    simulate_edge_recurrent_izhikevich,
    simulate_edge_recurrent_izhikevich_activity_h_k_rbd,
    simulate_edge_recurrent_izhikevich_dynamic_h_k_recovery,
    simulate_edge_recurrent_izhikevich_static_h_k_recovery,
)
from jaxfne.protocol_d_biological_rbs import (
    D0_SPEC_PATH,
    PROTOCOL_ID,
    d0_first_coordinate_id,
    d0_static_sweep_values,
    load_d0_spec,
    validate_d0_spec,
)
from jaxfne.protocol_d_biological_rbs.d1_execution import (
    load_d1_execution_receipt,
)
from jaxfne.protocol_d_biological_rbs.d1_protocol import (
    D1_SPEC_PATH,
    d1_h_k_sweep_values,
    load_d1_spec,
    validate_d1_spec,
)
from jaxfne.protocol_d_biological_rbs.d2b_execution import (
    h_k_analytic_two_timescale,
    load_d2b_execution_receipt,
    rbs_post_stimulus_euler_traces,
    run_d2b_activity_h_k_coupling,
    write_d2b_execution_receipt,
)
from jaxfne.protocol_d_biological_rbs.d2b_protocol import (
    D2B_EXECUTION_RECEIPT_PATH,
    D2B_SPEC_PATH,
    load_d2b_spec,
    validate_d2b_spec,
)
from jaxfne.protocol_d_biological_rbs.d3_execution import (
    D3_EXECUTION_RECEIPT_PATH,
    build_d3_drive_schedule,
    build_d3_response_window_overlap_metadata,
    classify_d3_cell,
    compute_adaptation_indices,
    load_d3_execution_receipt,
    run_d3_adaptation_recovery,
    write_d3_execution_receipt,
)
from jaxfne.protocol_d_biological_rbs.d3_interpretation import (
    D3_INTERPRETATION_RECEIPT_PATH,
    load_d3_interpretation_receipt,
    write_d3_interpretation_receipt,
)
from jaxfne.protocol_d_biological_rbs.d3_protocol import (
    D3_SPEC_PATH,
    d3_null_arm_ids,
    d3_recovery_interval_ms,
    load_d3_spec,
    validate_d3_spec,
)

# --- protocol_d_d0_biological_rbs_spec ---
# 0.4.17-D D0: frozen biological RBS specification tests.


def test_d0_spec_frozen_and_id():
    spec = load_d0_spec()
    assert spec["status"] == "FROZEN"
    assert spec["protocol_id"] == PROTOCOL_ID
    assert spec["checkpoint"] == "D0"
    assert spec["write_once"] is True


def test_d0_central_containment_question():
    spec = load_d0_spec()
    assert "classical emitter" in spec["containment_thesis"]["display"].lower()
    null = spec["containment_thesis"]["formal_null"]
    assert "H_K" in null
    assert "E_classical" in null


def test_d0_dot_w_zero_hdp_off():
    runtime = load_d0_spec()["runtime_contract"]
    assert runtime["dot_W"] == 0
    assert runtime["enable_hdp"] is False


def test_d0_ionic_vector_grammar_one_d1_coordinate():
    assert d0_first_coordinate_id() == "H_K"
    coords = load_d0_spec()["rbs_vector_grammar"]["typed_coordinates"]
    d1 = [c for c in coords if c["d1_implementation"]]
    assert len(d1) == 1
    assert d1[0]["id"] == "H_K"


def test_d0_h_k_effective_recovery_not_literal_g_k():
    interp = load_d0_spec()["first_coordinate_H_K"]["physical_interpretation"]
    assert "recovery state" in interp["is"].lower()
    assert "explicit Hodgkin-Huxley potassium conductance g_K" in interp["is_not"]
    assert "literal identification of Izhikevich parameter b with g_K" in interp["is_not"]


def test_d0_izhikevich_realization_frozen():
    iz = load_d0_spec()["first_coordinate_H_K"]["izhikevich_realization"]
    assert iz["map"] == "b_eff = H_K * b"
    assert "a * b * v" in iz["local_jacobian_receipt"]


def test_d0_typed_grammar_distinct_from_izhikevich():
    gamma = load_d0_spec()["first_coordinate_H_K"]["typed_coupling_Gamma"]
    assert "grammar_display" in gamma
    assert "g_K^eff" in gamma["grammar_display"]


def test_d0_static_sweep_preregistered():
    assert d0_static_sweep_values() == (0.8, 1.0, 1.2)
    sweep = load_d0_spec()["static_sweep_before_dynamics"]
    assert "dH_K/dt = 0" in " ".join(sweep["hold_fixed"])


def test_d0_checkpoint_ladder_d4_not_mandatory():
    ladder = load_d0_spec()["checkpoint_ladder"]
    assert ladder["D4"]["mandatory_for_0417"] is False
    assert ladder["D1"]["implementation_authorized"] is False


def test_d0_explicit_prohibitions():
    banned = set(load_d0_spec()["explicit_prohibitions"])
    assert "no_HDP_dot_W" in banned
    assert "no_STDP_coordinate_in_D1" in banned
    assert "no_neurotransmitter_coordinate_in_D1" in banned
    assert "no_implement_all_three_ionic_coordinates_in_D1" in banned


def test_d0_naming_disambiguation_from_delay_protocol():
    dis = load_d0_spec()["naming_disambiguation"]
    assert "edge-delay" in dis["distinct_from"] or "delay" in dis["distinct_from"].lower()


def test_d0_manuscript_c_and_h4_separate():
    fig = load_d0_spec()["manuscript_figure_discipline"]
    assert "protocol_c" in fig
    assert "protocol_h4" in fig
    assert "separate" in fig["rule"].lower()


def test_d0_validate_spec_passes():
    validate_d0_spec()


def test_d0_implementation_not_authorized():
    spec = load_d0_spec()
    assert spec["execution_authorization"]["implementation_authorized"] is False


def test_d0_protocol_receipt_frozen():
    receipt = json.loads((D0_SPEC_PATH.parent / "d0_protocol_receipt.json").read_text(encoding="utf-8"))
    assert receipt["checkpoint"] == "D0"
    assert receipt["status"] == "FROZEN"
    assert receipt["implementation_authorized"] is False
    assert receipt["first_coordinate"] == "H_K"
    assert receipt["next_checkpoint"] == "D1"


# --- protocol_d_d1_static_expression ---
# 0.4.17-D D1: static H_K recovery expression tests.


def _isolated() -> tuple[IzhikevichParams, EdgeList]:
    jdtype = jnp.float32
    params = IzhikevichParams(
        v0=jnp.asarray([-65.0], dtype=jdtype),
        u0=jnp.zeros((1,), dtype=jdtype),
        a=jnp.asarray([0.02], dtype=jdtype),
        b=jnp.asarray([0.2], dtype=jdtype),
        c=jnp.asarray([-65.0], dtype=jdtype),
        d=jnp.asarray([8.0], dtype=jdtype),
        drive=jnp.zeros((1,), dtype=jdtype),
        sign=jnp.ones((1,), dtype=jdtype),
        W=jnp.zeros((1, 1), dtype=jdtype),
        source_scale=jnp.ones((1,), dtype=jdtype),
        labels=("E",),
        layer_labels=("L4",),
        source_calibration_status="uncalibrated_izhikevich_native_current",
    )
    edges = EdgeList(
        pre=jnp.zeros((0,), dtype=jnp.int32),
        post=jnp.zeros((0,), dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jdtype),
        receptor_index=jnp.zeros((0,), dtype=jnp.int32),
        tau_ms=jnp.zeros((0,), dtype=jdtype),
    )
    return params, edges


def test_d1_spec_frozen_and_coupling():
    spec = load_d1_spec()
    assert spec["status"] == "FROZEN"
    assert spec["implementation"]["coupling"] == "b_eff = H_K * b"
    assert spec["execution_authorization"]["implementation_authorized"] is True


def test_d1_static_sweep_levels():
    assert d1_h_k_sweep_values() == (0.8, 1.0, 1.2)


def test_d1_local_jacobian_receipt():
  v = jnp.asarray([-60.0], dtype=jnp.float32)
  u = jnp.asarray([5.0], dtype=jnp.float32)
  a = jnp.asarray([0.02], dtype=jnp.float32)
  b = jnp.asarray([0.2], dtype=jnp.float32)
  h_k = jnp.asarray([1.1], dtype=jnp.float32)
  def du_dot(hk):
      return _izhikevich_dv_du_recovery_h_k(v, u, jnp.zeros_like(v), a, b, hk)[1]
  jac = jax.jacobian(du_dot)(h_k)
  assert float(jac.squeeze()) == pytest.approx(float(a[0] * b[0] * v[0]))


def test_d1_g1_containment_bit_exact():
    params, edges = _isolated()
    n_steps = 200
    dt = 0.5
    sched = jnp.zeros((n_steps, 1), dtype=jnp.float32)
    sched = sched.at[20:180, 0].set(15.0)
    key = jax.random.PRNGKey(0)
    h1 = jnp.ones((1,), dtype=jnp.float32)
    v_c, sp_c, _, _ = simulate_edge_recurrent_izhikevich(
        params, edges, n_steps, dt, key, drive_schedule=sched, noise_scale=0.0
    )
    v_e, sp_e, _, st_e = simulate_edge_recurrent_izhikevich_static_h_k_recovery(
        params, edges, n_steps, dt, key, h_k=h1, drive_schedule=sched, noise_scale=0.0
    )
    assert float(jnp.max(jnp.abs(v_c - v_e))) == 0.0
    assert float(jnp.max(jnp.abs(sp_c - sp_e))) == 0.0
    # u is traced only in extended kernel; at H_K=1 du paths are identical
    dv0, du0 = _izhikevich_dv_du(jnp.asarray([-62.0]), jnp.asarray([1.0]), jnp.asarray([0.0]), params.a, params.b)
    dv1, du1 = _izhikevich_dv_du_recovery_h_k(
        jnp.asarray([-62.0]), jnp.asarray([1.0]), jnp.asarray([0.0]), params.a, params.b, h1
    )
    assert float(du0[0]) == float(du1[0])
    assert jnp.all(np.isfinite(st_e["u_trace"]))


def test_d1_g2_static_h_k_constant():
    params, edges = _isolated()
    n_steps = 100
    h_k = jnp.asarray([0.8], dtype=jnp.float32)
    _, _, _, st = simulate_edge_recurrent_izhikevich_static_h_k_recovery(
        params,
        edges,
        n_steps,
        0.5,
        jax.random.PRNGKey(1),
        h_k=h_k,
        noise_scale=0.0,
    )
    assert float(st["H_K_static"][0]) == pytest.approx(0.8)


def test_d1_h_k_one_matches_classical_du():
    v = jnp.asarray([-55.0], dtype=jnp.float32)
    u = jnp.asarray([2.0], dtype=jnp.float32)
    i_ext = jnp.asarray([10.0], dtype=jnp.float32)
    a = jnp.asarray([0.02], dtype=jnp.float32)
    b = jnp.asarray([0.2], dtype=jnp.float32)
    h1 = jnp.ones((1,), dtype=jnp.float32)
    _, du_c = _izhikevich_dv_du(v, u, i_ext, a, b)
    _, du_e = _izhikevich_dv_du_recovery_h_k(v, u, i_ext, a, b, h1)
    assert float(du_c[0]) == float(du_e[0])


def test_d1_validate_spec_passes():
    validate_d1_spec()


def test_d1_execution_receipt_frozen_gates():
    receipt = load_d1_execution_receipt()
    assert receipt["status"] == "FROZEN"
    assert receipt["gates"]["G1_containment"]["passed"] is True
    assert receipt["gates"]["G2_static_state_integrity"]["passed"] is True
    assert receipt["gates"]["G4_bidirectional_sensitivity"]["evaluated_levels"] == [0.8, 1.0, 1.2]
    assert receipt["n_cells"] == 9
    assert receipt["coupling"] == "b_eff = H_K * b"


def test_d1_all_three_levels_present_per_seed():
    receipt = load_d1_execution_receipt()
    spec = load_d1_spec()
    seeds = spec["simulation_policy"]["seeds"]
    for seed in seeds:
        levels = sorted({c["H_K"] for c in receipt["cells"] if c["seed"] == seed})
        assert levels == [0.8, 1.0, 1.2]


def test_d1_expression_sensitivity_recorded():
    receipt = load_d1_execution_receipt()
    expr = receipt["expression_summary"]
    assert expr["direction_not_preregistered"] is True
    assert "any_u_sensitive" in expr


def test_d1_documentation_clause_present():
    receipt = load_d1_execution_receipt()
    assert "effective relative K-associated recovery" in receipt["documentation_clause"]


def test_d1_protocol_receipt_pointer():
    meta = json.loads((D1_SPEC_PATH.parent / "d1_protocol_receipt.json").read_text(encoding="utf-8"))
    assert meta["checkpoint"] == "D1"
    assert meta["status"] == "CLOSED"


# --- protocol_d_d2b_implementation ---
# 0.4.17-D D2b: two-coordinate activity-coupled RBS implementation tests.


def _isolated_protocol_d_d2b_implementation(n: int = 1) -> tuple[IzhikevichParams, EdgeList]:
    jdtype = jnp.float32
    params = IzhikevichParams(
        v0=jnp.full((n,), -65.0, dtype=jdtype),
        u0=jnp.zeros((n,), dtype=jdtype),
        a=jnp.full((n,), 0.02, dtype=jdtype),
        b=jnp.full((n,), 0.2, dtype=jdtype),
        c=jnp.full((n,), -65.0, dtype=jdtype),
        d=jnp.full((n,), 8.0, dtype=jdtype),
        drive=jnp.zeros((n,), dtype=jdtype),
        sign=jnp.ones((n,), dtype=jdtype),
        W=jnp.zeros((n, n), dtype=jdtype),
        source_scale=jnp.ones((n,), dtype=jdtype),
        labels=tuple("E" for _ in range(n)),
        layer_labels=tuple("L4" for _ in range(n)),
        source_calibration_status="uncalibrated_izhikevich_native_current",
    )
    edges = EdgeList(
        pre=jnp.zeros((0,), dtype=jnp.int32),
        post=jnp.zeros((0,), dtype=jnp.int32),
        weight=jnp.zeros((0,), dtype=jdtype),
        receptor_index=jnp.zeros((0,), dtype=jnp.int32),
        tau_ms=jnp.zeros((0,), dtype=jdtype),
    )
    return params, edges


def test_d2b_spec_frozen_and_S_binary():
    spec = load_d2b_spec()
    validate_d2b_spec(spec)
    sdef = spec["activity_input_S"]
    assert sdef["normalization"] == "binary spike event per step (timestep-independent unit event)"
    assert spec["execution_authorization"]["implementation_authorized"] is False


def test_d2b_causal_h_k_uses_old_h_a_not_new():
    """Regression: H_K^{n+1} must use H_A^n, not H_A^{n+1}."""
    H_A = jnp.asarray([0.0], dtype=jnp.float32)
    H_K = jnp.asarray([1.0], dtype=jnp.float32)
    S = jnp.asarray([1.0], dtype=jnp.float32)
    dt = jnp.asarray(0.5, dtype=jnp.float32)
    tau_a = jnp.asarray(25.0, dtype=jnp.float32)
    tau_k = jnp.asarray(100.0, dtype=jnp.float32)
    kappa = jnp.asarray(0.4, dtype=jnp.float32)

    H_A_new = _advance_h_a_trace(H_A, S, dt, tau_a)
    H_K_correct = _advance_h_k_activity_coupled(H_K, H_A, dt, tau_k, kappa)
    H_K_wrong = _advance_h_k_activity_coupled(H_K, H_A_new, dt, tau_k, kappa)
    assert float(H_K_correct[0]) != float(H_K_wrong[0])
    assert float(H_K_correct[0]) == pytest.approx(1.0 + 0.5 * 0.4 * 0.0 / 100.0, rel=0, abs=1e-6)


def test_d2b_kernel_one_step_matches_manual_recurrence():
    params, edges = _isolated_protocol_d_d2b_implementation()
    n_steps = 1
    sched = jnp.zeros((1, 1), dtype=jnp.float32)
    sched = sched.at[0, 0].set(20.0)
    key = jax.random.PRNGKey(0)
    _, _, _, st = simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
        params,
        edges,
        n_steps,
        0.5,
        key,
        h_a0=jnp.zeros((1,), dtype=jnp.float32),
        h_k0=jnp.ones((1,), dtype=jnp.float32),
        tau_a_ms=25.0,
        tau_k_ms=100.0,
        kappa_ak=0.4,
        drive_schedule=sched,
        noise_scale=0.0,
    )
    S = float(st["S_trace"][0, 0])
    if S > 0.5:
        ha_manual = 0.0 + 0.5 * (1.0 - 0.0) / 25.0
        hk_manual = 1.0 + 0.5 * ((1.0 - 1.0) + 0.4 * 0.0) / 100.0
        assert float(st["H_A_trace"][0, 0]) == pytest.approx(ha_manual, rel=0, abs=1e-6)
        assert float(st["H_K_trace"][0, 0]) == pytest.approx(hk_manual, rel=0, abs=1e-6)


def test_d2b_h_trace_first_class_not_collapsed():
    params, edges = _isolated_protocol_d_d2b_implementation()
    sched = jnp.zeros((50, 1), dtype=jnp.float32)
    sched = sched.at[10:40, 0].set(15.0)
    key = jax.random.PRNGKey(1)
    _, _, _, st = simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
        params,
        edges,
        50,
        0.5,
        key,
        h_k0=jnp.ones((1,), dtype=jnp.float32),
        tau_a_ms=25.0,
        tau_k_ms=100.0,
        kappa_ak=0.4,
        drive_schedule=sched,
        noise_scale=0.0,
    )
    assert "H_A_trace" in st
    assert "H_K_trace" in st
    assert st["H_trace"].shape == (50, 1, 2)
    assert jnp.allclose(st["H_trace"][..., 0], st["H_A_trace"])
    assert jnp.allclose(st["H_trace"][..., 1], st["H_K_trace"])


def test_d2b_kappa_zero_matches_d2a_h_k():
    params, edges = _isolated_protocol_d_d2b_implementation()
    n_steps = 200
    dt = 0.5
    sched = jnp.zeros((n_steps, 1), dtype=jnp.float32)
    sched = sched.at[20:120, 0].set(15.0)
    key = jax.random.PRNGKey(5)
    _, _, _, st_d2b = simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
        params,
        edges,
        n_steps,
        dt,
        key,
        h_k0=jnp.ones((1,), dtype=jnp.float32),
        tau_a_ms=25.0,
        tau_k_ms=100.0,
        kappa_ak=0.0,
        drive_schedule=sched,
        noise_scale=0.0,
    )
    _, _, _, st_d2a = simulate_edge_recurrent_izhikevich_dynamic_h_k_recovery(
        params,
        edges,
        n_steps,
        dt,
        key,
        h_k0=jnp.ones((1,), dtype=jnp.float32),
        tau_k_ms=100.0,
        drive_schedule=sched,
        noise_scale=0.0,
    )
    diff = np.max(np.abs(np.asarray(st_d2b["H_K_trace"]) - np.asarray(st_d2a["H_K_trace"])))
    assert diff == pytest.approx(0.0, abs=1e-6)


def test_d2b_post_stimulus_analytic_brackets_euler():
    ha0, hk0 = 0.08, 1.05
    n_steps = 2000
    dt = 0.5
    ha_e, hk_e = rbs_post_stimulus_euler_traces(
        ha0, hk0, n_steps, dt_ms=dt, tau_a_ms=25.0, tau_k_ms=100.0, kappa_ak=0.4
    )
    t = (np.arange(n_steps) + 1) * dt
    hk_an = h_k_analytic_two_timescale(
        hk0 - 1.0, ha0, t, tau_a_ms=25.0, tau_k_ms=100.0, kappa_ak=0.4
    )
    assert hk_e[-1] == pytest.approx(hk_an[-1], abs=0.05)


def test_d2b_node_local_spike_writes_own_h_a_only():
    params, edges = _isolated_protocol_d_d2b_implementation(n=2)
    n_steps = 300
    sched = jnp.zeros((n_steps, 2), dtype=jnp.float32)
    sched = sched.at[50:200, 0].set(15.0)
    key = jax.random.PRNGKey(9)
    _, _, _, st = simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
        params,
        edges,
        n_steps,
        0.5,
        key,
        h_k0=jnp.ones((2,), dtype=jnp.float32),
        tau_a_ms=25.0,
        tau_k_ms=100.0,
        kappa_ak=0.4,
        drive_schedule=sched,
        noise_scale=0.0,
    )
    ha1 = np.asarray(st["H_A_trace"][:, 1])
    s1 = np.asarray(st["S_trace"][:, 1])
    if np.sum(s1 > 0.5) == 0:
        assert np.max(ha1) == 0.0


def test_d2b_execution_receipt_all_gates_pass():
    if not D2B_EXECUTION_RECEIPT_PATH.exists():
        write_d2b_execution_receipt()
    receipt = load_d2b_execution_receipt()
    assert receipt["checkpoint"] == "D2b"
    assert receipt["status"] == "FROZEN"
    assert receipt["implementation_authorized"] is True
    for gname, gval in receipt["gates"].items():
        assert gval["passed"] is True, gname
    assert receipt["activity_input_S"].startswith("binary")


def test_d2b_run_in_memory_matches_receipt_schema():
    receipt = run_d2b_activity_h_k_coupling()
    assert receipt["kappa_AK"] == pytest.approx(0.4)
    assert receipt["tau_A_ms"] == pytest.approx(25.0)
    assert receipt["tau_K_ms"] == pytest.approx(100.0)
    assert len(receipt["cells"]) == 3


def test_d2b_protocol_receipt_closed_after_implementation():
    proto = json.loads(
        (D2B_SPEC_PATH.parent / "d2b_protocol_receipt.json").read_text(encoding="utf-8")
    )
    if D2B_EXECUTION_RECEIPT_PATH.exists():
        assert proto.get("implementation_authorized") is True or proto.get("status") == "CLOSED"


# --- protocol_d_d2b_spec ---
# 0.4.17-D D2b: two-coordinate activity-to-H_K coupling specification tests.


def test_d2b_spec_frozen():
    spec = load_d2b_spec()
    assert spec["status"] == "FROZEN"
    assert spec["checkpoint"] == "D2b"
    assert spec["write_once"] is True


def test_d2b_two_coordinate_vector():
    spec = load_d2b_spec()
    ids = [c["id"] for c in spec["rbs_vector"]["coordinates"]]
    assert ids == ["H_A", "H_K"]


def test_d2b_reference_conventions():
    spec = load_d2b_spec()
    by_id = {c["id"]: c for c in spec["rbs_vector"]["coordinates"]}
    assert by_id["H_A"]["reference"] == 0
    assert by_id["H_K"]["reference"] == 1


def test_d2b_h_a_not_ion():
    spec = load_d2b_spec()
    h_a = next(c for c in spec["rbs_vector"]["coordinates"] if c["id"] == "H_A")
    assert h_a["is_ion"] is False
    assert "activity" in h_a["role"].lower()


def test_d2b_causal_chain():
    chain = load_d2b_spec()["causal_chain"]["display"]
    assert "H_{A" in chain and "H_{K" in chain and "S" in chain


def test_d2b_dynamics_frozen():
    dyn = load_d2b_spec()["dynamics"]
    assert "tau_A" in dyn["H_A"]["display"]
    assert "kappa_AK" in dyn["H_K"]["display"]
    assert dyn["coupling_constant"]["value"] > 0


def test_d2b_tau_ordering():
    ts = load_d2b_spec()["dynamics"]["timescales"]
    assert ts["tau_A_ms"] < ts["tau_K_ms"]


def test_d2b_discrete_causal_ordering():
    steps = load_d2b_spec()["dynamics"]["discrete_update_ordering"]["steps"]
    assert len(steps) == 2
    assert "H_A^n" in steps[1]


def test_d2b_null_kappa_reduces_to_d2a():
    null = load_d2b_spec()["null_hierarchy"]["kappa_AK_zero"]
    assert "D2a" in null["reduction"]


def test_d2b_null_S_zero():
    null = load_d2b_spec()["null_hierarchy"]["S_zero"]
    assert "H_A" in null["reduction"] and "H_K" in null["reduction"]


def test_d2b_analytic_post_stimulus_contract():
    ana = load_d2b_spec()["analytic_post_stimulus_contract"]
    assert "h_K" in ana["deviation_variable"]
    assert "exp" in ana["H_A_solution"]


def test_d2b_success_criteria_state_space_only():
    criteria = load_d2b_spec()["success_criteria_state_space"]
    assert len(criteria) == 7
    assert any("kappa_AK" in c for c in criteria)


def test_d2b_no_firing_direction_preregistered():
    banned = set(load_d2b_spec()["explicit_prohibitions"])
    assert "no_preregister_H_K_up_implies_firing_down" in banned


def test_d2b_implementation_not_authorized():
    auth = load_d2b_spec()["execution_authorization"]
    assert auth["implementation_authorized"] is False
    assert auth["specification_only"] is True


def test_d2b_validate_spec_passes():
    validate_d2b_spec()


def test_d2b_protocol_receipt_closed_after_implementation_protocol_d_d2b_spec():
    receipt = json.loads((D2B_SPEC_PATH.parent / "d2b_protocol_receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "CLOSED"
    assert receipt["implementation_authorized"] is True
    assert receipt["next_checkpoint"] == "D3"
    assert "execution_receipt" in receipt


# --- protocol_d_d3_implementation ---
# 0.4.17-D D3: adaptation/recovery implementation and interpretation tests.


def test_d3_response_window_overlap_frozen_20ms():
    spec = load_d3_spec()
    meta = build_d3_response_window_overlap_metadata(spec)
    assert meta["response_window_ms"] == 80.0
    assert meta["isi_ms"] == 60.0
    overlaps = meta["train_pulse_overlaps"]
    assert len(overlaps) == 5
    assert all(o["overlap_ms"] == pytest.approx(20.0) for o in overlaps)


def test_d3_drive_schedule_train_and_rechallenge():
    spec = load_d3_spec()
    sched, onsets, rech = build_d3_drive_schedule(spec, T_recovery_ms=100.0)
    assert len(onsets) == 6
    assert onsets[0] == pytest.approx(100.0)
    assert onsets[1] == pytest.approx(160.0)
    assert rech == pytest.approx(540.0)
    assert sched.shape == (2000, 1)
    assert float(np.max(sched)) == pytest.approx(15.0)


def test_d3_adaptation_indices_from_R_values():
    spec = load_d3_spec()
    out = compute_adaptation_indices([4, 4, 3, 2, 1, 1], 3, spec)
    assert out["R_early"] == pytest.approx(4.0)
    assert out["R_late"] == pytest.approx(1.0)
    assert out["A_adapt"] == pytest.approx(0.75)
    assert out["R_recovery"] == pytest.approx((3.0 - 1.0) / (4.0 - 1.0))


def test_d3_classify_unresolved_sparse_early():
    spec = load_d3_spec()
    cell = {"null_arm": "D", "R_early": 0.5, "A_adapt": None, "mechanism": {"mechanism_ok": True}}
    out = classify_d3_cell(cell, spec)
    assert out["classification"] == "UNRESOLVED"


def test_d3_classify_D_requires_mechanism():
    spec = load_d3_spec()
    cell = {
        "null_arm": "D",
        "R_early": 2.0,
        "A_adapt": 0.5,
        "mechanism": {"mechanism_ok": False, "M1_pass": False, "M2_pass": True},
    }
    assert classify_d3_cell(cell, spec)["classification"] == "NO_ADAPTATION"
    cell["mechanism"]["mechanism_ok"] = True
    cell["mechanism"]["M1_pass"] = True
    assert classify_d3_cell(cell, spec)["classification"] == "ADAPTATION"


def test_d3_classify_facilitation_flag():
    spec = load_d3_spec()
    cell = {"null_arm": "N2", "R_early": 3.0, "A_adapt": -0.2}
    out = classify_d3_cell(cell, spec)
    assert out["classification"] == "NO_ADAPTATION"
    assert out["facilitation"] is True


def test_d3_execution_receipt_36_cells():
    if not D3_EXECUTION_RECEIPT_PATH.exists():
        write_d3_execution_receipt()
    ex = load_d3_execution_receipt()
    assert ex["n_cells"] == 36
    assert "response_window_semantics" in ex
    for c in ex["cells"]:
        assert len(c["R_train"]) == 6
        assert "R_early" in c
        assert "classification" in c
        if c["null_arm"] == "D":
            assert "H_A_trace" in c
            assert "H_K_trace" in c
            assert "mechanism" in c


def test_d3_classification_reconstructs_from_raw():
    ex = load_d3_execution_receipt()
    spec = load_d3_spec()
    for c in ex["cells"]:
        rebuilt = classify_d3_cell(c, spec)
        assert rebuilt["classification"] == c["classification"]
        assert rebuilt.get("facilitation") == c.get("facilitation")


def test_d3_interpretation_receipt_questions():
    if not D3_INTERPRETATION_RECEIPT_PATH.exists():
        ex = load_d3_execution_receipt()
        write_d3_interpretation_receipt(ex)
    interp = load_d3_interpretation_receipt()
    assert "Q1_mechanism" in interp["questions"]
    assert "Q2_adaptation" in interp["questions"]
    assert "Q3_recovery" in interp["questions"]
    assert "primary_contrast_D_minus_N2" in interp
    assert interp["d2b_not_invalidated_by_NO_ADAPTATION"] is True


def test_d3_in_memory_run_matches_cell_grid():
    receipt = run_d3_adaptation_recovery()
    assert receipt["n_cells"] == 36
    arms = {c["null_arm"] for c in receipt["cells"]}
    assert arms == {"N0", "N1", "N2", "D"}


def test_d3_protocol_receipt_closed_after_execution():
    from jaxfne.protocol_d_biological_rbs.d3_protocol import D3_SPEC_PATH

    proto = json.loads((D3_SPEC_PATH.parent / "d3_protocol_receipt.json").read_text(encoding="utf-8"))
    assert proto["status"] == "CLOSED"
    assert proto["protocol_d_closed"] is True
    assert proto["D4_status"] == "not_authorized"
    assert proto["next_milestone"] == "0.4.17-E"


# --- protocol_d_d3_spec ---
# 0.4.17-D D3: adaptation/recovery phenotype specification tests.


def test_d3_spec_frozen():
    spec = load_d3_spec()
    assert spec["status"] == "FROZEN"
    assert spec["checkpoint"] == "D3"
    assert spec["write_once"] is True


def test_d3_paradigm_four_phases():
    phases = [p["id"] for p in load_d3_spec()["paradigm"]["phases"]]
    assert phases == ["baseline", "repeated_stimulation", "recovery_interval", "rechallenge"]


def test_d3_identical_pulse_train():
    pt = load_d3_spec()["pulse_train"]
    assert pt["identical_pulses"] is True
    assert pt["n_pulses_m"] >= 2
    assert pt["amplitude"] == 15.0


def test_d3_adaptation_index_definition():
    idx = load_d3_spec()["adaptation_index"]
    assert "1 - R_late / R_early" in idx["display"]
    assert idx["interpretation"]["negative"]


def test_d3_recovery_index_secondary():
    rec = load_d3_spec()["recovery_index"]
    assert "R_rechallenge" in rec["display"]
    assert rec["classification_role"] == "secondary; not required for initial ADAPTATION classification"


def test_d3_null_hierarchy_four_arms():
    assert d3_null_arm_ids() == ("N0", "N1", "N2", "D")
    contrast = load_d3_spec()["null_hierarchy"]["primary_contrast"]
    assert contrast["id"] == "D_minus_N2"


def test_d3_recovery_intervals_from_timescales():
    spec = load_d3_spec()
    assert d3_recovery_interval_ms() == (50.0, 100.0, 250.0)
    assert spec["recovery_intervals"]["tau_A_ms"] == 25.0
    assert spec["recovery_intervals"]["tau_K_ms"] == 100.0


def test_d3_three_way_classification():
    labels = load_d3_spec()["classification"]["labels"]
    assert labels == ["ADAPTATION", "NO_ADAPTATION", "UNRESOLVED"]
    forbidden = set(load_d3_spec()["classification"]["forbidden_collapse"])
    assert any("silence" in f for f in forbidden)


def test_d3_frozen_thresholds_preregistered():
    th = load_d3_spec()["frozen_thresholds"]
    assert th["post_hoc_tuning_forbidden"] is True
    assert th["theta_A"] > 0
    assert th["theta_H"] > 0
    assert th["min_mean_R_early"] > 0


def test_d3_mechanism_checks_separate_from_phenotype():
    checks = load_d3_spec()["hidden_state_mechanism_checks"]
    assert "not sufficient" in checks["scope"]
    assert "D2b failure" in checks["informative_null_outcome"]
    rules = " ".join(load_d3_spec()["interpretation_rules"])
    assert "NO_ADAPTATION is a valid" in rules


def test_d3_no_fatigue_formal_mechanism():
    spec = load_d3_spec()
    assert "fatigue" in spec["terminology"]["avoid_as_formal_mechanism"]
    assert "no_fatigue_as_formal_mechanism_label" in spec["explicit_prohibitions"]
    assert "fatigue" not in spec["phenomenon_label"].lower()


def test_d3_implementation_not_authorized():
    auth = load_d3_spec()["execution_authorization"]
    assert auth["implementation_authorized"] is False
    assert auth["specification_only"] is True


def test_d3_validate_spec_passes():
    validate_d3_spec()


def test_d3_protocol_receipt_frozen():
    receipt = json.loads((D3_SPEC_PATH.parent / "d3_protocol_receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "CLOSED"
    assert receipt["protocol_d_closed"] is True
    assert receipt["D4_status"] == "not_authorized"
    assert receipt["next_checkpoint"] == "E0_specification"
