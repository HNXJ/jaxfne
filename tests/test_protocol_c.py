"""Tests of protocol c, merged from 3 files; each part starts with its old file name."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jaxfne.protocol_c.c1_validation import run_c1_synthetic_validation
from jaxfne.protocol_c.c3_execution import (
    C3_CONDITION_SUMMARY_PATH,
    C3_EXECUTION_RECEIPT_PATH,
    load_c3_execution_receipt,
)
from jaxfne.protocol_c.c3_protocol import (
    C3_SPEC_PATH,
    c3_condition_ids,
    c3_total_cells,
    load_c3_spec,
    validate_c3_spec,
)
from jaxfne.protocol_c.c4_interpretation import (
    C4_INTERPRETATION_RECEIPT_PATH,
    load_c4_interpretation_receipt,
    summarize_conditions,
)
from jaxfne.protocol_c.estimator import estimate_traveling_wave
from jaxfne.protocol_c.protocol import PROTOCOL_ID, load_protocol_spec
from jaxfne.protocol_c.synthetic import (
    make_positions_1d,
    make_positions_2d,
    make_time_axis,
    noise_only_field,
    planar_traveling_wave,
    random_spatial_phases,
    standing_wave_field,
    synchronous_oscillation,
)

# --- protocol_c_c1_synthetic ---
# 0.4.17-C1: synthetic-field estimator validation tests.
RECEIPT = Path("artifacts/protocol_c/c1_synthetic_validation_receipt.json")


@pytest.fixture(scope="module")
def spec():
    return load_protocol_spec()


@pytest.fixture(scope="module")
def grid_1d():
    duration_ms = 2000.0
    dt_ms = 0.5
    return make_positions_1d(24), make_time_axis(duration_ms, dt_ms), dt_ms


def test_c1_positive_planar_recovers_kinematics(grid_1d, spec):
    pos, time_s, dt_ms = grid_1d
    f_hz = 10.0
    k_vec = np.array([2.0 * np.pi * 3.0])
    phi = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=f_hz)
    gt = {"frequency_hz": f_hz, "k_vector": k_vec, "phase_velocity": 2.0 * np.pi * f_hz / k_vec[0]}
    est = estimate_traveling_wave(phi, pos, dt_ms=dt_ms, ground_truth=gt)
    assert est.classification == "TRAVELING_WAVE"
    tol = spec["synthetic_controls"]["positive_planar_wave"]["tolerances"]
    assert est.errors["epsilon_theta_deg"] <= tol["direction_deg"]
    assert est.errors["epsilon_f"] / f_hz <= tol["relative_frequency_error"]
    assert est.errors["epsilon_v"] <= tol["relative_velocity_error"]


def test_c1_opposite_directions_both_traveling(grid_1d):
    pos, time_s, dt_ms = grid_1d
    f_hz = 10.0
    km = 2.0 * np.pi * 3.0
    for k_vec in (np.array([km]), np.array([-km])):
        phi = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=f_hz)
        est = estimate_traveling_wave(phi, pos, dt_ms=dt_ms)
        assert est.classification == "TRAVELING_WAVE"


def test_c1_2d_non_axis_aligned_traveling():
    pos = make_positions_2d(6, 6)
    time_s = make_time_axis(2000.0, 0.5)
    k_vec = np.array([2.0 * np.pi * 0.8, 2.0 * np.pi * 0.5])
    phi = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=10.0)
    est = estimate_traveling_wave(phi, pos, dt_ms=0.5)
    assert est.classification == "TRAVELING_WAVE"


@pytest.mark.parametrize(
    "factory,case_id",
    [
        (lambda pos, t: synchronous_oscillation(pos, t, frequency_hz=10.0), "sync"),
        (lambda pos, t: random_spatial_phases(pos, t, frequency_hz=10.0, seed=1), "random"),
        (lambda pos, t: noise_only_field(pos, t, amplitude=0.02, seed=2), "noise"),
        (
            lambda pos, t: standing_wave_field(pos, t, k_scalar=2.0 * np.pi * 3.0, frequency_hz=10.0),
            "standing",
        ),
    ],
)
def test_c1_negative_controls_classified_no_wave(factory, case_id, grid_1d):
    pos, time_s, dt_ms = grid_1d
    phi = factory(pos, time_s)
    est = estimate_traveling_wave(phi, pos, dt_ms=dt_ms)
    assert est.classification == "NO_WAVE", f"{case_id}: {est.quality_reasons}"


def test_c1_invariance_global_phase_shift(grid_1d):
    pos, time_s, dt_ms = grid_1d
    k_vec = np.array([2.0 * np.pi * 2.5])
    base = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=10.0, phi0=0.0)
    shifted = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=10.0, phi0=1.2)
    e0 = estimate_traveling_wave(base, pos, dt_ms=dt_ms)
    e1 = estimate_traveling_wave(shifted, pos, dt_ms=dt_ms)
    assert e0.classification == e1.classification == "TRAVELING_WAVE"
    cos_d = abs(float(np.dot(e0.direction, e1.direction)))
    assert cos_d > 0.99
    assert abs(e0.phase_velocity - e1.phase_velocity) / abs(e0.phase_velocity) < 0.05


def test_c1_invariance_amplitude_scaling(grid_1d):
    pos, time_s, dt_ms = grid_1d
    k_vec = np.array([2.0 * np.pi * 2.5])
    phi = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=10.0, amplitude=1.0)
    scaled = 3.5 * phi
    e0 = estimate_traveling_wave(phi, pos, dt_ms=dt_ms)
    e1 = estimate_traveling_wave(scaled, pos, dt_ms=dt_ms)
    assert e0.classification == e1.classification == "TRAVELING_WAVE"
    assert np.linalg.norm(e0.wave_vector - e1.wave_vector) / np.linalg.norm(e0.wave_vector) < 0.05


def test_c1_invariance_translation(grid_1d):
    pos, time_s, dt_ms = grid_1d
    offset = np.array([[0.37]])
    pos_shift = pos + offset
    k_vec = np.array([2.0 * np.pi * 2.0])
    phi = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=10.0)
    phi_s = planar_traveling_wave(pos_shift, time_s, k_vector=k_vec, frequency_hz=10.0)
    e0 = estimate_traveling_wave(phi, pos, dt_ms=dt_ms)
    e1 = estimate_traveling_wave(phi_s, pos_shift, dt_ms=dt_ms)
    assert e0.classification == e1.classification == "TRAVELING_WAVE"
    assert abs(np.linalg.norm(e0.wave_vector) - np.linalg.norm(e1.wave_vector)) / np.linalg.norm(e0.wave_vector) < 0.08
    assert abs(e0.phase_velocity - e1.phase_velocity) / e0.phase_velocity < 0.08


def test_c1_invariance_rotation_2d():
    pos = make_positions_2d(6, 6)
    time_s = make_time_axis(2000.0, 0.5)
    k_vec = np.array([2.0 * np.pi * 0.8, 2.0 * np.pi * 0.5])
    phi = planar_traveling_wave(pos, time_s, k_vector=k_vec, frequency_hz=10.0)
    theta = np.pi / 6.0
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pos_rot = pos @ rot.T
    k_rot = k_vec @ rot.T
    phi_rot = planar_traveling_wave(pos_rot, time_s, k_vector=k_rot, frequency_hz=10.0)
    gt0 = {"frequency_hz": 10.0, "k_vector": k_vec, "phase_velocity": 2.0 * np.pi * 10.0 / np.linalg.norm(k_vec)}
    gt1 = {"frequency_hz": 10.0, "k_vector": k_rot, "phase_velocity": 2.0 * np.pi * 10.0 / np.linalg.norm(k_rot)}
    e0 = estimate_traveling_wave(phi, pos, dt_ms=0.5, ground_truth=gt0)
    e1 = estimate_traveling_wave(phi_rot, pos_rot, dt_ms=0.5, ground_truth=gt1)
    assert e0.classification == e1.classification == "TRAVELING_WAVE"
    tol = load_protocol_spec()["synthetic_controls"]["positive_planar_wave"]["tolerances"]
    assert e0.errors["epsilon_k"] <= tol["relative_frequency_error"] * 2
    assert e1.errors["epsilon_k"] <= tol["relative_frequency_error"] * 2


def test_c1_full_validation_receipt_passes():
    receipt = run_c1_synthetic_validation(package_head="test_c1")
    assert receipt["summary"]["c1_pass"] is True
    for case in receipt["cases"]:
        if case["expected_classification"]:
            assert case["expected_match"], case["case_id"]


def test_c1_frozen_receipt_in_repo():
    assert RECEIPT.is_file()
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert receipt["checkpoint"] == "C1"
    assert receipt["status"] == "FROZEN"
    assert receipt["summary"]["c1_pass"] is True


def test_make_time_axis_off_grid_refused():
    """make_time_axis refuses an off-grid duration instead of rounding."""
    with pytest.raises(ValueError, match="grid-aligned"):
        make_time_axis(2000.3, 0.5)


def test_make_time_axis_on_grid_unchanged():
    """On-grid durations keep the exact previous axis."""
    axis = make_time_axis(2000.0, 0.5)
    assert len(axis) == 4000
    assert axis[0] == pytest.approx(0.0)
    assert axis[-1] == pytest.approx((4000 - 1) * 0.5 / 1000.0)


# --- protocol_c_c3_c4_prospective ---
# 0.4.17-C3/C4: prospective execution and interpretation receipt tests.


def test_c3_execution_receipt_has_60_cells():
    receipt = load_c3_execution_receipt()
    assert receipt["status"] == "FROZEN"
    assert receipt["n_cells"] == 60
    assert receipt["n_cells"] == c3_total_cells()
    assert len(receipt["cells"]) == 60


def test_c3_each_cell_has_full_estimator_contract():
    required = {
        "classification",
        "frequency_hz",
        "wave_vector",
        "direction",
        "phase_velocity",
        "phase_fit_r2",
        "spatial_coherence",
        "null_score",
        "quality_reasons",
        "finite_status",
    }
    for cell in load_c3_execution_receipt()["cells"]:
        est = cell["estimator"]
        for key in required:
            assert key in est
        assert est["classification"] in {"TRAVELING_WAVE", "NO_WAVE", "UNRESOLVED"}


def test_c3_condition_summary_counts_sum_to_10():
    summary = json.loads(C3_CONDITION_SUMMARY_PATH.read_text(encoding="utf-8"))
    for row in summary["per_condition"]:
        assert row["N_TW"] + row["N_NW"] + row["N_U"] == 10
        assert row["p_W"] == row["N_TW"] / 10.0
        assert row["p_U"] == row["N_U"] / 10.0


def test_c4_preregistered_delta_p_w_recorded():
    summary = json.loads(C3_CONDITION_SUMMARY_PATH.read_text(encoding="utf-8"))
    c = summary["contrasts"]
    og = next(r for r in summary["per_condition"] if r["condition_id"] == "ordered_geometry_derived")
    ou = next(r for r in summary["per_condition"] if r["condition_id"] == "ordered_uniform")
    assert c["delta_p_W_ordered_geometry_derived_minus_uniform"] == og["p_W"] - ou["p_W"]


def test_c4_interpretation_receipt_frozen():
    c4 = load_c4_interpretation_receipt()
    assert c4["status"] == "FROZEN"
    assert c4["outcome_letter"] in {"A", "B", "C", "D"}
    assert c4["protocol_c_closed"] is True
    assert c4["evidence_level"]["wave_mechanism"] == "NOT_CLAIMED"


def test_c4_outcome_d_distinct_from_c():
    c4 = load_c4_interpretation_receipt()
    assert c4["outcomes_reference"]["D"] != c4["outcomes_reference"]["C"]


def test_c3_raw_receipt_before_interpretation_paths():
    receipt = load_c3_execution_receipt()
    assert receipt["interpretation_deferred_to"] == "C4"
    assert C3_EXECUTION_RECEIPT_PATH.exists()
    assert C4_INTERPRETATION_RECEIPT_PATH.exists()


def test_summarize_matches_frozen_receipt():
    summary = summarize_conditions(load_c3_execution_receipt())
    frozen = json.loads(C3_CONDITION_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["per_condition"] == frozen["per_condition"]


# --- protocol_c_c3_neural_spec ---
# 0.4.17-C C3: frozen neural geometry/delay experiment specification tests.


def test_c3_spec_frozen_and_id():
    spec = load_c3_spec()
    assert spec["status"] == "FROZEN"
    assert spec["protocol_id"] == PROTOCOL_ID
    assert spec["checkpoint"] == "C3"
    assert spec["write_once"] is True


def test_c3_causal_chain_primary_x_only():
    spec = load_c3_spec()
    chain = spec["causal_chain"]
    assert chain["primary_substrate"] == "X"
    assert chain["upstream_feed_prohibited"] is True
    assert "delayed" in chain["protocol_d_vs_c"]["protocol_d"].lower()
    assert "propagation" in chain["protocol_d_vs_c"]["protocol_c"].lower()


def test_c3_runtime_hdp_disabled():
    runtime = load_c3_spec()["runtime_contract"]
    assert runtime["enable_hdp"] is False
    assert runtime["enable_homeostasis"] is False
    assert runtime["enable_rbd"] is False


def test_c3_design_includes_geometry_and_delay_shuffle_controls():
    ids = c3_condition_ids()
    assert "ordered_uniform" in ids
    assert "ordered_geometry_derived" in ids
    assert "ordered_delay_shuffled" in ids
    assert "shuffled_geometry_derived" in ids
    assert len(ids) == 6


def test_c3_delay_shuffle_preserves_multiset_rule():
    spec = load_c3_spec()
    ctrl = spec["delay_construction"]["delay_shuffle_control"]
    assert "multiset" in ctrl["preserves"].lower() or "exact_delay_steps_multiset" in ctrl["preserves"]


def test_c3_three_way_classification_not_collapsed():
    interp = load_c3_spec()["per_seed_condition_output_contract"]
    assert "UNRESOLVED" in interp["classification_labels"]
    assert "UNRESOLVED -> NO_WAVE" in interp["forbidden_collapse"]


def test_c3_population_endpoints_p_w_and_p_u():
    pop = load_c3_spec()["population_endpoints"]
    assert pop["primary"]["symbol"] == "p_W"
    assert pop["identifiability"]["symbol"] == "p_U"


def test_c3_directional_conjecture_not_required_for_success():
    conj = load_c3_spec()["directional_conjecture"]
    assert conj["required_for_c3_success"] is False


def test_c3_v_c_diagnostic_not_theoretical_equivalence():
    diag = load_c3_spec()["v_c_diagnostic"]
    assert diag["interpretation"] == "diagnostic_only"
    assert "equals" in diag["forbidden_claim"] or "equals_axonal" in diag["forbidden_claim"]


def test_c3_explicit_prohibitions():
    banned = set(load_c3_spec()["explicit_prohibitions"])
    assert "no_HDP" in banned
    assert "no_W3_W3c_machinery" in banned
    assert "no_ephaptic_or_field_feedback" in banned
    assert "no_H4_M_X_as_wave_evidence" in banned


def test_c3_estimator_bound_to_c1():
    binding = load_c3_spec()["estimator_binding"]
    assert "estimate_traveling_wave" in binding["implementation"]
    assert binding["c1_validation_receipt"].endswith("c1_synthetic_validation_receipt.json")
    assert binding["frequency_band_hz"] == [8.0, 13.0]


def test_c3_total_cells():
    assert c3_total_cells() == 60


def test_c3_validate_spec_passes():
    validate_c3_spec()


def test_c3_prospective_run_not_authorized():
    spec = load_c3_spec()
    assert spec["execution_authorization"]["prospective_run_authorized"] is False


def test_c3_protocol_receipt_closed():
    receipt = json.loads(
        (C3_SPEC_PATH.parent / "c3_protocol_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["checkpoint"] == "C3"
    assert receipt["status"] == "CLOSED"
    assert receipt["prospective_run_executed"] is True
    assert receipt["protocol_c_closed"] is True
    assert receipt["outcome_letter"] == "C"
    assert receipt["next_checkpoint"] == "0.4.17-D"
