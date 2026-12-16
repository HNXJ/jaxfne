"""Unit tests for the lee2025 Stage-0 motif search and rate microcircuit spec."""

import os
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[4]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

import jaxfne as jtfne
assert "site-packages" not in jtfne.__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne import neuronal_tensor as nt
from artifacts.etudes.papers.lee2025 import lee2025_motif_check as L


def test_search_space_dimensions_and_constraints():
    """Search enumerates 512 matrices x 64 inputs = 32,768 respecting all 5 constraints."""
    W = L.enumerate_connectivity_matrices()
    M = L.enumerate_input_patterns()
    assert W.shape == (512, 4, 4)
    assert M.shape == (64, 2, 4)
    assert W.shape[0] * M.shape[0] == 32768
    # Constraint 5: E -> all = +1
    assert np.all(W[:, :, 0] == 1.0)
    # Constraint 3: PV -> E = -1, SST -> E = -1
    assert np.all(W[:, 0, 1] == -1.0)
    assert np.all(W[:, 0, 2] == -1.0)
    # Constraint 4: VIP -> SST = -1
    assert np.all(W[:, 2, 3] == -1.0)
    # Constraints 1 & 2: BU -> E = +1, TD -> VIP = +1
    assert np.all(M[:, 0, 0] == 1.0)
    assert np.all(M[:, 1, 3] == 1.0)


def test_vectorized_euler_matches_scalar_reference():
    """Vectorized batch integrator matches scalar reference on sample motifs."""
    W = L.enumerate_connectivity_matrices()[:6]
    M = L.enumerate_input_patterns()[:4]
    ext = (2.0 * M[:, 0, :] + 1.0 * M[:, 1, :])[None, :, :]
    r_vec = L.simulate_motif_euler_batch(W, ext, dt_ms=1.0, n_steps=200)
    for c in range(6):
        for p in range(4):
            r_ref = L.simulate_motif_scalar_ref(W[c], ext[0, p], dt_ms=1.0, n_steps=200)
            assert np.allclose(r_vec[c, p], r_ref, rtol=1e-12, atol=1e-12)


def test_exhaustive_search_finds_positive_and_negative_pe_motifs():
    """Stage-0 search runs over 32,768 combinations and finds both PE+ and PE-."""
    res = L.run_exhaustive_motif_search(n_steps=400)
    assert res["n_combinations"] == 32768
    assert res["n_single_circuit_passing"] > 0
    assert res["n_pe_plus"] > 0 and res["n_pe_minus"] > 0


def test_microcircuit_rate_wiring_and_scored_refusal(tmp_path):
    """4-type rate microcircuit constructs and simulates via jaxfne public API."""
    model = jtfne.construct(
        L.build_microcircuit_spec(),
        nt.RuntimeConfiguration(seed=0, duration_ms=40.0, dt_ms=0.5, emitter="rate"),
    )
    sim = jtfne.Simulation(
        duration_ms=40.0, dt_ms=0.5, seed=0,
        runtime=jtfne.RuntimeConfig(recurrent_backend="edge_list"),
    )
    signals = model.simulate(sim)
    assert signals.metadata["emitter_family"] == "rate"
    assert bool(np.isfinite(np.asarray(signals.V_m)).all())

    with pytest.raises(SystemExit):
        L.run_stage0_pilot(out_dir=tmp_path / "scored")


def test_positive_homogeneity_and_analytical_kkt_match():
    """Eq. 1 is positively 1-homogeneous and Euler steady state matches active-set KKT."""
    W = L.enumerate_connectivity_matrices()
    M = L.enumerate_input_patterns()
    cones = L.analyze_feasible_input_cones(n_steps=400)
    both = cones["cone_pe_plus_mask"].any(axis=1) & cones["cone_pe_minus_mask"].any(axis=1)
    assert int(both.sum()) > 0
    c_idx = int(np.where(both)[0][0])
    p_idx = int(np.where(cones["cone_pe_plus_mask"][c_idx])[0][0])

    u1 = 1.0 * M[p_idx, 0] + 2.0 * M[p_idx, 1]
    u3 = 3.0 * u1
    r1 = L.simulate_motif_scalar_ref(W[c_idx], u1, dt_ms=1.0, n_steps=1500)
    r3 = L.simulate_motif_scalar_ref(W[c_idx], u3, dt_ms=1.0, n_steps=1500)
    assert np.allclose(r3, 3.0 * r1, rtol=1e-6, atol=1e-6)

    ok, r_kkt = L.solve_active_set_steady_state(W[c_idx], u1)
    assert ok
    assert np.allclose(r1, r_kkt, rtol=1e-5, atol=1e-5)


def test_cone_complete_is_subset_of_contrast_sweeps():
    """Cone-complete connectivity count <= mild contrast <= extreme contrast."""
    cones = L.analyze_feasible_input_cones(n_steps=400)
    n_cone = cones["cone_complete"]["n_connectivity_with_both"]
    n_mild = cones["mild_contrast"]["n_connectivity_with_both"]
    n_ext = cones["extreme_contrast"]["n_connectivity_with_both"]
    assert 0 < n_cone <= n_mild <= n_ext
    assert cones["n_divergent_at_eq"] >= 0


def test_feasible_contrast_sets_partition_all_512_matrices():
    """The 4 C_W classes partition all 512 connectivity matrices cleanly."""
    res = L.characterize_feasible_contrast_sets(ratios=(1.05, 2.0, 100.0), n_steps=400)
    c = res["counts"]
    assert c["total"] == 512
    assert c["universal"] + c["threshold_gated"] + c["band_limited"] + c["infeasible"] == 512
    assert 0 < c["universal"] < 512 and c["infeasible"] > 0
    assert c["universal"] <= res["counts_by_rho"]["1.05"] <= res["counts_by_rho"]["100.0"]

    trans = L.matched_edge_transitions(res)
    assert len(trans) == 9
    for ename, row in trans.items():
        assert row["gain_universal"] + row["lose_universal"] + row["keep_universal"] + row["neither_universal"] == 256, ename
        assert row["net_universal_delta"] == row["gain_universal"] - row["lose_universal"], ename


def test_cocopc_exact_stage0_and_stage1_hebbian_pc():
    from jaxfne.emitters_rate import check_relu_fixed_point_and_stability
    from lee2025_motif_check import (
        run_cocopc_exact_stage0_search,
        run_stage1_hebbian_pc_experiment,
    )

    s0 = run_cocopc_exact_stage0_search(t_s=0.6, dt_ms=1.0)
    assert s0["n_total_circuits"] == 512
    assert s0["n_input_patterns"] == 64
    assert 1 <= s0["n_universal"] <= 512

    s1 = run_stage1_hebbian_pc_experiment(seed=0, n_epochs=60)
    assert s1["beats_null_lr0"] is True
    assert s1["mse_final"] < s1["mse_initial"]
    for cond in ("Control", "PV_off", "SST_off", "VIP_off"):
        assert cond in s1["ablations"]
        assert np.isfinite(s1["ablations"][cond]["recon_mse"])

    # Unstable ReLU negative control: KKT passes, Layer-2 stability catches instability
    rep_bad = check_relu_fixed_point_and_stability(
        np.array([[1.5]]), np.array([-0.5]), np.array([1.0]), tau_ms=20.0, dt_ms=0.5
    )
    assert rep_bad["active_set_consistent"] is True
    assert rep_bad["dynamically_stable"] is False
