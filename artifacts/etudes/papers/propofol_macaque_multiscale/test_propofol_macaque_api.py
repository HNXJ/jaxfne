"""Deterministic verification tests for the unified H-State macaque propofol multiscale model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.propofol_macaque_multiscale.multiscale_propofol_api import (  # noqa: E402
    VALID_ABLATIONS,
    MacaqueMultiscaleConfig,
    compute_nhp_calibration_and_identifiability,
    simulate_macaque_multiscale,
    summarize_epoch_biomarkers,
)


def test_five_ablations_strict_units_and_conservation():
    """All 5 ablation models M1..M5 run through one unified strict_units=True graph with conserved dipoles."""
    results = {}
    for abl in VALID_ABLATIONS:
        cfg = MacaqueMultiscaleConfig(ablation=abl, n_tc=10, n_re=10)
        sim = simulate_macaque_multiscale(cfg, n_macro_steps=1000, fixed_ce_ug_ml=3.4)
        assert sim["laminar_potential_units"] == "V"
        assert sim["laminar_field_units"] == "V/m"
        assert sim["laminar_csd_source_units"] == "A/m^3"
        assert sim["laminar_peak_abs_phi_V"] >= 0.0
        if abl in ("M1_tc_only", "M4_unidirectional", "M5_bidirectional"):
            assert sim["laminar_peak_abs_phi_V"] > 0.0
        assert sim["tc_net_current_max_abs_nA"] < 1e-12
        assert np.all(np.isfinite(sim["eeg_v"]))
        assert np.all(np.isfinite(sim["h_e_mV"]))
        assert np.all(np.isfinite(sim["v_tc_0_mV"]))
        bm = summarize_epoch_biomarkers(sim, transient_ms=300)
        assert bm["parseval_rel_err"] < 1e-10
        results[abl] = bm

    # M1 has zero cortical proxy contribution; M2/M3 have zero TC contribution
    assert results["M1_tc_only"]["cort_rate_hz"] == 0.0
    assert results["M2_nmm_only"]["tc_rate_hz"] == 0.0
    assert results["M3_pknmm"]["tc_rate_hz"] == 0.0
    # M5 bidirectional produces distinct cortical dynamics from M3 PK-NMM
    assert abs(results["M5_bidirectional"]["cort_rate_hz"] - results["M3_pknmm"]["cort_rate_hz"]) > 1e-3


def test_awake_vs_loc_and_identifiability_finite():
    """Propofol LOC suppresses cortical firing rate and yields finite Jacobian/FIM and held-out NHP2 prediction."""
    cfg = MacaqueMultiscaleConfig(ablation="M5_bidirectional", n_tc=10, n_re=10)
    theta = {
        "ec50_ug_ml": cfg.ec50_ug_ml,
        "tc_to_cort_gain": cfg.tc_to_cort_gain,
        "cort_to_tc_gain": cfg.cort_to_tc_gain,
        "nmm_lambda_max_add": cfg.nmm_lambda_max_add,
    }
    cal = compute_nhp_calibration_and_identifiability(cfg, theta, n_macro_steps=1000)
    assert cal["awake_biomarkers"]["cort_rate_hz"] > cal["nhp1_loc_vector"][0]
    assert np.all(np.isfinite(cal["whitened_log_jacobian"]))
    assert np.all(np.isfinite(cal["singular_values"]))
    assert np.isfinite(cal["cond_j_whitened"]) and cal["cond_j_whitened"] > 0.0
    assert np.all(np.isfinite(cal["nhp2_heldout_vector"]))
    assert cal["epistemic_classification"]["nhp1_evaluation"] == "nominal_parameter_local_sensitivity_not_optimized_fit"
    assert "cort_rate_hz" in cal["nhp2_benchmark_comparison"]
    assert cal["nhp2_benchmark_comparison"]["cort_rate_hz"]["predicted_sd_3seed"] > 0.0
