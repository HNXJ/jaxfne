"""Falsifiable control tests for the Schnider (1998) + Ching (2010) propofol multiscale flagship."""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.propofol_multiscale_flagship import (  # noqa: E402
    qualify_propofol_multiscale,
    run_propofol_condition,
)
from examples.propofol_three_cell_motif_tutorial import run_three_cell_motif  # noqa: E402


def test_propofol_multiscale_four_falsifiable_controls():
    """Verify propofol alpha surge, I_T/I_h & PD ablations, macro feedback effect, and conservation+AD."""
    base = run_propofol_condition(infusion_mg_per_s=0.0, w_fb=1.0, total_ms=2000.0)
    prop = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0, total_ms=2000.0)
    prop_smooth = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0, total_ms=2000.0, spike_mode="smooth")
    no_it_ih = run_propofol_condition(infusion_mg_per_s=12.0, g_t_tc=0.0, g_h_tc=0.0, w_fb=1.0, total_ms=2000.0)
    no_pd = run_propofol_condition(infusion_mg_per_s=12.0, pd_gain=0.0, w_fb=1.0, total_ms=2000.0)
    no_fb = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=0.0, total_ms=2000.0)

    # 1. Positive control: propofol elevates Ce and 8-14 Hz EEG & SI CSD alpha power over baseline
    assert prop["c_effect_final"] > 1.0
    assert prop["alpha_power_V2"] > 10.0 * base["alpha_power_V2"]
    assert prop["csd_alpha_power_V2"] > 10.0 * base["csd_alpha_power_V2"]
    assert prop["csd_units"] == "V"
    assert prop["parseval_rel_err_eeg"] < 1e-12
    assert prop["parseval_rel_err_csd"] < 1e-12

    # 2. Negative controls: ablating custom I_T/I_h or PD gain abolishes the alpha surge
    assert no_it_ih["alpha_power_V2"] < 0.7 * prop["alpha_power_V2"]
    assert no_pd["alpha_power_V2"] < 0.7 * prop["alpha_power_V2"]

    # 3. Bidirectional coupling control: zero macro->biophysical feedback changes alpha power
    assert abs(prop["alpha_power_V2"] - no_fb["alpha_power_V2"]) / max(1e-30, prop["alpha_power_V2"]) > 1e-2

    # 4. Conservation & smooth-path AD
    assert prop["max_net_current_nA"] <= 1e-15
    assert prop["csd_source_compatible"] is True
    assert prop["csd_compat_error"] <= 1e-14
    assert jnp.isfinite(prop_smooth["grad_ec50"]) and abs(prop_smooth["grad_ec50"]) > 0.0
    assert jnp.isfinite(prop_smooth["grad_w_fb"]) and abs(prop_smooth["grad_w_fb"]) > 0.0

    # 5. Three-cell tutorial motif smoke
    tut = run_three_cell_motif(infusion_mg_per_s=4.0, total_ms=400.0)
    assert tut["parseval_rel_err"] < 1e-12 and tut["csd_compat_err"] <= 1e-14


def test_propofol_mathematical_and_biological_qualification():
    """Verify timestep convergence (0.2..0.025 ms), Parseval, 16 s continuous induction, delay, and AD-vs-FD."""
    qual = qualify_propofol_multiscale()
    assert qual["convergence"]["ce_spread_ug_ml"] < 1e-12
    grid = qual["convergence"]["grid"]
    for key in ("mac2.0_mic0.2", "mac2.0_mic0.1", "mac2.0_mic0.05", "mac2.0_mic0.025", "mac1.0_mic0.2"):
        assert grid[key]["alpha_ratio"] > 10.0, f"alpha surge reversed/collapsed at {key}: {grid[key]}"
        assert 8.0 <= grid[key]["peak_alpha_hz"] <= 14.0
        assert grid[key]["parseval_rel_err_eeg"] < 1e-12
        assert grid[key]["parseval_rel_err_csd"] < 1e-12
    assert grid["mac2.0_mic0.05"]["prop_py_rate_cv"] > 0.05
    assert grid["mac2.0_mic0.025"]["prop_py_rate_cv"] > 0.05
    rm = qual["rate_matched_no_it_ih"]
    assert rm["py_rate_hz"] > 5.0
    assert rm["alpha_power_V2"] < 0.25 * grid["mac2.0_mic0.2"]["prop_alpha_V2"]
    cont = qual["continuous_induction_16s"]
    assert cont["ce_final_ug_ml"] > 2.5
    assert cont["late_vs_early_alpha_ratio"] > 1.5
    assert qual["scale_interface"]["delay_lag_ms"] == 10.0
    assert qual["scale_interface"]["strict_units_refusal"] is True
    assert jnp.isfinite(qual["scale_interface"]["spike_modes"]["hard"]["grad_ec50"])
    assert jnp.isfinite(qual["scale_interface"]["spike_modes"]["smooth"]["grad_ec50"])
    sh = qual["gradients_float64"]["short_horizon_80ms"]
    assert sh["rel_err_ec50"] < 1e-4
    assert sh["rel_err_pd_gain"] < 1e-4
    assert sh["rel_err_w_fb"] < 1e-4
