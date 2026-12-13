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


def test_propofol_multiscale_four_falsifiable_controls():
    """Verify propofol alpha surge, I_T/I_h & PD ablations, macro feedback effect, and conservation+AD."""
    base = run_propofol_condition(infusion_mg_per_s=0.0, w_fb=1.0, total_ms=2000.0)
    prop = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0, total_ms=2000.0)
    no_it_ih = run_propofol_condition(infusion_mg_per_s=12.0, g_t_tc=0.0, g_h_tc=0.0, w_fb=1.0, total_ms=2000.0)
    no_pd = run_propofol_condition(infusion_mg_per_s=12.0, pd_gain=0.0, w_fb=1.0, total_ms=2000.0)
    no_fb = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=0.0, total_ms=2000.0)

    # 1. Positive control: propofol elevates Ce and 8-14 Hz EEG & CSD alpha power over baseline
    assert prop["c_effect_final"] > 1.0
    assert prop["alpha_power_V2"] > 1.5 * base["alpha_power_V2"]
    assert prop["csd_alpha_power"] > 1.5 * base["csd_alpha_power"]

    # 2. Negative controls: ablating custom I_T/I_h or PD gain abolishes the alpha surge
    assert no_it_ih["alpha_power_V2"] < 0.7 * prop["alpha_power_V2"]
    assert no_pd["alpha_power_V2"] < 0.7 * prop["alpha_power_V2"]

    # 3. Bidirectional coupling control: zero macro->biophysical feedback changes alpha power
    assert abs(prop["alpha_power_V2"] - no_fb["alpha_power_V2"]) / max(1e-30, prop["alpha_power_V2"]) > 1e-3

    # 4. Conservation & smooth-path AD
    assert prop["max_net_current_nA"] <= 1e-15
    assert prop["csd_source_compatible"] is True
    assert prop["csd_compat_error"] <= 1e-14
    assert jnp.isfinite(prop["grad_ec50"]) and abs(prop["grad_ec50"]) > 0.0
    assert jnp.isfinite(prop["grad_w_fb"]) and abs(prop["grad_w_fb"]) > 0.0


def test_propofol_mathematical_and_biological_qualification():
    """Verify PK convergence, dt_macro stability, 10 ms delay causality, strict_units, and short-horizon AD-vs-FD."""
    qual = qualify_propofol_multiscale()
    assert qual["convergence"]["ce_spread_ug_ml"] < 1e-4
    grid = qual["convergence"]["grid"]
    for key in ("mac2.0_mic0.2", "mac2.0_mic0.1", "mac1.0_mic0.2"):
        assert grid[key]["alpha_ratio"] > 1.5
    assert grid["mac2.0_mic0.05"]["prop_alpha_V2"] > 0.0
    assert qual["scale_interface"]["delay_lag_ms"] == 10.0
    assert qual["scale_interface"]["strict_units_refusal"] is True
    assert abs(qual["scale_interface"]["spike_modes"]["hard"]["grad_ec50"]) < 1e-18
    assert abs(qual["scale_interface"]["spike_modes"]["smooth"]["grad_ec50"]) > 1.0
    sh = qual["gradients_float64"]["short_horizon_80ms"]
    assert sh["rel_err_ec50"] < 1e-5
    assert sh["rel_err_pd_gain"] < 5e-5
    assert sh["rel_err_w_fb"] < 1e-6
