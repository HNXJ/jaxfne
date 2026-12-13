"""Falsifiable control tests for the Schnider (1998) + Ching (2010) propofol multiscale flagship."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.propofol_multiscale_flagship import run_propofol_condition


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
