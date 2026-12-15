"""Deterministic verification tests for Soplata et al. (2017) replication."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.soplata2017.soplata2017_api import (  # noqa: E402
    SoplataConfig,
    compute_peak_alpha_metrics,
    compute_swo_drive_pac,
    simulate_soplata_batch,
    simulate_soplata_network,
)


def test_soplata_fig2_fig6_sustained_alpha_and_spm_peak():
    """Verify silent baseline (spm=1), sustained alpha (spm=3), and monotonic slowing for spm>=3."""
    cfg = SoplataConfig(n_tc=50, n_re=50, lineage="L0_literal")
    out = simulate_soplata_batch(
        cfg,
        spm_vec=np.array([1.0, 2.0, 3.0, 6.0]),
        g_h_vec=np.full(4, 0.0032),
        i_app_vec=np.full(4, 0.3),
        total_ms=4000.0,
    )
    m1 = compute_peak_alpha_metrics(out["v_tc_0_batch"][0], transient_s=1.0)
    m2 = compute_peak_alpha_metrics(out["v_tc_0_batch"][1], transient_s=1.0)
    m3 = compute_peak_alpha_metrics(out["v_tc_0_batch"][2], transient_s=1.0)
    m6 = compute_peak_alpha_metrics(out["v_tc_0_batch"][3], transient_s=1.0)
    assert m1["alpha_power"] < 1.0
    assert m3["alpha_power"] > 50.0
    assert 9.0 <= m2["peak_hz"] <= 13.0
    assert 9.5 <= m3["peak_hz"] <= 13.5
    assert m6["peak_hz"] < m3["peak_hz"]


def test_soplata_triple_switch_trough_to_peak_pac_flip():
    """Verify ~180 deg phase reversal from trough-max (spm=2) to peak-max (spm=3)."""
    cfg = SoplataConfig(n_tc=20, n_re=20, lineage="L0_literal")
    n_ms = 11000
    t_idx = np.arange(n_ms)
    spm_s = np.where(t_idx < 1000, 1.0, np.where(t_idx < 6000, 2.0, 3.0))
    gh_s = np.where(t_idx < 1000, 0.01, np.where(t_idx < 6000, 0.003, 0.0018))
    itc_s = np.where(t_idx < 1000, 0.7, np.where(t_idx < 6000, 0.0, -0.3))
    ire_s = np.where(t_idx < 1000, 0.7, np.where(t_idx < 6000, 0.2, -0.3))
    res = simulate_soplata_network(
        cfg,
        total_ms=11000.0,
        spm_schedule=spm_s,
        g_h_schedule=gh_s,
        i_app_tc_schedule=itc_s,
        i_app_re_schedule=ire_s,
        use_poisson=True,
        square_amp=0.5,
        square_freq_hz=0.6,
        poisson_square_mod=True,
    )
    p_lo = compute_swo_drive_pac(res["v_tc_0"][1000:6000], res["t_ms"][1000:6000])
    p_hi = compute_swo_drive_pac(res["v_tc_0"][6000:11000], res["t_ms"][6000:11000])
    assert p_lo["phase_label"] == "trough-max"
    assert p_hi["phase_label"] == "peak-max"
    assert p_lo["down_amp_mean"] > p_lo["up_amp_mean"]
    assert p_hi["up_amp_mean"] > p_hi["down_amp_mean"]
    dphi = abs(p_hi["preferred_phase_rad"] - p_lo["preferred_phase_rad"])
    flip_deg = float(np.degrees(min(dphi, 2.0 * np.pi - dphi)))
    assert flip_deg > 90.0
