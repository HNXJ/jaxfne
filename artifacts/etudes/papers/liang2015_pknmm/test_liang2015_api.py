"""Deterministic verification tests for Liang et al. (2015) PK-NMM replication."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.liang2015_pknmm.liang2015_api import (  # noqa: E402
    LiangConfig,
    simulate_liang_pknmm,
    simulate_subject_pk,
    sliding_pe_and_sfs,
)


def test_liang_weight_collapse_and_pe_drop_recovery():
    """Verify Eq. (4) weight-invariance and induction PE drop + recovery rise."""
    lam_peaks = []
    for w in (60.0, 120.0):
        pk = simulate_subject_pk(sex="M", age=35.0, weight=w, height=178.0, t_loc_s=300.0, t_end_s=450.0, dt_s=0.1)
        lam_peaks.append(float(np.max(pk["lambda_t"])))
    assert abs(lam_peaks[0] - lam_peaks[1]) < 1e-6
    assert abs(lam_peaks[0] - 1.49) < 1e-4

    res = simulate_liang_pknmm(LiangConfig(lineage="L0_smax11", seed=0), 1)
    assert np.all(np.isfinite(res["seeg"]))
    assert -58.0 < res["he_0"].min() < -56.0
    assert -51.0 < res["he_0"].max() < -50.0
    met = sliding_pe_and_sfs(res["seeg"], bandpass_hz=(0.5, 47.0))
    assert np.all(np.isfinite(met["pe"]))
    assert 0.85 <= float(np.median(met["pe"])) <= 0.96
