"""Pytest checks for Soplata et al. (2017) P6 public-API path and score sensitivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.soplata2017.p6.run_p6_public_api import run_public_api_checks  # noqa: E402


def test_soplata_p6_public_api_parity():
    res = run_public_api_checks()
    assert res["P6-API-HH"]["verdict"] == "pass"


def test_soplata_p6_score_file_preserves_negatives():
    score_path = Path(__file__).resolve().parent / "score_p6.json"
    if not score_path.is_file():
        return
    data = json.loads(score_path.read_text(encoding="utf-8"))
    assert data["criteria"]["P6-API-HH"]["verdict"] == "pass"
    assert data["criteria"]["S-FIG5-BASE-NEG"]["verdict"] == "fail"
    # Prospective fresh-seed strict thresholds failed on S-FIG2-6-ALPHA, S-FIG3-4-PLANE, S-FIG7-8-PAC
    assert data["library_verdict"] == "fail"
    assert data["criteria"]["S-FIG7-8-PAC"]["circ_phase_shift_deg_mean"] > 60.0
