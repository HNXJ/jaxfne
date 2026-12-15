"""Pytest checks for Wacongne (2012) P6 public-API path and score sensitivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.wacongne2012.p6.run_p6_public_api import run_public_api_checks  # noqa: E402


def test_wacongne_p6_public_api_parity():
    res = run_public_api_checks()
    assert res["P6-API-RS"]["verdict"] == "pass"
    assert res["P6-API-FS"]["verdict"] == "pass"
    assert res["P6-API-EI"]["verdict"] == "pass"


def test_wacongne_p6_score_file_preserves_negatives():
    score_path = Path(__file__).resolve().parent / "score_p6.json"
    if not score_path.is_file():
        return
    data = json.loads(score_path.read_text(encoding="utf-8"))
    assert data["criteria"]["P6-API-RS"]["verdict"] == "pass"
    assert data["criteria"]["P6-API-FS"]["verdict"] == "pass"
    assert data["criteria"]["P6-API-EI"]["verdict"] == "pass"
    assert data["criteria"]["V1-ODDBALL"]["verdict"] == "pass"
    # Preserved negative / strict-seed failures (no post-hoc goalpost moving)
    assert data["criteria"]["V3-ALT"]["verdict"] == "fail"
    assert data["criteria"]["V5-OMISSION"]["verdict"] == "fail"
    assert data["criteria"]["V7-FIG9-NEG"]["verdict"] == "fail"
    assert data["criteria"]["V0-LITERAL-L0"]["verdict"] == "fail"
    assert data["library_verdict"] == "fail"
