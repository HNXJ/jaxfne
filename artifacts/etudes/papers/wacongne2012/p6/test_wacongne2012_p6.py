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


def test_parity_rule_exact_versus_legacy_tolerance():
    """The prereg declares an exact spike match; the legacy check accepts a difference of 1."""
    from artifacts.etudes.papers.wacongne2012.p6.run_p6_public_api import parity_ok

    assert parity_ok(27, 26, tol=1) is True, "legacy rule records 27 vs 26 as a pass"
    assert parity_ok(27, 26, tol=0) is False, "declared rule fails it"
    assert parity_ok(26, 26, tol=0) is True


def test_wacongne_p6_declared_rule_is_exact_at_dt_half_ms():
    """declared_rule=True runs the FS cell at the preregistered dt 0.5 ms and demands diff 0."""
    res = run_public_api_checks(declared_rule=True)
    fs = res["P6-API-FS"]
    assert fs["dt_ms"] == 0.5 and fs["tolerance"] == 0
    assert (fs["verdict"] == "pass") == (fs["diff"] == 0), "verdict is the exact-match rule"
    assert res["P6-API-RS"]["tolerance"] == 0
    legacy = run_public_api_checks()
    assert legacy["P6-API-FS"]["dt_ms"] == 0.1 and legacy["P6-API-FS"]["tolerance"] == 1
    assert legacy["P6-API-FS"]["verdict"] == "pass", "recorded legacy verdict is unchanged"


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
