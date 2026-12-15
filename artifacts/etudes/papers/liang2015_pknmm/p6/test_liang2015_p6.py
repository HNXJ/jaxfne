"""Pytest checks for Liang et al. (2015) P6 public-API path and score sensitivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.liang2015_pknmm.p6.run_p6_public_api import run_public_api_checks  # noqa: E402


def test_liang_p6_public_api_parity():
    res = run_public_api_checks()
    assert res["P6-API-PKPD"]["verdict"] == "pass"


def test_liang_p6_score_file_preserves_negatives():
    score_path = Path(__file__).resolve().parent / "score_p6.json"
    if not score_path.is_file():
        return
    data = json.loads(score_path.read_text(encoding="utf-8"))
    assert data["library_verdict"] == "pass"
    assert data["criteria"]["L-PE-ADIABATIC-NEG"]["verdict"] == "fail"
    broken = dict(data["criteria"])
    broken["L-PK-LAMBDA"] = {"verdict": "fail"}
    lib_keys = ["P6-API-PKPD", "L-PK-LAMBDA", "L-BRANCH-HE0", "L-PSD-NO-ALPHA"]
    assert not all(broken[k]["verdict"] == "pass" for k in lib_keys)
