"""P6 public-API qualification tests for Destexhe (2009)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_destexhe2009_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest

    assert score["paper"] == "destexhe2009"
    assert score["criteria"]["DES-P6-API"]["pass"] is True
    assert score["criteria"]["DES-P3-PRESERVED"]["pass"] is False
    assert score["verdict"] == "FAIL"
