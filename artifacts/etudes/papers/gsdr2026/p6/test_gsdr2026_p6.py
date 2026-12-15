"""P6 public-API qualification tests for GSDR (2026)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_gsdr2026_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest

    assert score["paper"] == "gsdr2026"
    assert score["backend"] == "cpu"
    assert score["criteria"]["GSDR-P6-API"]["pass"] is True
    assert score["criteria"]["GSDR-P3-PRESERVED"]["pass"] is False
    assert score["verdict"] == "FAIL"
