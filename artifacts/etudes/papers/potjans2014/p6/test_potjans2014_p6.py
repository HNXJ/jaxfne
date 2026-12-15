"""P6 public-API qualification tests for Potjans & Diesmann (2014)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_potjans2014_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest

    assert score["paper"] == "potjans2014"
    assert score["criteria"]["POT-P6-API"]["pass"] is True
    assert score["criteria"]["POT-P3-PRESERVED"]["pass"] is False
    assert score["verdict"] == "off"
