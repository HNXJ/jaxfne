"""P6 public-API qualification tests for Vogels et al. (2011)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_vogels2011_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest

    assert score["paper"] == "vogels2011"
    assert score["criteria"]["VOG-P6-API"]["pass"] is True
    # Honest P3 failure preserved
    assert score["criteria"]["VOG-RE-P3-PRESERVED"]["pass"] is False
    assert score["verdict"] == "off (R-E)"
