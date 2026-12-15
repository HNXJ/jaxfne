"""P6 qualification tests for Jansen & Rit (1995) Fig. 3."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_jansenrit1995_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest

    assert score["paper"] == "jansenrit1995"
    assert score["science_verdict"] == "PASS"
    assert all(score["criteria"][k]["pass"] for k in ("JR-E1", "JR-E2", "JR-E3", "JR-E4"))
    # Honest P6-API gap: jansen_rit is not yet registered in Configuration/construct/simulate
    assert score["criteria"]["JR-P6-API-CONFIG"]["pass"] is False
