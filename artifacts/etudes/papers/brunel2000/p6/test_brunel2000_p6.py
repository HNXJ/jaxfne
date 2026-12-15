"""P6 public-API qualification tests for Brunel (2000) Fig. 8."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_brunel2000_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest

    assert score["paper"] == "brunel2000"
    assert score["n_neurons"] == 12500
    assert len(score["criteria"]) == 9
    # 8/9 pass at DT_MS=0.5 ms; BRU-E2 (200 vs 180 Hz) preserved honestly
    passed = [k for k, v in score["criteria"].items() if v["pass"]]
    assert len(passed) == 8
    assert score["criteria"]["BRU-E2"]["pass"] is False
