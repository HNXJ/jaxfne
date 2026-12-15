"""P6 qualification tests for Jansen & Rit (1995) Fig. 3 (receipt + live runtime check)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_PAPER_DIR = HERE.parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(_PAPER_DIR))

from run_jr_fig3 import run_c  # noqa: E402


def test_jansenrit1995_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "jansenrit1995"
    assert score["science_verdict"] == "PASS"
    assert all(score["criteria"][k]["pass"] for k in ("JR-E1", "JR-E2", "JR-E3", "JR-E4"))
    assert score["criteria"]["JR-P6-API-CONFIG"]["pass"] is False


def test_jansenrit1995_p6_live_alpha_smoke():
    row = run_c(135.0, seed=100, t_s=6.0, dt_s=0.0001, hold_s=0.002, discard_s=1.0)
    assert row["finite"] is True
    assert 8.0 <= row["f_peak_hz"] <= 13.0
