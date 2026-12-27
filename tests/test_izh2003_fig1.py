"""Verification tests for Izhikevich 2003 Fig. 1 (model traces only, Option A)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG1_DIR = REPO_ROOT / "artifacts" / "etudes" / "papers" / "izhikevich2003" / "fig1"
RUN_FIG1 = FIG1_DIR / "run_fig1.py"
SCORE_JSON = FIG1_DIR / "scores" / "fig1_score.json"


def _load_run_fig1():
    spec = importlib.util.spec_from_file_location("run_fig1_under_test", RUN_FIG1)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fig1_receipt_matches_fresh_evaluation():
    saved = json.loads(SCORE_JSON.read_text(encoding="utf-8"))
    mod = _load_run_fig1()
    fresh = mod.evaluate_fig1()
    assert saved["panel_statuses"] == fresh["panel_statuses"]
    for key in ("F1-RS", "F1-IB", "F1-FS"):
        assert saved["criteria"][key]["verdict"] == fresh["criteria"][key]["verdict"], key
        assert saved["criteria"][key]["numbers"]["n_spikes"] == fresh["criteria"][key]["numbers"]["n_spikes"], key
    assert saved["panel_statuses"] == {"1 RS": "partial", "1 IB": "partial", "1 FS": "fail"}


def test_fig1_negative_controls_all_fail_as_required():
    saved = json.loads(SCORE_JSON.read_text(encoding="utf-8"))
    expected = ("K1-RS", "K1-IB", "K1-FS", "K2-RS", "K2-IB", "K2-FS")
    assert set(saved["controls"]) == set(expected)
    for cid in expected:
        assert saved["controls"][cid]["verdict"] == "fail", cid
        assert saved["controls"][cid]["failed_as_required"] is True, cid


def test_fig1_criteria_reject_planted_failures():
    mod = _load_run_fig1()
    run_izh, _ = mod._load_lane()
    # Constant-ISI RS train (no adaptation) must fail eval_c1.
    const_rows = [100 + 300 * k for k in range(10)]
    assert run_izh.eval_c1(const_rows, mod.EVENT_ROW, mod.DT_MS)["verdict"] == "fail"
    # Slow tonic IB train (no initial burst) must fail eval_c2.
    tonic_rows = [100 + 300 * k for k in range(10)]
    assert run_izh.eval_c2(tonic_rows, mod.EVENT_ROW, mod.DT_MS)["verdict"] == "fail"
