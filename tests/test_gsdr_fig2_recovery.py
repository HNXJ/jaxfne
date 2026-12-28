"""Verification tests for GSDR 2026 Fig. 2 held-out recovery receipt."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REC_DIR = REPO_ROOT / "artifacts" / "etudes" / "papers" / "gsdr2026" / "fig2" / "recovery"
RUNNER = REC_DIR / "run_fig2_recovery.py"
SCORE_JSON = REC_DIR / "scores" / "fig2_recovery_score.json"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_fig2_recovery_under_test", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gsdr_fig2_recovery_receipt_schema_and_controls():
    saved = json.loads(SCORE_JSON.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["k_basin"]["reach"] is True
    assert saved["criteria"]["R1_population_pass"] is True
    assert saved["criteria"]["R3_nostoch_breaks_pass"] is True
    assert saved["criteria"]["R6_k_basin_pass"] is True
    assert saved["mcnemar_recovery_vs_nostoch"]["exact_two_sided_p"] < 0.001
    assert saved["panel_verdicts"] == {
        "2A": "recovery pass (considerable)",
        "2B": "recovery pass (considerable)",
        "2C": "recovery open",
    }


def test_gsdr_fig2_recovery_panel_seeds_reproduce():
    saved = json.loads(SCORE_JSON.read_text(encoding="utf-8"))
    mod = _load_runner()
    for pid, seed in mod.PANEL_SEEDS.items():
        fresh = mod.run_one(("recovery", seed, (0.0, 0.0), mod.START))
        want = saved["panels"][pid]["recovery"]["distance"]
        assert abs(fresh["distance"] - want) < 1e-5, (pid, fresh["distance"], want)
        assert fresh["reach"] == saved["panels"][pid]["recovery"]["reach"], pid
