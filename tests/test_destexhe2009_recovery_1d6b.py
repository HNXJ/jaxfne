"""Verification tests for Destexhe 2009 1D and 6B recovery receipt."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REC_DIR = REPO_ROOT / "artifacts" / "etudes" / "papers" / "destexhe2009" / "recovery"
RUNNER = REC_DIR / "run_recovery_1d6b.py"
SCORE_JSON = REC_DIR / "scores" / "recovery_1d6b_score.json"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_recovery_1d6b_under_test", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_destexhe_recovery_receipt_schema_and_controls():
    saved = json.loads(SCORE_JSON.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["backend"] == "cpu"
    assert saved["dtype"] == "float32"

    p1d = saved["panel_1D"]
    assert p1d["criteria"]["claim_pass"] is True
    assert p1d["criteria"]["all_quant_pass"] is True
    assert p1d["criteria"]["K3_breaks_claim"] is True
    assert p1d["control_K3_a0"]["claim_pass"] is False
    assert p1d["verdict"] == "recovery pass (considerable)"

    p6b = saved["panel_6B"]
    assert p6b["heldout_seeds"] == [20, 21, 22, 23, 24]
    assert p6b["criteria"]["C1_6A_dead_all"] is True
    assert p6b["criteria"]["K_no_rec_dead_all"] is True
    assert p6b["criteria"]["n_pass"] == 2
    assert p6b["criteria"]["population_pass"] is False
    assert p6b["verdict"] == "recovery open"

    assert saved["panel_verdicts"] == {
        "1D": "recovery pass (considerable)",
        "6B": "recovery open",
    }


def test_destexhe_1d_recovery_and_k3_reproduce():
    saved = json.loads(SCORE_JSON.read_text(encoding="utf-8"))
    mod = _load_runner()
    paper_1d = json.loads(mod.FIG1_JSON.read_text(encoding="utf-8"))["fig1"]["1D"]
    base = dict(mod.DESTEXHE_CELL_DEFAULTS["LTS"])

    rec = mod.score_1d(dict(base, **mod.REC_1D_CHANGES), paper_1d)
    assert rec["verdict"] == "PASS"
    assert rec["claim_pass"] is True
    assert rec["all_quant_pass"] is True
    assert abs(rec["isi_ratio"] - saved["panel_1D"]["recovery"]["isi_ratio"]) < 1e-4
    assert rec["rebound_count"] == saved["panel_1D"]["recovery"]["rebound_count"]

    k3_row = dict(base, **mod.REC_1D_CHANGES)
    k3_row["a_nS"] = 0.0
    k3 = mod.score_1d(k3_row, paper_1d)
    assert k3["verdict"] == "FAIL"
    assert k3["claim_pass"] is False
    assert k3["rebound_count"] == 0
