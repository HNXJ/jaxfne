"""Tests for scripts/gdss_telemetry.py (G04)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.gdss_telemetry import summarize_samples, update_sha256sums, validate_receipt


def _valid_receipt() -> dict:
    return {
        "item_id": "C03",
        "baseline_sha": "bdfa1faf6efe70a3b32115bf8adf21bd34c054be",
        "result_sha": "1234567890abcdef1234567890abcdef12345678",
        "environment": {
            "host": "vlix",
            "cpu": "x86_64",
            "gpu": "none",
            "python": "3.14.4",
            "jax": "0.10.2",
            "backend": "cpu",
            "dtype": "float32",
        },
        "workload": "test_workload",
        "repetitions": 5,
        "metric": "output_bytes",
        "before_val": 6000000.0,
        "after_val": 2000000.0,
        "delta_pct": -66.6667,
        "uncertainty": {"std": 0.0, "ci95": 0.0},
        "command": "python scripts/gdss_telemetry.py",
        "guard_passed": True,
        "reviewer_verdict": "ACCEPT",
    }


def test_g04_valid_receipt_and_planted_missing_field_rejections(tmp_path: Path):
    doc = _valid_receipt()
    assert validate_receipt(doc) == []

    for bad_key in ("baseline_sha", "uncertainty"):
        bad = dict(doc)
        bad.pop(bad_key)
        assert validate_receipt(bad), f"expected rejection when {bad_key} missing"

    bad_rep = dict(doc, repetitions=0)
    assert validate_receipt(bad_rep)

    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    sums = update_sha256sums(tmp_path)
    assert "r.json" in sums.read_text(encoding="utf-8")
    res = subprocess.run([sys.executable, "scripts/gdss_telemetry.py", "--check", str(p)], capture_output=True, text=True)
    assert res.returncode == 0


def test_g04_summarize_samples_delta():
    stats = summarize_samples([10.0, 10.0, 10.0], [4.0, 4.0, 4.0])
    assert stats["delta_pct"] == -60.0
    assert stats["uncertainty"]["std"] == 0.0
