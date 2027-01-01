"""0.4.17-B B3: Experiment A receipt bundle tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jaxfne.experiment_a.canonical import freeze_canonical_dataset
from jaxfne.experiment_a.receipt import run_observation_suite

BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/etudes/experiment_a"


def test_b3_observation_suite_levels_and_semantics():
    ds = freeze_canonical_dataset(duration_ms=250.0, package_head="test_b3")
    suite = run_observation_suite(ds)
    assert suite["levels"]["A"]
    assert suite["levels"]["B"]
    assert isinstance(suite["levels"]["C"], bool)
    for key in ("psd_q", "psd_lfp", "psd_csd"):
        arr = np.asarray(suite["observation_arrays"][key])
        assert arr.size > 0
        assert np.all(np.isfinite(arr))
    assert suite["b2_invariants"]["q_hash_invariant"]
    assert suite["operator_status"]["eeg_superficial"] == "analysis_only"
    assert suite["operator_status"]["lfp_ref"] == "relative_proxy"


def test_b3_frozen_receipt_in_repo():
    receipt = json.loads((BUNDLE / "b3_experiment_a_receipt.json").read_text(encoding="utf-8"))
    assert receipt["checkpoint"] == "B3"
    assert receipt["status"] == "FROZEN"
    metrics = json.loads((BUNDLE / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["q_hash_invariant"] is True


def test_b3_receipt_preserves_exact_test_disposition():
    receipt = json.loads((BUNDLE / "b3_experiment_a_receipt.json").read_text(encoding="utf-8"))
    ev = receipt["test_evidence"]
    gate = ev["initial_b3_gate_disposition"]
    assert gate["collected"] == 19
    assert gate["passed"] == 18
    assert gate["skipped"] == 1
    assert gate["failed"] == 0
    post = ev["post_runner_disposition"]
    assert post["passed"] == 19
    assert post["skipped"] == 0
