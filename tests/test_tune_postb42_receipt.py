"""Integrity and parity validation for the post-B42 GPU benchmark receipt."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from _receipt_hygiene import _assert_no_private_strings, _reject_non_rfc8259_constant

# Encoded so this test file itself triggers no plain-text privacy grep matches.
_EXTRA_PRIVATE_RE = re.compile(
    r"\b(?:\x68\x61\x6d\x65\x64|\x68\x61\x6d\x6d)\b", re.IGNORECASE
)
_EXPECTED_CASES = {
    ("dense_multiparam_group_rate_targets", 16, 4),
    ("dense_multiparam_group_rate_targets", 64, 4),
    ("sparse_edge_list_zero_delay_multiparam_group_rate_targets", 16, 4),
    ("sparse_edge_list_zero_delay_multiparam_group_rate_targets", 64, 4),
}
_EXPECTED_HW_KEYS = {
    "gpu_device",
    "cpu_device",
    "host_cpus",
    "host_ram_total_gib",
    "host_ram_avail_gib",
    "gpu_vram_total_gib",
    "gpu_vram_free_gib",
    "active_jobs",
    "active_ram_gib",
    "active_cpus",
    "active_vram_gib",
    "exclusive_lock_state",
    "queue_state",
}


def _check_privacy(text: str, label: str) -> None:
    _assert_no_private_strings(text, label)
    m = _EXTRA_PRIVATE_RE.search(text)
    assert m is None, f"Private token {m.group(0)!r} found in {label}"


def test_postb42_receipt_and_script_hygiene():
    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = repo_root / "artifacts" / "runs" / "benchmark" / "workload_defaults_0520"
    script_path = bench_dir / "bench_workload_defaults_0520_postb42.py"
    receipt_path = bench_dir / "workload_defaults_0520_postb42.json"

    assert script_path.is_file(), f"Missing benchmark script: {script_path}"
    _check_privacy(script_path.read_text(encoding="utf-8"), script_path.name)

    assert receipt_path.is_file(), f"Missing benchmark receipt: {receipt_path}"
    raw = receipt_path.read_text(encoding="utf-8")
    _check_privacy(raw, receipt_path.name)

    data = json.loads(raw, parse_constant=_reject_non_rfc8259_constant)
    assert data["schema_version"] == "jaxfne_workload_defaults_0520_postb42_v1"
    assert data["git_sha_base"] == "03c7c2b97a251520b692093a1b83f49eb213111c"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["jax_version"]
    assert data["host_load_note"].strip()

    hw = data["hardware"]
    assert set(hw) == _EXPECTED_HW_KEYS
    for key, val in hw.items():
        if isinstance(val, (int, float)):
            assert math.isfinite(float(val)), f"Non-finite hardware[{key!r}]"

    gpu_rows = {
        (str(r["regime"]), int(r["population_size"]), int(r["n_generations"])): r
        for r in data["tune_multiparam_batch_candidates"]["rows"]
    }
    assert set(gpu_rows) == _EXPECTED_CASES

    for key, row in gpu_rows.items():
        _regime, pop_size, n_gen = key
        n_total = pop_size * n_gen
        assert row["n_candidates_total"] == n_total
        assert row["serial_candidate_batch_mode"] == "serial"
        assert row["batched_candidate_batch_mode"] == "jax_vmap"
        assert row["probe_total_spikes"] > 0.0
        assert set(row["parameters"]) == {"source_scale", "drive_gain"}

        s_med = float(row["serial_steady_median_ms"])
        b_med = float(row["batched_steady_median_ms"])
        reported_speedup = float(row["speedup_steady_batched_vs_serial"])
        assert math.isfinite(s_med) and s_med > 0.0
        assert math.isfinite(b_med) and b_med > 0.0
        assert math.isfinite(reported_speedup) and reported_speedup > 0.0
        expected_speedup = s_med / b_med
        assert math.isclose(
            reported_speedup, expected_speedup, rel_tol=1e-12, abs_tol=1e-12
        ), f"Speedup mismatch for {key}: {reported_speedup!r} != {expected_speedup!r}"

        assert len(row["serial_steady_samples_ms"]) >= 3
        assert len(row["batched_steady_samples_ms"]) >= 3
        assert all(math.isfinite(x) and x > 0.0 for x in row["serial_steady_samples_ms"])
        assert all(math.isfinite(x) and x > 0.0 for x in row["batched_steady_samples_ms"])

        gp = row["gpu_parity"]
        assert gp["n_candidates_compared"] == n_total
        assert gp["candidate_parameters_exact_equal"] is True
        assert gp["accepted_exact_equal"] is True
        assert gp["all_scores_finite"] is True
        assert gp["best_parameters_equal"] is True
        assert math.isfinite(gp["best_score_serial"])
        assert math.isfinite(gp["best_score_batched"])
        assert math.isfinite(gp["best_score_abs_diff"])
        assert math.isfinite(gp["max_abs_score_diff"])
        assert gp["n_unique_scores_serial"] > 1
        assert gp["n_unique_scores_batched"] > 1

    cpu_rows = {
        (str(r["regime"]), int(r["population_size"]), int(r["n_generations"])): r
        for r in data["cpu_parity"]["rows"]
    }
    assert set(cpu_rows) == _EXPECTED_CASES

    for key, row in cpu_rows.items():
        _regime, pop_size, n_gen = key
        n_total = pop_size * n_gen
        assert row["n_candidates_total"] == n_total
        assert row["serial_candidate_batch_mode"] == "serial"
        assert row["batched_candidate_batch_mode"] == "jax_vmap"
        assert row["probe_total_spikes"] > 0.0
        assert set(row["parameters"]) == {"source_scale", "drive_gain"}

        cp = row["parity"]
        assert cp["n_candidates_compared"] == n_total
        assert cp["candidate_parameters_exact_equal"] is True
        assert cp["accepted_exact_equal"] is True
        assert cp["all_scores_finite"] is True
        assert cp["best_parameters_equal"] is True
        assert cp["best_score_abs_diff"] == 0.0
        assert math.isfinite(cp["max_abs_score_diff"])
        if key[0] == "sparse_edge_list_zero_delay_multiparam_group_rate_targets":
            assert cp["max_abs_score_diff"] == 0.0
            assert cp["n_score_diffs_gt_0"] == 0
        else:
            # Dense float32 CPU vmap vs serial can flip a single borderline spike
            # due to XLA-CPU matmul reduction order; best score and parameters stay exact.
            assert cp["n_score_diffs_gt_0"] <= 1
        assert cp["n_unique_scores_serial"] > 1
        assert cp["n_unique_scores_batched"] > 1
