"""Integrity and parity validation for the post-B51 LIF GPU benchmark receipt."""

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
    ("lif_scalar_drive_gain_group_rate_targets", "scalar", 16, 1),
    ("lif_scalar_drive_gain_group_rate_targets", "scalar", 64, 1),
    ("lif_multiparam_drive_synaptic_group_rate_targets", "multiparam_agsdr", 16, 4),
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


def test_postb51_receipt_and_script_hygiene():
    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = repo_root / "artifacts" / "runs" / "benchmark" / "workload_defaults_0520"
    script_path = bench_dir / "bench_workload_defaults_0520_postb51.py"
    receipt_path = bench_dir / "workload_defaults_0520_postb51.json"

    assert script_path.is_file(), f"Missing benchmark script: {script_path}"
    _check_privacy(script_path.read_text(encoding="utf-8"), script_path.name)

    assert receipt_path.is_file(), f"Missing benchmark receipt: {receipt_path}"
    raw = receipt_path.read_text(encoding="utf-8")
    _check_privacy(raw, receipt_path.name)

    data = json.loads(raw, parse_constant=_reject_non_rfc8259_constant)
    assert data["schema_version"] == "jaxfne_workload_defaults_0520_postb51_v1"
    assert data["git_sha_base"] == "2f5d384a40b6633aea44fe81248d06f86c4d9e06"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["jax_version"]
    assert data["host_load_note"].strip()

    hw = data["hardware"]
    assert set(hw) == _EXPECTED_HW_KEYS
    for key, val in hw.items():
        if isinstance(val, (int, float)):
            assert math.isfinite(float(val)), f"Non-finite hardware[{key!r}]"

    gpu_rows = {
        (
            str(r["regime"]),
            str(r["tune_path"]),
            int(r["batch_size"]),
            int(r["n_generations"]),
        ): r
        for r in data["tune_lif_batch_candidates"]["rows"]
    }
    assert set(gpu_rows) == _EXPECTED_CASES

    for key, row in gpu_rows.items():
        _regime, tune_path, batch_size, n_gen = key
        n_total = batch_size * n_gen
        assert row["n_candidates_total"] == n_total
        assert row["serial_candidate_batch_mode"] == "serial"
        assert row["batched_candidate_batch_mode"] == "jax_lax_map"
        assert row["probe_total_spikes"] > 0.0
        assert int(row["n_edges"]) > 0
        expected_params = (
            {"drive_gain"} if tune_path == "scalar" else {"drive_gain", "synaptic_gain"}
        )
        assert set(row["parameters"]) == expected_params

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
        (
            str(r["regime"]),
            str(r["tune_path"]),
            int(r["batch_size"]),
            int(r["n_generations"]),
        ): r
        for r in data["cpu_parity"]["rows"]
    }
    assert set(cpu_rows) == _EXPECTED_CASES

    for key, row in cpu_rows.items():
        _regime, tune_path, batch_size, n_gen = key
        n_total = batch_size * n_gen
        assert row["n_candidates_total"] == n_total
        assert row["serial_candidate_batch_mode"] == "serial"
        assert row["batched_candidate_batch_mode"] == "jax_lax_map"
        assert row["probe_total_spikes"] > 0.0
        assert int(row["n_edges"]) > 0
        expected_params = (
            {"drive_gain"} if tune_path == "scalar" else {"drive_gain", "synaptic_gain"}
        )
        assert set(row["parameters"]) == expected_params

        cp = row["parity"]
        assert cp["n_candidates_compared"] == n_total
        assert cp["candidate_parameters_exact_equal"] is True
        assert cp["accepted_exact_equal"] is True
        assert cp["all_scores_finite"] is True
        assert cp["best_parameters_equal"] is True
        assert cp["best_score_abs_diff"] == 0.0
        assert cp["max_abs_score_diff"] == 0.0
        assert cp["n_score_diffs_gt_0"] == 0
        assert cp["n_unique_scores_serial"] > 1
        assert cp["n_unique_scores_batched"] > 1
