"""Regression guards for timeouts, strict JSON loading, and atomic writes."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from scripts.internal.publication import (
    fig01_protocol,
    fig02_04_protocol,
    fig05_protocol,
    fig06_evidence,
    fig06_protocol,
    fig07_evidence,
    fig07_protocol,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

BAD_JSON_PAYLOADS = [
    '{"a": NaN}',
    '{"a": Infinity}',
    '{"a": -Infinity}',
    '{"a": 1, "a": 2}',
    "[1, 2, 3]",
]


def _load_script(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_payload(tmp_path: Path, name: str, payload: str) -> Path:
    path = tmp_path / name
    path.write_text(payload, encoding="utf-8")
    return path


# --- 1. scripts/benchmarks/scaling_benchmark.py ------------------------------


@pytest.mark.parametrize("runner_name", ["run_case_isolated", "run_sparse_case_isolated"])
def test_scaling_benchmark_sets_timeout_and_loads_valid_json(monkeypatch, runner_name: str):
    mod = _load_script("scaling_benchmark_guard_test", "scripts/benchmarks/scaling_benchmark.py")
    seen: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(
            stdout='noise\n{"n_neurons": 4, "timings": {}, "total_ms": 1.0, "peak_rss_mb": 2.0}\n',
            stderr="",
            returncode=0,
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    runner = getattr(mod, runner_name)
    if runner_name == "run_sparse_case_isolated":
        out = runner("sparse_case", 4, 0.5)
    else:
        out = runner("dense_case", 4)

    assert len(seen) == 1
    timeout = seen[0].get("timeout")
    assert isinstance(timeout, (int, float)) and timeout > 0
    assert out["case_name"] in {"sparse_case", "dense_case"}
    assert out["n_neurons"] == 4


@pytest.mark.parametrize("runner_name", ["run_case_isolated", "run_sparse_case_isolated"])
@pytest.mark.parametrize("payload", [*BAD_JSON_PAYLOADS, "", "   \n"])
def test_scaling_benchmark_rejects_bad_worker_json(monkeypatch, runner_name: str, payload: str):
    mod = _load_script("scaling_benchmark_bad_json_test", "scripts/benchmarks/scaling_benchmark.py")

    def fake_run(cmd, **kwargs):
        return types.SimpleNamespace(stdout=payload, stderr="", returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    runner = getattr(mod, runner_name)
    with pytest.raises(ValueError):
        if runner_name == "run_sparse_case_isolated":
            runner("sparse_case", 4, 0.5)
        else:
            runner("dense_case", 4)


# --- 2. scripts/perf/w11_scaling_atlas.py ------------------------------------


def test_w11_scaling_atlas_sets_timeout_and_loads_valid_json(monkeypatch, tmp_path: Path):
    mod = _load_script("w11_scaling_atlas_guard_test", "scripts/perf/w11_scaling_atlas.py")
    seen: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(
            stdout='{"N": 10, "E": 0}\n',
            stderr="",
            returncode=0,
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    out_file = tmp_path / "atlas.jsonl"
    rc = mod.main(["--out", str(out_file), "--ns", "10", "--ks", "0", "--backends", "dense"])
    assert rc == 0
    assert len(seen) == 1
    timeout = seen[0].get("timeout")
    assert isinstance(timeout, (int, float)) and timeout > 0
    loaded = json.loads(out_file.read_text(encoding="utf-8").strip())
    assert loaded["N"] == 10
    assert loaded["status"] == "ok"


@pytest.mark.parametrize("payload", [*BAD_JSON_PAYLOADS, "", "   \n"])
def test_w11_scaling_atlas_rejects_bad_cell_json(monkeypatch, tmp_path: Path, payload: str):
    mod = _load_script("w11_scaling_atlas_bad_json_test", "scripts/perf/w11_scaling_atlas.py")

    def fake_run(cmd, **kwargs):
        return types.SimpleNamespace(stdout=payload, stderr="", returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    out_file = tmp_path / "atlas.jsonl"
    with pytest.raises(ValueError):
        mod.main(["--out", str(out_file), "--ns", "10", "--ks", "0", "--backends", "dense"])


# --- 3. scripts/replications/run_foundational_suite.py -----------------------


def test_run_foundational_suite_git_sha_sets_timeout(monkeypatch):
    mod = _load_script("run_foundational_suite_guard_test", "scripts/replications/run_foundational_suite.py")
    seen: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(stdout="abc1234\n", stderr="", returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod._git_sha() == "abc1234"
    assert len(seen) == 1
    timeout = seen[0].get("timeout")
    assert isinstance(timeout, (int, float)) and timeout > 0


def test_run_foundational_suite_write_scorecard_atomic(monkeypatch, tmp_path: Path):
    mod = _load_script("run_foundational_suite_atomic_test", "scripts/replications/run_foundational_suite.py")
    fsync_calls: list[int] = []
    replace_calls: list[tuple[Path, Path]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    def spy_replace(src, dst) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(mod.os, "fsync", spy_fsync)
    monkeypatch.setattr(mod.os, "replace", spy_replace)

    rows = [
        {
            "paper_id": "R01",
            "title": "Test Paper",
            "score": 100,
            "status": "CONFIRMED_STABLE",
            "backend": "cpu",
            "wall_s": 0.12,
            "git_sha": "deadbeef",
        }
    ]
    mod.write_scorecard(rows, out_dir=tmp_path)

    assert len(fsync_calls) == 2
    replaced_dsts = {dst.name for _, dst in replace_calls}
    assert replaced_dsts == {"scorecard.json", "SUMMARY.md"}
    for src, dst in replace_calls:
        assert src.parent == dst.parent
        assert not src.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["SUMMARY.md", "scorecard.json"]


def test_run_foundational_suite_write_scorecard_cleans_tmp_on_replace_failure(monkeypatch, tmp_path: Path):
    mod = _load_script("run_foundational_suite_atomic_fail_test", "scripts/replications/run_foundational_suite.py")
    scorecard = tmp_path / "scorecard.json"
    scorecard.write_text('{"preserved": true}\n', encoding="utf-8")

    def boom_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(mod.os, "replace", boom_replace)
    rows = [
        {
            "paper_id": "R01",
            "title": "Test Paper",
            "score": 100,
            "status": "CONFIRMED_STABLE",
            "backend": "cpu",
            "wall_s": 0.12,
            "git_sha": "deadbeef",
        }
    ]
    with pytest.raises(OSError, match="simulated replace failure"):
        mod.write_scorecard(rows, out_dir=tmp_path)

    assert json.loads(scorecard.read_text(encoding="utf-8")) == {"preserved": True}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scorecard.json"]


# --- 4. scripts/consolidate_hdp_controllability_etude.py ---------------------


@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_consolidate_hdp_load_json_rejects_bad_json(tmp_path: Path, payload: str):
    mod = _load_script("consolidate_hdp_guard_test", "scripts/consolidate_hdp_controllability_etude.py")
    bad = _write_payload(tmp_path, "bad.json", payload)
    with pytest.raises(ValueError):
        mod.load_json(bad)


def test_consolidate_hdp_load_json_accepts_valid_dict(tmp_path: Path):
    mod = _load_script("consolidate_hdp_valid_test", "scripts/consolidate_hdp_controllability_etude.py")
    good = _write_payload(tmp_path, "good.json", '{"ok": true, "n": 3}')
    assert mod.load_json(good) == {"ok": True, "n": 3}


def test_consolidate_hdp_subprocess_calls_set_timeout(monkeypatch, tmp_path: Path):
    mod = _load_script("consolidate_hdp_timeout_test", "scripts/consolidate_hdp_controllability_etude.py")
    run_kwargs: list[dict] = []
    check_output_kwargs: list[dict] = []

    orig_receipts = mod.FROZEN_RECEIPTS
    etude_json = tmp_path / "etude.json"
    etude_json.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", {**orig_receipts, "etude_diagnostic": etude_json})
    monkeypatch.setattr(mod, "DIAG", tmp_path)

    def fake_run(cmd, **kwargs):
        run_kwargs.append(kwargs)
        return types.SimpleNamespace(returncode=0)

    def fake_check_output(cmd, **kwargs):
        check_output_kwargs.append(kwargs)
        return "dev\n" if "branch" in cmd else "deadbeef\n"

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod.subprocess, "check_output", fake_check_output)

    assert mod.ensure_etude_receipt(force=True) == etude_json
    assert len(run_kwargs) == 1
    assert isinstance(run_kwargs[0].get("timeout"), (int, float)) and run_kwargs[0]["timeout"] > 0

    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", orig_receipts)
    manifest = mod.build_manifest({"hashes": {"protocol_sha256": "p", "controller_spec_sha256": "c"}})
    assert manifest["repository"]["branch"] == "dev"
    assert manifest["repository"]["sha"] == "deadbeef"
    assert len(check_output_kwargs) == 2
    for kw in check_output_kwargs:
        assert isinstance(kw.get("timeout"), (int, float)) and kw["timeout"] > 0


def test_consolidate_hdp_main_fails_closed_on_missing_receipts(monkeypatch, tmp_path: Path):
    mod = _load_script("consolidate_hdp_missing_receipts_test", "scripts/consolidate_hdp_controllability_etude.py")
    missing_receipts = {k: tmp_path / f"{k}.json" for k in mod.FROZEN_RECEIPTS}
    monkeypatch.setattr(mod, "DIAG", tmp_path)
    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", missing_receipts)
    monkeypatch.setattr(sys, "argv", ["consolidate_hdp_controllability_etude.py"])

    with pytest.raises(SystemExit) as exc:
        mod.main()

    msg = str(exc.value)
    assert "missing local frozen receipts" in msg
    assert "local-only" in msg
    assert str(tmp_path) in msg


def test_consolidate_hdp_main_fails_closed_on_missing_runner(monkeypatch, tmp_path: Path):
    mod = _load_script("consolidate_hdp_missing_runner_test", "scripts/consolidate_hdp_controllability_etude.py")
    diag = tmp_path / "diag"
    diag.mkdir()
    receipts = {}
    for k in mod.FROZEN_RECEIPTS:
        p = diag / f"{k}.json"
        if k != "etude_diagnostic":
            p.write_text("{}", encoding="utf-8")
        receipts[k] = p
    missing_runner = tmp_path / "hdp_mvc_etude.py"
    run_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal run_called
        run_called = True
        raise AssertionError("subprocess.run must not be called when runner is missing")

    monkeypatch.setattr(mod, "DIAG", diag)
    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", receipts)
    monkeypatch.setattr(mod, "RUNNERS", {**mod.RUNNERS, "etude_simulation": missing_runner})
    monkeypatch.setattr(mod.subprocess, "run", fail_if_called)
    monkeypatch.setattr(sys, "argv", ["consolidate_hdp_controllability_etude.py"])

    with pytest.raises(SystemExit) as exc:
        mod.main()

    msg = str(exc.value)
    assert not run_called
    assert "hdp_mvc_etude.py" in msg
    assert "local-only" in msg


def test_consolidate_hdp_docs_match_contract():
    mod = _load_script("consolidate_hdp_docs_test", "scripts/consolidate_hdp_controllability_etude.py")
    doc = mod.__doc__ or ""
    assert "--force-etude" in doc
    assert "--force is" not in doc
    assert "local-only" in doc

    readme = mod.write_readme({"repository": {"branch": "dev", "sha": "0" * 40}})
    assert "verifies their hashes" not in readme
    assert "committed bundle remains authoritative" not in readme
    assert "--force-etude" in readme
    assert "fails closed" in readme


# --- 5. scripts/mcc3_10s_scientific_checkpoint.py ----------------------------


@pytest.mark.parametrize("func_name", ["git_head", "git_branch", "git_status"])
def test_mcc3_git_helpers_set_timeout_60(func_name: str):
    src = (REPO_ROOT / "scripts" / "mcc3_10s_scientific_checkpoint.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name]
    assert len(matches) == 1
    calls = [
        node
        for node in ast.walk(matches[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "subprocess"
        and node.func.attr == "check_output"
    ]
    assert len(calls) == 1
    timeout_kws = [kw for kw in calls[0].keywords if kw.arg == "timeout"]
    assert len(timeout_kws) == 1
    assert isinstance(timeout_kws[0].value, ast.Constant)
    assert timeout_kws[0].value.value == 60


# --- 6. scripts/internal/publication/{fig01..fig07} --------------------------


@pytest.mark.parametrize(
    "loader",
    [
        fig01_protocol.load_fig01_spec,
        fig01_protocol.load_fig01_semantic_audit,
        fig01_protocol.load_fig01_generation_receipt,
        fig02_04_protocol.load_fig02_04_spec,
        fig02_04_protocol.load_fig02_04_cross_audit,
        fig05_protocol.load_fig05_spec,
        fig05_protocol.load_fig05_semantic_audit,
        fig05_protocol.load_fig05_generation_receipt,
        fig06_protocol.load_fig06_spec,
        fig06_protocol.load_fig06_semantic_audit,
        fig06_protocol.load_fig06_generation_receipt,
        fig07_protocol.load_fig07_spec,
        fig07_protocol.load_fig07_semantic_audit,
        fig07_protocol.load_fig07_generation_receipt,
    ],
)
@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_internal_pub_protocol_path_loaders_reject_bad_json(tmp_path: Path, loader, payload: str):
    bad = _write_payload(tmp_path, "bad.json", payload)
    with pytest.raises(ValueError):
        loader(bad)


@pytest.mark.parametrize(
    ("attr", "loader"),
    [
        ("FIG02_RECEIPT_PATH", fig02_04_protocol.load_fig02_receipt),
        ("FIG03_RECEIPT_PATH", fig02_04_protocol.load_fig03_receipt),
        ("FIG04_RECEIPT_PATH", fig02_04_protocol.load_fig04_receipt),
    ],
)
@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_fig02_04_receipt_loaders_reject_bad_json(monkeypatch, tmp_path: Path, attr: str, loader, payload: str):
    bad = _write_payload(tmp_path, "bad_receipt.json", payload)
    monkeypatch.setattr(fig02_04_protocol, attr, bad)
    with pytest.raises(ValueError):
        loader()


@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_fig02_04_validate_receipts_rejects_bad_json(monkeypatch, tmp_path: Path, payload: str):
    good = _write_payload(tmp_path, "good.json", '{"status": "CLOSED", "neural_rerun": false}')
    bad = _write_payload(tmp_path, "bad.json", payload)
    fig = tmp_path / "fig.png"
    fig.write_bytes(b"PNG")
    monkeypatch.setattr(fig02_04_protocol, "FIG02_RECEIPT_PATH", bad)
    monkeypatch.setattr(fig02_04_protocol, "FIG03_RECEIPT_PATH", good)
    monkeypatch.setattr(fig02_04_protocol, "FIG04_RECEIPT_PATH", good)
    monkeypatch.setattr(fig02_04_protocol, "FIG02_PATH", fig)
    monkeypatch.setattr(fig02_04_protocol, "FIG03_PATH", fig)
    monkeypatch.setattr(fig02_04_protocol, "FIG04_PATH", fig)
    with pytest.raises(ValueError):
        fig02_04_protocol.validate_fig02_04_receipts()


@pytest.mark.parametrize("mod", [fig06_evidence, fig07_evidence])
@pytest.mark.parametrize("payload", BAD_JSON_PAYLOADS)
def test_internal_pub_evidence_loaders_reject_bad_json(monkeypatch, tmp_path: Path, mod, payload: str):
    _write_payload(tmp_path, "receipt.json", payload)
    monkeypatch.setattr(mod, "_REPO", tmp_path)
    with pytest.raises(ValueError):
        mod._load("receipt.json")


@pytest.mark.parametrize("mod", [fig06_evidence, fig07_evidence])
def test_internal_pub_evidence_loaders_accept_valid_dict(monkeypatch, tmp_path: Path, mod):
    _write_payload(tmp_path, "receipt.json", '{"ok": true}')
    monkeypatch.setattr(mod, "_REPO", tmp_path)
    assert mod._load("receipt.json") == {"ok": True}


def test_fig06_evidence_legacy_w3_stability_write_once_carve_out(monkeypatch, tmp_path: Path):
    rel = "artifacts/protocol_w/w3_stability/w3_stability_receipt.json"
    legacy_path = tmp_path / rel
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(fig06_evidence, "_REPO", tmp_path)

    # (1) Identical "write_once": true passes for the exact legacy frozen receipt.
    legacy_path.write_text('{"write_once": true, "ok": 1, "write_once": true}', encoding="utf-8")
    assert fig06_evidence._load(rel) == {"write_once": True, "ok": 1}

    # (2) Conflicting "write_once" values still fail.
    legacy_path.write_text('{"write_once": true, "ok": 1, "write_once": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        fig06_evidence._load(rel)

    # (3) Any other duplicate key in the legacy receipt still fails.
    legacy_path.write_text('{"write_once": true, "ok": 1, "ok": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        fig06_evidence._load(rel)

    # (4) Identical "write_once": true fails for any other receipt path.
    other_rel = "artifacts/protocol_w/w3_stability/other_receipt.json"
    _write_payload(
        tmp_path,
        other_rel,
        '{"write_once": true, "ok": 1, "write_once": true}',
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        fig06_evidence._load(other_rel)


def test_w11_scaling_atlas_propagates_timeout_expired(monkeypatch, tmp_path: Path):
    mod = _load_script("w11_scaling_atlas_timeout_exc_test", "scripts/perf/w11_scaling_atlas.py")

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 0))

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        mod.main(["--out", str(tmp_path / "atlas.jsonl"), "--ns", "10", "--ks", "0", "--backends", "dense"])
