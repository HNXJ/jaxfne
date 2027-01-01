"""Tests for standalone fail-closed CI qualification reuse verifier."""

from __future__ import annotations

import ast
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_ci_qualification_reuse.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release_ci.yml"

SCHEMA_VERSION = "jaxfne.ci_qualification_reuse.v1"
REPO_NAME = "HNXJ/jaxfne"
PR_COMMIT = "039b7735" + "a" * 32
MERGE_COMMIT = "5cfde2e0" + "b" * 32
TREE_SHA = "43c209fa6a061bb7efe8dc92ede87c5747feb87b"
OTHER_TREE_SHA = "28d72c0b7986762736b80173335a19e9cbab337d"
WORKFLOW_SHA256 = "1" * 64
OTHER_WORKFLOW_SHA256 = "2" * 64
LOCKFILE_SHA256 = "3" * 64
OTHER_LOCKFILE_SHA256 = "4" * 64

REQUIRED_JOBS = (
    "static-docs",
    "release-test",
    "paper-lanes",
    "release-build",
    "publication",
    "release-gate",
)


def _valid_payload() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "pr_run": {
            "repository": REPO_NAME,
            "commit_sha": PR_COMMIT,
            "tree_sha": TREE_SHA,
            "workflow_sha256": WORKFLOW_SHA256,
            "lockfile_sha256": LOCKFILE_SHA256,
            "jobs": [
                {"name": name, "status": "completed", "conclusion": "success"}
                for name in REQUIRED_JOBS
            ],
        },
        "candidate": {
            "repository": REPO_NAME,
            "commit_sha": MERGE_COMMIT,
            "tree_sha": TREE_SHA,
            "workflow_sha256": WORKFLOW_SHA256,
            "lockfile_sha256": LOCKFILE_SHA256,
        },
    }


def _run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _load_script_module():
    import importlib.util

    assert SCRIPT_PATH.is_file(), f"missing script: {SCRIPT_PATH}"
    spec = importlib.util.spec_from_file_location("check_ci_qualification_reuse", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_ci_qualification_reuse"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_required_jobs_match_release_ci_workflow() -> None:
    mod = _load_script_module()
    doc = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    workflow_jobs = list(doc["jobs"].keys())
    assert list(mod.REQUIRED_RELEASE_CI_JOBS) == workflow_jobs
    assert set(mod.REQUIRED_RELEASE_CI_JOBS) == set(REQUIRED_JOBS)


def test_script_is_standalone_stdlib_only() -> None:
    assert SCRIPT_PATH.is_file(), f"missing script: {SCRIPT_PATH}"
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.issubset(sys.stdlib_module_names), sorted(imported - sys.stdlib_module_names)
    for forbidden in ("urllib", "http", "socket", "ssl", "subprocess"):
        assert forbidden not in imported, f"unexpected import {forbidden!r} in standalone verifier"


def test_positive_matching_tree_and_inputs_returns_zero(tmp_path: Path) -> None:
    evidence = _write_json(tmp_path / "evidence.json", _valid_payload())
    res = _run_cli(str(evidence))
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert "ELIGIBLE" in res.stdout


def test_positive_json_flag_emits_structured_result(tmp_path: Path) -> None:
    evidence = _write_json(tmp_path / "evidence.json", _valid_payload())
    res = _run_cli("--json", str(evidence))
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    body = json.loads(res.stdout)
    assert body["eligible"] is True
    assert body["reasons"] == []
    assert body["tree_sha"] == TREE_SHA
    assert body["repository"] == REPO_NAME
    assert set(body["required_jobs"]) == set(REQUIRED_JOBS)


def test_positive_two_file_mode_returns_zero(tmp_path: Path) -> None:
    payload = _valid_payload()
    pr_path = _write_json(
        tmp_path / "pr_run.json",
        {"schema_version": SCHEMA_VERSION, **payload["pr_run"]},
    )
    cand_path = _write_json(
        tmp_path / "candidate.json",
        {"schema_version": SCHEMA_VERSION, **payload["candidate"]},
    )
    res = _run_cli(str(pr_path), str(cand_path))
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert "ELIGIBLE" in res.stdout


def test_negative_tree_sha_mismatch(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["candidate"]["tree_sha"] = OTHER_TREE_SHA
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert "tree_sha" in res.stderr


def test_negative_workflow_sha256_mismatch(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["candidate"]["workflow_sha256"] = OTHER_WORKFLOW_SHA256
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert "workflow_sha256" in res.stderr


def test_negative_lockfile_sha256_mismatch(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["candidate"]["lockfile_sha256"] = OTHER_LOCKFILE_SHA256
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert "lockfile_sha256" in res.stderr


@pytest.mark.parametrize(
    ("job_name", "status", "conclusion"),
    [
        ("release-test", "completed", "failure"),
        ("release-build", "completed", "cancelled"),
        ("paper-lanes", "completed", "skipped"),
        ("publication", "completed", "skipped"),
        ("static-docs", "completed", "neutral"),
        ("release-gate", "in_progress", "success"),
        ("release-test", "queued", "success"),
        ("static-docs", "completed", ""),
    ],
)
def test_negative_non_success_or_incomplete_job(
    tmp_path: Path, job_name: str, status: str, conclusion: str
) -> None:
    payload = _valid_payload()
    for job in payload["pr_run"]["jobs"]:
        if job["name"] == job_name:
            job["status"] = status
            job["conclusion"] = conclusion
    res = _run_cli("--json", str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    body = json.loads(res.stdout)
    assert body["eligible"] is False
    assert any(job_name in reason for reason in body["reasons"])


@pytest.mark.parametrize("missing_job", REQUIRED_JOBS)
def test_negative_missing_required_job(tmp_path: Path, missing_job: str) -> None:
    payload = _valid_payload()
    payload["pr_run"]["jobs"] = [j for j in payload["pr_run"]["jobs"] if j["name"] != missing_job]
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert missing_job in res.stderr


def test_negative_duplicate_job_entry(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["pr_run"]["jobs"].append(copy.deepcopy(payload["pr_run"]["jobs"][0]))
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert "duplicate" in res.stderr.lower()


def test_negative_extra_unknown_job_entry(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["pr_run"]["jobs"].append(
        {"name": "unexpected-job", "status": "completed", "conclusion": "success"}
    )
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert "unexpected-job" in res.stderr


@pytest.mark.parametrize(
    ("section", "repo_val"),
    [
        ("pr_run", "HNXJ/other"),
        ("candidate", "HNXJ/other"),
        ("pr_run", "hnxj/jaxfne"),
        ("candidate", ""),
    ],
)
def test_negative_wrong_repository(tmp_path: Path, section: str, repo_val: str) -> None:
    payload = _valid_payload()
    payload[section]["repository"] = repo_val
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert "repository" in res.stderr


def test_negative_expected_repo_flag_mismatch(tmp_path: Path) -> None:
    evidence = _write_json(tmp_path / "e.json", _valid_payload())
    res = _run_cli("--expected-repo", "HNXJ/jnwb", str(evidence))
    assert res.returncode == 1
    assert "repository" in res.stderr


@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    [
        ("pr_run", "commit_sha", "abc123"),
        ("candidate", "commit_sha", PR_COMMIT.upper()),
        ("pr_run", "tree_sha", TREE_SHA[:-1]),
        ("candidate", "tree_sha", TREE_SHA + "0"),
        ("pr_run", "tree_sha", TREE_SHA.upper()),
        ("pr_run", "tree_sha", "z" * 40),
        ("pr_run", "tree_sha", f" {TREE_SHA}"),
        ("pr_run", "tree_sha", f"{TREE_SHA}\n"),
        ("candidate", "tree_sha", f"{TREE_SHA}\n"),
        ("pr_run", "workflow_sha256", "a" * 63),
        ("candidate", "workflow_sha256", "a" * 65),
        ("pr_run", "workflow_sha256", "A" * 64),
        ("pr_run", "lockfile_sha256", "g" * 64),
        ("candidate", "lockfile_sha256", ""),
    ],
)
def test_negative_invalid_hex_sha(
    tmp_path: Path, section: str, field: str, bad_value: str
) -> None:
    payload = _valid_payload()
    payload[section][field] = bad_value
    res = _run_cli(str(_write_json(tmp_path / "e.json", payload)))
    assert res.returncode == 1
    assert field in res.stderr


@pytest.mark.parametrize(
    ("raw_text", "expected_substr"),
    [
        ("{not valid json", "invalid or non-strict JSON"),
        ("", "empty JSON document"),
        ("[]", "expected top-level JSON object"),
        (
            json.dumps(_valid_payload()).replace(
                '"jaxfne.ci_qualification_reuse.v1"',
                '"jaxfne.ci_qualification_reuse.v1", "extra": NaN',
                1,
            ),
            "non-strict JSON constant rejected: NaN",
        ),
        (
            json.dumps(_valid_payload()).replace(
                '"jaxfne.ci_qualification_reuse.v1"',
                '"jaxfne.ci_qualification_reuse.v1", "extra": Infinity',
                1,
            ),
            "non-strict JSON constant rejected: Infinity",
        ),
        (
            json.dumps(_valid_payload()).replace(
                '"jaxfne.ci_qualification_reuse.v1"',
                '"jaxfne.ci_qualification_reuse.v1", "extra": -Infinity',
                1,
            ),
            "non-strict JSON constant rejected: -Infinity",
        ),
        (
            json.dumps(_valid_payload()).replace(
                '"schema_version": "jaxfne.ci_qualification_reuse.v1"',
                '"schema_version": "jaxfne.ci_qualification_reuse.v1", "schema_version": "jaxfne.ci_qualification_reuse.v1"',
                1,
            ),
            "duplicate JSON object key rejected: 'schema_version'",
        ),
        (
            json.dumps(_valid_payload()).replace(
                '"conclusion": "success"',
                '"conclusion": "failure", "conclusion": "success"',
                1,
            ),
            "duplicate JSON object key rejected: 'conclusion'",
        ),
    ],
)
def test_negative_malformed_or_non_strict_json(
    tmp_path: Path, raw_text: str, expected_substr: str
) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(raw_text, encoding="utf-8")
    res = _run_cli(str(bad_file))
    assert res.returncode == 1
    assert expected_substr in res.stderr


def test_negative_non_utf8_json(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_bytes.json"
    bad_file.write_bytes(b"\xff\xfe{}")
    res = _run_cli(str(bad_file))
    assert res.returncode == 1
    assert "invalid UTF-8" in res.stderr


def test_negative_wrong_schema_missing_and_extra_fields(tmp_path: Path) -> None:
    bad_schema = _valid_payload()
    bad_schema["schema_version"] = "jaxfne.ci_qualification_reuse.v0"
    res = _run_cli(str(_write_json(tmp_path / "s.json", bad_schema)))
    assert res.returncode == 1
    assert "schema_version" in res.stderr

    extra_top = _valid_payload()
    extra_top["override"] = True
    res = _run_cli(str(_write_json(tmp_path / "et.json", extra_top)))
    assert res.returncode == 1
    assert "override" in res.stderr

    extra_job_key = _valid_payload()
    extra_job_key["pr_run"]["jobs"][0]["note"] = "ignored"
    res = _run_cli(str(_write_json(tmp_path / "ej.json", extra_job_key)))
    assert res.returncode == 1
    assert "note" in res.stderr

    missing_lock = _valid_payload()
    del missing_lock["candidate"]["lockfile_sha256"]
    res = _run_cli(str(_write_json(tmp_path / "ml.json", missing_lock)))
    assert res.returncode == 1
    assert "lockfile_sha256" in res.stderr

    non_str_field = _valid_payload()
    non_str_field["pr_run"]["tree_sha"] = 12345
    res = _run_cli(str(_write_json(tmp_path / "ns.json", non_str_field)))
    assert res.returncode == 1
    assert "tree_sha" in res.stderr

    bool_field = _valid_payload()
    bool_field["pr_run"]["jobs"][0]["conclusion"] = True
    res = _run_cli(str(_write_json(tmp_path / "bf.json", bool_field)))
    assert res.returncode == 1
    assert "conclusion" in res.stderr

    non_list_jobs = _valid_payload()
    non_list_jobs["pr_run"]["jobs"] = {}
    res = _run_cli(str(_write_json(tmp_path / "nl.json", non_list_jobs)))
    assert res.returncode == 1
    assert "jobs" in res.stderr


def test_negative_missing_file_and_bad_cli_arity(tmp_path: Path) -> None:
    res_missing = _run_cli(str(tmp_path / "does_not_exist.json"))
    assert res_missing.returncode == 1
    assert "unreadable file" in res_missing.stderr

    res_three = _run_cli(
        str(tmp_path / "a.json"),
        str(tmp_path / "b.json"),
        str(tmp_path / "c.json"),
    )
    assert res_three.returncode == 2


def test_negative_empty_jobs_list(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["pr_run"]["jobs"] = []
    res = _run_cli("--json", str(_write_json(tmp_path / "empty_jobs.json", payload)))
    assert res.returncode == 1
    body = json.loads(res.stdout)
    assert body["eligible"] is False
    assert any("must not be empty" in reason for reason in body["reasons"])


def test_negative_symlink_and_non_regular_file_rejected(tmp_path: Path) -> None:
    target = _write_json(tmp_path / "target.json", _valid_payload())
    link = tmp_path / "link.json"
    link.symlink_to(target)
    res_link = _run_cli(str(link))
    assert res_link.returncode == 1
    assert "symlink" in res_link.stderr.lower()

    pr_target = _write_json(
        tmp_path / "pr_run.json",
        {"schema_version": SCHEMA_VERSION, **_valid_payload()["pr_run"]},
    )
    cand_link = tmp_path / "cand_link.json"
    cand_link.symlink_to(
        _write_json(
            tmp_path / "cand_target.json",
            {"schema_version": SCHEMA_VERSION, **_valid_payload()["candidate"]},
        )
    )
    res_two_link = _run_cli(str(pr_target), str(cand_link))
    assert res_two_link.returncode == 1
    assert "symlink" in res_two_link.stderr.lower()

    subdir = tmp_path / "subdir.json"
    subdir.mkdir()
    res_dir = _run_cli(str(subdir))
    assert res_dir.returncode == 1
    assert "non-regular" in res_dir.stderr.lower()


def test_negative_two_file_bad_schema_extra_key_and_missing_second(tmp_path: Path) -> None:
    payload = _valid_payload()
    pr_valid = _write_json(
        tmp_path / "pr_valid.json",
        {"schema_version": SCHEMA_VERSION, **payload["pr_run"]},
    )
    cand_bad_schema = _write_json(
        tmp_path / "cand_bad_schema.json",
        {"schema_version": "jaxfne.ci_qualification_reuse.v0", **payload["candidate"]},
    )
    res_schema = _run_cli("--json", str(pr_valid), str(cand_bad_schema))
    assert res_schema.returncode == 1
    body_schema = json.loads(res_schema.stdout)
    assert body_schema["eligible"] is False
    assert any("schema_version" in reason for reason in body_schema["reasons"])

    pr_extra_key = _write_json(
        tmp_path / "pr_extra.json",
        {"schema_version": SCHEMA_VERSION, "override": True, **payload["pr_run"]},
    )
    cand_valid = _write_json(
        tmp_path / "cand_valid.json",
        {"schema_version": SCHEMA_VERSION, **payload["candidate"]},
    )
    res_extra = _run_cli("--json", str(pr_extra_key), str(cand_valid))
    assert res_extra.returncode == 1
    body_extra = json.loads(res_extra.stdout)
    assert body_extra["eligible"] is False
    assert any("override" in reason for reason in body_extra["reasons"])

    res_missing_second = _run_cli("--json", str(pr_valid), str(tmp_path / "missing_cand.json"))
    assert res_missing_second.returncode == 1
    body_missing = json.loads(res_missing_second.stdout)
    assert body_missing["eligible"] is False
    assert any("missing_cand.json" in reason for reason in body_missing["reasons"])


@pytest.mark.parametrize(
    ("bad_pr", "bad_cand", "expected_substr"),
    [
        ([], _valid_payload()["candidate"], "pr_run"),
        (_valid_payload()["pr_run"], "not-a-dict", "candidate"),
        (None, 42, "pr_run"),
    ],
)
def test_negative_direct_evaluate_reuse_non_dict_arguments(
    bad_pr: object, bad_cand: object, expected_substr: str
) -> None:
    mod = _load_script_module()
    result = mod.evaluate_reuse(bad_pr, bad_cand)
    assert result["eligible"] is False
    assert result["pr_commit_sha"] is None
    assert result["candidate_commit_sha"] is None
    assert result["tree_sha"] is None
    assert any(expected_substr in reason for reason in result["reasons"])


def test_early_return_json_keys_match_full_evaluation_keys(tmp_path: Path) -> None:
    valid_path = _write_json(tmp_path / "valid.json", _valid_payload())
    res_ok = _run_cli("--json", str(valid_path))
    assert res_ok.returncode == 0
    full_keys = set(json.loads(res_ok.stdout).keys())
    assert {"pr_commit_sha", "candidate_commit_sha", "tree_sha"}.issubset(full_keys)

    # Single-file load error (missing file)
    res_missing = _run_cli("--json", str(tmp_path / "nope.json"))
    assert res_missing.returncode == 1
    body_missing = json.loads(res_missing.stdout)
    assert set(body_missing.keys()) == full_keys
    assert body_missing["pr_commit_sha"] is None
    assert body_missing["candidate_commit_sha"] is None
    assert body_missing["tree_sha"] is None

    # Single-file symlink error
    link = tmp_path / "link.json"
    link.symlink_to(valid_path)
    res_link = _run_cli("--json", str(link))
    assert res_link.returncode == 1
    body_link = json.loads(res_link.stdout)
    assert set(body_link.keys()) == full_keys
    assert body_link["pr_commit_sha"] is None
    assert body_link["candidate_commit_sha"] is None
    assert body_link["tree_sha"] is None

    # Combined file with non-dict pr_run / candidate
    bad_shape = _valid_payload()
    bad_shape["pr_run"] = []
    res_shape = _run_cli("--json", str(_write_json(tmp_path / "bad_shape.json", bad_shape)))
    assert res_shape.returncode == 1
    body_shape = json.loads(res_shape.stdout)
    assert set(body_shape.keys()) == full_keys
    assert body_shape["pr_commit_sha"] is None
    assert body_shape["candidate_commit_sha"] is None
    assert body_shape["tree_sha"] is None

    # Two-file load error (missing second file)
    pr_path = _write_json(
        tmp_path / "pr_run.json",
        {"schema_version": SCHEMA_VERSION, **_valid_payload()["pr_run"]},
    )
    res_two = _run_cli("--json", str(pr_path), str(tmp_path / "absent.json"))
    assert res_two.returncode == 1
    body_two = json.loads(res_two.stdout)
    assert set(body_two.keys()) == full_keys
    assert body_two["pr_commit_sha"] is None
    assert body_two["candidate_commit_sha"] is None
    assert body_two["tree_sha"] is None

    # Direct non-dict evaluate_reuse call
    mod = _load_script_module()
    direct_err = mod.evaluate_reuse(None, None)
    assert set(direct_err.keys()) == full_keys


def test_negative_parent_directory_symlink_rejected(tmp_path: Path, monkeypatch) -> None:
    real_dir = tmp_path / "real_dir"
    nested = real_dir / "sub"
    nested.mkdir(parents=True)
    _write_json(nested / "evidence.json", _valid_payload())
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir)

    res_direct = _run_cli(str(sym_parent / "sub" / "evidence.json"))
    assert res_direct.returncode == 1
    assert "symlink" in res_direct.stderr.lower()

    # Also reject symlinked parent directories outside tempfile.gettempdir().
    other_tmp = tmp_path / "other_tmp"
    other_tmp.mkdir()
    res_outside_tmp = _run_cli(
        str(sym_parent / "sub" / "evidence.json"),
        env={**os.environ, "TMPDIR": str(other_tmp)},
    )
    assert res_outside_tmp.returncode == 1
    assert "symlink" in res_outside_tmp.stderr.lower()

    # Also test a symlinked parent strictly below the repository root.
    mod = _load_script_module()
    fake_repo = tmp_path / "fake_repo"
    fake_script = fake_repo / "scripts" / "check_ci_qualification_reuse.py"
    fake_script.parent.mkdir(parents=True)
    fake_script.write_text("", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_json(outside / "evidence.json", _valid_payload())
    repo_link = fake_repo / "linked_dir"
    repo_link.symlink_to(outside)
    monkeypatch.setattr(mod, "__file__", str(fake_script))
    doc, err = mod._load_strict_json_object(repo_link / "evidence.json")
    assert doc is None
    assert err is not None and "symlink" in err.lower()
