#!/usr/bin/env python3
"""Fail-closed verifier for bounded CI qualification reuse.

Checks whether a candidate commit (for example, a merge commit on ``main``) may
reuse a prior successful Release CI qualification run without weakening any
mandatory gate. Pure standard library, zero network calls, and zero workflow
mutations.

Usage
-----
Single combined evidence file::

    python scripts/check_ci_qualification_reuse.py evidence.json

Two separate JSON files (PR run and candidate commit)::

    python scripts/check_ci_qualification_reuse.py pr_run.json candidate.json

Exit codes: ``0`` iff eligible to reuse; ``1`` on any mismatch, missing/extra
field, invalid SHA, incomplete/non-success/duplicate job, or malformed JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "jaxfne.ci_qualification_reuse.v1"
DEFAULT_REPOSITORY = "HNXJ/jaxfne"

# Exact ordered job ids from .github/workflows/release_ci.yml.
# Pinned by tests/test_ci_qualification_reuse.py::test_required_jobs_match_release_ci_workflow.
REQUIRED_RELEASE_CI_JOBS: tuple[str, ...] = (
    "static-docs",
    "release-test",
    "paper-lanes",
    "release-build",
    "publication",
    "release-gate",
)

_GIT_SHA_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_COMBINED_KEYS = frozenset({"schema_version", "pr_run", "candidate"})
_COMMON_RUN_KEYS = frozenset(
    {"repository", "commit_sha", "tree_sha", "workflow_sha256", "lockfile_sha256"}
)
_PR_RUN_KEYS = _COMMON_RUN_KEYS | frozenset({"jobs"})
_CANDIDATE_KEYS = _COMMON_RUN_KEYS
_PR_FILE_KEYS = _PR_RUN_KEYS | frozenset({"schema_version"})
_CANDIDATE_FILE_KEYS = _CANDIDATE_KEYS | frozenset({"schema_version"})
_JOB_KEYS = frozenset({"name", "status", "conclusion"})


def _reject_non_strict_constant(token: str) -> Any:
    raise ValueError(f"non-strict JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON object key rejected: {key!r}")
        obj[key] = value
    return obj


def _has_symlink_component_below(abs_path: Path, anchor: Path) -> bool:
    cur = abs_path
    while cur != anchor:
        if cur.is_symlink():
            return True
        parent = cur.parent
        if parent == cur:
            return True
        cur = parent
    return False


def _load_strict_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        if path.is_symlink():
            return None, f"{path}: unreadable file: symlink rejected"
        abs_path = Path(os.path.abspath(path))
        repo_raw = Path(os.path.abspath(Path(__file__).parent.parent))
        repo_resolved = Path(__file__).resolve().parents[1]
        if abs_path.is_relative_to(repo_raw):
            if _has_symlink_component_below(abs_path, repo_raw):
                return None, f"{path}: unreadable file: symlink rejected"
            if not path.resolve().is_relative_to(repo_resolved):
                return None, f"{path}: unreadable file: symlink escape rejected"
        elif abs_path.is_relative_to(repo_resolved):
            if _has_symlink_component_below(abs_path, repo_resolved):
                return None, f"{path}: unreadable file: symlink rejected"
            if not path.resolve().is_relative_to(repo_resolved):
                return None, f"{path}: unreadable file: symlink escape rejected"
        else:
            anchors: list[Path] = []
            if not path.is_absolute():
                anchors.append(Path(os.path.abspath(Path.cwd())))
            tmp_raw = Path(os.path.abspath(tempfile.gettempdir()))
            tmp_resolved = tmp_raw.resolve()
            anchors.extend([tmp_raw, tmp_resolved])
            for anchor in anchors:
                if abs_path.is_relative_to(anchor) and _has_symlink_component_below(abs_path, anchor):
                    return None, f"{path}: unreadable file: symlink rejected"
        if not path.is_file():
            return None, f"{path}: unreadable file: missing or non-regular file"
        raw = path.read_bytes()
    except OSError as exc:
        return None, f"{path}: unreadable file: {exc}"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, f"{path}: invalid UTF-8: {exc}"
    if not text.strip():
        return None, f"{path}: empty JSON document"
    try:
        data = json.loads(
            text,
            parse_constant=_reject_non_strict_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"{path}: invalid or non-strict JSON: {exc}"
    if type(data) is not dict:
        return None, f"{path}: expected top-level JSON object, got {type(data).__name__}"
    return data, None


def _check_keys(
    obj: dict[str, Any], expected: frozenset[str], label: str, reasons: list[str]
) -> None:
    keys = set(obj.keys())
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing:
        reasons.append(f"{label}: missing required field(s): {', '.join(missing)}")
    if extra:
        reasons.append(f"{label}: unexpected extra field(s): {', '.join(extra)}")


def _require_nonempty_str(
    obj: dict[str, Any], key: str, label: str, reasons: list[str]
) -> str | None:
    if key not in obj:
        return None
    val = obj[key]
    if type(val) is not str:
        reasons.append(f"{label}.{key}: expected string, got {type(val).__name__}")
        return None
    if not val or val != val.strip():
        reasons.append(f"{label}.{key}: must be a non-empty string without surrounding whitespace")
        return None
    return val


def _require_hex(
    obj: dict[str, Any],
    key: str,
    pattern: re.Pattern[str],
    expected_len: int,
    label: str,
    reasons: list[str],
) -> str | None:
    val = _require_nonempty_str(obj, key, label, reasons)
    if val is None:
        return None
    if not pattern.match(val):
        reasons.append(f"{label}.{key}: must be {expected_len}-char lowercase hex, got {val!r}")
        return None
    return val


def _validate_schema_version(obj: dict[str, Any], label: str, reasons: list[str]) -> None:
    version = _require_nonempty_str(obj, "schema_version", label, reasons)
    if version is not None and version != SCHEMA_VERSION:
        reasons.append(
            f"{label}.schema_version: expected {SCHEMA_VERSION!r}, got {version!r}"
        )


def _validate_common_section(
    obj: dict[str, Any],
    label: str,
    expected_repo: str,
    reasons: list[str],
) -> dict[str, str | None]:
    repo = _require_nonempty_str(obj, "repository", label, reasons)
    if repo is not None and repo != expected_repo:
        reasons.append(f"{label}.repository: expected {expected_repo!r}, got {repo!r}")
    commit_sha = _require_hex(obj, "commit_sha", _GIT_SHA_RE, 40, label, reasons)
    tree_sha = _require_hex(obj, "tree_sha", _GIT_SHA_RE, 40, label, reasons)
    workflow_sha256 = _require_hex(obj, "workflow_sha256", _SHA256_RE, 64, label, reasons)
    lockfile_sha256 = _require_hex(obj, "lockfile_sha256", _SHA256_RE, 64, label, reasons)
    return {
        "repository": repo,
        "commit_sha": commit_sha,
        "tree_sha": tree_sha,
        "workflow_sha256": workflow_sha256,
        "lockfile_sha256": lockfile_sha256,
    }


def _validate_jobs(obj: dict[str, Any], label: str, reasons: list[str]) -> None:
    if "jobs" not in obj:
        return
    jobs = obj["jobs"]
    if type(jobs) is not list:
        reasons.append(f"{label}.jobs: expected list, got {type(jobs).__name__}")
        return
    if not jobs:
        reasons.append(f"{label}.jobs: must not be empty")
        return

    seen: set[str] = set()
    required_set = set(REQUIRED_RELEASE_CI_JOBS)
    for idx, entry in enumerate(jobs):
        entry_label = f"{label}.jobs[{idx}]"
        if type(entry) is not dict:
            reasons.append(f"{entry_label}: expected object, got {type(entry).__name__}")
            continue
        _check_keys(entry, _JOB_KEYS, entry_label, reasons)
        name = _require_nonempty_str(entry, "name", entry_label, reasons)
        detail_label = f"{entry_label} ({name})" if name is not None else entry_label
        status = _require_nonempty_str(entry, "status", detail_label, reasons)
        conclusion = _require_nonempty_str(entry, "conclusion", detail_label, reasons)
        if name is None:
            continue
        if name in seen:
            reasons.append(f"{detail_label}: duplicate job entry {name!r}")
            continue
        seen.add(name)
        if name not in required_set:
            reasons.append(f"{detail_label}: unexpected job {name!r}")
            continue
        if status is not None and status != "completed":
            reasons.append(
                f"{detail_label}: status must be 'completed', got {status!r}"
            )
        if conclusion is not None and conclusion != "success":
            reasons.append(
                f"{detail_label}: conclusion must be 'success', got {conclusion!r}"
            )

    missing_jobs = [name for name in REQUIRED_RELEASE_CI_JOBS if name not in seen]
    if missing_jobs:
        reasons.append(f"{label}.jobs: missing required job(s): {', '.join(missing_jobs)}")


def _error_result(expected_repo: str, reasons: list[str]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "eligible": False,
        "repository": expected_repo,
        "pr_commit_sha": None,
        "candidate_commit_sha": None,
        "tree_sha": None,
        "required_jobs": list(REQUIRED_RELEASE_CI_JOBS),
        "reasons": reasons,
    }


def evaluate_reuse(
    pr_run: dict[str, Any],
    candidate: dict[str, Any],
    *,
    expected_repo: str = DEFAULT_REPOSITORY,
    pr_label: str = "pr_run",
    candidate_label: str = "candidate",
    check_section_keys: bool = True,
) -> dict[str, Any]:
    """Validate reuse eligibility from already-parsed JSON objects."""
    reasons: list[str] = []

    if type(expected_repo) is not str or not expected_repo or expected_repo != expected_repo.strip():
        reasons.append(f"expected_repo: invalid repository identifier {expected_repo!r}")

    if type(pr_run) is not dict:
        reasons.append(f"{pr_label}: expected object, got {type(pr_run).__name__}")
    if type(candidate) is not dict:
        reasons.append(f"{candidate_label}: expected object, got {type(candidate).__name__}")
    if type(pr_run) is not dict or type(candidate) is not dict:
        return _error_result(expected_repo, reasons)

    if check_section_keys:
        _check_keys(pr_run, _PR_RUN_KEYS, pr_label, reasons)
        _check_keys(candidate, _CANDIDATE_KEYS, candidate_label, reasons)

    pr_vals = _validate_common_section(pr_run, pr_label, expected_repo, reasons)
    cand_vals = _validate_common_section(candidate, candidate_label, expected_repo, reasons)
    _validate_jobs(pr_run, pr_label, reasons)

    for key in ("tree_sha", "workflow_sha256", "lockfile_sha256"):
        pr_v = pr_vals[key]
        cand_v = cand_vals[key]
        if pr_v is not None and cand_v is not None and pr_v != cand_v:
            reasons.append(f"{key}: mismatch between {pr_label} ({pr_v}) and {candidate_label} ({cand_v})")

    eligible = not reasons
    return {
        "schema_version": SCHEMA_VERSION,
        "eligible": eligible,
        "repository": expected_repo,
        "pr_commit_sha": pr_vals["commit_sha"],
        "candidate_commit_sha": cand_vals["commit_sha"],
        "tree_sha": cand_vals["tree_sha"] if eligible else None,
        "required_jobs": list(REQUIRED_RELEASE_CI_JOBS),
        "reasons": reasons,
    }


def _evaluate_paths(paths: list[Path], expected_repo: str) -> dict[str, Any]:
    if len(paths) == 1:
        doc, err = _load_strict_json_object(paths[0])
        if err is not None or doc is None:
            return _error_result(expected_repo, [err or "failed to load evidence file"])
        reasons: list[str] = []
        _check_keys(doc, _COMBINED_KEYS, "evidence", reasons)
        _validate_schema_version(doc, "evidence", reasons)
        pr_run = doc.get("pr_run")
        candidate = doc.get("candidate")
        if "pr_run" in doc and type(pr_run) is not dict:
            reasons.append(f"evidence.pr_run: expected object, got {type(pr_run).__name__}")
        if "candidate" in doc and type(candidate) is not dict:
            reasons.append(f"evidence.candidate: expected object, got {type(candidate).__name__}")
        if reasons and (type(pr_run) is not dict or type(candidate) is not dict):
            return _error_result(expected_repo, reasons)
        assert isinstance(pr_run, dict) and isinstance(candidate, dict)
        result = evaluate_reuse(pr_run, candidate, expected_repo=expected_repo)
        if reasons:
            result["eligible"] = False
            result["tree_sha"] = None
            result["reasons"] = reasons + result["reasons"]
        return result

    pr_doc, pr_err = _load_strict_json_object(paths[0])
    cand_doc, cand_err = _load_strict_json_object(paths[1])
    load_errors = [err for err in (pr_err, cand_err) if err is not None]
    if load_errors or pr_doc is None or cand_doc is None:
        return _error_result(expected_repo, load_errors or ["failed to load evidence files"])

    header_reasons: list[str] = []
    _check_keys(pr_doc, _PR_FILE_KEYS, "pr_run", header_reasons)
    _check_keys(cand_doc, _CANDIDATE_FILE_KEYS, "candidate", header_reasons)
    _validate_schema_version(pr_doc, "pr_run", header_reasons)
    _validate_schema_version(cand_doc, "candidate", header_reasons)
    result = evaluate_reuse(
        pr_doc,
        cand_doc,
        expected_repo=expected_repo,
        check_section_keys=False,
    )
    if header_reasons:
        result["eligible"] = False
        result["tree_sha"] = None
        result["reasons"] = header_reasons + result["reasons"]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed verifier checking whether a candidate commit may reuse "
            "a prior successful Release CI qualification run."
        )
    )
    parser.add_argument(
        "evidence",
        nargs="+",
        type=Path,
        help="One combined evidence JSON file, or two JSON files: <pr_run.json> <candidate.json>.",
    )
    parser.add_argument(
        "--expected-repo",
        default=DEFAULT_REPOSITORY,
        help=f"Expected owner/repo string (default: {DEFAULT_REPOSITORY}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON verdict to stdout.",
    )
    args = parser.parse_args(argv)
    if len(args.evidence) not in (1, 2):
        parser.error("expected 1 combined evidence JSON file or 2 files (<pr_run.json> <candidate.json>)")

    result = _evaluate_paths(args.evidence, args.expected_repo)
    if args.emit_json:
        print(json.dumps(result, indent=2))
        return 0 if result["eligible"] else 1

    if result["eligible"]:
        print(
            f"ELIGIBLE: repo={result['repository']} tree_sha={result['tree_sha']} "
            f"jobs={len(result['required_jobs'])}/{len(result['required_jobs'])}"
        )
        return 0

    for reason in result["reasons"]:
        print(f"REJECTED: {reason}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
