#!/usr/bin/env python3
"""Tracked-tree size gate: fail CI when the tracked tree grows back.

Sizes come from git blobs, not the working tree (CRLF on Windows would
differ): ``git ls-files -s`` -> blob ids -> ``git cat-file --batch-check``
object sizes. Index state, so a staged new file counts.

Usage:
    python scripts/check_tree_size.py           # report
    python scripts/check_tree_size.py --check   # exit 1 on violation
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST_PATH = Path(__file__).resolve().parent / "tree_size_allowlist.json"

GROWTH_HEADROOM = 1.10


def _reject_dups(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r} in allowlist")
        out[k] = v
    return out


def _reject_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token!r} in allowlist")


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"allowlist {name} must be a non-negative integer, got {value!r}")
    return value


def load_allowlist() -> dict:
    try:
        raw = ALLOWLIST_PATH.read_text(encoding="utf-8")
        data = json.loads(
            raw,
            object_pairs_hook=_reject_dups,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"cannot load allowlist {ALLOWLIST_PATH}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            f"allowlist {ALLOWLIST_PATH} must be a JSON object, got {type(data).__name__}"
        )
    return data


def tracked_sizes(repo_root: Path = ROOT) -> dict[str, int]:
    """Return {posix path: blob size in bytes} for every tracked file."""
    ls = subprocess.run(
        ["git", "ls-files", "-s", "-z"],  # -z: paths unquoted, as stored
        capture_output=True,
        encoding="utf-8",
        cwd=str(repo_root),
        check=True,
    )
    blobs: list[str] = []
    paths: list[str] = []
    for entry in ls.stdout.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        blob = meta.split()[1]
        blobs.append(blob)
        paths.append(path)
    if not blobs:
        raise RuntimeError(f"git ls-files returned no tracked files in {repo_root}")
    batch = subprocess.run(
        ["git", "cat-file", "--batch-check"],
        input="\n".join(blobs) + "\n",
        capture_output=True,
        encoding="utf-8",
        cwd=str(repo_root),
        check=True,
    )
    lines = batch.stdout.splitlines()
    if len(lines) != len(blobs):
        raise RuntimeError(
            f"git cat-file --batch-check: {len(lines)} response lines for"
            f" {len(blobs)} requested blobs"
        )
    sizes: dict[str, int] = {}
    for path, blob, line in zip(paths, blobs, lines):
        if path in sizes:
            raise RuntimeError(f"git ls-files -s: duplicate path {path!r}")
        fields = line.split()
        if len(fields) == 2 and fields[1] == "missing":
            raise RuntimeError(f"git cat-file --batch-check: blob {blob} for {path} missing")
        if len(fields) != 3 or fields[1] != "blob" or not fields[2].isdigit():
            raise RuntimeError(
                f"git cat-file --batch-check: malformed response line {line!r} for {path}"
            )
        if fields[0] != blob:
            raise RuntimeError(
                f"git cat-file --batch-check: response {fields[0]} does not match"
                f" requested blob {blob} for {path}"
            )
        sizes[path] = int(fields[2])
    return sizes


def check_tree(
    repo_root: Path = ROOT, allowlist: dict | None = None
) -> tuple[list[str], dict]:
    """Apply rules A/B/C; return (violations, info)."""
    allow = allowlist if allowlist is not None else load_allowlist()
    if not isinstance(allow, dict):
        raise ValueError(f"allowlist must be a JSON object, got {type(allow).__name__}")
    cap = _require_nonneg_int(allow.get("cap_bytes"), "cap_bytes")
    budget = _require_nonneg_int(allow.get("budget_bytes"), "budget_bytes")
    files_raw = allow.get("files", {})
    if not isinstance(files_raw, dict):
        raise ValueError(f"allowlist files must be a JSON object, got {type(files_raw).__name__}")
    listed: dict[str, int] = {}
    for k, v in files_raw.items():
        if not isinstance(k, str):
            raise ValueError(f"allowlist files key must be a string, got {k!r}")
        listed[k] = _require_nonneg_int(v, f"files[{k!r}]")
    sizes = tracked_sizes(repo_root)
    total = sum(sizes.values())
    over_cap = sum(1 for s in sizes.values() if s > cap)
    violations: list[str] = []
    for path in sorted(sizes):
        size = sizes[path]
        if size > cap and path not in listed:
            violations.append(f"over-cap-unlisted: {path} bytes={size} cap={cap}")
        elif path in listed and size > listed[path] * GROWTH_HEADROOM:
            violations.append(
                f"over-cap-grown: {path} bytes={size} recorded={listed[path]}"
            )
    for path in sorted(listed):
        if path not in sizes:
            violations.append(f"stale-allowlist-entry: {path}")
    if total > budget:
        violations.append(f"over-budget: total={total} budget={budget}")
    budget_files = allow.get("budget_files")
    if budget_files is not None:
        budget_files_int = _require_nonneg_int(budget_files, "budget_files")
        if len(sizes) > budget_files_int:
            violations.append(
                f"over-file-budget: files={len(sizes)} budget_files={budget_files_int}"
            )
    info = {
        "files": len(sizes),
        "total": total,
        "budget": budget,
        "over_cap": over_cap,
        "violations": len(violations),
    }
    return violations, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    violations, info = check_tree()
    print(
        f"tree-size: files={info['files']} total={info['total']}"
        f" budget={info['budget']} over_cap={info['over_cap']}"
        f" violations={info['violations']}"
    )
    for v in violations:
        print(v)
    if args.check and violations:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
