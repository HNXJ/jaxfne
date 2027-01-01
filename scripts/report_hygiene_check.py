#!/usr/bin/env python3
"""Report hygiene check tool.

Scans staged and generated files to ensure no AI agent, model names,
local scratch paths, or raw GOAL_COMPLETE tokens leak into public repo
surfaces or generated reports.
"""

from __future__ import annotations

import re
import sys
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Forbidden patterns
FORBIDDEN = [
    (re.compile(r"antigravity", re.IGNORECASE), "antigravity (agent name)"),
    (re.compile(r"gemini", re.IGNORECASE), "gemini (model name)"),
    (re.compile(r"claude", re.IGNORECASE), "claude (model/agent name)"),
    (re.compile(r"GOAL_COMPLETE"), "GOAL_COMPLETE (completion token)"),
    (re.compile(r"\bAgent:\s"), "Agent: (agent identifier)"),
]

# Excluded path prefixes (relative to REPO_ROOT, POSIX)
EXCLUDED_PREFIXES = (
    "artifacts/legacy",
    "internal_docs",
    # 2026-07-14: untracked (see .gitignore) but may still be present locally
    # on a machine that had them before the untracking -- PRP/agent working
    # notes, not doc content this check is meant to police.
    "artifacts/developer",
)

# Excluded files
EXCLUDED_FILES = {
    Path("scripts/report_hygiene_check.py"),
    # Governance/context sources intentionally name mirror directories.
    # Material context invariants (grammars, archival marking, source set,
    # router linkage) are enforced by tests/test_agent_context_hygiene.py;
    # the standalone scripts/audit_agent_context.py audit was removed
    # 2026-09-08 as stale/redundant (see repair note).
    Path("tests/test_agent_context_hygiene.py"),
    Path("pyproject.toml"), # references /.claude
    # Hash registry: its keys name pinned files, including artifacts/legacy paths excluded above.
    Path("scripts/record_hashes.json"),
}

# Allowed suffixes to scan (avoids scanning large generated HTML/JS visualizations)
ALLOWED_SUFFIXES = {
    ".md",
    ".py",
    ".json",
    ".yml",
    ".yaml",
    ".txt",
    ".ipynb",
}

def get_staged_files(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Get list of git staged (non-deleted) files using NUL-delimited UTF-8 paths."""
    res = subprocess.run(
        [
            "git",
            "-c",
            "core.quotepath=false",
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMRT",
            "-z",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        cwd=str(repo_root),
    )
    return [repo_root / entry for entry in res.stdout.split("\0") if entry]


def staged_renames(repo_root: Path = REPO_ROOT) -> list[tuple[str, str]]:
    """Staged renames as (old, new) repo-relative paths (rename detection on)."""
    res = subprocess.run(
        [
            "git",
            "-c",
            "core.quotepath=false",
            "diff",
            "--cached",
            "--name-status",
            "-M",
            "-z",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        cwd=str(repo_root),
    )
    tokens = res.stdout.split("\0")
    renames: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens) and tokens[i]:
        status = tokens[i]
        if status.startswith(("R", "C")):
            if i + 2 >= len(tokens):
                raise RuntimeError(f"Malformed git name-status output near token {i}: {status!r}")
            if status.startswith("R"):
                renames.append((tokens[i + 1], tokens[i + 2]))
            i += 3
        else:
            i += 2
    return renames


def _blob_id(repo_root: Path, rev: str) -> str | None:
    """Blob id for a revision path spec, or None when it does not resolve."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--verify", rev],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            cwd=str(repo_root),
        )
    except subprocess.CalledProcessError:
        return None
    return res.stdout.strip()


def _blob_bytes(repo_root: Path, rev: str) -> bytes | None:
    """Blob content for a revision path spec, or None when it does not resolve."""
    try:
        res = subprocess.run(
            ["git", "show", rev],
            capture_output=True,
            check=True,
            cwd=str(repo_root),
        )
    except subprocess.CalledProcessError:
        return None
    return res.stdout


def pure_rename_targets(repo_root: Path = REPO_ROOT) -> set[Path]:
    """Staged renames whose bytes are unchanged everywhere.

    A pure rename (``git mv``, R100) carries the HEAD blob under the old name
    into the index under the new name, so its staged blob equals its HEAD
    blob. A rename with staged edits has different blobs and is NOT skipped.
    The worktree must also match: ``git mv a b`` followed by an unstaged edit
    to ``b`` leaves the staged blob equal to the HEAD blob while the file on
    disk carries new bytes, so it stays in the scan set. Unresolvable blobs
    fail closed toward scanning (never skipped).
    """
    skips: set[Path] = set()
    for old, new in staged_renames(repo_root):
        head_blob = _blob_id(repo_root, f"HEAD:{old}")
        staged_blob = _blob_id(repo_root, f":{new}")
        if head_blob is None or head_blob != staged_blob:
            continue
        try:
            worktree_bytes = (repo_root / new).read_bytes()
        except OSError:
            continue
        if _blob_bytes(repo_root, f"HEAD:{old}") == worktree_bytes:
            skips.add(repo_root / new)
    return skips


def _symlink_escapes(path: Path, repo_root: Path) -> bool:
    """True when ``path`` is a symlink whose resolved target escapes ``repo_root``."""
    return path.is_symlink() and not path.resolve().is_relative_to(repo_root.resolve())


def collect_scan_paths(repo_root: Path = REPO_ROOT) -> set[Path]:
    """All scan candidates minus unchanged pure renames."""
    scan_paths: set[Path] = set()
    scan_dirs = ["docs", "outputs", "artifacts/tutorials", "examples"]
    for dname in scan_dirs:
        dir_path = repo_root / dname
        if dir_path.is_dir():
            for p in dir_path.rglob("*"):
                if p.is_symlink():
                    if _symlink_escapes(p, repo_root) or p.is_file():
                        scan_paths.add(p)
                elif p.is_file():
                    scan_paths.add(p)

    # Gather staged files
    for staged in get_staged_files(repo_root):
        scan_paths.add(staged)

    return scan_paths - pure_rename_targets(repo_root)


def is_excluded(path: Path, repo_root: Path = REPO_ROOT) -> bool:
    """Check if the given path is excluded from hygiene scanning."""
    if _symlink_escapes(path, repo_root):
        return False

    try:
        rel = path.relative_to(repo_root)
    except ValueError:
        try:
            rel = path.resolve().relative_to(repo_root.resolve())
        except ValueError:
            return False

    rel_posix = rel.as_posix()
    for prefix in EXCLUDED_PREFIXES:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True

    # Skip VCS / cache dirs by single segment
    for part in rel.parts[:-1]:
        if part in {".git", ".venv", ".pytest_cache", ".ruff_cache", "site"}:
            return True

    if rel in EXCLUDED_FILES:
        return True

    return False


def _display_path(path: Path, repo_root: Path = REPO_ROOT) -> str:
    """Report path relative to the repo, or absolute when outside it."""
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return str(path)


def _scan_text(content: str, display: str) -> list[str]:
    """Scan decoded text for forbidden patterns."""
    violations = []
    for pattern, desc in FORBIDDEN:
        for line_no, line in enumerate(content.splitlines(), 1):
            if pattern.search(line):
                violations.append(
                    f"{display}:{line_no} - Found {desc}: {line.strip()[:100]}"
                )
    return violations


def scan_file(path: Path, repo_root: Path = REPO_ROOT) -> list[str]:
    """Scan a single worktree file for forbidden patterns, returning violations."""
    if _symlink_escapes(path, repo_root):
        return [f"{_display_path(path, repo_root)} - Symlink escapes repository root: {path.resolve()}"]

    if not path.is_file():
        return []

    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        return []

    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as e:
        return [f"{_display_path(path, repo_root)} - Error reading: {e}"]
    return _scan_text(content, _display_path(path, repo_root))


def scan_staged_files(repo_root: Path = REPO_ROOT) -> list[str]:
    """Scan staged git index blobs (``git show :<path>``), skipping pure renames."""
    pure_skips = pure_rename_targets(repo_root)
    violations: list[str] = []
    for staged_path in sorted(get_staged_files(repo_root)):
        if staged_path in pure_skips or is_excluded(staged_path, repo_root):
            continue
        if _symlink_escapes(staged_path, repo_root):
            violations.append(
                f"{_display_path(staged_path, repo_root)} - Symlink escapes repository root: {staged_path.resolve()}"
            )
            continue
        if staged_path.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        rel_posix = staged_path.relative_to(repo_root).as_posix()
        raw = _blob_bytes(repo_root, f":{rel_posix}")
        if raw is None:
            violations.append(f"{rel_posix} - Unable to read staged blob")
            continue
        content = raw.decode("utf-8", errors="ignore")
        violations.extend(_scan_text(content, rel_posix))
    return violations


def main() -> int:
    try:
        all_violations = list(scan_staged_files(REPO_ROOT))
        target_files = [
            p for p in collect_scan_paths(REPO_ROOT) if not is_excluded(p, REPO_ROOT)
        ]
        for path in sorted(target_files):
            all_violations.extend(scan_file(path, REPO_ROOT))
    except (subprocess.CalledProcessError, OSError, RuntimeError) as e:
        print("=== REPORT HYGIENE CHECK FAILED ===", file=sys.stderr)
        print(str(e), file=sys.stderr)
        return 1

    # Preserve order while deduplicating identical staged+worktree hits.
    unique_violations = list(dict.fromkeys(all_violations))
    if unique_violations:
        print("=== REPORT HYGIENE VIOLATIONS DETECTED ===", file=sys.stderr)
        for v in unique_violations:
            print(v, file=sys.stderr)
        print("==========================================", file=sys.stderr)
        return 1

    print("Report hygiene check: CLEAN")
    return 0

if __name__ == "__main__":
    sys.exit(main())
