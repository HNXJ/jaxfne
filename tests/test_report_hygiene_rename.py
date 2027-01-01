"""A pure rename (``git mv``, R100) must not flag unchanged bytes.

Fail-first test: ``scripts/report_hygiene_check.py`` scans staged files, so a
staged pure rename is scanned even though its bytes are unchanged. The gate
must skip files whose staged blob equals their HEAD blob under the old name
(``git diff --cached --name-status -M``); a renamed file with edits is still
scanned.
"""

import subprocess
from pathlib import Path

import pytest

from scripts.report_hygiene_check import (
    collect_scan_paths,
    get_staged_files,
    is_excluded,
    pure_rename_targets,
    scan_file,
    scan_staged_files,
)


def _git(args: list[str], cwd: Path) -> None:
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(cwd),
        env={
            "GIT_AUTHOR_NAME": "hygiene-test",
            "GIT_AUTHOR_EMAIL": "hygiene-test@example.com",
            "GIT_COMMITTER_NAME": "hygiene-test",
            "GIT_COMMITTER_EMAIL": "hygiene-test@example.com",
        },
    )
    assert result.returncode == 0, f"git {' '.join(args)} failed: {result.stderr}"


def _init_repo(repo: Path) -> None:
    repo.mkdir()
    _git(["init"], repo)
    (repo / "notes.md").write_text("plain content\n", encoding="utf-8")
    _git(["add", "notes.md"], repo)
    _git(["commit", "-m", "fixture"], repo)


def test_pure_rename_is_skipped(tmp_path):
    """Staged R100 with identical bytes is not scanned."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    _git(["mv", "notes.md", "renamed.md"], repo)

    assert (repo / "renamed.md") in pure_rename_targets(repo)
    assert (repo / "renamed.md") not in collect_scan_paths(repo)


def test_renamed_with_edits_is_still_scanned(tmp_path):
    """A rename that also changes bytes stays in the scan set."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    _git(["mv", "notes.md", "renamed.md"], repo)
    with (repo / "renamed.md").open("a", encoding="utf-8") as handle:
        handle.write("this line mentions claude\n")
    _git(["add", "renamed.md"], repo)

    assert (repo / "renamed.md") not in pure_rename_targets(repo)
    assert (repo / "renamed.md") in collect_scan_paths(repo)
    assert any("Found claude" in hit for hit in scan_file(repo / "renamed.md"))


def test_rename_with_unstaged_edit_is_still_scanned(tmp_path):
    """``git mv`` plus an unstaged edit escapes neither the index nor the scan."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    _git(["mv", "notes.md", "renamed.md"], repo)
    with (repo / "renamed.md").open("a", encoding="utf-8") as handle:
        handle.write("this line mentions claude\n")

    assert (repo / "renamed.md") not in pure_rename_targets(repo)
    assert (repo / "renamed.md") in collect_scan_paths(repo)
    assert any("Found claude" in hit for hit in scan_file(repo / "renamed.md"))


def test_forbidden_bypass_words_are_not_exempt(tmp_path):
    """Lines naming EXCLUDED_FILES or FORBIDDEN must still be scanned."""
    f = tmp_path / "note.md"
    f.write_text("EXCLUDED_FILES mentions claude\nFORBIDDEN mentions gemini\n", encoding="utf-8")
    hits = scan_file(f, repo_root=tmp_path)
    assert any("Found claude" in h for h in hits), hits
    assert any("Found gemini" in h for h in hits), hits


def test_uppercase_suffix_is_scanned(tmp_path):
    """Suffix check must be case-insensitive."""
    f = tmp_path / "NOTE.MD"
    f.write_text("mentions claude\n", encoding="utf-8")
    hits = scan_file(f, repo_root=tmp_path)
    assert any("Found claude" in h for h in hits), hits


def test_outside_path_not_excluded_and_escaping_symlink_rejected(tmp_path):
    """Paths outside repo_root must not be silently excluded, and escaping symlinks fail."""
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("mentions claude\n", encoding="utf-8")
    assert is_excluded(outside, repo_root=repo) is False

    link = repo / "escape.md"
    link.symlink_to(outside)
    hits = scan_file(link, repo_root=repo)
    assert any("Symlink escapes" in h for h in hits), hits


def test_get_staged_files_fails_closed_on_git_error(tmp_path):
    """Non-git directory must raise instead of returning an empty list."""
    with pytest.raises(subprocess.CalledProcessError):
        get_staged_files(tmp_path)


def test_staged_index_blob_scanned_with_non_ascii_name(tmp_path):
    """Staged blob containing forbidden text is caught even if worktree is overwritten cleanly."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    fname = "note with caf\u00e9.md"
    target = repo / fname
    target.write_text("contains claude in index\n", encoding="utf-8")
    _git(["add", fname], repo)
    # Overwrite worktree with clean text; index still holds the leak.
    target.write_text("clean worktree text\n", encoding="utf-8")

    staged = get_staged_files(repo)
    assert target in staged, staged
    hits = scan_staged_files(repo)
    assert any("Found claude" in h and "caf\u00e9" in h for h in hits), hits
