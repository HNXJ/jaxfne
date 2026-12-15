"""Tests for scripts/audit_doc_code_integrity.py recursive traversal & planted errors."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_doc_code_integrity import check_fences, check_skill_refs  # noqa: E402


def test_live_docs_and_skills_pass_recursively():
    stats: dict[str, int] = {}
    violations = check_fences(stats=stats) + check_skill_refs()
    assert violations == [], f"Unexpected doc/skill violations: {violations}"
    # Must traverse nested guides and tutorials (>20 files total, not just top-level)
    assert stats["files_scanned"] >= 25
    assert stats["fences_checked"] >= 50


def test_planted_missing_symbol_in_nested_guide_fails(tmp_path):
    guide = tmp_path / "docs" / "guides" / "state" / "nested_planted.md"
    guide.parent.mkdir(parents=True)
    (tmp_path / "docs" / "tutorials").mkdir(parents=True)
    guide.write_text(
        "# Nested guide\n\n```python\nimport jaxfne as jtfne\njtfne.nonexistent_planted_symbol_xyz()\n```\n",
        encoding="utf-8",
    )
    violations = check_fences(root=tmp_path)
    assert any(
        v["kind"] == "missing-symbol"
        and v["file"] == "docs/guides/state/nested_planted.md"
        and v["text"] == "nonexistent_planted_symbol_xyz"
        for v in violations
    ), f"Planted nested guide error was not detected: {violations}"


def test_planted_unparsed_fence_in_nested_tutorial_fails(tmp_path):
    tut = tmp_path / "docs" / "tutorials" / "construct" / "nested_planted.md"
    tut.parent.mkdir(parents=True)
    (tmp_path / "docs" / "guides").mkdir(parents=True)
    tut.write_text(
        "# Nested tutorial\n\n```python\ndef broken_syntax(:\n    pass\n```\n",
        encoding="utf-8",
    )
    violations = check_fences(root=tmp_path)
    assert any(
        v["kind"] == "unparsed-fence" and v["file"] == "docs/tutorials/construct/nested_planted.md"
        for v in violations
    ), f"Planted nested tutorial syntax error was not detected: {violations}"
