"""CLI contract for the release freeze and metadata scripts (T-33 tooling ruling).

Both scripts are check-only: neither has a write path, so neither takes a
``--check`` flag; invoking a script performs its check.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_SCRIPT = REPO_ROOT / "scripts" / "release" / "assert_release_freeze.py"
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync_release_metadata.py"


def run_script(script: Path, args: list, cwd: Path) -> tuple:
    """Run a script and return (exit_code, stdout, stderr)."""
    result = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(cwd),
    )
    return result.returncode, result.stdout, result.stderr


@pytest.mark.parametrize("script", [FREEZE_SCRIPT, SYNC_SCRIPT], ids=["freeze", "metadata"])
def test_check_flag_is_rejected(script, tmp_path):
    """There is no write path, so there is no --check flag to accept."""
    code, _, err = run_script(script, ["--check"], tmp_path)
    assert code != 0, "expected argparse to reject the removed --check flag"
    assert "unrecognized arguments: --check" in err


@pytest.mark.parametrize("script", [FREEZE_SCRIPT, SYNC_SCRIPT], ids=["freeze", "metadata"])
def test_help_has_no_check_flag(script):
    """--help must not advertise a flag the parser rejects."""
    code, out, _ = run_script(script, ["--help"], REPO_ROOT)
    assert code == 0
    assert "--check" not in out


def test_metadata_check_passes_on_this_tree():
    """The bare call checks the real version sources and passes when they agree."""
    code, out, _ = run_script(SYNC_SCRIPT, [], REPO_ROOT)
    assert code == 0, out
    assert "All versions consistent" in out


def test_metadata_check_passes_from_outside_repo_cwd(tmp_path):
    """Paths resolve relative to REPO_ROOT, not the caller's working directory."""
    code, out, err = run_script(SYNC_SCRIPT, [], tmp_path)
    assert code == 0, (out, err)
    assert "All versions consistent" in out


def test_metadata_parsers_use_structured_sources_and_origin_guard(tmp_path, monkeypatch):
    """TOML/YAML parsing avoids regex decoys, version.md is anchored, import checks origin."""
    from scripts import sync_release_metadata as srm

    (tmp_path / "pyproject.toml").write_text(
        '[tool.decoy]\nversion = "9.9.9"\n\n[project]\nversion = "1.2.3"\n',
        encoding="utf-8",
    )
    assert srm.get_version_from_pyproject(tmp_path) == "1.2.3"

    (tmp_path / "mkdocs.yml").write_text(
        'decoy:\n  jaxfne_version: "9.9.9"\nextra:\n  jaxfne_version: "1.2.3"\n',
        encoding="utf-8",
    )
    assert srm.get_version_from_mkdocs(tmp_path) == "1.2.3"

    doc_dir = tmp_path / "docs" / "_generated"
    doc_dir.mkdir(parents=True)
    doc_file = doc_dir / "version.md"
    doc_file.write_text("Prefix\nCurrent source version: 1.2.3\nSuffix\n", encoding="utf-8")
    assert srm.get_version_from_doc_version(tmp_path) is None
    doc_file.write_text("Current source version: 1.2.3\r\n", encoding="utf-8")
    assert srm.get_version_from_doc_version(tmp_path) == "1.2.3"

    import types

    fake_none = types.SimpleNamespace(__file__=None, __version__="1.2.3")
    monkeypatch.setitem(sys.modules, "jaxfne", fake_none)
    with pytest.raises(RuntimeError, match="__file__"):
        srm.get_version_from_import(tmp_path)

    fake_outside = types.SimpleNamespace(
        __file__="/nonexistent/site-packages/jaxfne/__init__.py",
        __version__="1.2.3",
    )
    monkeypatch.setitem(sys.modules, "jaxfne", fake_outside)
    with pytest.raises(RuntimeError, match="expected inside"):
        srm.get_version_from_import(tmp_path)
