"""Regression tests for fail-closed guards in scripts/harness/."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_harness_module(name: str, filename: str):
    path = REPO / "scripts" / "harness" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. gate0_git_reality.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('{"release_target_version": "1.0.0", "x": NaN}', "invalid JSON constant"),
        ('{"release_target_version": "1.0.0", "x": Infinity}', "invalid JSON constant"),
        ('{"release_target_version": "1.0.0", "x": -Infinity}', "invalid JSON constant"),
        ('{"release_target_version": "1.0.0", "x": 1, "x": 2}', "duplicate JSON key"),
    ],
)
def test_gate0_rejects_non_strict_release_authority_json(tmp_path, payload, expected):
    gate0 = _load_harness_module("gate0_test_auth", "gate0_git_reality.py")
    (tmp_path / "pyproject.toml").write_text('version = "1.0.0"\n', encoding="utf-8")
    auth = tmp_path / "artifacts" / "release" / "current_release_authorities.json"
    auth.parent.mkdir(parents=True)
    auth.write_text(payload, encoding="utf-8")
    err = gate0.validate_release_authorities(tmp_path, "RELEASE")
    assert err is not None and expected in err


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('{"version": "1.0.0", "x": NaN}', "invalid JSON constant"),
        ('{"version": "1.0.0", "x": Infinity}', "invalid JSON constant"),
        ('{"version": "1.0.0", "x": -Infinity}', "invalid JSON constant"),
        ('{"version": "1.0.0", "x": 1, "x": 2}', "duplicate JSON key"),
    ],
)
def test_gate0_rejects_non_strict_receipt_json(tmp_path, payload, expected):
    gate0 = _load_harness_module("gate0_test_receipt_json", "gate0_git_reality.py")
    (tmp_path / "pyproject.toml").write_text('version = "1.0.0"\n', encoding="utf-8")
    auth = tmp_path / "artifacts" / "release" / "current_release_authorities.json"
    auth.parent.mkdir(parents=True)
    receipt = tmp_path / "artifacts" / "release" / "receipt.json"
    receipt.write_text(payload, encoding="utf-8")
    auth.write_text(
        json.dumps(
            {
                "release_target_version": "1.0.0",
                "release_receipt": "artifacts/release/receipt.json",
            }
        ),
        encoding="utf-8",
    )
    err = gate0.validate_release_authorities(tmp_path, "RELEASE")
    assert err is not None and expected in err


def test_gate0_rejects_receipt_path_escape_and_symlink(tmp_path):
    gate0 = _load_harness_module("gate0_test_escape", "gate0_git_reality.py")
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text('{"version": "9.9.9"}\n', encoding="utf-8")
    (root / "pyproject.toml").write_text('version = "1.0.0"\n', encoding="utf-8")
    auth = root / "artifacts" / "release" / "current_release_authorities.json"
    auth.parent.mkdir(parents=True)

    for bad_rel in (str(outside), "../outside.json", "artifacts/\x00receipt.json"):
        auth.write_text(
            json.dumps({"release_target_version": "1.0.0", "release_receipt": bad_rel}),
            encoding="utf-8",
        )
        err = gate0.validate_release_authorities(root, "RELEASE")
        assert err is not None, f"Expected containment error for {bad_rel!r}"

    link = root / "artifacts" / "release" / "link.json"
    link.symlink_to(outside)
    auth.write_text(
        json.dumps(
            {
                "release_target_version": "1.0.0",
                "release_receipt": "artifacts/release/link.json",
            }
        ),
        encoding="utf-8",
    )
    err = gate0.validate_release_authorities(root, "RELEASE")
    assert err is not None, "Expected containment error for symlink escape"


def test_gate0_run_git_passes_timeout(monkeypatch, tmp_path):
    gate0 = _load_harness_module("gate0_test_timeout", "gate0_git_reality.py")
    seen: dict[str, object] = {}

    def fake_run(*args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return subprocess.CompletedProcess(args[0], 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(gate0.subprocess, "run", fake_run)
    rc, out = gate0.run_git(["status"], cwd=tmp_path)
    assert rc == 0 and out == "ok"
    assert seen["timeout"] == 60


@pytest.mark.parametrize("failing_cmd", ["branch", "rev-parse-head", "origin-main", "origin-dev", "rev-list", "status"])
def test_gate0_fails_closed_on_git_subcommand_failure(monkeypatch, tmp_path, capsys, failing_cmd):
    gate0 = _load_harness_module("gate0_test_rc", "gate0_git_reality.py")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "AGENTS.md").write_text("# agents\n", encoding="utf-8")

    def fake_run_git(cmd, cwd):
        if cmd == ["rev-parse", "--git-dir"]:
            return 0, ".git"
        if cmd == ["remote", "get-url", "origin"]:
            return 0, "https://github.com/HNXJ/jaxfne.git"
        if cmd == ["branch", "--show-current"]:
            return (1, "branch error") if failing_cmd == "branch" else (0, "dev")
        if cmd == ["rev-parse", "HEAD"]:
            return (1, "head error") if failing_cmd == "rev-parse-head" else (0, "a" * 40)
        if cmd == ["rev-parse", "origin/main"]:
            return (1, "main error") if failing_cmd == "origin-main" else (0, "b" * 40)
        if cmd == ["rev-parse", "origin/dev"]:
            return (1, "dev error") if failing_cmd == "origin-dev" else (0, "c" * 40)
        if cmd[0] == "rev-list":
            return (128, "unknown revision") if failing_cmd == "rev-list" else (0, "0")
        if cmd == ["status", "--porcelain"]:
            return (128, "status failed") if failing_cmd == "status" else (0, "")
        raise AssertionError(f"unexpected git cmd: {cmd}")

    monkeypatch.setattr(gate0, "run_git", fake_run_git)
    rc = gate0.check_gate0(root=tmp_path, fetch=False)
    out = capsys.readouterr().out
    assert rc == 1, f"Expected failure for {failing_cmd}, got rc={rc}\n{out}"
    assert "CLEAN" not in out
    assert "SYNCHRONIZED" not in out


# ---------------------------------------------------------------------------
# 2. check_harness_integrity.py
# ---------------------------------------------------------------------------


def test_harness_integrity_missing_project_manifest_fails_closed(tmp_path):
    hi = _load_harness_module("hi_test_missing", "check_harness_integrity.py")
    missing = tmp_path / "missing_manifest.json"
    pm, pmiss, pdrift = hi.verify_manifest(missing, tmp_path)
    assert pm or pmiss or pdrift


def test_harness_integrity_missing_project_manifest_main_exits_nonzero(monkeypatch, tmp_path):
    hi = _load_harness_module("hi_test_missing_main", "check_harness_integrity.py")
    missing = tmp_path / "missing_manifest.json"
    monkeypatch.setattr(hi, "GLOBAL_MANIFEST", tmp_path / "absent_global.json")
    monkeypatch.setattr(sys, "argv", ["check_harness_integrity.py", "--project-manifest", str(missing)])
    assert hi.main() != 0


@pytest.mark.parametrize(
    "payload",
    [
        '{"components": {"a": NaN}}',
        '{"components": {"a": Infinity}}',
        '{"components": {"a": -Infinity}}',
        '{"components": {}, "components": {}}',
    ],
)
def test_harness_integrity_rejects_non_strict_json(tmp_path, payload):
    hi = _load_harness_module("hi_test_json", "check_harness_integrity.py")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(payload, encoding="utf-8")
    pm, pmiss, pdrift = hi.verify_manifest(manifest, tmp_path)
    assert pm or pmiss or pdrift


def test_harness_integrity_rejects_traversal_and_symlink_escape(tmp_path):
    hi = _load_harness_module("hi_test_escape", "check_harness_integrity.py")
    base = tmp_path / "base"
    base.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret\n", encoding="utf-8")
    digest = _sha256(outside)

    link = base / "link.txt"
    link.symlink_to(outside)

    manifest = base / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "components": {
                    "abs_entry": {"file": str(outside), "sha256": digest},
                    "trav_entry": {"file": "../secret.txt", "sha256": digest},
                    "link_entry": {"file": "link.txt", "sha256": digest},
                    "nested": {"../secret.txt": digest},
                }
            }
        ),
        encoding="utf-8",
    )
    pm, pmiss, pdrift = hi.verify_manifest(manifest, base)
    assert len(pm) == 4, f"Expected all 4 escape entries rejected, got pm={pm}, pmiss={pmiss}, pdrift={pdrift}"


# ---------------------------------------------------------------------------
# 3. sync_skills.py
# ---------------------------------------------------------------------------


def _setup_skill_root(tmp_path: Path, skill_names: tuple[str, ...] = ("alpha",)):
    root = tmp_path / "root"
    canon = root / "artifacts" / "control" / "skills"
    hashes: dict[str, str] = {}
    for name in skill_names:
        skill = canon / name / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(f"# {name}\n", encoding="utf-8")
        hashes[name] = _sha256(skill)
    manifest = root / "scripts" / "harness" / "HARNESS_MANIFEST.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps({"components": {"canonical_skills": hashes, "mirrors": {}}}),
        encoding="utf-8",
    )
    return root, canon, manifest


def test_sync_skills_missing_manifest_fails_closed(monkeypatch, tmp_path, capsys):
    ss = _load_harness_module("ss_test_missing", "sync_skills.py")
    root, canon, manifest = _setup_skill_root(tmp_path)
    manifest.unlink()
    monkeypatch.setattr(ss, "ROOT", root)
    monkeypatch.setattr(ss, "CANONICAL", canon)
    monkeypatch.setattr(ss, "MANIFEST", manifest)
    assert ss.check() == 1
    assert "sync OK" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('{"components": {"canonical_skills": {}, "x": NaN}}', "invalid JSON constant"),
        ('{"components": {"canonical_skills": {}, "x": Infinity}}', "invalid JSON constant"),
        ('{"components": {"canonical_skills": {}, "x": -Infinity}}', "invalid JSON constant"),
        ('{"components": {}, "components": {}}', "duplicate JSON key"),
    ],
)
def test_sync_skills_rejects_non_strict_manifest_json(monkeypatch, tmp_path, capsys, payload, expected):
    ss = _load_harness_module("ss_test_json", "sync_skills.py")
    root, canon, manifest = _setup_skill_root(tmp_path)
    manifest.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(ss, "ROOT", root)
    monkeypatch.setattr(ss, "CANONICAL", canon)
    monkeypatch.setattr(ss, "MANIFEST", manifest)
    assert ss.check() == 1
    out = capsys.readouterr().out
    assert "invalid manifest" in out and expected in out


def test_sync_skills_flags_stale_manifest_entry(monkeypatch, tmp_path, capsys):
    ss = _load_harness_module("ss_test_stale", "sync_skills.py")
    root, canon, manifest = _setup_skill_root(tmp_path, ("alpha",))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["components"]["canonical_skills"]["removed-skill"] = "0" * 64
    manifest.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(ss, "ROOT", root)
    monkeypatch.setattr(ss, "CANONICAL", canon)
    monkeypatch.setattr(ss, "MANIFEST", manifest)
    assert ss.check() == 1
    assert "removed-skill" in capsys.readouterr().out


def test_sync_skills_is_ignored_passes_timeout(monkeypatch, tmp_path):
    ss = _load_harness_module("ss_test_timeout", "sync_skills.py")
    root, canon, manifest = _setup_skill_root(tmp_path)
    mirror = root / "mirror"
    (mirror / "alpha").mkdir(parents=True)
    (mirror / "alpha" / "SKILL.md").write_text("# alpha\n", encoding="utf-8")
    seen: dict[str, object] = {}

    def fake_check_output(*args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return b""

    monkeypatch.setattr(ss, "ROOT", root)
    monkeypatch.setattr(ss, "CANONICAL", canon)
    monkeypatch.setattr(ss, "MANIFEST", manifest)
    monkeypatch.setattr(ss, "MIRRORS", [mirror])
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert ss.check() == 0
    assert seen["timeout"] == 60


# ---------------------------------------------------------------------------
# 4. check_agent_refs.py
# ---------------------------------------------------------------------------


def test_check_agent_refs_passes_timeout_and_no_duplicate_main(monkeypatch, tmp_path):
    car = _load_harness_module("car_test", "check_agent_refs.py")
    seen: dict[str, object] = {}

    def fake_run(*args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return subprocess.CompletedProcess(args[0], 0, stdout=b"artifacts/AGENTS.md\0", stderr=b"")

    monkeypatch.setattr(car.subprocess, "run", fake_run)
    kept = car.kept_paths(tmp_path)
    assert "artifacts/AGENTS.md" in kept
    assert seen["timeout"] == 60

    src = (REPO / "scripts" / "harness" / "check_agent_refs.py").read_text(encoding="utf-8")
    assert src.count('if __name__ == "__main__":') == 1


# ---------------------------------------------------------------------------
# 5. audit_public_private_boundary.py
# ---------------------------------------------------------------------------


def test_boundary_fails_on_missing_nav_page(monkeypatch, tmp_path):
    boundary = _load_harness_module("boundary_test_nav", "audit_public_private_boundary.py")
    (tmp_path / "docs").mkdir()
    (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: missing.md\n", encoding="utf-8")
    monkeypatch.setattr(boundary, "ROOT", tmp_path)
    violations = boundary.audit_public_docs()
    assert any("missing.md" in v for v in violations), violations


def test_boundary_fails_on_empty_or_incomplete_dist(monkeypatch, tmp_path):
    boundary = _load_harness_module("boundary_test_dist", "audit_public_private_boundary.py")
    dist = tmp_path / "dist"
    dist.mkdir()
    monkeypatch.setattr(boundary, "ROOT", tmp_path)
    assert boundary.audit_distributions(), "Empty dist/ must fail closed"

    # Wheel only (missing sdist)
    whl = dist / "pkg-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("pkg/__init__.py", "")
    assert boundary.audit_distributions(), "Missing sdist must fail closed"

    # Both clean wheel and sdist pass
    sdist = dist / "pkg-0.1.0.tar.gz"
    info_path = tmp_path / "init.py"
    info_path.write_text("", encoding="utf-8")
    with tarfile.open(sdist, "w:gz") as tf:
        tf.add(info_path, arcname="pkg-0.1.0/pkg/__init__.py")
    assert boundary.audit_distributions() == []

    # Sdist only (missing wheel)
    whl.unlink()
    assert boundary.audit_distributions(), "Missing wheel must fail closed"


# ---------------------------------------------------------------------------
# 6. audit_81_docs_pages.py
# ---------------------------------------------------------------------------


def test_audit_81_docs_pages_importable_and_fails_on_empty_nav_and_lists_failures(monkeypatch, tmp_path, capsys):
    # Importing must not execute the audit or call sys.exit.
    audit_mod = _load_harness_module("audit81_test", "audit_81_docs_pages.py")
    assert callable(getattr(audit_mod, "main", None))

    (tmp_path / "docs").mkdir()
    (tmp_path / "mkdocs.yml").write_text("nav: []\n", encoding="utf-8")
    monkeypatch.setattr(audit_mod, "ROOT", tmp_path)
    assert audit_mod.main() == 1
    out = capsys.readouterr().out
    assert "FAIL" in out

    (tmp_path / "mkdocs.yml").write_text(
        "nav:\n  - Missing: gone.md\n  - Todo: todo.md\n  - Broken: broken.md\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "todo.md").write_text("# page\nTODO fix me\n", encoding="utf-8")
    (tmp_path / "docs" / "broken.md").write_text("# page\n{{ unrendered_var }}\n", encoding="utf-8")
    assert audit_mod.main() == 1
    out = capsys.readouterr().out
    assert "gone.md" in out
    assert "todo.md" in out
    assert "broken.md" in out
