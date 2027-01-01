"""Regression guards for atlas, state snapshot, publication protocol, dashboard, and polish helpers."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. scripts/promote_atlas_state.py
# ---------------------------------------------------------------------------


def test_promote_atlas_state_git_head_timeout_and_fail_closed(monkeypatch):
    mod = _load_module("promote_atlas_state_guard", "scripts/promote_atlas_state.py")
    captured: dict = {}

    def fake_check_output(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(mod.subprocess, "check_output", fake_check_output)
    with pytest.raises(RuntimeError):
        mod._git_head(ROOT)
    assert captured["kwargs"].get("timeout") == 60


def test_promote_atlas_state_strict_json_rejects_nan_and_dups(tmp_path):
    mod = _load_module("promote_atlas_state_json", "scripts/promote_atlas_state.py")
    for payload, pattern in (
        ('{"figure_state": "generated", "panels": [], "extra": NaN}', "non-finite|constant"),
        ('{"figure_state": "generated", "panels": [], "extra": Infinity}', "non-finite|constant"),
        ('{"figure_state": "generated", "panels": [], "extra": -Infinity}', "non-finite|constant"),
        ('{"figure_state": "generated", "figure_state": "validated", "panels": []}', "duplicate"),
    ):
        d = tmp_path / "atlas"
        d.mkdir(exist_ok=True)
        (d / "manifest.json").write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            mod.promote(d, "validated", "test strict json")


def test_promote_atlas_state_rejects_unknown_figure_state(tmp_path):
    mod = _load_module("promote_atlas_state_unknown", "scripts/promote_atlas_state.py")
    d = tmp_path / "atlas"
    d.mkdir()
    panels = [{"file": "p.html", "status": "AVAILABLE"}]
    sha = hashlib.sha256(json.dumps(panels, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]
    (d / "manifest.json").write_text(
        json.dumps({"figure_state": "bogus_state", "panels": panels, "sha256": sha}),
        encoding="utf-8",
    )
    with pytest.raises((SystemExit, ValueError), match="unknown figure_state"):
        mod.promote(d, "validated", "should fail closed")


def test_promote_atlas_state_rejects_nan_in_panels_hash(tmp_path):
    mod = _load_module("promote_atlas_state_hash", "scripts/promote_atlas_state.py")
    d = tmp_path / "atlas"
    d.mkdir()
    # Non-JSON-finite float cannot enter via strict loader; test direct helper guard on manifest object
    assert hasattr(mod, "_panels_sha256")
    with pytest.raises(ValueError):
        mod._panels_sha256([{"file": "p.html", "status": "AVAILABLE", "val": float("nan")}])
    with pytest.raises(TypeError):
        mod._panels_sha256([{"file": "p.html", "status": "AVAILABLE", "val": object()}])


def test_promote_atlas_state_rejects_symlink_escape_and_nul(tmp_path):
    mod = _load_module("promote_atlas_state_symlink", "scripts/promote_atlas_state.py")
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "manifest.json"
    secret.write_text('{"figure_state": "generated", "panels": []}', encoding="utf-8")

    atlas = tmp_path / "atlas"
    atlas.mkdir()
    (atlas / "manifest.json").symlink_to(secret)
    with pytest.raises((ValueError, PermissionError)):
        mod.promote(atlas, "validated", "symlink escape")

    with pytest.raises((ValueError, PermissionError)):
        mod.promote(Path("bad\x00dir"), "validated", "nul path")


# ---------------------------------------------------------------------------
# 2. scripts/repo_state_snapshot.py
# ---------------------------------------------------------------------------


def test_repo_state_snapshot_run_git_passes_timeout(monkeypatch):
    import scripts.repo_state_snapshot as rss

    seen: dict = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(rss.subprocess, "run", fake_run)
    assert rss._run_git("rev-parse", "HEAD") == "ok"
    assert seen["kwargs"].get("timeout") == 60


def test_repo_state_snapshot_failed_git_status_fails_closed(monkeypatch):
    import scripts.repo_state_snapshot as rss

    def fake_run_git(*args):
        if args == ("branch", "--show-current"):
            return "dev"
        if args == ("rev-parse", "HEAD"):
            return "a" * 40
        if args[0] == "status":
            return None
        if args[0] == "ls-remote":
            return None
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(rss, "_run_git", fake_run_git)
    monkeypatch.setattr(
        rss,
        "_package_state",
        lambda: ({"version": "0.0.0", "jax_version": "0.0.0", "root_export_count": 0}, []),
    )
    snap = rss.build_snapshot()
    assert snap["git"]["working_tree_clean"] is not True
    assert snap["git"]["working_tree_clean"] is None
    assert any("status" in err for err in snap["errors"])
    assert rss.main(["--check"]) == 1


# ---------------------------------------------------------------------------
# 3. scripts/internal/publication/pec_protocol.py
# ---------------------------------------------------------------------------


def test_pec_protocol_strict_json_loaders(tmp_path, monkeypatch):
    import scripts.internal.publication.pec_protocol as pec

    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"x": NaN}', encoding="utf-8")
    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text('{"x": 1, "x": 2}', encoding="utf-8")

    with pytest.raises(ValueError, match="non-finite|constant"):
        pec.load_pec_spec(bad_nan)
    with pytest.raises(ValueError, match="duplicate"):
        pec.load_pec_spec(bad_dup)
    with pytest.raises(ValueError, match="non-finite|constant"):
        pec.load_publication_evidence_index(bad_nan)
    with pytest.raises(ValueError, match="duplicate"):
        pec.load_publication_evidence_index(bad_dup)

    monkeypatch.setattr(pec, "PEC_CONSOLIDATION_RECEIPT_PATH", bad_nan)
    with pytest.raises(ValueError, match="non-finite|constant"):
        pec.load_pec_consolidation_receipt()
    monkeypatch.setattr(pec, "PEC_CONSOLIDATION_RECEIPT_PATH", bad_dup)
    with pytest.raises(ValueError, match="duplicate"):
        pec.load_pec_consolidation_receipt()


def test_pec_protocol_git_head_timeout(monkeypatch):
    import scripts.internal.publication.pec_protocol as pec

    seen: dict = {}

    def fake_check_output(cmd, **kwargs):
        seen["kwargs"] = kwargs
        return "b" * 40 + "\n"

    monkeypatch.setattr(pec.subprocess, "check_output", fake_check_output)
    assert pec._git_head() == "b" * 40
    assert seen["kwargs"].get("timeout") == 60


def test_pec_protocol_resolve_receipt_path_containment(tmp_path, monkeypatch):
    import scripts.internal.publication.pec_protocol as pec

    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    escape_link = repo / "escape.json"
    escape_link.symlink_to(secret)
    valid = repo / "ok.json"
    valid.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(pec, "_REPO_ROOT", repo)
    assert pec._resolve_receipt_path("ok.json#section") == valid.resolve()
    assert pec._resolve_receipt_path(None) is None

    for bad in ("/etc/hosts", str(secret), "../outside/secret.json", "a/../../outside/secret.json", "ok\x00.json", "escape.json"):
        with pytest.raises(ValueError):
            pec._resolve_receipt_path(bad)


def test_pec_protocol_refuses_overwriting_write_once_receipt(tmp_path, monkeypatch):
    import scripts.internal.publication.pec_protocol as pec

    target = tmp_path / "pec_consolidation_receipt.json"
    monkeypatch.setattr(pec, "PEC_CONSOLIDATION_RECEIPT_PATH", target)
    monkeypatch.setattr(pec, "validate_pec_spec", lambda: None)
    monkeypatch.setattr(pec, "validate_publication_evidence_index", lambda _idx: None)
    monkeypatch.setattr(
        pec,
        "load_publication_evidence_index",
        lambda: {"panels": [{"panel_id": "P1"}], "feature_freeze": "frozen"},
    )

    first = pec.write_pec_consolidation_receipt(artifact_commit_sha="1" * 40)
    assert first["write_once"] is True
    original_bytes = target.read_bytes()

    with pytest.raises(FileExistsError, match="write-once"):
        pec.write_pec_consolidation_receipt(artifact_commit_sha="2" * 40)
    assert target.read_bytes() == original_bytes


# ---------------------------------------------------------------------------
# 4. scripts/internal/publication/cross_figure_audit.py
# ---------------------------------------------------------------------------


def test_cross_figure_audit_strict_json_and_figure_path_containment(tmp_path, monkeypatch):
    import scripts.internal.publication.cross_figure_audit as cfa

    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_png = outside / "secret.png"
    secret_png.write_bytes(b"png")
    bad_nan = repo / "nan.json"
    bad_nan.write_text('{"x": NaN}', encoding="utf-8")
    bad_dup = repo / "dup.json"
    bad_dup.write_text('{"x": 1, "x": 2}', encoding="utf-8")
    link = repo / "escape.png"
    link.symlink_to(secret_png)

    monkeypatch.setattr(cfa, "_REPO", repo)

    with pytest.raises(ValueError, match="non-finite|constant"):
        cfa._load("nan.json")
    with pytest.raises(ValueError, match="duplicate"):
        cfa._load("dup.json")
    with pytest.raises(ValueError, match="non-finite|constant"):
        cfa.load_cross_figure_audit(bad_nan)
    with pytest.raises(ValueError, match="duplicate"):
        cfa.load_cross_figure_audit(bad_dup)

    for bad_path in (str(secret_png), "/etc/hosts", "../outside/secret.png", "bad\x00.png", "escape.png"):
        with pytest.raises(ValueError):
            cfa._figure_png_exists({"figure_path": bad_path})


def test_cross_figure_audit_validate_rejects_truthy_non_bool():
    import scripts.internal.publication.cross_figure_audit as cfa

    audit = {
        "status": "PASSED",
        "checks": {"main_figure_evidence_set_complete": True},
        "frozen_scientific_boundaries": {"some_boundary": "not_verified"},
    }
    with pytest.raises(ValueError, match="frozen boundary failed"):
        cfa.validate_cross_figure_audit(audit)


# ---------------------------------------------------------------------------
# 5. scripts/lane_dashboard/standalone_page.py
# ---------------------------------------------------------------------------


def test_standalone_page_main_guard_escapes_html_and_strict_json(tmp_path):
    mod = _load_module("standalone_page_guard", "scripts/lane_dashboard/standalone_page.py")
    assert callable(mod.main)

    dash, out = tmp_path / "dash", tmp_path / "out"
    dash.mkdir()
    for name in ("lanes", "analyses"):
        (dash / f"{name}.json").write_text(json.dumps({"rows": [{"id": name}]}), encoding="utf-8")

    # Malicious HTML payload in commit and stamp must be escaped.
    xss_commit = '<script>alert("c")</script>'
    xss_stamp = '<img src=x onerror="alert(1)">'
    (dash / "doc_ds.json").write_text(
        json.dumps({"description": f"Rows at commit {xss_commit}.", "updated": {"at": xss_stamp}}),
        encoding="utf-8",
    )
    assert mod.main(["--dash", str(dash), "--out", str(out)]) == 0
    page = (out / "index.html").read_text(encoding="utf-8")
    assert xss_commit not in page
    assert xss_stamp not in page
    assert "&lt;script&gt;alert(&quot;c&quot;)&lt;/script&gt;" in page
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in page

    # Strict JSON rejects NaN and duplicate keys.
    for payload, pattern in (
        ('{"description": "commit a", "updated": {"at": "t"}, "x": NaN}', "non-finite|constant"),
        ('{"description": "commit a", "description": "commit b", "updated": {"at": "t"}}', "duplicate"),
    ):
        (dash / "doc_ds.json").write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            mod.main(["--dash", str(dash), "--out", str(out)])


# ---------------------------------------------------------------------------
# 6. scripts/publication_figures/polish/_polish_common.py
# ---------------------------------------------------------------------------


def test_polish_common_strict_json_and_guarded_path_normalization(tmp_path, monkeypatch):
    mod = _load_module("polish_common_guard", "scripts/publication_figures/polish/_polish_common.py")

    bad_nan = tmp_path / "frozen_nan.json"
    bad_nan.write_text('{"files": {"a.png": NaN}}', encoding="utf-8")
    bad_dup = tmp_path / "frozen_dup.json"
    bad_dup.write_text('{"files": {"a.png": "1", "a.png": "2"}}', encoding="utf-8")
    monkeypatch.setattr(mod, "FROZEN_MANIFEST", bad_nan)
    with pytest.raises(ValueError, match="non-finite|constant"):
        mod.load_frozen_paths()
    monkeypatch.setattr(mod, "FROZEN_MANIFEST", bad_dup)
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_frozen_paths()

    repo = tmp_path / "repo"
    final_dir = repo / "artifacts" / "figures" / "publication" / "final"
    polish_dir = repo / "artifacts" / "publication" / "polish"
    final_dir.mkdir(parents=True)
    polish_dir.mkdir(parents=True)
    frozen_inside = polish_dir / "sealed.json"
    frozen_inside.write_text("{}", encoding="utf-8")
    sub = polish_dir / "sub"
    sub.mkdir()
    frozen_link = polish_dir / "link_to_sealed.json"
    frozen_link.symlink_to(frozen_inside)

    monkeypatch.setattr(mod, "_REPO", repo)
    monkeypatch.setattr(mod, "FINAL_DIR", final_dir)
    monkeypatch.setattr(mod, "POLISH_DIR", polish_dir)
    monkeypatch.setattr(mod, "FROZEN", {"artifacts/publication/polish/sealed.json": "0" * 64})

    for bypass in (
        "artifacts/publication/polish/./sealed.json",
        "artifacts/publication/polish/sub/../sealed.json",
        "artifacts/publication/polish/link_to_sealed.json",
        "artifacts/figures/publication/final/../polish/sealed.json",
        "artifacts/publication/polish/bad\x00.json",
        "/etc/passwd",
    ):
        with pytest.raises(PermissionError):
            mod.guarded_path(bypass)


def test_polish_common_clip_check_does_not_swallow_errors():
    mod = _load_module("polish_common_clip", "scripts/publication_figures/polish/_polish_common.py")

    class BrokenCanvas:
        def draw(self):
            raise RuntimeError("draw failed")

    class BrokenFigure:
        canvas = BrokenCanvas()

        def get_size_inches(self):
            return (4.0, 3.0)

    with pytest.raises(RuntimeError, match="draw failed"):
        mod.clip_check(BrokenFigure())
