"""Tests of scripts guards, merged from 10 files; each part starts with its old file name."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

# --- atlas_protocol_guards ---
# Regression guards for atlas, state snapshot, publication protocol, dashboard, and polish helpers.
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


# --- audits_gen_strict_guards ---
# Regression tests for strict JSON, timeouts, atomic writes, and path guards in audit/generator scripts.


def _load_script(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _exec_script_defs(rel_path: str, names: tuple[str, ...]) -> dict:
    """Execute only top-level imports and named defs from a script with top-level CLI side effects."""
    source = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    wanted = set(names)
    body: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
    mod_ast = ast.Module(body=body, type_ignores=[])
    ns: dict = {}
    exec(compile(mod_ast, rel_path, "exec"), ns)
    return ns


def _script_ast(rel_path: str) -> ast.Module:
    return ast.parse((ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)


def _has_allow_nan_false(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "allow_nan" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    return True
    return False


# ---------------------------------------------------------------------------
# 1. scripts/audit_results_draft.py
# ---------------------------------------------------------------------------
def test_audit_results_draft_load_is_strict(tmp_path):
    ns = _exec_script_defs(
        "scripts/audit_results_draft.py",
        ("_reject_non_finite_constant", "_reject_duplicate_keys", "load"),
    )
    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        ns["load"](bad_nan)

    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text('{"x": 1, "x": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        ns["load"](bad_dup)


def test_audit_results_draft_write_once_and_atomic(tmp_path):
    ns = _exec_script_defs(
        "scripts/audit_results_draft.py",
        (
            "_reject_non_finite_constant",
            "_reject_duplicate_keys",
            "load",
            "_atomic_write_text",
            "write_receipt",
        ),
    )
    assert "write_receipt" in ns, "expected write_receipt helper enforcing write_once and atomic write"
    target = tmp_path / "receipt.json"
    receipt = {"status": "PASS", "write_once": True}
    ns["write_receipt"](target, receipt)
    assert json.loads(target.read_text(encoding="utf-8")) == receipt

    # Refuses overwriting a receipt marked write_once: true
    with pytest.raises(FileExistsError, match="write_once"):
        ns["write_receipt"](target, {"status": "FAIL", "write_once": True})
    assert json.loads(target.read_text(encoding="utf-8")) == receipt

    # Refuses non-finite floats
    nan_target = tmp_path / "nan_receipt.json"
    with pytest.raises(ValueError):
        ns["write_receipt"](nan_target, {"status": "PASS", "x": float("nan")})
    assert not nan_target.exists()

    # Refuses symlink destination
    real = tmp_path / "real.json"
    real.write_text('{"write_once": false}', encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(OSError, match="symlink"):
        ns["write_receipt"](link, {"status": "PASS", "write_once": False})

    # Refuses overwriting corrupt existing receipt (cannot verify write_once)
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        ns["write_receipt"](corrupt, {"status": "PASS", "write_once": True})

    # Allows overwriting existing receipt explicitly marked write_once: false
    writable = tmp_path / "writable.json"
    writable.write_text('{"status": "OLD", "write_once": false}', encoding="utf-8")
    ns["write_receipt"](writable, {"status": "NEW", "write_once": False})
    assert json.loads(writable.read_text(encoding="utf-8")) == {"status": "NEW", "write_once": False}


def test_audit_results_draft_source_uses_strict_utf8_and_allow_nan_false():
    tree = _script_ast("scripts/audit_results_draft.py")
    assert _has_allow_nan_false(tree)


def test_frozen_a1a_loader_allows_only_recorded_sync_oscillation_nan(tmp_path):
    for rel_path in ("scripts/audit_results_draft.py", "scripts/audit_supplement_draft.py"):
        ns = _exec_script_defs(
            rel_path,
            (
                "_reject_duplicate_keys",
                "_accept_nan_only",
                "_find_non_finite_paths",
                "load_frozen_a1a_receipt",
            ),
        )
        ok_file = tmp_path / "ok.json"
        ok_file.write_text(
            '{"cases": [{"case_id": "sync_oscillation", "kind": "negative", '
            '"observed_reason_finding": "synchronous_oscillation_k_near_zero", '
            '"estimator": {"phase_velocity": NaN}}]}',
            encoding="utf-8",
        )
        loaded = ns["load_frozen_a1a_receipt"](ok_file)
        assert len(loaded["cases"]) == 1

        bad_other_nan = tmp_path / "bad_nan.json"
        bad_other_nan.write_text(
            '{"cases": [{"case_id": "positive_1", "kind": "positive", '
            '"estimator": {"phase_velocity": NaN}}]}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unexpected non-finite"):
            ns["load_frozen_a1a_receipt"](bad_other_nan)

        bad_inf = tmp_path / "bad_inf.json"
        bad_inf.write_text('{"cases": [], "x": Infinity}', encoding="utf-8")
        with pytest.raises(ValueError, match="non-finite"):
            ns["load_frozen_a1a_receipt"](bad_inf)

        bad_dup = tmp_path / "bad_dup.json"
        bad_dup.write_text('{"cases": [], "cases": []}', encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate"):
            ns["load_frozen_a1a_receipt"](bad_dup)


# ---------------------------------------------------------------------------
# 2. scripts/audit_supplement_draft.py
# ---------------------------------------------------------------------------
def test_audit_supplement_draft_load_is_strict(tmp_path):
    ns = _exec_script_defs(
        "scripts/audit_supplement_draft.py",
        ("_reject_non_finite_constant", "_reject_duplicate_keys", "load"),
    )
    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"x": Infinity}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        ns["load"](bad_nan)

    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        ns["load"](bad_dup)


def test_audit_supplement_draft_atomic_write(tmp_path):
    ns = _exec_script_defs(
        "scripts/audit_supplement_draft.py",
        ("_atomic_write_text", "write_receipt"),
    )
    assert "write_receipt" in ns, "expected write_receipt atomic helper"
    target = tmp_path / "supp.json"
    with pytest.raises(ValueError):
        ns["write_receipt"](target, {"x": float("nan")})
    assert not target.exists()

    link = tmp_path / "link.json"
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link.symlink_to(real)
    with pytest.raises(OSError, match="symlink"):
        ns["write_receipt"](link, {"ok": True})

    ns["write_receipt"](target, {"ok": True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}


# ---------------------------------------------------------------------------
# 3. scripts/lane_dashboard/jaxfne_dashboard.py
# ---------------------------------------------------------------------------
def test_jaxfne_dashboard_git_timeout_and_strict_json(tmp_path, monkeypatch):
    mod = _load_script("jaxfne_dashboard_guard_t", "scripts/lane_dashboard/jaxfne_dashboard.py")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod._git("rev-parse", "HEAD") == "abc123\n"
    assert seen.get("timeout") == 60
    assert seen.get("encoding") == "utf-8"

    # registry() rejects non-finite and duplicate keys
    (tmp_path / "dashboard" / "data").mkdir(parents=True)
    (tmp_path / "dashboard" / "sources.json").write_text('{"papers": []}', encoding="utf-8")
    rep = tmp_path / "dashboard" / "data" / "replications.json"
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    rep.write_text('{"papers": [{"id": "a", "v": NaN}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        mod.registry()

    rep.write_text('{"papers": [], "papers": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod.registry()

    # stamp() rejects non-finite and duplicate keys
    st = tmp_path / "lanes.json"
    st.write_text('{"commit": "abc", "read_utc": "2026-01-01T00:00:00Z", "v": -Infinity}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        mod.stamp(st)

    st.write_text('{"commit": "a", "commit": "b", "read_utc": "2026-01-01T00:00:00Z"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod.stamp(st)


def test_jaxfne_dashboard_atomic_write_doc_and_symlink_guards(tmp_path, monkeypatch):
    mod = _load_script("jaxfne_dashboard_guard_t2", "scripts/lane_dashboard/jaxfne_dashboard.py")
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "doc_ds.json"
    link.symlink_to(real)
    with pytest.raises(OSError, match="symlink"):
        mod.write_doc(tmp_path, "doc_ds.json", "t", "d", "", "lanes.json", "2026-01-01T00:00:00Z")

    # allow_nan=False enforced in write_doc and source
    with pytest.raises(ValueError):
        mod.write_doc(tmp_path, "bad.json", float("nan"), "d", "", "lanes.json", "2026-01-01T00:00:00Z")
    assert not (tmp_path / "bad.json").exists()

    tree = _script_ast("scripts/lane_dashboard/jaxfne_dashboard.py")
    assert _has_allow_nan_false(tree)


def test_jaxfne_dashboard_thumb_closes_image_and_skips_symlinks(tmp_path, monkeypatch):
    mod = _load_script("jaxfne_dashboard_guard_t3", "scripts/lane_dashboard/jaxfne_dashboard.py")
    PIL = pytest.importorskip("PIL.Image")
    png = tmp_path / "sample.png"
    PIL.new("RGB", (20, 20), (0, 128, 255)).save(png, "PNG")

    closed = {"flag": False}
    orig_open = PIL.open

    class _TrackedImage:
        def __init__(self, im):
            self._im = im

        def __enter__(self):
            return self._im

        def __exit__(self, exc_type, exc, tb):
            closed["flag"] = True
            self._im.close()
            return False

    monkeypatch.setattr(PIL, "open", lambda p: _TrackedImage(orig_open(p)))
    uri = mod.thumb(png, width=10)
    assert uri.startswith("data:image/jpeg;base64,")
    assert closed["flag"] is True, "Image.open(png) must be used as a context manager"

    # Symlinked files inside lanes / artifacts must be skipped
    root = tmp_path / "repo"
    lane = root / "artifacts" / "etudes" / "papers" / "demo"
    lane.mkdir(parents=True)
    outside = tmp_path / "secret.csv"
    outside.write_text("col\n1\n", encoding="utf-8")
    (lane / "real.csv").write_text("col\n2\n", encoding="utf-8")
    (lane / "linked.csv").symlink_to(outside)
    (lane / "linked_receipt.json").symlink_to(outside)
    (root / "dashboard" / "data").mkdir(parents=True)
    (root / "dashboard" / "sources.json").write_text('{"papers": []}', encoding="utf-8")
    (root / "dashboard" / "data" / "replications.json").write_text('{"papers": []}', encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "PAPERS", root / "artifacts" / "etudes" / "papers")
    monkeypatch.setattr(mod, "ARTIFACTS", root / "artifacts")
    monkeypatch.setattr(mod, "_git", lambda *args: "")

    rows = mod.lane_rows()
    assert len(rows) == 1
    assert rows[0]["data_files"] == "real.csv"
    assert rows[0]["n_receipts"] == 0

    arows = mod.analysis_rows()
    assert [r["file"] for r in arows] == ["real.csv"]


# ---------------------------------------------------------------------------
# 4. scripts/publication_figures/polish/run_polish.py
# ---------------------------------------------------------------------------
def test_run_polish_uses_strict_json_for_fig05_spec(tmp_path, monkeypatch):
    pub_dir = ROOT / "scripts" / "publication_figures"
    polish_dir = pub_dir / "polish"
    for d in (pub_dir, polish_dir):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))

    tree = _script_ast("scripts/publication_figures/polish/run_polish.py")
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = []
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                calls.append(node.func.attr)
            elif isinstance(node.func, ast.Name):
                calls.append(node.func.id)
    assert "loads" not in calls, "run_polish.main must not use raw json.loads"
    assert "load_json_strict" in calls, "run_polish.main must use load_json_strict"


# ---------------------------------------------------------------------------
# 5. scripts/generate_replications_page.py
# ---------------------------------------------------------------------------
def test_generate_replications_page_strict_json_and_atomic_write(tmp_path, monkeypatch):
    mod = _load_script("gen_rep_page_guard_t", "scripts/generate_replications_page.py")
    sources = tmp_path / "sources.json"
    derived = tmp_path / "replications.json"
    out = tmp_path / "replications.md"
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "SOURCES", sources)
    monkeypatch.setattr(mod, "DERIVED", derived)
    monkeypatch.setattr(mod, "OUT", out)

    sources.write_text('{"papers": [{"id": "a", "x": NaN}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        mod.main(["--check"])

    sources.write_text('{"papers": [], "papers": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod.main(["--check"])

    sources.write_text('{"papers": []}', encoding="utf-8")
    derived.write_text('{"papers": [{"id": "a", "x": Infinity}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        mod.main(["--check"])

    derived.write_text('{"papers": [], "papers": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod.main(["--check"])

    # Valid sources, symlink target refused on --write
    derived.unlink()
    real = tmp_path / "real.md"
    real.write_text("keep", encoding="utf-8")
    out.symlink_to(real)
    with pytest.raises(OSError, match="symlink"):
        mod.main(["--write"])
    assert real.read_text(encoding="utf-8") == "keep"

    # Atomic write via os.replace
    out.unlink()
    replaced = []
    orig_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((src, dst))
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    assert mod.main(["--write"]) == 0
    assert replaced, "expected atomic os.replace write"
    assert out.is_file()


# ---------------------------------------------------------------------------
# 6. scripts/gen_methods_055.py
# ---------------------------------------------------------------------------
def test_gen_methods_055_rejects_non_strict_json(tmp_path):
    mod = _load_script("gen_methods_055_guard_t", "scripts/gen_methods_055.py")
    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"scenario": "s", "val": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        mod._row(bad_nan)

    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text('{"scenario": "a", "scenario": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod._row(bad_dup)


def test_gen_methods_055_check_is_version_independent_and_detects_drift(tmp_path, monkeypatch):
    mod = _load_script("gen_methods_055_drift_t", "scripts/gen_methods_055.py")

    # Committed table matches current generator output.
    monkeypatch.setattr(sys, "argv", ["gen_methods_055.py", "--check"])
    assert mod.main() == 0

    # Output must not drift when only the runtime jaxfne version changes.
    baseline = mod.render()
    monkeypatch.setattr(mod.jaxfne, "__version__", "9.9.9-test")
    assert mod.render() == baseline

    # Non-vacuous: --check catches real result-file and table-body drift.
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    sample = res_dir / "sample.json"
    sample.write_text(
        json.dumps({"scenario": "AT-01", "level": "RELATIVE_PROXY", "_meta": {"jaxfne_version": "0.5.0", "runner": "r"}}),
        encoding="utf-8",
    )
    out = tmp_path / "methods_055.md"
    monkeypatch.setattr(mod, "RES", res_dir)
    monkeypatch.setattr(mod, "OUT", out)
    out.write_text(mod.render(), encoding="utf-8")
    assert mod.main() == 0

    sample.write_text(
        json.dumps({"scenario": "AT-02", "level": "RELATIVE_PROXY", "_meta": {"jaxfne_version": "0.5.0", "runner": "r"}}),
        encoding="utf-8",
    )
    assert mod.main() == 1

    out.write_text(mod.render() + "extra\n", encoding="utf-8")
    assert mod.main() == 1


# ---------------------------------------------------------------------------
# 7. scripts/mkdocs_atlas_stubs.py
# ---------------------------------------------------------------------------
def test_mkdocs_atlas_stubs_rejects_non_strict_json(tmp_path):
    pytest.importorskip("mkdocs")
    mod = _load_script("mkdocs_atlas_stubs_guard_t", "scripts/mkdocs_atlas_stubs.py")
    static = tmp_path / "_static"
    static.mkdir()
    reg = static / "atlas_registry.json"
    reg.write_text('{"atlases": [], "etudes": [], "bad": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        mod.on_files([], {"docs_dir": str(tmp_path)})

    reg.write_text('{"atlases": [], "atlases": [], "etudes": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod.on_files([], {"docs_dir": str(tmp_path)})


# ---------------------------------------------------------------------------
# 8. scripts/evidence_inventory.py
# ---------------------------------------------------------------------------
def test_evidence_inventory_timeout_and_atomic_write(tmp_path, monkeypatch):
    mod = _load_script("evidence_inventory_guard_t", "scripts/evidence_inventory.py")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(cmd, timeout=60)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod.git_head_sha() is None
    assert seen.get("timeout") == 60
    assert seen.get("encoding") == "utf-8"

    # Atomic write rejects NaN and symlinks
    monkeypatch.setattr(mod, "build_inventory", lambda: {"bad": float("nan")})
    with pytest.raises(ValueError):
        mod.main(["--out-dir", str(tmp_path)])
    assert not (tmp_path / "inventory.json").exists()

    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "inventory.json"
    link.symlink_to(real)
    monkeypatch.setattr(mod, "build_inventory", lambda: {
        "repo_sha": None,
        "generated_at_utc": "2026-01-01T00:00:00Z",
        "inspect_dirs": {},
        "main_figures": [],
        "extended_data": [],
        "summary": {
            "main_figures_present": 0,
            "main_figures_total": 0,
            "extended_data_present": 0,
            "extended_data_total": 0,
        },
    })
    with pytest.raises(OSError, match="symlink"):
        mod.main(["--out-dir", str(tmp_path)])


# ---------------------------------------------------------------------------
# 9. scripts/audit_w7_dense_nxn_sites.py
# ---------------------------------------------------------------------------
def test_audit_w7_atomic_write_and_outside_root_path(tmp_path, monkeypatch, capsys):
    mod = _load_script("audit_w7_guard_t", "scripts/audit_w7_dense_nxn_sites.py")
    good_report = {
        "static_site_count": 1,
        "unexplained_count": 0,
        "w7_verdict": "CLOSED",
        "measurements": [],
    }
    out = tmp_path / "w7.json"
    monkeypatch.setattr(mod, "build_report", lambda: good_report)
    replaced = []
    orig_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((src, dst))
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    assert mod.main(["--json", str(out)]) == 0
    assert replaced, "expected atomic os.replace write"
    printed = json.loads(capsys.readouterr().out)
    assert printed["path"] == str(out)

    # Rejects NaN
    nan_out = tmp_path / "w7_nan.json"
    monkeypatch.setattr(mod, "build_report", lambda: {**good_report, "x": float("nan")})
    with pytest.raises(ValueError):
        mod.main(["--json", str(nan_out)])
    assert not nan_out.exists()

    # Refuses symlink
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    monkeypatch.setattr(mod, "build_report", lambda: good_report)
    with pytest.raises(OSError, match="symlink"):
        mod.main(["--json", str(link)])


# ---------------------------------------------------------------------------
# 10. scripts/perf/w8_benchmark_harness.py
# ---------------------------------------------------------------------------
def test_w8_harness_timeout_narrow_except_atomic_and_outside_root(tmp_path, monkeypatch, capsys):
    mod = _load_script("w8_harness_guard_t", "scripts/perf/w8_benchmark_harness.py")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        raise subprocess.TimeoutExpired(cmd, timeout=60)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod._git_field(["git", "rev-parse", "HEAD"]) == "unknown"
    assert seen.get("timeout") == 60
    assert seen.get("encoding") == "utf-8"

    # Narrow except: unexpected RuntimeError from jaxlib import must propagate
    import builtins

    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "jaxlib":
            raise RuntimeError("boom")
        return real_import(name, *args, **kwargs)

    with patch.dict(sys.modules, {"jaxlib": None}):
        monkeypatch.setattr(builtins, "__import__", failing_import)
        with pytest.raises(RuntimeError, match="boom"):
            mod._provenance()
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Atomic write + outside-ROOT path guard
    good_report = {"cells": [], "w8_verdict": "BASELINE_RECORDED"}
    out = tmp_path / "w8.json"
    monkeypatch.setattr(mod, "build_report", lambda *args: good_report)
    replaced = []
    orig_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((src, dst))
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    assert mod.main(["--json", str(out)]) == 0
    assert replaced, "expected atomic os.replace write"
    printed = json.loads(capsys.readouterr().out)
    assert printed["path"] == str(out)

    # Rejects NaN
    nan_out = tmp_path / "w8_nan.json"
    monkeypatch.setattr(mod, "build_report", lambda *args: {**good_report, "x": float("nan")})
    with pytest.raises(ValueError):
        mod.main(["--json", str(nan_out)])
    assert not nan_out.exists()

    # Refuses symlink
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    monkeypatch.setattr(mod, "build_report", lambda *args: good_report)
    with pytest.raises(OSError, match="symlink"):
        mod.main(["--json", str(link)])


# --- etude_scripts_fixes ---
# Red-first regression tests for reliability fixes in etude and scientific scripts.
import stat

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_module_level_assert(rel: str) -> bool:
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.Assert) for node in tree.body)


def _has_any_assert(rel: str) -> bool:
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.Assert) for node in ast.walk(tree))


# ---------------------------------------------------------------------------
# scripts/_eol.py
# ---------------------------------------------------------------------------
def test_eol_write_bytes_atomic_preserves_bytes_and_mode(tmp_path, monkeypatch):
    from scripts import _eol

    assert hasattr(_eol, "write_bytes"), "scripts._eol.write_bytes helper missing"
    target = tmp_path / "nested" / "payload.bin"
    target.parent.mkdir()
    target.write_bytes(b"old\r\ndata\r\n")
    os.chmod(target, 0o755)

    replaces: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    _eol.write_bytes(target, b"new\r\nline\n")

    assert len(replaces) == 1
    assert replaces[0][1] == target
    assert target.read_bytes() == b"new\r\nline\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert list(target.parent.glob("*.tmp")) == []


def test_eol_write_bytes_refuses_symlinks_and_cleans_up_on_failure(tmp_path, monkeypatch):
    from scripts import _eol

    real = tmp_path / "real.txt"
    real.write_bytes(b"keep")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        _eol.write_bytes(link, b"overwrite")
    assert real.read_bytes() == b"keep"

    dangling = tmp_path / "dangling.txt"
    dangling.symlink_to(tmp_path / "missing.txt")
    with pytest.raises(ValueError, match="symlink"):
        _eol.write_bytes(dangling, b"overwrite")

    target = tmp_path / "fail.txt"
    target.write_bytes(b"original")

    def boom(_src, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        _eol.write_bytes(target, b"updated")
    assert target.read_bytes() == b"original"
    assert list(tmp_path.glob("*.tmp")) == []


def test_eol_write_text_keep_eol_atomic_and_refuses_symlink(tmp_path, monkeypatch):
    from scripts._eol import write_text_keep_eol

    real = tmp_path / "real.txt"
    real.write_bytes(b"a\r\nb\r\n")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        write_text_keep_eol(link, "x\ny\n")
    assert real.read_bytes() == b"a\r\nb\r\n"

    target = tmp_path / "out.txt"
    target.write_bytes(b"old\r\n")
    replaces: list[Path] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append(Path(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    write_text_keep_eol(target, "one\ntwo\n")
    assert replaces == [target]
    assert target.read_bytes() == b"one\r\ntwo\r\n"


# ---------------------------------------------------------------------------
# scripts/build_v037_source_column_3d.py
# ---------------------------------------------------------------------------
def test_v037_readout_panels_uses_field_lfp_proxy_and_handles_none_sources(monkeypatch):
    pytest.importorskip("plotly")
    mod = _load("v037_fix", "scripts/build_v037_source_column_3d.py")

    t = np.arange(10, dtype=np.float32) * 0.1
    spikes = np.zeros((10, 4), dtype=np.float32)
    v_m = np.full((10, 4), 100.0, dtype=np.float32)
    lfp = np.column_stack([np.full(10, float(c), dtype=np.float32) for c in range(4)])

    captured: dict = {}

    def fake_panels(t_ms, source_mean, bin_times, rates, lfp_proxy, *args, **kwargs):
        captured["source_mean"] = source_mean
        captured["lfp_proxy"] = lfp_proxy
        return SimpleNamespace()

    monkeypatch.setattr(mod.jtfne.vis, "column_readout_panels", fake_panels)

    sig = SimpleNamespace(
        spikes=spikes,
        V_m=v_m,
        sources=None,
        time_ms=t,
        field=SimpleNamespace(lfp_proxy=lfp),
    )
    mod.create_readout_panels(sig)
    np.testing.assert_array_equal(captured["source_mean"], np.zeros(10, dtype=np.float32))
    np.testing.assert_array_equal(captured["lfp_proxy"], lfp[:, 2])

    # Fail loudly when signals.field is None or lfp_proxy is missing/empty.
    for bad_field in (None, SimpleNamespace(), SimpleNamespace(lfp_proxy=None), SimpleNamespace(lfp_proxy=np.empty((0, 4)))):
        bad_sig = SimpleNamespace(spikes=spikes, V_m=v_m, sources=None, time_ms=t, field=bad_field)
        with pytest.raises(ValueError, match="lfp_proxy|field"):
            mod.create_readout_panels(bad_sig)


def test_v037_simulate_column_records_fields_and_main_writes_manifest_atomically(tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    mod = _load("v037_fix_io", "scripts/build_v037_source_column_3d.py")

    sim_kwargs: dict = {}
    monkeypatch.setattr(mod.jtfne, "construct", lambda cfg: object())

    def fake_simulate(model, **kwargs):
        sim_kwargs.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(mod.jtfne, "simulate", fake_simulate)
    mod.simulate_column(object())
    assert sim_kwargs.get("record_fields") is True

    fake_fig = SimpleNamespace(write_html=lambda path, include_plotlyjs="cdn": Path(path).write_text("<html></html>", encoding="utf-8"))
    monkeypatch.setattr(mod, "build_column_config", lambda n_per_layer=12: object())
    monkeypatch.setattr(mod, "simulate_column", lambda cfg: (object(), object()))
    monkeypatch.setattr(mod, "extract_neuron_metadata", lambda sig, n_per_layer=12: {"neuron_ids": [0]})
    monkeypatch.setattr(mod, "create_readout_panels", lambda sig: fake_fig)
    fake_manifest = {
        "ok": True,
        "unit": "\u00b5V",
        "n_neurons": 1,
        "mean_population_rate_hz": 0.0,
        "all_outputs_finite": True,
        "duration_ms": 1.0,
    }
    monkeypatch.setattr(mod, "create_manifest", lambda cfg, sig, meta: fake_manifest)

    replaces: list[Path] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append(Path(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    mod.main(output_dir=tmp_path)
    manifest_path = tmp_path / "v037_source_column_manifest.json"
    assert manifest_path in replaces
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == fake_manifest


# ---------------------------------------------------------------------------
# scripts/snt_pipeline.py
# ---------------------------------------------------------------------------
def test_snt_pipeline_has_no_asserts_and_exits_nonzero_on_failure(monkeypatch):
    assert not _has_any_assert("scripts/snt_pipeline.py"), "snt_pipeline.py must not rely on assert"
    mod = _load("snt_pipeline_fix", "scripts/snt_pipeline.py")
    assert hasattr(mod, "main"), "snt_pipeline.py should expose main() -> int"

    monkeypatch.setattr(mod, "snt_1_major_sanity", lambda: {"stable": True, "h_finite": True})
    monkeypatch.setattr(mod, "snt_2_homeostatic_ei", lambda: {"stable": False, "h_finite": True})
    assert mod.main() == 1

    monkeypatch.setattr(mod, "snt_2_homeostatic_ei", lambda: {"stable": True, "h_finite": True})
    assert mod.main() == 0


# ---------------------------------------------------------------------------
# scripts/hdp_v2_rho_sweep.py
# ---------------------------------------------------------------------------
def test_hdp_v2_rho_sweep_propagates_unexpected_errors_and_handles_numerical(tmp_path, monkeypatch):
    assert not _has_module_level_assert("scripts/hdp_v2_rho_sweep.py")
    mod = _load("hdp_sweep_fix", "scripts/hdp_v2_rho_sweep.py")
    monkeypatch.setattr(mod, "RHO_CANDIDATES", [0.1])
    monkeypatch.setattr(
        mod,
        "PRESET_SPECS",
        {"default": {**mod.PRESET_SPECS["default"], "n_seeds": 1}},
    )

    def raise_bug(pk, rho, seed, overrides):
        raise KeyError("unexpected bug")

    monkeypatch.setattr(mod, "_run_one", raise_bug)
    with pytest.raises(KeyError, match="unexpected bug"):
        mod.sweep_preset("default", {}, tmp_path / "out.csv")

    def raise_numeric(pk, rho, seed, overrides):
        raise FloatingPointError("overflow")

    monkeypatch.setattr(mod, "_run_one", raise_numeric)
    rows = mod.sweep_preset("default", {}, tmp_path / "num.csv")
    assert len(rows) == 1
    assert np.isnan(rows[0]["H_mean"])
    assert rows[0]["passes"] == 0


# ---------------------------------------------------------------------------
# scripts/ed10_release_archive_receipt.py
# ---------------------------------------------------------------------------
def test_ed10_git_timeout_and_fail_closed(monkeypatch):
    assert not _has_module_level_assert("scripts/ed10_release_archive_receipt.py")
    mod = _load("ed10_fix", "scripts/ed10_release_archive_receipt.py")

    timeouts: list = []

    def fake_ok(cmd, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        return SimpleNamespace(stdout="abc123\n")

    monkeypatch.setattr(mod.subprocess, "run", fake_ok)
    assert mod._git(["rev-parse", "HEAD"]) == "abc123"
    assert timeouts == [60]

    for exc in (
        subprocess.CalledProcessError(1, ["git"]),
        FileNotFoundError("git"),
        subprocess.TimeoutExpired(["git"], 60),
    ):
        def fake_fail(cmd, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(mod.subprocess, "run", fake_fail)
        with pytest.raises(RuntimeError, match="git"):
            mod._git(["rev-parse", "HEAD"])
        with pytest.raises(RuntimeError, match="git"):
            mod._provenance()


# ---------------------------------------------------------------------------
# git subprocess timeouts + repo guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rel", "fn_name"),
    [
        ("scripts/run_heterogeneous_emitters_etude.py", "_git_head"),
        ("scripts/run_multiscale_observation_etude.py", "_git_head"),
        ("scripts/write_mcc3_seedfix_digest.py", "git_head"),
    ],
)
def test_etude_git_head_has_timeout_and_no_module_assert(rel, fn_name, monkeypatch):
    assert not _has_module_level_assert(rel)
    mod = _load(f"mod_{Path(rel).stem}", rel)
    calls: list[dict] = []

    def fake_check_output(cmd, **kwargs):
        calls.append(kwargs)
        return "deadbeef\n"

    monkeypatch.setattr(mod.subprocess, "check_output", fake_check_output)
    assert getattr(mod, fn_name)() == "deadbeef"
    assert calls[0].get("timeout") == 60
    assert calls[0].get("encoding") == "utf-8"


# ---------------------------------------------------------------------------
# Strict JSON loaders + atomic workflow manifest write
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rel",
    [
        "scripts/write_mcc3_seedfix_digest.py",
        "scripts/cortical_column_localized_workflow.py",
        "scripts/run_experiment_a.py",
        "scripts/rerun_etude_figures.py",
    ],
)
def test_strict_json_loaders_reject_nan_inf_and_duplicate_keys(rel, tmp_path):
    assert not _has_module_level_assert(rel)
    mod = _load(f"strict_json_{Path(rel).stem}", rel)
    assert hasattr(mod, "_load_json_strict"), f"{rel} missing _load_json_strict"

    for bad in (
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"a": 1, "a": 2}',
    ):
        p = tmp_path / "bad.json"
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            mod._load_json_strict(p)

    good = tmp_path / "good.json"
    good.write_text('{"note": "caf\u00e9"}', encoding="utf-8")
    assert mod._load_json_strict(good) == {"note": "caf\u00e9"}


def test_cortical_column_workflow_no_assert_and_atomic_save(tmp_path, monkeypatch):
    assert not _has_any_assert("scripts/cortical_column_localized_workflow.py")
    mod = _load("cc_workflow_fix", "scripts/cortical_column_localized_workflow.py")

    import jax.numpy as jnp

    emitter = SimpleNamespace(
        a=jnp.zeros(2),
        b=jnp.zeros(2),
        c=jnp.zeros(2),
        d=jnp.zeros(2),
        drive=jnp.zeros(2),
        sign=jnp.ones(2),
        W=jnp.zeros((2, 2)),
        v0=jnp.zeros(2),
        u0=jnp.zeros(2),
        source_scale=jnp.ones(2),
        labels=("E", "PV"),
        layer_labels=("L2/3", "L4"),
        source_calibration_status="proxy",
    )
    edges = SimpleNamespace(
        pre=jnp.zeros(1, dtype=jnp.int32),
        post=jnp.ones(1, dtype=jnp.int32),
        weight=jnp.ones(1),
        receptor_index=jnp.zeros(1, dtype=jnp.int32),
        tau_ms=jnp.ones(1),
        source_calibration_status="proxy",
    )
    model = SimpleNamespace(
        params={"emitter": emitter, "edge_list": edges, "positions": jnp.zeros((2, 3))},
        static={},
        cfg=SimpleNamespace(metadata={"unit": "\u00b5V"}),
    )

    replaces: list[Path] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append(Path(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    ckpt = tmp_path / "col"
    mod.save_column(model, str(ckpt))
    assert ckpt.with_suffix(".json") in replaces
    assert json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))["cfg_metadata"] == {"unit": "\u00b5V"}

    ckpt.with_suffix(".json").write_text('{"schema": "column_checkpoint_v1", "schema": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_column(str(ckpt), SimpleNamespace(metadata={}))


# --- examples_smoke_coverage ---
# Smoke coverage for example scripts, including fresh-cwd and public-API checks.
import py_compile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
EXAMPLE_FILES = sorted(EXAMPLES_DIR.glob("*.py"))
UNREFERENCED_SYMBOLS: dict[str, tuple[str, ...]] = {
    "09_lif_timestep_drive_diagnostic.py": ("zoh_lif_drive_mV", "main"),
    "hstate_public_api_extensions.py": (
        "demo_custom_channel_and_population",
        "demo_hstate_pkpd_and_macro_bridge",
    ),
    "propofol_multiscale_flagship.py": (
        "schnider1998_pk_params",
        "build_thalamocortical_channels",
        "run_propofol_condition",
        "run_continuous_induction",
        "qualify_propofol_multiscale",
        "main",
    ),
    "propofol_three_cell_motif_tutorial.py": ("run_three_cell_motif",),
}
FAST_UNREFERENCED_EXAMPLES: list[tuple[str, tuple[str, ...]]] = [
    (
        "09_lif_timestep_drive_diagnostic.py",
        ("Unscaled per-step rates", "ZOH-scaled rates", "realized dtype=float64"),
    ),
    (
        "hstate_public_api_extensions.py",
        ("Channel & Population:", "H-State PK/PD & Macro Bridge:"),
    ),
    (
        "propofol_three_cell_motif_tutorial.py",
        ("Baseline 3-cell motif:", "Dosed 3-cell motif:"),
    ),
]


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    return env


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"Could not load spec for {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def test_examples_directory_nonempty() -> None:
    assert len(EXAMPLE_FILES) >= 27


@pytest.mark.parametrize("example_path", EXAMPLE_FILES, ids=lambda p: p.name)
def test_example_parses_cleanly(example_path: Path) -> None:
    source = example_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(example_path))
    assert isinstance(tree, ast.Module)


def test_jaxley_bridge_smoke_runs_from_empty_cwd(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "03_jaxley_bridge_smoke.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    manifest_path = tmp_path / "outputs" / "jaxley_bridge_smoke_manifest.json"
    assert manifest_path.is_file(), f"Missing manifest at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == "1.0"
    assert manifest["mock_bridge"] is True
    assert manifest["source_mode"] == "transmembrane_current"
    assert manifest["compartment_axis"] == "last"
    assert manifest["extracted_sources_shape"] == [1000, 15]

    if importlib.util.find_spec("jaxley") is not None:
        assert "Successfully imported real Jaxley" in proc.stdout


@pytest.mark.parametrize(
    ("filename", "expected_symbols"),
    sorted(UNREFERENCED_SYMBOLS.items()),
    ids=[k for k, _ in sorted(UNREFERENCED_SYMBOLS.items())],
)
def test_unreferenced_example_compiles_and_exports_symbols(
    filename: str, expected_symbols: tuple[str, ...], tmp_path: Path
) -> None:
    path = EXAMPLES_DIR / filename
    assert path.is_file(), f"Missing example file: {path}"
    cfile = tmp_path / f"{path.stem}.pyc"
    compiled = py_compile.compile(str(path), cfile=str(cfile), doraise=True)
    assert compiled == str(cfile) and cfile.is_file()

    mod_name = f"_example_smoke_{path.stem}"
    previous = sys.modules.pop(mod_name, None)
    try:
        mod = _load_module_from_path(mod_name, path)
        for sym in expected_symbols:
            assert hasattr(mod, sym), f"{filename} missing expected symbol {sym!r}"
            assert callable(getattr(mod, sym)), f"{filename}.{sym} is not callable"
    finally:
        sys.modules.pop(mod_name, None)
        if previous is not None:
            sys.modules[mod_name] = previous


def test_propofol_flagship_lightweight_builders() -> None:
    """Verify flagship pure constructors without invoking main() (which writes paper artifacts)."""
    path = EXAMPLES_DIR / "propofol_multiscale_flagship.py"
    mod_name = "_example_smoke_propofol_flagship_builders"
    previous = sys.modules.pop(mod_name, None)
    try:
        mod = _load_module_from_path(mod_name, path)
        pk = mod.schnider1998_pk_params()
        rate_mat = np.asarray(pk.rate_matrix_per_s, dtype=np.float64)
        volumes = np.asarray(pk.volumes_L, dtype=np.float64)
        assert rate_mat.shape == (3, 3)
        assert np.all(np.isfinite(rate_mat))
        assert float(pk.k_e0_per_s) > 0.0
        assert volumes.shape == (3,) and np.all(volumes > 0.0)

        channels = mod.build_thalamocortical_channels()
        assert tuple(ch.name for ch in channels) == ("na", "k", "ca_t", "hcn")
    finally:
        sys.modules.pop(mod_name, None)
        if previous is not None:
            sys.modules[mod_name] = previous


@pytest.mark.parametrize(
    ("filename", "expected_markers"),
    FAST_UNREFERENCED_EXAMPLES,
    ids=[name for name, _ in FAST_UNREFERENCED_EXAMPLES],
)
def test_fast_unreferenced_example_executes(
    filename: str, expected_markers: tuple[str, ...], tmp_path: Path
) -> None:
    script = EXAMPLES_DIR / filename
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    for marker in expected_markers:
        assert marker in proc.stdout, f"Missing marker {marker!r} in stdout:\n{proc.stdout}"


# --- experiment_a_guards ---
# Regression guards for jaxfne.experiment_a.
import copy
import math
from dataclasses import replace

from jaxfne.experiment_a import canonical, observe, receipt
from jaxfne.experiment_a.canonical import CanonicalDataset, array_sha256, freeze_canonical_dataset
from jaxfne.experiment_a.metrics import r90_1d
from jaxfne.experiment_a.protocol import load_protocol_spec


def _tiny_dataset(n_steps: int = 10, n_neurons: int = 4, *, column_height_mm: float | None = 1.0) -> CanonicalDataset:
    Q = np.zeros((n_steps, n_neurons), dtype=np.float32)
    V = np.zeros((n_steps, n_neurons), dtype=np.float32)
    spikes = np.zeros((n_steps, n_neurons), dtype=np.float32)
    H = np.ones((n_steps, n_neurons), dtype=np.float32)
    positions = np.column_stack(
        [
            np.zeros(n_neurons, dtype=np.float32),
            np.zeros(n_neurons, dtype=np.float32),
            np.linspace(0.1, 0.9, n_neurons, dtype=np.float32),
        ]
    )
    time_ms = np.arange(n_steps, dtype=np.float32) * np.float32(0.5)
    return CanonicalDataset(
        seed=0,
        time_ms=time_ms,
        X_V_m=V,
        X_spikes=spikes,
        H=H,
        Q=Q,
        positions=positions,
        H_semantic="identity",
        cause_hashes={"Q": array_sha256(Q)},
        metadata={},
        package_head="test_guards",
        column_height_mm=column_height_mm,
    )


def test_run_observation_suite_rejects_short_duration_burn_in():
    ds = freeze_canonical_dataset(duration_ms=120.0, package_head="test_short_burn")
    with pytest.raises(ValueError, match="burn"):
        receipt.run_observation_suite(ds)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True, False, np.bool_(True)])
def test_run_observation_suite_rejects_invalid_dt_ms(bad_dt):
    spec = copy.deepcopy(load_protocol_spec())
    spec["neural_system"]["dt_ms"] = bad_dt
    ds = _tiny_dataset(n_steps=500)
    with pytest.raises(ValueError, match="dt_ms must be finite and > 0"):
        receipt.run_observation_suite(ds, spec=spec)


@pytest.mark.parametrize("bad_height", [0.0, -1.5, float("nan"), float("inf")])
def test_run_observation_suite_rejects_invalid_column_height(bad_height):
    ds = _tiny_dataset(n_steps=500, column_height_mm=bad_height)
    with pytest.raises(ValueError, match="column_height_mm"):
        receipt.run_observation_suite(ds)


def test_run_observation_suite_rejects_invalid_positions_shape():
    ds = _tiny_dataset(n_steps=500)
    bad_ds = replace(ds, positions=np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="positions"):
        receipt.run_observation_suite(bad_ds)


def test_run_observation_suite_passes_fs_from_dt_ms(monkeypatch):
    spec = copy.deepcopy(load_protocol_spec())
    spec["neural_system"]["dt_ms"] = 1.0
    ds = _tiny_dataset(n_steps=250)
    seen_fs: list[float] = []

    orig_psd_of = receipt.psd_of

    def _spy_psd_of(y, freqs, fs=receipt.FS):
        seen_fs.append(float(fs))
        return orig_psd_of(y, freqs, fs=fs)

    monkeypatch.setattr(receipt, "psd_of", _spy_psd_of)
    receipt.run_observation_suite(ds, spec=spec)
    assert seen_fs
    assert all(math.isclose(f, 1000.0) for f in seen_fs)


def test_write_b3_bundle_loads_spec_from_selected_spec_path(tmp_path, monkeypatch):
    spec_file = tmp_path / "b0_protocol_spec.json"
    spec_file.write_text("{}\n", encoding="utf-8")
    seen_paths: list = []

    def _fake_load(path=None):
        seen_paths.append(path)
        raise RuntimeError("stop_after_load")

    monkeypatch.setattr(receipt, "load_protocol_spec", _fake_load)
    with pytest.raises(RuntimeError, match="stop_after_load"):
        receipt.write_b3_bundle(bundle_root=tmp_path)
    assert seen_paths == [spec_file]


def test_r90_1d_returns_nan_when_weights_contain_nan():
    weights = np.array([1.0, float("nan"), 2.0], dtype=np.float64)
    z = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    assert math.isnan(r90_1d(weights, z, 0.5))


def test_compare_value_distinguishes_bool_from_int():
    eq, _, diff = receipt._compare_value(True, 1, ".flag")
    assert not eq
    assert ".flag" in diff
    eq2, _, _ = receipt._compare_value(False, 0, ".flag")
    assert not eq2
    eq3, _, _ = receipt._compare_value(True, True, ".flag")
    assert eq3


@pytest.mark.parametrize(
    "old, new, expected_eq, expected_rel",
    [
        (1.0, float("inf"), False, float("inf")),
        (float("-inf"), float("inf"), False, float("inf")),
        (float("inf"), 1.0, False, float("inf")),
        (float("inf"), float("inf"), True, 0.0),
        (float("-inf"), float("-inf"), True, 0.0),
        (float("nan"), 1.0, False, float("inf")),
        (1.0, float("nan"), False, float("inf")),
        (float("nan"), float("nan"), False, float("inf")),
    ],
)
def test_compare_value_nonfinite_floats(old, new, expected_eq, expected_rel):
    eq, rel, diff = receipt._compare_value(old, new, ".metric")
    assert eq is expected_eq
    if math.isinf(expected_rel):
        assert math.isinf(rel)
    else:
        assert rel == expected_rel
    if expected_eq:
        assert diff == ""
    else:
        assert ".metric" in diff


def test_compare_value_nested_nonfinite_does_not_produce_nan_rel():
    eq_d, rel_d, diff_d = receipt._compare_value(
        {"a": float("nan"), "b": 1.0},
        {"a": 1.0, "b": 1.0},
    )
    assert not eq_d
    assert math.isinf(rel_d)
    assert ".a" in diff_d

    eq_l, rel_l, diff_l = receipt._compare_value([1.0, float("inf")], [1.0, float("-inf")])
    assert not eq_l
    assert math.isinf(rel_l)
    assert "[1]" in diff_l


def test_write_b3_bundle_outside_repo_root_uses_bundle_paths(tmp_path, monkeypatch):
    ds = _tiny_dataset(n_steps=4, n_neurons=2)
    zeros = np.zeros((2, 1), dtype=np.float32)
    fake_suite = {
        "r90": {"Q": 0.5},
        "distinct": {"lfp_vs_csd": 0.1},
        "b2_invariants": {"q_hash_invariant": True},
        "spectral_centroid_hz": {"Q": 10.0},
        "negative_control_max_abs": 0.0,
        "compilation_identity_max_abs": 0.0,
        "levels": {"A": True, "B": True, "C": True},
        "operator_status": {"lfp_ref": "relative_proxy"},
        "provenance": {"seed": 0},
        "observation_arrays": {
            "freqs": zeros,
            "psd_q": zeros,
            "psd_lfp": zeros,
            "psd_csd": zeros,
            "Y_eeg_sup": zeros,
            "Y_eeg_deep": zeros,
            "Y_meg": zeros,
            "Y_shallow": zeros,
            "Y_deep": zeros,
        },
    }
    monkeypatch.setattr(receipt, "freeze_canonical_dataset", lambda spec=None, package_head=None: ds)
    monkeypatch.setattr(receipt, "run_observation_suite", lambda dataset, spec=None: fake_suite)

    out = receipt.write_b3_bundle(bundle_root=tmp_path)
    assert out["receipt"]["manifest"] == str(tmp_path / "manifest.json")
    assert out["receipt"]["metrics"] == str(tmp_path / "metrics.json")


def test_load_frozen_canonical_dataset_reads_receipt_with_utf8(tmp_path, monkeypatch):
    ds = _tiny_dataset(n_steps=4, n_neurons=2)
    npz_path = tmp_path / "canonical_source.npz"
    receipt_path = tmp_path / "b1_canonical_receipt.json"
    canonical.write_canonical_npz(ds, npz_path)
    receipt_path.write_text('{"cause_hashes": {}}\n', encoding="utf-8")

    seen_encodings: list[str | None] = []
    orig_read_text = Path.read_text

    def _spy_read_text(self, encoding=None, errors=None):
        if self == receipt_path:
            seen_encodings.append(encoding)
        return orig_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", _spy_read_text)
    canonical.load_frozen_canonical_dataset(npz_path=npz_path, receipt_path=receipt_path, verify_hashes=True)
    assert seen_encodings == ["utf-8"]


def test_apply_independent_probe_raises_if_q_mutated(monkeypatch):
    ds = _tiny_dataset(n_steps=10, n_neurons=4)
    fake_field = SimpleNamespace(
        phi_e_proxy=np.zeros((10, 4), dtype=np.float32),
        contact_depths=np.linspace(0.0, 1.0, 4, dtype=np.float32),
    )

    def _mutating_probe(phi_e, **kwargs):
        ds.Q[0, 0] = 1.0
        return SimpleNamespace(data=np.zeros((10, 1), dtype=np.float32), report={})

    monkeypatch.setattr(observe, "lfp_proxy_probe", _mutating_probe)
    with pytest.raises(RuntimeError, match="Q mutated"):
        observe.apply_independent_probe(ds, fake_field, "lfp_contact_shallow")


# --- harness_scripts_guards ---
# Regression tests for fail-closed guards in scripts/harness/.
import tarfile
import zipfile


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


# --- sanity_and_public_surface_fixes ---
# Regression tests for sanity_delta, sanity_runtime, and public_surface fixes.
import dataclasses

import jax.numpy as jnp

import jaxfne as jtfne
from jaxfne import sanity_runtime
from jaxfne.public_surface import (
    capability_catalog_diagnostics,
    read_bundled_skill,
    validate_hdp_params_semantics,
)


class TestSanityDeltaFixes:
    """Regression coverage for jaxfne.sanity_delta."""

    def test_resume_unknown_segment_raises_value_error(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="full", duration_ms=100.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        with pytest.raises(ValueError, match="Unknown segment"):
            episode.resume(from_segment="does_not_exist")

    def test_resume_prefix_initializes_from_backup_not_last_step(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="full", duration_ms=600.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        # Ensure the final step differs from backup state so using index -1 is detectable.
        assert not jnp.allclose(episode.vm[-1], backup.vm)
        resumed = episode.resume(from_segment="prefix")

        assert jnp.allclose(resumed.vm, episode.vm, atol=1e-6)
        assert int(jnp.sum(jnp.abs(resumed.spikes - episode.spikes))) == 0
        assert jnp.array_equal(resumed.backup.vm, backup.vm)
        assert jnp.array_equal(resumed.backup.recovery, backup.recovery)

    def test_validate_checks_all_arrays_not_just_first_16_elements(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="scaffold", duration_ms=10.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        base = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        # Corrupt element beyond index 16 in vm.
        bad_vm = base.vm.at[-1, -1].set(jnp.nan)
        ep_vm = dataclasses.replace(base, vm=bad_vm)
        res_vm = ep_vm.validate(checks=("finite_outputs", "strict_json"))
        assert res_vm["finite_outputs"] is False
        assert res_vm["strict_json"] is False

        # Corrupt recovery_arr, synapse_arr, source_terms, final_weights individually.
        bad_rec = base.recovery_arr.at[-1, 0].set(jnp.inf)
        assert dataclasses.replace(base, recovery_arr=bad_rec).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

        bad_syn = base.synapse_arr.at[-1, 0].set(jnp.nan)
        assert dataclasses.replace(base, synapse_arr=bad_syn).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

        bad_terms = dict(base.source_terms)
        bad_terms["lfp_proxy"] = bad_terms["lfp_proxy"].at[-1, 0].set(jnp.nan)
        assert dataclasses.replace(base, source_terms=bad_terms).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

        bad_w = np.zeros((model.n_neurons, model.n_neurons), dtype=np.float32)
        bad_w[0, 0] = np.nan
        assert dataclasses.replace(base, final_weights=bad_w).validate(
            checks=("finite_outputs",)
        )["finite_outputs"] is False

    def test_behavior_gate_slices_requested_area_and_rejects_non_positive_window(self):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball()
        paradigm = cfg.make_paradigm()

        # Activity only in V1a (cols 0..99) at 10 Hz (0.001 spikes per 0.1 ms step).
        spikes = jnp.zeros((1000, 500)).at[:, 0:100].set(0.001)

        pfc_gate = paradigm.make_fixation_gate(area="PFC", window_ms=100.0)
        pfc_pass, pfc_report = pfc_gate.evaluate(spikes, dt_ms=0.1)
        assert pfc_pass is False
        assert pfc_report["observed_rate_hz"] == pytest.approx(0.0, abs=1e-6)

        v1a_gate = paradigm.make_fixation_gate(area="V1a", window_ms=100.0)
        v1a_pass, v1a_report = v1a_gate.evaluate(spikes, dt_ms=0.1)
        assert v1a_pass is True
        assert v1a_report["observed_rate_hz"] == pytest.approx(10.0, abs=1e-5)

        bad_window = paradigm.make_fixation_gate(window_ms=0.0)
        with pytest.raises(ValueError, match="window"):
            bad_window.evaluate(spikes, dt_ms=0.1)

        neg_window = paradigm.make_fixation_gate(window_ms=-5.0)
        with pytest.raises(ValueError, match="window"):
            neg_window.evaluate(spikes, dt_ms=0.1)

        bad_area = paradigm.make_fixation_gate(area="NO_SUCH_AREA", window_ms=100.0)
        with pytest.raises(ValueError, match="area"):
            bad_area.evaluate(spikes, dt_ms=0.1)

    def test_export_honors_strict_json_flag(self, tmp_path):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="scaffold", duration_ms=10.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        ep = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)

        bad_sched = dict(ep.task_schedule)
        bad_sched["nan_probe"] = float("nan")
        ep_nan = dataclasses.replace(ep, task_schedule=bad_sched)

        with pytest.raises(ValueError):
            ep_nan.export(artifact_dir=tmp_path / "strict", strict_json=True)

        ep_nan.export(artifact_dir=tmp_path / "relaxed", strict_json=False)
        raw = (tmp_path / "relaxed" / "task_schedule.json").read_text(encoding="utf-8")
        assert "NaN" in raw
        parsed = json.loads(raw)
        assert math.isnan(parsed["nan_probe"])

    def test_config_post_init_raises_value_error_and_validates_scalars(self):
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(areas=("V1a", "V4"))
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(duration_ms=0.0)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(duration_ms=float("nan"))
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(duration_ms=True)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(dt_ms=-0.1)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(dt_ms=True)
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
                cell_counts={"E": 110, "PV": -10}
            )
        with pytest.raises(ValueError):
            jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
                cell_counts={"E": 70, "PV": 30, "SST": True}
            )

        # Direct construction must also clamp field_solver_status to "linear_solver".
        cfg = jtfne.SanityDeltaConfig(
            seed=0,
            duration_ms=10.0,
            dt_ms=0.1,
            neurons_per_area=100,
            areas=("V1a", "V1b", "V4", "MT", "PFC"),
            hierarchy=(("V1a", "V4"), ("V1b", "V4"), ("V4", "MT"), ("MT", "PFC")),
            cell_counts={"E": 70, "PV": 12, "SST": 10, "VIP": 8},
            stimulus_frequency_hz=100.0,
            stimulus_map={
                "A": {"orientation_deg": 45.0, "V1a": 0.75, "V1b": 0.25},
                "B": {"orientation_deg": 135.0, "V1a": 0.25, "V1b": 0.75},
            },
            field_solver_status="pde_solver",
        )
        assert cfg.field_solver_status == "linear_solver"

    def test_t_ms_length_matches_n_steps(self):
        # 0.3 / 0.1 rounding can make arange(0, 0.3, 0.1) have length 4 instead of 3.
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="scaffold", duration_ms=0.3, dt_ms=0.1
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        ep = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)
        assert ep.t_ms.shape == (model.n_steps,)

    def test_validation_raises_value_error_under_optimize(self, tmp_path):
        # All four input-validation guards must raise ValueError even under `python -O`.
        repo_root = Path(__file__).resolve().parent.parent
        driver = tmp_path / "check_sanity_delta_opt.py"
        driver.write_text(
            "\n".join([
                "import sys",
                "from types import SimpleNamespace",
                f"sys.path.insert(0, {str(repo_root)!r})",
                "import jaxfne as jtfne",
                "from jaxfne.sanity_delta import HierarchicalOddballParadigm",
                "",
                "assert not __debug__, 'must run under python -O'",
                "cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(",
                "    runtime_mode='scaffold', duration_ms=10.0",
                ")",
                "failures = []",
                "",
                "# 1. Invalid sequence in HierarchicalOddballParadigm.__post_init__",
                "try:",
                "    HierarchicalOddballParadigm(",
                "        config=cfg, name='bad_seq', sequence=('A', 'B', 'A', 'B'),",
                "        prefix_ms=0.0, fixation_required_ms=0.0, presentation_ms=1.0,",
                "        delay_ms=1.0, review_ms=1.0,",
                "    )",
                "    failures.append('sequence_no_raise')",
                "except ValueError as exc:",
                "    if 'Expected AAAB' not in str(exc):",
                "        failures.append(f'sequence_msg:{exc}')",
                "",
                "# 2. Sequence symbol missing from stimulus_map",
                "try:",
                "    HierarchicalOddballParadigm(",
                "        config=SimpleNamespace(stimulus_map={'A': {}}), name='bad_map',",
                "        sequence=('A', 'A', 'A', 'B'), prefix_ms=0.0,",
                "        fixation_required_ms=0.0, presentation_ms=1.0,",
                "        delay_ms=1.0, review_ms=1.0,",
                "    )",
                "    failures.append('stimulus_map_no_raise')",
                "except ValueError as exc:",
                "    if 'B' not in str(exc):",
                "        failures.append(f'stimulus_map_msg:{exc}')",
                "",
                "paradigm = cfg.make_paradigm()",
                "model = cfg.construct()",
                "backup = model.initialize_backup(paradigm)",
                "episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)",
                "",
                "# 3. Invalid readout in TaskEpisode.probe",
                "try:",
                "    episode.probe(readouts=('raw_voltage',))",
                "    failures.append('probe_no_raise')",
                "except ValueError as exc:",
                "    if 'Invalid readout' not in str(exc):",
                "        failures.append(f'probe_msg:{exc}')",
                "",
                "# 4. Invalid visualization kind in TaskEpisode.visualize",
                "try:",
                "    episode.visualize(kind='unknown_kind')",
                "    failures.append('visualize_no_raise')",
                "except ValueError as exc:",
                "    if 'unknown_kind' not in str(exc):",
                "        failures.append(f'visualize_msg:{exc}')",
                "",
                "if failures:",
                "    print('FAILURES:', ', '.join(failures), file=sys.stderr)",
                "    raise SystemExit(1)",
                "print('OK')",
            ]) + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-O", str(driver)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, (
            f"python -O validation check failed (rc={proc.returncode}): "
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
        )
        assert proc.stdout.strip() == "OK"


class TestSanityRuntimeFixes:
    """Regression coverage for jaxfne.sanity_runtime."""

    @staticmethod
    def _mock_episode(
        vm,
        spikes,
        weights=None,
        task_state=None,
        reward_state=None,
    ):
        src = vm
        terms = {
            "source": src,
            "lfp_proxy": jnp.zeros((vm.shape[0], 2)),
            "csd_proxy": jnp.zeros((vm.shape[0], 2)),
            "eeg_proxy": jnp.zeros((vm.shape[0], 2)),
            "meg_proxy": jnp.zeros((vm.shape[0], 2)),
        }
        return SimpleNamespace(
            runtime_mode="full",
            vm=vm,
            spikes=spikes,
            source_terms=terms,
            final_weights=weights,
            backup=SimpleNamespace(
                task_state=task_state if task_state is not None else {"segment": "d4"},
                reward_state=reward_state if reward_state is not None else {"eligible": True},
            ),
        )

    def test_compare_backup_resume_fails_on_all_defect_classes(self):
        vm = jnp.zeros((4, 3))
        spk = jnp.zeros((4, 3))
        w = np.zeros((3, 3), dtype=np.float32)

        ep_ok = self._mock_episode(vm, spk, weights=w)
        rep_exact = sanity_runtime._compare_backup_resume(ep_ok, ep_ok, 0, "d4")
        assert rep_exact["status"] == "pass_exact"

        # Non-finite vm and spikes must not crash int(sum(...)) and must fail.
        ep_nan = self._mock_episode(vm.at[1, 0].set(jnp.nan), spk.at[1, 0].set(jnp.nan), weights=w)
        rep_nan = sanity_runtime._compare_backup_resume(ep_ok, ep_nan, 0, "d4")
        assert rep_nan["status"].startswith("fail")
        assert rep_nan["spk_mismatch_count"] is None

        # Exceeding tolerance must fail.
        ep_tol = self._mock_episode(vm + 1.0, spk, weights=w)
        rep_tol = sanity_runtime._compare_backup_resume(ep_ok, ep_tol, 0, "d4")
        assert rep_tol["status"].startswith("fail")

        # Spike mismatch must fail.
        ep_spk = self._mock_episode(vm, spk.at[0, 0].set(1.0), weights=w)
        rep_spk = sanity_runtime._compare_backup_resume(ep_ok, ep_spk, 0, "d4")
        assert rep_spk["status"].startswith("fail")
        assert rep_spk["spk_mismatch_count"] == 1

        # task_state mismatch must fail.
        ep_task = self._mock_episode(vm, spk, weights=w, task_state={"segment": "prefix"})
        rep_task = sanity_runtime._compare_backup_resume(ep_ok, ep_task, 0, "d4")
        assert rep_task["task_state_match"] is False
        assert rep_task["status"].startswith("fail")

        # Missing final_weights must report None honestly and fail_missing_weights.
        ep_now = self._mock_episode(vm, spk, weights=None)
        rep_now = sanity_runtime._compare_backup_resume(ep_ok, ep_now, 0, "d4")
        assert rep_now["weight_max_abs_error"] is None
        assert rep_now["status"] == "fail_missing_weights"

    def test_export_full_mode_backup_resume_report_passes_exact(self, tmp_path):
        cfg = jtfne.SanityDeltaConfig.hierarchical_global_local_oddball(
            runtime_mode="full", duration_ms=2600.0
        )
        paradigm = cfg.make_paradigm()
        model = cfg.construct()
        backup = model.initialize_backup(paradigm)
        episode = model.run_task(paradigm, paradigm.make_fixation_gate(), backup)
        episode.export(artifact_dir=tmp_path)

        br = json.loads((tmp_path / "backup_resume_report.json").read_text(encoding="utf-8"))
        assert br["from_segment"] == "d4"
        assert br["task_state_match"] is True
        assert br["reward_state_match"] is True
        assert br["status"] == "pass_exact"

    def test_scan_task_runtime_uses_exponential_decay_and_validates_dt(self):
        n = 2
        v = jnp.full((n,), -65.0)
        u = jnp.zeros((n,))
        s = jnp.ones((n,))
        W = jnp.zeros((n, n))
        stim = jnp.zeros((1, n))
        noise = jnp.zeros((1, n))
        base = jnp.zeros((n,))
        a = jnp.full((n,), 0.02)
        b = jnp.full((n,), 0.2)
        c = jnp.full((n,), -65.0)
        d = jnp.full((n,), 8.0)

        # dt_ms=10.0 would go negative under Euler (1 - 10/5 = -1.0), positive under exp(-2.0).
        _, _, _, syn_seg = sanity_runtime._scan_task_runtime(
            v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=10.0
        )
        assert float(syn_seg[0, 0]) == pytest.approx(math.exp(-2.0), rel=1e-5)

        with pytest.raises(ValueError, match="dt_ms"):
            sanity_runtime._scan_task_runtime(
                v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=0.0
            )
        with pytest.raises(ValueError, match="dt_ms"):
            sanity_runtime._scan_task_runtime(
                v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=-0.5
            )
        with pytest.raises(ValueError, match="dt_ms"):
            sanity_runtime._scan_task_runtime(
                v, u, s, W, stim, noise, base, a, b, c, d, dt_ms=np.bool_(True)
            )

    def test_make_plasticity_metrics_derives_status_and_int_count(self):
        w = np.array([[0.0, 0.1], [-0.1, 0.0]], dtype=np.float32)

        bad_exc = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=w, post_w=w, clip_count=0, updated_count=np.int64(2),
            exc_preserved=False, inh_preserved=True, inh_modified=False,
        )
        assert bad_exc["status"] == "fail"
        assert type(bad_exc["updated_connection_count"]) is int

        bad_inh = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=w, post_w=w, clip_count=0, updated_count=0,
            exc_preserved=True, inh_preserved=False, inh_modified=True,
        )
        assert bad_inh["status"] == "fail"

        bad_fin = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=w, post_w=np.array([[np.nan, 0.0], [0.0, 0.0]]), clip_count=0, updated_count=0,
            exc_preserved=True, inh_preserved=True, inh_modified=False,
        )
        assert bad_fin["finite_status"] is False
        assert bad_fin["status"] == "fail"

        missing_w = sanity_runtime._make_plasticity_metrics(
            enabled=True, mode="full", rule="r", target=10.0, eta=0.01,
            pre_w=None, post_w=None, clip_count=0, updated_count=0,
            exc_preserved=True, inh_preserved=True, inh_modified=False,
        )
        assert missing_w["status"] == "fail"


class TestPublicSurfaceFixes:
    """Regression coverage for jaxfne.public_surface."""

    def test_validate_hdp_params_semantics_edge_cases(self):
        # Unhashable rule and locality must report issues instead of crashing with TypeError.
        issues_rule = validate_hdp_params_semantics({"hdp_rule": ["bad"]})
        assert issues_rule

        issues_loc = validate_hdp_params_semantics({"h_state_locality": {"bad": 1}})
        assert issues_loc

        # Mixed-type unknown keys must sort cleanly without TypeError.
        issues_mixed = validate_hdp_params_semantics({1: "a", "z_unknown": "b"})
        assert any("unrecognized keys" in msg for msg in issues_mixed)

        # None values for required population keys must be rejected.
        issues_pop = validate_hdp_params_semantics(
            {
                "h_state_locality": "population",
                "controller_B": None,
                "m_ei_edge_mask": None,
            }
        )
        assert any("controller_B" in msg and "m_ei_edge_mask" in msg for msg in issues_pop)

    def test_capability_catalog_marks_missing_non_optional_unavailable(self, monkeypatch):
        monkeypatch.setattr(jtfne, "Configuration", None, raising=True)
        diag = capability_catalog_diagnostics(include_advanced=False)
        row = next(e for e in diag["entries"] if e["name"] == "Configuration")
        assert row["available"] is False

    def test_read_bundled_skill_rejects_non_string_name(self):
        for bad in (None, 123, ["jaxfne-workflow"]):
            with pytest.raises(ValueError, match="Invalid skill name"):
                read_bundled_skill(bad)


# --- scorers_lab_guards ---
# Regression guards for top-level scorer, auditor, tutorial, lab, lane, and gallery scripts.


def _load_scorers_lab_guards(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. scripts/score_head_forward_checks.py
# ---------------------------------------------------------------------------
def test_head_forward_eeg_scaling_rejects_zero_and_nonfinite(monkeypatch):
    scorer = _load_scorers_lab_guards("_guard_head_fwd_1", "scripts/score_head_forward_checks.py")
    monkeypatch.setattr(
        scorer, "eeg_sphere_leadfield", lambda elec, pos, ori, **kw: np.zeros((len(elec), len(pos)))
    )
    with pytest.raises(ValueError, match="scale"):
        scorer.check_eeg_scaling()

    monkeypatch.setattr(
        scorer,
        "eeg_sphere_leadfield",
        lambda elec, pos, ori, **kw: np.full((len(elec), len(pos)), np.nan),
    )
    with pytest.raises(ValueError, match="non-finite|scale"):
        scorer.check_eeg_scaling()


def test_head_forward_eeg_reference_rejects_nonfinite(monkeypatch):
    scorer = _load_scorers_lab_guards("_guard_head_fwd_2", "scripts/score_head_forward_checks.py")

    def fake_leadfield(elec, pos, ori, conductivity_s_per_m=0.33, average_reference=True):
        if average_reference:
            return np.full((len(elec), len(pos)), np.nan)
        out = np.ones((len(elec), len(pos)))
        return out

    monkeypatch.setattr(scorer, "eeg_sphere_leadfield", fake_leadfield)
    with pytest.raises(ValueError, match="non-finite|scale"):
        scorer.check_eeg_reference()


def test_head_forward_line_lfp_far_field_rejects_nonfinite(monkeypatch):
    scorer = _load_scorers_lab_guards("_guard_head_fwd_3", "scripts/score_head_forward_checks.py")
    monkeypatch.setattr(
        scorer, "line_source_lfp", lambda *a, **kw: np.array([[np.nan]])
    )
    with pytest.raises(ValueError, match="non-finite|scale"):
        scorer.check_line_lfp_far_field()


def test_head_forward_eeg_series_rejects_zero_radius():
    scorer = _load_scorers_lab_guards("_guard_head_fwd_4", "scripts/score_head_forward_checks.py")
    elec_zero = np.zeros((4, 3))
    with pytest.raises(ValueError, match="radius"):
        scorer._eeg_series(elec_zero, np.array([0.03, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 0.33)


def test_head_forward_quad_checks_reject_bad_outputs(monkeypatch):
    scorer = _load_scorers_lab_guards("_guard_head_fwd_5", "scripts/score_head_forward_checks.py")
    p = np.array([0.12, 0.0, 0.0])
    r0 = np.array([0.03, 0.01, 0.0])
    q = np.array([0.0, 1.0, 0.0])

    monkeypatch.setattr(scorer, "quad", lambda *a, **kw: (float("nan"), 0.0))
    with pytest.raises(ValueError, match="quadrature"):
        scorer._scalar_potential(p, r0, q)

    monkeypatch.setattr(scorer, "quad", lambda *a, **kw: (1.0, float("inf")))
    with pytest.raises(ValueError, match="quadrature"):
        scorer._scalar_potential(p, r0, q)

    monkeypatch.setattr(scorer, "quad", lambda *a, **kw: (1.0, 0.5))
    with pytest.raises(ValueError, match="quadrature"):
        scorer._scalar_potential(p, r0, q)

    monkeypatch.setattr(scorer, "quad", lambda *a, **kw: (float("nan"), 0.0))
    with pytest.raises(ValueError, match="quadrature"):
        scorer._line_lfp_quadrature(
            np.array([[1.0]]),
            np.array([[0.0, 0.0, 0.5]]),
            np.array([0.6]),
            np.array([0.2]),
            (0.0, 0.0),
            0.33,
            0.01,
        )

    monkeypatch.setattr(scorer, "quad", lambda *a, **kw: (1.0, 0.5))
    with pytest.raises(ValueError, match="quadrature"):
        scorer._line_lfp_quadrature(
            np.array([[1.0]]),
            np.array([[0.0, 0.0, 0.5]]),
            np.array([0.6]),
            np.array([0.2]),
            (0.0, 0.0),
            0.33,
            0.01,
        )


def test_head_forward_row_rejects_nonfinite_and_bool():
    scorer = _load_scorers_lab_guards("_guard_head_fwd_6", "scripts/score_head_forward_checks.py")
    with pytest.raises(ValueError):
        scorer._row(float("nan"), 1e-3, "ref", False)
    with pytest.raises(ValueError):
        scorer._row(True, 1e-3, "ref", True)
    with pytest.raises(ValueError):
        scorer._row(1e-4, 0.0, "ref", False)


# ---------------------------------------------------------------------------
# 2. scripts/score_numerics_checks.py
# ---------------------------------------------------------------------------
def test_numerics_row_rejects_nonfinite_bool_and_nonpositive_tol():
    scorer = _load_scorers_lab_guards("_guard_num_1", "scripts/score_numerics_checks.py")
    with pytest.raises(ValueError):
        scorer._row(float("nan"), 1e-3, "ref", False)
    with pytest.raises(ValueError):
        scorer._row(1e-4, float("inf"), "ref", True)
    with pytest.raises(ValueError):
        scorer._row(True, 1e-3, "ref", True)
    with pytest.raises(ValueError):
        scorer._row(1e-4, False, "ref", True)
    with pytest.raises(ValueError):
        scorer._row(1e-4, 0.0, "ref", False)
    with pytest.raises(ValueError):
        scorer._row(1e-4, 1e-3, "ref", 1)


def test_numerics_checks_reject_nan_and_bool_outputs(monkeypatch):
    scorer = _load_scorers_lab_guards("_guard_num_2", "scripts/score_numerics_checks.py")
    monkeypatch.setattr(
        scorer.jtfne, "euler_scan", lambda *a, **kw: (np.nan, np.zeros((100,)))
    )
    with pytest.raises(ValueError, match="non-finite|bool"):
        scorer.check_euler_scan_exponential_decay()

    monkeypatch.setattr(
        scorer.jtfne, "euler_scan", lambda *a, **kw: (np.bool_(True), np.zeros((100,)))
    )
    with pytest.raises(ValueError, match="non-finite|bool"):
        scorer.check_euler_scan_exponential_decay()

    monkeypatch.setattr(
        scorer.jtfne, "solve_ode", lambda *a, **kw: (np.array([1.0, np.nan]), np.zeros((20, 2)))
    )
    with pytest.raises(ValueError, match="non-finite|bool"):
        scorer.check_euler_solve_ode_decay()

    monkeypatch.setattr(
        scorer.jtfne, "solve_ode", lambda *a, **kw: (np.array([True, False]), np.zeros((20, 2)))
    )
    with pytest.raises(ValueError, match="non-finite|bool"):
        scorer.check_euler_solve_ode_decay()

    monkeypatch.setattr(scorer, "_raster_at", lambda model, s: np.zeros((4, 2)))
    monkeypatch.setattr(scorer.jax, "grad", lambda fn: (lambda x: float("nan")))
    with pytest.raises(ValueError, match="non-finite"):
        scorer.check_source_scale_gradient_fd()


# ---------------------------------------------------------------------------
# 3. scripts/audit_notebooks_and_assets.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        '{"cells": [], "x": NaN}',
        '{"cells": [], "x": Infinity}',
        '{"cells": [], "x": -Infinity}',
        '{"cells": [], "cells": []}',
        '[]',
        '{"other": []}',
        '{"cells": "not-a-list"}',
        '{"cells": [123]}',
        '{broken',
    ],
)
def test_audit_notebooks_and_assets_rejects_bad_notebook(tmp_path, monkeypatch, payload):
    mod = _load_scorers_lab_guards("_guard_audit_nb_assets", "scripts/audit_notebooks_and_assets.py")
    nb_dir = tmp_path / "artifacts" / "tutorials"
    nb_dir.mkdir(parents=True)
    nb_path = nb_dir / "bad.ipynb"
    nb_path.write_text(payload, encoding="utf-8")

    rep = mod.audit_notebook_structure(nb_path)
    assert rep["valid"] is False
    assert rep.get("error"), rep

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["audit_notebooks_and_assets.py", "--check"])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1


# ---------------------------------------------------------------------------
# 4. scripts/audit_notebook_grammar.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        '{"cells": [], "x": NaN}',
        '{"cells": [], "x": Infinity}',
        '{"cells": [], "x": -Infinity}',
        '{"cells": [], "cells": []}',
        '[]',
        '{"other": 1}',
    ],
)
def test_audit_notebook_grammar_strict_json(tmp_path, payload):
    mod = _load_scorers_lab_guards("_guard_audit_nb_grammar", "scripts/audit_notebook_grammar.py")
    nb_path = tmp_path / "bad.ipynb"
    nb_path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        mod.read_notebook_text(nb_path)


# ---------------------------------------------------------------------------
# 5. scripts/run_all_tutorials.py
# ---------------------------------------------------------------------------
def _make_tutorial_dir(tmp_path: Path, tutorial_name: str, out_name: str) -> Path:
    d = tmp_path / out_name
    (d / "figures").mkdir(parents=True)
    (d / "figures" / "raster.png").write_bytes(b"png")
    (d / "manifest.json").write_text(
        json.dumps({"claim_level": "computational_scaffold", "amplitude_status": False}),
        encoding="utf-8",
    )
    (d / "validation_report.json").write_text(
        json.dumps({"field_claim_level": "proxy_readout"}), encoding="utf-8"
    )
    (d / "probe_report.json").write_text("{}", encoding="utf-8")
    (d / "metrics.json").write_text("{}", encoding="utf-8")
    (d / "asset_hashes.json").write_text(
        json.dumps({"figures/raster.png": "abc"}), encoding="utf-8"
    )
    return d


@pytest.mark.parametrize(
    "fname,payload",
    [
        ("manifest.json", '{"claim_level": "computational_scaffold", "x": NaN}'),
        ("manifest.json", '{"claim_level": "computational_scaffold", "x": Infinity}'),
        ("manifest.json", '{"claim_level": "computational_scaffold", "x": -Infinity}'),
        ("manifest.json", '{"a": 1, "a": 2}'),
        ("asset_hashes.json", '{"figures/raster.png": "a", "figures/raster.png": "b"}'),
        ("asset_hashes.json", '{"figures/raster.png": "a", "x": NaN}'),
    ],
)
def test_run_all_tutorials_validate_strict_json(tmp_path, fname, payload):
    mod = _load_scorers_lab_guards("_guard_run_tut_1", "scripts/run_all_tutorials.py")
    tut_dir = _make_tutorial_dir(tmp_path, "03_single_neuron_multimodal_probe", "out")
    (tut_dir / fname).write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        mod.validate_tutorial_output(tut_dir, "03_single_neuron_multimodal_probe")


def test_run_all_tutorials_update_asset_hashes_atomic_and_fail_closed(tmp_path, monkeypatch):
    mod = _load_scorers_lab_guards("_guard_run_tut_2", "scripts/run_all_tutorials.py")
    tutorial = {
        "name": "03_single_neuron_multimodal_probe",
        "script": "examples/03_single_neuron_multimodal_probe.py",
        "expected_output": "outputs/out_demo",
        "expected_figures": ["figures/raster.png"],
    }
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    tut_dir = _make_tutorial_dir(tmp_path, tutorial["name"], "out_demo")

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **kw: _Proc())
    monkeypatch.setattr(
        mod,
        "_generate_plotly_html",
        lambda *a, **kw: {
            "status": "success",
            "html_path": str(tut_dir / "figures" / "raster.html"),
            "html_sha256": "deadbeef",
        },
    )

    calls = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd):
        calls.append("fsync")
        return real_fsync(fd)

    def spy_replace(src, dst):
        calls.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)

    res = mod.run_tutorial(tutorial, tmp_path, write_figures=True, write_interactive=True)
    assert res["interactive"]["status"] == "success"
    assert "fsync" in calls and "replace" in calls
    assert calls.index("fsync") < calls.index("replace")
    updated = json.loads((tut_dir / "asset_hashes.json").read_text(encoding="utf-8"))
    assert updated["figures/raster.html"] == "deadbeef"

    # Now corrupt asset_hashes.json after validation -> must raise ValueError instead of swallowing
    def fake_validate(*a, **kw):
        (tut_dir / "asset_hashes.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")
        return {"status": "valid"}

    monkeypatch.setattr(mod, "validate_tutorial_output", fake_validate)
    with pytest.raises(ValueError, match="asset_hashes"):
        mod.run_tutorial(tutorial, tmp_path, write_figures=True, write_interactive=True)


# ---------------------------------------------------------------------------
# 6. scripts/lab_bundle.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        '{"format": "lab-bundle-1", "files": {"a.json": "{}"}, "x": NaN}',
        '{"format": "lab-bundle-1", "files": {"a.json": "{}"}, "x": Infinity}',
        '{"format": "lab-bundle-1", "files": {"a.json": "{}"}, "x": -Infinity}',
        '{"format": "lab-bundle-1", "files": {"a.json": "{}", "a.json": "{}"}}',
    ],
)
def test_lab_bundle_read_strict_json(tmp_path, payload):
    mod = _load_scorers_lab_guards("_guard_lab_bundle_1", "scripts/lab_bundle.py")
    p = tmp_path / "bundle.json"
    p.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        mod.read_bundle(p)


def test_lab_bundle_atomic_and_symlink_guards(tmp_path, monkeypatch):
    mod = _load_scorers_lab_guards("_guard_lab_bundle_2", "scripts/lab_bundle.py")
    lab_dir = tmp_path / "lab"
    lab_dir.mkdir()
    (lab_dir / "a.json").write_text('{"id": "a"}\n', encoding="utf-8")

    calls = []
    real_fsync = os.fsync
    real_replace = os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda s, d: (calls.append("replace"), real_replace(s, d))[1])

    mod.pack(lab_dir)
    assert "fsync" in calls and "replace" in calls
    calls.clear()

    dest = tmp_path / "out"
    mod.unpack(dest, lab_dir)
    assert "fsync" in calls and "replace" in calls

    # Symlink target must be refused
    target = tmp_path / "victim.json"
    target.write_text("keep", encoding="utf-8")
    sym_dest = tmp_path / "sym_out"
    sym_dest.mkdir()
    (sym_dest / "a.json").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        mod.unpack(sym_dest, lab_dir)
    assert target.read_text(encoding="utf-8") == "keep"

    # Symlink directory must be refused
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(tmp_path / "out")
    with pytest.raises(ValueError, match="symlink"):
        mod.unpack(sym_dir, lab_dir)

    # Backslash traversal name must be refused
    (lab_dir / "bundle.json").write_text(
        json.dumps({"format": mod.FORMAT, "files": {"sub\\evil.json": "{}"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not plain node file names"):
        mod.unpack(tmp_path / "bs_out", lab_dir)

    # Symlink bundle.json on pack must be refused
    sym_lab = tmp_path / "sym_lab"
    sym_lab.mkdir()
    (sym_lab / "a.json").write_text('{"id": "a"}', encoding="utf-8")
    victim_bundle = tmp_path / "victim_bundle.json"
    victim_bundle.write_text(json.dumps({"format": mod.FORMAT, "files": {}}), encoding="utf-8")
    (sym_lab / "bundle.json").symlink_to(victim_bundle)
    with pytest.raises(ValueError, match="symlink"):
        mod.pack(sym_lab)


# ---------------------------------------------------------------------------
# 7. scripts/lab_balance.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        '{"id": "a", "x": NaN}',
        '{"id": "a", "x": Infinity}',
        '{"id": "a", "x": -Infinity}',
        '{"id": "a", "id": "b"}',
    ],
)
def test_lab_balance_strict_json_all_paths(tmp_path, payload):
    mod = _load_scorers_lab_guards("_guard_lab_balance", "scripts/lab_balance.py")

    # Loose file
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / "a.json").write_text(payload, encoding="utf-8")
    nodes, skipped = mod.load_nodes(loose)
    assert nodes == {} and any("ValueError" in s for s in skipped), (nodes, skipped)

    # Inside bundle entry text (previously only caught json.JSONDecodeError!)
    bundled_entry = tmp_path / "bundled_entry"
    bundled_entry.mkdir()
    (bundled_entry / "bundle.json").write_text(
        json.dumps({"format": "lab-bundle-1", "files": {"a.json": payload}}),
        encoding="utf-8",
    )
    nodes, skipped = mod.load_nodes(bundled_entry)
    assert nodes == {} and any("ValueError" in s for s in skipped), (nodes, skipped)

    # Top-level bundle.json
    bundled_top = tmp_path / "bundled_top"
    bundled_top.mkdir()
    (bundled_top / "bundle.json").write_text(
        '{"format": "lab-bundle-1", "files": {}, "extra": NaN}',
        encoding="utf-8",
    )
    nodes, skipped = mod.load_nodes(bundled_top)
    assert nodes == {} and any("bundle.json" in s for s in skipped), (nodes, skipped)


# ---------------------------------------------------------------------------
# 8. scripts/lane_kit.py
# ---------------------------------------------------------------------------
def test_lane_kit_git_timeout_and_strict_manifest(tmp_path, monkeypatch):
    mod = _load_scorers_lab_guards("_guard_lane_kit", "scripts/lane_kit.py")
    seen = {}

    def fake_run(cmd, **kw):
        seen["timeout"] = kw.get("timeout")
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 0))

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod.git_sha(tmp_path) == "unknown"
    assert seen["timeout"] == 60

    for payload in ('{"git_sha": "x", "runs": [], "n": NaN}', '{"git_sha": "x", "git_sha": "y", "runs": []}', '[]'):
        (tmp_path / "manifest.json").write_text(payload, encoding="utf-8")
        with pytest.raises(SystemExit):
            mod.refuse_existing(tmp_path, "out.npz", "x")


# ---------------------------------------------------------------------------
# 9. scripts/check_fidelity_fix.py
# ---------------------------------------------------------------------------
def test_check_fidelity_fix_subprocess_timeouts(tmp_path, monkeypatch):
    mod = _load_scorers_lab_guards("_guard_fidelity_fix", "scripts/check_fidelity_fix.py")
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd, kw.get("timeout")))
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout", 0))

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    with pytest.raises(mod.GitFailure, match="timed out"):
        mod._git(tmp_path, "status")
    assert seen[-1][1] == 60

    monkeypatch.setattr(mod, "_extract_archive", lambda *a, **kw: None)
    with pytest.raises(mod.TimeoutFailure, match="timed out"):
        mod._run_tree(tmp_path, sys.executable, "HEAD", ["tests/test_x.py::test_y"])
    assert seen[-1][1] == 60


# ---------------------------------------------------------------------------
# 10. scripts/generate_gallery.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_manifest",
    [
        '{"figure_state": "validated", "x": NaN}',
        '{"figure_state": "validated", "x": Infinity}',
        '{"figure_state": "validated", "figure_state": "canonical"}',
        '{broken',
        '[]',
    ],
)
def test_generate_gallery_strict_json_and_value_error(tmp_path, monkeypatch, bad_manifest):
    mod = _load_scorers_lab_guards("_guard_gen_gallery", "scripts/generate_gallery.py")
    static = tmp_path / "_static"
    (static / "atlas" / "demo").mkdir(parents=True)
    (static / "atlas_three_area").mkdir(parents=True)
    reg = static / "atlas_registry.json"
    reg.write_text(
        json.dumps({"atlases": [{"dir": "docs/_static/atlas/demo", "panels": ["raster.html"]}]}),
        encoding="utf-8",
    )
    (static / "atlas" / "demo" / "manifest.json").write_text(bad_manifest, encoding="utf-8")
    (static / "atlas_three_area" / "manifest.json").write_text(bad_manifest, encoding="utf-8")

    monkeypatch.setattr(mod, "STATIC", static)
    monkeypatch.setattr(mod, "REGISTRY", reg)
    entries, problems = mod.collect()
    assert entries == []
    assert len(problems) == 2, problems
    assert mod.main(["--check"]) == 1

    # Corrupt registry itself must also report cleanly instead of raising
    reg.write_text('{"atlases": [], "atlases": []}', encoding="utf-8")
    entries, problems = mod.collect()
    assert entries == [] and len(problems) == 1
    assert mod.main(["--check"]) == 1


# --- scripts_atomic_and_guards ---
# Regression tests for atomic JSON writes and RuntimeError repo-root guards in scripts/.
TARGET_JSON_SCRIPTS = (
    "scripts/audit_notebooks_and_assets.py",
    "scripts/build_dashboard_data.py",
    "scripts/build_dashboard_figures.py",
    "scripts/characterize_neuron_io_curves.py",
    "scripts/hdp_1000_laminar_column_boosted.py",
    "scripts/hdp_1000_neuronal_tensor_column.py",
    "scripts/hdp_100_stability_sweep.py",
    "scripts/hdp_bifurcation_trace.py",
    "scripts/hdp_dH_component_trace.py",
    "scripts/hdp_gain_ratio_sweep.py",
    "scripts/hdp_small_scale_balance_sweep.py",
    "scripts/hdp_suite2_visualizations.py",
    "scripts/hdp_synaptic_channel_trace.py",
    "scripts/spectrolaminar_tfne_izhikevich_pipeline.py",
    "scripts/v1_pfc_continuous_aaab_smoke_test.py",
)
# Representative scripts covering every module alias form (sys.modules, _sys.modules, jtfne, jaxfne, _J).
SAMPLE_GUARD_SCRIPTS = (
    "scripts/_ed9_common.py",
    "scripts/audit_tune_math_defects.py",
    "scripts/ed9_homeostasis_evidence.py",
    "scripts/measure_hdp_presets.py",
    "scripts/probe_canonical_dynamics.py",
    "scripts/run_all_tutorials.py",
    "scripts/score_numerics_checks.py",
)


def _load_scripts_atomic_and_guards(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _is_negative_site_packages_assert(node: ast.Assert) -> bool:
    test = node.test
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.NotIn)
        and isinstance(test.left, ast.Constant)
        and test.left.value == "site-packages"
    )


def _is_open_write_call(node: ast.Call) -> bool:
    func = node.func
    if not (isinstance(func, ast.Name) and func.id == "open"):
        return False
    mode_arg: ast.AST | None = None
    if len(node.args) >= 2:
        mode_arg = node.args[1]
    else:
        for kw in node.keywords:
            if kw.arg == "mode":
                mode_arg = kw.value
                break
    return isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str) and "w" in mode_arg.value


def test_no_executable_negative_site_packages_assert_in_top_level_scripts():
    offenders: list[str] = []
    for path in sorted((REPO / "scripts").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert) and _is_negative_site_packages_assert(node):
                offenders.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert not offenders, (
        f"Top-level scripts still use executable assert for site-packages guard: {offenders}"
    )


def test_targeted_scripts_have_no_open_write_and_use_atomic_write_bytes():
    open_writes: list[str] = []
    missing_import: list[str] = []
    missing_allow_nan: list[str] = []
    for rel in TARGET_JSON_SCRIPTS:
        path = REPO / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_open_write_call(node):
                open_writes.append(f"{rel}:{node.lineno}")
        has_eol_import = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "scripts._eol"
            and any(alias.name == "write_bytes" for alias in node.names)
            for node in tree.body
        )
        if not has_eol_import:
            missing_import.append(rel)
        write_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "write_bytes"
        ]
        if not write_calls:
            missing_import.append(f"{rel} (no write_bytes call)")
        for wc in write_calls:
            for sub in ast.walk(wc):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "dumps"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "json"
                ):
                    if not any(
                        kw.arg == "allow_nan"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                        for kw in sub.keywords
                    ):
                        missing_allow_nan.append(f"{rel}:{sub.lineno}")
    assert not open_writes, f"Targeted scripts still use open(..., 'w'): {open_writes}"
    assert not missing_import, f"Targeted scripts missing scripts._eol.write_bytes: {missing_import}"
    assert not missing_allow_nan, f"Targeted JSON dumps missing allow_nan=False: {missing_allow_nan}"


def _spy_atomic(monkeypatch):
    calls: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd):
        calls.append("fsync")
        return real_fsync(fd)

    def spy_replace(src, dst):
        calls.append("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)
    return calls


def test_build_dashboard_data_write_is_atomic_utf8_and_strict(tmp_path, monkeypatch):
    mod = _load_scripts_atomic_and_guards("_atomic_bdd", "scripts/build_dashboard_data.py")
    calls = _spy_atomic(monkeypatch)
    out = tmp_path / "nested" / "replications.json"
    mod.write({"papers": [], "note": "café"}, out)
    assert "fsync" in calls and "replace" in calls
    assert calls.index("fsync") < calls.index("replace")
    raw = out.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    assert json.loads(raw.decode("utf-8")) == {"papers": [], "note": "café"}

    with pytest.raises(ValueError):
        mod.write({"bad": float("nan")}, out)

    victim = tmp_path / "victim.json"
    victim.write_text("keep", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        mod.write({"papers": []}, link)
    assert victim.read_text(encoding="utf-8") == "keep"


def test_build_dashboard_figures_manifest_write_is_atomic(tmp_path, monkeypatch):
    mod = _load_scripts_atomic_and_guards("_atomic_bdf", "scripts/build_dashboard_figures.py")
    data_path = tmp_path / "replications.json"
    fig_dir = tmp_path / "figures"
    manifest_path = fig_dir / "manifest.json"
    data_path.write_text(json.dumps({"papers": []}), encoding="utf-8")
    monkeypatch.setattr(mod, "DATA", data_path)
    monkeypatch.setattr(mod, "FIGURES", fig_dir)
    monkeypatch.setattr(mod, "MANIFEST", manifest_path)
    monkeypatch.setattr(mod, "charts", lambda _doc: [("sample.png", {"id": "c1"}, False)])
    monkeypatch.setattr(mod, "draw", lambda _chart, path, dark=False: Path(path).write_bytes(b"png"))

    calls = _spy_atomic(monkeypatch)
    assert mod.main([]) == 0
    assert "fsync" in calls and "replace" in calls
    assert calls.index("fsync") < calls.index("replace")
    raw = manifest_path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    assert "sample.png" in json.loads(raw.decode("utf-8"))


def test_audit_notebooks_and_assets_write_report_is_atomic(tmp_path, monkeypatch):
    mod = _load_scripts_atomic_and_guards("_atomic_ana", "scripts/audit_notebooks_and_assets.py")
    nb_dir = tmp_path / "artifacts" / "tutorials"
    nb_dir.mkdir(parents=True)
    (nb_dir / "ok.ipynb").write_text(json.dumps({"cells": []}), encoding="utf-8")
    report = tmp_path / "out" / "report.json"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "audit_png_figures", lambda: {"count": 0})
    monkeypatch.setattr(mod, "audit_jaxley_bridge", lambda: {"status": "green"})
    monkeypatch.setattr(sys, "argv", ["audit_notebooks_and_assets.py", "--write-report", str(report)])

    calls = _spy_atomic(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0
    assert "fsync" in calls and "replace" in calls
    assert calls.index("fsync") < calls.index("replace")
    parsed = json.loads(report.read_text(encoding="utf-8"))
    assert parsed["notebook_structure_audit"]["valid"] is True


@pytest.mark.parametrize("rel_path", SAMPLE_GUARD_SCRIPTS)
@pytest.mark.parametrize(
    "bad_file_expr",
    [
        "None",
        "'/fake/venv/lib/python3.14/site-packages/jaxfne/__init__.py'",
        "'/fake/usr/lib/python3/dist-packages/jaxfne/__init__.py'",
    ],
)
def test_repo_root_guard_raises_runtime_error_under_optimize(rel_path: str, bad_file_expr: str):
    probe = "\n".join(
        [
            "import importlib.util, pathlib, sys, types",
            f"repo = pathlib.Path({str(REPO)!r})",
            "sys.path.insert(0, str(repo))",
            "fake = types.ModuleType('jaxfne')",
            f"fake.__file__ = {bad_file_expr}",
            "fake.__path__ = []",
            "for sub in ('core', 'emitters', 'hdp_network', 'io', '_model', '_model_evaluate', '_signals', 'optim', 'optim.core', 'vis', 'vis.plotly', 'vis.plotly.network'):",
            "    mod = types.ModuleType('jaxfne.' + sub)",
            "    mod.__path__ = []",
            "    sys.modules['jaxfne.' + sub] = mod",
            "sys.modules['jaxfne._model']._model_with_scalar_parameter = None",
            "sys.modules['jaxfne._model_evaluate']._evaluate_soft_rate_targets = None",
            "sys.modules['jaxfne._signals']._compute_kappa_synchrony_metric = None",
            "for nm in ('BASE_DRIVE_BY_CELL_TYPE_DEFAULT', 'DEFAULT_HDP', 'DEFAULT_HDP_DESYNC', 'DRIVE_SCALE_DESYNC', 'HDPColumnConfig', 'apply_drive_correction', 'build_model', 'run'):",
            "    setattr(sys.modules['jaxfne.hdp_network'], nm, None)",
            "sys.modules['jaxfne.optim.core']._run_agsdr_optimization_loop = None",
            "sys.modules['jaxfne.core'].RuntimeConfig = object",
            "sys.modules['jaxfne.io'].json_safe = lambda x: x",
            "sys.modules['jaxfne'] = fake",
            f"spec = importlib.util.spec_from_file_location('_probe', repo / {rel_path!r})",
            "mod = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(mod)",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(REPO),
    )
    assert proc.returncode != 0, f"{rel_path} did not fail under -O for {bad_file_expr}"
    assert "RuntimeError" in proc.stderr and "P-025" in proc.stderr, (
        f"{rel_path} stderr missing RuntimeError/P-025 for {bad_file_expr}: {proc.stderr}"
    )


# --- scripts_p1_fixes ---
# Red-first regression tests for runtime and logic fixes in scripts/.


# ---------------------------------------------------------------------------
# scripts/run_tutorial_smoke.py
# ---------------------------------------------------------------------------
def test_tutorial_smoke_check_docs_catches_notebook_link(tmp_path):
    mod = _load("run_tutorial_smoke_t1", "scripts/run_tutorial_smoke.py")
    docs_dir = tmp_path / "docs" / "tutorials"
    docs_dir.mkdir(parents=True)
    (docs_dir / "guide.md").write_text(
        "See [nb](artifacts/legacy/notebooks/99_missing_tutorial.ipynb).\n",
        encoding="utf-8",
    )
    runner = mod.TutorialSmokeRunner(tmp_path)
    ok = runner.check_docs_links()
    assert ok is False
    assert any("99_missing_tutorial.ipynb" in e for e in runner.report["docs"]["errors"])


def test_tutorial_smoke_check_docs_catches_broken_relative_links_in_subdir(tmp_path):
    mod = _load("run_tutorial_smoke_t5", "scripts/run_tutorial_smoke.py")
    ext_dir = tmp_path / "docs" / "tutorials" / "extend"
    ext_dir.mkdir(parents=True)
    (ext_dir / "broken.md").write_text(
        "See [next](missing_page.md) and ![fig](../../assets/missing.png#only-light).\n",
        encoding="utf-8",
    )
    runner = mod.TutorialSmokeRunner(tmp_path)
    ok = runner.check_docs_links()
    errors = runner.report["docs"]["errors"]
    assert ok is False
    assert any("extend/broken.md" in e and "missing_page.md" in e for e in errors)
    assert any("extend/broken.md" in e and "../../assets/missing.png" in e for e in errors)


def test_tutorial_smoke_check_docs_ignores_fences_anchors_and_external_urls(tmp_path):
    mod = _load("run_tutorial_smoke_t6", "scripts/run_tutorial_smoke.py")
    ext_dir = tmp_path / "docs" / "tutorials" / "extend"
    ext_dir.mkdir(parents=True)
    assets_dir = tmp_path / "docs" / "assets"
    assets_dir.mkdir(parents=True)
    (ext_dir / "target.md").write_text("# Target\n", encoding="utf-8")
    (assets_dir / "plot.png").write_bytes(b"png")
    (ext_dir / "valid.md").write_text(
        "\n".join(
            [
                "Valid [page](target.md#sec) and ![plot](../../assets/plot.png#only-light).",
                "Ignore [anchor](#top), [web](https://example.com/nope.md), [mail](mailto:user@example.com).",
                "Ignore inline `[code](not_checked.md)`.",
                "```markdown",
                "[fenced](also_not_checked.md)",
                "![fenced](../../assets/not_checked.png)",
                "```",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runner = mod.TutorialSmokeRunner(tmp_path)
    ok = runner.check_docs_links()
    assert ok is True
    assert runner.report["docs"]["errors"] == []


def test_tutorial_smoke_check_docs_catches_example_ref_in_subdir(tmp_path):
    mod = _load("run_tutorial_smoke_t7", "scripts/run_tutorial_smoke.py")
    con_dir = tmp_path / "docs" / "tutorials" / "construct"
    con_dir.mkdir(parents=True)
    (con_dir / "step.md").write_text(
        "Run examples/99_missing_step.py.\n",
        encoding="utf-8",
    )
    runner = mod.TutorialSmokeRunner(tmp_path)
    ok = runner.check_docs_links()
    assert ok is False
    assert any("99_missing_step.py" in e for e in runner.report["docs"]["errors"])


def test_tutorial_smoke_check_examples_globs_all_py(tmp_path):
    mod = _load("run_tutorial_smoke_t2", "scripts/run_tutorial_smoke.py")
    ex_dir = tmp_path / "examples"
    ex_dir.mkdir()
    for name in (
        "00_minimal_column.py",
        "02_spectrolaminar_oddball_scaffold.py",
        "03_single_neuron_multimodal_probe.py",
        "04_two_neuron_ei_multimodal.py",
        "05_network_100_ei_multimodal.py",
    ):
        (ex_dir / name).write_text("x = 1\n", encoding="utf-8")
    (ex_dir / "99_extra_broken.py").write_text("def broken(:\n", encoding="utf-8")

    runner = mod.TutorialSmokeRunner(tmp_path)
    ok = runner.check_examples()
    assert ok is False
    assert any("99_extra_broken.py" in e for e in runner.report["examples"]["errors"])


def test_tutorial_smoke_check_examples_fails_when_empty(tmp_path):
    mod = _load("run_tutorial_smoke_t3", "scripts/run_tutorial_smoke.py")
    (tmp_path / "examples").mkdir()
    runner = mod.TutorialSmokeRunner(tmp_path)
    assert runner.check_examples() is False
    assert runner.report["examples"]["errors"]


def test_tutorial_smoke_save_json_report_atomic_utf8(tmp_path, monkeypatch):
    mod = _load("run_tutorial_smoke_t4", "scripts/run_tutorial_smoke.py")
    calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    runner = mod.TutorialSmokeRunner(tmp_path)
    runner.report["note"] = "caf\u00e9 \u00b5V"
    out = tmp_path / "nested" / "report.json"
    runner.save_json_report(str(out))

    assert len(calls) == 1
    assert calls[0][1] == out
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["note"] == "caf\u00e9 \u00b5V"


# ---------------------------------------------------------------------------
# scripts/generate_meg_eeg_figures.py
# ---------------------------------------------------------------------------
def test_generate_meg_eeg_figures_import_has_no_cli_or_side_effects(monkeypatch):
    import jax

    prev_x64 = bool(jax.config.jax_enable_x64)
    monkeypatch.setattr(sys, "argv", ["pytest", "--bogus-flag-should-not-be-parsed"])
    mod = _load("generate_meg_eeg_figures_t1", "scripts/generate_meg_eeg_figures.py")
    assert callable(mod.main)
    assert bool(jax.config.jax_enable_x64) == prev_x64


def test_generate_meg_eeg_figures_trims_only_generated_pngs(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(sys, "argv", ["pytest"])
    mod = _load("generate_meg_eeg_figures_t2", "scripts/generate_meg_eeg_figures.py")

    unrelated = tmp_path / "unrelated.png"
    img_u = Image.new("RGB", (60, 60), "white")
    img_u.putpixel((30, 30), (255, 0, 0))
    img_u.save(unrelated)
    unrelated_bytes = unrelated.read_bytes()

    target = tmp_path / "column.png"
    img_t = Image.new("RGB", (100, 100), "white")
    for x in range(40, 60):
        for y in range(40, 60):
            img_t.putpixel((x, y), (0, 128, 0))
    img_t.save(target)

    calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    mod._trim_and_save_pngs(tmp_path, ("column.png",))

    assert unrelated.read_bytes() == unrelated_bytes
    assert len(calls) == 1
    assert calls[0][1] == target
    with Image.open(target) as after:
        assert after.size[0] < 100 and after.size[1] < 100


def test_generate_meg_eeg_figures_site_packages_guard_raises_runtime_error():
    src = (REPO / "scripts" / "generate_meg_eeg_figures.py").read_text(encoding="utf-8")
    assert 'assert "site-packages"' not in src
    assert "raise RuntimeError(" in src


@pytest.mark.parametrize("height_mm", [1.60, 1.0])
def test_generate_meg_eeg_figures_f1_normalizes_depth_by_column_height_mm(
    tmp_path, monkeypatch, height_mm
):
    monkeypatch.setattr(sys, "argv", ["pytest"])
    mod = _load("generate_meg_eeg_figures_t3", "scripts/generate_meg_eeg_figures.py")

    n_neurons = 160
    z_mm = np.linspace(0.0, height_mm, n_neurons, dtype=np.float64)
    pos = np.zeros((n_neurons, 3), dtype=np.float64)
    pos[:, 2] = z_mm

    order, z_sorted, layer_labels = mod.laminar_raster_layout(z_mm, height_mm)
    assert np.array_equal(order, np.arange(n_neurons))
    assert np.isclose(z_sorted[0], 0.0) and np.isclose(z_sorted[-1], 1.0)
    assert dict((lab, y) for y, lab in layer_labels) == {"L2/3": 27, "L4": 80, "L5": 133}

    n_steps = int(mod.DUR / mod.DT)
    sources = np.zeros((n_steps, n_neurons), dtype=np.float64)
    sources[:, -1] = 1.0
    sources[::40, -1] = -1.0
    t_idx = np.arange(n_steps)
    sources[:, 0] = np.sin(2.0 * np.pi * t_idx * mod.DT / 50.0)
    spikes = np.zeros((n_steps, n_neurons), dtype=np.float32)
    spikes[int(mod.BURN / mod.DT) + 10, :] = 1.0

    monkeypatch.setattr(mod, "K_SEEDS", 1)
    monkeypatch.setattr(mod, "M_COLS", 12)
    monkeypatch.setattr(mod, "simulate", lambda seed: (sources, spikes, pos, height_mm))
    xyz = np.array(
        [
            [0.06, 0.0, 0.0],
            [-0.06, 0.0, 0.0],
            [0.0, 0.06, 0.0],
            [0.0, -0.06, 0.0],
            [0.04, 0.04, 0.02],
            [-0.04, 0.04, 0.02],
            [0.04, -0.04, 0.02],
            [-0.04, -0.04, 0.02],
            [0.03, 0.03, -0.04],
            [-0.03, 0.03, -0.04],
            [0.03, -0.03, -0.04],
            [-0.03, -0.03, -0.04],
        ],
        dtype=np.float64,
    )
    nrm = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    monkeypatch.setattr(mod, "folded_sphere_surface", lambda m: (xyz, nrm))

    def fake_sensor_cap(n_ch, radius, *a):
        ang = np.linspace(0.0, 2.0 * np.pi, n_ch, endpoint=False)
        nrm_s = np.column_stack([0.3 * np.cos(ang), 0.3 * np.sin(ang), np.full(n_ch, np.sqrt(0.91))])
        return nrm_s * radius, nrm_s

    monkeypatch.setattr(mod, "sphere_sensor_cap", fake_sensor_cap)
    monkeypatch.setattr(
        mod,
        "meg_sphere_leadfield",
        lambda mp, mn, cx, cn: np.ones((len(mp), len(cx)), dtype=np.float64),
    )
    monkeypatch.setattr(
        mod,
        "eeg_sphere_leadfield",
        lambda ep, cx, cn, **kw: np.ones((len(ep), len(cx)), dtype=np.float64),
    )
    monkeypatch.setattr(
        mod,
        "tile_column_dipoles",
        lambda p, m, key, **kw: (
            np.repeat(p[0][:, None], m, axis=1),
            np.zeros(m, dtype=np.int32),
            np.zeros(m, dtype=np.int32),
        ),
    )

    class _StopAfterF1(Exception):
        pass

    captured = {"colors": None, "labels": {}}
    orig_scatter = mod.plt.Axes.scatter
    orig_text = mod.plt.Axes.text
    orig_savefig = mod.plt.Figure.savefig

    def spy_scatter(self, x, y, *args, **kwargs):
        if "c" in kwargs and len(np.asarray(kwargs["c"])) == n_neurons:
            captured["colors"] = np.asarray(kwargs["c"])
        return orig_scatter(self, x, y, *args, **kwargs)

    def spy_text(self, x, y, s, *args, **kwargs):
        if s in ("L2/3", "L4", "L5"):
            captured["labels"][s] = int(y)
        return orig_text(self, x, y, s, *args, **kwargs)

    def stop_on_column_png(self, fname, *args, **kwargs):
        if Path(fname).name == "column.png":
            raise _StopAfterF1()
        return orig_savefig(self, fname, *args, **kwargs)

    monkeypatch.setattr(mod.plt.Axes, "scatter", spy_scatter)
    monkeypatch.setattr(mod.plt.Axes, "text", spy_text)
    monkeypatch.setattr(mod.plt.Figure, "savefig", stop_on_column_png)

    with pytest.raises(_StopAfterF1):
        mod.main(["--output-dir", str(tmp_path)])

    colors = captured["colors"]
    assert colors is not None
    counts = {
        "L2/3": int(np.sum(colors == "#1f618d")),
        "L4": int(np.sum(colors == "#117a65")),
        "L5": int(np.sum(colors == "#922b21")),
    }
    assert counts == {"L2/3": 53, "L4": 54, "L5": 53}
    assert captured["labels"] == {"L2/3": 27, "L4": 80, "L5": 133}


@pytest.mark.parametrize("bad_height", [0.0, -1.6, float("nan"), float("inf"), True, "bad"])
def test_generate_meg_eeg_figures_rejects_invalid_column_height_mm(monkeypatch, bad_height):
    monkeypatch.setattr(sys, "argv", ["pytest"])
    mod = _load("generate_meg_eeg_figures_t4", "scripts/generate_meg_eeg_figures.py")
    with pytest.raises(ValueError, match="column_height_mm"):
        mod.normalize_relative_depth(np.array([0.0, 0.8, 1.6]), bad_height)


# ---------------------------------------------------------------------------
# scripts/generate_release_gallery.py
# ---------------------------------------------------------------------------
def _make_gallery_stubs(*, hdp_diag=None, edges=None):
    if edges is None:
        edges = [{"pre": 0, "post": 1, "weight": 1.0}]
    dummy_model = SimpleNamespace(
        params={
            "positions": np.zeros((4, 3)),
            "emitter": SimpleNamespace(labels=np.array(["E", "PV", "SST", "VIP"])),
            "edge_list": SimpleNamespace(pre=np.array([0])),
        },
        _last_hdp_diag=hdp_diag,
        edge_table=lambda: edges,
    )
    dummy_sig = SimpleNamespace(
        spikes=np.array([[1, 0], [0, 1], [0, 0], [1, 0]]),
        time_ms=np.array([0.0, 0.5, 1.0, 1.5]),
        V_m=np.zeros((4, 2)),
        sources=np.zeros((4, 2)),
        field=SimpleNamespace(lfp_proxy=np.zeros((4, 16))),
    )
    return dummy_model, dummy_sig


def test_generate_release_gallery_missing_hdp_diag_raises(tmp_path, monkeypatch):
    mod = _load("generate_release_gallery_t1", "scripts/generate_release_gallery.py")
    dummy_model, dummy_sig = _make_gallery_stubs(hdp_diag=None)
    monkeypatch.setattr(mod.jtfne, "construct", lambda cfg: dummy_model)
    monkeypatch.setattr(mod.jtfne, "simulate", lambda model, sim: dummy_sig)
    monkeypatch.setattr(
        mod.jtfne.emitters,
        "simulate_edge_recurrent_izhikevich",
        lambda *a, **kw: (
            np.zeros((120, 2)),
            np.zeros((120, 2)),
            None,
            {
                "presynaptic_drive_trace": np.zeros((120, 1)),
                "edge_current_trace": np.zeros((120, 1)),
            },
        ),
    )
    with pytest.raises(RuntimeError, match="H_trace"):
        mod.generate_gallery(tmp_path)


def test_generate_release_gallery_empty_edges_raises(tmp_path, monkeypatch):
    mod = _load("generate_release_gallery_t2", "scripts/generate_release_gallery.py")
    dummy_model, dummy_sig = _make_gallery_stubs(
        hdp_diag={"H_trace": np.ones((4, 2)), "w_trace": np.ones((4, 1))},
        edges=[],
    )
    monkeypatch.setattr(mod.jtfne, "construct", lambda cfg: dummy_model)
    monkeypatch.setattr(mod.jtfne, "simulate", lambda model, sim: dummy_sig)
    monkeypatch.setattr(
        mod.jtfne.emitters,
        "simulate_edge_recurrent_izhikevich",
        lambda *a, **kw: (
            np.zeros((120, 2)),
            np.zeros((120, 2)),
            None,
            {
                "presynaptic_drive_trace": np.zeros((120, 1)),
                "edge_current_trace": np.zeros((120, 1)),
            },
        ),
    )
    with pytest.raises(RuntimeError, match="edge"):
        mod.generate_gallery(tmp_path)


def test_generate_release_gallery_site_packages_guard_and_cleanup():
    src = (REPO / "scripts" / "generate_release_gallery.py").read_text(encoding="utf-8")
    assert 'assert "site-packages"' not in src
    assert "raise RuntimeError(" in src
    assert src.count("# 06: Finite-Delay Timing") == 1
    assert "\n    import jax\n" not in src


# ---------------------------------------------------------------------------
# scripts/perf/w10_allocation_map.py
# ---------------------------------------------------------------------------
def test_w10_perturb_flips_constant_bool_array():
    mod = _load("w10_allocation_map_t1", "scripts/perf/w10_allocation_map.py")
    for val in (True, False):
        arr = jnp.full((4, 3), val, dtype=jnp.bool_)
        out = mod.perturb(arr)
        assert out is not None
        assert out.shape == arr.shape
        assert out.dtype == jnp.bool_
        assert bool(jnp.all(out == (not val)))


def test_w10_main_guards_negative_m_temporary_and_writes_json_atomically(tmp_path, monkeypatch):
    import jaxfne as jtfne

    mod = _load("w10_allocation_map_t2", "scripts/perf/w10_allocation_map.py")
    dummy_model = SimpleNamespace(params={})
    dummy_sig = SimpleNamespace(metadata={"recurrent_backend": "edge_list"})
    monkeypatch.setattr(mod, "build_config", lambda *a, **kw: object())
    monkeypatch.setattr(mod, "build_probes", lambda *a, **kw: {})
    monkeypatch.setattr(jtfne, "construct", lambda cfg: dummy_model)
    monkeypatch.setattr(jtfne, "simulate", lambda *a, **kw: dummy_sig)
    monkeypatch.setattr(mod, "total_bytes", lambda obj: 10_000_000)

    calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    out = tmp_path / "nested" / "w10.json"
    rc = mod.main(["--no-usage", "--json", str(out)])
    assert rc == 0
    assert len(calls) == 1 and calls[0][1] == out
    data = json.loads(out.read_text(encoding="utf-8"))
    mem = data["memory_bytes"]
    assert mem["M_temporary_derived"] >= 0
    assert mem["M_temporary_raw_derived"] < 0
    assert mem["M_temporary_rss_underflow"] is True


# ---------------------------------------------------------------------------
# scripts/run_delta_notebook_01.py
# ---------------------------------------------------------------------------
def test_run_delta_notebook_01_separates_observed_from_floored_metrics(tmp_path, monkeypatch):
    mod = _load("run_delta_notebook_01_t1", "scripts/run_delta_notebook_01.py")
    monkeypatch.setattr(mod, "OUTPUT_DIR", tmp_path)
    monkeypatch.setitem(mod.GLOBAL, "areas", ["V1"])
    monkeypatch.setitem(mod.GLOBAL, "N_PER_COLUMN", 4)
    monkeypatch.setitem(mod.GLOBAL, "duration_ms", 10.0)
    monkeypatch.setitem(mod.GLOBAL, "dt_ms", 1.0)

    dummy_model = SimpleNamespace(select=lambda **kw: [0, 1, 2, 3])
    dummy_signals = {
        "V_m": jnp.zeros((10, 4), dtype=jnp.float32),
        "spikes": jnp.zeros((10, 4), dtype=jnp.float32),
    }
    captured_plot_kwargs = {}

    def fake_plot(**kwargs):
        captured_plot_kwargs.update(kwargs)
        return SimpleNamespace(savefig=lambda *a, **kw: None)

    monkeypatch.setattr(mod.jtfne, "laminar_cortex_config", lambda **kw: {"cfg": True})
    monkeypatch.setattr(mod.jtfne, "construct", lambda cfg: dummy_model)
    monkeypatch.setattr(mod.jtfne, "simulate", lambda *a, **kw: dummy_signals)
    monkeypatch.setattr(mod.jtfne, "manifest", lambda cfg, signals=None: {"ok": True})
    monkeypatch.setattr(
        mod.jtfne,
        "save_json",
        lambda obj, path: Path(path).write_text(json.dumps(obj), encoding="utf-8"),
    )
    monkeypatch.setattr(mod.jtfne.vis, "agsdr_rate_tuning_panel_grid", fake_plot)
    monkeypatch.setattr(mod.jtfne.vis, "close_all", lambda: None)

    mod.main()

    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    opt = json.loads((tmp_path / "optimizer_report.json").read_text(encoding="utf-8"))

    assert metrics["baseline_mean_rate_hz"] == 0.0
    assert metrics["baseline_min_neuron_rate_hz"] == 0.0
    assert metrics["best_mean_rate_hz"] == 0.0
    assert metrics["best_min_neuron_rate_hz"] == 0.0
    assert metrics["legacy_rate_fields_basis"] == "observed_spike_rate"
    assert metrics["mean_rate_error_hz"] == opt["mean_rate_error_hz"]
    assert metrics["regularized_baseline_mean_rate_hz"] == pytest.approx(1.3)
    assert captured_plot_kwargs["baseline_vals"] == [0.0, 0.0]
    assert captured_plot_kwargs["tuned_vals"] == [0.0, 0.0]
    assert np.all(np.asarray(captured_plot_kwargs["tuned_rates_histogram"]) == 0.0)


def test_run_delta_notebook_01_guards_and_utf8():
    src = (REPO / "scripts" / "run_delta_notebook_01.py").read_text(encoding="utf-8")
    assert 'assert "site-packages"' not in src
    assert "assert data is not None" not in src
    assert "except Exception as e:" not in src
    assert 'open(jf, encoding="utf-8")' in src


# ---------------------------------------------------------------------------
# Optional surgical fixes
# ---------------------------------------------------------------------------
def test_mkdocs_redirects_escapes_and_validates_md_suffix(tmp_path, monkeypatch):
    pytest.importorskip("mkdocs")
    mod = _load("mkdocs_redirects_t1", "scripts/mkdocs_redirects.py")
    with pytest.raises(ValueError, match=r"\.md"):
        mod.page_url("not_markdown.html", True)

    docs, site = tmp_path / "docs", tmp_path / "site"
    evil_new = 'a"b<c>.md'
    (docs / evil_new).parent.mkdir(parents=True, exist_ok=True)
    (docs / evil_new).write_text("# page\n", encoding="utf-8")

    calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    mod.on_post_build(
        {
            "extra": {"redirect_maps": {"old.md": evil_new}},
            "site_dir": str(site),
            "docs_dir": str(docs),
            "use_directory_urls": True,
        }
    )
    assert len(calls) == 1
    body = (site / "old" / "index.html").read_text(encoding="utf-8")
    assert "&quot;" in body and "&lt;" in body and "\\u003c" in body


def test_new_lane_rolls_back_on_partial_write_error(tmp_path, monkeypatch):
    mod = _load("new_lane_t1", "scripts/new_lane.py")
    real_write_text = Path.write_text
    count = 0

    def flaky_write(self, *args, **kwargs):
        nonlocal count
        count += 1
        if count == 3:
            raise OSError("simulated disk full")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", flaky_write)
    with pytest.raises(OSError, match="simulated disk full"):
        mod.main(["rollback_lane", "--paper", "Author (2026)", "--write", "--root", str(tmp_path)])
    assert not (tmp_path / "artifacts" / "etudes" / "papers" / "rollback_lane").exists()


def test_next_steps_write_is_atomic(tmp_path, monkeypatch):
    mod = _load("next_steps_t1", "scripts/next_steps.py")
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "op": "open",
                "id": "i1",
                "kind": "replication",
                "lesson": "l",
                "falsifier": "f",
                "value": "conditional",
                "hours": 1.0,
                "hours_basis": "pilot",
                "forecast": 0.5,
                "unblocks": [],
                "waits_for": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "next_steps.json"
    calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    rc = mod.main(["--write", "--ledger", str(ledger), "--out", str(out)])
    assert rc == 0
    assert len(calls) == 1 and calls[0][1] == out


def test_benchmark_jaxfne_guard_and_atomic_write():
    src = (REPO / "scripts" / "benchmark_jaxfne.py").read_text(encoding="utf-8")
    assert 'assert "site-packages"' not in src
    assert "raise RuntimeError(" in src
    assert 'encoding="utf-8"' in src
    assert "os.replace" in src
