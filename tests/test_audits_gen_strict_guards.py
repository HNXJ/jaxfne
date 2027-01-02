"""Regression tests for strict JSON, timeouts, atomic writes, and path guards in audit/generator scripts."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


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
