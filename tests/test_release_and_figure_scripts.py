"""Tests of release and figure scripts, merged from 6 files; each part starts with its old file name."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import stat
import subprocess
import sys
import tarfile
import warnings
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from scripts import build_g0_latex as g0
from scripts import build_release_manifest as brm
from scripts.release import assert_release_freeze as arf
from scripts.release import reconcile_release_target as rrt
from scripts.release import validate_release_artifacts as vra
from scripts.run_test_gate import ATTESTATION_SCHEMA, GATE_CHECK_FAMILIES, RELEASE_CI_GATE_FAMILIES

# --- build_g0_latex ---
# Unit tests for fail-closed checks in ``scripts/build_g0_latex.py``.


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(path: Path, doc: dict) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _valid_fixture(tmp_path: Path):
    root = tmp_path / "repo"
    latex_dir = root / "artifacts" / "g0_latex"
    (latex_dir / "figures").mkdir(parents=True)
    in_bytes = b"input-data"
    (root / "in.json").write_bytes(in_bytes)
    fig_bytes = b"%PDF-1.4\n"
    (latex_dir / "figures" / "fig1.pdf").write_bytes(fig_bytes)
    manifest = {
        "inputs": {"in.json": _sha256(in_bytes)},
        "figures": {
            "fig1.pdf": {
                "path": "artifacts/g0_latex/figures/fig1.pdf",
                "bytes": len(fig_bytes),
                "sha256": _sha256(fig_bytes),
            }
        },
    }
    return root, latex_dir, manifest


@pytest.mark.parametrize("payload", [
    '{"inputs": NaN, "figures": {}}',
    '{"inputs": Infinity, "figures": {}}',
    '{"inputs": -Infinity, "figures": {}}',
    '{"inputs": {"a": "1", "a": "2"}, "figures": {}}',
    '[]',
])
def test_verify_figure_manifest_rejects_non_strict_json(tmp_path, payload):
    m = tmp_path / "manifest.json"
    m.write_text(payload, encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        g0.verify_figure_manifest(m)


def test_verify_figure_manifest_enforces_containment_and_rejects_bool_bytes(tmp_path, monkeypatch):
    root, latex_dir, manifest = _valid_fixture(tmp_path)
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"secret")
    (root / "sym_in.json").symlink_to(outside)
    (latex_dir / "figures" / "sym_fig.pdf").symlink_to(outside)
    monkeypatch.setattr(g0, "REPO_ROOT", root)

    mp = _write_manifest(tmp_path / "m.json", manifest)
    g0.verify_figure_manifest(mp)

    bad_inputs = [
        "../outside.pdf",
        str(outside),
        "in\x00.json",
        "sym_in.json",
    ]
    for bad in bad_inputs:
        doc = {"inputs": {bad: _sha256(b"secret")}, "figures": manifest["figures"]}
        with pytest.raises(RuntimeError):
            g0.verify_figure_manifest(_write_manifest(mp, doc))

    bad_fig_paths = [
        "../outside.pdf",
        str(outside),
        "fig\x00.pdf",
        "artifacts/g0_latex/figures/sym_fig.pdf",
    ]
    for bad in bad_fig_paths:
        doc = {
            "inputs": manifest["inputs"],
            "figures": {"f": {"path": bad, "bytes": 6, "sha256": _sha256(b"secret")}},
        }
        with pytest.raises(RuntimeError):
            g0.verify_figure_manifest(_write_manifest(mp, doc))

    for bad_bytes in (True, False, -1, 1.5, "9"):
        doc = {
            "inputs": manifest["inputs"],
            "figures": {
                "fig1.pdf": {
                    "path": "artifacts/g0_latex/figures/fig1.pdf",
                    "bytes": bad_bytes,
                    "sha256": manifest["figures"]["fig1.pdf"]["sha256"],
                }
            },
        }
        with pytest.raises(RuntimeError):
            g0.verify_figure_manifest(_write_manifest(mp, doc))


def test_run_passes_utf8_encoding(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(g0.subprocess, "run", fake_run)
    g0._run(["echo", "hi"], cwd=tmp_path)
    assert seen.get("encoding") == "utf-8"


@pytest.mark.parametrize("line", [
    "LaTeX Warning: Rerun to get cross-references right.",
    "Missing character: There is no x in font cmr10!",
    "LaTeX Warning: Label `sec:a' multiply-defined.",
])
def test_bad_latex_patterns_catch_new_warnings(line):
    assert any(re.search(pat, line) for pat in g0.BAD_LATEX_PATTERNS)


def test_check_static_skips_comments_and_enforces_includegraphics_containment(tmp_path, monkeypatch):
    root, latex_dir, manifest = _valid_fixture(tmp_path)
    mp = _write_manifest(latex_dir / "figures" / "g0_figure_manifest.json", manifest)
    (latex_dir / "refs.bib").write_text("@article{k1, title={T}}\n", encoding="utf-8")
    tex = latex_dir / "main.tex"
    tex.write_text(
        "\\documentclass{article}\n"
        "% \\includegraphics{../missing_commented.pdf}\n"
        "50\\% done \\includegraphics{figures/fig1.pdf} % \\includegraphics{/etc/passwd}\n"
        "line break\\\\% \\includegraphics{../../nope.pdf}\n"
        "\\cite{k1}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(g0, "REPO_ROOT", root)
    monkeypatch.setattr(g0, "LATEX_DIR", latex_dir)
    monkeypatch.setattr(g0, "MANIFEST_PATH", mp)

    assert g0.check_static_manuscript() == (1, 1)

    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"%PDF")
    (latex_dir / "figures" / "esc.pdf").symlink_to(outside)

    for bad_inc in ("../outside.pdf", str(outside), "figures/bad\x00.pdf", "figures/esc"):
        tex.write_text(f"\\includegraphics{{{bad_inc}}}\n", encoding="utf-8")
        with pytest.raises(RuntimeError):
            g0.check_static_manuscript()


# --- build_release_manifest ---
# Unit tests for scripts/build_release_manifest.py fail-closed checks.
REPO = Path(__file__).resolve().parents[1]


def _head_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _make_wheel(dist: Path, name: str, version: str, generator: str = "hatchling 1.33.0") -> Path:
    path = dist / f"{name}-{version}-py3-none-any.whl"
    dist_info = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{dist_info}/WHEEL", f"Wheel-Version: 1.0\nGenerator: {generator}\n")
        zf.writestr(f"{dist_info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    return path


def _make_sdist(dist: Path, name: str, version: str) -> Path:
    path = dist / f"{name}-{version}.tar.gz"
    with tarfile.open(path, "w:gz"):
        pass
    return path


def _sha256_build_release_manifest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_valid_bundle(tmp_path: Path, version: str = "0.5.20") -> tuple[Path, Path, dict]:
    dist = tmp_path / "dist"
    dist.mkdir()
    whl = _make_wheel(dist, "jaxfne", version)
    sdist = _make_sdist(dist, "jaxfne", version)
    sha = _head_sha()
    manifest = brm.build(dist, sha, "https://example.invalid/run/1")
    manifest_path = dist / "RELEASE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert whl.is_file() and sdist.is_file()
    return dist, manifest_path, manifest


def test_git_uses_utf8_encoding(monkeypatch):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(args[0], 0, stdout="deadbeef\n", stderr="")

    monkeypatch.setattr(brm.subprocess, "run", fake_run)
    assert brm._git("rev-parse", "HEAD") == "deadbeef"
    assert calls and calls[0].get("encoding") == "utf-8"


@pytest.mark.parametrize("bad_sha", ["", "HEAD", "abc123", "0" * 39, "0" * 41, "g" * 40, "A" * 40])
def test_build_rejects_invalid_source_sha(tmp_path, bad_sha):
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_wheel(dist, "jaxfne", "0.5.20")
    _make_sdist(dist, "jaxfne", "0.5.20")
    with pytest.raises(SystemExit):
        brm.build(dist, bad_sha, None)


def test_build_fails_closed_when_tree_sha_lookup_fails(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_wheel(dist, "jaxfne", "0.5.20")
    _make_sdist(dist, "jaxfne", "0.5.20")
    missing_sha = "0" * 40
    with pytest.raises(SystemExit):
        brm.build(dist, missing_sha, None)


@pytest.mark.parametrize(
    ("declared_version", "artifact_version"),
    [("0.5.2", "0.5.20"), ("0.5.20", "0.5.2"), ("0.5.20", "0.5.200")],
)
def test_build_rejects_version_prefix_collision(tmp_path, monkeypatch, declared_version, artifact_version):
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    (fake_root / "pyproject.toml").write_text(
        f'[build-system]\nrequires = ["hatchling==1.33.0"]\n\n'
        f'[project]\nname = "jaxfne"\nversion = "{declared_version}"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_wheel(dist, "jaxfne", artifact_version)
    _make_sdist(dist, "jaxfne", artifact_version)
    monkeypatch.setattr(brm, "ROOT", fake_root)
    monkeypatch.setattr(brm, "_git", lambda *args: _head_sha())
    with pytest.raises(SystemExit):
        brm.build(dist, _head_sha(), None)


def test_verify_accepts_valid_manifest_and_artifacts(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    assert brm.verify(manifest_path, dist) == 0


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"\xff\xfe",
        b"{not json",
        b'{"a": NaN}',
        b'{"a": Infinity}',
        b'{"a": -Infinity}',
        b'{"schema": "jaxfne.release_manifest/1", "schema": "jaxfne.release_manifest/1"}',
        b"[]",
        b"null",
    ],
)
def test_verify_rejects_malformed_and_strict_json(tmp_path, raw_bytes):
    dist = tmp_path / "dist"
    dist.mkdir()
    manifest_path = dist / "RELEASE_MANIFEST.json"
    manifest_path.write_bytes(raw_bytes)
    assert brm.verify(manifest_path, dist) == 1


@pytest.mark.parametrize(
    "missing_key",
    ["schema", "version", "source_sha", "source_tree_sha", "build_backend", "python_support", "wheel", "sdist"],
)
def test_verify_rejects_missing_required_keys(tmp_path, missing_key):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    del manifest[missing_key]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1


@pytest.mark.parametrize(
    "bad_name",
    ["", ".", "..", "../evil.whl", "sub/a.whl", "sub\\a.whl", "a\x00.whl", "/abs/a.whl"],
)
def test_verify_rejects_path_traversal_filenames(tmp_path, capsys, bad_name):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    if bad_name == "../evil.whl":
        evil = tmp_path / "evil.whl"
        evil.write_bytes(b"escaped")
        manifest["wheel"]["size_bytes"] = evil.stat().st_size
        manifest["wheel"]["sha256"] = _sha256_build_release_manifest(evil)
    manifest["wheel"]["filename"] = bad_name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1
    assert "plain basename" in capsys.readouterr().err


def test_verify_rejects_symlink_manifest_and_artifact(tmp_path):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)

    # Symlink manifest
    link_manifest = tmp_path / "link_manifest.json"
    link_manifest.symlink_to(manifest_path)
    assert brm.verify(link_manifest, dist) == 1

    # Symlink wheel inside dist pointing to real file outside dist
    wheel_name = manifest["wheel"]["filename"]
    real_wheel = tmp_path / wheel_name
    (dist / wheel_name).replace(real_wheel)
    (dist / wheel_name).symlink_to(real_wheel)
    assert brm.verify(manifest_path, dist) == 1


def test_verify_rejects_subdir_and_broken_symlink_in_dist(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    (dist / "subdir").mkdir()
    assert brm.verify(manifest_path, dist) == 1
    (dist / "subdir").rmdir()

    (dist / "broken.whl").symlink_to(tmp_path / "does_not_exist.whl")
    assert brm.verify(manifest_path, dist) == 1


def test_verify_does_not_exempt_unattested_file_when_manifest_outside_dist(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    outside_manifest = tmp_path / "RELEASE_MANIFEST.json"
    outside_manifest.write_bytes(manifest_path.read_bytes())
    # Leave dist/RELEASE_MANIFEST.json in place: it is now an unattested file in dist/.
    assert brm.verify(outside_manifest, dist) == 1


def test_verify_rejects_bool_size_bytes(tmp_path):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    wheel_path = dist / manifest["wheel"]["filename"]
    wheel_path.write_bytes(b"x")
    manifest["wheel"]["size_bytes"] = True
    manifest["wheel"]["sha256"] = _sha256_build_release_manifest(wheel_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1


def test_verify_size_mismatch_does_not_print_ok(tmp_path, capsys):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    manifest["wheel"]["size_bytes"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1
    captured = capsys.readouterr()
    assert "OK  wheel" not in captured.out


def test_verify_rejects_duplicate_wheel_and_sdist_filenames(tmp_path):
    dist, manifest_path, manifest = _make_valid_bundle(tmp_path)
    manifest["sdist"] = dict(manifest["wheel"])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert brm.verify(manifest_path, dist) == 1


def test_verify_rejects_missing_or_symlink_dist(tmp_path):
    dist, manifest_path, _ = _make_valid_bundle(tmp_path)
    assert brm.verify(manifest_path, tmp_path / "nonexistent") == 1
    link_dist = tmp_path / "link_dist"
    link_dist.symlink_to(dist)
    assert brm.verify(manifest_path, link_dist) == 1


def test_main_rejects_nan_and_writes_lf(tmp_path, monkeypatch):
    out_path = tmp_path / "manifest.json"
    monkeypatch.setattr(brm, "build", lambda dist, sha, url: {"bad": float("nan")})
    with pytest.raises(ValueError):
        brm.main(["--dist", str(tmp_path), "--source-sha", _head_sha(), "--out", str(out_path)])
    assert not out_path.exists()

    monkeypatch.setattr(brm, "build", lambda dist, sha, url: {"ok": 1})
    assert brm.main(["--dist", str(tmp_path), "--source-sha", _head_sha(), "--out", str(out_path)]) == 0
    assert b"\r\n" not in out_path.read_bytes()


# --- evidence_figures_guards ---
# Fail-closed regression guards for scripts/evidence_figures/ validators.
REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "scripts" / "evidence_figures"


def _load_script(module_name: str, filename: str):
    if str(EVIDENCE_DIR) not in sys.path:
        sys.path.insert(0, str(EVIDENCE_DIR))
    path = EVIDENCE_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_figure_common_finite_array_rejects_none_scalars_and_nonfinite_lists():
    fc = _load_script("_test_fc", "_figure_common.py")
    assert fc._finite_array(None) is False
    assert fc._finite_array(float("nan")) is False
    assert fc._finite_array(float("inf")) is False
    assert fc._finite_array(float("-inf")) is False
    assert fc._finite_array([1.0, float("nan")]) is False
    assert fc._finite_array([1.0, float("inf")]) is False
    assert fc._finite_array([1.0, 2.0, 3.0]) is True
    assert fc._finite_array(np.array([1.0, -2.5], dtype=np.float32)) is True
    assert fc._finite_array(np.array([True, False], dtype=bool)) is True
    assert fc._finite_array(np.array([1.0, np.nan])) is False
    assert fc._finite_array("not_numeric") is False


def test_figure_common_read_json_if_exists_strict_and_raises_on_corrupt(tmp_path):
    fc = _load_script("_test_fc", "_figure_common.py")
    assert fc._read_json_if_exists(tmp_path / "missing.json") is None

    for name, raw in (
        ("corrupt.json", "{not valid json"),
        ("nan.json", '{"x": NaN}'),
        ("inf.json", '{"x": Infinity}'),
        ("dup.json", '{"a": 1, "a": 2}'),
    ):
        p = tmp_path / name
        p.write_text(raw, encoding="utf-8")
        with pytest.raises((json.JSONDecodeError, ValueError)):
            fc._read_json_if_exists(p)

    good = tmp_path / "good.json"
    good.write_text('{"a": 1, "b": 2.5}', encoding="utf-8")
    assert fc._read_json_if_exists(good) == {"a": 1, "b": 2.5}


def test_figure_common_repo_guard_works_under_python_O():
    env = {"PYTHONPATH": str(REPO_ROOT), "JAX_PLATFORMS": "cpu"}
    res = subprocess.run(
        [sys.executable, "-O", str(EVIDENCE_DIR / "_figure_common.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    # Confirm no bare module-level assert remains in key scripts.
    for fname in (
        "_figure_common.py",
        "ed01_api_stability_snapshot.py",
        "ed02_json_schema_validation.py",
        "ed06_benchmark_scaling_tables.py",
        "ed07_probe_operator_contracts.py",
    ):
        text = (EVIDENCE_DIR / fname).read_text(encoding="utf-8")
        assert '\nassert "site-packages"' not in text, f"{fname} still uses module-level assert"


def test_ed02_message_hint_not_vacuous_and_checks_all_warnings(monkeypatch):
    ed02 = _load_script("_test_ed02", "ed02_json_schema_validation.py")

    # Case 1: expected hint non-empty, no warning emitted -> must FAIL (not vacuously pass).
    monkeypatch.setattr(
        ed02,
        "VALIDATION_FIXTURES",
        [("no_warn_fixture", ed02._MINIMAL_TENSOR_DICT, True, "declares schema_version=")],
    )
    monkeypatch.setattr(ed02.jtfne, "load", lambda _p: object())
    rows = ed02.run_validation_fixtures()
    assert len(rows) == 1
    assert rows[0]["fixture_pass"] is False

    # Case 2: hint appears in 3rd warning (past caught[:2]) -> must PASS.
    def _load_three_warnings(_p):
        warnings.warn("first unrelated warning", UserWarning)
        warnings.warn("second unrelated warning", UserWarning)
        warnings.warn("declares schema_version=future", UserWarning)
        return object()

    monkeypatch.setattr(ed02.jtfne, "load", _load_three_warnings)
    rows = ed02.run_validation_fixtures()
    assert len(rows) == 1
    assert rows[0]["fixture_pass"] is True

    # Case 3: default valid_minimal fixture still passes without warning.
    monkeypatch.undo()
    default_rows = ed02.run_validation_fixtures()
    assert all(r["fixture_pass"] for r in default_rows), default_rows


def test_ed03_smoke_failure_clears_receipt_and_rejects_escape(tmp_path, monkeypatch):
    ed03 = _load_script("_test_ed03", "ed03_notebook_execution_receipts.py")
    nb_rel = ed03.SMOKE_NOTEBOOKS[0]
    nb_path = REPO_ROOT / nb_rel
    if not nb_path.is_file():
        pytest.skip(f"smoke notebook missing: {nb_rel}")

    def _boom(_path, *, timeout_s=300):
        raise RuntimeError("smoke exploded")

    monkeypatch.setattr(ed03, "_execute_notebook_smoke", _boom)
    row = ed03._build_notebook_row(
        nb_path,
        prior_ed03={
            nb_rel: {
                "source": "prior_receipt",
                "mode": "full",
                "execution_status": "pass",
                "artifact_receipt_path": "outside_sentinel.json",
            }
        },
        prior_aggregate={},
        run_smoke=True,
    )
    assert row["execution_status"] == "fail"
    assert row["source"] == "smoke_executed"
    assert row["artifact_receipt_path"] is None

    # Direct call to _write_smoke_receipts must refuse paths escaping smoke_dir.
    sentinel = tmp_path / "escaped.json"
    monkeypatch.setattr(ed03, "repo_root", lambda: tmp_path)
    with pytest.raises(ValueError, match="smoke_dir"):
        ed03._write_smoke_receipts(
            [
                {
                    "notebook_path": nb_rel,
                    "source": "smoke_executed",
                    "mode": "smoke",
                    "execution_status": "fail",
                    "error_count": 1,
                    "artifact_receipt_path": "escaped.json",
                }
            ]
        )
    assert not sentinel.exists()


def test_ed03_load_nb_strict_json(tmp_path):
    ed03 = _load_script("_test_ed03", "ed03_notebook_execution_receipts.py")
    for raw in ('{"cells": [], "x": NaN}', '{"cells": [], "cells": []}'):
        p = tmp_path / "bad.ipynb"
        p.write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            ed03._load_nb(p)


def test_ed03_main_returns_nonzero_when_status_fail(tmp_path, monkeypatch):
    ed03 = _load_script("_test_ed03", "ed03_notebook_execution_receipts.py")
    nb_path = tmp_path / "artifacts" / "tutorials" / "dummy.ipynb"
    nb_path.parent.mkdir(parents=True)
    nb_path.write_text('{"cells": []}', encoding="utf-8")

    monkeypatch.setattr(ed03, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(ed03, "FIGURE_PATH", tmp_path / "artifacts" / "_temp" / "figures" / "evidence" / "ed03.png")
    monkeypatch.setattr(ed03, "RECEIPT_JSON_PATH", tmp_path / "artifacts" / "_temp" / "outputs" / "evidence" / "ed03.json")
    monkeypatch.setattr(ed03, "AGGREGATE_RECEIPT_PATH", tmp_path / "artifacts" / "_temp" / "outputs" / "evidence" / "agg.json")
    monkeypatch.setattr(
        ed03,
        "_build_notebook_row",
        lambda *_a, **_kw: {
            "notebook_path": "artifacts/tutorials/dummy.ipynb",
            "mode": "smoke",
            "execution_status": "fail",
            "cell_count": 0,
            "code_cell_count": 0,
            "error_count": 1,
            "artifact_receipt_path": None,
            "last_verified_sha": "deadbeef",
            "last_verified_at_utc": "2026-01-01T00:00:00Z",
            "ci_execution_test": None,
            "has_jaxfne_import": False,
            "source": "smoke_executed",
        },
    )
    monkeypatch.setattr(ed03, "draw_figure", lambda *_a, **_kw: None)
    monkeypatch.setattr(ed03, "save_figure_manifest", lambda **_kw: {"figure_id": "ed03"})
    monkeypatch.setattr(ed03, "sha256_file", lambda _p: "0" * 64)
    monkeypatch.setattr(sys, "argv", ["ed03_notebook_execution_receipts.py"])

    assert ed03.main() == 1


def test_ed05_does_not_overwrite_mismatched_manifest_and_blocks_escape(tmp_path, monkeypatch):
    ed05 = _load_script("_test_ed05", "ed05_manifest_hashes.py")
    png = tmp_path / "fig01.png"
    png.write_bytes(b"png-data")
    script = tmp_path / "scripts" / "fig01.py"
    script.parent.mkdir(parents=True)
    script.write_text("# fig\n", encoding="utf-8")
    manifest = tmp_path / "fig01_manifest.json"
    original = '{"sha256": "0000000000000000000000000000000000000000000000000000000000000000"}\n'
    manifest.write_text(original, encoding="utf-8")

    monkeypatch.setattr(ed05, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(ed05, "manifest_path_for", lambda _p: manifest)

    data, synthesized = ed05._ensure_figure_manifest(
        figure_id="fig01",
        title="t",
        png_path=png,
        script_path=script,
        synthesize_if_missing=True,
    )
    assert synthesized is False
    assert manifest.read_text(encoding="utf-8") == original
    assert data["sha256"] == "0" * 64

    # Strict JSON check rejects NaN / duplicates.
    bad = tmp_path / "bad.json"
    for raw in ('{"x": NaN}', '{"x": 1, "x": 2}'):
        bad.write_text(raw, encoding="utf-8")
        assert ed05._json_strict_ok(bad) is False

    # Path traversal rejected in checklist and metadata entries.
    with pytest.raises(ValueError, match="escapes"):
        ed05._audit_figure_entry(
            artifact_group="main_figure",
            entry={"id": "x", "figure_path": "../outside.png"},
            synthesize_manifests=False,
        )
    with pytest.raises(ValueError, match="escapes"):
        ed05._audit_metadata_entry(
            {
                "artifact_group": "evidence_metadata",
                "artifact_id": "x",
                "label": "x",
                "path": "../outside.json",
                "kind": "json",
            }
        )


def test_ed05_main_defaults_to_synthesize_false(monkeypatch):
    ed05 = _load_script("_test_ed05", "ed05_manifest_hashes.py")
    seen: list[bool] = []

    def _fake_build(*, synthesize_manifests: bool):
        seen.append(synthesize_manifests)
        return [], {}

    monkeypatch.setattr(ed05, "build_audit_rows", _fake_build)
    monkeypatch.setattr(ed05, "_validate_rows", lambda _rows: ["stop_after_capture"])
    with pytest.raises(RuntimeError, match="stop_after_capture"):
        ed05.main()
    assert seen == [False]


def test_ed07_json_strict_ok_rejects_nan_and_inf():
    ed07 = _load_script("_test_ed07", "ed07_probe_operator_contracts.py")
    assert ed07._json_strict_ok({"ok": 1.5, "arr": np.array([1.0, 2.0])}) is True
    for bad in (
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": float("-inf")},
        {"x": np.float32("nan")},
        {"x": np.array([1.0, np.inf])},
        {"nested": [1, {"y": -np.inf}]},
    ):
        assert ed07._json_strict_ok(bad) is False, f"expected False for {bad!r}"


def test_ed10_validates_final_body_and_laziness_uses_json_and_blocks_mpl_optax(monkeypatch):
    ed10 = _load_script("_test_ed10", "ed10_release_archive_receipt.py")

    # Forbidden list includes matplotlib and optax.
    calls: list[dict] = []

    class _FakeProc:
        def __init__(self, stdout: str, rc: int = 0):
            self.stdout = stdout
            self.stderr = ""
            self.returncode = rc

    def _fake_run(cmd, **kwargs):
        calls.append({"cmd": cmd, **kwargs})
        script = cmd[2]
        assert "matplotlib" in script
        assert "optax" in script
        return _FakeProc(json.dumps({"version": "9.9.9", "optional_loaded": ["matplotlib"]}))

    monkeypatch.setattr(ed10.subprocess, "run", _fake_run)
    smoke = ed10._root_import_laziness_smoke()
    assert smoke["gate_outcome"] == "fail"
    assert smoke["optional_loaded"] == ["matplotlib"]
    assert smoke["jaxfne_version"] == "9.9.9"
    assert calls[0].get("encoding") == "utf-8"
    assert calls[0].get("timeout") == 120

    # Second build_receipt_body() result MUST be validated before writing receipt.
    build_count = 0

    def _fake_build():
        nonlocal build_count
        build_count += 1
        return {
            "root_import_laziness": {"gate_outcome": "pass" if build_count == 1 else "fail"},
            "mkdocs_strict_build": {"gate_outcome": "pass"},
            "release_action_taken": False,
            "tag_action_taken": False,
            "archive_action_taken": False,
        }

    wrote = []
    monkeypatch.setattr(ed10, "build_receipt_body", _fake_build)
    monkeypatch.setattr(ed10, "draw_figure", lambda _b: None)
    monkeypatch.setattr(ed10, "write_json_strict", lambda *_a: wrote.append(True))
    with pytest.raises(RuntimeError, match="root import laziness"):
        ed10.main()
    assert build_count == 2
    assert wrote == []


def test_ed04_ed09_subprocess_encoding_and_timeout(monkeypatch):
    ed04 = _load_script("_test_ed04", "ed04_optional_dependency_laziness.py")
    ed09 = _load_script("_test_ed09", "ed09_failure_modes_and_nulls.py")
    seen: list[dict] = []

    class _FakeProc:
        returncode = 0
        stdout = '{"ok": true}\n'
        stderr = ""

    def _fake_run(_cmd, **kwargs):
        seen.append(kwargs)
        return _FakeProc()

    monkeypatch.setattr(ed04.subprocess, "run", _fake_run)
    assert ed04._run_subprocess_json("print(1)") == {"ok": True}
    assert seen[-1].get("encoding") == "utf-8"
    assert seen[-1].get("timeout") == 120

    # Reject NaN from subprocess JSON.
    _FakeProc.stdout = '{"ok": NaN}\n'
    with pytest.raises(ValueError):
        ed04._run_subprocess_json("print(1)")

    _FakeProc.stdout = "1 passed\n"
    monkeypatch.setattr(ed09.subprocess, "run", _fake_run)
    res = ed09._run_pytest_file("tests/test_public_docs_hygiene.py")
    assert res["gate_outcome"] == "pass"
    assert seen[-1].get("encoding") == "utf-8"
    assert seen[-1].get("timeout") == 120


def test_fig04_fig05_fig06_no_module_level_assert():
    for fname in (
        "fig04_minimal_install_run.py",
        "fig05_runtime_scaling.py",
        "fig06_readout_family_panel.py",
    ):
        text = (EVIDENCE_DIR / fname).read_text(encoding="utf-8")
        assert '\nassert "site-packages"' not in text, f"{fname} still uses module-level assert"


def test_fig04_run_smoke_fails_closed(monkeypatch):
    fig04 = _load_script("_test_fig04", "fig04_minimal_install_run.py")

    class _FakeSignals:
        V_m = np.zeros((4, 2), dtype=np.float32)
        spikes = np.zeros((4, 2), dtype=np.float32)

    def _make_model(readout, manifest):
        class _FakeModel:
            def simulate(self, _sim):
                return _FakeSignals()

            def probe(self, _signals, modes=None):
                return readout

            def manifest(self, _signals, _readout):
                return manifest

        return _FakeModel()

    base_readout = {
        "spikes": np.zeros((4, 2), dtype=np.float32),
        "V_m": np.zeros((4, 2), dtype=np.float32),
        "CSD": np.zeros((4, 3), dtype=np.float32),
        "csd_proxy": np.zeros((4, 3), dtype=np.float32),
        "LFP": np.zeros((4, 3), dtype=np.float32),
        "lfp_proxy": np.zeros((4, 3), dtype=np.float32),
    }
    base_manifest = {"source_field_status": {"physical_amplitude_calibrated": False}}

    # Missing readout key must raise RuntimeError.
    missing_ro = dict(base_readout)
    del missing_ro["CSD"]
    monkeypatch.setattr(fig04.jtfne, "construct", lambda _cfg: _make_model(missing_ro, base_manifest))
    with pytest.raises(RuntimeError, match="CSD"):
        fig04.run_smoke()

    # Non-finite readout must raise RuntimeError.
    nan_ro = dict(base_readout)
    nan_ro["LFP"] = np.array([[0.0, np.nan]], dtype=np.float32)
    monkeypatch.setattr(fig04.jtfne, "construct", lambda _cfg: _make_model(nan_ro, base_manifest))
    with pytest.raises(RuntimeError, match="LFP"):
        fig04.run_smoke()

    # Missing / None / True physical_amplitude_calibrated must raise RuntimeError.
    for bad_manifest in (
        {},
        {"source_field_status": {}},
        {"source_field_status": {"physical_amplitude_calibrated": None}},
        {"source_field_status": {"physical_amplitude_calibrated": True}},
    ):
        monkeypatch.setattr(fig04.jtfne, "construct", lambda _cfg, m=bad_manifest: _make_model(base_readout, m))
        with pytest.raises(RuntimeError, match="physical_amplitude_calibrated|source_field_status"):
            fig04.run_smoke()


def test_fig05_scaling_grid_rejects_missing_or_1d_csd(monkeypatch):
    fig05 = _load_script("_test_fig05", "fig05_runtime_scaling.py")
    monkeypatch.setattr(fig05, "N_NEURONS_GRID", (8,))
    monkeypatch.setattr(fig05, "N_CONTACTS_GRID", (4,))
    monkeypatch.setattr(fig05, "SEEDS_GRID", (0,))

    class _FakeSignals:
        V_m = np.zeros((4, 8), dtype=np.float32)
        spikes = np.zeros((4, 8), dtype=np.float32)

    for bad_csd in (None, np.zeros((4,), dtype=np.float32)):
        class _FakeModel:
            def simulate(self, _sim):
                return _FakeSignals()

            def probe(self, _signals, modes=None):
                return {"CSD": bad_csd} if bad_csd is not None else {}

        monkeypatch.setattr(fig05.jtfne, "construct", lambda _cfg: _FakeModel())
        with pytest.raises(RuntimeError, match="CSD"):
            fig05.run_scaling_grid()


def test_fig06_fail_closed_receipts_and_plot_trace(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig06 = _load_script("_test_fig06", "fig06_readout_family_panel.py")

    class _FakeReadout:
        def __init__(self, data, report):
            self.data = data
            self.report = report

    class _FakeSignals:
        time_ms = np.arange(5, dtype=np.float32)

    class _FakeModel:
        def simulate(self, _sim):
            return _FakeSignals()

    # Missing READOUT_ORDER family must fail closed in main().
    monkeypatch.setattr(fig06.jtfne, "construct", lambda _cfg: _FakeModel())
    monkeypatch.setattr(fig06, "collect_readouts", lambda _sig: {"spk": _FakeReadout(np.zeros((5, 2)), {"physical_amplitude_calibrated": False})})
    with pytest.raises(RuntimeError, match="Missing"):
        fig06.main()

    # Missing/None physical_amplitude_calibrated must fail closed in main().
    def _all_none_cal(_sig):
        return {
            name: _FakeReadout(np.zeros((5, 2)), {"physical_amplitude_calibrated": None})
            for name in fig06.READOUT_ORDER
        }

    monkeypatch.setattr(fig06, "collect_readouts", _all_none_cal)
    with pytest.raises(RuntimeError, match="physical_amplitude_calibrated"):
        fig06.main()

    # draw_figure must not raise StopIteration when a readout and its receipt are missing.
    monkeypatch.setattr(fig06, "save_matplotlib_figure", lambda fig, *_a, **_kw: plt.close(fig))
    fig06.draw_figure({}, [], np.arange(5, dtype=np.float32))

    # _plot_trace must handle empty arrays and ndim > 2 without crashing.
    fig, axes = plt.subplots(1, 3)
    try:
        fig06._plot_trace(axes[0], "vm", np.zeros((0, 2)), np.arange(5, dtype=np.float32))
        fig06._plot_trace(axes[1], "vm", np.ones((2, 3, 4)), np.arange(5, dtype=np.float32))
        fig06._plot_trace(axes[2], "vm", np.array([1.0]), np.arange(1, dtype=np.float32))
    finally:
        plt.close(fig)


def test_fig07_strict_json_no_circular_overwrite_and_match_labels(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig07 = _load_script("_test_fig07", "fig07_reproducibility_artifacts.py")

    # _manifest_entry must reject NaN, duplicate keys, and non-dict JSON.
    manifest_dir = tmp_path / "artifacts" / "_temp" / "outputs" / "evidence"
    manifest_dir.mkdir(parents=True)
    mpath = manifest_dir / "fig04_minimal_install_run_manifest.json"
    for bad_raw in ('{"sha256": NaN}', '{"a": 1, "a": 2}', '["not", "a", "dict"]'):
        mpath.write_text(bad_raw, encoding="utf-8")
        with pytest.raises(ValueError):
            fig07._manifest_entry(tmp_path, "fig04_minimal_install_run.png")

    # build_reproducibility_chain must NOT overwrite manifest_figure_sha256 for fig07.
    monkeypatch.setattr(fig07, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(fig07, "repo_sha", lambda: "a" * 40)
    monkeypatch.setattr(fig07, "evidence_checklist_path", lambda: tmp_path / "checklist.json")
    monkeypatch.setattr(
        fig07,
        "_manifest_entry",
        lambda _root, _name: {
            "path": "artifacts/_temp/outputs/evidence/fig07_reproducibility_artifacts_manifest.json",
            "sha256": "b" * 64,
            "figure_sha256": "c" * 64,
            "figure_id": "fig07",
        },
    )
    inv = {
        "repo_sha": "a" * 40,
        "summary": {"main_figures_present": 1, "main_figures_total": 1},
        "main_figures": [
            {
                "filename": "fig07_reproducibility_artifacts.png",
                "exists": True,
                "sha256": "d" * 64,
            }
        ],
    }
    chain = fig07.build_reproducibility_chain(inv, {"repo_sha": "a" * 40})
    row0 = chain["figure_rows"][0]
    assert row0["png_sha256"] == "d" * 64
    assert row0["manifest_figure_sha256"] == "c" * 64

    # draw_figure must NOT default match to "ok" when hashes are missing/invalid.
    captured_texts: list[str] = []

    def _capture_and_close(fig, *_a, **_kw):
        for ax in fig.axes:
            captured_texts.extend(t.get_text() for t in ax.texts)
        plt.close(fig)

    monkeypatch.setattr(fig07, "save_matplotlib_figure", _capture_and_close)
    chain_missing = {
        **chain,
        "figure_rows": [
            {
                "filename": "fig04_minimal_install_run.png",
                "exists": True,
                "generator_script": "scripts/evidence_figures/fig04_minimal_install_run.py",
                "png_sha256": "d" * 64,
                "manifest_path": "artifacts/_temp/outputs/evidence/fig04_minimal_install_run_manifest.json",
                "manifest_figure_sha256": None,
            },
            {
                "filename": "fig05_runtime_scaling.png",
                "exists": True,
                "generator_script": "scripts/evidence_figures/fig05_runtime_scaling.py",
                "png_sha256": None,
                "manifest_path": "artifacts/_temp/outputs/evidence/fig05_runtime_scaling_manifest.json",
                "manifest_figure_sha256": "d" * 64,
            },
            {
                "filename": "fig06_readout_family_panel.png",
                "exists": True,
                "generator_script": "scripts/evidence_figures/fig06_readout_family_panel.py",
                "png_sha256": "d" * 64,
                "manifest_path": "artifacts/_temp/outputs/evidence/fig06_readout_family_panel_manifest.json",
                "manifest_figure_sha256": 12345,
            },
        ],
    }
    fig07.draw_figure(chain_missing)
    assert "ok" not in captured_texts
    assert "missing" in captured_texts
    assert "invalid" in captured_texts

    # main() must reject NaN when writing inventory.json via write_json_strict.
    monkeypatch.setattr(fig07, "_load_checklist", lambda: {"repo_sha": "a" * 40})
    monkeypatch.setattr(fig07, "_load_inventory", lambda: {**inv, "bad_val": float("nan")})
    monkeypatch.setattr(fig07, "draw_figure", lambda _c: None)
    with pytest.raises(ValueError):
        fig07.main()


def test_evidence_manifest_repo_sha_timeout(monkeypatch):
    import jaxfne.vis.evidence_manifest as em

    seen: list[dict] = []

    def _timeout_run(_cmd, **kwargs):
        seen.append(kwargs)
        raise subprocess.TimeoutExpired(cmd=_cmd, timeout=kwargs.get("timeout", 60))

    monkeypatch.setattr(em.subprocess, "run", _timeout_run)
    assert em.repo_sha() == "unknown"
    assert seen[0].get("timeout") == 60


# --- pub_fig_builder_guards ---
# Red-first fail-closed guard tests for publication figure builders and supplement validators.
PUB_DIR = REPO / "scripts" / "publication_figures"


def _load(name: str, filename: str) -> ModuleType:
    if str(PUB_DIR) not in sys.path:
        sys.path.insert(0, str(PUB_DIR))
    path = PUB_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- 1. _pub_figure_common ---------------------------------------------------
def test_common_repo_sha_passes_timeout_encoding_and_handles_timeout(monkeypatch):
    common = _load("_pub_figure_common_guard_test", "_pub_figure_common.py")
    seen: dict[str, object] = {}

    def fake_check_output(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        raise subprocess.TimeoutExpired(cmd, timeout=60)

    monkeypatch.setattr(common.subprocess, "check_output", fake_check_output)
    assert common.repo_sha() == "unknown"
    assert seen["cmd"] == ["git", "rev-parse", "HEAD"]
    assert seen["kwargs"].get("timeout") == 60
    assert seen["kwargs"].get("encoding") == "utf-8"


@pytest.mark.parametrize("bad_file_expr", ["None", "'/tmp/site-packages/jaxfne/__init__.py'", "'/tmp/other/jaxfne/__init__.py'"])
def test_common_rejects_bad_jaxfne_file_under_optimize(tmp_path: Path, bad_file_expr: str):
    probe = tmp_path / "probe.py"
    probe.write_text(
        "\n".join([
            "import sys, types, pathlib, importlib.util",
            "fake = types.ModuleType('jaxfne')",
            f"fake.__file__ = {bad_file_expr}",
            "fake.__path__ = []",
            "vis = types.ModuleType('jaxfne.vis')",
            "vis.__path__ = []",
            "ev = types.ModuleType('jaxfne.vis.evidence_export')",
            "ev.save_matplotlib_evidence_figure = lambda *a, **k: ''",
            "sys.modules['jaxfne'] = fake",
            "sys.modules['jaxfne.vis'] = vis",
            "sys.modules['jaxfne.vis.evidence_export'] = ev",
            f"path = pathlib.Path({str(PUB_DIR / '_pub_figure_common.py')!r})",
            "spec = importlib.util.spec_from_file_location('_pfc_probe', path)",
            "mod = importlib.util.module_from_spec(spec)",
            "try:",
            "    spec.loader.exec_module(mod)",
            "except RuntimeError:",
            "    sys.exit(0)",
            "sys.exit(2)",
        ])
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-O", str(probe)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, f"rc={proc.returncode} stdout={proc.stdout} stderr={proc.stderr}"


# --- 2. fig_f2_geometry_containment ------------------------------------------
def test_f2_nan_position_counts_as_outside():
    f2 = _load("fig_f2_guard_test", "fig_f2_geometry_containment.py")
    expected = {
        "counts": {("H01", "L", "E"): 1},
        "boxes": {("H01", "L"): np.array([[-0.25, 0.25], [-0.25, 0.25], [0.0, 1.6]])},
        "sign_by_type": {"E": 1},
        "classes": {("H01", "E", "H01", "E"): 1},
    }
    realized = {
        "rows": [{"area": "H01", "layer": "L", "cell_type": "E"}],
        "positions": np.array([[np.nan, 0.0, 0.5]]),
        "pre": np.array([0]),
        "post": np.array([0]),
        "weight": np.array([1.0]),
        "column_height_mm": f2.COLUMN_HEIGHT_MM,
    }
    checks = f2.containment_checks(expected, realized)
    assert checks["positions"]["mismatches"] == 1


def test_f2_validate_receipt_rejects_non_strict_json(tmp_path: Path):
    f2 = _load("fig_f2_guard_test", "fig_f2_geometry_containment.py")
    bad = tmp_path / "bad_receipt.json"
    bad.write_text('{"at_id": "AT-10-N20", "x": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        f2.validate_receipt(bad)


def test_f2_draw_panel_c_propagates_nan_reach():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f2 = _load("fig_f2_guard_test", "fig_f2_geometry_containment.py")
    expected = {"areas": ["H01", "H02"]}
    realized = {
        "rows": [
            {"area": "H01", "layer": "L", "cell_type": "E"},
            {"area": "H02", "layer": "L", "cell_type": "E"},
        ],
        "positions": np.array([[0.0, 0.0, 0.5], [np.nan, 0.0, 0.5]]),
        "pre": np.array([0]),
        "post": np.array([1]),
        "weight": np.array([1.0]),
    }
    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError, match="NaN|Inf"):
            f2.draw_panel_c(ax, expected, realized)
    finally:
        plt.close(fig)


# --- 3. supplement -----------------------------------------------------------
def test_supplement_s12_rejects_empty_seeds_and_nan(tmp_path: Path):
    supp = _load("supplement_guard_test", "supplement.py")
    empty = {
        "seeds": [],
        "CONV": {"per_seed": {}},
        "R-E": {"z_hz": 3.0, "per_seed_z_hz": {}},
        "O-DROP": {"before_hz": 10.0, "ratio": 3.0},
        "verdict": "closes",
    }
    p_empty = tmp_path / "empty.json"
    p_empty.write_text(json.dumps(empty), encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        supp.write_s12(tmp_path / "out_empty", score_path=p_empty)

    p_nan = tmp_path / "nan.json"
    p_nan.write_text(
        '{"seeds":[4],"CONV":{"per_seed":{"4":{"b_hz_s":NaN,"se_hz_s":0.01}}},'
        '"R-E":{"z_hz":3.0,"per_seed_z_hz":{"4":3.0}},'
        '"O-DROP":{"before_hz":10.0,"ratio":3.0},"verdict":"closes"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-finite"):
        supp.write_s12(tmp_path / "out_nan", score_path=p_nan)

    p_zero_se = tmp_path / "zero_se.json"
    zero_se = {
        "seeds": [4],
        "CONV": {"per_seed": {"4": {"b_hz_s": 0.0, "se_hz_s": 0.0}}},
        "R-E": {"z_hz": 3.0, "per_seed_z_hz": {"4": 3.0}},
        "O-DROP": {"before_hz": 10.0, "ratio": 3.0},
        "verdict": "closes",
    }
    p_zero_se.write_text(json.dumps(zero_se), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        supp.write_s12(tmp_path / "out_zero_se", score_path=p_zero_se)


def test_supplement_s16_missing_c1_defaults_false(tmp_path: Path):
    supp = _load("supplement_guard_test", "supplement.py")
    payload = {
        "prereg": "test",
        "rows": [
            {"seed": i, "alive": True, "e2": 0.01, "e3": 0.001, "rate_hz_all": 20.0}
            for i in range(5)
        ],
        "controls": [],
        "verdict": "FAIL",
    }
    p = tmp_path / "s16.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    out_s16 = tmp_path / "out_s16"
    out_s16.mkdir()
    res = supp.write_s16(out_s16, score_path=p)
    assert res["verdict"] == "FAIL"
    out = json.loads((out_s16 / "S16_destexhe2009.json").read_text(encoding="utf-8"))
    assert out["C1"] is False


def test_supplement_s4_canonical_rejects_nan():
    supp = _load("supplement_guard_test", "supplement.py")
    with pytest.raises(ValueError, match="NaN|Out of range"):
        supp._s4_canonical({"x": float("nan")})


def test_supplement_main_fails_when_s4_fails(tmp_path: Path, monkeypatch):
    supp = _load("supplement_guard_test", "supplement.py")
    monkeypatch.setattr(supp, "write_s1", lambda out: {"rows": 1, "mapped": 1, "open": 0})
    monkeypatch.setattr(supp, "write_s2", lambda out: {"rows": 1, "checked": 1, "failed": 0})
    monkeypatch.setattr(supp, "write_s5", lambda out: [])
    monkeypatch.setattr(supp, "write_s12", lambda out: {"rows": 1, "verdict": "off"})
    monkeypatch.setattr(supp, "write_s13", lambda out: {"files": 1, "core_equal": 1, "verdict": "PASS"})
    monkeypatch.setattr(supp, "write_s14", lambda out: {"rows": 1, "passing": 1, "verdict": "PASS"})
    monkeypatch.setattr(supp, "write_s16", lambda out: {"seeds": 1, "passing": 1, "verdict": "PASS"})
    monkeypatch.setattr(
        supp, "write_s4", lambda out: {"neurons": 12, "expected_edges": 9, "edges": 9, "verdict": "FAIL"}
    )
    assert supp.main(["--out", str(tmp_path)]) == 1


@pytest.mark.parametrize("bad_json", ['{"a": NaN}', '{"a": 1, "a": 2}'])
def test_supplement_loaders_reject_non_strict_json(tmp_path: Path, bad_json: str):
    supp = _load("supplement_guard_test", "supplement.py")
    p = tmp_path / "bad.json"
    p.write_text(bad_json, encoding="utf-8")
    with pytest.raises(ValueError):
        supp.write_s13(tmp_path, v4_path=p, v5_path=p, r5_path=p)
    with pytest.raises(ValueError):
        supp.write_s14(tmp_path, score_path=p)
    with pytest.raises(ValueError):
        supp.write_s16(tmp_path, score_path=p)


# --- 4. fig05_protocol_c -----------------------------------------------------
@pytest.mark.parametrize(
    "bad_rel",
    ["", "a\x00b.json", "/etc/passwd", "../pyproject.toml", "artifacts/../../pyproject.toml"],
)
def test_fig05_load_json_rejects_traversal_and_bad_paths(bad_rel: str):
    fig05 = _load("fig05_guard_test", "fig05_protocol_c.py")
    with pytest.raises(ValueError):
        fig05._load_json(bad_rel)


def test_fig05_load_json_rejects_symlink_escape(tmp_path: Path, monkeypatch):
    fig05 = _load("fig05_guard_test", "fig05_protocol_c.py")
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text('{"ok": true}\n', encoding="utf-8")
    link = fake_root / "escape.json"
    link.symlink_to(outside)
    monkeypatch.setattr(fig05, "repo_root", lambda: fake_root)
    with pytest.raises(ValueError, match="escape"):
        fig05._load_json("escape.json")


def test_fig05_draw_panel_c_raises_runtime_error_on_mismatch(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import jaxfne.protocol_c.c3_execution as c3_exec_mod

    fig05 = _load("fig05_guard_test", "fig05_protocol_c.py")
    monkeypatch.setattr(
        c3_exec_mod,
        "replay_c3_cell",
        lambda cond, seed: {"row": {"estimator": {"classification": "WAVE"}}},
    )
    spec = {"representative_c3_cell": {"receipt_index": 0, "condition_id": "c", "seed": 1}}
    c3_exec = {"cells": [{"estimator": {"classification": "NO_WAVE"}}]}
    fig, ax = plt.subplots()
    try:
        with pytest.raises(RuntimeError, match="mismatch"):
            fig05.draw_panel_c(ax, spec, c3_exec)
    finally:
        plt.close(fig)


# --- 5. fig07_e_integration --------------------------------------------------
def test_fig07_e_build_receipt_status_matches_audit():
    fig07e = _load("fig07e_guard_test", "fig07_e_integration.py")
    spec = {"pec_panel_ids": [], "generator_script": "x"}
    assert fig07e.build_receipt(spec, {"status": "PASSED"}, figure_sha="a", repo_head="b")["status"] == "CLOSED"
    assert fig07e.build_receipt(spec, {"status": "FAILED"}, figure_sha="a", repo_head="b")["status"] == "FAILED"


def test_fig07_e_main_fails_closed_without_writing_outputs(tmp_path: Path, monkeypatch):
    import scripts.internal.publication.fig07_evidence as ev_mod

    fig07e = _load("fig07e_guard_test", "fig07_e_integration.py")
    fig_dir = tmp_path / "figs"
    art_dir = tmp_path / "arts"
    monkeypatch.setattr(fig07e, "ensure_publication_dirs", lambda: {"figures": fig_dir, "artifacts": art_dir})
    monkeypatch.setattr(ev_mod, "e5_null_controls", lambda ev: {"N0_equals_N1": [], "H_K_N1_equals_D": [], "seeds": [11, 12, 13]})
    called = {"build": 0}

    def boom(*a, **k):
        called["build"] += 1
        raise AssertionError("build_figure must not run when checks fail")

    monkeypatch.setattr(fig07e, "build_figure", boom)
    rc = fig07e.main()
    assert rc == 1
    assert called["build"] == 0
    assert not (fig_dir / fig07e.FIGURE_NAME).exists()
    assert not (art_dir / "fig07_semantic_audit.json").exists()
    assert not (art_dir / "fig07_generation_receipt.json").exists()


# --- 6. fig02_04_experiment_a ------------------------------------------------
def test_fig02_04_cross_audit_fails_on_q_hash_mismatch():
    fig24 = _load("fig02_04_guard_test", "fig02_04_experiment_a.py")
    bundle = SimpleNamespace(q_hash="h1", b2_invariants={})
    meta = [
        {"pec_panel_id": "Fig02.canonical_Q", "q_hash": "h1"},
        {"pec_panel_id": "Fig03.lfp_csd_proxy", "q_hash": "h2"},
        {"pec_panel_id": "Fig04.EEG_MEG_analysis_only", "q_hash": "h1"},
    ]
    audit = fig24.build_cross_figure_audit(
        spec={}, bundle=bundle, fig_meta=meta, figure_shas={}, repo_head="deadbeef"
    )
    assert audit["cross_figure_q_invariant"] is False
    assert audit["status"] == "FAILED"


def test_fig02_04_main_fails_closed_without_writing_receipts(tmp_path: Path, monkeypatch):
    fig24 = _load("fig02_04_guard_test", "fig02_04_experiment_a.py")
    fig_dir = tmp_path / "figs"
    art_dir = tmp_path / "arts"
    fig_dir.mkdir()
    art_dir.mkdir()
    monkeypatch.setattr(fig24, "ensure_publication_dirs", lambda: {"figures": fig_dir, "artifacts": art_dir})
    monkeypatch.setattr(fig24, "figures_match_records", lambda pairs: False)
    monkeypatch.setattr(fig24, "load_experiment_a_bundle", lambda: SimpleNamespace(q_hash="h1", b2_invariants={}))

    def _mk(pid, qh):
        def _draw(bundle, out_path: Path):
            out_path.write_bytes(b"png")
            return {"pec_panel_id": pid, "q_hash": qh, "semantic_status": "x", "claim_level": "y", "b2_invariants": {}, "polarity": "z"}
        return _draw

    monkeypatch.setattr(fig24, "draw_figure2", _mk("Fig02.canonical_Q", "h1"))
    monkeypatch.setattr(fig24, "draw_figure3", _mk("Fig03.lfp_csd_proxy", "h2"))
    monkeypatch.setattr(fig24, "draw_figure4", _mk("Fig04.EEG_MEG_analysis_only", "h1"))
    assert fig24.main() == 1
    assert not (art_dir / "fig02_04_cross_figure_audit.json").exists()
    assert not (art_dir / "fig02_generation_receipt.json").exists()
    assert not (art_dir / "fig03_generation_receipt.json").exists()
    assert not (art_dir / "fig04_generation_receipt.json").exists()


# --- 7. build_g0_latex_figures -----------------------------------------------
def test_g0_main_preserves_existing_pdfs_on_failure(tmp_path: Path, monkeypatch):
    g0 = _load("build_g0_guard_test", "build_g0_latex_figures.py")
    monkeypatch.setattr(g0, "OUT_DIR", tmp_path)
    keep = tmp_path / "existing.pdf"
    keep.write_bytes(b"%PDF-keep")

    def boom():
        raise RuntimeError("simulated build error")

    monkeypatch.setattr(g0, "build_fig1", boom)
    with pytest.raises(RuntimeError, match="simulated build error"):
        g0.main()
    assert keep.read_bytes() == b"%PDF-keep"


def test_g0_build_fig5_rejects_zero_peak_power(tmp_path: Path, monkeypatch):
    g0 = _load("build_g0_guard_test", "build_g0_latex_figures.py")
    rec_path = tmp_path / "p056_s08_column_receipt.json"
    zero_seed = {
        "rates_hz": {ly: 1.0 for ly in ("L1", "L23", "L4", "L5", "L6")},
        "P_8_25_hz": {ly: 0.0 for ly in ("L1", "L23", "L4", "L5", "L6")},
        "R_L5": 1.0,
        "R_L6": 1.0,
        "prominence": {"L5": 0.5, "L6": 0.5},
        "shuffle_99_L5": 1.0,
        "shuffle_99_L6": 1.0,
    }
    rec = {
        "summary": {k: {"R_L5_mean": 1.0, "R_L5_sd": 0.1, "R_L6_mean": 1.0, "R_L6_sd": 0.1} for k in (
            "S08_4class_full", "C_cellular_3class", "C_anatomical_merged_L1",
            "C_connectivity_istdp_off", "C_connectivity_fixed_grown",
        )},
        "paired_contrasts_vs_S08": {"R_L6": {"C_cellular_3class": {"p_holm": 0.5}}},
        "per_seed": {k: [zero_seed, zero_seed] for k in (
            "S08_4class_full", "C_cellular_3class", "C_anatomical_merged_L1",
            "C_connectivity_istdp_off", "C_connectivity_fixed_grown",
        )},
    }
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    monkeypatch.setattr(g0, "V0513_RECEIPTS", tmp_path)
    monkeypatch.setattr(g0, "OUT_DIR", tmp_path)
    with pytest.raises(ValueError, match="P_8_25_hz"):
        g0.build_fig5()


def test_g0_build_fig4_rejects_non_strict_json(tmp_path: Path, monkeypatch):
    g0 = _load("build_g0_guard_test", "build_g0_latex_figures.py")
    monkeypatch.setattr(g0, "ROOT", tmp_path)
    p = tmp_path / "artifacts" / "protocol_e_integration" / "e5_interpretation_receipt.json"
    p.parent.mkdir(parents=True)
    p.write_text('{"per_seed": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        g0.build_fig4()


# --- 8. fig01_grammar, fig06_hwd_evidence, fig07_validation ------------------
def test_fig01_load_spec_rejects_non_strict_json(tmp_path: Path, monkeypatch):
    fig01 = _load("fig01_guard_test", "fig01_grammar.py")
    bad = tmp_path / "spec.json"
    bad.write_text('{"status": "FROZEN", "x": NaN}\n', encoding="utf-8")
    monkeypatch.setattr(fig01, "SPEC_PATH", bad)
    with pytest.raises(ValueError, match="non-finite"):
        fig01._load_spec()


def test_fig06_main_rejects_non_strict_json(tmp_path: Path, monkeypatch):
    fig06 = _load("fig06_guard_test", "fig06_hwd_evidence.py")
    bad = tmp_path / "spec.json"
    bad.write_text('{"status": "FROZEN", "x": NaN}\n', encoding="utf-8")
    monkeypatch.setattr(fig06, "SPEC_PATH", bad)
    with pytest.raises(ValueError, match="non-finite"):
        fig06.main()


def test_fig07_validation_pcl_threshold_propagates_nan():
    fig07v = _load("fig07v_guard_test", "fig07_validation.py")
    pcl = {
        "t1_r_ori_simple": 5.0,
        "t1_r_ori_simple_null99": float("nan"),
        "t1_r_ori_simple_npref99": 1.0,
        "t1_simple_pass": True,
        "t1_r_ori_complex": 5.0,
        "t1_r_ori_complex_null99": 1.0,
        "t1_r_ori_complex_npref99": 1.0,
        "t1_complex_pass": True,
        "median_X_simple": 0.5,
        "t3_simple_pass": True,
        "median_X_complex": 0.1,
        "t3_complex_pass": True,
        "t4_diff": 1.0,
        "t4_diff_null99": 0.5,
        "median_L_simple": 1.0,
        "median_L_complex": 2.0,
    }
    with pytest.raises(ValueError, match="threshold nan"):
        fig07v.pcl_rows(pcl)


def test_g0_main_writes_manifest_atomically_and_prunes_stale_only_after_build(tmp_path: Path, monkeypatch):
    g0 = _load("build_g0_guard_test", "build_g0_latex_figures.py")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    v0513_dir = tmp_path / "artifacts" / "publication" / "v0513_campaign"
    monkeypatch.setattr(g0, "ROOT", tmp_path)
    monkeypatch.setattr(g0, "V0513_RECEIPTS", v0513_dir)
    monkeypatch.setattr(g0, "OUT_DIR", out_dir)
    for rel in (
        "artifacts/etudes/experiment_a/canonical_source.npz",
        "artifacts/protocol_e_integration/e5_interpretation_receipt.json",
        "artifacts/protocol_w/w3b_parameter_domain/w3b_domain_receipt.json",
        "artifacts/protocol_d_biological_rbs/d3_interpretation_receipt.json",
        "artifacts/protocol_h_rbd/h4_matrix/h4_interpretation_receipt.json",
        "artifacts/protocol_c/c3_condition_summary.json",
        "artifacts/protocol_c/p2v_a1b_dynamic_search/p2v_a1b_receipt.json",
        "artifacts/e2/preregistration/E2b_confirmatory/v1_ping_receipt.json",
        "artifacts/e2/preregistration/E2b_confirmatory/v2_ssa_confirmatory_receipt.json",
        "artifacts/publication/publication_claim_ledger.json",
        "dashboard/data/replications.json",
        "artifacts/publication/v0513_campaign/p056_s08_column_receipt.json",
        "artifacts/publication/v0513_campaign/large_n_herrera_feasibility_a03e2e8b.json",
        "artifacts/publication/v0513_campaign/gdss_c01_c02_large_n_receipt.json",
    ):
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"{}")

    stale = out_dir / "stale_old.pdf"
    stale.write_bytes(b"%PDF-stale")

    def _fake_pdf(name: str):
        def _fn() -> Path:
            p = out_dir / name
            p.write_bytes(b"%PDF-new")
            return p
        return _fn

    for idx in range(1, 8):
        monkeypatch.setattr(g0, f"build_fig{idx}", _fake_pdf(f"fig{idx}.pdf"))
    monkeypatch.setattr(g0, "build_figS1", _fake_pdf("figS1.pdf"))

    seen_atomic: list[Path] = []
    real_atomic = g0.atomic_write_bytes

    def _spy_atomic(path: Path, data: bytes) -> None:
        seen_atomic.append(path)
        real_atomic(path, data)

    monkeypatch.setattr(g0, "atomic_write_bytes", _spy_atomic)
    g0.main()
    assert not stale.exists()
    assert (out_dir / "fig1.pdf").is_file()
    assert seen_atomic == [out_dir / "g0_figure_manifest.json"]


# --- release_ci_fast_fail ---
# Guards for fail-fast checks in `.github/workflows/release_ci.yml`.
REPO_ROOT_release_ci_fast_fail = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT_release_ci_fast_fail / ".github" / "workflows" / "release_ci.yml"
EXPECTED_FAST_SCRIPTS = (
    "PYTHONPATH=. python scripts/check_record_integrity.py --check",
    "PYTHONPATH=. python scripts/build_dashboard_data.py --check",
    "PYTHONPATH=. python scripts/generate_replications_page.py --check",
    "PYTHONPATH=. python scripts/generate_gallery.py --check",
    "PYTHONPATH=. python scripts/sync_release_metadata.py",
)
EXPECTED_FAST_TEST_FILES = (
    "tests/test_public_docs_hygiene.py",
    "tests/test_generate_gallery.py",
    "tests/test_docs_version_alignment.py",
    "tests/test_docs_version_currency.py",
    "tests/test_generate_errors_index.py",
    "tests/test_script_repo_root_guard.py",
    "tests/test_artifacts_tree_degree.py",
)


def _load_workflow() -> dict:
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    assert isinstance(doc, dict), "release_ci.yml did not parse as a YAML mapping"
    return doc


def _step_commands(job: dict) -> list[str]:
    return [str(step.get("run", "")) for step in job.get("steps", []) if "run" in step]


def test_release_ci_yaml_valid_and_has_required_jobs() -> None:
    doc = _load_workflow()
    jobs = doc.get("jobs", {})
    assert isinstance(jobs, dict)
    for required in ("static-docs", "release-test", "paper-lanes", "release-build", "publication", "release-gate"):
        assert required in jobs, f"missing required job {required!r}"


def test_static_docs_includes_fast_fail_scripts() -> None:
    jobs = _load_workflow()["jobs"]
    commands = "\n".join(_step_commands(jobs["static-docs"]))
    for expected in EXPECTED_FAST_SCRIPTS:
        assert expected in commands, f"static-docs missing fast-fail script: {expected!r}"


def test_static_docs_includes_fast_fail_pytest_step() -> None:
    jobs = _load_workflow()["jobs"]
    pytest_cmds = [
        cmd
        for cmd in _step_commands(jobs["static-docs"])
        if "python -m pytest" in cmd and "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1" in cmd
    ]
    assert len(pytest_cmds) == 1, f"expected one fast-fail pytest step in static-docs, found {len(pytest_cmds)}"
    cmd = pytest_cmds[0]
    assert "PYTHONPATH=." in cmd
    assert "-q --tb=short" in cmd
    for test_file in EXPECTED_FAST_TEST_FILES:
        assert test_file in cmd, f"static-docs fast pytest step missing {test_file!r}"


def test_release_jobs_remain_intact() -> None:
    jobs = _load_workflow()["jobs"]

    release_test = jobs["release-test"]
    assert release_test["strategy"]["fail-fast"] is False
    assert release_test["strategy"]["matrix"]["python-version"] == ["3.11", "3.15"]
    rt_cmds = _step_commands(release_test)
    assert any("python -m pytest" in cmd and " -m " not in cmd.split("pytest", 1)[1] and "--ignore" not in cmd for cmd in rt_cmds)
    assert any("scripts/run_test_gate.py examples" in cmd for cmd in rt_cmds)

    release_build = jobs["release-build"]
    assert release_build["needs"] == ["static-docs", "release-test"]
    rb_cmds = _step_commands(release_build)
    assert any("python -m build" in cmd for cmd in rb_cmds)
    assert any("scripts/build_release_manifest.py" in cmd for cmd in rb_cmds)
    assert any("python -m twine check" in cmd for cmd in rb_cmds)
    assert any("scripts/run_test_gate.py wheel-smoke" in cmd for cmd in rb_cmds)

    release_gate = jobs["release-gate"]
    assert release_gate["if"] == "always()"
    assert set(release_gate["needs"]) == {"static-docs", "release-test", "paper-lanes", "release-build", "publication"}
    rg_cmds = "\n".join(_step_commands(release_gate))
    assert '[ "$r" = success ] || exit 1' in rg_cmds


# --- release_scripts_guards ---
# Regression tests for fail-closed guards in scripts/release/.
SHA_A = "a" * 40
SHA_B = "b" * 40
TREE_A = "c" * 40


def _family_record(family: str, *, exit_code: object = 0, cmd_exit_code: object = 0) -> dict:
    argv = ["python", "-m", "pytest", f"--family={family}"]
    return {
        "family": family,
        "command": " ".join(argv),
        "commands": [{"argv": argv, "exit_code": cmd_exit_code}],
        "started": "2026-01-01T00:00:00+00:00",
        "completed": "2026-01-01T00:01:00+00:00",
        "exit_code": exit_code,
        "status": "PASS",
        "evidence": [f"exit={exit_code}"],
    }


def _valid_attestation(sha: str = SHA_A, tree_sha: str = TREE_A) -> dict:
    families = [_family_record(f) for f in sorted(GATE_CHECK_FAMILIES["rc"])]
    return {
        "schema": ATTESTATION_SCHEMA,
        "gate": "rc",
        "commit_sha": sha,
        "tree_sha": tree_sha,
        "working_tree_clean": True,
        "timestamp_utc": "2026-01-01T00:01:00+00:00",
        "required_families": sorted(RELEASE_CI_GATE_FAMILIES),
        "declared_families": sorted(GATE_CHECK_FAMILIES["rc"]),
        "observed_pass_families": sorted(r["family"] for r in families),
        "families": families,
        "pre_release_subsumes_ci": True,
        "status": "PASS",
    }


def _install_attestation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, payload: dict | str) -> Path:
    path = tmp_path / "rc_gate_attestation.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("JAXFNE_RC_ATTESTATION", str(path))
    return path


def _make_sdist_release_scripts_guards(path: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for info, data in entries:
            if data is None:
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return path


def _file_tarinfo(name: str, mode: int = 0o644) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.type = tarfile.REGTYPE
    info.mode = mode
    return info


# ---------------------------------------------------------------------------
# assert_release_freeze.py
# ---------------------------------------------------------------------------
class TestAssertReleaseFreezeGuards:
    def test_run_cmd_returns_tuple_and_uses_timeout(self, monkeypatch):
        seen: dict[str, object] = {}

        def fake_run(args, **kwargs):
            seen["args"] = args
            seen["timeout"] = kwargs.get("timeout")
            return subprocess.CompletedProcess(args, 0, stdout="ok\n", stderr="")

        monkeypatch.setattr(arf.subprocess, "run", fake_run)
        result = arf.run_cmd(["git", "rev-parse", "HEAD"])
        assert result == (0, "ok", "")
        assert seen["timeout"] == 60

    def test_run_cmd_reports_timeout_nonzero(self, monkeypatch):
        def fake_run(args, **kwargs):
            raise subprocess.TimeoutExpired(args, timeout=kwargs.get("timeout", 60))

        monkeypatch.setattr(arf.subprocess, "run", fake_run)
        rc, out, err = arf.run_cmd(["git", "fetch"])
        assert rc != 0
        assert out == ""
        assert "timed out" in err.lower()

    def test_run_cmd_reports_oserror_nonzero(self, monkeypatch):
        def fake_run(args, **kwargs):
            raise FileNotFoundError("git not found")

        monkeypatch.setattr(arf.subprocess, "run", fake_run)
        rc, out, err = arf.run_cmd(["git", "status"])
        assert rc != 0
        assert out == ""
        assert err

    @pytest.mark.parametrize(
        "raw",
        [
            "{not json",
            '{"release_freeze": NaN}',
            '{"release_freeze": Infinity}',
            '{"release_freeze": -Infinity}',
            '{"release_freeze": true, "release_freeze": false}',
            "[]",
            '{"release_freeze": 1}',
            '{"release_freeze": 0}',
            '{"release_freeze": "false"}',
            '{"release_freeze": "true"}',
            '{"release_freeze": true, "intended_release_sha": 123}',
        ],
    )
    def test_corrupt_or_invalid_lockfile_fails_closed(self, tmp_path, monkeypatch, raw):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(raw, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 2

    def test_active_freeze_fails_on_git_fetch_error(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 128, "", "network unreachable"
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 0, SHA_A, ""
            if args == ["git", "status", "--porcelain"]:
                return 0, "", ""
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 1
        assert "fetch" in capsys.readouterr().out.lower()

    def test_active_freeze_fails_on_origin_main_rev_parse_error(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 0, "", ""
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 128, "", "unknown revision origin/main"
            if args == ["git", "status", "--porcelain"]:
                return 0, "", ""
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 1
        assert "origin/main" in capsys.readouterr().out

    def test_active_freeze_fails_on_git_status_error(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 0, "", ""
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 0, SHA_A, ""
            if args == ["git", "status", "--porcelain"]:
                return 128, "", "fatal: not a git repository"
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 1
        assert "status" in capsys.readouterr().out.lower()

    def test_active_freeze_passes_when_all_git_checks_succeed(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".release_target.json").write_text(
            json.dumps({"release_freeze": True, "intended_release_sha": SHA_A}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["assert_release_freeze.py"])

        def fake_run_cmd(args, *, timeout=60):
            if args[:2] == ["git", "fetch"]:
                return 0, "", ""
            if args == ["git", "rev-parse", "HEAD"]:
                return 0, SHA_A, ""
            if args == ["git", "rev-parse", "origin/main"]:
                return 0, SHA_A, ""
            if args == ["git", "status", "--porcelain"]:
                return 0, "", ""
            raise AssertionError(f"unexpected cmd: {args}")

        monkeypatch.setattr(arf, "run_cmd", fake_run_cmd)
        with pytest.raises(SystemExit) as exc:
            arf.main()
        assert exc.value.code == 0


# ---------------------------------------------------------------------------
# reconcile_release_target.py
# ---------------------------------------------------------------------------
class TestReconcileReleaseTargetGuards:
    @pytest.mark.parametrize(
        "value",
        [False, True, 0.0, 0.5, float("nan"), float("inf"), float("-inf"), "0", None, []],
    )
    def test_as_exit_code_rejects_bool_and_non_int(self, value):
        assert rrt._as_exit_code(value) == 1

    def test_as_exit_code_accepts_ints(self):
        assert rrt._as_exit_code(0) == 0
        assert rrt._as_exit_code(2) == 2

    def test_verify_receipt_rejects_bool_exit_code(self, tmp_path, monkeypatch):
        data = _valid_attestation()
        data["families"][0]["exit_code"] = False
        _install_attestation(monkeypatch, tmp_path, data)
        errs = rrt.verify_pre_release_gate_receipt(SHA_A, expected_tree_sha=TREE_A)
        assert errs

    def test_verify_receipt_rejects_bool_command_exit_code(self, tmp_path, monkeypatch):
        data = _valid_attestation()
        data["families"][0]["commands"][0]["exit_code"] = False
        _install_attestation(monkeypatch, tmp_path, data)
        errs = rrt.verify_pre_release_gate_receipt(SHA_A, expected_tree_sha=TREE_A)
        assert errs

    @pytest.mark.parametrize(
        "raw",
        [
            '{"schema": "x", "bad": NaN}',
            '{"schema": "x", "bad": Infinity}',
            '{"schema": "x", "bad": -Infinity}',
            '{"schema": "a", "schema": "b"}',
        ],
    )
    def test_verify_receipt_rejects_nonstandard_json(self, tmp_path, monkeypatch, raw):
        _install_attestation(monkeypatch, tmp_path, raw)
        errs = rrt.verify_pre_release_gate_receipt(SHA_A)
        assert any("Corrupt release candidate gate attestation" in e for e in errs)

    def test_run_cmd_returns_tuple_and_uses_timeout(self, monkeypatch):
        seen: dict[str, object] = {}

        def fake_run(args, **kwargs):
            seen["timeout"] = kwargs.get("timeout")
            return subprocess.CompletedProcess(args, 0, stdout="hello\n", stderr="")

        monkeypatch.setattr(rrt.subprocess, "run", fake_run)
        assert rrt.run_cmd(["git", "rev-parse", "HEAD"]) == (0, "hello", "")
        assert seen["timeout"] == 60

    def test_run_cmd_reports_timeout_and_oserror_nonzero(self, monkeypatch):
        def fake_timeout(args, **kwargs):
            raise subprocess.TimeoutExpired(args, timeout=kwargs.get("timeout", 60))

        monkeypatch.setattr(rrt.subprocess, "run", fake_timeout)
        rc, out, err = rrt.run_cmd(["git", "fetch"])
        assert rc != 0 and out == "" and "timed out" in err.lower()

        def fake_oserror(args, **kwargs):
            raise FileNotFoundError("missing")

        monkeypatch.setattr(rrt.subprocess, "run", fake_oserror)
        rc, out, err = rrt.run_cmd(["git", "fetch"])
        assert rc != 0 and out == "" and err

    def _base_cmd_map(self) -> dict[tuple[str, ...], tuple[int, str, str]]:
        return {
            ("git", "fetch", "origin", "--prune", "--tags"): (0, "", ""),
            ("git", "rev-parse", "origin/main"): (0, SHA_A, ""),
            ("git", "rev-parse", "HEAD"): (0, SHA_A, ""),
            ("gh", "run", "view", "123", "--json", "headSha", "-q", ".headSha"): (0, SHA_A, ""),
            ("gh", "run", "view", "123", "--json", "conclusion", "-q", ".conclusion"): (
                0,
                "success",
                "",
            ),
            ("git", "ls-remote", "origin", "refs/tags/v0.1.0"): (0, "", ""),
            ("git", "ls-remote", "origin", "refs/tags/v0.1.0^{}"): (0, "", ""),
            ("git", "status", "--porcelain"): (0, "", ""),
            ("git", "rev-parse", f"{SHA_A}^{{tree}}"): (0, TREE_A, ""),
        }

    def _run_main(self, tmp_path, monkeypatch, capsys, overrides):
        _install_attestation(monkeypatch, tmp_path, _valid_attestation())
        table = self._base_cmd_map()
        table.update(overrides)
        monkeypatch.setattr(
            rrt,
            "run_cmd",
            lambda args, *, timeout=60: table[tuple(args)],
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "reconcile_release_target.py",
                "--version",
                "0.1.0",
                "--target-sha",
                SHA_A,
                "--ci-run-id",
                "123",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            rrt.main()
        report = json.loads(capsys.readouterr().out)
        return exc.value.code, report

    def test_main_passes_when_all_gates_succeed(self, tmp_path, monkeypatch, capsys):
        code, report = self._run_main(tmp_path, monkeypatch, capsys, {})
        assert code == 0
        assert report["release_target_reconciled"] is True
        assert report["working_tree_clean"] is True
        assert report["failure_reasons"] == []

    @pytest.mark.parametrize(
        "cmd, needle",
        [
            (("git", "fetch", "origin", "--prune", "--tags"), "fetch"),
            (("git", "rev-parse", "HEAD"), "head"),
            (("gh", "run", "view", "123", "--json", "headSha", "-q", ".headSha"), "headsha"),
            (("gh", "run", "view", "123", "--json", "conclusion", "-q", ".conclusion"), "success"),
            (("git", "ls-remote", "origin", "refs/tags/v0.1.0"), "tag"),
            (("git", "ls-remote", "origin", "refs/tags/v0.1.0^{}"), "tag"),
            (("git", "status", "--porcelain"), "status"),
            (("git", "rev-parse", f"{SHA_A}^{{tree}}"), "tree"),
        ],
    )
    def test_main_fails_closed_on_command_failure(self, tmp_path, monkeypatch, capsys, cmd, needle):
        code, report = self._run_main(tmp_path, monkeypatch, capsys, {cmd: (128, "", "boom")})
        assert code == 1
        assert report["release_target_reconciled"] is False
        assert any(needle in r.lower() for r in report["failure_reasons"])
        if cmd == ("git", "status", "--porcelain"):
            assert report["working_tree_clean"] is False

    def test_main_fails_when_ci_conclusion_empty(self, tmp_path, monkeypatch, capsys):
        cmd = ("gh", "run", "view", "123", "--json", "conclusion", "-q", ".conclusion")
        code, report = self._run_main(tmp_path, monkeypatch, capsys, {cmd: (0, "", "")})
        assert code == 1
        assert report["release_target_reconciled"] is False
        assert any("not 'success'" in r.lower() for r in report["failure_reasons"])


# ---------------------------------------------------------------------------
# validate_release_artifacts.py
# ---------------------------------------------------------------------------
class TestValidateReleaseArtifactsGuards:
    def test_sdist_rejects_substring_only_pyproject(self, tmp_path):
        sdist = _make_sdist_release_scripts_guards(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml.bak"), b'[project]\nversion = "1.0.0"\n')],
        )
        assert vra.check_sdist(sdist, "1.0.0")

    def test_sdist_rejects_nested_pyproject_fixture(self, tmp_path):
        sdist = _make_sdist_release_scripts_guards(
            tmp_path / "pkg-1.0.0.tar.gz",
            [
                (
                    _file_tarinfo("pkg-1.0.0/tests/fixtures/pyproject.toml"),
                    b'[project]\nversion = "1.0.0"\n',
                )
            ],
        )
        assert vra.check_sdist(sdist, "1.0.0")

    def test_sdist_rejects_directory_pyproject(self, tmp_path):
        info = tarfile.TarInfo(name="pkg-1.0.0/pyproject.toml")
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        sdist = _make_sdist_release_scripts_guards(tmp_path / "pkg-1.0.0.tar.gz", [(info, None)])
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "regular file" in errs[0].lower()

    def test_sdist_rejects_symlink_pyproject(self, tmp_path):
        info = tarfile.TarInfo(name="pkg-1.0.0/pyproject.toml")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        sdist = _make_sdist_release_scripts_guards(tmp_path / "pkg-1.0.0.tar.gz", [(info, None)])
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "regular file" in errs[0].lower()

    def test_sdist_rejects_extractfile_none(self, tmp_path):
        sdist = _make_sdist_release_scripts_guards(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), b'[project]\nversion = "1.0.0"\n')],
        )
        with patch.object(tarfile.TarFile, "extractfile", return_value=None):
            errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "extract" in errs[0].lower()

    def test_sdist_rejects_multiple_top_level_pyprojects(self, tmp_path):
        data = b'[project]\nversion = "1.0.0"\n'
        sdist = _make_sdist_release_scripts_guards(
            tmp_path / "pkg-1.0.0.tar.gz",
            [
                (_file_tarinfo("pkg-1.0.0/pyproject.toml"), data),
                (_file_tarinfo("other-1.0.0/pyproject.toml"), data),
            ],
        )
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "multiple" in errs[0].lower()

    def test_sdist_uses_tomllib_project_version_not_regex_decoy(self, tmp_path):
        content = b'[tool.decoy]\nversion = "1.0.0"\n\n[project]\nversion = "2.0.0"\n'
        sdist = _make_sdist_release_scripts_guards(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), content)],
        )
        errs = vra.check_sdist(sdist, "1.0.0")
        assert errs and "2.0.0" in errs[0]

    def test_sdist_rejects_missing_project_version_despite_decoy(self, tmp_path):
        content = b'[tool.decoy]\nversion = "1.0.0"\n\n[project]\nname = "pkg"\n'
        sdist = _make_sdist_release_scripts_guards(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), content)],
        )
        assert vra.check_sdist(sdist, "1.0.0")

    def test_sdist_rejects_invalid_toml_and_invalid_utf8(self, tmp_path):
        bad_toml = _make_sdist_release_scripts_guards(
            tmp_path / "bad_toml.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), b"[project\nversion = 1\n")],
        )
        assert vra.check_sdist(bad_toml, "1.0.0")

        bad_utf8 = _make_sdist_release_scripts_guards(
            tmp_path / "bad_utf8.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), b"\xff\xfe[project]\nversion = \"1.0.0\"\n")],
        )
        assert vra.check_sdist(bad_utf8, "1.0.0")

    def test_sdist_accepts_valid_project_version_with_decoy(self, tmp_path):
        content = b'[tool.decoy]\nversion = "9.9.9"\n\n[project]\nversion = "1.0.0"\n'
        sdist = _make_sdist_release_scripts_guards(
            tmp_path / "pkg-1.0.0.tar.gz",
            [(_file_tarinfo("pkg-1.0.0/pyproject.toml"), content)],
        )
        assert vra.check_sdist(sdist, "1.0.0") == []

    def test_wheel_rejects_symlink_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            info = zipfile.ZipInfo("pkg-1.0.0.dist-info/METADATA")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n")
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_directory_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            info = zipfile.ZipInfo("pkg-1.0.0.dist-info/METADATA/")
            zf.writestr(info, b"")
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_version_in_body_only(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: pkg\n\nVersion: 1.0.0\n",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_duplicate_version_headers(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: pkg\nVersion: 9.9.9\nVersion: 1.0.0\n",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_multiple_dist_info_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        meta = "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr("pkg-1.0.0.dist-info/METADATA", meta)
            zf.writestr("other-1.0.0.dist-info/METADATA", meta)
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_nested_non_dist_info_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg/sub/METADATA",
                "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_rejects_invalid_utf8(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                b"Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n\xff\xfe",
            )
        assert vra.check_wheel(wheel, "1.0.0")

    def test_wheel_accepts_valid_metadata(self, tmp_path):
        wheel = tmp_path / "pkg-1.0.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as zf:
            zf.writestr(
                "pkg-1.0.0.dist-info/METADATA",
                "Metadata-Version: 2.1\nName: pkg\nVersion: 1.0.0\n\nBody text\n",
            )
        assert vra.check_wheel(wheel, "1.0.0") == []
