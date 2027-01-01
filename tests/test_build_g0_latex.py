"""Unit tests for fail-closed checks in ``scripts/build_g0_latex.py``."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from scripts import build_g0_latex as g0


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
