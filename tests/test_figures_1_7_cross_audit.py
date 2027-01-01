"""Figures 1–7 cross-figure audit tests."""

from __future__ import annotations

import subprocess
import os
import sys
from pathlib import Path

from scripts.internal.publication.cross_figure_audit import (
    load_cross_figure_audit,
    run_cross_figure_audit,
    validate_cross_figure_audit,
)

_SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts" / "publication_figures" / "figures_1_7_cross_audit.py"


def test_cross_audit_logic_passes():
    audit = run_cross_figure_audit()
    assert audit["status"] == "PASSED"
    assert audit["frozen_scientific_boundaries"]["W3b_unresolved_not_negative"] is True
    assert audit["checks"]["main_figure_evidence_set_complete"] is True


def test_cross_audit_generator():
    result = subprocess.run(
        [sys.executable, str(GENERATOR)],
        env={**os.environ, "PYTHONPATH": str(_SCRIPT_REPO_ROOT), "PYTHONIOENCODING": "utf-8"},
        cwd=GENERATOR.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    validate_cross_figure_audit()
    audit = load_cross_figure_audit()
    assert audit["next_checkpoint"] == "publication_reconstruction"
    assert len(audit["figure_provenance"]) == 7


def test_run_polish_write_json_strict_refuses_frozen_drift(tmp_path, monkeypatch):
    import importlib.util
    import json

    import numpy as np
    import pytest

    pub_dir = ROOT / "scripts" / "publication_figures"
    polish_dir = pub_dir / "polish"
    for d in (pub_dir, polish_dir):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import _pub_figure_common as pfc

    spec = importlib.util.spec_from_file_location(
        "run_polish_under_test", pub_dir / "polish" / "run_polish.py"
    )
    run_polish = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(run_polish)

    monkeypatch.setattr(pfc, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(pfc, "_frozen_path_set", lambda: frozenset({"frozen.json"}))

    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"metric": 1.0}, indent=2) + "\n", encoding="utf-8")

    # 1. Drift on a frozen path must raise RuntimeError and preserve existing bytes.
    with pytest.raises(RuntimeError, match="frozen artifact drift"):
        run_polish.write_json_strict(frozen, {"metric": 2.0})
    assert json.loads(frozen.read_text(encoding="utf-8")) == {"metric": 1.0}

    # 2. Identical value expressed with a numpy scalar must pass silently.
    run_polish.write_json_strict(frozen, {"metric": np.float64(1.0)})
    assert json.loads(frozen.read_text(encoding="utf-8")) == {"metric": 1.0}

    # 3. Unfrozen path serializes numpy arrays and sets via _json_default.
    unfrozen = tmp_path / "unfrozen.json"
    run_polish.write_json_strict(unfrozen, {"arr": np.array([1, 2]), "s": {2, 1}})
    assert json.loads(unfrozen.read_text(encoding="utf-8")) == {"arr": [1, 2], "s": [1, 2]}


def _import_pub_module(name: str):
    pub_dir = ROOT / "scripts" / "publication_figures"
    if str(pub_dir) not in sys.path:
        sys.path.insert(0, str(pub_dir))
    import importlib

    return importlib.import_module(name)


def test_pub_figure_common_write_json_strict_symlink_and_bool_guards(tmp_path, monkeypatch):
    import json
    import pytest

    pfc = _import_pub_module("_pub_figure_common")
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(pfc, "_REPO_ROOT", repo)
    monkeypatch.setattr(pfc, "_frozen_path_set", lambda: frozenset({"frozen.json"}))

    # 1. Symlink inside repo pointing outside repo must fail closed without writing target.
    target = outside / "secret.json"
    target.write_text('{"keep": true}\n', encoding="utf-8")
    link = repo / "escape.json"
    link.symlink_to(target)
    with pytest.raises(RuntimeError, match="symlink"):
        pfc.write_json_strict(link, {"keep": False})
    assert json.loads(target.read_text(encoding="utf-8")) == {"keep": True}

    # 2. Symlink at a frozen path pointing elsewhere inside repo must fail closed.
    other = repo / "other.json"
    other.write_text('{"flag": true}\n', encoding="utf-8")
    frozen_link = repo / "frozen.json"
    frozen_link.symlink_to(other)
    with pytest.raises(RuntimeError, match="symlink|frozen"):
        pfc.write_json_strict(frozen_link, {"flag": False})
    assert json.loads(other.read_text(encoding="utf-8")) == {"flag": True}
    frozen_link.unlink()

    # 3. Symlink outside repo pointing to a frozen path inside repo must fail closed.
    frozen = repo / "frozen.json"
    frozen.write_text('{"flag": true}\n', encoding="utf-8")
    in_link = outside / "to_frozen.json"
    in_link.symlink_to(frozen)
    with pytest.raises(RuntimeError, match="symlink|frozen"):
        pfc.write_json_strict(in_link, {"flag": False})
    assert json.loads(frozen.read_text(encoding="utf-8")) == {"flag": True}

    # 4. Non-symlink external path is still allowed.
    ext = outside / "plain.json"
    pfc.write_json_strict(ext, {"ok": True})
    assert json.loads(ext.read_text(encoding="utf-8")) == {"ok": True}

    # 5. Bool vs int coercion drift must be caught (True == 1 in Python).
    with pytest.raises(RuntimeError, match="frozen artifact drift"):
        pfc.write_json_strict(frozen, {"flag": 1})
    assert pfc._describe_diff(True, 1, ".flag") != ""
    assert pfc._describe_diff(False, 0, ".flag") != ""

    # 6. Duplicate keys / NaN in existing frozen JSON must fail closed.
    dup_frozen = repo / "frozen.json"
    dup_frozen.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        pfc.write_json_strict(dup_frozen, {"a": 2})

    nan_frozen = repo / "frozen.json"
    nan_frozen.write_text('{"a": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite|constant"):
        pfc.write_json_strict(nan_frozen, {"a": 1})


def test_pub_figure_common_frozen_path_set_fails_closed(tmp_path, monkeypatch):
    import pytest

    pfc = _import_pub_module("_pub_figure_common")
    manifest = tmp_path / "artifacts" / "publication" / "frozen_manifest.json"
    monkeypatch.setattr(pfc, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(pfc, "_FROZEN_MANIFEST", None)

    # Missing manifest
    with pytest.raises(RuntimeError, match="frozen manifest"):
        pfc._frozen_path_set()

    manifest.parent.mkdir(parents=True)
    for payload in ("{not json", '{"files": {}}', '{"paths": []}', '{"files": {"a": 1}, "files": {"b": 2}}', '{"files": {"a": NaN}}', "[]"):
        monkeypatch.setattr(pfc, "_FROZEN_MANIFEST", None)
        manifest.write_text(payload, encoding="utf-8")
        with pytest.raises(RuntimeError, match="frozen manifest"):
            pfc._frozen_path_set()


def test_pub_figure_common_figures_match_records_strict(tmp_path):
    import pytest

    pfc = _import_pub_module("_pub_figure_common")
    # Empty list must not vacuously return True.
    assert pfc.figures_match_records([]) is False

    fig = tmp_path / "f.png"
    fig.write_bytes(b"pngdata")
    rec = tmp_path / "r.json"
    rec.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        pfc.figures_match_records([(fig, rec)])

    rec.write_text('{"figure_sha256": "a", "figure_sha256": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        pfc.figures_match_records([(fig, rec)])


def test_figures_1_7_cross_audit_truthful_on_failure(tmp_path, monkeypatch):
    mod = _import_pub_module("figures_1_7_cross_audit")
    audit = run_cross_figure_audit()
    failed = dict(audit)
    failed["status"] = "FAILED"
    failed["checks"] = dict(audit["checks"], main_figure_evidence_set_complete=False)

    summary = mod.build_summary(failed)
    assert "FAILED" in summary
    assert "main_figure_evidence_set_complete" in summary
    assert "All seven publication figures pass semantic audit" not in summary
    assert "No contradictions detected." not in summary

    # main() must exit non-zero and must not overwrite SUMMARY_PATH on failure.
    sentinel = "EXISTING VALID SUMMARY\n"
    summary_path = tmp_path / "summary.md"
    summary_path.write_text(sentinel, encoding="utf-8")
    monkeypatch.setattr(mod, "SUMMARY_PATH", summary_path)
    monkeypatch.setattr(mod, "run_cross_figure_audit", lambda repo_head=None: failed)
    monkeypatch.setattr(
        mod,
        "ensure_publication_dirs",
        lambda: {"repo_root": tmp_path, "figures": tmp_path, "artifacts": tmp_path},
    )
    assert mod.main() == 1
    assert summary_path.read_text(encoding="utf-8") == sentinel
    assert not (tmp_path / "figures_1_7_cross_figure_audit.json").exists()


def test_experiment_a_frozen_rejects_non_strict_receipts(tmp_path, monkeypatch):
    import pytest

    eaf = _import_pub_module("_experiment_a_frozen")
    b1 = tmp_path / "b1.json"
    b2 = tmp_path / "b2.json"
    b1.write_text('{"x": 1}', encoding="utf-8")
    b2.write_text('{"x": 1, "x": 2}', encoding="utf-8")
    monkeypatch.setattr(eaf, "B1_RECEIPT", b1)
    monkeypatch.setattr(eaf, "B2_RECEIPT", b2)
    monkeypatch.setattr(eaf, "load_protocol_spec", lambda: {})
    monkeypatch.setattr(
        eaf,
        "load_frozen_canonical_dataset",
        lambda **_: type("D", (), {"Q": [0.0]})(),
    )
    monkeypatch.setattr(eaf, "array_sha256", lambda _: "0" * 64)
    with pytest.raises(ValueError, match="duplicate"):
        eaf.load_experiment_a_bundle()

    b2.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite|constant"):
        eaf.load_experiment_a_bundle()
