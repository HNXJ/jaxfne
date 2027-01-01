"""Regression guards for top-level scorer, auditor, tutorial, lab, lane, and gallery scripts."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel_path: str):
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
    scorer = _load("_guard_head_fwd_1", "scripts/score_head_forward_checks.py")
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
    scorer = _load("_guard_head_fwd_2", "scripts/score_head_forward_checks.py")

    def fake_leadfield(elec, pos, ori, conductivity_s_per_m=0.33, average_reference=True):
        if average_reference:
            return np.full((len(elec), len(pos)), np.nan)
        out = np.ones((len(elec), len(pos)))
        return out

    monkeypatch.setattr(scorer, "eeg_sphere_leadfield", fake_leadfield)
    with pytest.raises(ValueError, match="non-finite|scale"):
        scorer.check_eeg_reference()


def test_head_forward_line_lfp_far_field_rejects_nonfinite(monkeypatch):
    scorer = _load("_guard_head_fwd_3", "scripts/score_head_forward_checks.py")
    monkeypatch.setattr(
        scorer, "line_source_lfp", lambda *a, **kw: np.array([[np.nan]])
    )
    with pytest.raises(ValueError, match="non-finite|scale"):
        scorer.check_line_lfp_far_field()


def test_head_forward_eeg_series_rejects_zero_radius():
    scorer = _load("_guard_head_fwd_4", "scripts/score_head_forward_checks.py")
    elec_zero = np.zeros((4, 3))
    with pytest.raises(ValueError, match="radius"):
        scorer._eeg_series(elec_zero, np.array([0.03, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 0.33)


def test_head_forward_quad_checks_reject_bad_outputs(monkeypatch):
    scorer = _load("_guard_head_fwd_5", "scripts/score_head_forward_checks.py")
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
    scorer = _load("_guard_head_fwd_6", "scripts/score_head_forward_checks.py")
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
    scorer = _load("_guard_num_1", "scripts/score_numerics_checks.py")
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
    scorer = _load("_guard_num_2", "scripts/score_numerics_checks.py")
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
    mod = _load("_guard_audit_nb_assets", "scripts/audit_notebooks_and_assets.py")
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
    mod = _load("_guard_audit_nb_grammar", "scripts/audit_notebook_grammar.py")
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
    mod = _load("_guard_run_tut_1", "scripts/run_all_tutorials.py")
    tut_dir = _make_tutorial_dir(tmp_path, "03_single_neuron_multimodal_probe", "out")
    (tut_dir / fname).write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        mod.validate_tutorial_output(tut_dir, "03_single_neuron_multimodal_probe")


def test_run_all_tutorials_update_asset_hashes_atomic_and_fail_closed(tmp_path, monkeypatch):
    mod = _load("_guard_run_tut_2", "scripts/run_all_tutorials.py")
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
    mod = _load("_guard_lab_bundle_1", "scripts/lab_bundle.py")
    p = tmp_path / "bundle.json"
    p.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        mod.read_bundle(p)


def test_lab_bundle_atomic_and_symlink_guards(tmp_path, monkeypatch):
    mod = _load("_guard_lab_bundle_2", "scripts/lab_bundle.py")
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
    mod = _load("_guard_lab_balance", "scripts/lab_balance.py")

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
    mod = _load("_guard_lane_kit", "scripts/lane_kit.py")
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
    mod = _load("_guard_fidelity_fix", "scripts/check_fidelity_fix.py")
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
    mod = _load("_guard_gen_gallery", "scripts/generate_gallery.py")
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
