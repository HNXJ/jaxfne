"""Regression tests for atomic JSON writes and RuntimeError repo-root guards in scripts/."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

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


def _load(name: str, rel_path: str):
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
    mod = _load("_atomic_bdd", "scripts/build_dashboard_data.py")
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
    mod = _load("_atomic_bdf", "scripts/build_dashboard_figures.py")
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
    mod = _load("_atomic_ana", "scripts/audit_notebooks_and_assets.py")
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
