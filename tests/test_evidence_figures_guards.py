"""Fail-closed regression guards for scripts/evidence_figures/ validators."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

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
