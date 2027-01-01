"""Red-first fail-closed guard tests for publication figure builders and supplement validators."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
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

