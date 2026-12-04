"""Regression tests: repository text-writer scripts preserve target EOLs (task-crlfwriters)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_crlf(path: Path) -> None:
    raw = path.read_bytes()
    assert b"\n" in raw, f"{path} has no newlines"
    assert b"\r\r\n" not in raw, f"{path} contains doubled CR (\\r\\r\\n)"
    crlf_count = raw.count(b"\r\n")
    lf_count = raw.count(b"\n")
    assert crlf_count == lf_count, f"{path} has LF lines: crlf={crlf_count} lf={lf_count}"


def _assert_lf(path: Path) -> None:
    raw = path.read_bytes()
    assert b"\n" in raw, f"{path} has no newlines"
    assert b"\r" not in raw, f"{path} contains unexpected CR"


# --- Shared helper & sync_skills delegation ---------------------------------


def test_write_text_keep_eol_preserves_crlf_lf_and_normalizes(tmp_path):
    from scripts._eol import write_text_keep_eol

    crlf = tmp_path / "crlf.txt"
    crlf.write_bytes(b"old\r\nline\r\n")
    write_text_keep_eol(crlf, "a\r\nb\nc\r\n")
    assert crlf.read_bytes() == b"a\r\nb\r\nc\r\n"

    lf = tmp_path / "lf.txt"
    lf.write_bytes(b"old\nline\n")
    write_text_keep_eol(lf, "a\r\nb\nc\r\n")
    assert lf.read_bytes() == b"a\nb\nc\n"

    fresh = tmp_path / "new.txt"
    write_text_keep_eol(fresh, "a\r\nb\n")
    assert fresh.read_bytes() == b"a\nb\n"


def test_sync_skills_write_keep_eol_delegates_and_normalizes(tmp_path):
    ss = _load("sync_skills_crlf", "scripts/harness/sync_skills.py")
    crlf = tmp_path / "manifest.json"
    crlf.write_bytes(b'{\r\n  "a": 1\r\n}\r\n')
    ss.write_keep_eol(crlf, '{\r\n  "a": 2\n}\r\n')
    assert crlf.read_bytes() == b'{\r\n  "a": 2\r\n}\r\n'


# --- 14 candidate writer scripts --------------------------------------------


def test_emit_atlas_results_055_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("emit_atlas_results_055_crlf", "scripts/emit_atlas_results_055.py")
    target = tmp_path / "at01_055.json"
    target.write_bytes(b'{"old": true}\r\n')
    monkeypatch.setattr(mod, "OUT", tmp_path)
    monkeypatch.setattr(mod, "JOBS", {"at01": ("at01_055.json", "fake:run", lambda: {"ok": 1})})
    monkeypatch.setattr(sys, "argv", ["emit_atlas_results_055.py", "--only", "at01"])
    assert mod.main() == 0
    _assert_crlf(target)


def test_measure_hdp_presets_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("measure_hdp_presets_crlf", "scripts/measure_hdp_presets.py")
    out = tmp_path / "realized_h.json"
    out.write_bytes(b'{"old": true}\r\n')
    monkeypatch.setattr(mod, "PRESETS", {"DEFAULT_HDP": ({}, 1.0)})
    monkeypatch.setattr(mod, "SEEDS", (0,))
    monkeypatch.setattr(
        mod,
        "measure",
        lambda preset, drive_scale, seed: {
            "H_neuron_mean": [1.0],
            "rate_hz": 5.0,
            "rate_std_hz": 0.5,
            "kappa": 0.01,
        },
    )
    assert mod.main(["--out", str(out)]) == 0
    _assert_crlf(out)


def test_hdp_v2_rho_sweep_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("hdp_v2_rho_sweep_crlf", "scripts/hdp_v2_rho_sweep.py")
    out_csv = tmp_path / "results_default.csv"
    out_csv.write_bytes(b"preset,rho_passive\r\n")
    monkeypatch.setattr(mod, "RHO_CANDIDATES", [0.1])
    monkeypatch.setattr(
        mod,
        "PRESET_SPECS",
        {"default": {**mod.PRESET_SPECS["default"], "n_seeds": 1}},
    )
    monkeypatch.setattr(
        mod,
        "_run_one",
        lambda pk, rho, seed, overrides: {
            "preset": "DEFAULT_HDP",
            "rho_passive": rho,
            "seed": seed,
            "H_mean": 1.0,
            "H_std": 0.01,
            "H_min_obs": 0.9,
            "H_max_obs": 1.1,
            "H_floor_frac": 0.0,
            "H_ceil_frac": 0.0,
            "mean_rate_hz": 5.0,
            "elapsed_s": 0.1,
            "passes": 1,
        },
    )
    rows = mod.sweep_preset("default", {}, out_csv)
    assert len(rows) == 1
    _assert_crlf(out_csv)

    out_csv_lf = tmp_path / "results_lf.csv"
    out_csv_lf.write_bytes(b"preset,rho_passive\n")
    mod.sweep_preset("default", {}, out_csv_lf)
    _assert_lf(out_csv_lf)

    out_txt = tmp_path / "summary.txt"
    out_txt.write_bytes(b"old\r\n")
    mod.write_summary(rows, {"DEFAULT_HDP": 0.1}, out_txt)
    _assert_crlf(out_txt)


def test_generate_release_gallery_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("generate_release_gallery_crlf", "scripts/generate_release_gallery.py")
    manifest = tmp_path / "gallery_manifest.json"
    manifest.write_bytes(b'{"old": true}\r\n')

    dummy_model = SimpleNamespace(
        params={
            "positions": np.zeros((4, 3)),
            "emitter": SimpleNamespace(labels=np.array(["E", "PV", "SST", "VIP"])),
            "edge_list": SimpleNamespace(pre=np.array([0])),
        },
        _last_hdp_diag={"H_trace": np.ones((4, 2)), "w_trace": np.ones((4, 1))},
        edge_table=lambda: [{"pre": 0, "post": 1, "weight": 1.0}],
    )
    dummy_sig = SimpleNamespace(
        spikes=np.array([[1, 0], [0, 1], [0, 0], [1, 0]]),
        time_ms=np.array([0.0, 0.5, 1.0, 1.5]),
        V_m=np.zeros((4, 2)),
        sources=np.zeros((4, 2)),
        field=SimpleNamespace(lfp_proxy=np.zeros((4, 16))),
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
    mod.generate_gallery(tmp_path)
    _assert_crlf(manifest)


def test_generate_atlas_figures_keeps_crlf(tmp_path, monkeypatch):
    import jaxfne.vis

    mod = _load("generate_atlas_figures_crlf", "scripts/generate_atlas_figures.py")
    at_id = "AT-TEST"

    def fake_render(model, signals, out_dir, **kwargs):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        # Seed atlas_run.json with CRLF while keeping at_dir non-existent before generate() starts.
        (tmp_path / at_id / "atlas_run.json").write_bytes(b'{"old": true}\r\n')
        return {"sha256": "deadbeef", "panels": [{"file": "p.html", "status": "AVAILABLE"}]}

    monkeypatch.setattr(jaxfne.vis, "render_atlas", fake_render)
    mod.generate(
        at_id,
        out_root=tmp_path,
        bundle_fn=lambda _: {"arm": {"model": object(), "signals": object(), "hdp": {}}},
        manifest_fn=lambda _: {
            "spec_digest": "abc",
            "lineage": {},
            "environment": {},
            "spec": {"run": {"duration_ms": 10.0, "dt_ms": 0.5}, "seeds": {"run": 0}},
        },
    )
    _assert_crlf(tmp_path / at_id / "atlas_run.json")


def test_promote_atlas_state_keeps_crlf(tmp_path):
    mod = _load("promote_atlas_state_crlf", "scripts/promote_atlas_state.py")
    d = tmp_path / "atlas"
    d.mkdir()
    panels = [{"file": "p.html", "status": "AVAILABLE"}]
    sha = hashlib.sha256(json.dumps(panels, sort_keys=True, default=str).encode()).hexdigest()[:16]
    manifest = {"figure_state": "generated", "panels": panels, "sha256": sha}
    m_path = d / "manifest.json"
    m_path.write_bytes((json.dumps(manifest, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8"))
    mod.promote(d, "validated", "test crlf preservation")
    _assert_crlf(m_path)


def test_gen_methods_055_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("gen_methods_055_crlf", "scripts/gen_methods_055.py")
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    (res_dir / "sample.json").write_text(
        json.dumps({"scenario": "s", "level": "RELATIVE_PROXY", "_meta": {"jaxfne_version": "0.1", "runner": "r"}}),
        encoding="utf-8",
    )
    out = tmp_path / "methods_055.md"
    out.write_bytes(b"# old\r\n")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "RES", res_dir)
    monkeypatch.setattr(mod, "OUT", out)
    monkeypatch.setattr(sys, "argv", ["gen_methods_055.py"])
    assert mod.main() == 0
    _assert_crlf(out)


def test_generate_public_surface_contract_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("generate_public_surface_contract_crlf", "scripts/generate_public_surface_contract.py")
    out = tmp_path / "public_surface_contract_v0413.json"
    out.write_bytes(b'{"old": true}\r\n')
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "OUT", out)
    assert mod.main([]) == 0
    _assert_crlf(out)


def test_write_mcc3_seedfix_digest_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("write_mcc3_seedfix_digest_crlf", "scripts/write_mcc3_seedfix_digest.py")
    out = tmp_path / "digest.json"
    out.write_bytes(b'{"old": true}\r\n')
    post_p048 = tmp_path / "post_p048.json"
    post_p048.write_text(
        json.dumps({"firing_frozen_theta": {"A": {}}, "abc_table_frozen_theta": {"A": 1}}),
        encoding="utf-8",
    )
    fake_model = SimpleNamespace(
        tune=lambda **kw: SimpleNamespace(best_parameters={"k": 1.0}),
    )
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "OUT", out)
    monkeypatch.setattr(mod, "POST_P048", post_p048)
    monkeypatch.setattr(mod, "git_head", lambda: "0" * 40)
    monkeypatch.setattr(mod.J, "construct", lambda cfg: fake_model)
    monkeypatch.setattr(
        mod.M3,
        "run_condition",
        lambda *a, **kw: {
            "population_rate_hz": 5.0,
            "E_rate_hz": 5.0,
            "I_rate_hz": 5.0,
            "spike_total": 10,
        },
    )
    assert mod.main() == 0
    _assert_crlf(out)


def test_run_heterogeneous_emitters_etude_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("run_heterogeneous_emitters_etude_crlf", "scripts/run_heterogeneous_emitters_etude.py")
    protocol = tmp_path / "protocol.md"
    protocol.write_bytes(b"# protocol\n")
    out = tmp_path / "out"
    out.mkdir()
    targets = [out / "metrics.json", out / "provenance.json", out / "gap_review.md", out / "manifest.json"]
    for p in targets:
        p.write_bytes(b"old\r\n")

    n_steps = 40
    monkeypatch.setattr(mod, "OUT", out)
    monkeypatch.setattr(mod, "PROTOCOL", protocol)
    monkeypatch.setattr(mod, "DURATION_MS", 20.0)
    monkeypatch.setattr(mod, "BURN_IN_MS", 5.0)
    monkeypatch.setattr(mod, "_git_head", lambda: "0" * 40)

    def fake_sim(family: str, n: int):
        return {
            "family": family,
            "V": np.zeros((n_steps, n), dtype=np.float32),
            "spikes": np.ones((n_steps, n), dtype=np.float32),
            "Q": np.full((n_steps, n), 1.0 if family == "izh" else 2.0, dtype=np.float32),
            "positions": np.zeros((n, 3), dtype=np.float32),
            "column_height_mm": 1.0,
            "source_calibration_status": f"uncalibrated_{family}",
            "emitter_family": family,
            "native_state": family,
            "hei_error": False,
        }

    monkeypatch.setattr(mod, "simulate_izh", lambda dur, u: fake_sim("izhikevich", mod.N_IZH))
    monkeypatch.setattr(mod, "simulate_hei", lambda dur, u: fake_sim("homeostatic_ei", mod.N_HEI))
    monkeypatch.setattr(mod, "fi_curve", lambda family: [{"amplitude_native": 0.0, "rate_hz": 1.0, "finite_Q": True}])
    monkeypatch.setattr(mod, "psd_of", lambda arr, freqs: np.ones((len(freqs), 1), dtype=np.float32))
    monkeypatch.setattr(
        mod,
        "save_matplotlib_evidence_figure",
        lambda fig, path, dpi=140: Path(path).write_bytes(b"PNG"),
    )
    mod.main()
    for p in targets:
        _assert_crlf(p)


def test_run_multiscale_observation_etude_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("run_multiscale_observation_etude_crlf", "scripts/run_multiscale_observation_etude.py")
    protocol = tmp_path / "protocol.md"
    protocol.write_bytes(b"# protocol\n")
    out = tmp_path / "out"
    out.mkdir()
    targets = [out / "metrics.json", out / "provenance.json", out / "gap_review.md", out / "manifest.json"]
    for p in targets:
        p.write_bytes(b"old\r\n")

    n_steps, n_neurons = 40, 6
    pos = np.linspace(0.0, 1.0, n_neurons, dtype=np.float32)[:, None] * np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    fake_model = SimpleNamespace(
        params={"positions": pos, "column_height_mm": 1.0},
        simulate=lambda sim: SimpleNamespace(
            sources=np.ones((n_steps, n_neurons), dtype=np.float32),
            V_m=np.zeros((n_steps, n_neurons), dtype=np.float32),
            spikes=np.ones((n_steps, n_neurons), dtype=np.float32),
        ),
    )
    monkeypatch.setattr(mod, "OUT", out)
    monkeypatch.setattr(mod, "PROTOCOL", protocol)
    monkeypatch.setattr(mod, "DURATION_MS", 20.0)
    monkeypatch.setattr(mod, "BURN_IN_MS", 5.0)
    monkeypatch.setattr(mod, "_git_head", lambda: "0" * 40)
    monkeypatch.setattr(mod.jtfne, "construct", lambda cfg: fake_model)
    monkeypatch.setattr(mod, "psd_of", lambda arr, freqs: np.ones((len(freqs), 1), dtype=np.float32))
    monkeypatch.setattr(
        mod,
        "spectrolaminar_motif_heatmap",
        lambda *a, **kw: SimpleNamespace(),
    )
    monkeypatch.setattr(
        mod,
        "plot_laminar_readout_array",
        lambda *a, **kw: SimpleNamespace(),
    )
    monkeypatch.setattr(
        mod,
        "save_matplotlib_evidence_figure",
        lambda fig, path, dpi=140: Path(path).write_bytes(b"PNG"),
    )
    mod.main()
    for p in targets:
        _assert_crlf(p)


def test_consolidate_hdp_controllability_etude_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("consolidate_hdp_crlf", "scripts/consolidate_hdp_controllability_etude.py")
    diag = tmp_path / "diag"
    diag.mkdir()
    receipts = {}
    for k in mod.FROZEN_RECEIPTS:
        p = diag / f"{k}.json"
        p.write_text("{}", encoding="utf-8")
        receipts[k] = p
    (diag / "hdp_mvc_etude.png").write_bytes(b"PNG")

    etude_dir = tmp_path / "etude"
    etude_dir.mkdir()
    targets = [etude_dir / "metrics.json", etude_dir / "manifest.json", etude_dir / "README.md"]
    for p in targets:
        p.write_bytes(b"old\r\n")

    monkeypatch.setattr(mod, "DIAG", diag)
    monkeypatch.setattr(mod, "ETUDE_DIR", etude_dir)
    monkeypatch.setattr(mod, "FROZEN_RECEIPTS", receipts)
    monkeypatch.setattr(mod, "DOCS_MD", tmp_path / "docs.md")
    monkeypatch.setattr(mod, "compact_metrics", lambda e, s, a: {"ok": True})
    monkeypatch.setattr(mod, "build_manifest", lambda e: {"repository": {"branch": "b", "sha": "0" * 40}})
    monkeypatch.setattr(sys, "argv", ["consolidate_hdp_controllability_etude.py"])
    assert mod.main() == 0
    for p in targets:
        _assert_crlf(p)


def test_publication_figures_supplement_keeps_crlf(tmp_path, monkeypatch):
    mod = _load("publication_supplement_crlf", "scripts/publication_figures/supplement.py")
    expected_texts = [
        "S1_notation.md",
        "S2_calibration.json",
        "S2_calibration.md",
        "S5_reduction_identity.json",
        "S5_reduction_identity.md",
        "S12_vogels_p3.json",
        "S12_vogels_p3.md",
        "S13_pcl_fig3.json",
        "S13_pcl_fig3.md",
        "S14_gsdr_fit.json",
        "S14_gsdr_fit.md",
        "S16_destexhe2009.json",
        "S16_destexhe2009.md",
        "S4_neuronal_tensor.json",
        "S4_neuronal_tensor.md",
    ]
    for name in expected_texts:
        (tmp_path / name).write_bytes(b"old\r\n")

    mod.write_s1(tmp_path)
    mod.write_s2(tmp_path)

    fake_id_mod = SimpleNamespace(
        _core_rule_names=lambda: ["rule_a"],
        _case=lambda name: SimpleNamespace(moves_weights=True),
    )
    monkeypatch.setattr(mod, "load_identity_module", lambda: fake_id_mod)
    monkeypatch.setattr(
        mod,
        "identity_rows",
        lambda m: [
            {
                "rule": "rule_a",
                "family": "izhikevich",
                "spike_mismatches_zero_drive": 0,
                "max_abs_dw_zero_drive": 0.0,
                "max_abs_dw_all_false_mask": 0.0,
                "max_abs_dw_nonzero_params": 0.5,
            }
        ],
    )
    monkeypatch.setattr(mod, "plot_s5", lambda rows, path: Path(path).write_bytes(b"PNG"))
    mod.write_s5(tmp_path)

    scores = tmp_path / "scores"
    scores.mkdir()
    s12_score = scores / "s12.json"
    s12_score.write_text(
        json.dumps(
            {
                "seeds": [0],
                "CONV": {"per_seed": {"0": {"b_hz_s": 0.0, "se_hz_s": 0.1}}},
                "R-E": {"per_seed_z_hz": {"0": 3.0}, "z_hz": 3.0},
                "O-DROP": {"before_hz": 10.0, "ratio": 3.0},
                "verdict": "closes",
            }
        ),
        encoding="utf-8",
    )
    mod.write_s12(tmp_path, score_path=s12_score)

    v4_p, v5_p, r5_p = scores / "v4.json", scores / "v5.json", scores / "r5.json"
    v4_p.write_text(
        json.dumps({k: False for k in mod.S13_V4_KEYS}),
        encoding="utf-8",
    )
    v5_p.write_text(
        json.dumps(
            {
                kind: {
                    "frac": 0.5,
                    "sse": 1.0,
                    "sse_flat": 2.0,
                    "pass_frac": 0.8,
                    "guard": True,
                    "t2_pass": False,
                }
                for kind in ("simple", "complex")
            }
        ),
        encoding="utf-8",
    )
    r5_p.write_text(
        json.dumps(
            {
                "verdict": "PASS",
                "rows": [
                    {
                        "file": "f1",
                        "n_events": 1,
                        "simple_numba": 1,
                        "simple_core": 1,
                        "complex_numba": 1,
                        "complex_core": 1,
                        "core_equal": True,
                        "ctl_differs": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    mod.write_s13(tmp_path, v4_path=v4_p, v5_path=v5_p, r5_path=r5_p)

    s14_score = scores / "s14.json"
    s14_score.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "seed": s,
                        "loss_g0": 1.0,
                        "loss_g30": 0.1,
                        "kappa_mean": 0.05,
                        "kappa_min": 0.01,
                        "kappa_max": 0.09,
                        "rate_mean_hz": 10.0,
                        "G2": True,
                        "G3": True,
                    }
                    for s in range(4)
                ],
                "verdict": "PASS",
            }
        ),
        encoding="utf-8",
    )
    mod.write_s14(tmp_path, score_path=s14_score)

    s16_score = scores / "s16.json"
    s16_score.write_text(
        json.dumps(
            {
                "rows": [
                    {"seed": s, "alive": True, "e2": 0.01, "e3": 0.005, "rate_hz_all": 10.0}
                    for s in range(4)
                ],
                "C1": True,
                "verdict": "PASS",
            }
        ),
        encoding="utf-8",
    )
    mod.write_s16(tmp_path, score_path=s16_score)

    mod.write_s4(tmp_path)

    for name in expected_texts:
        _assert_crlf(tmp_path / name)


def test_plot_frozen_etude_panels_keeps_crlf(tmp_path):
    mod = _load("plot_frozen_etude_panels_crlf", "scripts/plot_frozen_etude_panels.py")
    panel = tmp_path / "panel.html"
    manifest = tmp_path / "manifest.json"
    index = tmp_path / "index.html"
    for p in (panel, manifest, index):
        p.write_bytes(b"old\r\n")

    fake_fig = SimpleNamespace(to_html=lambda **kw: "<div>\nplot\n</div>\n")
    nbytes = mod._write(fake_fig, tmp_path, "panel.html")
    assert nbytes > 0
    mod.finalize(
        tmp_path,
        "experiment_a",
        "Experiment A",
        [{"panel": "P", "evidence": "OBSERVED", "bytes": nbytes, "file": "panel.html"}],
        {},
    )
    for p in (panel, manifest):
        _assert_crlf(p)
    # index.html is a single-line HTML template with no newlines; if title/cards had newlines,
    # write_text_keep_eol would emit CRLF. Verify single-line output has no stray CR/LF.
    idx_raw = index.read_bytes()
    assert idx_raw.startswith(b"<!DOCTYPE html>") and b"\n" not in idx_raw and b"\r" not in idx_raw
