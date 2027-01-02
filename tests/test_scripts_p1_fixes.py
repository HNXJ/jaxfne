"""Red-first regression tests for runtime and logic fixes in scripts/."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
