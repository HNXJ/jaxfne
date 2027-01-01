"""Red-first regression tests for fail-closed script guards and output hygiene."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(name: str, filename: str) -> types.ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_optimize_import_guard(tmp_path: pathlib.Path, script_name: str) -> subprocess.CompletedProcess[str]:
    fake_pkg = tmp_path / "site-packages" / "jaxfne"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("__all__ = []\n__version__ = '0.0.0'\n", encoding="utf-8")

    driver = tmp_path / f"check_{script_name}"
    script_path = SCRIPTS_DIR / script_name
    driver.write_text(
        "\n".join([
            "import importlib.util",
            "import pathlib",
            "import sys",
            f"fake_init = pathlib.Path({str(fake_pkg / '__init__.py')!r})",
            "spec = importlib.util.spec_from_file_location('jaxfne', fake_init)",
            "mod = importlib.util.module_from_spec(spec)",
            "sys.modules['jaxfne'] = mod",
            "spec.loader.exec_module(mod)",
            f"script = pathlib.Path({str(script_path)!r})",
            "s_spec = importlib.util.spec_from_file_location('target_script', script)",
            "s_mod = importlib.util.module_from_spec(s_spec)",
            "s_spec.loader.exec_module(s_mod)",
        ]) + "\n",
        encoding="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-O", str(driver)],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )


class _BrokenArray:
    def __array__(self, dtype=None):
        raise RuntimeError("boom array conversion")


class _BrokenField:
    @property
    def lfp_proxy(self):
        raise RuntimeError("boom lfp")

    @property
    def csd_proxy(self):
        raise RuntimeError("boom csd")

    @property
    def phi_e_proxy(self):
        raise RuntimeError("boom phi_e")

    @property
    def source_proxy(self):
        raise RuntimeError("boom source_proxy")

    @property
    def contact_depths(self):
        raise RuntimeError("boom contact_depths")


class _BrokenManifest:
    def get(self, key, default=None):
        raise RuntimeError(f"boom manifest {key}")


# ---------------------------------------------------------------------------
# generate_tutorial_figures.py
# ---------------------------------------------------------------------------


def test_tutorial_figures_repo_import_guard_survives_optimize(tmp_path):
    proc = _run_optimize_import_guard(tmp_path, "generate_tutorial_figures.py")
    assert proc.returncode != 0
    assert "RuntimeError" in proc.stderr
    assert "P-025" in proc.stderr


def test_tutorial_figures_safe_to_numpy_fails_loudly():
    mod = _load_script("gtf_safe_np", "generate_tutorial_figures.py")
    with pytest.raises(RuntimeError, match="boom array conversion"):
        mod.safe_to_numpy(_BrokenArray())


@pytest.mark.parametrize(
    ("fn_name", "use_manifest"),
    [
        ("gen_lfp_proxy_trace", False),
        ("gen_csd_proxy_heatmap", False),
        ("gen_phi_e_proxy_heatmap", False),
        ("gen_source_proxy_spatial", False),
        ("gen_conservation_diagnostics", True),
        ("gen_contact_depths_profile", False),
    ],
)
def test_tutorial_figures_generators_fail_loudly(tmp_path, fn_name, use_manifest):
    mod = _load_script(f"gtf_{fn_name}", "generate_tutorial_figures.py")
    fn = getattr(mod, fn_name)
    if use_manifest:
        with pytest.raises(RuntimeError, match="boom manifest"):
            fn(_BrokenManifest(), tmp_path)
    else:
        signals = SimpleNamespace(field=_BrokenField())
        with pytest.raises(RuntimeError, match="boom"):
            fn(signals, tmp_path)


def test_tutorial_figures_main_does_not_swallow_generator_errors(monkeypatch, tmp_path):
    mod = _load_script("gtf_main_err", "generate_tutorial_figures.py")
    monkeypatch.setattr(mod, "simulate", lambda: (SimpleNamespace(), {}))

    def _boom(_arg, _out):
        raise RuntimeError("generator exploded")

    monkeypatch.setattr(mod, "gen_spike_raster", _boom)
    monkeypatch.setattr(sys, "argv", ["generate_tutorial_figures.py", "--output-dir", str(tmp_path / "figs")])
    with pytest.raises(RuntimeError, match="generator exploded"):
        mod.main()


def test_tutorial_figures_exit_code_1_and_relative_manifest_path(monkeypatch, tmp_path):
    mod = _load_script("gtf_exit_code", "generate_tutorial_figures.py")
    out_dir = tmp_path / "custom_figs"

    monkeypatch.setattr(mod, "simulate", lambda: (SimpleNamespace(), {}))

    def _make_one(_arg, out):
        p = out / "01_spike_raster.png"
        p.write_bytes(b"png")
        return {"filename": "01_spike_raster.png", "title": "Spike Raster", "type": "behavioral", "uses_real_data": True}

    def _skip(_arg, _out):
        return None

    for name in (
        "gen_voltage_traces",
        "gen_source_proxy_heatmap",
        "gen_lfp_proxy_trace",
        "gen_csd_proxy_heatmap",
        "gen_phi_e_proxy_heatmap",
        "gen_source_proxy_spatial",
        "gen_conservation_diagnostics",
        "gen_contact_depths_profile",
        "gen_firing_rate_raster",
        "gen_status_summary",
        "gen_spectral_summary",
    ):
        monkeypatch.setattr(mod, name, _skip)
    monkeypatch.setattr(mod, "gen_spike_raster", _make_one)
    monkeypatch.setattr(sys, "argv", ["generate_tutorial_figures.py", "--output-dir", str(out_dir)])

    rc = mod.main()
    assert rc == 1

    manifest = json.loads((out_dir / "figure_manifest.json").read_text(encoding="utf-8"))
    assert manifest["figures"][0]["path"] == "01_spike_raster.png"
    assert not list(out_dir.glob("*.tmp"))

    repo_rel = mod._manifest_figure_path(mod.ROOT_DIR / "docs" / "_static" / "tutorial_figures", "01_spike_raster.png")
    assert repo_rel == "docs/_static/tutorial_figures/01_spike_raster.png"


def test_tutorial_figures_manifest_rejects_nan_and_symlink(monkeypatch, tmp_path):
    mod = _load_script("gtf_atomic", "generate_tutorial_figures.py")
    out_dir = tmp_path / "figs"
    out_dir.mkdir()
    target = tmp_path / "real.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")
    link = out_dir / "figure_manifest.json"
    link.symlink_to(target)

    monkeypatch.setattr(mod, "simulate", lambda: (SimpleNamespace(spikes=np.array([])), {"run_status": float("nan")}))
    for name in (
        "gen_spike_raster",
        "gen_voltage_traces",
        "gen_source_proxy_heatmap",
        "gen_lfp_proxy_trace",
        "gen_csd_proxy_heatmap",
        "gen_phi_e_proxy_heatmap",
        "gen_source_proxy_spatial",
        "gen_conservation_diagnostics",
        "gen_contact_depths_profile",
        "gen_firing_rate_raster",
        "gen_status_summary",
        "gen_spectral_summary",
    ):
        monkeypatch.setattr(mod, name, lambda _arg, _out: None)

    monkeypatch.setattr(sys, "argv", ["generate_tutorial_figures.py", "--output-dir", str(out_dir)])
    with pytest.raises((ValueError, OSError)):
        mod.main()
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'

    link.unlink()
    link.write_text('{"sentinel": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        mod.main()
    assert link.read_text(encoding="utf-8") == '{"sentinel": 1}\n'
    assert not list(out_dir.glob("*.tmp"))


# ---------------------------------------------------------------------------
# generate_operator_inventory.py
# ---------------------------------------------------------------------------


def test_operator_inventory_repo_import_guard_survives_optimize(tmp_path):
    proc = _run_optimize_import_guard(tmp_path, "generate_operator_inventory.py")
    assert proc.returncode != 0
    assert "RuntimeError" in proc.stderr
    assert "P-025" in proc.stderr


def test_operator_inventory_contract_loader_fails_closed(monkeypatch, tmp_path):
    inv = _load_script("inv_strict", "generate_operator_inventory.py")
    contract = tmp_path / "contract.json"
    monkeypatch.setattr(inv, "CONTRACT_PATH", contract)

    with pytest.raises(FileNotFoundError):
        inv._load_public_tiers()

    for bad_text in (
        "{not json",
        '{"public_exports": ["A"], "compatibility_deprecations": {}, "x": NaN}',
        '{"public_exports": ["A"], "compatibility_deprecations": {}, "x": Infinity}',
        '{"public_exports": ["A"], "compatibility_deprecations": {}, "x": -Infinity}',
        '{"public_exports": ["A"], "public_exports": ["B"], "compatibility_deprecations": {}}',
        '["not", "an", "object"]',
        '{"public_exports": "not-a-list", "compatibility_deprecations": {}}',
        '{"public_exports": ["A"], "compatibility_deprecations": ["not-a-dict"]}',
    ):
        contract.write_text(bad_text, encoding="utf-8")
        with pytest.raises(ValueError):
            inv._load_public_tiers()

    contract.write_text(
        json.dumps({"public_exports": ["Foo"], "compatibility_deprecations": {"Bar": "legacy"}}),
        encoding="utf-8",
    )
    assert inv._load_public_tiers() == ({"Foo"}, {"Bar"})


def test_operator_inventory_atomic_write_refuses_symlink(monkeypatch, tmp_path):
    inv = _load_script("inv_symlink", "generate_operator_inventory.py")
    target = tmp_path / "real.md"
    target.write_bytes(b"keep\r\n")
    link = tmp_path / "operator_inventory.md"
    link.symlink_to(target)
    monkeypatch.setattr(inv, "OUTPUT_PATH", link)
    monkeypatch.setattr(inv, "ROOT_DIR", tmp_path)

    with pytest.raises(OSError, match="symlink"):
        inv.main()
    assert target.read_bytes() == b"keep\r\n"
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# benchmark_protocol_v1.py
# ---------------------------------------------------------------------------


def test_benchmark_device_summary_auto_uses_default_devices(monkeypatch):
    mod = _load_script("bench_dev", "benchmark_protocol_v1.py")
    calls: list[tuple] = []

    def _fake_devices(backend=None):
        calls.append((backend,))
        if backend == "auto":
            raise RuntimeError("Unknown backend: 'auto'")
        return [SimpleNamespace(platform="cpu", id=0)]

    monkeypatch.setattr(mod.jax, "devices", _fake_devices)
    assert mod._device_summary("auto")["devices"] == ["cpu:0"]
    assert mod._device_summary(None)["devices"] == ["cpu:0"]
    assert mod._device_summary("cpu")["devices"] == ["cpu:0"]
    assert calls == [(None,), (None,), ("cpu",)]


def test_benchmark_write_report_creates_parent_atomic_and_rejects_nan(tmp_path):
    mod = _load_script("bench_write", "benchmark_protocol_v1.py")
    out = tmp_path / "nested" / "dir" / "report.json"
    mod._write_report({"status": "ok"}, str(out))
    assert json.loads(out.read_text(encoding="utf-8")) == {"status": "ok"}
    assert not list(out.parent.glob("*.tmp"))

    with pytest.raises(ValueError):
        mod._write_report({"bad": float("nan")}, str(out))
    assert json.loads(out.read_text(encoding="utf-8")) == {"status": "ok"}

    link = tmp_path / "link.json"
    link.symlink_to(out)
    with pytest.raises(OSError, match="symlink"):
        mod._write_report({"status": "nope"}, str(link))
    assert json.loads(out.read_text(encoding="utf-8")) == {"status": "ok"}


# ---------------------------------------------------------------------------
# audit_vocabulary.py
# ---------------------------------------------------------------------------


def test_audit_vocabulary_tracks_unreadable_files_and_fails_closed(monkeypatch, tmp_path, capsys):
    mod = _load_script("audit_vocab_guard", "audit_vocabulary.py")
    (tmp_path / "README.md").write_text("Clean prose.\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bad.md").write_bytes(b"\xff\xfe\x00invalid utf8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    data = mod.scan(docs_only=True)
    assert data["unreadable_file_count"] == 1
    assert data["unreadable_files"][0]["path"] == "docs/bad.md"
    assert "unreadable" in capsys.readouterr().err.lower()

    assert mod.main(["--check"]) == 1
    out_check = capsys.readouterr().out
    assert "docs/bad.md" in out_check

    assert mod.main([]) == 1
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["unreadable_file_count"] == 1
    assert out_json["unreadable_files"][0]["path"] == "docs/bad.md"
