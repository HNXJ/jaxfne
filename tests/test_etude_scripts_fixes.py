"""Red-first regression tests for reliability fixes in etude and scientific scripts."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_module_level_assert(rel: str) -> bool:
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.Assert) for node in tree.body)


def _has_any_assert(rel: str) -> bool:
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    return any(isinstance(node, ast.Assert) for node in ast.walk(tree))


# ---------------------------------------------------------------------------
# scripts/_eol.py
# ---------------------------------------------------------------------------


def test_eol_write_bytes_atomic_preserves_bytes_and_mode(tmp_path, monkeypatch):
    from scripts import _eol

    assert hasattr(_eol, "write_bytes"), "scripts._eol.write_bytes helper missing"
    target = tmp_path / "nested" / "payload.bin"
    target.parent.mkdir()
    target.write_bytes(b"old\r\ndata\r\n")
    os.chmod(target, 0o755)

    replaces: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    _eol.write_bytes(target, b"new\r\nline\n")

    assert len(replaces) == 1
    assert replaces[0][1] == target
    assert target.read_bytes() == b"new\r\nline\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert list(target.parent.glob("*.tmp")) == []


def test_eol_write_bytes_refuses_symlinks_and_cleans_up_on_failure(tmp_path, monkeypatch):
    from scripts import _eol

    real = tmp_path / "real.txt"
    real.write_bytes(b"keep")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        _eol.write_bytes(link, b"overwrite")
    assert real.read_bytes() == b"keep"

    dangling = tmp_path / "dangling.txt"
    dangling.symlink_to(tmp_path / "missing.txt")
    with pytest.raises(ValueError, match="symlink"):
        _eol.write_bytes(dangling, b"overwrite")

    target = tmp_path / "fail.txt"
    target.write_bytes(b"original")

    def boom(_src, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        _eol.write_bytes(target, b"updated")
    assert target.read_bytes() == b"original"
    assert list(tmp_path.glob("*.tmp")) == []


def test_eol_write_text_keep_eol_atomic_and_refuses_symlink(tmp_path, monkeypatch):
    from scripts._eol import write_text_keep_eol

    real = tmp_path / "real.txt"
    real.write_bytes(b"a\r\nb\r\n")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        write_text_keep_eol(link, "x\ny\n")
    assert real.read_bytes() == b"a\r\nb\r\n"

    target = tmp_path / "out.txt"
    target.write_bytes(b"old\r\n")
    replaces: list[Path] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append(Path(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    write_text_keep_eol(target, "one\ntwo\n")
    assert replaces == [target]
    assert target.read_bytes() == b"one\r\ntwo\r\n"


# ---------------------------------------------------------------------------
# scripts/build_v037_source_column_3d.py
# ---------------------------------------------------------------------------


def test_v037_readout_panels_uses_field_lfp_proxy_and_handles_none_sources(monkeypatch):
    pytest.importorskip("plotly")
    mod = _load("v037_fix", "scripts/build_v037_source_column_3d.py")

    t = np.arange(10, dtype=np.float32) * 0.1
    spikes = np.zeros((10, 4), dtype=np.float32)
    v_m = np.full((10, 4), 100.0, dtype=np.float32)
    lfp = np.column_stack([np.full(10, float(c), dtype=np.float32) for c in range(4)])

    captured: dict = {}

    def fake_panels(t_ms, source_mean, bin_times, rates, lfp_proxy, *args, **kwargs):
        captured["source_mean"] = source_mean
        captured["lfp_proxy"] = lfp_proxy
        return SimpleNamespace()

    monkeypatch.setattr(mod.jtfne.vis, "column_readout_panels", fake_panels)

    sig = SimpleNamespace(
        spikes=spikes,
        V_m=v_m,
        sources=None,
        time_ms=t,
        field=SimpleNamespace(lfp_proxy=lfp),
    )
    mod.create_readout_panels(sig)
    np.testing.assert_array_equal(captured["source_mean"], np.zeros(10, dtype=np.float32))
    np.testing.assert_array_equal(captured["lfp_proxy"], lfp[:, 2])

    # Fail loudly when signals.field is None or lfp_proxy is missing/empty.
    for bad_field in (None, SimpleNamespace(), SimpleNamespace(lfp_proxy=None), SimpleNamespace(lfp_proxy=np.empty((0, 4)))):
        bad_sig = SimpleNamespace(spikes=spikes, V_m=v_m, sources=None, time_ms=t, field=bad_field)
        with pytest.raises(ValueError, match="lfp_proxy|field"):
            mod.create_readout_panels(bad_sig)


def test_v037_simulate_column_records_fields_and_main_writes_manifest_atomically(tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    mod = _load("v037_fix_io", "scripts/build_v037_source_column_3d.py")

    sim_kwargs: dict = {}
    monkeypatch.setattr(mod.jtfne, "construct", lambda cfg: object())

    def fake_simulate(model, **kwargs):
        sim_kwargs.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(mod.jtfne, "simulate", fake_simulate)
    mod.simulate_column(object())
    assert sim_kwargs.get("record_fields") is True

    fake_fig = SimpleNamespace(write_html=lambda path, include_plotlyjs="cdn": Path(path).write_text("<html></html>", encoding="utf-8"))
    monkeypatch.setattr(mod, "build_column_config", lambda n_per_layer=12: object())
    monkeypatch.setattr(mod, "simulate_column", lambda cfg: (object(), object()))
    monkeypatch.setattr(mod, "extract_neuron_metadata", lambda sig, n_per_layer=12: {"neuron_ids": [0]})
    monkeypatch.setattr(mod, "create_readout_panels", lambda sig: fake_fig)
    fake_manifest = {
        "ok": True,
        "unit": "\u00b5V",
        "n_neurons": 1,
        "mean_population_rate_hz": 0.0,
        "all_outputs_finite": True,
        "duration_ms": 1.0,
    }
    monkeypatch.setattr(mod, "create_manifest", lambda cfg, sig, meta: fake_manifest)

    replaces: list[Path] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append(Path(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    mod.main(output_dir=tmp_path)
    manifest_path = tmp_path / "v037_source_column_manifest.json"
    assert manifest_path in replaces
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == fake_manifest


# ---------------------------------------------------------------------------
# scripts/snt_pipeline.py
# ---------------------------------------------------------------------------


def test_snt_pipeline_has_no_asserts_and_exits_nonzero_on_failure(monkeypatch):
    assert not _has_any_assert("scripts/snt_pipeline.py"), "snt_pipeline.py must not rely on assert"
    mod = _load("snt_pipeline_fix", "scripts/snt_pipeline.py")
    assert hasattr(mod, "main"), "snt_pipeline.py should expose main() -> int"

    monkeypatch.setattr(mod, "snt_1_major_sanity", lambda: {"stable": True, "h_finite": True})
    monkeypatch.setattr(mod, "snt_2_homeostatic_ei", lambda: {"stable": False, "h_finite": True})
    assert mod.main() == 1

    monkeypatch.setattr(mod, "snt_2_homeostatic_ei", lambda: {"stable": True, "h_finite": True})
    assert mod.main() == 0


# ---------------------------------------------------------------------------
# scripts/hdp_v2_rho_sweep.py
# ---------------------------------------------------------------------------


def test_hdp_v2_rho_sweep_propagates_unexpected_errors_and_handles_numerical(tmp_path, monkeypatch):
    assert not _has_module_level_assert("scripts/hdp_v2_rho_sweep.py")
    mod = _load("hdp_sweep_fix", "scripts/hdp_v2_rho_sweep.py")
    monkeypatch.setattr(mod, "RHO_CANDIDATES", [0.1])
    monkeypatch.setattr(
        mod,
        "PRESET_SPECS",
        {"default": {**mod.PRESET_SPECS["default"], "n_seeds": 1}},
    )

    def raise_bug(pk, rho, seed, overrides):
        raise KeyError("unexpected bug")

    monkeypatch.setattr(mod, "_run_one", raise_bug)
    with pytest.raises(KeyError, match="unexpected bug"):
        mod.sweep_preset("default", {}, tmp_path / "out.csv")

    def raise_numeric(pk, rho, seed, overrides):
        raise FloatingPointError("overflow")

    monkeypatch.setattr(mod, "_run_one", raise_numeric)
    rows = mod.sweep_preset("default", {}, tmp_path / "num.csv")
    assert len(rows) == 1
    assert np.isnan(rows[0]["H_mean"])
    assert rows[0]["passes"] == 0


# ---------------------------------------------------------------------------
# scripts/ed10_release_archive_receipt.py
# ---------------------------------------------------------------------------


def test_ed10_git_timeout_and_fail_closed(monkeypatch):
    assert not _has_module_level_assert("scripts/ed10_release_archive_receipt.py")
    mod = _load("ed10_fix", "scripts/ed10_release_archive_receipt.py")

    timeouts: list = []

    def fake_ok(cmd, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        return SimpleNamespace(stdout="abc123\n")

    monkeypatch.setattr(mod.subprocess, "run", fake_ok)
    assert mod._git(["rev-parse", "HEAD"]) == "abc123"
    assert timeouts == [60]

    for exc in (
        subprocess.CalledProcessError(1, ["git"]),
        FileNotFoundError("git"),
        subprocess.TimeoutExpired(["git"], 60),
    ):
        def fake_fail(cmd, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(mod.subprocess, "run", fake_fail)
        with pytest.raises(RuntimeError, match="git"):
            mod._git(["rev-parse", "HEAD"])
        with pytest.raises(RuntimeError, match="git"):
            mod._provenance()


# ---------------------------------------------------------------------------
# git subprocess timeouts + repo guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rel", "fn_name"),
    [
        ("scripts/run_heterogeneous_emitters_etude.py", "_git_head"),
        ("scripts/run_multiscale_observation_etude.py", "_git_head"),
        ("scripts/write_mcc3_seedfix_digest.py", "git_head"),
    ],
)
def test_etude_git_head_has_timeout_and_no_module_assert(rel, fn_name, monkeypatch):
    assert not _has_module_level_assert(rel)
    mod = _load(f"mod_{Path(rel).stem}", rel)
    calls: list[dict] = []

    def fake_check_output(cmd, **kwargs):
        calls.append(kwargs)
        return "deadbeef\n"

    monkeypatch.setattr(mod.subprocess, "check_output", fake_check_output)
    assert getattr(mod, fn_name)() == "deadbeef"
    assert calls[0].get("timeout") == 60
    assert calls[0].get("encoding") == "utf-8"


# ---------------------------------------------------------------------------
# Strict JSON loaders + atomic workflow manifest write
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "scripts/write_mcc3_seedfix_digest.py",
        "scripts/cortical_column_localized_workflow.py",
        "scripts/run_experiment_a.py",
        "scripts/rerun_etude_figures.py",
    ],
)
def test_strict_json_loaders_reject_nan_inf_and_duplicate_keys(rel, tmp_path):
    assert not _has_module_level_assert(rel)
    mod = _load(f"strict_json_{Path(rel).stem}", rel)
    assert hasattr(mod, "_load_json_strict"), f"{rel} missing _load_json_strict"

    for bad in (
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"a": 1, "a": 2}',
    ):
        p = tmp_path / "bad.json"
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            mod._load_json_strict(p)

    good = tmp_path / "good.json"
    good.write_text('{"note": "caf\u00e9"}', encoding="utf-8")
    assert mod._load_json_strict(good) == {"note": "caf\u00e9"}


def test_cortical_column_workflow_no_assert_and_atomic_save(tmp_path, monkeypatch):
    assert not _has_any_assert("scripts/cortical_column_localized_workflow.py")
    mod = _load("cc_workflow_fix", "scripts/cortical_column_localized_workflow.py")

    import jax.numpy as jnp

    emitter = SimpleNamespace(
        a=jnp.zeros(2),
        b=jnp.zeros(2),
        c=jnp.zeros(2),
        d=jnp.zeros(2),
        drive=jnp.zeros(2),
        sign=jnp.ones(2),
        W=jnp.zeros((2, 2)),
        v0=jnp.zeros(2),
        u0=jnp.zeros(2),
        source_scale=jnp.ones(2),
        labels=("E", "PV"),
        layer_labels=("L2/3", "L4"),
        source_calibration_status="proxy",
    )
    edges = SimpleNamespace(
        pre=jnp.zeros(1, dtype=jnp.int32),
        post=jnp.ones(1, dtype=jnp.int32),
        weight=jnp.ones(1),
        receptor_index=jnp.zeros(1, dtype=jnp.int32),
        tau_ms=jnp.ones(1),
        source_calibration_status="proxy",
    )
    model = SimpleNamespace(
        params={"emitter": emitter, "edge_list": edges, "positions": jnp.zeros((2, 3))},
        static={},
        cfg=SimpleNamespace(metadata={"unit": "\u00b5V"}),
    )

    replaces: list[Path] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaces.append(Path(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    ckpt = tmp_path / "col"
    mod.save_column(model, str(ckpt))
    assert ckpt.with_suffix(".json") in replaces
    assert json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))["cfg_metadata"] == {"unit": "\u00b5V"}

    ckpt.with_suffix(".json").write_text('{"schema": "column_checkpoint_v1", "schema": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_column(str(ckpt), SimpleNamespace(metadata={}))
