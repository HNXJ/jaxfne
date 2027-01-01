"""Guard tests for jaxfne.io, jaxfne.runtime, and jaxfne.compilation_cache."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
import types
import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

from jaxfne import compilation_cache
from jaxfne.io import _activity_regime_block, config_hash, json_safe, save_json, save_receipt


@dataclasses.dataclass
class _SampleDC:
    a: int
    b: str


@dataclasses.dataclass
class _UnpicklableFieldDC:
    name: str
    lock: threading.Lock


def test_save_json_preserves_existing_file_on_serialization_error(tmp_path, monkeypatch):
    target = tmp_path / "existing.json"
    original = '{"ok": true}\n'
    target.write_text(original, encoding="utf-8")

    def fail_json_safe(obj):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr("jaxfne.io.json_safe", fail_json_safe)
    with pytest.raises(RuntimeError, match="serialization failed"):
        save_json({"new": 1}, target)

    assert target.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_save_json_writes_via_atomic_replace(tmp_path, monkeypatch):
    target = tmp_path / "out.json"
    seen: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        seen.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    save_json({"k": 1}, target)

    assert len(seen) == 1
    assert Path(seen[0][1]) == target
    assert Path(seen[0][0]).parent == target.parent
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": 1}


def test_json_safe_handles_dataclass_type_and_instance():
    result_type = json_safe(_SampleDC)
    assert isinstance(result_type, str)

    result_inst = json_safe(_SampleDC(a=1, b="x"))
    assert result_inst == {"a": 1, "b": "x"}

    # Dataclass with non-deepcopyable field (lock) must not raise via asdict()
    result_lock = json_safe(_UnpicklableFieldDC(name="n", lock=threading.Lock()))
    assert result_lock["name"] == "n"
    assert isinstance(result_lock["lock"], str)


def test_json_safe_sorts_sets_and_frozensets_deterministically():
    assert json_safe({3, 1, 2}) == [1, 2, 3]
    assert json_safe(frozenset({"b", "a", "c"})) == ["a", "b", "c"]

    mixed = json_safe({1, "a", None, 2})
    assert isinstance(mixed, list)
    assert len(mixed) == 4

    # Cross-process determinism across PYTHONHASHSEED
    script = (
        "from jaxfne.io import config_hash; "
        "print(config_hash({'s': {'alpha', 'beta', 'gamma', 'delta'}, 'f': frozenset({1, 'a', None})}))"
    )
    hashes = set()
    for seed in ("1", "2", "3", "42", "999"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        hashes.add(out.stdout.strip())
    assert len(hashes) == 1


def test_json_safe_raises_on_colliding_dict_keys():
    with pytest.raises(ValueError, match="colliding"):
        json_safe({1: "int", "1": "str"})


def test_json_safe_preserves_numpy_bool_as_python_bool():
    t = json_safe(np.True_)
    f = json_safe(np.False_)
    assert type(t) is bool and t is True
    assert type(f) is bool and f is False
    arr_out = json_safe(np.array([True, False]))
    assert [type(x) for x in arr_out] == [bool, bool]
    assert arr_out == [True, False]
    encoded = json.dumps({"t": t, "f": f, "a": arr_out}, allow_nan=False)
    assert json.loads(encoded) == {"t": True, "f": False, "a": [True, False]}


def test_config_hash_stable_for_sets():
    assert config_hash({"s": {"c", "a", "b"}}) == config_hash({"s": frozenset({"b", "c", "a"})})


def test_activity_regime_block_handles_numpy_table_and_validates_time_grid():
    spikes = np.zeros((10, 2), dtype=np.float32)
    table_arr = np.array([{"cell_type": "E"}, {"cell_type": "PV"}], dtype=object)
    time_ok = np.arange(10, dtype=np.float64) * 0.5
    signals = types.SimpleNamespace(
        spikes=spikes,
        time_ms=time_ok,
        metadata={"neuron_metadata": table_arr},
    )
    block = _activity_regime_block(signals)
    assert block is not None
    assert set(block["populations"]) == {"E", "PV"}

    # Non-finite dt / time_ms
    for bad_time in (
        np.array([0.0, np.nan, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]),
        np.array([0.0, np.inf, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]),
        np.array([0.0, 0.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]),  # non-uniform
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # zero dt
    ):
        bad_sig = types.SimpleNamespace(
            spikes=spikes,
            time_ms=bad_time,
            metadata={"neuron_metadata": [{"cell_type": "E"}, {"cell_type": "PV"}]},
        )
        assert _activity_regime_block(bad_sig) is None


def test_activity_regime_block_sub_1e9_step_not_rounded_to_zero(monkeypatch):
    captured: list[float] = []
    import jaxfne.analysis.metrics as metrics_mod

    def spy_activity_regimes(arr, dt_ms, populations):
        captured.append(dt_ms)
        return {name: {"label": "silent"} for name in populations}

    monkeypatch.setattr(metrics_mod, "activity_regimes", spy_activity_regimes)
    spikes = np.zeros((4, 2), dtype=np.float32)
    time_ms = np.array([0.0, 1e-12, 2e-12, 3e-12], dtype=np.float64)
    signals = types.SimpleNamespace(
        spikes=spikes,
        time_ms=time_ms,
        metadata={"neuron_metadata": [{"cell_type": "E"}, {"cell_type": "PV"}]},
    )
    block = _activity_regime_block(signals)
    assert block is not None
    assert len(captured) == 1
    assert captured[0] > 0.0
    assert np.isclose(captured[0], 1e-12, rtol=1e-12)


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_save_receipt_refuses_dangling_symlink(tmp_path):
    link = tmp_path / "dangling.json"
    os.symlink(tmp_path / "missing_target.json", link)
    with pytest.raises(ValueError, match="receipt_file_exists"):
        save_receipt({"id": 1}, link, overwrite=False)
    assert link.is_symlink()
    assert not (tmp_path / "missing_target.json").exists()


def test_save_receipt_exclusive_create_raises_when_file_appears_concurrently(tmp_path, monkeypatch):
    target = tmp_path / "race.json"
    real_exists = Path.exists

    def fake_exists(self):
        if self == target:
            # Simulate rival creating file right after exists() check
            self.write_text('{"rival": true}\n', encoding="utf-8")
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    with pytest.raises(ValueError, match="receipt_file_exists"):
        save_receipt({"id": 2}, target, overwrite=False)
    assert json.loads(target.read_text(encoding="utf-8")) == {"rival": True}


def test_set_precision_policy_validates_dtype_and_reports_true_state(monkeypatch):
    from jaxfne.runtime import set_precision_policy

    orig_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        with pytest.raises(ValueError, match="float32"):
            set_precision_policy(dtype="float16", enable_x64=False)

        # Enable x64 first
        jax.config.update("jax_enable_x64", True)
        res_unchanged = set_precision_policy(dtype="float64", enable_x64=True)
        assert res_unchanged["x64_enabled"] is True
        assert res_unchanged["actual_dtype"] == "float64"
        assert res_unchanged["status"] == "unchanged"

        # Now disable x64 via set_precision_policy
        res_disable = set_precision_policy(dtype="float32", enable_x64=False)
        assert res_disable["x64_enabled"] is False
        assert res_disable["actual_dtype"] == "float32"
        assert res_disable["status"] == "set"
        assert bool(jax.config.read("jax_enable_x64")) is False

        # Second disable should report unchanged
        res_again = set_precision_policy(dtype="float32", enable_x64=False)
        assert res_again["status"] == "unchanged"

        # If update fails when x64 is True (non-strict), actual state must still be True/float64
        jax.config.update("jax_enable_x64", True)
        monkeypatch.delenv("JAXFNE_STRICT", raising=False)

        def fail_update(name, value):
            if name == "jax_enable_x64":
                raise RuntimeError("locked")

        monkeypatch.setattr(jax.config, "update", fail_update)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_fail = set_precision_policy(dtype="float32", enable_x64=False)
        assert res_fail["x64_enabled"] is True
        assert res_fail["actual_dtype"] == "float64"
        assert res_fail["status"] == "unchanged"
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    finally:
        monkeypatch.undo()
        jax.config.update("jax_enable_x64", orig_x64)


def test_set_precision_policy_strict_mode(monkeypatch):
    from jaxfne.runtime import set_precision_policy

    orig_x64 = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", False)
        monkeypatch.setenv("JAXFNE_STRICT", "1")
        with pytest.raises(ValueError, match="float64"):
            set_precision_policy(dtype="float64", enable_x64=False)

        def fail_update(name, value):
            if name == "jax_enable_x64":
                raise RuntimeError("locked")

        monkeypatch.setattr(jax.config, "update", fail_update)
        with pytest.raises(RuntimeError, match="locked"):
            set_precision_policy(dtype="float64", enable_x64=True)
    finally:
        monkeypatch.undo()
        jax.config.update("jax_enable_x64", orig_x64)


def test_private_cache_dir_normalizes_dotdot_without_creating_skipped_parent(tmp_path):
    skipped = tmp_path / "should_not_exist"
    target = skipped / ".." / "real_cache"
    result = compilation_cache._private_cache_dir(target)
    assert result == tmp_path / "real_cache"
    assert not skipped.exists()
    assert result.is_dir()


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_private_cache_dir_rejects_dangling_symlink_clearly(tmp_path):
    link = tmp_path / "dangling"
    os.symlink(tmp_path / "no_such_dir", link)
    with pytest.raises(FileNotFoundError, match="dangling symlink"):
        compilation_cache._private_cache_dir(link)


def test_enable_compilation_cache_rejects_overflow_min_compile_time_before_mutating(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(compilation_cache, "_filelock_available", lambda: True)
    options = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_compilation_cache_max_size",
        "jax_enable_compilation_cache",
    )
    saved = {k: getattr(jax.config, k) for k in options}
    try:
        for bad in (float("nan"), float("inf"), float("-inf"), -1.0, 10**400, True):
            with pytest.raises(ValueError, match="min_compile_time_secs"):
                compilation_cache.enable_compilation_cache(
                    tmp_path / "c", min_compile_time_secs=bad
                )
            assert {k: getattr(jax.config, k) for k in options} == saved
            assert not (tmp_path / "c").exists()
    finally:
        for k, v in saved.items():
            jax.config.update(k, v)


def test_enable_compilation_cache_rolls_back_on_exception_and_uses_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(compilation_cache, "_filelock_available", lambda: True)
    assert hasattr(compilation_cache, "_CACHE_CONFIG_LOCK")
    options = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_compilation_cache_max_size",
        "jax_enable_compilation_cache",
    )
    saved = {k: getattr(jax.config, k) for k in options}
    real_update = jax.config.update
    calls = {"n": 0}

    def flaky_update(name, value):
        if name == "jax_compilation_cache_max_size" and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("boom on max size")
        return real_update(name, value)

    try:
        monkeypatch.setattr(jax.config, "update", flaky_update)
        with pytest.raises(RuntimeError, match="boom on max size"):
            compilation_cache.enable_compilation_cache(tmp_path / "c", max_size_bytes=123456)
        assert {k: getattr(jax.config, k) for k in options} == saved
    finally:
        monkeypatch.undo()
        for k, v in saved.items():
            real_update(k, v)
