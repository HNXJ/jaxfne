"""Regression guards for jaxfne.experiment_a."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jaxfne.experiment_a import canonical, observe, receipt
from jaxfne.experiment_a.canonical import CanonicalDataset, array_sha256, freeze_canonical_dataset
from jaxfne.experiment_a.metrics import r90_1d
from jaxfne.experiment_a.protocol import load_protocol_spec


def _tiny_dataset(n_steps: int = 10, n_neurons: int = 4, *, column_height_mm: float | None = 1.0) -> CanonicalDataset:
    Q = np.zeros((n_steps, n_neurons), dtype=np.float32)
    V = np.zeros((n_steps, n_neurons), dtype=np.float32)
    spikes = np.zeros((n_steps, n_neurons), dtype=np.float32)
    H = np.ones((n_steps, n_neurons), dtype=np.float32)
    positions = np.column_stack(
        [
            np.zeros(n_neurons, dtype=np.float32),
            np.zeros(n_neurons, dtype=np.float32),
            np.linspace(0.1, 0.9, n_neurons, dtype=np.float32),
        ]
    )
    time_ms = np.arange(n_steps, dtype=np.float32) * np.float32(0.5)
    return CanonicalDataset(
        seed=0,
        time_ms=time_ms,
        X_V_m=V,
        X_spikes=spikes,
        H=H,
        Q=Q,
        positions=positions,
        H_semantic="identity",
        cause_hashes={"Q": array_sha256(Q)},
        metadata={},
        package_head="test_guards",
        column_height_mm=column_height_mm,
    )


def test_run_observation_suite_rejects_short_duration_burn_in():
    ds = freeze_canonical_dataset(duration_ms=120.0, package_head="test_short_burn")
    with pytest.raises(ValueError, match="burn"):
        receipt.run_observation_suite(ds)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True, False, np.bool_(True)])
def test_run_observation_suite_rejects_invalid_dt_ms(bad_dt):
    spec = copy.deepcopy(load_protocol_spec())
    spec["neural_system"]["dt_ms"] = bad_dt
    ds = _tiny_dataset(n_steps=500)
    with pytest.raises(ValueError, match="dt_ms must be finite and > 0"):
        receipt.run_observation_suite(ds, spec=spec)


@pytest.mark.parametrize("bad_height", [0.0, -1.5, float("nan"), float("inf")])
def test_run_observation_suite_rejects_invalid_column_height(bad_height):
    ds = _tiny_dataset(n_steps=500, column_height_mm=bad_height)
    with pytest.raises(ValueError, match="column_height_mm"):
        receipt.run_observation_suite(ds)


def test_run_observation_suite_rejects_invalid_positions_shape():
    ds = _tiny_dataset(n_steps=500)
    bad_ds = replace(ds, positions=np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="positions"):
        receipt.run_observation_suite(bad_ds)


def test_run_observation_suite_passes_fs_from_dt_ms(monkeypatch):
    spec = copy.deepcopy(load_protocol_spec())
    spec["neural_system"]["dt_ms"] = 1.0
    ds = _tiny_dataset(n_steps=250)
    seen_fs: list[float] = []

    orig_psd_of = receipt.psd_of

    def _spy_psd_of(y, freqs, fs=receipt.FS):
        seen_fs.append(float(fs))
        return orig_psd_of(y, freqs, fs=fs)

    monkeypatch.setattr(receipt, "psd_of", _spy_psd_of)
    receipt.run_observation_suite(ds, spec=spec)
    assert seen_fs
    assert all(math.isclose(f, 1000.0) for f in seen_fs)


def test_write_b3_bundle_loads_spec_from_selected_spec_path(tmp_path, monkeypatch):
    spec_file = tmp_path / "b0_protocol_spec.json"
    spec_file.write_text("{}\n", encoding="utf-8")
    seen_paths: list = []

    def _fake_load(path=None):
        seen_paths.append(path)
        raise RuntimeError("stop_after_load")

    monkeypatch.setattr(receipt, "load_protocol_spec", _fake_load)
    with pytest.raises(RuntimeError, match="stop_after_load"):
        receipt.write_b3_bundle(bundle_root=tmp_path)
    assert seen_paths == [spec_file]


def test_r90_1d_returns_nan_when_weights_contain_nan():
    weights = np.array([1.0, float("nan"), 2.0], dtype=np.float64)
    z = np.array([0.1, 0.5, 0.9], dtype=np.float64)
    assert math.isnan(r90_1d(weights, z, 0.5))


def test_compare_value_distinguishes_bool_from_int():
    eq, _, diff = receipt._compare_value(True, 1, ".flag")
    assert not eq
    assert ".flag" in diff
    eq2, _, _ = receipt._compare_value(False, 0, ".flag")
    assert not eq2
    eq3, _, _ = receipt._compare_value(True, True, ".flag")
    assert eq3


@pytest.mark.parametrize(
    "old, new, expected_eq, expected_rel",
    [
        (1.0, float("inf"), False, float("inf")),
        (float("-inf"), float("inf"), False, float("inf")),
        (float("inf"), 1.0, False, float("inf")),
        (float("inf"), float("inf"), True, 0.0),
        (float("-inf"), float("-inf"), True, 0.0),
        (float("nan"), 1.0, False, float("inf")),
        (1.0, float("nan"), False, float("inf")),
        (float("nan"), float("nan"), False, float("inf")),
    ],
)
def test_compare_value_nonfinite_floats(old, new, expected_eq, expected_rel):
    eq, rel, diff = receipt._compare_value(old, new, ".metric")
    assert eq is expected_eq
    if math.isinf(expected_rel):
        assert math.isinf(rel)
    else:
        assert rel == expected_rel
    if expected_eq:
        assert diff == ""
    else:
        assert ".metric" in diff


def test_compare_value_nested_nonfinite_does_not_produce_nan_rel():
    eq_d, rel_d, diff_d = receipt._compare_value(
        {"a": float("nan"), "b": 1.0},
        {"a": 1.0, "b": 1.0},
    )
    assert not eq_d
    assert math.isinf(rel_d)
    assert ".a" in diff_d

    eq_l, rel_l, diff_l = receipt._compare_value([1.0, float("inf")], [1.0, float("-inf")])
    assert not eq_l
    assert math.isinf(rel_l)
    assert "[1]" in diff_l


def test_write_b3_bundle_outside_repo_root_uses_bundle_paths(tmp_path, monkeypatch):
    ds = _tiny_dataset(n_steps=4, n_neurons=2)
    zeros = np.zeros((2, 1), dtype=np.float32)
    fake_suite = {
        "r90": {"Q": 0.5},
        "distinct": {"lfp_vs_csd": 0.1},
        "b2_invariants": {"q_hash_invariant": True},
        "spectral_centroid_hz": {"Q": 10.0},
        "negative_control_max_abs": 0.0,
        "compilation_identity_max_abs": 0.0,
        "levels": {"A": True, "B": True, "C": True},
        "operator_status": {"lfp_ref": "relative_proxy"},
        "provenance": {"seed": 0},
        "observation_arrays": {
            "freqs": zeros,
            "psd_q": zeros,
            "psd_lfp": zeros,
            "psd_csd": zeros,
            "Y_eeg_sup": zeros,
            "Y_eeg_deep": zeros,
            "Y_meg": zeros,
            "Y_shallow": zeros,
            "Y_deep": zeros,
        },
    }
    monkeypatch.setattr(receipt, "freeze_canonical_dataset", lambda spec=None, package_head=None: ds)
    monkeypatch.setattr(receipt, "run_observation_suite", lambda dataset, spec=None: fake_suite)

    out = receipt.write_b3_bundle(bundle_root=tmp_path)
    assert out["receipt"]["manifest"] == str(tmp_path / "manifest.json")
    assert out["receipt"]["metrics"] == str(tmp_path / "metrics.json")


def test_load_frozen_canonical_dataset_reads_receipt_with_utf8(tmp_path, monkeypatch):
    ds = _tiny_dataset(n_steps=4, n_neurons=2)
    npz_path = tmp_path / "canonical_source.npz"
    receipt_path = tmp_path / "b1_canonical_receipt.json"
    canonical.write_canonical_npz(ds, npz_path)
    receipt_path.write_text('{"cause_hashes": {}}\n', encoding="utf-8")

    seen_encodings: list[str | None] = []
    orig_read_text = Path.read_text

    def _spy_read_text(self, encoding=None, errors=None):
        if self == receipt_path:
            seen_encodings.append(encoding)
        return orig_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", _spy_read_text)
    canonical.load_frozen_canonical_dataset(npz_path=npz_path, receipt_path=receipt_path, verify_hashes=True)
    assert seen_encodings == ["utf-8"]


def test_apply_independent_probe_raises_if_q_mutated(monkeypatch):
    ds = _tiny_dataset(n_steps=10, n_neurons=4)
    fake_field = SimpleNamespace(
        phi_e_proxy=np.zeros((10, 4), dtype=np.float32),
        contact_depths=np.linspace(0.0, 1.0, 4, dtype=np.float32),
    )

    def _mutating_probe(phi_e, **kwargs):
        ds.Q[0, 0] = 1.0
        return SimpleNamespace(data=np.zeros((10, 1), dtype=np.float32), report={})

    monkeypatch.setattr(observe, "lfp_proxy_probe", _mutating_probe)
    with pytest.raises(RuntimeError, match="Q mutated"):
        observe.apply_independent_probe(ds, fake_field, "lfp_contact_shallow")
