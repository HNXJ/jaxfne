"""Regression guards for spectrolaminar objectives, nulls, and synchrony checks."""

from __future__ import annotations

import numpy as np
import pytest

from jaxfne.objectives import (
    compute_synchrony_metric,
    spectrolaminar_objective,
    spectrolaminar_objective_factory,
    spectrolaminar_profile_score,
)

TARGET_AB = np.array([0.2, 0.3, 0.15, 0.1, 0.08, 0.05, 0.03, 0.02])
TARGET_GAMMA = np.array([0.05, 0.03, 0.08, 0.15, 0.2, 0.18, 0.12, 0.08])


def _readout() -> dict:
    return {"alpha_beta": TARGET_AB.copy(), "gamma": TARGET_GAMMA.copy()}


# ── H2: custom similarity_metric receives documented readout dict schema ─────


def test_custom_similarity_metric_receives_documented_schema_in_nulls():
    seen_null_keys: list[set[str]] = []
    seen_null_types: list[str] = []

    def metric(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        ab = r["alpha_beta"]
        gamma = r["gamma"]
        if "null_type" in r:
            seen_null_keys.append(set(r.keys()))
            seen_null_types.append(r["null_type"])
        t_ab, t_g = targets
        mse = float(np.mean((ab - t_ab) ** 2) + np.mean((gamma - t_g) ** 2))
        return float(100.0 * np.exp(-3.0 * mse))

    report = spectrolaminar_objective(
        _readout(),
        TARGET_AB,
        TARGET_GAMMA,
        nulls=["layer_shuffle"],
        null_n_samples=6,
        null_seed=0,
        similarity_metric=metric,
    )
    assert report["score_type"] == "null_normalized_similarity"
    assert len(seen_null_keys) == 6
    assert all({"alpha_beta", "gamma", "null_type"} <= k for k in seen_null_keys)
    assert all(t == "layer_shuffle" for t in seen_null_types)


# ── H3: null validation and total null failure fail closed ───────────────────


@pytest.mark.parametrize("bad_n", [0, -1, True, False, 2.5, "4"])
def test_non_empty_nulls_rejects_invalid_null_n_samples(bad_n):
    with pytest.raises(ValueError, match="null_n_samples"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=bad_n,
        )


def test_unknown_null_name_raises_value_error():
    with pytest.raises(ValueError, match="Unknown null type"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle", "not_a_real_null"],
            null_n_samples=4,
            null_seed=0,
        )


def test_zero_surviving_null_samples_fails_closed():
    def always_invalid(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        raise ValueError("invalid null draw")

    with pytest.raises(ValueError, match="0 of 5 survived"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=5,
            null_seed=0,
            similarity_metric=always_invalid,
        )


def test_zero_surviving_nan_null_samples_fails_closed():
    def always_nan(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        if "null_type" in r:
            return float("nan")
        return 50.0

    with pytest.raises(ValueError, match="0 of 5 survived"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=5,
            null_seed=0,
            similarity_metric=always_nan,
        )


def test_zero_surviving_null_samples_honors_min_valid_samples_error():
    def always_invalid(r: dict, targets: tuple[np.ndarray, np.ndarray]) -> float:
        raise ValueError("invalid null draw")

    with pytest.raises(ValueError, match="0 of 4 survived"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            nulls=["layer_shuffle"],
            null_n_samples=4,
            null_seed=0,
            null_min_valid_samples=3,
            similarity_metric=always_invalid,
        )


# ── H4: synchrony_bin_ms and synchrony_dt_ms forwarded ───────────────────────


def test_spectrolaminar_objective_forwards_synchrony_bin_and_dt():
    rng = np.random.default_rng(7)
    spikes = rng.integers(0, 2, size=(200, 12)).astype(float)
    expected = compute_synchrony_metric(
        spikes, bin_ms=10.0, dt_ms=1.0, method="variance"
    )
    report = spectrolaminar_objective(
        _readout(),
        TARGET_AB,
        TARGET_GAMMA,
        synchrony_metric="variance",
        synchrony_spikes=spikes,
        synchrony_threshold=1.0,
        synchrony_bin_ms=10.0,
        synchrony_dt_ms=1.0,
    )
    assert report["synchrony_checked"] is True
    assert report["synchrony_value"] == pytest.approx(expected)


def test_factory_forwards_synchrony_bin_and_dt():
    rng = np.random.default_rng(13)
    spikes = rng.integers(0, 2, size=(200, 12)).astype(float)
    expected = compute_synchrony_metric(
        spikes, bin_ms=10.0, dt_ms=1.0, method="variance"
    )
    obj = spectrolaminar_objective_factory(
        TARGET_AB,
        TARGET_GAMMA,
        synchrony_metric="variance",
        synchrony_threshold=1.0,
        synchrony_bin_ms=10.0,
        synchrony_dt_ms=1.0,
    )
    report = obj(_readout(), synchrony_spikes=spikes)
    assert report["synchrony_checked"] is True
    assert report["synchrony_value"] == pytest.approx(expected)


# ── M1: synchrony_checked requires both spikes and metric ────────────────────


def test_synchrony_checked_false_when_metric_missing():
    spikes = np.ones((100, 4))
    report = spectrolaminar_objective(
        _readout(),
        TARGET_AB,
        TARGET_GAMMA,
        synchrony_spikes=spikes,
        synchrony_metric=None,
    )
    assert report["synchrony_checked"] is False
    assert report["synchrony_value"] is None


# ── M2: compute_synchrony_metric and threshold validation ────────────────────


@pytest.mark.parametrize("bad_shape", [(10,), (2, 3, 4)])
def test_compute_synchrony_metric_rejects_non_2d_spikes(bad_shape):
    with pytest.raises(ValueError, match="2-D"):
        compute_synchrony_metric(np.ones(bad_shape))


@pytest.mark.parametrize("bad_bin_ms", [0.0, -5.0, float("nan"), float("inf"), True])
def test_compute_synchrony_metric_rejects_invalid_bin_ms(bad_bin_ms):
    with pytest.raises(ValueError, match="bin_ms"):
        compute_synchrony_metric(np.ones((200, 4)), bin_ms=bad_bin_ms, dt_ms=0.1)


@pytest.mark.parametrize("bad_dt_ms", [0.0, -0.1, float("nan"), float("inf"), False])
def test_compute_synchrony_metric_rejects_invalid_dt_ms(bad_dt_ms):
    with pytest.raises(ValueError, match="dt_ms"):
        compute_synchrony_metric(np.ones((200, 4)), bin_ms=5.0, dt_ms=bad_dt_ms)


def test_compute_synchrony_metric_rejects_non_finite_spikes():
    spikes = np.ones((200, 4))
    spikes[10, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_synchrony_metric(spikes)


def test_compute_synchrony_metric_rejects_zero_bin_steps():
    with pytest.raises(ValueError, match="bin_steps"):
        compute_synchrony_metric(np.ones((200, 4)), bin_ms=1e-320, dt_ms=1.0)


@pytest.mark.parametrize("bad_thresh", [float("nan"), float("inf"), float("-inf"), True])
def test_spectrolaminar_objective_rejects_non_finite_synchrony_threshold(bad_thresh):
    with pytest.raises(ValueError, match="synchrony_threshold"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            synchrony_spikes=np.ones((200, 4)),
            synchrony_metric="variance",
            synchrony_threshold=bad_thresh,
        )


def test_spectrolaminar_objective_fails_closed_on_non_finite_synchrony_value(monkeypatch):
    monkeypatch.setattr(
        "jaxfne.objectives.compute_synchrony_metric",
        lambda *args, **kwargs: float("nan"),
    )
    with pytest.raises(ValueError, match="non-finite"):
        spectrolaminar_objective(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            synchrony_spikes=np.ones((200, 4)),
            synchrony_metric="variance",
            synchrony_threshold=0.5,
        )


def test_compute_synchrony_metric_variance_docstring_notes_cv():
    doc = (compute_synchrony_metric.__doc__ or "").lower()
    assert "coefficient of variation" in doc or "cv" in doc
    assert "std" in doc and "mean" in doc


# ── M3: spectrolaminar_profile_score shape and finiteness validation ─────────


def test_profile_score_rejects_non_1d_or_empty_profiles():
    bad_2d = np.ones((2, 4))
    with pytest.raises(ValueError, match="1-D"):
        spectrolaminar_profile_score(
            {"alpha_beta": bad_2d, "gamma": TARGET_GAMMA}, TARGET_AB, TARGET_GAMMA
        )
    empty = np.array([])
    with pytest.raises(ValueError, match="non-empty"):
        spectrolaminar_profile_score(
            {"alpha_beta": empty, "gamma": empty}, empty, empty
        )


def test_profile_score_rejects_mismatched_profile_shapes():
    with pytest.raises(ValueError, match="shape"):
        spectrolaminar_profile_score(_readout(), TARGET_AB[:-1], TARGET_GAMMA)
    with pytest.raises(ValueError, match="shape"):
        spectrolaminar_profile_score(_readout(), TARGET_AB, TARGET_GAMMA[:-1])
    with pytest.raises(ValueError, match="shape"):
        spectrolaminar_profile_score(
            {"alpha_beta": TARGET_AB, "gamma": TARGET_GAMMA[:-1]},
            TARGET_AB,
            TARGET_GAMMA[:-1],
        )


@pytest.mark.parametrize("bad_sim", [float("nan"), float("inf"), float("-inf")])
def test_profile_score_rejects_non_finite_similarity(bad_sim):
    with pytest.raises(ValueError, match="finite"):
        spectrolaminar_profile_score(
            _readout(),
            TARGET_AB,
            TARGET_GAMMA,
            similarity_metric=lambda r, t: bad_sim,
        )


def test_profile_score_rejects_nan_in_default_mse():
    r = _readout()
    r["alpha_beta"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        spectrolaminar_profile_score(r, TARGET_AB, TARGET_GAMMA)
