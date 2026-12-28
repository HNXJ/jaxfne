"""Unit tests for CAMINOS Fig. 5B top spiking raster runner, scorer, and receipt."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RASTER_DIR = REPO_ROOT / "artifacts" / "etudes" / "papers" / "caminos" / "mf45" / "raster_5b"
RUNNER_PATH = RASTER_DIR / "run_5b_raster.py"
SCORE_PATH = RASTER_DIR / "scores" / "5b_raster_score.json"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_5b_raster", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synth_osc(
    freq_hz: float = 33.5,
    duration_s: float = 1.5,
    dt_bin_s: float = 1e-3,
    lag_pv_to_som_ms: float = 4.0,
    decay_rate: float = 0.0,
) -> np.ndarray:
    t = np.arange(int(round(duration_s / dt_bin_s))) * dt_bin_s
    env = np.exp(-decay_rate * t)
    omega = 2.0 * np.pi * freq_hz
    lag_s = lag_pv_to_som_ms * 1e-3
    r_e = 1.0 + 0.6 * env * np.sin(omega * t)
    r_pv = 0.8 + 0.5 * env * np.sin(omega * t - 0.3)
    r_som = 6.0 + 3.0 * env * np.sin(omega * (t - lag_s) - 0.3)
    return np.column_stack([r_e, r_pv, r_som])


def test_compute_population_rates_exact():
    mod = _load_runner()
    # 20 steps at 0.1 ms = 2 bins at 1.0 ms; N_E=2, N_PV=1, N_SOM=1
    spk = np.zeros((20, 4), dtype=bool)
    spk[0, 0] = True  # bin 0: E=1 spike -> 1 / (2 * 0.001) = 500 Hz
    spk[5, 1] = True  # bin 0: E=2 spikes -> 1000 Hz
    spk[12, 2] = True  # bin 1: PV=1 spike -> 1000 Hz
    spk[19, 3] = True  # bin 1: SOM=1 spike -> 1000 Hz
    t_ms, rates = mod.compute_population_rates(spk, n_e=2, n_pv=1, n_som=1, dt_ms=0.1, bin_ms=1.0)
    assert t_ms.shape == (2,)
    assert rates.shape == (2, 3)
    np.testing.assert_allclose(rates[0], [1000.0, 0.0, 0.0])
    np.testing.assert_allclose(rates[1], [0.0, 1000.0, 1000.0])


def test_score_oscillation_synthetic_positive():
    mod = _load_runner()
    rates = _synth_osc(freq_hz=33.5, lag_pv_to_som_ms=4.0)
    res = mod.score_oscillation(rates, dt_bin_s=1e-3)
    assert res["T1"] is True
    assert res["T2"] is True
    assert res["T3"] is True
    assert 29.75 <= res["freq_hz"] <= 40.25
    assert abs(res["lag_ms"] - 4.0) <= 1.0


def test_score_oscillation_synthetic_negatives():
    mod = _load_runner()

    # 1. Flat zero trace (drive=0)
    flat = np.zeros((1500, 3), dtype=np.float64)
    r_flat = mod.score_oscillation(flat, dt_bin_s=1e-3)
    assert r_flat["T1"] is False
    assert r_flat["T2"] is False
    assert r_flat["T3"] is False

    # 2. Broadband noise passes the frozen T1 (limit 5); the real runs lie at 234.8 to 440.1 (RESULT_5b_raster.md)
    rng = np.random.default_rng(42)
    noise = 2.0 + rng.normal(0.0, 0.5, size=(1500, 3))
    r_noise = mod.score_oscillation(noise, dt_bin_s=1e-3)
    assert mod.SPECTRAL_DOMINANCE_MIN <= r_noise["e_peak_power_ratio"] < 20.0
    receipt = json.loads(SCORE_PATH.read_text(encoding="utf-8"))
    assert min(run["e_peak_power_ratio"] for run in receipt["runs"]) > 10 * r_noise["e_peak_power_ratio"]

    # Verify decaying trace fails T1
    decay = _synth_osc(freq_hz=33.5, lag_pv_to_som_ms=4.0, decay_rate=3.0)
    r_decay = mod.score_oscillation(decay, dt_bin_s=1e-3)
    assert r_decay["T1"] is False
    assert r_decay["T2"] is False
    assert r_decay["T3"] is False

    # 3. Wrong frequency fails T2
    low_f = _synth_osc(freq_hz=15.0, lag_pv_to_som_ms=4.0)
    r_low = mod.score_oscillation(low_f, dt_bin_s=1e-3)
    assert r_low["T1"] is True
    assert r_low["T2"] is False

    # 4. Reversed lag (SOM leads PV) fails T3
    rev = _synth_osc(freq_hz=33.5, lag_pv_to_som_ms=-4.0)
    r_rev = mod.score_oscillation(rev, dt_bin_s=1e-3)
    assert r_rev["T1"] is True
    assert r_rev["T2"] is True
    assert r_rev["T3"] is False


def test_receipt_schema_sha_and_drive0_control():
    assert SCORE_PATH.is_file(), f"missing receipt {SCORE_PATH}"
    receipt = json.loads(SCORE_PATH.read_text(encoding="utf-8"))

    for key in (
        "code_sha",
        "backend",
        "dtype",
        "owner_signed",
        "params",
        "seeds",
        "criteria",
        "fig5b_reference",
        "summary",
        "runs",
        "drive0_control",
        "delay0_sensitivity",
    ):
        assert key in receipt, f"missing receipt key {key!r}"

    sha = receipt["code_sha"]
    assert isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha)
    # The commit was rebased before it was pushed; a checkout does not hold it, so the result names both.
    result = (RASTER_DIR / "RESULT_5b_raster.md").read_text(encoding="utf-8")
    assert sha in result and "`a69d8c0a`" in result

    assert receipt["backend"] == "cpu"
    assert receipt["dtype"] == "float32"
    assert receipt["owner_signed"] is False
    assert receipt["seeds"] == [1, 2, 3]
    assert len(receipt["runs"]) == 3

    for run in receipt["runs"]:
        for k in ("T1", "T2", "T3", "freq_hz", "lag_ms", "populations", "rates_5ms", "seed"):
            assert k in run
        assert set(run["populations"].keys()) == {"E", "PV", "SOM"}

    drive0 = receipt["drive0_control"]
    assert drive0["nu_ext_hz"] == 0.0
    assert drive0["T1"] is False
    assert receipt["summary"]["drive0_fails_T1"] is True

    delay0 = receipt["delay0_sensitivity"]
    assert delay0["delay_steps"] == 1
    assert delay0["nu_ext_hz"] == 1.0
