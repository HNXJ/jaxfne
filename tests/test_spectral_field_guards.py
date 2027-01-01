"""Regression tests for spectral and field_spectral numerical and domain guards."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.field_spectral import (
    cross_to_self_power_ratio,
    spectral_field_observation,
)
from jaxfne.analysis.spectral import (
    _ref42_window,
    aperiodic_spectral_peak,
    bandpower_jax,
    spectrolaminar_psd_jax,
    spectrolaminar_readout_kernel_jax,
    welch_numpy,
)


def test_spectrolaminar_psd_nan_propagates_and_tiny_float32_preserved():
    freqs = jnp.array([10.0, 20.0], dtype=jnp.float32)

    # NaN in signal must propagate to PSD rather than collapsing to 0.
    sig_nan = jnp.ones((1, 16, 2), dtype=jnp.float32).at[0, 3, 1].set(jnp.nan)
    psd_nan = np.asarray(spectrolaminar_psd_jax(sig_nan, fs=1000.0, freqs=freqs))
    assert np.all(np.isfinite(psd_nan[:, 0]))
    assert np.all(np.isnan(psd_nan[:, 1]))

    # Sub-1e-19 float32 amplitudes whose squares underflow to 0 must stay nonzero.
    scale = np.float32(1e-25)
    base = jnp.ones((1, 16, 1), dtype=jnp.float32)
    ref = np.asarray(spectrolaminar_psd_jax(base, fs=1000.0, freqs=freqs))
    got = np.asarray(spectrolaminar_psd_jax(base * scale, fs=1000.0, freqs=freqs))
    assert np.all(got > 0.0)
    np.testing.assert_allclose(got, ref * scale, rtol=1e-5)

    # Exact zero still has finite zero AD gradient.
    zeros = jnp.zeros((1, 16, 1), dtype=jnp.float32)
    grad = np.asarray(jax.grad(lambda s: jnp.sum(spectrolaminar_psd_jax(s, 1000.0, freqs)))(zeros))
    assert np.all(np.isfinite(grad)) and np.all(grad == 0.0)


def test_spectrolaminar_psd_rejects_empty_time_and_handles_hann_n1_and_complex():
    freqs = jnp.array([10.0, 20.0], dtype=jnp.float32)

    for win in ("rectangular", "hann"):
        with pytest.raises(ValueError, match="n_steps"):
            spectrolaminar_psd_jax(jnp.zeros((1, 0, 2), dtype=jnp.float32), 1000.0, freqs, window=win)

    # Periodic Hann with n_steps == 1 matches scipy's hann(1, fftbins=True) == [1.0].
    sig_one = jnp.full((1, 1, 2), 3.0, dtype=jnp.float32)
    psd_one = np.asarray(spectrolaminar_psd_jax(sig_one, 1000.0, freqs, window="hann"))
    np.testing.assert_allclose(psd_one, 3.0, rtol=1e-6)

    # Complex signal with Hann window must preserve imaginary component and precision.
    with jax.enable_x64():
        t = jnp.arange(64, dtype=jnp.float64) / 1000.0
        sig_imag = (1j * jnp.exp(1j * 2.0 * jnp.pi * 25.0 * t))[None, :, None].astype(jnp.complex128)
        f64 = jnp.array([25.0, 50.0], dtype=jnp.float64)
        psd_hann = spectrolaminar_psd_jax(sig_imag, 1000.0, f64, window="hann")
        assert psd_hann.dtype == jnp.float64
        # Compare against explicit periodic Hann DFT oracle in float64.
        w = np.hanning(65)[:-1]
        spec = np.exp(-1j * 2.0 * np.pi * (np.array([25.0, 50.0])[:, None] / 1000.0) * np.arange(64)[None, :])
        ref = np.abs(spec @ (np.asarray(sig_imag[0, :, 0]) * w)) / 64.0
        np.testing.assert_allclose(np.asarray(psd_hann[:, 0]), ref, rtol=1e-12)
        assert float(psd_hann[0, 0]) > 0.4


def test_bandpower_masks_out_of_band_nonfinite_and_propagates_in_band_nan():
    freqs = jnp.array([5.0, 15.0, 20.0, 50.0], dtype=jnp.float32)
    band = jnp.array([10.0, 30.0], dtype=jnp.float32)

    # Out-of-band NaN / Inf must not poison in-band profile.
    psd_oob = jnp.array(
        [
            [jnp.nan, jnp.inf],
            [1.0, 2.0],
            [3.0, 2.0],
            [jnp.inf, jnp.nan],
        ],
        dtype=jnp.float32,
    )
    bp = np.asarray(bandpower_jax(psd_oob, freqs, band))
    np.testing.assert_allclose(bp, np.array([1.0, 1.0]), rtol=1e-6)

    # In-band NaN must propagate instead of silently returning zeros.
    psd_inb = jnp.array(
        [
            [1.0, 1.0],
            [jnp.nan, 2.0],
            [2.0, 2.0],
            [1.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    bp_nan = np.asarray(bandpower_jax(psd_inb, freqs, band))
    assert np.all(np.isnan(bp_nan))


def test_readout_kernel_normalizes_small_psd_without_floor_and_handles_zero():
    freqs = jnp.array([15.0, 40.0], dtype=jnp.float32)
    ab = jnp.array([10.0, 25.0], dtype=jnp.float32)
    gm = jnp.array([30.0, 60.0], dtype=jnp.float32)

    # Small PSD below 1e-12 must still sum to 1 across depth.
    psd_small = jnp.array([[1e-18, 3e-18], [2e-18, 2e-18]], dtype=jnp.float32)
    out = spectrolaminar_readout_kernel_jax(psd_small, freqs, ab, gm)
    rel = np.asarray(out["relative_power"])
    np.testing.assert_allclose(rel, np.array([[0.25, 0.75], [0.5, 0.5]]), rtol=1e-6)
    np.testing.assert_allclose(rel.sum(axis=1), np.ones(2), rtol=1e-6)

    # Exact zero row yields 0 with zero finite gradient; NaN propagates.
    psd_zero = jnp.zeros((2, 2), dtype=jnp.float32)
    out_z = spectrolaminar_readout_kernel_jax(psd_zero, freqs, ab, gm)
    assert np.all(np.asarray(out_z["relative_power"]) == 0.0)
    g = np.asarray(
        jax.grad(lambda p: jnp.sum(spectrolaminar_readout_kernel_jax(p, freqs, ab, gm)["relative_power"]))(
            psd_zero
        )
    )
    assert np.all(np.isfinite(g)) and np.all(g == 0.0)

    psd_nan = jnp.array([[jnp.nan, 1.0], [1.0, 2.0]], dtype=jnp.float32)
    rel_nan = np.asarray(spectrolaminar_readout_kernel_jax(psd_nan, freqs, ab, gm)["relative_power"])
    assert np.all(np.isnan(rel_nan[0]))
    np.testing.assert_allclose(rel_nan[1], np.array([1.0 / 3.0, 2.0 / 3.0]), rtol=1e-6)


def test_aperiodic_spectral_peak_ignores_nonfinite_peak_bins_and_rejects_all_nonfinite():
    freqs = np.linspace(10.0, 150.0, 141)
    pxx = 100.0 / (10.0 + freqs**1.5)
    # Plant a clear finite peak at 45 Hz and poison an earlier bin with NaN and another with Inf.
    pxx_dirty = pxx.copy()
    pxx_dirty[freqs == 25.0] = np.nan
    pxx_dirty[freqs == 30.0] = np.inf
    pxx_dirty[freqs == 45.0] *= 20.0
    res = aperiodic_spectral_peak(
        freqs, pxx_dirty, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0
    )
    assert res["peak_freq_Hz"] == pytest.approx(45.0)
    assert np.isfinite(res["peak_excess"])

    # If every bin inside the peak search band is non-finite, raise ValueError.
    pxx_bad = pxx.copy()
    pxx_bad[(freqs >= 20.0) & (freqs <= 80.0)] = np.nan
    with pytest.raises(ValueError, match="no finite power bins"):
        aperiodic_spectral_peak(
            freqs, pxx_bad, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0
        )


def test_welch_numpy_validates_window_overlap_n1_and_complex():
    x = np.linspace(0.0, 1.0, 64)
    with pytest.raises(ValueError, match="nperseg"):
        welch_numpy(x, 100.0, 0, 0)
    with pytest.raises(ValueError, match="nperseg"):
        welch_numpy(x, 100.0, -4, 0)
    with pytest.raises(ValueError, match="noverlap"):
        welch_numpy(x, 100.0, 16, -1)
    with pytest.raises(ValueError, match="noverlap"):
        welch_numpy(x, 100.0, 16, 16)
    with pytest.raises(ValueError, match="noverlap"):
        welch_numpy(x, 100.0, 16, 20)
    with pytest.raises(ValueError, match="real"):
        welch_numpy(x + 1j * x, 100.0, 16, 8)

    # nperseg == 1 matches scipy's hann(1, fftbins=True) == [1.0] convention.
    x_small = np.array([2.0, -2.0, 2.0])
    f, p = welch_numpy(x_small, 10.0, 1, 0)
    np.testing.assert_allclose(f, np.array([0.0]))
    np.testing.assert_allclose(p, np.array([4.0 / 10.0]), rtol=1e-12)


def test_cross_to_self_ratio_rejects_fixed_empty_bool_mask_inside_jit():
    phi = jnp.ones((2, 2, 1, 3, 4, 1), dtype=jnp.complex64)
    bad_layer = jnp.array([[True, False, False], [False, False, False]], dtype=jnp.bool_)
    ok_band = jnp.array([[True, True, False, False]], dtype=jnp.bool_)
    with pytest.raises(ValueError, match="layer_masks"):
        jax.jit(lambda p: cross_to_self_power_ratio(p, bad_layer, ok_band)["M"])(phi)

    ok_layer = jnp.array([[True, True, False]], dtype=jnp.bool_)
    bad_band = jnp.array([[False, False, False, False]], dtype=jnp.bool_)
    with pytest.raises(ValueError, match="band_masks"):
        jax.jit(lambda p: cross_to_self_power_ratio(p, ok_layer, bad_band)["M"])(phi)


def test_spectral_field_observation_rejects_zero_length_dimensions():
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((0, 2), dtype=jnp.float32),
            jnp.zeros((2, 3), dtype=jnp.float32),
            jnp.zeros((4, 3, 3), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((2, 0), dtype=jnp.float32),
            jnp.zeros((0, 3), dtype=jnp.float32),
            jnp.zeros((4, 3, 3), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((2, 3), dtype=jnp.float32),
            jnp.zeros((3, 0), dtype=jnp.float32),
            jnp.zeros((4, 0, 0), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((2, 3, 0), dtype=jnp.float32),
            jnp.zeros((3, 2), dtype=jnp.float32),
            jnp.zeros((0, 2, 2), dtype=jnp.float32),
        )


def test_ref42_window_validates_dt_drop_and_keep():
    assert _ref42_window(1200, 0.01, drop_s=2.0, keep_s=10.0) == (200, 1200)
    for bad_dt in (0.0, -0.01, np.nan, np.inf):
        with pytest.raises(ValueError, match="dt_s"):
            _ref42_window(1000, bad_dt, drop_s=1.0, keep_s=2.0)
    for bad_drop in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="drop_s"):
            _ref42_window(1000, 0.01, drop_s=bad_drop, keep_s=2.0)
    for bad_keep in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="keep_s"):
            _ref42_window(1000, 0.01, drop_s=1.0, keep_s=bad_keep)
