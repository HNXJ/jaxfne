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
    fit_aperiodic,
    pairwise_phase_consistency,
    rate_welch_psd,
    ref42_lfp,
    ref42_phase_delay,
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


def test_spectrolaminar_psd_validates_fs_shapes_and_freqs_dtype():
    sig = jnp.ones((2, 16, 3), dtype=jnp.float32)
    freqs = jnp.array([10.0, 20.0], dtype=jnp.float32)

    for bad_fs in (0.0, -1000.0, float("nan"), float("inf"), float("-inf"), True, False, 1000.0 + 0j, "1000.0"):
        with pytest.raises(ValueError, match="fs"):
            spectrolaminar_psd_jax(sig, fs=bad_fs, freqs=freqs)

    for bad_sig in (
        jnp.ones((16,), dtype=jnp.float32),
        jnp.ones((16, 3), dtype=jnp.float32),
        jnp.ones((1, 2, 16, 3), dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="3-D"):
            spectrolaminar_psd_jax(bad_sig, fs=1000.0, freqs=freqs)

    with pytest.raises(ValueError, match="n_trials"):
        spectrolaminar_psd_jax(jnp.zeros((0, 16, 3), dtype=jnp.float32), fs=1000.0, freqs=freqs)
    with pytest.raises(ValueError, match="n_contacts"):
        spectrolaminar_psd_jax(jnp.zeros((2, 16, 0), dtype=jnp.float32), fs=1000.0, freqs=freqs)

    with pytest.raises(ValueError, match="real"):
        spectrolaminar_psd_jax(sig, fs=1000.0, freqs=jnp.array([10.0 + 1j, 20.0], dtype=jnp.complex64))
    for bad_freqs in (jnp.array(10.0, dtype=jnp.float32), jnp.array([[10.0, 20.0]], dtype=jnp.float32)):
        with pytest.raises(ValueError, match="1-D"):
            spectrolaminar_psd_jax(sig, fs=1000.0, freqs=bad_freqs)

    # Integer and low-precision freqs promote to at least float32 before phase reduction.
    t = jnp.arange(256, dtype=jnp.float32) / 1000.0
    tone = jnp.sin(2.0 * jnp.pi * 25.0 * t)[None, :, None]
    ref = np.asarray(spectrolaminar_psd_jax(tone, fs=1000.0, freqs=jnp.array([25.0, 50.0], dtype=jnp.float32)))
    got_i32 = np.asarray(spectrolaminar_psd_jax(tone, fs=1000.0, freqs=jnp.array([25, 50], dtype=jnp.int32)))
    got_f16 = np.asarray(spectrolaminar_psd_jax(tone, fs=1000.0, freqs=jnp.array([25.0, 50.0], dtype=jnp.float16)))
    np.testing.assert_allclose(got_i32, ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got_f16, ref, rtol=1e-6, atol=1e-6)

    with jax.enable_x64():
        t64 = jnp.arange(256, dtype=jnp.float64) / 1000.0
        tone64 = jnp.sin(2.0 * jnp.pi * 25.0 * t64)[None, :, None]
        f32 = jnp.array([25.0, 50.0], dtype=jnp.float32)
        f64 = jnp.array([25.0, 50.0], dtype=jnp.float64)
        got64 = spectrolaminar_psd_jax(tone64, fs=1000.0, freqs=f32)
        ref64 = spectrolaminar_psd_jax(tone64, fs=1000.0, freqs=f64)
        assert got64.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(got64), np.asarray(ref64), rtol=1e-12, atol=1e-12)


def test_bandpower_and_readout_kernel_require_band_range_shape_two():
    psd = jnp.ones((4, 3), dtype=jnp.float32)
    freqs = jnp.array([5.0, 15.0, 25.0, 40.0], dtype=jnp.float32)
    ok_band = jnp.array([10.0, 30.0], dtype=jnp.float32)

    for bad_band in (
        jnp.array(10.0, dtype=jnp.float32),
        jnp.array([10.0], dtype=jnp.float32),
        jnp.array([10.0, 20.0, 30.0], dtype=jnp.float32),
        jnp.array([[10.0], [20.0]], dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="band_range"):
            bandpower_jax(psd, freqs, bad_band)
        with pytest.raises(ValueError, match="alpha_beta_range"):
            spectrolaminar_readout_kernel_jax(psd, freqs, bad_band, ok_band)
        with pytest.raises(ValueError, match="gamma_range"):
            spectrolaminar_readout_kernel_jax(psd, freqs, ok_band, bad_band)


def test_welch_numpy_validates_fs_integer_args_and_1d():
    x = np.linspace(0.0, 1.0, 64)
    for bad_fs in (0.0, -10.0, np.nan, np.inf, True, False, 10.0 + 0j, "10.0"):
        with pytest.raises(ValueError, match="fs"):
            welch_numpy(x, bad_fs, 16, 8)
    for bad_nperseg in (True, False, 16.0, 16.5, "16"):
        with pytest.raises(ValueError, match="nperseg"):
            welch_numpy(x, 100.0, bad_nperseg, 0)
    for bad_noverlap in (True, False, 8.0, 8.5, "8"):
        with pytest.raises(ValueError, match="noverlap"):
            welch_numpy(x, 100.0, 16, bad_noverlap)
    for bad_x in (np.array(1.0), np.ones((4, 16))):
        with pytest.raises(ValueError, match="1-D"):
            welch_numpy(bad_x, 100.0, 4, 2)


def test_rate_welch_psd_validates_parameters_and_rate_shape():
    rate = np.sin(2.0 * np.pi * 10.0 * np.arange(400) * 0.005)
    for bad_dt in (0.0, -0.005, np.nan, np.inf, True, False, 0.005 + 0j):
        with pytest.raises(ValueError, match="dt"):
            rate_welch_psd(rate, bad_dt, win_s=1.0, overlap_frac=0.5)
    for bad_win in (0.0, -1.0, np.nan, np.inf, True, False):
        with pytest.raises(ValueError, match="win_s"):
            rate_welch_psd(rate, 0.005, win_s=bad_win, overlap_frac=0.5)
    for bad_ov in (-0.1, 1.0, 1.5, np.nan, np.inf, True, False):
        with pytest.raises(ValueError, match="overlap_frac"):
            rate_welch_psd(rate, 0.005, win_s=1.0, overlap_frac=bad_ov)
    with pytest.raises(ValueError, match="real"):
        rate_welch_psd(rate + 1j * rate, 0.005, win_s=1.0, overlap_frac=0.5)
    with pytest.raises(ValueError, match="1-D"):
        rate_welch_psd(np.ones((2, 200)), 0.005, win_s=1.0, overlap_frac=0.5)


def test_fit_aperiodic_and_peak_validate_inputs_and_overflow(monkeypatch):
    freqs = np.linspace(10.0, 150.0, 141)
    pxx = 100.0 / (10.0 + freqs**1.5)
    keep = np.ones_like(freqs, dtype=bool)

    # Lists are accepted; default k_min=0.0 remains valid.
    pars = fit_aperiodic(freqs.tolist(), pxx.tolist(), keep.tolist())
    assert len(pars) == 3

    for bad_kmin in (-0.1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="k_min"):
            fit_aperiodic(freqs, pxx, keep, k_min=bad_kmin)
    with pytest.raises(ValueError, match="init_k"):
        fit_aperiodic(freqs, pxx, keep, k_min=2.0, init_k=1.0)
    for bad_chi_bounds in ((2.0, 2.0), (3.0, 1.0), (True, 5.0)):
        with pytest.raises(ValueError, match="chi_bounds"):
            fit_aperiodic(freqs, pxx, keep, chi_bounds=bad_chi_bounds)
    for bad_chi_bounds in (
        (1.0,),
        (0.0, 1.0, 2.0),
        (1.0, 2.0, 3.0),
        b"12",
        bytearray(b"12"),
        1,
        (x for x in (0.0, 5.0)),
    ):
        with pytest.raises(ValueError, match="chi_bounds must be a 2-tuple"):
            fit_aperiodic(freqs, pxx, keep, chi_bounds=bad_chi_bounds, init_chi=49.5)
    with pytest.raises(ValueError, match="init_chi"):
        fit_aperiodic(freqs, pxx, keep, chi_bounds=(0.0, 2.0), init_chi=3.0)
    with pytest.raises(ValueError, match="real"):
        fit_aperiodic(freqs + 1j, pxx, keep)
    with pytest.raises(ValueError, match="real"):
        fit_aperiodic(freqs, pxx + 1j, keep)

    # Negative/zero frequencies inside search band must not produce NaN argmax hijack.
    freqs_neg = np.concatenate([[-10.0, 0.0], freqs])
    pxx_neg = np.concatenate([[1.0, 1.0], pxx.copy()])
    pxx_neg[freqs_neg == 45.0] *= 20.0
    res_neg = aperiodic_spectral_peak(
        freqs_neg.tolist(), pxx_neg.tolist(), fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=-20.0, band_hi_hz=80.0
    )
    assert res_neg["peak_freq_Hz"] == pytest.approx(45.0)
    with pytest.raises(ValueError, match="no finite power bins"):
        aperiodic_spectral_peak(
            np.array([-5.0, 0.0, 10.0, 20.0, 30.0]),
            np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
            fit_lo_hz=10.0, fit_hi_hz=30.0, band_lo_hz=-10.0, band_hi_hz=0.0,
        )
    with pytest.raises(ValueError, match="real"):
        aperiodic_spectral_peak(freqs + 1j, pxx, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0)

    # Overflow in 10.0 ** aperiodic_log10(...) must clamp cleanly without warning or OverflowError.
    import warnings
    import jaxfne.analysis.spectral as spec_mod

    monkeypatch.setattr(spec_mod, "fit_aperiodic", lambda *a, **kw: (400.0, 1.0, 1.0))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        res_ov = aperiodic_spectral_peak(
            freqs, pxx, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0
        )
    assert res_ov["background_Hz"] == np.finfo(float).max
    assert np.isfinite(res_ov["peak_excess"])
    assert not any("overflow" in str(w.message).lower() for w in rec)


def test_ref42_early_window_check_input_validation_and_constant_e_lfp(monkeypatch):
    import jaxfne.analysis.spectral as spec_mod

    # Window validation runs before fs division and kernel allocation.
    with pytest.raises(ValueError, match="dt_s"):
        ref42_lfp(np.zeros((10, 3)), 0.0, drop_s=0.1, keep_s=0.5)
    with pytest.raises(ValueError, match="dt_s"):
        ref42_phase_delay(np.zeros((10, 3)), 0.0, 35.0, drop_s=0.1, keep_s=0.5)

    def _forbid_kernel_alloc(*args, **kwargs):
        raise AssertionError("kernel allocated before _ref42_window check")

    monkeypatch.setattr(spec_mod._np, "arange", _forbid_kernel_alloc)
    with pytest.raises(ValueError, match="window"):
        ref42_lfp(np.zeros((10, 3)), 0.001, drop_s=0.1, keep_s=1.0)
    with pytest.raises(ValueError, match="window"):
        ref42_phase_delay(np.zeros((10, 3)), 0.001, 35.0, drop_s=0.1, keep_s=1.0)
    monkeypatch.undo()

    with pytest.raises(ValueError, match="lfp_sigma_ms"):
        ref42_lfp(np.zeros((100, 3)), 0.01, drop_s=0.1, keep_s=0.5, lfp_sigma_ms=True)

    counts = np.zeros((1200, 3), dtype=float)
    counts[:, 1] = 1.0
    counts[:, 2] = 2.0
    with pytest.raises(ValueError, match="real"):
        ref42_phase_delay(counts.astype(complex), 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    bad_nan = counts.copy()
    bad_nan[5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ref42_phase_delay(bad_nan, 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    for bad_order in (True, False, 4.0, 2.5, 0, -2):
        with pytest.raises(ValueError, match="butter_order"):
            ref42_phase_delay(counts, 0.001, 35.0, drop_s=0.1, keep_s=0.5, butter_order=bad_order)
    for bad_f in (0.0, -35.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="f_peak_hz"):
            ref42_phase_delay(counts, 0.001, bad_f, drop_s=0.1, keep_s=0.5)
    for bad_h in (0.0, -5.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="half_band_hz"):
            ref42_phase_delay(counts, 0.001, 35.0, half_band_hz=bad_h, drop_s=0.1, keep_s=0.5)

    # All-zero E spikes (np.ptp(x) == 0.0) returns undefined phases/delay rather than fake 0 phase.
    out_zero = ref42_phase_delay(counts, 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    assert out_zero["delay_ms"] is None
    assert out_zero["phase_PV_rad"] is None
    assert out_zero["phase_SOM_rad"] is None
    assert out_zero["n_spikes_PV"] == 500
    assert out_zero["n_spikes_SOM"] == 1000

    # Constant nonzero E spikes also have zero peak-to-peak LFP.
    counts_const = counts.copy()
    counts_const[:, 0] = 3.0
    out_const = ref42_phase_delay(counts_const, 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    assert out_const["delay_ms"] is None
    assert out_const["phase_PV_rad"] is None
    assert out_const["phase_SOM_rad"] is None


def test_pairwise_phase_consistency_rejects_complex_phases():
    with pytest.raises(ValueError, match="real"):
        pairwise_phase_consistency([np.array([0.1, 0.2 + 1j])])
    with pytest.raises(ValueError, match="real"):
        pairwise_phase_consistency([[0.0, 1.0j]])
