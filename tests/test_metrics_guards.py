"""Guard tests for input validation and edge cases in jaxfne.analysis.metrics."""

import numpy as np
import pytest

from jaxfne.analysis.metrics import (
    _validate_bin_steps,
    activity_regime,
    burst_index,
    cv_isi,
    fano_factor,
    fleiss_kappa_binary,
    isi_ratio,
    mean_pairwise_spike_correlation,
    mean_rate_hz,
    pairwise_cc_binned_disjoint,
    population_rates,
    xcorr_peak_lag,
)


class TestXcorrPeakLagGuards:
    """Validation and edge-case guards for xcorr_peak_lag."""

    def test_rejects_non_1d_inputs(self):
        a = np.zeros((4, 2))
        b = np.zeros((4, 2))
        with pytest.raises(ValueError, match="1D"):
            xcorr_peak_lag(a, b, dt_ms=1.0)
        with pytest.raises(ValueError, match="1D"):
            xcorr_peak_lag(np.zeros(4), np.zeros((2, 2)), dt_ms=1.0)

    def test_rejects_mismatched_or_empty_lengths(self):
        with pytest.raises(ValueError, match="equal length"):
            xcorr_peak_lag(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0]), dt_ms=1.0)
        with pytest.raises(ValueError, match="equal length"):
            xcorr_peak_lag(np.array([]), np.array([]), dt_ms=1.0)

    @pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    def test_rejects_invalid_dt_ms(self, bad_dt):
        a = np.array([0.0, 1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 1.0, 0.0])
        with pytest.raises(ValueError, match="dt_ms"):
            xcorr_peak_lag(a, b, dt_ms=bad_dt)

    @pytest.mark.parametrize("bad_win", [-1.0, float("nan"), float("inf"), float("-inf")])
    def test_rejects_invalid_window_ms(self, bad_win):
        a = np.array([0.0, 1.0, 0.0, 0.0])
        b = np.array([0.0, 0.0, 1.0, 0.0])
        with pytest.raises(ValueError, match="window_ms"):
            xcorr_peak_lag(a, b, dt_ms=1.0, window_ms=bad_win)

    def test_clamps_max_lag_to_length_minus_one(self):
        b = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
        a = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
        assert xcorr_peak_lag(a, b, dt_ms=1.0, window_ms=100.0) == 2
        # Huge finite ratio must not overflow int(round(...))
        assert xcorr_peak_lag(a, b, dt_ms=1e-10, window_ms=1e308) == 2

    def test_rejects_all_zero_and_non_finite_cc(self):
        zeros = np.zeros(10)
        with pytest.raises(ValueError, match="zero"):
            xcorr_peak_lag(zeros, zeros, dt_ms=1.0, window_ms=5.0)
        const = np.ones(10)
        with pytest.raises(ValueError, match="zero"):
            xcorr_peak_lag(const, const, dt_ms=1.0, window_ms=5.0)

        a = np.array([0.0, 1.0, 0.0, 2.0, 0.0])
        b = np.array([0.0, 1.0, 0.0, 2.0, 0.0])
        a_nan = a.copy()
        a_nan[2] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            xcorr_peak_lag(a_nan, b, dt_ms=1.0, window_ms=2.0)

        b_inf = b.copy()
        b_inf[1] = float("inf")
        with pytest.raises(ValueError, match="non-finite"):
            xcorr_peak_lag(a, b_inf, dt_ms=1.0, window_ms=2.0)


class TestPositiveOnlySpikeMask:
    """cv_isi, pairwise_cc_binned_disjoint, and mean_rate_hz treat only > 0 as spikes."""

    def test_cv_isi_ignores_nan_and_negative_values(self):
        # NaN and -1.0 must NOT count as spikes.
        spikes = np.zeros((10, 2), dtype=float)
        spikes[[1, 3, 5, 7], 0] = -1.0
        spikes[[2, 4, 6, 8], 1] = float("nan")
        assert np.isnan(cv_isi(spikes, dt_ms=1.0))

        # Mix positive spikes with NaN/-1.0: positive spikes are evenly spaced -> CV = 0.
        mixed = spikes.copy()
        mixed[[0, 3, 6, 9], 0] = 1.0
        assert cv_isi(mixed, dt_ms=1.0) == pytest.approx(0.0)

    def test_pairwise_cc_ignores_nan_and_negative_values(self):
        # All NaN / negative values must be silent -> NaN.
        spikes = np.zeros((20, 4), dtype=float)
        spikes[::2, 0] = -1.0
        spikes[::2, 1] = float("nan")
        spikes[1::2, 2] = -2.0
        spikes[1::2, 3] = float("nan")
        assert np.isnan(pairwise_cc_binned_disjoint(spikes, dt_ms=1.0, bin_ms=1.0))

    def test_mean_rate_hz_ignores_nan_and_negative_values(self):
        spikes = np.zeros((100, 2), dtype=float)
        spikes[:50, 0] = -1.0
        spikes[50:, 1] = float("nan")
        assert mean_rate_hz(spikes, dt_ms=1.0) == 0.0

        mixed = spikes.copy()
        mixed[::10, 0] = 1.0  # 10 positive spikes over 0.1 s and 2 cells -> 50 Hz
        assert mean_rate_hz(mixed, dt_ms=1.0) == pytest.approx(50.0)

    @pytest.mark.parametrize("bad_dt", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    def test_mean_rate_hz_validates_dt_ms(self, bad_dt):
        spikes = np.zeros((10, 2), dtype=bool)
        with pytest.raises(ValueError, match="dt_ms"):
            mean_rate_hz(spikes, dt_ms=bad_dt)

    @pytest.mark.parametrize("shape", [(0, 4), (10, 0), (0, 0)])
    def test_mean_rate_hz_empty_shapes_return_nan(self, shape):
        assert np.isnan(mean_rate_hz(np.zeros(shape, dtype=bool), dt_ms=1.0))

    def test_mean_rate_hz_rejects_non_2d(self):
        with pytest.raises(ValueError, match="2D"):
            mean_rate_hz(np.zeros(10, dtype=bool), dt_ms=1.0)

    def test_cv_isi_rejects_non_2d_and_invalid_dt(self):
        with pytest.raises(ValueError, match="2D"):
            cv_isi(np.zeros(10, dtype=bool), dt_ms=1.0)
        for bad_dt in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="dt_ms"):
                cv_isi(np.zeros((10, 2), dtype=bool), dt_ms=bad_dt)


class TestPairwiseCcDisjointGuards:
    """Validation and short-trace guards for pairwise_cc_binned_disjoint."""

    def test_rejects_non_2d_and_negative_n_pairs(self):
        with pytest.raises(ValueError, match="2D"):
            pairwise_cc_binned_disjoint(np.zeros(20, dtype=bool), dt_ms=1.0, bin_ms=1.0)
        with pytest.raises(ValueError, match="n_pairs"):
            pairwise_cc_binned_disjoint(
                np.zeros((20, 4), dtype=bool), dt_ms=1.0, bin_ms=1.0, n_pairs=-1
            )

    def test_fewer_than_two_bins_returns_nan_without_warnings(self):
        import warnings

        # 0 full bins and 1 full bin must both return NaN cleanly.
        for n_steps in (0, 3, 5, 9):
            spikes = np.ones((n_steps, 4), dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = pairwise_cc_binned_disjoint(spikes, dt_ms=1.0, bin_ms=5.0)
            assert np.isnan(result)


class TestPopulationRatesGuards:
    """Validation guards for population_rates."""

    @pytest.mark.parametrize("bad_dt", [0.0, -0.1, float("nan"), float("inf"), float("-inf")])
    def test_rejects_invalid_dt_ms(self, bad_dt):
        counts = np.ones((100, 3))
        sizes = {"E": 10, "PV": 10, "SOM": 10}
        with pytest.raises(ValueError, match="dt_ms"):
            population_rates(counts, dt_ms=bad_dt, sizes=sizes, discard_ms=0.0)

    @pytest.mark.parametrize("bad_size", [0, -5, float("nan"), float("inf")])
    def test_rejects_non_positive_or_non_finite_size(self, bad_size):
        counts = np.ones((100, 3))
        sizes = {"E": 10, "PV": bad_size, "SOM": 10}
        with pytest.raises(ValueError, match="sizes"):
            population_rates(counts, dt_ms=1.0, sizes=sizes, discard_ms=0.0)

    @pytest.mark.parametrize("bad_discard", [-1.0, float("nan"), float("inf")])
    def test_rejects_invalid_discard_ms(self, bad_discard):
        counts = np.ones((100, 3))
        sizes = {"E": 10, "PV": 10, "SOM": 10}
        with pytest.raises(ValueError, match="discard"):
            population_rates(counts, dt_ms=1.0, sizes=sizes, discard_ms=bad_discard)

    def test_rejects_overflowing_discard_ratio(self):
        counts = np.ones((100, 3))
        sizes = {"E": 10, "PV": 10, "SOM": 10}
        with pytest.raises(ValueError, match="discard"):
            population_rates(counts, dt_ms=1e-10, sizes=sizes, discard_ms=1e308)


class TestIsiRatioGuards:
    """Validation guards for isi_ratio."""

    def test_rejects_non_1d_input(self):
        with pytest.raises(ValueError, match="1D"):
            isi_ratio(np.array([[0, 2, 6], [1, 3, 7]]))

    @pytest.mark.parametrize(
        "bad_steps",
        [
            [5, 5],
            [0, 0, 5],
            [0, 5, 5],
            [6, 2],
            [0, 5, 3],
        ],
    )
    def test_rejects_non_ascending_or_duplicate_steps(self, bad_steps):
        with pytest.raises(ValueError, match="strictly ascending"):
            isi_ratio(bad_steps)


class TestNonFiniteStepAndBinGuards:
    """NaN and Inf bin_ms/bin_size_ms/dt_ms raise ValueError instead of crashing."""

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
    def test_validate_bin_steps_rejects_bad_values(self, bad):
        with pytest.raises(ValueError):
            _validate_bin_steps(bad, 1.0)
        with pytest.raises(ValueError):
            _validate_bin_steps(1.0, bad)

    def test_validate_bin_steps_rejects_overflow_ratio(self):
        with pytest.raises(ValueError):
            _validate_bin_steps(1e308, 1e-10)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_public_metrics_reject_non_finite_dt_and_bin(self, bad):
        spikes_nt = np.zeros((4, 20), dtype=float)
        spikes_tn = np.zeros((20, 4), dtype=float)
        with pytest.raises(ValueError):
            fano_factor(spikes_nt, bin_size_ms=bad, dt_ms=1.0)
        with pytest.raises(ValueError):
            fano_factor(spikes_nt, bin_size_ms=1.0, dt_ms=bad)
        with pytest.raises(ValueError):
            fleiss_kappa_binary(spikes_nt, bin_ms=1.0, dt_ms=bad)
        with pytest.raises(ValueError):
            activity_regime(spikes_tn, dt_ms=bad)


class TestBinningDocstringsMatchValidator:
    """Docstrings for binned metrics describe exact-multiple validation, not rounding."""

    @pytest.mark.parametrize(
        "fn",
        [mean_pairwise_spike_correlation, burst_index, fano_factor],
    )
    def test_docstring_describes_strict_multiple_not_rounding(self, fn):
        doc = fn.__doc__ or ""
        assert "max(1," not in doc
        assert "round(" not in doc
        assert "1e-9" in doc
