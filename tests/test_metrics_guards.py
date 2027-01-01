"""Guard tests for input validation and edge cases in jaxfne.analysis.metrics."""

import numpy as np
import pytest

from jaxfne.analysis.metrics import (
    _spectral_peak_excess,
    _spectral_peak_hz,
    _validate_bin_steps,
    activity_regime,
    activity_regimes,
    burst_index,
    cv_isi,
    fano_factor,
    fleiss_kappa_binary,
    isi_ratio,
    mean_pairwise_spike_correlation,
    mean_rate_hz,
    pairwise_cc_binned_disjoint,
    population_rates,
    wang_buzsaki_kappa,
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


class TestMetricsRegressions:
    """Regression tests for edge cases, bool/type guards, and overflow safety."""

    def test_activity_regimes_handles_empty_population(self):
        spikes = np.zeros((20, 4), dtype=float)
        spikes[[2, 6, 10, 14], 0] = 1.0
        out = activity_regimes(
            spikes, 1.0, {"empty_list": [], "empty_arr": np.array([]), "p0": [0, 1]}
        )
        for key in ("empty_list", "empty_arr"):
            assert out[key]["label"] == "silent"
            assert np.isnan(out[key]["rate_hz"])
            assert np.isnan(out[key]["active_fraction"])
        assert np.isfinite(out["p0"]["rate_hz"])
        with pytest.raises(IndexError):
            activity_regimes(spikes, 1.0, {"bad_bool": np.array([True], dtype=bool)})

    @pytest.mark.parametrize(
        "bad_steps",
        [
            [0.0, 2.5, 6.0],
            [0.0, 2.0, 6.0],
            np.array([0.0, 2.0, 6.0]),
            [0.0, float("nan"), 6.0],
            [0.0, float("inf"), 6.0],
            [False, True, 3],
            [0, True, 5],
            np.array([False, True]),
            np.array([0, np.bool_(True), 5], dtype=object),
            ["0", "2", "6"],
        ],
    )
    def test_isi_ratio_rejects_non_integer_bool_and_non_finite(self, bad_steps):
        with pytest.raises(ValueError):
            isi_ratio(bad_steps)

    def test_isi_ratio_avoids_int64_diff_overflow_and_handles_uint64_bigint(self):
        two_far = np.array([-5 * 10**18, 5 * 10**18], dtype=np.int64)
        assert isi_ratio(two_far) is None
        three_far = np.array([-5 * 10**18, 5 * 10**18, 9 * 10**18], dtype=np.int64)
        assert isi_ratio(three_far) == pytest.approx(0.4)
        assert isi_ratio([0, 10**20, 3 * 10**20]) == pytest.approx(2.0)
        assert isi_ratio(np.array([0, 2, 6], dtype=np.uint64)) == pytest.approx(2.0)
        assert isi_ratio([]) is None

    def test_burst_index_binarizes_before_binning(self):
        # Negative or NaN entries in the same bin as a spike must not cancel it.
        spikes = np.array(
            [
                [1.0, -1.0],
                [1.0, float("nan")],
            ],
            dtype=float,
        )
        assert burst_index(spikes, bin_ms=2.0, dt_ms=1.0, active_fraction_threshold=1.0) == 1.0

        silent = np.array(
            [
                [-1.0, -2.0],
                [float("nan"), float("nan")],
            ],
            dtype=float,
        )
        assert burst_index(silent, bin_ms=2.0, dt_ms=1.0, active_fraction_threshold=0.5) == 0.0

    @pytest.mark.parametrize("flag", [True, False, np.bool_(True), np.bool_(False)])
    def test_rejects_bool_parameters(self, flag):
        spikes_nt = np.zeros((4, 20), dtype=float)
        spikes_tn = np.zeros((20, 4), dtype=float)
        counts = np.ones((20, 3), dtype=float)
        sizes = {"E": 10, "PV": 10, "SOM": 10}
        a = np.array([0.0, 1.0, 0.0, 2.0])
        b = np.array([0.0, 2.0, 0.0, 1.0])

        with pytest.raises(ValueError, match="active_fraction_threshold"):
            burst_index(spikes_nt, bin_ms=1.0, dt_ms=1.0, active_fraction_threshold=flag)
        with pytest.raises(ValueError, match="bin_size_ms"):
            fano_factor(spikes_nt, bin_size_ms=flag, dt_ms=1.0)
        with pytest.raises(ValueError, match="dt_ms"):
            fano_factor(spikes_nt, bin_size_ms=1.0, dt_ms=flag)
        with pytest.raises(ValueError, match="dt_ms"):
            fleiss_kappa_binary(spikes_nt, bin_ms=1.0, dt_ms=flag)
        with pytest.raises(ValueError):
            _validate_bin_steps(flag, 1.0)
        with pytest.raises(ValueError):
            _validate_bin_steps(1.0, flag)
        with pytest.raises(ValueError, match="dt_ms"):
            activity_regime(spikes_tn, dt_ms=flag)
        with pytest.raises(ValueError, match="dt_ms"):
            cv_isi(spikes_tn, dt_ms=flag)
        with pytest.raises(ValueError, match="n_pairs"):
            pairwise_cc_binned_disjoint(spikes_tn, dt_ms=1.0, bin_ms=1.0, n_pairs=flag)
        with pytest.raises(ValueError, match="dt_ms"):
            mean_rate_hz(spikes_tn, dt_ms=flag)
        with pytest.raises(ValueError, match="dt_ms"):
            population_rates(counts, dt_ms=flag, sizes=sizes, discard_ms=0.0)
        with pytest.raises(ValueError, match="discard"):
            population_rates(counts, dt_ms=1.0, sizes=sizes, discard_ms=flag)
        with pytest.raises(ValueError, match="sizes"):
            population_rates(
                counts, dt_ms=1.0, sizes={"E": flag, "PV": 10, "SOM": 10}, discard_ms=0.0
            )
        with pytest.raises(ValueError, match="dt_ms"):
            xcorr_peak_lag(a, b, dt_ms=flag)
        with pytest.raises(ValueError, match="window_ms"):
            xcorr_peak_lag(a, b, dt_ms=1.0, window_ms=flag)

    @pytest.mark.parametrize("bad_n_pairs", [1.5, 2.0, float("nan"), "2"])
    def test_pairwise_cc_disjoint_rejects_non_integral_n_pairs(self, bad_n_pairs):
        spikes_tn = np.zeros((20, 4), dtype=float)
        with pytest.raises(ValueError, match="n_pairs"):
            pairwise_cc_binned_disjoint(spikes_tn, dt_ms=1.0, bin_ms=1.0, n_pairs=bad_n_pairs)

    def test_spectral_helpers_handle_inf_nperseg(self):
        rate = np.sin(np.linspace(0.0, 4.0 * np.pi, 64))
        assert np.isnan(_spectral_peak_excess(rate, dt_ms=1.0, nperseg=float("inf")))
        assert np.isnan(_spectral_peak_hz(rate, dt_ms=1.0, nperseg=float("inf")))

    @pytest.mark.parametrize("extreme_dt", [1e308, 1e-320])
    def test_cv_isi_is_dt_scale_invariant(self, extreme_dt):
        spikes = np.zeros((20, 2), dtype=bool)
        spikes[[0, 2, 7, 15], 0] = True
        spikes[[1, 4, 7, 10], 1] = True
        ref_cv = cv_isi(spikes, dt_ms=1.0)
        assert np.isfinite(ref_cv) and ref_cv > 0.0
        assert cv_isi(spikes, dt_ms=extreme_dt) == pytest.approx(ref_cv, rel=1e-12)

    @pytest.mark.parametrize("extreme_dt", [1e308, 1e-305])
    def test_activity_regime_cv_is_dt_scale_invariant(self, extreme_dt):
        spikes = np.zeros((20, 2), dtype=bool)
        spikes[[0, 2, 7, 15], 0] = True
        spikes[[1, 4, 7, 10], 1] = True
        ref_cv = cv_isi(spikes, dt_ms=1.0)
        assert np.isfinite(ref_cv) and ref_cv > 0.0
        res = activity_regime(spikes, dt_ms=extreme_dt, thresholds={"bin_ms": extreme_dt})
        assert res["cv_isi"] == pytest.approx(ref_cv, rel=1e-12)

    def test_rate_calculations_avoid_early_overflow(self):
        n_steps, n_cells = 100, 2
        dt_ms = 1e307
        spikes = np.zeros((n_steps, n_cells), dtype=bool)
        spikes[10, 0] = True
        spikes[60, 1] = True
        expected_rate = 2.0 / (n_cells * (n_steps * (dt_ms / 1000.0)))
        assert expected_rate > 0.0 and np.isfinite(expected_rate)
        assert mean_rate_hz(spikes, dt_ms=dt_ms) == pytest.approx(
            expected_rate, rel=1e-12, abs=0.0
        )

        res = activity_regime(spikes, dt_ms=dt_ms, thresholds={"bin_ms": dt_ms})
        assert res["rate_hz"] == pytest.approx(expected_rate, rel=1e-12, abs=0.0)
        assert res["rate_ratio"] == pytest.approx(1.0, rel=1e-12)

    def test_wang_buzsaki_kappa_upper_triangle_exact_zero(self):
        # Disjoint active cells must give exact 0.0 with no diagonal-subtraction drift.
        n_cells = 100
        spikes = np.eye(n_cells, dtype=bool)
        assert wang_buzsaki_kappa(spikes, dt_ms=1.0, bin_ms=1.0) == 0.0

        # Non-trivial 3-cell check against explicit upper-triangle mean.
        s = np.array(
            [
                [1, 1, 0],
                [1, 0, 1],
                [0, 1, 0],
                [0, 0, 0],
            ],
            dtype=bool,
        )
        expected = np.mean([
            1.0 / np.sqrt(2.0 * 2.0),
            1.0 / np.sqrt(2.0 * 1.0),
            0.0 / np.sqrt(2.0 * 1.0),
        ])
        assert wang_buzsaki_kappa(s, dt_ms=1.0, bin_ms=1.0) == pytest.approx(expected, rel=1e-12)
