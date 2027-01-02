"""Tests of analysis guards, merged from 6 files; each part starts with its old file name."""
from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType, SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne
import jaxfne as jtfne
import jaxfne.analysis.granger as granger_mod
from jaxfne._model_manifest import manifest as _manifest_impl
from jaxfne._param_handles import list_parameters
from jaxfne._signals import (
    DatasetSpec,
    LaminarSourceGeometry,
    Objective,
    Signals,
    StimulusSchedule,
    _check_gate_criterion,
    _compute_all_metrics,
    _compute_group_rates_batch,
    _compute_metrics_batch,
    _evaluate_gate_spec,
    _evaluate_loss_spec,
    _evaluate_regularizer_spec,
    _make_poisson_drive,
    _parse_group_rate_targets_spec,
    _validate_edge_gain,
    _validate_poisson_target_indices,
)
from jaxfne.analysis import directionality_index, granger_spectral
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
from jaxfne.fields import (
    EPISTEMIC_CALIBRATED,
    CalibrationTransform,
    CanonicalSource,
    EpistemicRefusal,
    FieldOutput,
    ProbeReadout,
    apply_calibration,
    eeg_proxy_probe,
    emm_proxy_transform,
    lfp_proxy_probe,
    meg_proxy_probe,
    sample_phi_at_probe_depths,
)
from jaxfne.neuronal_tensor import Area, Layer, NeuronalTensor, NeuronType
from jaxfne.util import (
    canonical_compact_summary,
    format_canonical_text_bundle,
    validate_model,
    validate_neuronal_tensor,
)

# --- granger_b65 ---
# Regression tests for spectral Granger causality input and fit checks.
FREQS = np.array([5.0, 10.0, 40.0])
DT_MS = 1.0


def _coupled_var1(
    n: int = 4000,
    seed: int = 7,
    a_xx: float = 0.5,
    a_yy: float = 0.5,
    coupling: float = 0.6,
    noise_scale_y: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    y = np.zeros(n)
    ex = rng.standard_normal(n)
    ey = noise_scale_y * rng.standard_normal(n)
    for t in range(1, n):
        x[t] = a_xx * x[t - 1] + ex[t]
        y[t] = a_yy * y[t - 1] + coupling * x[t - 1] + ey[t]
    return x, y


class TestInputDimensionalityRefusals:
    def test_2d_x_refused_before_ravel(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((200, 2))
        y = rng.standard_normal(400)
        with pytest.raises(ValueError, match="1-D"):
            granger_spectral(x, y, DT_MS, 2, FREQS)

    def test_2d_y_refused_before_ravel(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(400)
        y = rng.standard_normal((200, 2))
        with pytest.raises(ValueError, match="1-D"):
            granger_spectral(x, y, DT_MS, 2, FREQS)

    def test_2d_freqs_refused_before_ravel(self):
        x, y = _coupled_var1(n=500)
        freqs_2d = np.array([[5.0, 10.0], [20.0, 40.0]])
        with pytest.raises(ValueError, match="1-D"):
            granger_spectral(x, y, DT_MS, 2, freqs_2d)

    def test_0d_freqs_refused(self):
        x, y = _coupled_var1(n=500)
        with pytest.raises(ValueError, match="1-D"):
            granger_spectral(x, y, DT_MS, 2, 10.0)


class TestDemeaningAndStationarity:
    def test_nonzero_mean_traces_match_centered_recovery(self):
        x, y = _coupled_var1(n=4000, seed=19, coupling=0.6)
        zero_mean = granger_spectral(x, y, DT_MS, 1, FREQS)
        shifted = granger_spectral(x + 50.0, y + 120.0, DT_MS, 1, FREQS)
        np.testing.assert_allclose(shifted["gc_xy"], zero_mean["gc_xy"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(shifted["gc_yx"], zero_mean["gc_yx"], rtol=1e-10, atol=1e-10)

    def test_nonzero_mean_uncoupled_ar1_stays_near_zero(self):
        rng = np.random.default_rng(23)
        n = 4000
        x = np.zeros(n)
        y = np.zeros(n)
        ex = rng.standard_normal(n)
        ey = rng.standard_normal(n)
        for t in range(1, n):
            x[t] = 0.7 * x[t - 1] + ex[t]
            y[t] = 0.7 * y[t - 1] + ey[t]
        out = granger_spectral(x + 100.0, y + 200.0, DT_MS, 2, FREQS)
        assert bool((out["gc_xy"] < 0.05).all())
        assert bool((out["gc_yx"] < 0.05).all())

    def test_stationary_high_persistence_ar1_passes(self):
        x, y = _coupled_var1(n=8000, seed=29, a_xx=0.95, a_yy=0.95, coupling=0.05)
        out = granger_spectral(x, y, DT_MS, 1, FREQS)
        assert bool(np.isfinite(out["gc_xy"]).all())
        assert bool(np.isfinite(out["gc_yx"]).all())
        assert bool((out["gc_xy"] > out["gc_yx"]).all())

    def test_explosive_process_refused(self):
        rng = np.random.default_rng(31)
        n = 150
        x = np.zeros(n)
        y = np.zeros(n)
        ex = rng.standard_normal(n)
        ey = rng.standard_normal(n)
        for t in range(1, n):
            x[t] = 1.05 * x[t - 1] + ex[t]
            y[t] = 0.5 * y[t - 1] + 0.1 * x[t - 1] + ey[t]
        with pytest.raises(ValueError, match="non-stationary|spectral radius"):
            granger_spectral(x, y, DT_MS, 1, FREQS)

    def test_unit_root_oscillation_refused(self):
        rng = np.random.default_rng(37)
        n = 200
        x = (-1.0) ** np.arange(n, dtype=float)
        y = np.zeros(n)
        ey = rng.standard_normal(n)
        for k in range(1, n):
            y[k] = 0.5 * y[k - 1] + ey[k]
        with pytest.raises(ValueError, match="non-stationary|spectral radius"):
            granger_spectral(x, y, DT_MS, 1, FREQS)


class TestDegenerateFitsAndDenominators:
    def test_rank_deficient_design_matrix_refused(self):
        rng = np.random.default_rng(41)
        x = rng.standard_normal(500)
        y = 2.0 * x
        with pytest.raises(ValueError, match="rank"):
            granger_spectral(x, y, DT_MS, 2, FREQS)

    def test_singular_residual_covariance_refused(self):
        """Full-rank VAR(1) design with exact zero means and collinear innovations."""
        rng = np.random.default_rng(43)
        n = 500
        t_idx = np.arange(n, dtype=float)
        u = rng.standard_normal(n - 1)
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.3 * x[t - 1] + u[t - 1]
        x_h = 0.3**t_idx
        x = x - (float(np.sum(x)) / float(np.sum(x_h))) * x_h
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.4 * y[t - 1] + 0.2 * x[t - 1] + 2.0 * u[t - 1]
        y_h = 0.4**t_idx
        y = y - (float(np.sum(y)) / float(np.sum(y_h))) * y_h
        with pytest.raises(ValueError, match="singular|collinear"):
            granger_spectral(x, y, DT_MS, 1, FREQS)

    def test_ill_conditioned_transfer_refused(self, monkeypatch):
        x, y = _coupled_var1(n=500, seed=47, coupling=0.4)
        real_cond = np.linalg.cond

        def fake_cond(mat, *args, **kwargs):
            if np.asarray(mat).shape == (2, 2) and np.iscomplexobj(mat):
                return 1e14
            return real_cond(mat, *args, **kwargs)

        monkeypatch.setattr(granger_mod.np.linalg, "cond", fake_cond)
        with pytest.raises(ValueError, match="ill-conditioned|singular"):
            granger_spectral(x, y, DT_MS, 1, FREQS)

    def test_non_positive_geweke_denominator_refused(self, monkeypatch):
        x, y = _coupled_var1(n=500, seed=53, coupling=0.4)
        real_inv = np.linalg.inv

        def fake_inv(mat):
            if np.asarray(mat).shape == (2, 2) and np.iscomplexobj(mat):
                # Force H[1, 1] and H[1, 0] to zero so den_xy == 0.0 while S is finite.
                out = real_inv(mat)
                out[1, :] = 0.0
                return out
            return real_inv(mat)

        monkeypatch.setattr(granger_mod.np.linalg, "inv", fake_inv)
        with pytest.raises(ValueError, match="denominator|spectral density"):
            granger_spectral(x, y, DT_MS, 1, FREQS)


class TestDirectionalityIndexNonNegative:
    def test_negative_gc_xy_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            directionality_index(-0.1, 0.5)

    def test_negative_gc_yx_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            directionality_index(0.5, -0.1)

    def test_negative_element_in_array_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            directionality_index(np.array([0.2, -1e-9]), np.array([0.3, 0.4]))

    def test_outputs_bounded_in_unit_interval(self):
        got = directionality_index(
            np.array([0.0, 0.0, 1.0, 1e8, 0.5]),
            np.array([0.0, 1.0, 0.0, 1e-8, 0.5]),
        )
        assert bool((got >= -1.0).all() and (got <= 1.0).all())
        assert float(got[0]) == 0.0
        assert float(got[1]) == -1.0
        assert float(got[2]) == 1.0

    def test_huge_and_subnormal_values_avoid_overflow_and_underflow(self):
        assert float(directionality_index(1e308, 0.5e308)) == pytest.approx(1.0 / 3.0)
        assert float(directionality_index(1.5e308, 0.75e308)) == pytest.approx(1.0 / 3.0)
        assert float(directionality_index(1e308, 0.9e308)) == pytest.approx(0.1 / 1.9)
        got = directionality_index(
            np.array([1e308, 0.0, 1e-320]),
            np.array([0.9e308, 0.0, 0.5e-320]),
        )
        np.testing.assert_allclose(got, [0.1 / 1.9, 0.0, 1.0 / 3.0], rtol=1e-12)


class TestChannelRescaling:
    @pytest.mark.parametrize("sx,sy", [(1.0, 1e-12), (1e-200, 1e-200), (1e154, 1e154), (1e154, 1e-200)])
    def test_granger_spectral_invariant_to_channel_scales(self, sx: float, sy: float):
        x, y = _coupled_var1(n=2000, seed=61, coupling=0.5)
        ref = granger_spectral(x, y, DT_MS, 2, FREQS)
        got = granger_spectral(x * sx, y * sy, DT_MS, 2, FREQS)
        np.testing.assert_allclose(got["gc_xy"], ref["gc_xy"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(got["gc_yx"], ref["gc_yx"], rtol=1e-10, atol=1e-12)


class TestScalarAndDtypeRefusals:
    @pytest.mark.parametrize("bad_dt", [True, False, np.bool_(True), np.array(True), 10**400, 1.0 + 0j])
    def test_dt_ms_rejects_bool_overflow_and_complex(self, bad_dt):
        x, y = _coupled_var1(n=500, seed=67)
        with pytest.raises(ValueError, match="dt_ms"):
            granger_spectral(x, y, bad_dt, 2, FREQS)

    def test_traces_reject_bool_complex_and_non_numeric(self):
        x, y = _coupled_var1(n=500, seed=71)
        b = (x > 0.0)
        c = x + 1j * np.zeros_like(x)
        s = np.array([f"{v:.3f}" for v in x])
        obj = np.array([None] * x.size, dtype=object)
        for bad in (b, c, s, obj):
            with pytest.raises(ValueError, match="real numeric"):
                granger_spectral(bad, y, DT_MS, 2, FREQS)
            with pytest.raises(ValueError, match="real numeric"):
                granger_spectral(x, bad, DT_MS, 2, FREQS)

    def test_freqs_hz_rejects_bool_complex_and_non_numeric(self):
        x, y = _coupled_var1(n=500, seed=73)
        for bad in (
            np.array([True, False]),
            np.array([5.0 + 1j, 10.0]),
            np.array(["5.0", "10.0"]),
            np.array([None, 10.0], dtype=object),
        ):
            with pytest.raises(ValueError, match="real numeric"):
                granger_spectral(x, y, DT_MS, 2, bad)

    def test_directionality_index_rejects_bool_complex_and_non_numeric(self):
        for bad in (
            True,
            np.array([True, False]),
            np.array([1.0 + 0j, 0.5]),
            np.array(["1.0", "0.5"]),
            np.array([None, 0.5], dtype=object),
        ):
            with pytest.raises(ValueError, match="real numeric"):
                directionality_index(bad, np.array([0.5, 0.5]))
            with pytest.raises(ValueError, match="real numeric"):
                directionality_index(np.array([0.5, 0.5]), bad)


# --- metrics_guards ---
# Guard tests for input validation and edge cases in jaxfne.analysis.metrics.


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


# --- probes_b64 ---
# Regression tests for jaxfne.fields.probes validation and dtype fixes.


def _sample_field_output() -> FieldOutput:
    phi = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
    return FieldOutput(
        source_proxy=phi,
        phi_e_proxy=phi,
        csd_proxy=phi + 10.0,
        lfp_proxy=phi + 1.0,
        kernel=jnp.zeros((3, 2), dtype=jnp.float32),
        contact_depths=jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32),
        diagnostics={},
    )


# ─── sample_phi_at_probe_depths ───────────────────────────────────────────────
@pytest.mark.parametrize(
    ("field_z", "probe_z", "match"),
    [
        (jnp.array(0.5), jnp.array([0.5]), "1D"),
        (jnp.array([[0.0, 0.5, 1.0]]), jnp.array([0.5]), "1D"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array(0.5), "1D"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([[0.5]]), "1D"),
        (jnp.array([], dtype=jnp.float32), jnp.array([0.5]), "non-empty"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([], dtype=jnp.float32), "non-empty"),
        (jnp.array([0.0, float("nan"), 1.0]), jnp.array([0.5]), "finite"),
        (jnp.array([0.0, 0.5, float("inf")]), jnp.array([0.5]), "finite"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([float("nan")]), "finite"),
        (jnp.array([0.0, 0.5, 1.0]), jnp.array([float("-inf")]), "finite"),
        (jnp.array([1.0, 0.5, 0.0]), jnp.array([0.5]), "strictly increasing"),
        (jnp.array([0.0, 1.0, 0.5]), jnp.array([0.5]), "strictly increasing"),
        (jnp.array([0.0, 0.5, 0.5]), jnp.array([0.25]), "strictly increasing"),
    ],
)
def test_sample_phi_validates_depths(field_z, probe_z, match):
    phi = jnp.ones((2, 3), dtype=jnp.float32)
    with pytest.raises(ValueError, match=match):
        sample_phi_at_probe_depths(phi, field_z, probe_z)


def test_sample_phi_integer_input_preserves_fractional_depths():
    phi = jnp.array([[0, 10]], dtype=jnp.int32)
    field_z = jnp.array([0.0, 1.0], dtype=jnp.float32)
    probe_z = jnp.array([0.25, 0.5, 0.75], dtype=jnp.float32)
    out = sample_phi_at_probe_depths(phi, field_z, probe_z)
    np.testing.assert_allclose(np.asarray(out), [[2.5, 5.0, 7.5]], rtol=1e-6, atol=1e-6)


def test_sample_phi_jit_compatible():
    @jax.jit
    def _fn(phi, fz, pz):
        return sample_phi_at_probe_depths(phi, fz, pz)

    phi = jnp.array([[0.0, 2.0, 4.0]], dtype=jnp.float32)
    out = _fn(phi, jnp.array([0.0, 0.5, 1.0]), jnp.array([0.25, 0.75]))
    np.testing.assert_allclose(np.asarray(out), [[1.0, 3.0]], rtol=1e-6, atol=1e-6)


# ─── emm_proxy_transform ──────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "weights",
    [
        (-1.0, 1.0, 1.0),
        (1.0, -0.5, 1.0),
        (1.0, 1.0, -2.0),
        (0.0, 0.0, 0.0),
        (float("nan"), 1.0, 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, 1.0, float("-inf")),
        (True, 1.0, 1.0),
        (1.0, False, 1.0),
        (1.0, 1.0, np.bool_(True)),
        ("1.0", 1.0, 1.0),
        (1.0, 1 + 0j, 1.0),
        (1e308, 1e308, 0.0),
    ],
)
def test_emm_proxy_transform_rejects_invalid_weights(weights):
    spk = jnp.ones((4,), dtype=jnp.float32)
    src = jnp.ones((4, 2), dtype=jnp.float32)
    phi = jnp.ones((4, 3), dtype=jnp.float32)
    with pytest.raises(ValueError):
        emm_proxy_transform(spk, src, phi, *weights)


def test_emm_proxy_transform_allows_zero_subset_with_positive_sum():
    spk = jnp.full((3,), 5.0, dtype=jnp.float32)
    src = jnp.full((3, 2), 3.0, dtype=jnp.float32)
    phi = jnp.full((3, 4), 7.0, dtype=jnp.float32)
    out = emm_proxy_transform(spk, src, phi, lambda_spk=0.0, lambda_src=2.0, lambda_field=0.0)
    np.testing.assert_allclose(np.asarray(out), np.full((3, 1), 6.0), rtol=1e-6, atol=1e-6)


# ─── CalibrationTransform & apply_calibration ─────────────────────────────────
@pytest.mark.parametrize(
    "kw",
    [
        {"conductivity": np.float32(-1.0)},
        {"conductivity": np.float32(0.0)},
        {"conductivity": np.float32(np.nan)},
        {"conductivity": np.float64(np.inf)},
        {"distance": np.float32(-0.5)},
        {"distance": np.float32(np.nan)},
        {"distance": np.float64(np.inf)},
        {"scale": np.float32(0.0)},
        {"scale": np.float32(np.nan)},
        {"scale": np.float32(np.inf)},
        {"scale": np.bool_(True)},
        {"offset": np.float32(np.nan)},
        {"offset": np.float32(-np.inf)},
        {"offset": np.bool_(False)},
    ],
)
def test_calibration_transform_validates_numpy_reals(kw):
    base = {"units": "uV", "conductivity": 0.33, "distance": 100.0}
    base.update(kw)
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(**base)


def test_calibration_transform_accepts_valid_real_scalars():
    tx = CalibrationTransform(
        units="uV",
        conductivity=np.float32(0.33),
        distance=np.int32(50),
        scale=np.float32(2.5),
        offset=Fraction(1, 2),
    )
    assert isinstance(tx.scale, float) and tx.scale == pytest.approx(2.5)
    assert isinstance(tx.offset, float) and tx.offset == pytest.approx(0.5)


def test_apply_calibration_dict_probe_data_raises_epistemic_refusal():
    ro = ProbeReadout(name="dict_probe", kind="custom", data={"a": 1}, report={})
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0, scale=2.0)
    with pytest.raises(EpistemicRefusal):
        apply_calibration(ro, tx)


@pytest.mark.parametrize("scale_kw", [{"scale": 2.0}, {"offset": 1.0}])
def test_apply_calibration_refuses_unmatched_field_units_with_transform(scale_kw):
    fld = _sample_field_output()
    tx = CalibrationTransform(units="T", conductivity=0.33, distance=100.0, **scale_kw)
    with pytest.raises(EpistemicRefusal):
        apply_calibration(fld, tx)


def test_apply_calibration_selective_scaling_preserved():
    fld = _sample_field_output()
    tx_uv = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0, scale=10.0)
    cal = apply_calibration(fld, tx_uv)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED
    np.testing.assert_allclose(np.asarray(cal.lfp_proxy), np.asarray(fld.lfp_proxy) * 10.0)
    np.testing.assert_allclose(np.asarray(cal.phi_e_proxy), np.asarray(fld.phi_e_proxy) * 10.0)
    np.testing.assert_array_equal(np.asarray(cal.csd_proxy), np.asarray(fld.csd_proxy))


def test_apply_calibration_csd_unit_scales_csd_only():
    fld = _sample_field_output()
    tx_csd = CalibrationTransform(units="uA/mm^3", conductivity=0.33, distance=100.0, scale=3.0)
    cal = apply_calibration(fld, tx_csd)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED
    np.testing.assert_allclose(np.asarray(cal.csd_proxy), np.asarray(fld.csd_proxy) * 3.0)
    np.testing.assert_array_equal(np.asarray(cal.lfp_proxy), np.asarray(fld.lfp_proxy))


def test_apply_calibration_unmatched_unit_without_scale_or_offset_still_seals():
    fld = _sample_field_output()
    tx = CalibrationTransform(units="T", conductivity=0.33, distance=100.0)
    cal = apply_calibration(fld, tx)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED


# ─── lfp_proxy_probe, eeg_proxy_probe, meg_proxy_probe ────────────────────────
def test_lfp_proxy_probe_synthesized_contacts_with_integer_phi():
    phi = jnp.array([[0, 10, 20]], dtype=jnp.int32)
    out = lfp_proxy_probe(
        phi,
        contact_depths=jnp.array([0.25, 0.75], dtype=jnp.float32),
        allow_synthesized_field_contacts=True,
    )
    np.testing.assert_allclose(np.asarray(out.data), [[5.0, 15.0]], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "phi",
    [
        jnp.array(1.0),
        jnp.ones((4,), dtype=jnp.float32),
        jnp.ones((2, 3, 4), dtype=jnp.float32),
    ],
)
def test_lfp_proxy_probe_rejects_non_2d_without_contact_depths(phi):
    with pytest.raises(ValueError, match="2D"):
        lfp_proxy_probe(phi)


def test_lfp_proxy_probe_rejects_0d_with_synthesized_contacts():
    with pytest.raises(ValueError, match="2D"):
        lfp_proxy_probe(
            jnp.array(1.0),
            contact_depths=jnp.array([0.5]),
            allow_synthesized_field_contacts=True,
        )


@pytest.mark.parametrize("probe_fn", [eeg_proxy_probe, meg_proxy_probe])
def test_eeg_meg_proxy_probe_validates_shape_and_n_sensors(probe_fn):
    with pytest.raises(ValueError):
        probe_fn(jnp.array(1.0))
    with pytest.raises(ValueError, match="n_sensors"):
        probe_fn(jnp.ones((5, 4), dtype=jnp.float32), n_sensors=8)
    with pytest.raises(ValueError, match="n_sensors"):
        probe_fn(jnp.ones((5, 4), dtype=jnp.float32), n_sensors=True)
    ok = probe_fn(jnp.ones((5, 4), dtype=jnp.float32), n_sensors=4)
    assert ok.report["observation"]["operator_chain"]["probe"]["n_sensors"] == 4


# --- probes_guards ---
# Regression tests for jaxfne.fields.probes guard and precision fixes.


# ─── _declared_number via CalibrationTransform ────────────────────────────────
@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        1 + 0j,
        1 + 2j,
        np.complex64(1.0),
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
        [],
        {},
        (),
        set(),
        object(),
        np.array(0.33),
        jnp.array(0.33),
        "",
        "   ",
    ],
)
def test_calibration_transform_rejects_invalid_conductivity_and_distance(bad_value):
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(units="uV", conductivity=bad_value, distance=1.0)
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(units="uV", conductivity=0.33, distance=bad_value)


def test_calibration_transform_rejects_zero_conductivity_accepts_zero_distance():
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(units="uV", conductivity=0.0, distance=1.0)
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=0.0)
    assert tx.distance == 0.0


def test_calibration_transform_accepts_non_empty_string_tags():
    tx = CalibrationTransform(
        units="uV",
        conductivity="homogeneous_isotropic",
        distance="declared_contact_geometry",
    )
    assert tx.conductivity == "homogeneous_isotropic"
    assert tx.distance == "declared_contact_geometry"


# ─── emm_proxy_transform: weight normalization & spike_rate shape ──────────────
@pytest.mark.parametrize(
    "scale",
    [1e40, 1e-40, 1e-46, 1e-300, 1e300],
)
def test_emm_proxy_transform_extreme_equal_weights_avoid_nan(scale):
    spk = jnp.full((4,), 2.0, dtype=jnp.float32)
    src = jnp.full((4, 3), 1.0, dtype=jnp.float32)
    phi = jnp.full((4, 2), 2.0, dtype=jnp.float32)
    # (2 + 3*1 + 2*4) / 3 = 13 / 3
    out = emm_proxy_transform(
        spk, src, phi, lambda_spk=scale, lambda_src=scale, lambda_field=scale
    )
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_allclose(
        np.asarray(out), np.full((4, 1), 13.0 / 3.0), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("shape", [(4, 0), (4, 2), (4, 5)])
def test_emm_proxy_transform_rejects_spike_rate_m_not_one(shape):
    spk = jnp.ones(shape, dtype=jnp.float32)
    src = jnp.ones((4, 3), dtype=jnp.float32)
    phi = jnp.ones((4, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="spike_rate"):
        emm_proxy_transform(spk, src, phi)


def test_emm_proxy_transform_accepts_spike_rate_t_by_1():
    spk = jnp.full((4, 1), 2.0, dtype=jnp.float32)
    src = jnp.full((4, 3), 1.0, dtype=jnp.float32)
    phi = jnp.full((4, 2), 2.0, dtype=jnp.float32)
    out = emm_proxy_transform(spk, src, phi)
    assert out.shape == (4, 1)
    np.testing.assert_allclose(
        np.asarray(out), np.full((4, 1), 13.0 / 3.0), rtol=1e-6, atol=1e-6
    )


# ─── sample_phi_at_probe_depths: float64 depth precision under x64 ────────────
def test_sample_phi_preserves_float64_depths_under_x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        phi = jnp.array([[0.0, 1.0]], dtype=jnp.float32)
        # Spacing of 1e-7 around 1.0 collapses to equal values in float32.
        field_z = jnp.array([1.0, 1.0 + 1e-7], dtype=jnp.float64)
        probe_z = jnp.array([1.0 + 2.5e-8, 1.0 + 7.5e-8], dtype=jnp.float64)
        out = sample_phi_at_probe_depths(phi, field_z, probe_z)
        assert out.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(out), [[0.25, 0.75]], rtol=1e-6, atol=1e-6)
    finally:
        jax.config.update("jax_enable_x64", prev)


# ─── apply_calibration: data=None with declared scale/offset ──────────────────
@pytest.mark.parametrize("scale_kw", [{"scale": 2.0}, {"offset": 1.0}])
def test_apply_calibration_refuses_probe_readout_data_none_with_transform(scale_kw):
    ro = ProbeReadout(name="empty", kind="custom", data=None, report={})
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0, **scale_kw)
    with pytest.raises(EpistemicRefusal, match="no scalable field"):
        apply_calibration(ro, tx)


def test_apply_calibration_allows_probe_readout_data_none_without_transform():
    ro = ProbeReadout(name="empty", kind="custom", data=None, report={})
    tx = CalibrationTransform(units="uV", conductivity=0.33, distance=100.0)
    cal = apply_calibration(ro, tx)
    assert cal.epistemic_level == EPISTEMIC_CALIBRATED
    assert cal.data is None


# ─── quantity_units validation & CanonicalSource.provenance copy ──────────────
@pytest.mark.parametrize(
    "bad_qu",
    [
        {"lfp_proxy": None},
        {None: "uV"},
        {"lfp_proxy": 123},
        {1: "uV"},
        {"lfp_proxy": "  "},
        {"": "uV"},
        42,
        True,
        "uV",
        b"uV",
        ["ab"],
        [("lfp_proxy",)],
        [("lfp_proxy", "uV", "extra")],
        [("lfp_proxy", None)],
    ],
)
def test_calibration_transform_rejects_invalid_quantity_units(bad_qu):
    with pytest.raises(EpistemicRefusal):
        CalibrationTransform(
            units="uV",
            conductivity=0.33,
            distance=100.0,
            quantity_units=bad_qu,
        )


def test_calibration_transform_accepts_mapping_proxy_and_pairs():
    tx_mp = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        quantity_units=MappingProxyType({"lfp_proxy": "uV", "csd_proxy": "uA/mm^3"}),
    )
    assert tx_mp.quantity_units == (("csd_proxy", "uA/mm^3"), ("lfp_proxy", "uV"))
    tx_pairs = CalibrationTransform(
        units="uV",
        conductivity=0.33,
        distance=100.0,
        quantity_units=tx_mp.quantity_units,
    )
    assert tx_pairs.quantity_units == tx_mp.quantity_units


def test_canonical_source_copies_provenance_dict():
    prov = {"origin": "test", "version": 1}
    q = CanonicalSource(data=jnp.zeros((2, 3), dtype=jnp.float32), provenance=prov)
    prov["origin"] = "mutated"
    prov["extra"] = True
    assert q.provenance == {"origin": "test", "version": 1}


# --- signals_and_util_guards ---
# Regression and guard tests for jaxfne._signals and jaxfne.util.


def _small_edge_model():
    cfg = (
        jaxfne.Configuration()
        .runtime(seed=0, dtype="float32", duration_ms=2.0, dt_ms=0.5, recurrent_backend="edge_list")
        .column(name="V1", layers=["L4"], n=8)
        .cell_types({"E": 0.5, "PV": 0.5})
        .set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes", "V_m"])
    )
    return jaxfne.construct(cfg)


# ---------------------------------------------------------------------------
# H1: Objective.gate & _evaluate_gate_spec for config-metadata flags
# ---------------------------------------------------------------------------
def test_objective_gate_defaults_config_metric_to_exact():
    obj = Objective().gate("claim_level", "computational_scaffold", metric="claim_level")
    assert obj.gates[0]["criterion"] == "exact"

    warnings: list[str] = []
    res = _evaluate_gate_spec(obj.gates[0], {}, warnings, strict=False, cfg_meta={})
    assert res["criterion"] == "exact"
    assert res["pass"] is True
    assert res["status"] == "pass"

    obj_num = Objective().gate("rate_gate", 50.0, metric="spike_rate_hz_mean")
    assert obj_num.gates[0]["criterion"] == "below"


def test_evaluate_gate_spec_refuses_numeric_criterion_on_config_flag():
    spec = {
        "name": "claim_level_numeric",
        "metric": "claim_level",
        "threshold": "computational_scaffold",
        "criterion": "below",
    }
    warnings: list[str] = []
    res = _evaluate_gate_spec(spec, {}, warnings, strict=False, cfg_meta={})
    assert res["pass"] is False
    assert "unsupported_criterion" in res["status"]
    assert warnings


# ---------------------------------------------------------------------------
# H2: _make_poisson_drive scalar validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate_hz": float("nan"), "amplitude": 1.0, "dt_ms": 0.1},
        {"rate_hz": float("inf"), "amplitude": 1.0, "dt_ms": 0.1},
        {"rate_hz": True, "amplitude": 1.0, "dt_ms": 0.1},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": 0.0},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": -0.1},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": float("nan")},
        {"rate_hz": 10.0, "amplitude": 1.0, "dt_ms": True},
        {"rate_hz": 10.0, "amplitude": float("nan"), "dt_ms": 0.1},
        {"rate_hz": 10.0, "amplitude": float("inf"), "dt_ms": 0.1},
        {"rate_hz": 10.0, "amplitude": False, "dt_ms": 0.1},
        {"rate_hz": 1e10, "amplitude": 1.0, "dt_ms": 1.0},
    ],
)
def test_make_poisson_drive_rejects_invalid_scalars(kwargs):
    with pytest.raises(ValueError):
        _make_poisson_drive(n_steps=10, n_neurons=4, seed=0, **kwargs)


# ---------------------------------------------------------------------------
# H3 & M5: StimulusSchedule.to_array frequency_hz and dtype
# ---------------------------------------------------------------------------
def test_stimulus_schedule_frequency_zero_is_zero_not_flat():
    sched = StimulusSchedule(
        events=({"onset_ms": 0.0, "duration_ms": 2.0, "amplitude": 5.0, "frequency_hz": 0.0},),
        n_neurons=3,
    )
    arr = np.asarray(sched.to_array(n_steps=20, dt_ms=0.1))
    assert np.all(arr == 0.0)


@pytest.mark.parametrize("bad_freq", [-1.0, float("nan"), float("inf"), True, "10"])
def test_stimulus_schedule_rejects_invalid_frequency_hz(bad_freq):
    sched = StimulusSchedule(
        events=({"onset_ms": 0.0, "duration_ms": 2.0, "amplitude": 5.0, "frequency_hz": bad_freq},),
        n_neurons=2,
    )
    with pytest.raises(ValueError, match="frequency_hz"):
        sched.to_array(n_steps=20, dt_ms=0.1)


def test_stimulus_schedule_rejects_unsupported_dtype():
    sched = StimulusSchedule(events=(), n_neurons=2)
    with pytest.raises(ValueError, match="dtype"):
        sched.to_array(n_steps=5, dt_ms=0.1, dtype="float16")


def test_stimulus_schedule_float64_preserves_precision_when_x64_enabled():
    import jax

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("jax_enable_x64 is disabled in this process")
    eps = 1e-10
    sched = StimulusSchedule(
        events=(
            {"onset_ms": 0.0, "duration_ms": 1.0, "amplitude": 1.0},
            {"onset_ms": 0.0, "duration_ms": 1.0, "amplitude": eps},
        ),
        n_neurons=1,
    )
    arr = np.asarray(sched.to_array(n_steps=10, dt_ms=0.1, dtype="float64"))
    assert arr.dtype == np.float64
    assert arr[0, 0] - 1.0 == pytest.approx(eps, rel=1e-6)


# ---------------------------------------------------------------------------
# M4: Non-finite metric guards in loss/regularizer/gate evaluators
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_evaluators_treat_non_finite_metrics_as_unavailable(bad_val):
    metrics = {"kappa_synchrony": bad_val}
    warnings: list[str] = []

    loss_res = _evaluate_loss_spec(
        {"name": "sync_loss", "metric": "kappa_synchrony", "target": 0.0, "weight": 1.0},
        metrics,
        warnings,
        strict=False,
    )
    assert loss_res["status"] == "metric_unavailable"
    assert loss_res["value"] is None
    assert loss_res["weighted_value"] is None
    json.dumps(loss_res, allow_nan=False)

    reg_res = _evaluate_regularizer_spec(
        {"name": "sync_reg", "metric": "kappa_synchrony", "target": 0.0, "weight": 1.0},
        metrics,
        warnings,
        strict=False,
    )
    assert reg_res["status"] == "metric_unavailable"
    assert reg_res["value"] is None
    assert reg_res["weighted_value"] is None
    json.dumps(reg_res, allow_nan=False)

    gate_res = _evaluate_gate_spec(
        {"name": "sync_gate", "metric": "kappa_synchrony", "threshold": 0.5, "criterion": "below"},
        metrics,
        warnings,
        strict=False,
    )
    assert gate_res["status"] == "metric_unavailable"
    assert gate_res["value"] is None
    assert gate_res["pass"] is False
    json.dumps(gate_res, allow_nan=False)


# ---------------------------------------------------------------------------
# M6: LaminarSourceGeometry.positions_array dtype guards
# ---------------------------------------------------------------------------
def test_positions_array_refuses_float64_without_x64_and_bad_dtype():
    import jax

    geom = LaminarSourceGeometry(populations=(), n_units_total=0)
    with pytest.raises(ValueError, match="dtype"):
        geom.positions_array(dtype="bfloat16")
    if not bool(jax.config.read("jax_enable_x64")):
        with pytest.raises(ValueError, match="jax_enable_x64"):
            geom.positions_array(dtype="float64")


# ---------------------------------------------------------------------------
# M7: _validate_poisson_target_indices rejects bool/np.bool_/jnp.bool_/float
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_entry",
    [True, False, np.bool_(True), jnp.bool_(False), 1.0, np.float32(2.0), "0"],
)
def test_validate_poisson_target_indices_rejects_non_integers(bad_entry):
    with pytest.raises(ValueError, match="integer neuron indices"):
        _validate_poisson_target_indices([bad_entry], n_neurons=5)


def test_validate_poisson_target_indices_accepts_ints():
    assert _validate_poisson_target_indices([0, np.int32(2), 4], n_neurons=5) == [0, 2, 4]


# ---------------------------------------------------------------------------
# M8: _compute_group_rates_batch bounds check
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_idx", [-1, 4, 100])
def test_compute_group_rates_batch_rejects_oob_indices(bad_idx):
    spikes_b = jnp.zeros((2, 10, 4), dtype=jnp.float32)
    with pytest.raises(ValueError, match="out of bounds"):
        _compute_group_rates_batch(
            spikes_b,
            dt_ms=0.1,
            window_slices=(0, 10),
            group_indices={"g": [0, bad_idx]},
        )


# ---------------------------------------------------------------------------
# M9: spike_rate_hz_mean returns None for single-step or non-positive dt_ms
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "time_ms",
    [
        jnp.asarray([0.0], dtype=jnp.float32),
        jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        jnp.asarray([1.0, 0.5], dtype=jnp.float32),
    ],
)
def test_spike_rate_hz_mean_none_for_invalid_time_axis(time_ms):
    n_t = int(time_ms.shape[0])
    spikes = jnp.ones((n_t, 3), dtype=jnp.float32)
    voltages = jnp.zeros((n_t, 3), dtype=jnp.float32)
    sig = Signals(time_ms=time_ms, V_m=voltages, spikes=spikes, sources=None, field=None, metadata={})
    assert _compute_all_metrics(sig)["spike_rate_hz_mean"] is None

    batch_rows = _compute_metrics_batch(
        time_ms,
        voltages[None, ...],
        spikes[None, ...],
        None,
        frozenset({"spike_rate_hz_mean"}),
    )
    assert batch_rows[0]["spike_rate_hz_mean"] is None


# ---------------------------------------------------------------------------
# LOW guards in _signals.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_schedule",
    [
        [True, 1.0, 1.0, 1.0],
        [np.bool_(False), 1.0, 1.0, 1.0],
        [1.0 + 0.0j, 1.0, 1.0, 1.0],
        [1.0 + 2.0j, 1.0, 1.0, 1.0],
    ],
)
def test_validate_edge_gain_rejects_mixed_bool_and_complex(bad_schedule):
    with pytest.raises(ValueError):
        _validate_edge_gain({"pre": "E", "post": "E", "schedule": bad_schedule}, n_steps=4)


@pytest.mark.parametrize("bad_sr", [float("nan"), float("inf"), True, 0.0, -10.0])
def test_dataset_spec_validate_rejects_bad_sampling_rate(bad_sr):
    spec = DatasetSpec(name="ds", sampling_rate_hz=bad_sr)
    res = spec.validate()
    assert res["valid"] is False
    assert "sampling_rate_hz_must_be_positive" in res["issues"]


def test_check_gate_criterion_rejects_unknown_and_reversed_bounds():
    with pytest.raises(ValueError, match="unknown gate criterion"):
        _check_gate_criterion(1.0, 2.0, "not_a_criterion")
    with pytest.raises(ValueError, match="lo <= hi"):
        _check_gate_criterion(1.0, (5.0, 2.0), "in_range")
    with pytest.raises(ValueError, match="finite"):
        _check_gate_criterion(1.0, (float("nan"), 2.0), "in_range")


def test_parse_group_rate_targets_spec_rejects_bool_scalars():
    base_meta = {"groups": {"e": [0]}, "targets_hz": {"e": 5.0}, "weights": {"e": 1.0}}
    for key, val in [
        ("burn_in_ms", True),
        ("window_end_ms", False),
        ("epsilon", True),
    ]:
        meta = dict(base_meta, **{key: val})
        obj = Objective(kind="group_rate_targets").gate("g", 1.0, metadata=meta)
        assert _parse_group_rate_targets_spec(obj) is None

    meta_t = dict(base_meta, targets_hz={"e": True})
    assert _parse_group_rate_targets_spec(
        Objective(kind="group_rate_targets").gate("g", 1.0, metadata=meta_t)
    ) is None

    meta_w = dict(base_meta, weights={"e": False})
    assert _parse_group_rate_targets_spec(
        Objective(kind="group_rate_targets").gate("g", 1.0, metadata=meta_w)
    ) is None


# ---------------------------------------------------------------------------
# M10: validate_model checks all emitter array attributes (no early break)
# ---------------------------------------------------------------------------
def test_validate_model_checks_drive_after_finite_v0():
    base = _small_edge_model()
    emitter = SimpleNamespace(
        n_neurons=8,
        v0=jnp.zeros((8,), dtype=jnp.float32),
        drive=jnp.asarray([0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )
    model = replace(base, params={**base.params, "emitter": emitter})
    warnings = validate_model(model)
    assert any("drive" in w and "non-finite" in w for w in warnings)


def test_validate_model_checks_drive_when_v0_is_none():
    base = _small_edge_model()
    emitter = SimpleNamespace(
        n_neurons=8,
        v0=None,
        drive=jnp.asarray([float("inf")] * 8, dtype=jnp.float32),
    )
    model = replace(base, params={**base.params, "emitter": emitter})
    warnings = validate_model(model)
    assert any("drive" in w and "non-finite" in w for w in warnings)


# ---------------------------------------------------------------------------
# M11: validate_model empty compact weight metadata and uniform_delay_steps=None
# ---------------------------------------------------------------------------
def test_validate_model_flags_empty_compact_weight_metadata():
    base = _small_edge_model()
    el = base.params["edge_list"]
    assert el.n_edges > 0

    el_sfr_empty = replace(
        el,
        weight_storage="sign_from_receptor",
        weight_magnitude=jnp.zeros((0,), dtype=jnp.float32),
    )
    w_sfr = validate_model(replace(base, params={**base.params, "edge_list": el_sfr_empty}))
    assert any("weight_magnitude" in w and "empty" in w for w in w_sfr)

    el_mwt_empty = replace(
        el,
        weight_storage="magnitude_times_presynaptic_sign",
        mechanism_weight_magnitude_table=jnp.zeros((0,), dtype=jnp.float32),
        weight_magnitude=None,
    )
    w_mwt = validate_model(replace(base, params={**base.params, "edge_list": el_mwt_empty}))
    assert any("mechanism_weight_magnitude_table" in w and "empty" in w for w in w_mwt)

    el_wm_fallback_empty = replace(
        el,
        weight_storage="magnitude_times_presynaptic_sign",
        mechanism_weight_magnitude_table=None,
        weight_magnitude=jnp.zeros((0,), dtype=jnp.float32),
    )
    w_fallback = validate_model(
        replace(base, params={**base.params, "edge_list": el_wm_fallback_empty})
    )
    assert any("weight_magnitude" in w and "empty" in w for w in w_fallback)


def test_validate_model_handles_uniform_delay_steps_none():
    base = _small_edge_model()
    el = replace(
        base.params["edge_list"],
        delay_storage="uniform",
        uniform_delay_steps=None,
    )
    warnings = validate_model(replace(base, params={**base.params, "edge_list": el}))
    assert any("uniform_delay_steps" in w for w in warnings)


# ---------------------------------------------------------------------------
# M12: validate_neuronal_tensor fraction and n_neurons guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_frac", [float("nan"), float("inf"), -0.2, True])
def test_validate_neuronal_tensor_flags_invalid_fractions(bad_frac):
    nt = NeuronalTensor(
        areas=(
            Area(
                name="V1",
                layers=(
                    Layer(
                        name="L4",
                        n_neurons=10,
                        neuron_types=(NeuronType(name="E", fraction=bad_frac),),
                    ),
                ),
            ),
        )
    )
    warnings = validate_neuronal_tensor(nt)
    assert any("fraction" in w for w in warnings)


@pytest.mark.parametrize("bad_n", [True, False, 1.5])
def test_validate_neuronal_tensor_flags_non_integral_or_bool_n_neurons(bad_n):
    nt = NeuronalTensor(
        areas=(
            Area(
                name="V1",
                layers=(Layer(name="L4", n_neurons=bad_n),),
            ),
        )
    )
    warnings = validate_neuronal_tensor(nt)
    assert any("n_neurons" in w for w in warnings)


# ---------------------------------------------------------------------------
# Safe LOW fixes in util.py
# ---------------------------------------------------------------------------
def test_canonical_compact_summary_marks_unknown_pop_count_guessed():
    model = _small_edge_model()
    meta = {
        **model.cfg.metadata,
        "enable_hdp": True,
        "hdp_params": {"h_state_dim": 2, "h_state_locality": "population"},
    }
    proxy = SimpleNamespace(
        cfg=replace(model.cfg, metadata=meta),
        params=model.params,
        static=model.static,
        neuron_table=lambda: [],
    )
    summary = canonical_compact_summary(proxy)
    assert summary["H"]["size"] is None
    assert any("population count unknown" in e for e in summary["H_evidence"])


def test_format_canonical_text_bundle_handles_missing_n_static_and_no_dup_blocks():
    summary = {
        "N_static": "?",
        "Theta": {"X": {"per_step": 4}, "H": {"size": 0}, "W": {"n_edges": 10}},
        "output_basis": {
            "STATE": {"V_m": {"shape": [10, 2]}},
        },
    }
    text = format_canonical_text_bundle(summary)
    assert "total Θ size ≈ ?" in text
    assert text.count("  STATE: V_m:[10, 2]") == 1
_SCALAR_GUARD_MATRIX = (
    True,
    False,
    np.bool_(True),
    np.array(True),
    jnp.bool_(True),
    10**400,
    1 + 2j,
    np.array(1 + 2j),
    b"12",
    bytearray(b"12"),
    np.str_("1.0"),
    np.array("1.0"),
    np.bytes_(b"1.0"),
    np.array(b"1.0"),
    np.array(True, dtype=object),
    np.array("1.0", dtype=object),
    np.array([1.0]),
    float("nan"),
    float("inf"),
)


@pytest.mark.parametrize("bad", _SCALAR_GUARD_MATRIX)
def test_objective_loss_and_regularizer_reject_scalar_matrix(bad):
    obj = Objective(name="guard_test")
    with pytest.raises(ValueError, match="weight"):
        obj.loss("l", weight=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target"):
        obj.loss("l", target=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target"):
        obj.regularizer("r", target=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        obj.regularizer("r", weight=bad)  # type: ignore[arg-type]


# --- manifest_readout_handles_guards ---
# Regression tests for manifest, readout, and parameter-handle guards.


def _izh_model(n: int = 8):
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=n, cell_types={"E": 1.0})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="laminar_probe", modes=["spikes", "V_m", "CSD", "LFP"])
    )
    return jtfne.construct(cfg)


def _adex_model():
    cfg = (
        jtfne.Configuration()
        .network(name="adex8", n=8, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 8.0, "reversal_mV": -80.0})
        .connections(
            name="e_e",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=0.5,
            weight=0.5,
            mechanism="ampa",
            delay_ms=2.0,
            sampling="bernoulli",
        )
        .connections(
            name="e_pv",
            source={"cell_type": "E"},
            target={"cell_type": "PV"},
            probability=0.5,
            weight=1.0,
            mechanism="ampa",
            delay_ms=1.0,
            sampling="bernoulli",
        )
        .connectivity(edge_seed=11)
    )
    return jtfne.construct(cfg)


def _adex2comp_model():
    cfg = (
        jtfne.Configuration()
        .network(name="adex2c", n=8, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex2comp", adex_decay="exp")
        .runtime(seed=0)
        .cell_params({"cell_type": "E"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .cell_params({"cell_type": "PV"}, {"alpha_soma": 0.5, "g_c_nS": 10.0})
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
        .connections(
            name="ee",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            mechanism="AMPA",
            weight=0.4,
            probability=1.0,
            delay_ms=1.0,
        )
    )
    return jtfne.construct(cfg)


def _hh_model():
    cfg = (
        jtfne.Configuration()
        .network(name="hh_g", n=3, cell_types={"E": 2.0 / 3.0, "Ig": 1.0 / 3.0})
        .emitter(family="hh")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_all",
            source={"cell_type": "E"},
            target={},
            probability=None,
            weight=4.0,
            mechanism="ampa",
        )
        .connectivity(edge_seed=0)
    )
    return jtfne.construct(cfg)


def _jansen_rit_model():
    cfg = (
        jtfne.configuration()
        .network(name="JR", kind="population", n=1)
        .emitter(family="jansen_rit", jansen_rit_params={"C": 135.0})
    )
    return jtfne.construct(cfg)


def _edge_list_izh_model(n: int = 8):
    model = _izh_model(n)
    emitter = replace(model.params["emitter"], W=jnp.zeros((0, 0), dtype=model.params["emitter"].W.dtype))
    params = dict(model.params)
    params["emitter"] = emitter
    return jtfne.Model(cfg=model.cfg, params=params, static=dict(model.static))


# ---------------------------------------------------------------------------
# _model_manifest.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "builder,public_allowed",
    [
        (_hh_model, True),
        (_jansen_rit_model, False),
        (_adex_model, False),
        (_adex2comp_model, False),
    ],
    ids=["hh", "jansen_rit", "adex", "adex2comp"],
)
def test_manifest_succeeds_when_edge_list_is_none(builder, public_allowed):
    model = builder()
    assert "edge_list" in model.params and model.params["edge_list"] is None
    if public_allowed:
        mf = model.manifest()
    else:
        with pytest.raises(NotImplementedError):
            model.manifest()
        mf = _manifest_impl(model)
    bm = mf["backend_metadata"]
    assert bm["available_edge_list"] is False
    assert bm["used_recurrent_backend"] == "dense"
    assert "edge_count" not in bm
    assert "executed_delay" not in mf


def test_manifest_source_geometry_returns_copy():
    geom = jtfne.laminar_source_geometry(
        [
            jtfne.LaminarPopulation(
                name="E",
                cell_type="excitatory",
                layer="L4",
                depth_min=0.4,
                depth_max=0.6,
                n_units=4,
            ),
            jtfne.LaminarPopulation(
                name="I",
                cell_type="inhibitory",
                layer="L4",
                depth_min=0.4,
                depth_max=0.6,
                n_units=4,
            ),
        ]
    )
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=8)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="laminar_probe", n_contacts=16)
    )
    model = jtfne.construct(cfg, geometry=geom)
    mf = model.manifest()
    mf["source_geometry"]["n_units_total"] = -999
    if "area_labels" in mf["source_geometry"] and isinstance(mf["source_geometry"]["area_labels"], list):
        mf["source_geometry"]["area_labels"].append("mutated")
    assert model.static["geometry"]["n_units_total"] == 8
    if "area_labels" in model.static["geometry"]:
        assert "mutated" not in model.static["geometry"]["area_labels"]


def test_manifest_nonfinite_delay_reported_as_unknown(monkeypatch):
    model = _izh_model()
    edge_list = model.params["edge_list"]
    monkeypatch.setattr(
        "jaxfne.emitters.resolve_edge_delay_steps",
        lambda edges: jnp.full((edge_list.n_edges,), jnp.nan, dtype=jnp.float32),
    )
    mf = model.manifest()
    assert "unknown" in mf["executed_delay"]
    assert "non-finite" in mf["executed_delay"]["unknown"].lower()


# ---------------------------------------------------------------------------
# _model_readout.py
# ---------------------------------------------------------------------------
def test_run_receipt_guards_none_runtime_and_none_seed():
    model = _izh_model()
    sim = jtfne.simulation(duration_ms=5.0, dt_ms=0.5, seed=0)
    sig = model.simulate(sim)
    sig_none_rt = replace(sig, metadata={**sig.metadata, "runtime": None, "seed": 7})
    assert model.run_receipt(sig_none_rt).simulation["seed"] == 7

    sig_none_seed = replace(sig, metadata={**sig.metadata, "runtime": {"seed": None}, "seed": None})
    assert model.run_receipt(sig_none_seed).simulation["seed"] == 0


@pytest.mark.parametrize(
    "metric,expected_status",
    [
        ("csd_abs_mean", "empty_contact_slice"),
        ("lfp_abs_mean", "empty_contact_slice"),
    ],
)
def test_compute_readout_empty_contact_slice_returns_none(metric, expected_status):
    model = _izh_model()
    sim = jtfne.simulation(duration_ms=10.0, dt_ms=0.5, seed=0)
    sig = model.simulate(sim)
    spec = jtfne.readout_spec("empty_c", metric, n_contacts_slice=(2, 2))
    res = model.compute_readout(sig, [spec])[0]
    assert res.value is None
    assert res.status == expected_status


@pytest.mark.parametrize("metric", ["spike_rate_hz", "spike_count", "mean_V_m", "source_abs_mean"])
def test_compute_readout_empty_array_returns_empty_data(metric):
    model = _izh_model()
    empty_sig = Signals(
        time_ms=jnp.zeros((0,), dtype=jnp.float32),
        V_m=jnp.zeros((0, 8), dtype=jnp.float32),
        spikes=jnp.zeros((0, 8), dtype=jnp.float32),
        sources=jnp.zeros((0, 8), dtype=jnp.float32),
        field=None,
        metadata={"dt_ms": 0.5},
    )
    res = model.compute_readout(empty_sig, [jtfne.readout_spec("e", metric)])[0]
    assert res.value is None
    assert res.status == "empty_data"


def test_compute_readout_single_step_uses_metadata_dt_ms():
    model = _izh_model()
    sig = Signals(
        time_ms=jnp.asarray([0.0], dtype=jnp.float32),
        V_m=jnp.zeros((1, 4), dtype=jnp.float32),
        spikes=jnp.ones((1, 4), dtype=jnp.float32),
        sources=None,
        field=None,
        metadata={"dt_ms": 0.5},
    )
    res = model.compute_readout(sig, [jtfne.readout_spec("r", "spike_rate_hz")])[0]
    assert res.status == "computed"
    assert res.value == pytest.approx(2000.0)


@pytest.mark.parametrize(
    "time_ms,meta_dt",
    [
        ([0.0, 0.0], 0.5),
        ([1.0, 0.5], 0.5),
        ([0.0, float("nan")], 0.5),
        ([0.0, float("inf")], 0.5),
        ([0.0], 0.0),
        ([0.0], -1.0),
        ([0.0], float("nan")),
        ([0.0], float("inf")),
    ],
)
def test_compute_readout_rejects_invalid_dt_ms(time_ms, meta_dt):
    model = _izh_model()
    sig = Signals(
        time_ms=jnp.asarray(time_ms, dtype=jnp.float32),
        V_m=jnp.zeros((len(time_ms), 4), dtype=jnp.float32),
        spikes=jnp.zeros((len(time_ms), 4), dtype=jnp.float32),
        sources=None,
        field=None,
        metadata={"dt_ms": meta_dt},
    )
    with pytest.raises(ValueError, match="dt_ms"):
        model.compute_readout(sig, [jtfne.readout_spec("r", "spike_rate_hz")])


# ---------------------------------------------------------------------------
# _param_handles.py
# ---------------------------------------------------------------------------
def test_edge_store_handles_edge_list_none_with_placeholder_w():
    model = _izh_model()
    emitter = replace(model.params["emitter"], W=jnp.zeros((0, 0), dtype=model.params["emitter"].W.dtype))
    params = dict(model.params)
    params["emitter"] = emitter
    params["edge_list"] = None
    m = jtfne.Model(cfg=model.cfg, params=params, static=dict(model.static))
    got = jtfne.get_parameter(m, "edges.weight[all]")
    assert got.shape == (0, 0)
_BAD_SCALAR_VALUES = [
    True,
    np.bool_(True),
    jnp.bool_(True),
    np.array(True),
    np.array([1.0]),
    10**400,
    1 + 2j,
    b"12",
    bytearray(b"12"),
]
_BAD_NON_ARRAY_VALUES = [v for v in _BAD_SCALAR_VALUES if not isinstance(v, np.ndarray) or v.ndim == 0]


@pytest.mark.parametrize("bad", _BAD_SCALAR_VALUES)
def test_set_parameter_rejects_bad_scalar_values_on_scalar_cell(bad):
    model = _izh_model()
    with pytest.raises(ValueError):
        jtfne.set_parameter(model, "cells.izhikevich.source_scale[all]", bad)


@pytest.mark.parametrize("bad", _BAD_NON_ARRAY_VALUES)
def test_set_parameter_rejects_bad_values_on_vector_cell_drive_and_dense_w(bad):
    model = _izh_model()
    for path in ("cells.izhikevich.a[all]", "drive.E.rate", "edges.weight[all]"):
        with pytest.raises(ValueError):
            jtfne.set_parameter(model, path, bad)


@pytest.mark.parametrize("bad", _BAD_NON_ARRAY_VALUES)
def test_set_parameter_rejects_bad_values_on_edge_list_and_adex_edges(bad):
    for builder in (_edge_list_izh_model, _adex_model):
        model = builder()
        with pytest.raises(ValueError):
            jtfne.set_parameter(model, "edges.weight[all]", bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -0.5])
def test_set_edge_parameter_rejects_nonfinite_and_negative_magnitude(bad):
    for builder in (_edge_list_izh_model, _adex_model):
        model = builder()
        with pytest.raises(ValueError):
            jtfne.set_parameter(model, "edges.weight[all]", bad)


def test_set_edge_parameter_rejects_nonfinite_vector_and_negative_adex_vector():
    el_model = _edge_list_izh_model()
    n_el = jtfne.get_parameter(el_model, "edges.weight[all]").shape[0]
    bad_vec = np.ones(n_el, dtype=float)
    bad_vec[0] = np.nan
    with pytest.raises(ValueError):
        jtfne.set_parameter(el_model, "edges.weight[all]", bad_vec)

    adex_model = _adex_model()
    n_adex = jtfne.get_parameter(adex_model, "edges.weight[all]").shape[0]
    neg_vec = np.ones(n_adex, dtype=float)
    neg_vec[0] = -1.0
    with pytest.raises(ValueError):
        jtfne.set_parameter(adex_model, "edges.weight[all]", neg_vec)
    bad_adex_vec = np.ones(n_adex, dtype=float)
    bad_adex_vec[0] = np.inf
    with pytest.raises(ValueError):
        jtfne.set_parameter(adex_model, "edges.weight[all]", bad_adex_vec)


def test_set_parameter_cell_drive_and_dense_w_reject_nonfinite():
    model = _izh_model()
    for path in (
        "cells.izhikevich.source_scale[all]",
        "cells.izhikevich.a[all]",
        "drive.E.rate",
        "edges.weight[all]",
    ):
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError):
                jtfne.set_parameter(model, path, bad)


def test_set_parameter_preserves_jax_grad_tracers():
    model = _izh_model()

    def loss_scalar(s):
        updated = jtfne.set_parameter(model, "cells.izhikevich.source_scale[all]", s)
        return jnp.sum(updated.params["emitter"].source_scale ** 2)

    assert float(jax.grad(loss_scalar)(jnp.asarray(2.0))) == pytest.approx(4.0)

    def loss_vec(a):
        updated = jtfne.set_parameter(model, "cells.izhikevich.a[0:2]", a)
        return jnp.sum(updated.params["emitter"].a[:2] ** 2)

    g = jax.grad(loss_vec)(jnp.asarray([1.0, 2.0]))
    np.testing.assert_allclose(np.asarray(g), [2.0, 4.0])

    def loss_dense(gain):
        updated = jtfne.set_parameter(model, "edges.weight[all]", gain)
        return jnp.sum(updated.params["emitter"].W)

    assert np.isfinite(float(jax.grad(loss_dense)(jnp.asarray(1.5))))


def test_empty_slices_rejected_on_cells_and_edges():
    izh = _izh_model()
    with pytest.raises(ValueError, match="empty"):
        jtfne.get_parameter(izh, "cells.izhikevich.a[2:2]")
    with pytest.raises(ValueError, match="empty"):
        jtfne.set_parameter(izh, "cells.izhikevich.a[0:0]", 0.02)

    adex = _adex_model()
    with pytest.raises(ValueError, match="empty"):
        jtfne.get_parameter(adex, "edges.weight[1:1]")


def test_list_parameters_guards_negative_receptor_index():
    model = _adex_model()
    static = dict(model.static)
    adex = dict(static["adex"])
    rec = np.asarray(adex["receptor"], dtype=np.int64).copy()
    rec[0] = -1
    adex["receptor"] = rec
    adex["receptor_names"] = ("ampa", "gaba")
    static["adex"] = adex
    m = jtfne.Model(cfg=model.cfg, params=dict(model.params), static=static)
    paths = [e["path"] for e in list_parameters(m)]
    assert "edges.weight[receptor=-1]" in paths
    assert "edges.weight[receptor=gaba]" not in paths


@pytest.mark.parametrize(
    "meta_dt",
    [
        True,
        False,
        np.bool_(True),
        jnp.bool_(True),
        np.array(True),
        np.array([0.5]),
        "0.5",
        b"0.5",
        bytearray(b"0.5"),
        1 + 2j,
        10**400,
    ],
)
def test_compute_readout_rejects_bad_metadata_dt_ms_scalar_matrix(meta_dt):
    model = _izh_model()
    sig = Signals(
        time_ms=jnp.asarray([0.0], dtype=jnp.float32),
        V_m=jnp.zeros((1, 4), dtype=jnp.float32),
        spikes=jnp.zeros((1, 4), dtype=jnp.float32),
        sources=None,
        field=None,
        metadata={"dt_ms": meta_dt},
    )
    with pytest.raises(ValueError, match="dt_ms"):
        model.compute_readout(sig, [jtfne.readout_spec("r", "spike_rate_hz")])


@pytest.mark.parametrize(
    "bad",
    [
        [1.0, True],
        (1.0, False),
        [[1.0, True]],
        [1.0, np.bool_(True)],
        [1.0, jnp.bool_(True)],
        [1.0, np.array(True)],
        [1.0, "2.0"],
        [1.0, b"2.0"],
        [1.0, bytearray(b"2.0")],
        [1.0, memoryview(b"12")],
        [1.0, 1 + 2j],
        memoryview(b"12"),
        np.array([np.datetime64("2020-01-01")]),
        np.array([np.timedelta64(1, "ms")]),
    ],
)
def test_set_parameter_rejects_bad_sequences_memoryview_and_temporal_dtypes(bad):
    model = _izh_model()
    with pytest.raises(ValueError):
        jtfne.set_parameter(model, "cells.izhikevich.a[0:2]", bad)
    el_model = _edge_list_izh_model()
    with pytest.raises(ValueError):
        jtfne.set_parameter(el_model, "edges.weight[0:2]", bad)
