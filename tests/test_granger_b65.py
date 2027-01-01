"""Regression tests for spectral Granger causality input and fit checks."""

from __future__ import annotations

import numpy as np
import pytest

from jaxfne.analysis import directionality_index, granger_spectral
import jaxfne.analysis.granger as granger_mod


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
