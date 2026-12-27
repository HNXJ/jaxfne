"""Tests for cluster/block-bootstrap CIs, Hessian conditioning, and profile-likelihood CIs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chi2

from jaxfne.analysis.cluster_profile_ci import (
    cluster_block_indices,
    cluster_bootstrap_ci,
    hessian_conditioning,
    profile_likelihood_ci,
)


def _simulate_ar1(rng: np.random.Generator, n: int, phi: float, mu: float, sigma: float = 1.0) -> np.ndarray:
    eps = rng.normal(0.0, sigma, size=n)
    x = np.empty(n, dtype=float)
    x[0] = eps[0] / np.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return mu + x


def test_ar1_block_bootstrap_restores_coverage_over_anti_conservative_iid():
    rng = np.random.default_rng(2026)
    mu_true = 2.0
    phi = 0.85
    n_obs = 400
    n_trials = 80

    hits_iid = 0
    hits_block = 0
    vifs = []
    for trial in range(n_trials):
        series = _simulate_ar1(rng, n_obs, phi=phi, mu=mu_true, sigma=1.0)
        rep = cluster_bootstrap_ci(
            lambda x: float(np.mean(x)),
            series,
            block_size=20,
            n_boot=150,
            alpha=0.05,
            seed=100 + trial,
            compare_iid=True,
        )
        assert rep.ci_iid_low is not None and rep.ci_iid_high is not None
        assert rep.variance_inflation_factor is not None
        if rep.ci_iid_low <= mu_true <= rep.ci_iid_high:
            hits_iid += 1
        if rep.ci_cluster_low <= mu_true <= rep.ci_cluster_high:
            hits_block += 1
        vifs.append(rep.variance_inflation_factor)

    cov_iid = hits_iid / n_trials
    cov_block = hits_block / n_trials
    assert cov_iid < 0.55, f"expected anti-conservative i.i.d. coverage, got {cov_iid:.3f}"
    assert cov_block >= 0.80, f"expected near-nominal block coverage, got {cov_block:.3f}"
    assert cov_block - cov_iid >= 0.30
    assert float(np.median(vifs)) > 4.0


def test_iid_null_control_has_unit_variance_inflation():
    rng = np.random.default_rng(77)
    mu_true = -1.0
    n_trials = 60
    hits_iid = 0
    hits_block = 0
    vifs = []
    for trial in range(n_trials):
        data = rng.normal(mu_true, 1.0, size=300)
        rep = cluster_bootstrap_ci(
            lambda x: float(np.mean(x)),
            data,
            block_size=20,
            n_boot=150,
            alpha=0.05,
            seed=500 + trial,
            compare_iid=True,
        )
        if rep.ci_iid_low <= mu_true <= rep.ci_iid_high:
            hits_iid += 1
        if rep.ci_cluster_low <= mu_true <= rep.ci_cluster_high:
            hits_block += 1
        vifs.append(rep.variance_inflation_factor)

    assert 0.5 <= float(np.median(vifs)) <= 1.8
    assert hits_iid / n_trials >= 0.85
    assert hits_block / n_trials >= 0.85


def test_explicit_session_cluster_ids():
    rng = np.random.default_rng(9)
    n_sessions, n_bins = 12, 25
    session_means = rng.normal(0.0, 2.0, size=n_sessions)
    session_ids = np.repeat(np.arange(n_sessions), n_bins)
    values = np.repeat(session_means, n_bins) + rng.normal(0.0, 0.5, size=n_sessions * n_bins)

    rep = cluster_bootstrap_ci(
        lambda x: float(np.mean(x)),
        values,
        cluster_ids=session_ids,
        n_boot=400,
        seed=42,
        compare_iid=True,
    )
    assert rep.n_clusters == n_sessions
    assert rep.se_iid is not None
    assert rep.se_cluster > 2.0 * rep.se_iid
    # True between-session SE of the grand mean is std(session_means) / sqrt(n_sessions)
    se_true = float(np.std(session_means, ddof=1) / np.sqrt(n_sessions))
    assert 0.6 * se_true <= rep.se_cluster <= 1.5 * se_true


def test_hessian_conditioning_and_profile_ci_quadratic():
    with jax.enable_x64():
        theta_star = np.array([1.5, -0.5])

        def loss(th):
            d = th - jnp.asarray(theta_star)
            return 0.5 * jnp.sum(d * d)

        hrep = hessian_conditioning(loss, theta_star)
        assert hrep.is_positive_definite is True
        assert hrep.effective_rank == 2
        np.testing.assert_allclose(hrep.eigenvalues, [1.0, 1.0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(hrep.condition_number, 1.0, rtol=1e-12)
        assert hrep.ill_conditioned_directions.shape == (2, 0)

        grid = np.linspace(theta_star[0] - 4.0, theta_star[0] + 4.0, 161)
        half_width = float(np.sqrt(chi2.ppf(0.95, df=1)))
        prof = profile_likelihood_ci(loss, theta_star, 0, grid, alpha=0.05, dof=1)
        assert prof.bounded_low and prof.bounded_high
        np.testing.assert_allclose(prof.ci_low, theta_star[0] - half_width, atol=1e-3)
        np.testing.assert_allclose(prof.ci_high, theta_star[0] + half_width, atol=1e-3)

        # scale_factor widens half-width by exact sqrt(scale_factor)
        sf = 2.25
        prof_s = profile_likelihood_ci(loss, theta_star, 0, grid, alpha=0.05, dof=1, scale_factor=sf)
        assert prof_s.bounded_low and prof_s.bounded_high
        np.testing.assert_allclose(prof_s.ci_low, theta_star[0] - np.sqrt(sf) * half_width, atol=1e-3)
        np.testing.assert_allclose(prof_s.ci_high, theta_star[0] + np.sqrt(sf) * half_width, atol=1e-3)


def test_hessian_and_profile_ci_detect_degenerate_ridge():
    with jax.enable_x64():
        def ridge_loss(th):
            return 0.5 * (th[0] + th[1] - 3.0) ** 2

        theta_hat = np.array([1.0, 2.0])
        hrep = hessian_conditioning(ridge_loss, theta_hat)
        assert hrep.is_positive_definite is False
        assert hrep.effective_rank == 1
        assert np.isinf(hrep.condition_number)
        assert hrep.ill_conditioned_directions.shape == (2, 1)
        null_vec = hrep.ill_conditioned_directions[:, 0]
        expected = np.array([1.0, -1.0]) / np.sqrt(2.0)
        assert abs(float(np.dot(null_vec, expected))) == pytest.approx(1.0, abs=1e-12)

        prof = profile_likelihood_ci(
            ridge_loss,
            theta_hat,
            0,
            np.linspace(-2.0, 4.0, 25),
            optimize_nuisance=True,
        )
        assert prof.bounded_low is False
        assert prof.bounded_high is False
        assert np.max(np.abs(prof.profile_loss)) < 1e-10


def test_determinism_and_input_validation():
    data = np.linspace(0.0, 10.0, 40)
    r1 = cluster_bootstrap_ci(lambda x: float(np.mean(x)), data, block_size=5, n_boot=50, seed=123)
    r2 = cluster_bootstrap_ci(lambda x: float(np.mean(x)), data, block_size=5, n_boot=50, seed=123)
    assert r1 == r2

    with pytest.raises(ValueError):
        cluster_block_indices(10, block_size=2, cluster_ids=np.zeros(10))
    with pytest.raises(ValueError):
        cluster_block_indices(10)
    with pytest.raises(ValueError):
        cluster_block_indices(10, block_size=0)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda x: float(np.mean(x)), data, block_size=5, alpha=1.2)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci(lambda x: float(np.mean(x)), data, block_size=40)
    with pytest.raises(ValueError):
        profile_likelihood_ci(lambda th: jnp.sum(th**2), [0.0, 0.0], 5, [0.0, 1.0])
    with pytest.raises(ValueError):
        profile_likelihood_ci(lambda th: jnp.sum(th**2), [0.0, 0.0], 0, [0.0, 1.0], scale_factor=0.0)
