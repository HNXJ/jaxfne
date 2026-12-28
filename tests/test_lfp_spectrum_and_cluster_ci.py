"""LFP dispersion under Kirchhoff closure, and cluster and profile confidence intervals."""

from __future__ import annotations

from scipy.stats import chi2
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.cluster_profile_ci import (
    cluster_block_indices,
    cluster_bootstrap_ci,
    hessian_conditioning,
    profile_likelihood_ci,
)
from jaxfne.analysis.field_spectral import decompose_population_pair_cross_spectra
from jaxfne.fields.ephaptic import kirchhoff_planar_source_matrix
from jaxfne.fields.kernel_lfp import (
    cable_cell,
    line_source_matrix,
    passive_membrane_currents,
    synapse_weights_in_depth_range,
)


# Machine-precision closure tests for proxy vs. Kirchhoff-closed LFP and dispersion decomposition.

PASSIVE = {"cm_uF_cm2": 1.0, "rm_ohm_cm2": 20000.0, "ra_ohm_cm": 150.0}


def _pyramidal_cable():
    return cable_cell([
        {"z0": 900.0, "z1": 880.0, "diam": 20.0, "n": 1, "parent": -1},
        {"z0": 900.0, "z1": 1000.0, "diam": 4.0, "n": 4, "parent": 0},
        {"z0": 880.0, "z1": 300.0, "diam": 3.0, "n": 12, "parent": 0},
        {"z0": 300.0, "z1": 50.0, "diam": 1.5, "n": 5, "parent": 2},
    ])


def test_kirchhoff_cable_conservation_and_dipolar_far_field_vs_unclosed_proxy():
    cell = _pyramidal_cable()
    syn_w = synapse_weights_in_depth_range(cell, 50.0, 300.0)
    _, i_m = passive_membrane_currents(cell, syn_w, tau_syn_ms=2.0, dt_ms=0.1, n_steps=200, **PASSIVE)

    scale = float(np.max(np.abs(i_m)))
    assert scale > 1e-4
    # Exact Kirchhoff conservation over the multicompartment cable
    rel_sum_err = float(np.max(np.abs(i_m.sum(axis=1)))) / (scale * cell.n_comp)
    assert rel_sum_err < 1e-13

    # Far-field scaling along probe axis: compare distance r1 vs r2 = 2 * r1
    z_mid = float(np.mean(cell.mid))
    r1, r2 = 20000.0, 40000.0
    contacts = np.array([z_mid + r1, z_mid + r2])
    G = line_source_matrix(
        cell,
        contacts,
        radii_um=np.array([50.0]),
        sigma_S_m=0.3,
        min_distance_um=1.0,
    )

    # Conservation-closed cable: peak dipole potential decays as 1 / r^2 (ratio ~ 4.0)
    phi_closed = G @ i_m.T
    peak_idx = int(np.argmax(np.max(np.abs(phi_closed), axis=0)))
    closed_ratio = abs(phi_closed[0, peak_idx]) / abs(phi_closed[1, peak_idx])
    assert 3.9 < closed_ratio < 4.1

    # Unclosed single-compartment monopole proxy: decays as 1 / r (ratio ~ 2.0)
    q_proxy = np.zeros_like(i_m)
    q_proxy[:, 0] = syn_w.sum()
    assert np.all(q_proxy.sum(axis=1) > 0.0)
    phi_proxy = G @ q_proxy.T
    proxy_ratio = abs(phi_proxy[0, peak_idx]) / abs(phi_proxy[1, peak_idx])
    assert 1.98 < proxy_ratio < 2.02


def test_kirchhoff_planar_source_matrix_enforces_conservation():
    w_ok = np.array([[0.5, -0.5, 0.0], [1.0, -0.4, -0.6]], dtype=np.float64)
    checked = kirchhoff_planar_source_matrix(w_ok, tol=1e-12)
    row_err = np.max(np.abs(np.asarray(checked).sum(axis=1)))
    assert row_err < 1e-14

    w_unclosed = np.array([[1.0, -0.5, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        kirchhoff_planar_source_matrix(w_unclosed, tol=1e-12)


def test_dispersion_decomposition_pair_closure_with_line_source_transfer():
    with jax.enable_x64():
        cell = _pyramidal_cable()
        contacts = np.array([200.0, 500.0, 850.0])
        radii_sets = [
            np.array([20.0, 60.0, 120.0, 200.0]),
            np.array([35.0, 85.0, 160.0, 240.0]),
        ]
        # Build (Q=2, M=4, C=3, F=3) transfer tensor from physical line-source kernels
        K_np = np.zeros((2, 4, len(contacts), 3), dtype=np.complex128)
        for q, radii in enumerate(radii_sets):
            for m, rad in enumerate(radii):
                G = line_source_matrix(
                    cell,
                    contacts,
                    radii_um=np.array([rad]),
                    sigma_S_m=0.3,
                    min_distance_um=1.0,
                )
                # Combine first two compartments with opposite polarity across frequencies
                for f, phase in enumerate([0.0, 0.4, -0.7]):
                    K_np[q, m, :, f] = (G[:, 0] - G[:, -1]) * np.exp(1j * phase * (1.0 + 0.1 * m))

        rng = np.random.default_rng(123)
        I_np = rng.standard_normal((16, 2, 4, 3)) + 1j * rng.standard_normal((16, 2, 4, 3))

        out = decompose_population_pair_cross_spectra(jnp.asarray(K_np), jnp.asarray(I_np))
        assert float(out["max_pair_rel_closure_err"]) < 1e-13
        assert float(out["max_coh_disp_rel_closure_err"]) < 1e-13

        P_pair = np.asarray(out["P_pair"])
        P_coh = np.asarray(out["P_coh"])
        P_disp = np.asarray(out["P_disp"])
        np.testing.assert_allclose(P_pair, P_coh + P_disp, rtol=1e-13, atol=1e-14 * np.max(np.abs(P_pair)))


def test_incoherent_source_dispersion_identity_and_uniform_null():
    with jax.enable_x64():
        # M=4 orthogonal (exactly uncorrelated) unit-power cell currents over K=4 tapers
        M, C, F = 4, 3, 2
        S_pow = 2.5
        # Rows of orthonormal DFT matrix give exact E[I_m I_n*] = delta_{mn} * S_pow
        idx = np.arange(M)
        I_orth = np.sqrt(S_pow * M) * np.exp(-2j * np.pi * np.outer(idx, idx) / M) / np.sqrt(M)
        # Shape (K=M, Q=1, M, F)
        I_spec = np.broadcast_to(I_orth[:, None, :, None], (M, 1, M, F)).copy()

        # Null control: spatially uniform K_m == K_bar => P_disp == 0 to machine precision
        K_base = np.array([1.2 + 0.3j, -0.7 + 0.5j, 0.4 - 0.9j], dtype=np.complex128)
        K_uniform = np.broadcast_to(K_base[None, None, :, None], (1, M, C, F)).copy()
        out_null = decompose_population_pair_cross_spectra(jnp.asarray(K_uniform), jnp.asarray(I_spec))
        assert float(np.max(np.abs(np.asarray(out_null["P_disp"])))) < 1e-13
        np.testing.assert_allclose(
            np.asarray(out_null["P_total"]),
            np.asarray(out_null["P_coh"][:, :, 0, 0]),
            rtol=1e-13,
            atol=1e-13,
        )

        # Heterogeneous transfer: P_inc == P_coh + P_disp with analytical closed forms
        offsets = np.array([-0.8 + 0.1j, -0.2 - 0.3j, 0.4 + 0.5j, 0.6 - 0.3j], dtype=np.complex128)
        K_het = (K_base[None, None, :, None] + offsets[None, :, None, None]).astype(np.complex128)
        K_het = np.broadcast_to(K_het, (1, M, C, F)).copy()
        out_het = decompose_population_pair_cross_spectra(jnp.asarray(K_het), jnp.asarray(I_spec))

        K_bar = np.mean(K_het[0], axis=0)  # (C, F)
        P_inc_expected = S_pow * np.sum(np.abs(K_het[0]) ** 2, axis=0)
        P_coh_expected = M * S_pow * (np.abs(K_bar) ** 2)
        P_disp_expected = S_pow * np.sum(np.abs(K_het[0] - K_bar[None, :, :]) ** 2, axis=0)

        np.testing.assert_allclose(np.asarray(out_het["P_total"]), P_inc_expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(out_het["P_coh"][:, :, 0, 0]), P_coh_expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(out_het["P_disp"][:, :, 0, 0]), P_disp_expected, rtol=1e-13, atol=1e-13)
        assert np.all(P_disp_expected > 0.0)
        np.testing.assert_allclose(
            P_inc_expected,
            P_coh_expected + P_disp_expected,
            rtol=1e-13,
            atol=1e-13,
        )


# Tests for cluster/block-bootstrap CIs, Hessian conditioning, and profile-likelihood CIs.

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
