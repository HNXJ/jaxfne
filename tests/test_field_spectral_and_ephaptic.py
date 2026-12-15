"""Tests for generalized signed extracellular power, cross-spectral, and planar ephaptic primitives."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.field_spectral import (
    classify_pair_cancellation,
    decompose_extracellular_power_4comp,
    decompose_population_pair_cross_spectra,
    endogenous_cross_covariance_metrics,
    spectral_field_observation,
)
from jaxfne.fields.ephaptic import (
    disc_on_axis_potential_v,
    disc_potential_matrix,
    ephaptic_operator_diagnostics,
    kirchhoff_planar_source_matrix,
    planar_ephaptic_coupling_matrix,
    planar_ephaptic_field_operator,
    slab_mean_axial_field_mv_per_mm,
)


def test_4comp_power_closure_regimes_and_ad():
    with jax.enable_x64():
        rng = np.random.default_rng(7)
        # Arbitrary shape: K=12 tapers, P=4 pops, M=6 cells, C=5 channels, F=7 freqs, R=3 comps
        phi = jnp.asarray(
            rng.standard_normal((12, 4, 6, 5, 7, 3)) + 1j * rng.standard_normal((12, 4, 6, 5, 7, 3)),
            dtype=jnp.complex128,
        )
        out = decompose_extracellular_power_4comp(phi)
        assert float(out["max_rel_closure_err"]) < 1e-13
        assert out["P_total"].shape == (5, 7)
        assert out["P_within_pop_rxr"].shape == (5, 7, 3, 3)
        assert out["P_cross_pop_rxr"].shape == (5, 7, 3, 3)

        # Antiphase cross-population cancellation: pop 1 == -pop 0
        base = rng.standard_normal((8, 1, 4, 2, 3, 2)) + 1j * rng.standard_normal((8, 1, 4, 2, 3, 2))
        anti = jnp.asarray(np.concatenate([base, -base], axis=1), dtype=jnp.complex128)
        out_anti = decompose_extracellular_power_4comp(anti)
        np.testing.assert_allclose(np.asarray(out_anti["P_total"]), 0.0, atol=1e-26)
        assert float(jnp.min(out_anti["P_cross_pop_coherence"])) < -1.0

        # End-to-end AD wrt real scaling factor
        def scalar_loss(scale):
            res = decompose_extracellular_power_4comp(scale * phi)
            return jnp.sum(res["P_cross_pop_coherence"] ** 2 + res["P_within_cell_same_comp"])

        g_ad = float(jax.grad(scalar_loss)(1.3))
        eps = 1e-6
        g_fd = float((scalar_loss(1.3 + eps) - scalar_loss(1.3 - eps)) / (2.0 * eps))
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)


def test_population_pair_cross_spectra_and_cancellation():
    with jax.enable_x64():
        rng = np.random.default_rng(11)
        Q, M, C, F, K = 5, 4, 3, 6, 10
        K_tr = jnp.asarray(
            rng.standard_normal((Q, M, C, F)) + 1j * rng.standard_normal((Q, M, C, F)),
            dtype=jnp.complex128,
        )
        I_sp = jnp.asarray(
            rng.standard_normal((K, Q, M, F)) + 1j * rng.standard_normal((K, Q, M, F)),
            dtype=jnp.complex128,
        )
        pol = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=jnp.float64)
        out = decompose_population_pair_cross_spectra(K_tr, I_sp, polarity=pol)
        assert float(out["max_pair_rel_closure_err"]) < 1e-13
        assert float(out["max_coh_disp_rel_closure_err"]) < 1e-13
        np.testing.assert_allclose(
            np.asarray(out["T_real"] + out["T_quad"]),
            np.asarray(out["P_coh"]),
            rtol=1e-13,
            atol=1e-13,
        )

        # Identical cell transfer K_q,m = K_bar_q => zero morphological dispersion
        K_uniform = jnp.broadcast_to(jnp.mean(K_tr, axis=1, keepdims=True), K_tr.shape)
        out_u = decompose_population_pair_cross_spectra(K_uniform, I_sp)
        np.testing.assert_allclose(np.asarray(out_u["P_disp"]), 0.0, atol=1e-12)

        assert classify_pair_cancellation(1.0, 1.0, 0.0, 1.0, 1.0) == "positive"
        assert (
            classify_pair_cancellation(-2.0, -2.0, 0.1, 0.9, -0.8)
            == "same_projection_antiphase_current"
        )
        assert (
            classify_pair_cancellation(-2.0, -2.0, 0.1, -0.9, 0.8)
            == "opposite_projection_inphase_current"
        )
        assert (
            classify_pair_cancellation(-2.0, 0.1, -2.1, 0.5, 0.5)
            == "quadrature_phase_interaction"
        )


def test_endogenous_cross_covariance_vs_msc_controls():
    with jax.enable_x64():
        rng = np.random.default_rng(23)
        # Uncorrelated Gaussian spectra: rho_endog ~ 0 while finite-sample MSC ~ 1/K
        K, M, F = 18, 25, 4
        I_null = jnp.asarray(
            rng.standard_normal((K, M, F)) + 1j * rng.standard_normal((K, M, F)),
            dtype=jnp.complex128,
        )
        res_null = endogenous_cross_covariance_metrics(I_null)
        assert float(res_null["max_rel_closure_err"]) < 1e-13
        assert abs(float(jnp.mean(res_null["rho_endog"]))) < 0.03
        assert float(jnp.mean(res_null["msc"])) > float(abs(jnp.mean(res_null["rho_endog"])))

        # Shared signal + weak independent noise => rho_endog > 0.85
        shared = rng.standard_normal((K, 1, F)) + 1j * rng.standard_normal((K, 1, F))
        noise = 0.2 * (rng.standard_normal((K, M, F)) + 1j * rng.standard_normal((K, M, F)))
        res_coh = endogenous_cross_covariance_metrics(jnp.asarray(shared + noise, dtype=jnp.complex128))
        assert float(jnp.mean(res_coh["rho_endog"])) > 0.85
        assert float(jnp.mean(res_coh["cross_power_frac"])) > 0.9


def test_disc_potential_limits_eph1_parity_and_ad():
    with jax.enable_x64():
        sigma = 0.3
        radius = 100.0
        curr = 50.0  # pA

        # Near-field limit at delta = 0: I / (2 * pi * R * sigma)
        phi_0 = float(disc_on_axis_potential_v(0.0, radius, curr, sigma))
        expected_0 = (curr * 1e-12) / (2.0 * math.pi * (radius * 1e-6) * sigma)
        np.testing.assert_allclose(phi_0, expected_0, rtol=1e-14)

        # Far-field point-source limit: I / (4 * pi * sigma * |delta|)
        delta_far = 1e5  # 10 cm >> 100 um
        phi_far = float(disc_on_axis_potential_v(delta_far, radius, curr, sigma))
        expected_far = (curr * 1e-12) / (4.0 * math.pi * sigma * (delta_far * 1e-6))
        np.testing.assert_allclose(phi_far, expected_far, rtol=1e-5)

        # Odd symmetry of slab mean axial field
        e_pos = float(slab_mean_axial_field_mv_per_mm(0.0, radius, 50.0, 150.0, curr, sigma))
        e_neg = float(slab_mean_axial_field_mv_per_mm(0.0, radius, -150.0, -50.0, curr, sigma))
        np.testing.assert_allclose(e_pos, -e_neg, rtol=1e-14)

        # EPH-1 3-module analytical parity
        t_um = 1750.0
        n_areal = 200_000.0
        n_cells = {"S": 336, "M": 540, "D": 324}
        frac = {"S": 0.28, "M": 0.45, "D": 0.27}
        depth_rel = {"S": -0.4, "M": 0.0, "D": 0.3}
        slabs_rel = {"S": (-0.6, -0.175), "M": (-0.175, 0.175), "D": (0.175, 0.4)}
        radii = {
            m: math.sqrt((n_cells[m] / (n_areal * frac[m])) / math.pi) * 1e3 for m in ("S", "M", "D")
        }
        src_z = jnp.array([-depth_rel[m] * t_um for m in ("S", "M", "D")], dtype=jnp.float64)
        src_r = jnp.array([radii[m] for m in ("S", "M", "D")], dtype=jnp.float64)
        obs_slabs = jnp.array(
            [[-slabs_rel[m][1] * t_um, -slabs_rel[m][0] * t_um] for m in ("S", "M", "D")],
            dtype=jnp.float64,
        )
        e_op = planar_ephaptic_field_operator(src_z, src_r, obs_slabs, sigma_s_per_m=sigma)
        assert e_op.shape == (3, 3)
        # Self-field of a disc centered inside its own symmetric slab is odd -> 0 for M
        np.testing.assert_allclose(float(e_op[1, 1]), 0.0, atol=1e-15)

        # Reference loop formula parity
        for k in range(3):
            for m in range(3):
                r_m = float(src_r[m]) * 1e-6
                a_m, b_m = float(obs_slabs[k, 0]) * 1e-6, float(obs_slabs[k, 1]) * 1e-6
                z_m = float(src_z[m]) * 1e-6
                s = 1e-12 / (math.pi * r_m * r_m)
                phi_a = s / (2.0 * sigma) * (math.sqrt(r_m * r_m + (a_m - z_m) ** 2) - abs(a_m - z_m))
                phi_b = s / (2.0 * sigma) * (math.sqrt(r_m * r_m + (b_m - z_m) ** 2) - abs(b_m - z_m))
                ref = -(phi_a - phi_b) / (b_m - a_m)
                np.testing.assert_allclose(float(e_op[k, m]), ref, rtol=1e-14, atol=1e-16)

        # Coupling matrix with local_mask
        obs_idx = jnp.array([0, 1, 2], dtype=jnp.int32)
        gL = jnp.array([10.0, 12.0, 15.0], dtype=jnp.float64)
        k_mm = jnp.array([0.12, 0.0, 0.12], dtype=jnp.float64)
        C = planar_ephaptic_coupling_matrix(e_op, obs_idx, gL, k_mm, alpha=2.0)
        assert C.shape == (3, 3)
        np.testing.assert_allclose(np.asarray(C[1]), 0.0)

        # AD parity (including delta=0.0 finite subgradient)
        g_zero = float(jax.grad(lambda d: disc_on_axis_potential_v(d, radius, curr, sigma))(0.0))
        assert math.isfinite(g_zero) and g_zero == 0.0

        def field_fn(z):
            return slab_mean_axial_field_mv_per_mm(z, radius, 50.0, 150.0, curr, sigma)

        g_ad = float(jax.grad(field_fn)(10.0))
        eps = 1e-5
        g_fd = float((field_fn(10.0 + eps) - field_fn(10.0 - eps)) / (2.0 * eps))
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-7, atol=1e-10)


def test_ephaptic_validation_and_jit_fail_closed():
    # Kirchhoff conservation refusal
    w_ok = np.array([[1.0, -0.7, -0.3], [0.88, -0.88, 0.0]])
    assert kirchhoff_planar_source_matrix(w_ok).shape == (2, 3)
    with pytest.raises(ValueError, match="Kirchhoff conservation violated"):
        kirchhoff_planar_source_matrix(np.array([[1.0, -0.5, -0.3]]))

    # Eager invalid domain refusal
    with pytest.raises(ValueError, match="radius_um"):
        disc_on_axis_potential_v(10.0, -5.0)
    with pytest.raises(ValueError, match="sigma_s_per_m"):
        disc_on_axis_potential_v(10.0, 50.0, sigma_s_per_m=0.0)
    with pytest.raises(ValueError, match="slab_hi_um"):
        slab_mean_axial_field_mv_per_mm(0.0, 50.0, 100.0, 50.0)

    # Traced fail-closed NaN under jax.jit
    jit_phi = jax.jit(disc_on_axis_potential_v)
    assert math.isnan(float(jit_phi(10.0, -5.0)))
    assert math.isnan(float(jit_phi(10.0, 50.0, 1.0, 0.0)))


def test_ephaptic_four_property_separation_and_closed_loop_stability():
    with jax.enable_x64():
        # 1. Symmetric equal-radius discs => potential reciprocity holds (<1e-14)
        z_sym = jnp.array([-500.0, 0.0, 500.0], dtype=jnp.float64)
        r_eq = jnp.array([100.0, 100.0, 100.0], dtype=jnp.float64)
        G_sym = disc_potential_matrix(z_sym, r_eq, z_sym, sigma_s_per_m=0.3)
        slabs_sym = jnp.array([[-600.0, -400.0], [-100.0, 100.0], [400.0, 600.0]], dtype=jnp.float64)
        e_sym = planar_ephaptic_field_operator(z_sym, r_eq, slabs_sym, sigma_s_per_m=0.3)
        B_consv = kirchhoff_planar_source_matrix(
            np.array([[1.0, -0.7, -0.3], [0.88, -0.88, 0.0], [1.0, -0.5, -0.5]], dtype=np.float64)
        )
        C_stable = planar_ephaptic_coupling_matrix(
            e_sym,
            jnp.array([0, 1, 2], dtype=jnp.int32),
            jnp.array([10.0, 10.0, 10.0], dtype=jnp.float64),
            k_eph_mm=0.12,
            alpha=1.0,
        )
        diag_sym = ephaptic_operator_diagnostics(
            e_sym, C_stable, potential_matrix=G_sym, source_matrix=B_consv
        )
        assert diag_sym["kirchhoff_max_row_sum"] < 1e-15
        assert diag_sym["potential_reciprocity_rel_err"] < 1e-14
        assert diag_sym["static_operator_contraction_margin"] > 0.5
        assert diag_sym["stability_scope"] == "static_linear_operator_only"
        assert diag_sym["guarantees_nonlinear_spiking_stability"] is False

        # 2. Unequal-radius EPH-1 discs => Kirchhoff conserved (0.0) yet G_sigma non-reciprocal
        r_uneq = jnp.array([50.0, 120.0, 42.3], dtype=jnp.float64)
        G_uneq = disc_potential_matrix(z_sym, r_uneq, z_sym, sigma_s_per_m=0.3)
        e_uneq = planar_ephaptic_field_operator(z_sym, r_uneq, slabs_sym, sigma_s_per_m=0.3)
        C_uneq = planar_ephaptic_coupling_matrix(
            e_uneq,
            jnp.array([0, 1, 2], dtype=jnp.int32),
            jnp.array([10.0, 10.0, 10.0], dtype=jnp.float64),
            k_eph_mm=0.12,
            alpha=1.0,
        )
        diag_uneq = ephaptic_operator_diagnostics(
            e_uneq, C_uneq, potential_matrix=G_uneq, source_matrix=B_consv
        )
        assert diag_uneq["kirchhoff_max_row_sum"] < 1e-15
        assert diag_uneq["potential_reciprocity_rel_err"] > 1e-4

        # 3. Closed-loop stability: rho < 1 converges to (I - M)^{-1} u; rho > 1 diverges
        M_ok = np.asarray(C_stable) @ np.asarray(B_consv)
        u = np.array([1.0, -0.5, 0.25], dtype=np.float64)
        x = np.zeros(3, dtype=np.float64)
        for _ in range(40):
            x = M_ok @ x + u
        x_exact = np.linalg.solve(np.eye(3) - M_ok, u)
        np.testing.assert_allclose(x, x_exact, rtol=1e-12, atol=1e-12)

        alpha_unstable = float(2.5 / max(diag_sym["static_operator_spectral_radius"], 1e-12))
        C_unstable = planar_ephaptic_coupling_matrix(
            e_sym,
            jnp.array([0, 1, 2], dtype=jnp.int32),
            jnp.array([10.0, 10.0, 10.0], dtype=jnp.float64),
            k_eph_mm=0.12,
            alpha=alpha_unstable,
        )
        diag_unstable = ephaptic_operator_diagnostics(
            e_sym, C_unstable, potential_matrix=G_sym, source_matrix=B_consv
        )
        assert diag_unstable["static_operator_contraction_margin"] < -1.0
        M_bad = np.asarray(C_unstable) @ np.asarray(B_consv)
        x_bad = np.zeros(3, dtype=np.float64)
        for _ in range(25):
            x_bad = M_bad @ x_bad + u
        assert np.linalg.norm(x_bad) > 1e6


def test_spectral_field_observation_equivalence_and_ad():
    with jax.enable_x64():
        rng = np.random.default_rng(31)
        C_obs, M_src, Q_pops, M_cells, F_freqs, K_tap = 4, 3, 2, 5, 6, 12
        G_sigma = jnp.asarray(
            rng.standard_normal((C_obs, M_src)) + 1j * rng.standard_normal((C_obs, M_src)),
            dtype=jnp.complex128,
        )
        B_mat = jnp.asarray(
            rng.standard_normal((M_src, Q_pops)) + 1j * rng.standard_normal((M_src, Q_pops)),
            dtype=jnp.complex128,
        )
        I_sp = jnp.asarray(
            rng.standard_normal((K_tap, Q_pops, M_cells, F_freqs))
            + 1j * rng.standard_normal((K_tap, Q_pops, M_cells, F_freqs)),
            dtype=jnp.complex128,
        )

        # Population-sum spectra S_I(f) = (1/K) sum_k I_sum I_sum^H
        I_sum = jnp.sum(I_sp, axis=2)  # (K, Q, F)
        S_I = jnp.einsum("kqf,kpf->fqp", I_sum, jnp.conj(I_sum)) / float(K_tap)

        spec_out = spectral_field_observation(G_sigma, B_mat, S_I)
        assert float(spec_out["hermitian_rel_err"]) < 1e-14

        # Equivalent transfer K_transfer = G_sigma @ B broadcast identically across cells
        A = G_sigma @ B_mat  # (C_obs, Q_pops)
        K_tr = jnp.broadcast_to(A.T[:, None, :, None], (Q_pops, M_cells, C_obs, F_freqs))
        pair_out = decompose_population_pair_cross_spectra(K_tr, I_sp)
        np.testing.assert_allclose(
            np.asarray(spec_out["P_phi"]), np.asarray(pair_out["P_total"]), rtol=1e-13, atol=1e-13
        )

        # AD parity wrt real scaling of B_mat
        def loss_fn(scale):
            res = spectral_field_observation(G_sigma, scale * B_mat, S_I)
            return jnp.sum(res["P_phi"])

        g_ad = float(jax.grad(loss_fn)(1.4))
        eps = 1e-6
        g_fd = float((loss_fn(1.4 + eps) - loss_fn(1.4 - eps)) / (2.0 * eps))
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-7, atol=1e-9)


def test_lansa_consumer_correspondence():
    with jax.enable_x64():
        # 1. EPH-1 macrocolumn disc-radius scaling (N=1200 -> 4800 -> 50000)
        t_um = 1750.0
        n_areal = 200_000.0
        f_d = 0.27
        planes_um = np.array([0.0, -20.625, -20.5, 108.75], dtype=np.float64)
        z_d_soma = -0.3 * t_um
        slab_d = np.array([[-0.4 * t_um, -0.175 * t_um]], dtype=np.float64)
        w_ampa = np.array([1.0, 0.0, -0.70, -0.30], dtype=np.float64)

        def net_d_field_per_pa(n_col: int) -> tuple[float, float]:
            n_d = f_d * float(n_col)
            r_d = math.sqrt((n_d / (n_areal * f_d)) / math.pi) * 1e3
            e_d = planar_ephaptic_field_operator(
                jnp.asarray(z_d_soma + planes_um, dtype=jnp.float64),
                r_d,
                jnp.asarray(slab_d, dtype=jnp.float64),
                sigma_s_per_m=0.3,
            )
            return r_d, float(np.asarray(e_d)[0] @ w_ampa)

        r_1200, e_1200 = net_d_field_per_pa(1200)
        r_4800, e_4800 = net_d_field_per_pa(4800)
        r_50k, e_50k = net_d_field_per_pa(50000)
        np.testing.assert_allclose(r_4800 / r_1200, 2.0, rtol=1e-14)
        np.testing.assert_allclose(r_50k / r_1200, math.sqrt(50000.0 / 1200.0), rtol=1e-14)
        assert abs(e_1200) > abs(e_4800) > abs(e_50k) > 0.0

        # 2. Signed 4-component S-D antiphase superficial cancellation correspondence
        # P=3 pops (S, M, D), R=4 components, K=6 tapers, M=3 cells, C=2 channels (S, D), F=1 freq
        phi = np.zeros((6, 3, 3, 2, 1, 4), dtype=np.complex128)
        rng = np.random.default_rng(55)
        sig_s = rng.standard_normal((6, 1, 1, 1)) + 1j * rng.standard_normal((6, 1, 1, 1))
        # At channel 0 (S), S and D populations project with opposite sign (destructive interference)
        phi[:, 0, :, 0:1, :, 1] = 1.0 * sig_s
        phi[:, 2, :, 0:1, :, 3] = -0.8 * sig_s
        # At channel 1 (D), D dominates constructively
        phi[:, 2, :, 1:2, :, 1] = 1.5 * sig_s
        res = decompose_extracellular_power_4comp(jnp.asarray(phi, dtype=jnp.complex128))
        assert float(res["max_rel_closure_err"]) < 1e-13
        assert float(res["P_cross_pop_coherence"][0, 0]) < -0.5
        assert float(res["P_total"][1, 0]) > float(res["P_total"][0, 0])
        assert classify_pair_cancellation(-376.1, -376.1, 0.0, 0.994, -0.796) == "same_projection_antiphase_current"


def test_spectral_psd_positive_and_negative_controls():
    with jax.enable_x64():
        rng = np.random.default_rng(77)
        C_obs, M_src, N_in, F_freqs = 4, 3, 5, 6
        G = jnp.asarray(
            rng.standard_normal((C_obs, M_src)) + 1j * rng.standard_normal((C_obs, M_src)),
            dtype=jnp.complex128,
        )
        B = jnp.asarray(
            rng.standard_normal((M_src, N_in)) + 1j * rng.standard_normal((M_src, N_in)),
            dtype=jnp.complex128,
        )
        # Positive control: S_I = L @ L^H is Hermitian PSD
        L = jnp.asarray(
            rng.standard_normal((F_freqs, N_in, N_in)) + 1j * rng.standard_normal((F_freqs, N_in, N_in)),
            dtype=jnp.complex128,
        )
        S_psd = jnp.einsum("fij,fkj->fik", L, jnp.conj(L))
        out_psd = spectral_field_observation(G, B, S_psd)
        assert float(out_psd["hermitian_rel_err"]) < 1e-14
        assert float(out_psd["min_eig_global"]) >= -1e-12
        assert float(out_psd["psd_violation"]) <= 1e-12

        # Negative control: indefinite S_I with strongly negative eigenvalue
        G_id = jnp.eye(3, dtype=jnp.complex128)
        B_id = jnp.eye(3, dtype=jnp.complex128)
        S_indef = jnp.broadcast_to(jnp.diag(jnp.array([2.0, 1.0, -1.5], dtype=jnp.complex128)), (2, 3, 3))
        out_indef = spectral_field_observation(G_id, B_id, S_indef)
        assert float(out_indef["min_eig_global"]) < -1.4
        assert float(out_indef["psd_violation"]) > 1.4


def test_ephaptic_dimensional_consistency_and_scaling():
    with jax.enable_x64():
        # Conductivity scaling: Phi(a*sigma) = Phi(sigma)/a, E(a*sigma) = E(sigma)/a
        phi_1 = float(disc_on_axis_potential_v(50.0, 100.0, 20.0, sigma_s_per_m=0.3))
        phi_2 = float(disc_on_axis_potential_v(50.0, 100.0, 20.0, sigma_s_per_m=0.6))
        np.testing.assert_allclose(phi_2, 0.5 * phi_1, rtol=1e-14)

        e_1 = float(slab_mean_axial_field_mv_per_mm(0.0, 100.0, 20.0, 60.0, 20.0, sigma_s_per_m=0.3))
        e_2 = float(slab_mean_axial_field_mv_per_mm(0.0, 100.0, 20.0, 60.0, 20.0, sigma_s_per_m=0.6))
        np.testing.assert_allclose(e_2, 0.5 * e_1, rtol=1e-14)

        # Geometric length scaling by lam: Phi scales as 1/lam, E_axis scales as 1/lam^2
        lam = 2.5
        phi_scaled = float(disc_on_axis_potential_v(50.0 * lam, 100.0 * lam, 20.0, sigma_s_per_m=0.3))
        np.testing.assert_allclose(phi_scaled, phi_1 / lam, rtol=1e-14)
        e_scaled = float(
            slab_mean_axial_field_mv_per_mm(0.0, 100.0 * lam, 20.0 * lam, 60.0 * lam, 20.0, sigma_s_per_m=0.3)
        )
        np.testing.assert_allclose(e_scaled, e_1 / (lam * lam), rtol=1e-14)

        # Exact SI unit check: 1 nS * 1 mm * 1 mV/mm == 1 pA
        C_unit = planar_ephaptic_coupling_matrix(
            jnp.array([[1.0]], dtype=jnp.float64),
            jnp.array([0], dtype=jnp.int32),
            jnp.array([1.0], dtype=jnp.float64),
            k_eph_mm=1.0,
            alpha=1.0,
        )
        np.testing.assert_allclose(float(C_unit[0, 0]), 1.0, rtol=1e-15)


def test_ephaptic_spatial_discretization_and_gauss_jump():
    with jax.enable_x64():
        R = 100.0
        sigma = 0.3
        curr = 50.0
        z_obs = 120.0
        # Exact analytical E_axis = -E_z = +dPhi/dz at z_obs > 0
        r_m = R * 1e-6
        z_m = z_obs * 1e-6
        s = (curr * 1e-12) / (math.pi * r_m * r_m)
        e_exact = -(s / (2.0 * sigma)) * (1.0 - z_m / math.sqrt(r_m * r_m + z_m * z_m))

        hs = [40.0, 20.0, 10.0, 5.0]
        errs = [
            abs(float(slab_mean_axial_field_mv_per_mm(0.0, R, z_obs - 0.5 * h, z_obs + 0.5 * h, curr, sigma)) - e_exact)
            for h in hs
        ]
        for i in range(len(errs) - 1):
            ratio = errs[i] / errs[i + 1]
            assert 3.95 <= ratio <= 4.05, f"Expected O(h^2) ratio ~4.0, got {ratio}"

        # Gauss-law field jump across the thin disc: E_z(0+) - E_z(0-) = -(E_axis(0+) - E_axis(0-)) == I / (pi * R^2 * sigma)
        eps_um = 1e-3
        e_plus = float(slab_mean_axial_field_mv_per_mm(0.0, R, 0.0, eps_um, curr, sigma))
        e_minus = float(slab_mean_axial_field_mv_per_mm(0.0, R, -eps_um, 0.0, curr, sigma))
        expected_jump = (curr * 1e-12) / (math.pi * r_m * r_m * sigma)
        np.testing.assert_allclose(e_minus - e_plus, expected_jump, rtol=1e-4)


def test_full_differentiation_audit():
    with jax.enable_x64():
        # Differentiate slab_mean_axial_field_mv_per_mm wrt (z_disc, radius, sigma)
        def f_eph(params):
            z_d, rad, sig = params
            return slab_mean_axial_field_mv_per_mm(z_d, rad, 50.0, 150.0, 25.0, sig)

        p0 = jnp.array([10.0, 80.0, 0.3], dtype=jnp.float64)
        g_ad = np.asarray(jax.grad(f_eph)(p0))
        g_fd = np.zeros(3, dtype=np.float64)
        eps = 1e-6
        for i in range(3):
            dp = np.zeros(3, dtype=np.float64)
            dp[i] = eps
            g_fd[i] = float((f_eph(p0 + dp) - f_eph(p0 - dp)) / (2.0 * eps))
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-10)

        # Differentiate spectral_field_observation wrt G_sigma, B, and S_I
        rng = np.random.default_rng(91)
        G0 = jnp.asarray(rng.standard_normal((3, 2)), dtype=jnp.float64)
        B0 = jnp.asarray(rng.standard_normal((2, 2)), dtype=jnp.float64)
        L0 = rng.standard_normal((2, 2, 2))
        S0 = jnp.asarray(np.einsum("fij,fkj->fik", L0, L0), dtype=jnp.float64)

        def f_spec(scale_g, scale_b, scale_s):
            return jnp.sum(spectral_field_observation(scale_g * G0, scale_b * B0, scale_s * S0)["P_phi"])

        g_spec = np.asarray(jax.grad(f_spec, argnums=(0, 1, 2))(1.2, 0.8, 1.5))
        args0 = [1.2, 0.8, 1.5]
        for idx in range(3):
            a_p = list(args0)
            a_m = list(args0)
            a_p[idx] += eps
            a_m[idx] -= eps
            fd = float((f_spec(*a_p) - f_spec(*a_m)) / (2.0 * eps))
            np.testing.assert_allclose(g_spec[idx], fd, rtol=1e-6, atol=1e-9)


def test_static_operator_contraction_vs_delayed_nonlinear_instability():
    with jax.enable_x64():
        # Construct an ephaptic operator with strong static contraction margin (>0.8)
        z_sym = jnp.array([-500.0, 0.0, 500.0], dtype=jnp.float64)
        r_eq = jnp.array([100.0, 100.0, 100.0], dtype=jnp.float64)
        slabs = jnp.array([[-600.0, -400.0], [-100.0, 100.0], [400.0, 600.0]], dtype=jnp.float64)
        e_op = planar_ephaptic_field_operator(z_sym, r_eq, slabs, sigma_s_per_m=0.3)
        B = kirchhoff_planar_source_matrix(
            np.array([[1.0, -0.7, -0.3], [0.88, -0.88, 0.0], [1.0, -0.5, -0.5]], dtype=np.float64)
        )
        C = planar_ephaptic_coupling_matrix(
            e_op,
            jnp.array([0, 1, 2], dtype=jnp.int32),
            jnp.array([10.0, 10.0, 10.0], dtype=jnp.float64),
            k_eph_mm=0.12,
            alpha=1.0,
        )
        diag = ephaptic_operator_diagnostics(e_op, C, source_matrix=B)
        assert diag["static_operator_spectral_radius"] < 0.2
        assert diag["static_operator_contraction_margin"] > 0.8
        assert diag["guarantees_nonlinear_spiking_stability"] is False

        # Coupled delayed nonlinear recurrence sustains large oscillations despite static contraction
        M_op = np.asarray(C) @ np.asarray(B)
        hist = [np.array([0.05, -0.02, 0.03], dtype=np.float64) for _ in range(4)]
        for _ in range(200):
            x_now = hist[-1]
            x_del = hist[-4]
            x_next = 0.9 * x_now - 1.5 * np.tanh(x_del) + M_op @ x_now
            hist.append(x_next)
        tail = np.stack(hist[-60:], axis=0)
        assert float(np.std(tail)) > 0.3
