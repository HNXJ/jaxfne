"""Tests for generalized signed extracellular power, cross-spectral, and planar ephaptic primitives."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis import field_spectral as fs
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
        M_ok = np.asarray(C_stable) @ np.asarray(B_consv).T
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
        M_bad = np.asarray(C_unstable) @ np.asarray(B_consv).T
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
        M_op = np.asarray(C) @ np.asarray(B).T
        hist = [np.array([0.05, -0.02, 0.03], dtype=np.float64) for _ in range(4)]
        for _ in range(200):
            x_now = hist[-1]
            x_del = hist[-4]
            x_next = 0.9 * x_now - 1.5 * np.tanh(x_del) + M_op @ x_now
            hist.append(x_next)
        tail = np.stack(hist[-60:], axis=0)
        assert float(np.std(tail)) > 0.3


# ---------------------------------------------------------------------------
# Return operator of the ephaptic loop
# ---------------------------------------------------------------------------


def test_diagnostics_return_operator_hand_cases():
    # Loop: cell current -> plane current via B.T -> cell feedback via C; M = C @ B.T.
    field = np.zeros((2, 2))
    B = np.array([[1.0, -1.0], [1.0, -1.0]])
    # Every plane sees the same field and the sources conserve current: no feedback.
    C_null = 0.9 * np.array([[1.0, 1.0], [-1.0, -1.0]])
    d_null = ephaptic_operator_diagnostics(field, C_null, source_matrix=B)
    assert d_null["static_operator_spectral_radius"] == pytest.approx(0.0, abs=1e-12)
    assert d_null["static_operator_contraction_margin"] == pytest.approx(1.0, abs=1e-12)
    # Planes with opposite field: M = 1.8 * ones((2, 2)), eigenvalues 3.6 and 0.
    C_amp = 0.9 * np.array([[1.0, -1.0], [1.0, -1.0]])
    d_amp = ephaptic_operator_diagnostics(field, C_amp, source_matrix=B)
    assert d_amp["static_operator_spectral_radius"] == pytest.approx(3.6, rel=1e-12)
    assert d_amp["static_operator_contraction_margin"] == pytest.approx(-2.6, rel=1e-12)


def test_diagnostics_two_cells_four_planes_match_plane_loop():
    rng = np.random.default_rng(3)
    C = rng.standard_normal((2, 4))
    B = rng.standard_normal((2, 4))
    field = rng.standard_normal((3, 4))
    M = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            M[i, j] = sum(C[i, p] * B[j, p] for p in range(4))
    out = ephaptic_operator_diagnostics(field, C, source_matrix=B)
    assert out["static_operator_spectral_radius"] == pytest.approx(
        float(np.max(np.abs(np.linalg.eigvals(M)))), rel=1e-12
    )


def test_diagnostics_refuses_wrong_plane_count():
    field = np.zeros((2, 2))
    with pytest.raises(ValueError, match="plane"):
        ephaptic_operator_diagnostics(field, np.ones((2, 3)), source_matrix=np.ones((2, 4)))
    # C[3, 2] with B[2, 3]: the plane axes (2 and 3) differ even though C.shape[1] == B.shape[0].
    with pytest.raises(ValueError, match="plane"):
        ephaptic_operator_diagnostics(np.zeros((3, 3)), np.ones((3, 2)), source_matrix=np.ones((2, 3)))


def test_diagnostics_field_symmetry_and_margin_statements():
    eye = np.eye(2)
    anti = ephaptic_operator_diagnostics(np.array([[0.0, 1.0], [-1.0, 0.0]]), eye)
    sym = ephaptic_operator_diagnostics(np.array([[1.0, 2.0], [2.0, 3.0]]), eye)
    assert anti["field_symmetry_rel_err"] == pytest.approx(2.0, rel=1e-12)
    assert sym["field_symmetry_rel_err"] == pytest.approx(0.0, abs=1e-12)
    # The margin is 1 - spectral radius although the norms of this operator exceed 1.
    nilp = np.array([[0.0, 5.0], [0.0, 0.0]])
    out = ephaptic_operator_diagnostics(eye, nilp)
    assert out["static_operator_spectral_radius"] == pytest.approx(0.0, abs=1e-12)
    assert out["static_operator_contraction_margin"] == pytest.approx(1.0)
    assert out["l1_norm"] == pytest.approx(5.0)
    assert out["linf_norm"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Kirchhoff source matrix
# ---------------------------------------------------------------------------


def test_kirchhoff_conservation_judged_on_given_values():
    rows = [[1.0, -0.6, -0.4]]
    for given in (rows, np.asarray(rows, dtype=np.float64), np.asarray(rows, dtype=np.float32)):
        assert kirchhoff_planar_source_matrix(given).shape == (1, 3)
    rng = np.random.default_rng(1)
    w = rng.standard_normal((500, 6))
    w[:, -1] = -np.sum(w[:, :-1], axis=1)
    assert kirchhoff_planar_source_matrix(w).shape == (500, 6)
    assert kirchhoff_planar_source_matrix(np.array([[0.0, 0.0]])).shape == (1, 2)
    assert kirchhoff_planar_source_matrix(np.array([[2, -2]])).shape == (1, 2)
    # Relative to sum |w|: a tiny row that does not conserve is refused.
    with pytest.raises(ValueError, match="Kirchhoff conservation violated"):
        kirchhoff_planar_source_matrix(np.array([[1e-13, 1e-13]]))


def test_kirchhoff_tolerance_domain():
    with pytest.raises(ValueError, match="tol"):
        kirchhoff_planar_source_matrix(np.array([[1.0, 1.0]]), tol=float("nan"))
    with pytest.raises(ValueError, match="tol"):
        kirchhoff_planar_source_matrix(np.array([[1.0, -1.0]]), tol=-1e-3)
    with pytest.raises(ValueError, match="tol"):
        kirchhoff_planar_source_matrix(np.array([[1.0, -1.0]]), tol=float("inf"))
    # A loose tolerance admits a row that is conserved only to 10 percent.
    assert kirchhoff_planar_source_matrix(np.array([[1.0, -0.95]]), tol=0.1).shape == (1, 2)


def test_kirchhoff_traced_rows_fail_closed_and_gradient_is_unchanged():
    f = jax.jit(kirchhoff_planar_source_matrix)
    assert bool(jnp.all(jnp.isnan(f(jnp.array([[1.0, 1.0]])))))
    np.testing.assert_allclose(np.asarray(f(jnp.array([[1.0, -1.0]]))), [[1.0, -1.0]])
    mixed = np.asarray(f(jnp.array([[1.0, -1.0], [1.0, 1.0]])))
    assert np.all(np.isfinite(mixed[0])) and np.all(np.isnan(mixed[1]))
    w = jnp.array([[0.5, -0.25, -0.25]])
    g = jax.grad(lambda x: jnp.sum(kirchhoff_planar_source_matrix(x) ** 2))(w)
    np.testing.assert_allclose(np.asarray(g), 2.0 * np.asarray(w))


# ---------------------------------------------------------------------------
# Coupling matrix
# ---------------------------------------------------------------------------


def test_coupling_obs_index_must_be_valid_integers():
    e = jnp.ones((3, 2))
    gL = jnp.array([10.0])
    for bad in (jnp.array([7]), jnp.array([-1]), np.array([1.9]), np.array([True])):
        with pytest.raises(ValueError, match="obs_index"):
            planar_ephaptic_coupling_matrix(e, bad, gL, 0.12)


def test_coupling_integer_field_operator_keeps_gains():
    C = planar_ephaptic_coupling_matrix(
        jnp.array([[2]]), jnp.array([0]), jnp.array([10.5]), 0.12, alpha=0.5
    )
    np.testing.assert_allclose(float(C[0, 0]), 1.26, rtol=1e-6)


def test_coupling_alpha_scalar_or_per_cell_only():
    e = jnp.ones((2, 2))
    idx = jnp.array([0])
    gL = jnp.array([10.0])
    with pytest.raises(ValueError, match="alpha"):
        planar_ephaptic_coupling_matrix(e, idx, gL, 0.12, alpha=jnp.ones(3))
    with pytest.raises(ValueError, match="alpha"):
        planar_ephaptic_coupling_matrix(e, idx, gL, 0.12, alpha=jnp.ones((1, 1)))
    ok = planar_ephaptic_coupling_matrix(e, idx, gL, 0.12, alpha=jnp.array([2.0]))
    np.testing.assert_allclose(np.asarray(ok), 2.4)


def test_coupling_gain_and_mask_domains():
    e = jnp.ones((2, 2))
    idx = jnp.array([0])
    with pytest.raises(ValueError, match="gL_nS"):
        planar_ephaptic_coupling_matrix(e, idx, jnp.array([-1.0]), 0.12)
    with pytest.raises(ValueError, match="local_mask"):
        planar_ephaptic_coupling_matrix(e, idx, jnp.array([1.0]), 0.12, local_mask=jnp.array([[1.0, jnp.nan]]))
    C = planar_ephaptic_coupling_matrix(
        e, idx, jnp.array([10.0]), 0.1, local_mask=np.array([[True, False]])
    )
    np.testing.assert_allclose(np.asarray(C), [[1.0, 0.0]], rtol=1e-6)


def test_coupling_entries_match_explicit_loop():
    with jax.enable_x64():
        rng = np.random.default_rng(8)
        K_obs, M_src, N = 4, 3, 5
        e = rng.standard_normal((K_obs, M_src)) + 2.0
        idx = np.array([3, 0, 2, 0, 1])
        gL = rng.uniform(2.0, 9.0, N)
        k_mm = rng.uniform(0.05, 0.5, N)
        alpha = rng.uniform(0.3, 3.0, N)
        mask = rng.choice([0.0, 0.3, 0.7, 1.0], size=(N, M_src))
        C = planar_ephaptic_coupling_matrix(
            jnp.asarray(e), jnp.asarray(idx), jnp.asarray(gL), jnp.asarray(k_mm), alpha=jnp.asarray(alpha),
            local_mask=jnp.asarray(mask),
        )
        want = np.zeros((N, M_src))
        for i in range(N):
            for m in range(M_src):
                want[i, m] = alpha[i] * gL[i] * k_mm[i] * e[idx[i], m] * mask[i, m]
        np.testing.assert_allclose(np.asarray(C), want, rtol=1e-13, atol=1e-15)


def test_coupling_traced_invalid_rows_are_nan():
    f = jax.jit(planar_ephaptic_coupling_matrix)
    e = jnp.ones((3, 2))
    out = np.asarray(f(e, jnp.array([0, 7]), jnp.array([1.0, 1.0]), 0.12))
    assert np.all(np.isfinite(out[0])) and np.all(np.isnan(out[1]))
    out = np.asarray(f(e, jnp.array([0, 1]), jnp.array([1.0, -1.0]), 0.12))
    assert np.all(np.isfinite(out[0])) and np.all(np.isnan(out[1]))


# ---------------------------------------------------------------------------
# Disc potential without cancellation, and the sign convention
# ---------------------------------------------------------------------------


def _disc_potential_exact(d_um, r_um, curr_pA, sigma):
    """Thin-disc on-axis potential (V) from the defining difference, in 60-digit decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 60
        pi = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
        r = Decimal(r_um) * Decimal("1e-6")
        d = abs(Decimal(d_um)) * Decimal("1e-6")
        dens = Decimal(curr_pA) * Decimal("1e-12") / (pi * r * r)
        return float(dens / (2 * Decimal(sigma)) * ((r * r + d * d).sqrt() - d))


def test_disc_on_axis_potential_float32_has_no_cancellation():
    for d_um in (1.0e3, 2.0e4, 1.0e5):
        got = float(
            disc_on_axis_potential_v(
                jnp.float32(d_um), jnp.float32(42.0), jnp.float32(1.0), jnp.float32(0.5)
            )
        )
        want = _disc_potential_exact(d_um, 42.0, 1.0, 0.5)
        assert abs(got - want) / want <= 1e-6, (d_um, got, want)


def test_disc_on_axis_potential_matches_difference_form_in_x64():
    with jax.enable_x64():
        r_um, curr, sigma = 42.0, 7.0, 0.3
        for d_um in (0.0, 1.0, 10.0, -42.0, 3.0 * r_um, 10.0 * r_um, -10.0 * r_um):
            got = float(disc_on_axis_potential_v(d_um, r_um, curr, sigma))
            r_m, d_m = r_um * 1e-6, abs(d_um) * 1e-6
            old = curr * 1e-12 / (2.0 * math.pi * r_m * r_m * sigma) * (math.sqrt(r_m * r_m + d_m * d_m) - d_m)
            assert abs(got - old) <= 1e-12 * abs(old)


def test_disc_on_axis_potential_gradient_finite_for_valid_entries():
    with jax.enable_x64():
        d = jnp.array([0.0, 50.0, -50.0, 10.0])
        r = jnp.array([100.0, 100.0, 100.0, -5.0])

        def total(dd, rr):
            return jnp.nansum(disc_on_axis_potential_v(dd, rr, 1.0, 0.3))

        g = np.asarray(jax.jit(jax.grad(total))(d, r))
        assert np.all(np.isfinite(g))
        assert g[0] == 0.0
        h = 1e-5
        fd = (float(disc_on_axis_potential_v(50.0 + h, 100.0)) - float(disc_on_axis_potential_v(50.0 - h, 100.0))) / (2 * h)
        np.testing.assert_allclose(g[1], fd, rtol=1e-6)
        assert g[1] < 0.0 < g[2]


def test_field_sign_convention_z_versus_depth():
    # z increases toward the pia and E_axis = +dPhi/dz. A cell 500 um below the pia, observed
    # in a slab 100-300 um below the pia (above the source), is passed with z = -depth.
    with jax.enable_x64():
        depth_src = jnp.array([500.0])
        depth_slab = jnp.array([[100.0, 300.0]])
        e_z = planar_ephaptic_field_operator(-depth_src, 100.0, -depth_slab[:, ::-1])
        assert float(e_z[0, 0]) < 0.0  # potential falls away from a positive source, toward the pia
        # The same numbers passed as depth (wrong axis) put the slab below the source.
        e_depth = planar_ephaptic_field_operator(depth_src, 100.0, depth_slab)
        assert float(e_depth[0, 0]) > 0.0
        np.testing.assert_allclose(float(e_depth[0, 0]), -float(e_z[0, 0]), rtol=1e-12)


# ---------------------------------------------------------------------------
# Spectral decompositions: explicit NumPy references
# ---------------------------------------------------------------------------


def _cplx(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _pair_loop_reference(K, src, pol):
    Q, M, C, F = K.shape
    T = src.shape[0]
    Kbar = np.zeros((Q, C, F), dtype=complex)
    for q in range(Q):
        for c in range(C):
            for f in range(F):
                Kbar[q, c, f] = sum(K[q, m, c, f] for m in range(M)) / M
    Phi = np.zeros((T, Q, C, F), dtype=complex)
    Phi_coh = np.zeros_like(Phi)
    Phi_res = np.zeros_like(Phi)
    I_sum = np.zeros((T, Q, F), dtype=complex)
    for k in range(T):
        for q in range(Q):
            for f in range(F):
                I_sum[k, q, f] = sum(src[k, q, m, f] for m in range(M))
                for c in range(C):
                    Phi[k, q, c, f] = sum(K[q, m, c, f] * src[k, q, m, f] for m in range(M))
                    Phi_coh[k, q, c, f] = Kbar[q, c, f] * I_sum[k, q, f]
                    Phi_res[k, q, c, f] = sum((K[q, m, c, f] - Kbar[q, c, f]) * src[k, q, m, f] for m in range(M))
    ref = {name: np.zeros((C, F, Q, Q)) for name in ("P_pair", "P_coh", "P_disp", "proj_cos")}
    S = np.zeros((F, Q, Q), dtype=complex)
    ref["coherency"] = np.zeros((F, Q, Q))
    ref["src_cos"] = np.zeros((F, Q, Q))
    ref["src_cos_polarity_aligned"] = np.zeros((F, Q, Q))
    for f in range(F):
        for q in range(Q):
            for p in range(Q):
                S[f, q, p] = np.mean([I_sum[k, q, f] * np.conj(I_sum[k, p, f]) for k in range(T)])
    for f in range(F):
        for q in range(Q):
            for p in range(Q):
                ref["coherency"][f, q, p] = abs(S[f, q, p]) / math.sqrt(S[f, q, q].real * S[f, p, p].real)
                ref["src_cos"][f, q, p] = S[f, q, p].real / abs(S[f, q, p])
                ref["src_cos_polarity_aligned"][f, q, p] = pol[q] * pol[p] * ref["src_cos"][f, q, p]
                for c in range(C):
                    H = Kbar[q, c, f] * np.conj(Kbar[p, c, f])
                    ref["proj_cos"][c, f, q, p] = H.real / abs(H)
                    ref["P_pair"][c, f, q, p] = np.mean(
                        [(Phi[k, q, c, f] * np.conj(Phi[k, p, c, f])).real for k in range(T)]
                    )
                    ref["P_coh"][c, f, q, p] = (H * S[f, q, p]).real
                    ref["P_disp"][c, f, q, p] = np.mean(
                        [
                            (
                                Phi_coh[k, q, c, f] * np.conj(Phi_res[k, p, c, f])
                                + Phi_res[k, q, c, f] * np.conj(Phi_coh[k, p, c, f])
                                + Phi_res[k, q, c, f] * np.conj(Phi_res[k, p, c, f])
                            ).real
                            for k in range(T)
                        ]
                    )
    return ref


def _endogenous_loop_reference(src):
    T, M, F = src.shape
    S = np.zeros((F, M, M), dtype=complex)
    for f in range(F):
        for m in range(M):
            for n in range(M):
                S[f, m, n] = np.mean([src[k, m, f] * np.conj(src[k, n, f]) for k in range(T)])
    ref = {key: np.zeros(F) for key in ("P_sum", "P_auto", "P_cross", "rho_endog", "msc", "cross_power_frac")}
    for f in range(F):
        P_auto = sum(S[f, m, m].real for m in range(M))
        P_sum = sum(S[f, m, n].real for m in range(M) for n in range(M))
        P_cross = sum(S[f, m, n].real for m in range(M) for n in range(M) if m != n)
        ref["P_sum"][f] = P_sum
        ref["P_auto"][f] = P_auto
        ref["P_cross"][f] = P_cross
        ref["rho_endog"][f] = P_cross / ((M - 1) * P_auto)
        ref["cross_power_frac"][f] = P_cross / P_sum
        ref["msc"][f] = sum(
            abs(S[f, m, n]) ** 2 / (S[f, m, m].real * S[f, n, n].real)
            for m in range(M)
            for n in range(M)
            if m != n
        ) / (M * (M - 1))
    return ref


def _four_comp_loop_reference(phi):
    T, P, M, C, F, R = phi.shape
    ref = {
        "P_total": np.zeros((C, F)),
        "P_within_cell_same_comp": np.zeros((C, F)),
        "P_within_cell_cross_comp": np.zeros((C, F)),
        "P_within_pop_rxr": np.zeros((C, F, R, R)),
        "P_cross_pop_rxr": np.zeros((C, F, R, R)),
    }
    for c in range(C):
        for f in range(F):
            tot = np.array([sum(phi[k, p, m, c, f, r] for p in range(P) for m in range(M) for r in range(R)) for k in range(T)])
            ref["P_total"][c, f] = np.mean(np.abs(tot) ** 2)
            same = sum(np.mean(np.abs(phi[:, p, m, c, f, r]) ** 2) for p in range(P) for m in range(M) for r in range(R))
            cell = sum(
                np.mean(np.abs(np.array([sum(phi[k, p, m, c, f, r] for r in range(R)) for k in range(T)])) ** 2)
                for p in range(P)
                for m in range(M)
            )
            ref["P_within_cell_same_comp"][c, f] = same
            ref["P_within_cell_cross_comp"][c, f] = cell - same
            for i in range(R):
                for j in range(R):
                    t_within = 0.0
                    a_within = 0.0
                    for p in range(P):
                        pop_i = np.array([sum(phi[k, p, m, c, f, i] for m in range(M)) for k in range(T)])
                        pop_j = np.array([sum(phi[k, p, m, c, f, j] for m in range(M)) for k in range(T)])
                        t_within += np.mean(pop_i * np.conj(pop_j))
                        for m in range(M):
                            a_within += np.mean(phi[:, p, m, c, f, i] * np.conj(phi[:, p, m, c, f, j]))
                    all_i = np.array([sum(phi[k, p, m, c, f, i] for p in range(P) for m in range(M)) for k in range(T)])
                    all_j = np.array([sum(phi[k, p, m, c, f, j] for p in range(P) for m in range(M)) for k in range(T)])
                    ref["P_within_pop_rxr"][c, f, i, j] = (t_within - a_within).real
                    ref["P_cross_pop_rxr"][c, f, i, j] = (np.mean(all_i * np.conj(all_j)) - t_within).real
    return ref


def test_pair_spectra_match_numpy_loop():
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        Q, M, C, F, T = 3, 3, 2, 3, 5
        K = _cplx(rng, (Q, M, C, F))
        src = _cplx(rng, (T, Q, M, F))
        pol = np.array([1.0, -0.5, 2.0])
        out = decompose_population_pair_cross_spectra(jnp.asarray(K), jnp.asarray(src), jnp.asarray(pol))
        ref = _pair_loop_reference(K, src, pol)
        for key, want in ref.items():
            np.testing.assert_allclose(np.asarray(out[key]), want, rtol=1e-10, atol=1e-12, err_msg=key)
        assert float(out["max_pair_rel_closure_err"]) < 1e-13
        assert float(out["max_coh_disp_rel_closure_err"]) < 1e-13


def test_endogenous_metrics_match_numpy_loop():
    with jax.enable_x64():
        rng = np.random.default_rng(102)
        shared = _cplx(rng, (7, 1, 3))
        src = shared + 0.7 * _cplx(rng, (7, 4, 3))
        out = endogenous_cross_covariance_metrics(jnp.asarray(src))
        ref = _endogenous_loop_reference(src)
        for key, want in ref.items():
            np.testing.assert_allclose(np.asarray(out[key]), want, rtol=1e-10, atol=1e-12, err_msg=key)
        assert float(out["max_rel_closure_err"]) < 1e-13


def test_four_component_decomposition_matches_numpy_loop():
    with jax.enable_x64():
        rng = np.random.default_rng(103)
        phi = _cplx(rng, (3, 2, 3, 2, 2, 2))
        out = decompose_extracellular_power_4comp(jnp.asarray(phi))
        ref = _four_comp_loop_reference(phi)
        for key, want in ref.items():
            np.testing.assert_allclose(np.asarray(out[key]), want, rtol=1e-10, atol=1e-12, err_msg=key)
        np.testing.assert_allclose(
            np.asarray(out["P_within_pop_coherence"]), ref["P_within_pop_rxr"].sum(axis=(2, 3)), rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(out["P_cross_pop_coherence"]), ref["P_cross_pop_rxr"].sum(axis=(2, 3)), rtol=1e-10, atol=1e-12
        )
        assert float(out["max_rel_closure_err"]) < 1e-13


# ---------------------------------------------------------------------------
# Scale invariance, zero power and gradients of the dimensionless outputs
# ---------------------------------------------------------------------------

_SCALES = (1e-12, 1e-6, 1.0, 1e6, 1e12)
_PAIR_KEYS = ("coherency", "proj_cos", "src_cos", "src_cos_polarity_aligned")
_ENDO_KEYS = ("msc", "rho_endog", "cross_power_frac")


def _scaled_outputs(K, I4, I3, phi, pol, scale, cdtype):
    pair = decompose_population_pair_cross_spectra(
        jnp.asarray(K, dtype=cdtype), jnp.asarray(scale * I4, dtype=cdtype), jnp.asarray(pol)
    )
    endo = endogenous_cross_covariance_metrics(jnp.asarray(scale * I3, dtype=cdtype))
    four = decompose_extracellular_power_4comp(jnp.asarray(scale * phi, dtype=cdtype))
    values = {k: np.asarray(pair[k], dtype=np.float64) for k in _PAIR_KEYS}
    values.update({k: np.asarray(endo[k], dtype=np.float64) for k in _ENDO_KEYS})
    closures = [
        float(pair["max_pair_rel_closure_err"]),
        float(pair["max_coh_disp_rel_closure_err"]),
        float(endo["max_rel_closure_err"]),
        float(four["max_rel_closure_err"]),
    ]
    return values, closures


def _scale_data():
    rng = np.random.default_rng(104)
    K = _cplx(rng, (3, 3, 2, 3))
    I4 = _cplx(rng, (6, 3, 3, 3))
    I3 = _cplx(rng, (6, 4, 3)) + _cplx(rng, (6, 1, 3))
    phi = _cplx(rng, (4, 2, 3, 2, 3, 2))
    return K, I4, I3, phi, np.array([1.0, -1.0, 0.5])


def test_dimensionless_outputs_are_scale_invariant_x64():
    with jax.enable_x64():
        K, I4, I3, phi, pol = _scale_data()
        base, _ = _scaled_outputs(K, I4, I3, phi, pol, 1.0, jnp.complex128)
        for s in _SCALES:
            got, closures = _scaled_outputs(K, I4, I3, phi, pol, s, jnp.complex128)
            for key, want in base.items():
                assert np.max(np.abs(got[key] - want)) <= 1e-10, (key, s)
            assert max(closures) < 1e-10, (s, closures)


def test_dimensionless_outputs_are_scale_invariant_float32():
    K, I4, I3, phi, pol = _scale_data()
    base, _ = _scaled_outputs(K, I4, I3, phi, pol, 1.0, jnp.complex64)
    for s in _SCALES:
        got, closures = _scaled_outputs(K, I4, I3, phi, pol, s, jnp.complex64)
        for key, want in base.items():
            assert np.max(np.abs(got[key] - want)) <= 1e-4, (key, s)
        assert max(closures) < 1e-4, (s, closures)


def test_zero_power_gives_zero_dimensionless_outputs():
    with jax.enable_x64():
        K, I4, I3, phi, pol = _scale_data()
        zeros, closures = _scaled_outputs(K, I4, I3, phi, pol, 0.0, jnp.complex128)
        for key in _PAIR_KEYS[0:1] + _PAIR_KEYS[2:] + _ENDO_KEYS:
            assert np.all(zeros[key] == 0.0), key
        assert closures == [0.0, 0.0, 0.0, 0.0]
        silent_transfer = decompose_population_pair_cross_spectra(
            jnp.zeros_like(jnp.asarray(K)), jnp.asarray(I4), jnp.asarray(pol)
        )
        assert np.all(np.asarray(silent_transfer["proj_cos"]) == 0.0)


def _gradient_cases():
    rng = np.random.default_rng(105)
    Q, M, C, F, T = 3, 3, 2, 3, 6
    K = _cplx(rng, (Q, M, C, F))
    src = _cplx(rng, (T, Q, M, F))
    return K, src


def test_dimensionless_pair_gradients_finite_and_match_finite_difference():
    with jax.enable_x64():
        K0, I0 = _gradient_cases()
        pol = jnp.array([1.0, -1.0, 0.5])
        rng = np.random.default_rng(106)

        def make(key, shape):
            w = jnp.asarray(rng.standard_normal(shape))

            def f(x):
                kr, ki, ir, ii = x
                out = decompose_population_pair_cross_spectra(kr + 1j * ki, ir + 1j * ii, pol)
                return jnp.sum(w * out[key])

            return f

        K_silent_pop = K0.copy()
        K_silent_pop[1] = 0.0
        I_silent_pop = I0.copy()
        I_silent_pop[:, 1] = 0.0
        I_silent_cell = I0.copy()
        I_silent_cell[:, 0, 0, :] = 0.0
        for key in _PAIR_KEYS:
            shape = np.asarray(
                decompose_population_pair_cross_spectra(jnp.asarray(K0), jnp.asarray(I0), pol)[key]
            ).shape
            f = make(key, shape)
            for K, src in ((K0, I_silent_pop), (K_silent_pop, I0), (K0, I_silent_cell)):
                x = (jnp.asarray(K.real), jnp.asarray(K.imag), jnp.asarray(src.real), jnp.asarray(src.imag))
                grads = jax.grad(f)(x)
                assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads), key
            x = (jnp.asarray(K0.real), jnp.asarray(K0.imag), jnp.asarray(I0.real), jnp.asarray(I0.imag))
            direction = tuple(jnp.asarray(rng.standard_normal(a.shape)) for a in x)
            grads = jax.grad(f)(x)
            dd = sum(float(jnp.sum(g * d)) for g, d in zip(grads, direction))
            h = 1e-6
            plus = f(tuple(a + h * d for a, d in zip(x, direction)))
            minus = f(tuple(a - h * d for a, d in zip(x, direction)))
            np.testing.assert_allclose(dd, float((plus - minus) / (2 * h)), rtol=1e-6, atol=1e-8, err_msg=key)


def test_dimensionless_endogenous_gradients_finite_and_match_finite_difference():
    with jax.enable_x64():
        rng = np.random.default_rng(107)
        I0 = _cplx(rng, (6, 4, 3)) + _cplx(rng, (6, 1, 3))
        I_silent = I0.copy()
        I_silent[:, 0, :] = 0.0
        for key in _ENDO_KEYS:
            w = jnp.asarray(rng.standard_normal(3))

            def f(x, key=key, w=w):
                out = endogenous_cross_covariance_metrics(x[0] + 1j * x[1])
                return jnp.sum(w * out[key])

            x = (jnp.asarray(I_silent.real), jnp.asarray(I_silent.imag))
            assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.grad(f)(x)), key
            x = (jnp.asarray(I0.real), jnp.asarray(I0.imag))
            direction = tuple(jnp.asarray(rng.standard_normal(a.shape)) for a in x)
            grads = jax.grad(f)(x)
            dd = sum(float(jnp.sum(g * d)) for g, d in zip(grads, direction))
            h = 1e-6
            plus = f(tuple(a + h * d for a, d in zip(x, direction)))
            minus = f(tuple(a - h * d for a, d in zip(x, direction)))
            np.testing.assert_allclose(dd, float((plus - minus) / (2 * h)), rtol=1e-6, atol=1e-8, err_msg=key)


# ---------------------------------------------------------------------------
# Positive-semidefinite diagnostics
# ---------------------------------------------------------------------------


def test_psd_violation_relative_to_largest_eigenvalue():
    with jax.enable_x64():
        # Sources far apart: G is close to diagonal and about 5e-9 V/pA.
        G = disc_potential_matrix(
            jnp.array([-5000.0, 0.0, 5000.0]), 100.0, jnp.array([-5000.0, 0.0, 5000.0]), 0.3
        )
        eye = jnp.eye(3, dtype=jnp.complex128)
        S_indef = jnp.broadcast_to(jnp.diag(jnp.array([2.0, 1.0, -1.5], dtype=jnp.complex128)), (2, 3, 3))
        out = spectral_field_observation(G, eye, S_indef)
        assert float(out["psd_violation"]) < 1e-12
        assert float(out["psd_violation_rel"]) > 0.1
        np.testing.assert_allclose(
            float(out["psd_violation_rel"]),
            float(out["psd_violation"]) / float(jnp.max(jnp.abs(jnp.linalg.eigvalsh(out["S_phi"])))),
            rtol=1e-12,
        )

        # A valid rank-2 source in units 1e10 larger is positive semidefinite up to rounding.
        rng = np.random.default_rng(108)
        G2 = jnp.asarray(rng.standard_normal((3, 3)), dtype=jnp.complex128)
        L = jnp.asarray(_cplx(rng, (4, 3, 2)))
        S_rank2 = 1e10 * jnp.einsum("fij,fkj->fik", L, jnp.conj(L))
        out2 = spectral_field_observation(G2, eye, S_rank2)
        assert float(out2["psd_violation_rel"]) < 1e-12

        zero = spectral_field_observation(G2, eye, jnp.zeros((2, 3, 3), dtype=jnp.complex128))
        assert float(zero["psd_violation_rel"]) == 0.0
        assert float(zero["hermitian_rel_err"]) == 0.0


# ---------------------------------------------------------------------------
# Integer input
# ---------------------------------------------------------------------------


def test_integer_spectra_are_promoted_before_squaring():
    src = jnp.full((1, 2, 1), 50000, dtype=jnp.int32)  # two identical cells, one taper
    out = endogenous_cross_covariance_metrics(src)
    assert float(out["P_auto"][0]) == 5e9
    assert float(out["P_sum"][0]) == 1e10
    assert float(out["rho_endog"][0]) == pytest.approx(1.0)


def test_integer_transfer_keeps_fractional_polarity():
    K = jnp.ones((2, 1, 1, 1), dtype=jnp.int32)
    src = jnp.ones((2, 2, 1, 1), dtype=jnp.complex64)
    out = decompose_population_pair_cross_spectra(K, src, polarity=jnp.array([0.5, 1.0]))
    assert float(out["src_cos_polarity_aligned"][0, 0, 1]) == pytest.approx(0.5)


def test_integer_inputs_match_float_inputs():
    rng = np.random.default_rng(109)
    K_i = rng.integers(-3, 4, (2, 2, 2, 2))
    I_i = rng.integers(-3, 4, (3, 2, 2, 2))
    phi_i = rng.integers(-3, 4, (3, 2, 2, 2, 2, 2))
    G_i = rng.integers(-3, 4, (2, 2))
    S_i = rng.integers(-3, 4, (2, 2, 2))
    pairs = (
        (decompose_population_pair_cross_spectra(jnp.asarray(K_i), jnp.asarray(I_i)),
         decompose_population_pair_cross_spectra(jnp.asarray(K_i, dtype=jnp.float32), jnp.asarray(I_i, dtype=jnp.float32))),
        (decompose_extracellular_power_4comp(jnp.asarray(phi_i)),
         decompose_extracellular_power_4comp(jnp.asarray(phi_i, dtype=jnp.float32))),
        (spectral_field_observation(jnp.asarray(G_i), jnp.asarray(G_i), jnp.asarray(S_i)),
         spectral_field_observation(jnp.asarray(G_i, dtype=jnp.float32), jnp.asarray(G_i, dtype=jnp.float32), jnp.asarray(S_i, dtype=jnp.float32))),
    )
    for got, want in pairs:
        for key in want:
            np.testing.assert_allclose(np.asarray(got[key]), np.asarray(want[key]), rtol=1e-5, atol=1e-6, err_msg=key)


# ---------------------------------------------------------------------------
# Pair cancellation labels
# ---------------------------------------------------------------------------


def test_classify_pair_cancellation_labels_and_nan_refusal():
    # Negative pair term although the coherent part is not negative: transfer dispersion.
    assert classify_pair_cancellation(-1.0, 2.0, -0.5, 0.9, 0.9) == "transfer_dispersion"
    assert classify_pair_cancellation(-1.0, 0.0, 0.0, -0.9, 0.9) == "transfer_dispersion"
    # Existing labels for a negative coherent part.
    assert classify_pair_cancellation(-2.0, -1.0, -3.0, 0.5, 0.5) == "quadrature_phase_interaction"
    assert classify_pair_cancellation(-2.0, -2.0, 0.1, -0.9, 0.8) == "opposite_projection_inphase_current"
    assert classify_pair_cancellation(-2.0, -2.0, 0.1, 0.9, -0.8) == "same_projection_antiphase_current"
    assert classify_pair_cancellation(-2.0, -2.0, 0.1, 0.9, 0.8) == "quadrature_phase_interaction"
    assert classify_pair_cancellation(0.0, 0.0, 0.0, 0.0, 0.0) == "positive"
    for position in range(5):
        args = [-1.0, -1.0, -1.0, 0.5, 0.5]
        args[position] = float("nan")
        with pytest.raises(ValueError, match="NaN"):
            classify_pair_cancellation(*args)


# ---------------------------------------------------------------------------
# NaN and overflow are not zero
# ---------------------------------------------------------------------------


def _closure_data():
    rng = np.random.default_rng(110)
    K = _cplx(rng, (3, 3, 2, 3))
    I4 = _cplx(rng, (6, 3, 3, 3)) + 2.0 * _cplx(rng, (6, 3, 1, 3))
    I3 = _cplx(rng, (6, 4, 3)) + 2.0 * _cplx(rng, (6, 1, 3))
    phi = _cplx(rng, (4, 2, 3, 2, 3, 2)) + 2.0 * _cplx(rng, (4, 1, 1, 2, 3, 1))
    return tuple(jnp.asarray(a) for a in (K, I4, I3, phi))


def test_nan_input_is_not_read_as_zero_under_jit():
    K, I4, I3, phi = _closure_data()
    nan = jnp.nan
    pair = jax.jit(decompose_population_pair_cross_spectra)(K, I4.at[0, 1, 0, 1].set(nan))
    for key in ("coherency", "src_cos", "src_cos_polarity_aligned"):
        got = np.asarray(pair[key])  # (F, Q, Q)
        assert np.all(np.isnan(got[1, 1, :])) and np.all(np.isnan(got[1, :, 1])), key
    assert np.isnan(float(pair["max_pair_rel_closure_err"]))
    assert np.isnan(float(pair["max_coh_disp_rel_closure_err"]))

    pair_k = jax.jit(decompose_population_pair_cross_spectra)(K.at[1, 0, 0, 2].set(nan), I4)
    proj = np.asarray(pair_k["proj_cos"])  # (C, F, Q, Q)
    assert np.all(np.isnan(proj[0, 2, 1, :])) and np.all(np.isnan(proj[0, 2, :, 1]))
    assert np.isnan(float(pair_k["max_pair_rel_closure_err"]))
    assert np.isnan(float(pair_k["max_coh_disp_rel_closure_err"]))

    endo = jax.jit(endogenous_cross_covariance_metrics)(I3.at[0, 1, 1].set(nan))
    for key in _ENDO_KEYS:
        assert np.isnan(float(endo[key][1])), key
    assert np.isnan(float(endo["max_rel_closure_err"]))

    four = jax.jit(decompose_extracellular_power_4comp)(phi.at[0, 0, 0, 0, 0, 0].set(nan))
    assert np.isnan(float(four["max_rel_closure_err"]))

    eye = jnp.eye(2, dtype=jnp.complex64)
    S = jnp.broadcast_to(jnp.diag(jnp.array([2.0, 1.0], dtype=jnp.complex64)), (2, 2, 2))
    obs = jax.jit(spectral_field_observation)(eye, eye, S.at[1, 0, 1].set(nan))
    assert np.isnan(float(obs["hermitian_rel_err"]))
    assert np.isnan(float(obs["psd_violation_rel"]))


def test_float32_overflow_gives_a_non_finite_closure_error():
    K, I4, I3, phi = _closure_data()
    big = 1e20
    c64 = jnp.complex64
    pair = decompose_population_pair_cross_spectra(jnp.asarray(K, c64), jnp.asarray(big * I4, c64))
    endo = endogenous_cross_covariance_metrics(jnp.asarray(big * I3, c64))
    four = decompose_extracellular_power_4comp(jnp.asarray(big * phi, c64))
    for name, err in (
        ("pair", pair["max_pair_rel_closure_err"]),
        ("dispersion", pair["max_coh_disp_rel_closure_err"]),
        ("endogenous", endo["max_rel_closure_err"]),
        ("four", four["max_rel_closure_err"]),
    ):
        assert not np.isfinite(float(err)), name


def test_gradients_finite_with_silent_cell_and_population_in_each_precision():
    for dtype, x64 in ((np.float32, False), (np.float64, True)):
        with jax.enable_x64(x64):
            K0, I0 = _gradient_cases()
            rng = np.random.default_rng(112)
            pol = jnp.array([1.0, -1.0, 0.5], dtype=dtype)
            I_pop = I0.copy()
            I_pop[:, 1] = 0.0
            I_cell = I0.copy()
            I_cell[:, 0, 0, :] = 0.0
            K_pop = K0.copy()
            K_pop[1] = 0.0

            def real(a, dtype=dtype):
                return jnp.asarray(a, dtype=dtype)

            for K, src in ((K0, I_pop), (K_pop, I0), (K0, I_cell)):
                x = (real(K.real), real(K.imag), real(src.real), real(src.imag))
                w = real(rng.standard_normal((3, 3)))

                def f(x, w=w):
                    out = decompose_population_pair_cross_spectra(x[0] + 1j * x[1], x[2] + 1j * x[3], pol)
                    return sum(jnp.sum(w * out[k][0]) for k in _PAIR_KEYS[:1] + _PAIR_KEYS[2:]) + jnp.sum(
                        out["proj_cos"][0, 0] * w
                    )

                assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.grad(f)(x)), (dtype, "pair")
            I3 = _cplx(rng, (6, 4, 3)) + _cplx(rng, (6, 1, 3))
            for silent in (None, 0):
                src = I3.copy()
                if silent is not None:
                    src[:, silent, :] = 0.0
                x = (real(src.real), real(src.imag))

                def g(x):
                    out = endogenous_cross_covariance_metrics(x[0] + 1j * x[1])
                    return sum(jnp.sum(out[k]) for k in _ENDO_KEYS)

                assert all(bool(jnp.all(jnp.isfinite(v))) for v in jax.grad(g)(x)), (dtype, "endogenous")


def test_cross_power_frac_at_complete_cancellation():
    rng = np.random.default_rng(113)
    base = _cplx(rng, (5, 1, 3))
    src = np.concatenate([base, -base], axis=1)  # two exactly antiphase cells
    src[:, :, 1] = 0.0  # silent frequency
    src[:, :, 2] = _cplx(rng, (5, 2, 1))[:, :, 0]  # independent cells
    out = endogenous_cross_covariance_metrics(jnp.asarray(src))
    cpf = np.asarray(out["cross_power_frac"])
    assert cpf[0] == -np.inf
    assert np.asarray(out["rho_endog"])[0] == pytest.approx(-1.0, abs=1e-6)
    assert cpf[1] == 0.0 and np.asarray(out["rho_endog"])[1] == 0.0
    assert np.isfinite(cpf[2])

    def loss(x):
        res = endogenous_cross_covariance_metrics(x[0] + 1j * x[1])
        return jnp.sum(res["rho_endog"]) + res["cross_power_frac"][1] + res["cross_power_frac"][2]

    grads = jax.grad(loss)((jnp.asarray(src.real), jnp.asarray(src.imag)))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)


# ---------------------------------------------------------------------------
# Closure errors must be shown to fail
# ---------------------------------------------------------------------------


def test_closure_errors_are_the_helper_of_the_returned_terms():
    K, I4, I3, phi = _closure_data()
    pair = decompose_population_pair_cross_spectra(K, I4)
    assert float(pair["max_pair_rel_closure_err"]) == float(
        fs._pair_closure_error(pair["P_total"], pair["P_pair"])
    )
    assert float(pair["max_coh_disp_rel_closure_err"]) == float(
        fs._dispersion_closure_error(pair["P_pair"], pair["P_coh"], pair["P_disp"], K, I4)
    )
    endo = endogenous_cross_covariance_metrics(I3)
    assert float(endo["max_rel_closure_err"]) == float(
        fs._endogenous_closure_error(endo["P_sum"], endo["P_auto"], endo["P_cross"], I3)
    )
    four = decompose_extracellular_power_4comp(phi)
    total = fs._four_comp_total_closure_error(
        four["P_total"],
        four["P_within_cell_same_comp"],
        four["P_within_cell_cross_comp"],
        four["P_within_pop_coherence"],
        four["P_cross_pop_coherence"],
    )
    within = fs._within_pop_closure_error(four["P_within_pop_coherence"], phi)
    assert float(four["max_rel_closure_err"]) == max(float(total), float(within))


def test_closure_helpers_fail_when_any_checked_term_is_wrong():
    K, I4, I3, phi = _closure_data()
    pair = decompose_population_pair_cross_spectra(K, I4)
    for key in ("P_total", "P_pair"):
        terms = {k: pair[k] for k in ("P_total", "P_pair")}
        terms[key] = 0.9 * terms[key]
        assert float(fs._pair_closure_error(terms["P_total"], terms["P_pair"])) > 1e-3, key
    for key in ("P_pair", "P_coh", "P_disp"):
        terms = {k: pair[k] for k in ("P_pair", "P_coh", "P_disp")}
        terms[key] = 0.9 * terms[key]
        err = fs._dispersion_closure_error(terms["P_pair"], terms["P_coh"], terms["P_disp"], K, I4)
        assert float(err) > 1e-3, key
    endo = endogenous_cross_covariance_metrics(I3)
    for key in ("P_sum", "P_auto", "P_cross"):
        terms = {k: endo[k] for k in ("P_sum", "P_auto", "P_cross")}
        terms[key] = 0.9 * terms[key]
        err = fs._endogenous_closure_error(terms["P_sum"], terms["P_auto"], terms["P_cross"], I3)
        assert float(err) > 1e-3, key
    # Terms wrong by one common factor agree with each other but not with the fields.
    err = fs._dispersion_closure_error(0.9 * pair["P_pair"], 0.9 * pair["P_coh"], 0.9 * pair["P_disp"], K, I4)
    assert float(err) > 1e-3
    err = fs._endogenous_closure_error(0.9 * endo["P_sum"], 0.9 * endo["P_auto"], 0.9 * endo["P_cross"], I3)
    assert float(err) > 1e-3
    four = decompose_extracellular_power_4comp(phi)
    names = (
        "P_total",
        "P_within_cell_same_comp",
        "P_within_cell_cross_comp",
        "P_within_pop_coherence",
        "P_cross_pop_coherence",
    )
    for key in names:
        terms = {k: four[k] for k in names}
        terms[key] = 0.9 * terms[key]
        assert float(fs._four_comp_total_closure_error(*(terms[k] for k in names))) > 1e-3, key
    assert float(fs._within_pop_closure_error(0.9 * four["P_within_pop_coherence"], phi)) > 1e-3


def test_public_closure_errors_return_the_helper_values(monkeypatch):
    K, I4, I3, phi = _closure_data()
    sentinel = lambda value: (lambda *args: jnp.asarray(value))  # noqa: E731
    monkeypatch.setattr(fs, "_pair_closure_error", sentinel(3.0))
    monkeypatch.setattr(fs, "_dispersion_closure_error", sentinel(4.0))
    monkeypatch.setattr(fs, "_endogenous_closure_error", sentinel(5.0))
    pair = decompose_population_pair_cross_spectra(K, I4)
    assert float(pair["max_pair_rel_closure_err"]) == 3.0
    assert float(pair["max_coh_disp_rel_closure_err"]) == 4.0
    assert float(endogenous_cross_covariance_metrics(I3)["max_rel_closure_err"]) == 5.0
    monkeypatch.setattr(fs, "_four_comp_total_closure_error", sentinel(8.0))
    monkeypatch.setattr(fs, "_within_pop_closure_error", sentinel(0.0))
    assert float(decompose_extracellular_power_4comp(phi)["max_rel_closure_err"]) == 8.0
    monkeypatch.setattr(fs, "_four_comp_total_closure_error", sentinel(0.0))
    monkeypatch.setattr(fs, "_within_pop_closure_error", sentinel(7.0))
    assert float(decompose_extracellular_power_4comp(phi)["max_rel_closure_err"]) == 7.0


# ---------------------------------------------------------------------------
# Integer promotion, weak populations, positive-semidefinite ratio
# ---------------------------------------------------------------------------


def test_int64_spectra_promote_to_float64_under_x64():
    with jax.enable_x64():
        rng = np.random.default_rng(114)
        K_i = rng.integers(-50, 51, (2, 3, 2, 2))
        I4_i = rng.integers(-50, 51, (4, 2, 3, 2))
        I3_i = rng.integers(-50, 51, (4, 3, 2))
        phi_i = rng.integers(-50, 51, (3, 2, 2, 2, 2, 2))
        G_i = rng.integers(-5, 6, (2, 2))
        S_i = rng.integers(-50, 51, (2, 2, 2))
        cases = (
            (decompose_population_pair_cross_spectra, (K_i, I4_i)),
            (endogenous_cross_covariance_metrics, (I3_i,)),
            (decompose_extracellular_power_4comp, (phi_i,)),
            (spectral_field_observation, (G_i, G_i, S_i)),
        )
        for fn, args in cases:
            got = fn(*(jnp.asarray(a, dtype=jnp.int64) for a in args))
            want = fn(*(jnp.asarray(a, dtype=jnp.float64) for a in args))
            for key in want:
                assert got[key].dtype == want[key].dtype, (fn.__name__, key)
                np.testing.assert_allclose(
                    np.asarray(got[key]), np.asarray(want[key]), rtol=1e-12, atol=1e-12, err_msg=key
                )


def _weak_pair_data(weak):
    rng = np.random.default_rng(111)
    sig = _cplx(rng, (6, 1, 3)).astype(np.complex64)
    I4 = np.zeros((6, 3, 2, 3), dtype=np.complex64)
    I4[:, 0] = _cplx(rng, (6, 2, 3))
    I4[:, 1] = weak * sig
    I4[:, 2] = -weak * sig
    K = _cplx(rng, (3, 2, 2, 3)).astype(np.complex64)
    return K, I4


def test_weak_coherent_populations_keep_their_cosines_in_float32():
    for weak in (1e-10, 1e-20):
        K, I4 = _weak_pair_data(weak)
        out = decompose_population_pair_cross_spectra(jnp.asarray(K), jnp.asarray(I4))
        np.testing.assert_allclose(np.asarray(out["src_cos"])[:, 1, 2], -1.0, atol=1e-5, err_msg=str(weak))
        np.testing.assert_allclose(np.asarray(out["src_cos"])[:, 2, 1], -1.0, atol=1e-5, err_msg=str(weak))
        np.testing.assert_allclose(np.asarray(out["coherency"])[:, 1, 2], 1.0, atol=1e-5, err_msg=str(weak))

        def f(x, K=K):
            res = decompose_population_pair_cross_spectra(jnp.asarray(K), x[0] + 1j * x[1])
            return jnp.sum(res["src_cos"]) + jnp.sum(res["coherency"])

        grads = jax.grad(f)((jnp.asarray(I4.real), jnp.asarray(I4.imag)))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads), weak


def test_weak_cell_keeps_its_msc_in_float32():
    rng = np.random.default_rng(115)
    sig = _cplx(rng, (6, 1, 3)).astype(np.complex64)
    for weak in (1e-10, 1e-20):
        src = sig * np.array([weak, 1.0, 0.5], dtype=np.float32)[None, :, None]
        out = endogenous_cross_covariance_metrics(jnp.asarray(src, dtype=jnp.complex64))
        np.testing.assert_allclose(np.asarray(out["msc"]), 1.0, atol=1e-5, err_msg=str(weak))

        def f(x):
            return jnp.sum(endogenous_cross_covariance_metrics(x[0] + 1j * x[1])["msc"])

        grads = jax.grad(f)((jnp.asarray(src.real), jnp.asarray(src.imag)))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads), weak


def test_tiny_transfer_keeps_projection_cosine_in_float32():
    rng = np.random.default_rng(116)
    K = _cplx(rng, (2, 2, 1, 3))
    K_bar = K.mean(axis=1)
    H = K_bar[0] * np.conj(K_bar[1])
    want = H.real / np.abs(H)  # (C, F)
    src = jnp.ones((2, 2, 2, 3), dtype=jnp.complex64)
    for scales in ((1.0, 1e-30), (1e-30, 1e-30), (1e-30, 1.0)):
        K_s = K * np.array(scales)[:, None, None, None]
        out = decompose_population_pair_cross_spectra(jnp.asarray(K_s, dtype=jnp.complex64), src)
        np.testing.assert_allclose(np.asarray(out["proj_cos"])[:, :, 0, 1], want, atol=1e-5, err_msg=str(scales))


def test_psd_violation_rel_is_the_worst_frequency_over_its_own_magnitude():
    eye = jnp.eye(2, dtype=jnp.complex64)
    # Frequency 0 is indefinite; frequency 1 is valid and 1e8 times stronger.
    S = jnp.stack([jnp.diag(jnp.array([2.0, -1.5])), 1e8 * jnp.diag(jnp.array([3.0, 1.0]))]).astype(jnp.complex64)
    out = spectral_field_observation(eye, eye, S)
    assert float(out["psd_violation_rel"]) == pytest.approx(0.75, rel=1e-5)
    # The most negative eigenvalue is larger in magnitude than the largest one.
    S = jnp.stack([jnp.diag(jnp.array([1.0, -3.0])), jnp.diag(jnp.array([5.0, 1.0]))]).astype(jnp.complex64)
    out = spectral_field_observation(eye, eye, S)
    assert float(out["psd_violation_rel"]) == pytest.approx(1.0, rel=1e-5)
    # The worst frequency is not the last one.
    S = jnp.stack([jnp.diag(jnp.array([4.0, -1.0])), jnp.diag(jnp.array([4.0, -0.5]))]).astype(jnp.complex64)
    assert float(spectral_field_observation(eye, eye, S)["psd_violation_rel"]) == pytest.approx(0.25, rel=1e-5)


# ---------------------------------------------------------------------------
# Index dtypes, sign of the coupling, Kirchhoff on low precision, pinned diagnostics
# ---------------------------------------------------------------------------


def test_coupling_small_integer_index_dtypes_do_not_wrap():
    e = jnp.arange(600.0).reshape(300, 2)
    gL = jnp.array([1.0])
    jitted = jax.jit(planar_ephaptic_coupling_matrix)
    for idx in (np.array([200], np.uint8), np.array([5], np.int8), np.array([100], np.int8)):
        want = planar_ephaptic_coupling_matrix(e, np.array([int(idx[0])], np.int32), gL, 1.0)
        np.testing.assert_allclose(np.asarray(want)[0], np.asarray(e)[int(idx[0])])
        np.testing.assert_array_equal(np.asarray(planar_ephaptic_coupling_matrix(e, idx, gL, 1.0)), np.asarray(want))
        np.testing.assert_array_equal(np.asarray(jitted(e, idx, gL, 1.0)), np.asarray(want))
    # A list that holds a traced index is traced as a whole.
    two = jnp.array([1.0, 1.0])
    mixed = jax.jit(lambda i: planar_ephaptic_coupling_matrix(e, [i, 5], two, 1.0))
    np.testing.assert_array_equal(np.asarray(mixed(200)), np.asarray(e)[[200, 5]])
    assert np.all(np.isnan(np.asarray(mixed(300))[0]))
    for bad in (np.array([300], np.int16), np.array([300], np.int32), np.array([2**32], np.int64)):
        with pytest.raises(ValueError, match="obs_index"):
            planar_ephaptic_coupling_matrix(e, bad, gL, 1.0)
    with jax.enable_x64():
        with pytest.raises(ValueError, match="obs_index"):
            planar_ephaptic_coupling_matrix(e, np.array([2**32], np.int64), gL, 1.0)


def test_coupling_sign_for_a_positive_source_below_and_above_the_slab():
    slab = jnp.array([[-300.0, -100.0]])
    gL = jnp.array([10.0])
    for z_src, sign in ((-500.0, -1.0), (0.0, 1.0)):
        e = planar_ephaptic_field_operator(jnp.array([z_src]), 100.0, slab)
        C = planar_ephaptic_coupling_matrix(e, jnp.array([0]), gL, 0.12)
        assert sign * float(C[0, 0]) > 0.0, z_src


def test_coupling_traced_rows_for_nan_and_non_finite_gains():
    f = jax.jit(planar_ephaptic_coupling_matrix)
    e = jnp.ones((3, 2))
    idx = jnp.array([0, 1])
    out = np.asarray(f(e, idx, jnp.array([1.0, jnp.nan]), 0.12))
    assert np.all(np.isfinite(out[0])) and np.all(np.isnan(out[1]))
    out = np.asarray(f(e, idx, jnp.array([1.0, jnp.inf]), 0.12))
    assert np.all(np.isinf(out[1]))


def test_kirchhoff_refuses_complex_weights_and_bad_static_tol_for_traced_weights():
    with pytest.raises(ValueError, match="real"):
        kirchhoff_planar_source_matrix(np.array([[1.0 + 0j, -1.0 + 0j]]))
    with pytest.raises(ValueError, match="real"):
        jax.jit(kirchhoff_planar_source_matrix)(jnp.array([[1.0 + 0j, -1.0 + 0j]]))
    w = jnp.array([[1.0, -1.0]])
    for bad in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="tol"):
            jax.jit(lambda x, bad=bad: kirchhoff_planar_source_matrix(x, tol=bad))(w)


def test_kirchhoff_low_precision_never_passes_a_row_that_does_not_conserve():
    ones = np.ones((1, 256), dtype=np.float16)
    with pytest.raises(ValueError, match="Kirchhoff conservation violated"):
        kirchhoff_planar_source_matrix(ones)
    assert bool(jnp.all(jnp.isnan(jax.jit(kirchhoff_planar_source_matrix)(jnp.asarray(ones)))))
    row = np.array([[1.0, -1.0] * 128], dtype=np.float16)
    assert kirchhoff_planar_source_matrix(row).shape == (1, 256)
    np.testing.assert_array_equal(np.asarray(jax.jit(kirchhoff_planar_source_matrix)(jnp.asarray(row))), row)


def test_kirchhoff_traced_rows_use_the_rounding_allowance_and_tol():
    f = jax.jit(kirchhoff_planar_source_matrix)
    # Relative error 2.5e-7: above eps (1.2e-7) and below the allowance 4 * 3 * eps (1.4e-6).
    near = jnp.array([[1.0, -0.5, -0.4999995]], dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(f(near))))
    off = jnp.array([[1.0, -0.9]])  # relative error 0.0526
    assert bool(jnp.all(jnp.isnan(jax.jit(lambda x: kirchhoff_planar_source_matrix(x, tol=1e-3))(off))))
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda x: kirchhoff_planar_source_matrix(x, tol=0.1))(off)), np.asarray(off)
    )
    assert bool(jnp.all(jnp.isnan(f(off, 1e-3))))  # traced tol
    assert bool(jnp.all(jnp.isfinite(f(off, 0.1))))


def test_diagnostics_pinned_reciprocity_and_norms():
    # G - G.T = [[0, 2], [-2, 0]]: ||.||_F = sqrt(8); ||G||_F = sqrt(6).
    G = np.array([[1.0, 2.0], [0.0, 1.0]])
    # Column sums of |M| are 4 and 6, row sums 3 and 7.
    M = np.array([[1.0, -2.0], [3.0, 4.0]])
    out = ephaptic_operator_diagnostics(np.zeros((2, 2)), M, potential_matrix=G)
    assert out["potential_reciprocity_rel_err"] == pytest.approx(math.sqrt(8.0 / 6.0), rel=1e-12)
    assert out["l1_norm"] == pytest.approx(6.0, rel=1e-12)
    assert out["linf_norm"] == pytest.approx(7.0, rel=1e-12)


# ---------------------------------------------------------------------------
# One argument traced, the others fixed
# ---------------------------------------------------------------------------


def _partial_trace_cases():
    rng = np.random.default_rng(117)

    def c64(*shape):
        return jnp.asarray(_cplx(rng, shape), dtype=jnp.complex64)

    z, r, sig = jnp.array([0.0, -500.0]), jnp.array(50.0), jnp.array(0.3)
    return {
        "disc": (disc_on_axis_potential_v, (jnp.array([10.0, 20.0]), r, jnp.array(1.0), sig)),
        "slab": (
            slab_mean_axial_field_mv_per_mm,
            (jnp.array(-500.0), r, jnp.array(-300.0), jnp.array(-100.0), jnp.array(1.0), sig),
        ),
        "potential_matrix": (disc_potential_matrix, (z, r, jnp.array([50.0, 60.0]), sig)),
        "field_operator": (planar_ephaptic_field_operator, (z, r, jnp.array([[-300.0, -100.0]]), sig)),
        "kirchhoff": (kirchhoff_planar_source_matrix, (jnp.array([[1.0, -1.0]]), jnp.array(1e-6))),
        "coupling": (
            planar_ephaptic_coupling_matrix,
            (
                jnp.ones((3, 2)),
                jnp.array([0, 2]),
                jnp.array([1.0, 2.0]),
                jnp.array([0.1, 0.2]),
                jnp.array([1.0, 0.5]),
                jnp.array([[1.0, 0.5], [0.0, 1.0]]),
            ),
        ),
        "four_components": (decompose_extracellular_power_4comp, (c64(3, 2, 2, 2, 2, 2),)),
        "pair": (
            decompose_population_pair_cross_spectra,
            (c64(2, 2, 2, 3), c64(3, 2, 2, 3), jnp.array([1.0, -1.0])),
        ),
        "endogenous": (endogenous_cross_covariance_metrics, (c64(3, 2, 2),)),
        "observation": (spectral_field_observation, (c64(2, 2), c64(2, 2), c64(3, 2, 2))),
    }


@pytest.mark.parametrize("name", list(_partial_trace_cases()))
def test_fixed_arguments_are_accepted_inside_jit(name):
    """Fixed arrays beside a traced one, for example a fixed transfer and a varying source."""
    fn, args = _partial_trace_cases()[name]
    want = jax.tree_util.tree_leaves(fn(*args))
    for traced in (None, *range(len(args))):

        def g(x, traced=traced):
            return fn(*(x if i == traced else a for i, a in enumerate(args)))

        got = jax.tree_util.tree_leaves(jax.jit(g)(args[traced or 0]))
        for a, b in zip(got, want, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-5, err_msg=str(traced))


def test_fixed_arguments_are_still_checked_inside_jit():
    e, idx, gL = jnp.ones((3, 2)), jnp.array([0, 1]), jnp.array([1.0, -1.0])
    with pytest.raises(ValueError, match="gL_nS"):
        jax.jit(lambda x: planar_ephaptic_coupling_matrix(x, idx, gL, 0.1))(e)
    # The fixed arrays are built outside: a slice or jnp.array inside the function is traced.
    z, slab, lo, hi = jnp.array([0.0]), jnp.array([[1.0, 0.0]]), jnp.array([1.0]), jnp.array([0.0])
    with pytest.raises(ValueError, match="slab_hi_um"):
        jax.jit(lambda s: planar_ephaptic_field_operator(z, 50.0, slab, s))(0.3)
    with pytest.raises(ValueError, match="slab_hi_um"):
        jax.jit(lambda s: slab_mean_axial_field_mv_per_mm(z, 50.0, lo, hi, 1.0, s))(0.3)
    K = jnp.full((2, 2, 1, 1), jnp.nan, dtype=jnp.complex64)
    with pytest.raises(ValueError, match="K_transfer must be finite"):
        jax.jit(lambda s: decompose_population_pair_cross_spectra(K, s))(jnp.ones((1, 2, 2, 1), dtype=jnp.complex64))


# ---------------------------------------------------------------------------
# Low-precision floats, integer index dtypes, exact cancellation, the cell-by-cell matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jitted", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_low_precision_floats_are_computed_in_float32(dtype, jitted):
    def low(v):
        return jnp.asarray(v, dtype=dtype)

    def rounded(v):  # the inputs as the low-precision type holds them, in float32
        return jnp.asarray(low(v), dtype=jnp.float32)

    def exact(v):
        return jnp.asarray(v, dtype=jnp.float32)

    z, slab = [0.0, -500.0], [[-300.0, -100.0]]
    cases = (
        (disc_on_axis_potential_v, (10.0, 50.0, 1.0, 0.3), 8.70e-9),
        (slab_mean_axial_field_mv_per_mm, (-500.0, 50.0, -300.0, -100.0, 1.0, 0.3), -3.23e-6),
        (disc_potential_matrix, (z, 50.0, [10.0, 20.0], 0.3), None),
        (planar_ephaptic_field_operator, (z, 50.0, slab, 0.3), 8.13e-6),
    )
    tol = 3e-3 if dtype == jnp.float16 else 1.5e-2
    for fn, args, headline in cases:
        run = jax.jit(fn) if jitted else fn
        got = run(*(low(a) for a in args))
        assert got.dtype == jnp.float32, fn.__name__
        # Same values as float32 arithmetic on the rounded inputs, and close to the unrounded ones.
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(fn(*(rounded(a) for a in args))), rtol=1e-6, err_msg=fn.__name__
        )
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(fn(*(exact(a) for a in args))), rtol=tol, err_msg=fn.__name__
        )
        if headline is not None:
            assert float(np.ravel(np.asarray(got))[0]) == pytest.approx(headline, rel=5e-3), fn.__name__


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_integer_inputs_are_computed_in_float32(dtype, x64):
    with jax.enable_x64(x64):

        def ints(*values):
            return tuple(np.asarray(v, dtype) for v in values)

        def floats(*values):
            return tuple(np.asarray(v, np.float32) for v in values)

        for fn, values in (
            (disc_on_axis_potential_v, (10, 50, 1, 1)),
            (slab_mean_axial_field_mv_per_mm, (-500, 50, -300, -100, 1, 1)),
            (disc_potential_matrix, ([0, -500], 50, [10, 20], 1)),
            (planar_ephaptic_field_operator, ([0, -500], 50, [[-300, -100]], 1)),
        ):
            got = fn(*ints(*values))
            assert got.dtype == jnp.float32, fn.__name__
            np.testing.assert_allclose(np.asarray(got), np.asarray(fn(*floats(*values))), rtol=1e-6, err_msg=fn.__name__)


_INTEGER_DTYPES = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("dtype", _INTEGER_DTYPES)
def test_obs_index_accepts_every_integer_dtype(dtype, x64):
    with jax.enable_x64(x64):
        e, gL = jnp.arange(12.0).reshape(6, 2), jnp.array([1.0, 2.0])
        want = np.asarray(gL)[:, None] * 0.1 * np.asarray(e)[[1, 5]]
        idx = np.array([1, 5], dtype)
        jitted = jax.jit(lambda i: planar_ephaptic_coupling_matrix(e, i, gL, 0.1))
        for got in (
            planar_ephaptic_coupling_matrix(e, idx, gL, 0.1),
            planar_ephaptic_coupling_matrix(e, jnp.asarray(idx), gL, 0.1),
            jitted(idx),
            jitted(jnp.asarray(idx)),
            jax.jit(lambda: planar_ephaptic_coupling_matrix(e, idx, gL, 0.1))(),
        ):
            np.testing.assert_allclose(np.asarray(got), want, rtol=1e-6)


@pytest.mark.parametrize("x64", [False, True])
def test_complete_cancellation_gives_minus_inf_for_integer_valued_cells(x64):
    """300 frequencies, each with four integer-valued cells that cancel in every taper."""
    rng = np.random.default_rng(3003)
    K, F = 3, 300
    cells = rng.integers(-60, 61, (K, 3, F)) + 1j * rng.integers(-60, 61, (K, 3, F))
    cells = cells * rng.integers(1, 1000, (1, 1, F))  # peaks that no power of two divides exactly
    src = np.concatenate([cells, -cells.sum(axis=1, keepdims=True)], axis=1)
    with jax.enable_x64(x64):
        out = endogenous_cross_covariance_metrics(jnp.asarray(src))
        P_sum, P_auto = np.asarray(out["P_sum"]), np.asarray(out["P_auto"])
        frac = np.asarray(out["cross_power_frac"])
        assert np.all(P_auto > 0.0) and np.all(P_sum == 0.0)
        assert np.all(frac == -np.inf), int(np.sum(frac != -np.inf))
        np.testing.assert_allclose(np.asarray(out["rho_endog"]), -1.0 / 3.0, atol=1e-6)  # -P_auto / ((M - 1) P_auto)


def test_normalization_survives_extreme_and_non_power_of_two_peaks():
    rng = np.random.default_rng(3004)
    base = _cplx(rng, (5, 4, 3))
    info = np.finfo(np.float32)

    def metrics(scale):
        src = jnp.asarray(np.asarray(base.real * scale, np.float32) + 1j * np.asarray(base.imag * scale, np.float32))
        out = endogenous_cross_covariance_metrics(src)
        return {k: np.asarray(out[k], dtype=np.float64) for k in _ENDO_KEYS}

    unit = metrics(1.0)
    for scale in (3.7, 1e-3 / 7, 1e-30, float(info.max) / 32):
        for key, got in metrics(scale).items():
            np.testing.assert_allclose(got, unit[key], atol=2e-5, err_msg=(key, scale))
    for key, got in metrics(float(info.tiny) * 1e-3).items():  # subnormal peak: finite and in range
        assert np.all(np.isfinite(got)), key
    for key in _ENDO_KEYS:
        assert np.all(np.asarray(endogenous_cross_covariance_metrics(jnp.zeros((5, 4, 3)))[key]) == 0.0), key
    nan_in = jnp.asarray(base, dtype=jnp.complex64).at[0, 1, 1].set(jnp.nan)
    out = jax.jit(endogenous_cross_covariance_metrics)(nan_in)
    for key in _ENDO_KEYS:
        got = np.asarray(out[key])
        assert np.isnan(got[1]) and np.all(np.isfinite(got[[0, 2]])), key


def test_endogenous_metrics_build_the_cell_by_cell_matrix_where_it_is_used(monkeypatch):
    calls = []
    original = jnp.einsum

    def counting(subscripts, *operands, **kwargs):
        calls.append(subscripts)
        return original(subscripts, *operands, **kwargs)

    monkeypatch.setattr(jnp, "einsum", counting)
    endogenous_cross_covariance_metrics(jnp.asarray(_cplx(np.random.default_rng(3005), (4, 3, 5)), dtype=jnp.complex64))
    # One for the closure error (raw spectra) and one for msc (spectra divided by each cell's peak).
    assert calls.count("kmf,knf->fmn") == 2, calls


def test_kirchhoff_traced_rows_with_an_infinite_entry_become_nan():
    f = jax.jit(kirchhoff_planar_source_matrix)
    inf = jnp.inf
    rows = jnp.array([[inf, 1.0], [-inf, 1.0], [inf, -inf], [1.0, -1.0]])
    for out in (f(rows), f(rows, 1e-3), f(rows, 0.5)):
        out = np.asarray(out)
        assert np.all(np.isnan(out[:3])), out
        np.testing.assert_array_equal(out[3], [1.0, -1.0])


# ---------------------------------------------------------------------------
# A fixed argument gets the same check inside jit as eagerly, whatever its type
# ---------------------------------------------------------------------------


def _with(values, index, value):
    out = np.array(values)
    out[index] = value
    return out


def _fixed_argument_cases():
    """``name -> (function, valid arguments, [(argument, bad value, message[, traced argument])])``.

    The traced argument defaults to the next one; ``None`` traces nothing but a dummy.
    """
    rng = np.random.default_rng(404)
    nan, inf = float("nan"), float("inf")

    def cplx(*shape):
        return jnp.asarray(_cplx(rng, shape))

    z = jnp.asarray([0.0, -500.0])
    r, sig, slab = jnp.asarray(50.0), jnp.asarray(0.3), jnp.asarray([[-300.0, -100.0]])
    w = np.array([[1.0, -0.6, -0.4]])
    phi, K, I4, I3 = cplx(3, 2, 2, 2, 2, 2), cplx(2, 2, 2, 3), cplx(3, 2, 2, 3), cplx(3, 2, 2)
    G, B, S = cplx(2, 2), cplx(2, 2), cplx(3, 2, 2)
    complex_w = np.array([[1.0 + 0j, -0.6 + 0j, -0.4 + 0j]])
    return {
        "disc": (
            disc_on_axis_potential_v,
            (jnp.asarray([10.0, 20.0]), r, jnp.asarray(1.0), sig),
            [
                (0, [10.0, nan], "delta_um"),
                (1, -5.0, "radius_um"),
                (1, 0.0, "radius_um"),
                (2, inf, "current_pA"),
                (3, 0.0, "sigma_s_per_m"),
                (3, -1.0, "sigma_s_per_m"),
            ],
        ),
        "slab": (
            slab_mean_axial_field_mv_per_mm,
            (jnp.asarray(-500.0), r, jnp.asarray(-300.0), jnp.asarray(-100.0), jnp.asarray(1.0), sig),
            [
                (0, nan, "z_disc_um"),
                (1, -5.0, "radius_um"),
                (2, inf, "slab_lo_um"),
                (3, -400.0, "slab_hi_um"),
                (4, nan, "current_pA"),
                (5, -1.0, "sigma_s_per_m"),
            ],
        ),
        "potential_matrix": (
            disc_potential_matrix,
            (z, r, jnp.asarray([50.0, 60.0]), sig),
            [
                (0, [nan, -500.0], "source_z_um"),
                (0, [nan, -500.0], "source_z_um", 2),
                (1, -5.0, "radius_um"),
                (2, [50.0, inf], "obs_z_um"),
                (2, [50.0, inf], "obs_z_um", 0),
                (3, 0.0, "sigma_s_per_m"),
            ],
        ),
        "field_operator": (
            planar_ephaptic_field_operator,
            (z, r, slab, sig),
            [
                (0, [0.0, nan], "source_z_um"),
                (0, [0.0, nan], "source_z_um", 2),
                (1, -5.0, "radius_um"),
                (1, -5.0, "radius_um", 0),
                (2, [[-300.0, nan]], "obs_slabs_um"),
                (2, [[-100.0, -300.0]], "slab_hi_um"),
                (3, 0.0, "sigma_s_per_m"),
            ],
        ),
        "kirchhoff": (
            kirchhoff_planar_source_matrix,
            (jnp.asarray(w), jnp.asarray(1e-6)),
            [
                (0, _with(w, (0, 1), inf), "finite"),
                (0, complex_w, "real"),
                (0, [1.0, -1.0], "2D"),
                (0, [[1.0, -0.5, -0.4]], "Kirchhoff conservation violated", None),
                (1, -1.0, "tol", 0),
                (1, nan, "tol", 0),
                (1, inf, "tol", 0),
            ],
        ),
        "coupling": (
            planar_ephaptic_coupling_matrix,
            (
                jnp.ones((3, 2)),
                jnp.asarray([0, 2]),
                jnp.asarray([1.0, 2.0]),
                jnp.asarray([0.1, 0.2]),
                jnp.asarray([1.0, 0.5]),
                jnp.asarray([[1.0, 0.5], [0.0, 1.0]]),
            ),
            [
                (0, [[1.0, 1.0], [nan, 1.0], [1.0, 1.0]], "field_op"),
                (1, [0, 3], "obs_index"),
                (1, [0.0, 1.0], "obs_index"),
                (2, [1.0, -1.0], "gL_nS"),
                (3, [0.1, nan], "k_eph_mm"),
                (3, nan, "k_eph_mm"),
                (4, [1.0, inf], "alpha"),
                (5, [[1.0, nan], [0.0, 1.0]], "local_mask"),
            ],
        ),
        "four_components": (decompose_extracellular_power_4comp, (phi,), [(0, _with(phi, (0,) * 6, nan), "phi_contrib")]),
        "pair": (
            decompose_population_pair_cross_spectra,
            (K, I4, jnp.asarray([1.0, -1.0])),
            [
                (0, _with(K, (0, 0, 0, 0), nan), "K_transfer"),
                (1, _with(I4, (0, 0, 0, 0), nan), "I_spectra"),
                (2, [1.0, nan], "polarity"),
            ],
        ),
        "endogenous": (endogenous_cross_covariance_metrics, (I3,), [(0, _with(I3, (0, 0, 0), nan), "I_spectra")]),
        "observation": (
            spectral_field_observation,
            (G, B, S),
            [
                (0, _with(G, (0, 0), nan), "G_sigma"),
                (1, _with(B, (0, 0), nan), "B"),
                (2, _with(S, (0, 0, 0), nan), "S_I"),
            ],
        ),
    }


def _forms(value):
    """The value as a Python scalar or list, a NumPy array and a JAX array."""
    arr = np.asarray(value)
    return {"python": arr.tolist(), "numpy": arr, "jax": jnp.asarray(arr)}


_BAD_FIXED = [
    (name, i, form)
    for name, (_, _, bads) in _fixed_argument_cases().items()
    for i in range(len(bads))
    for form in ("python", "numpy", "jax")
]


@pytest.mark.parametrize("inside_jit", [False, True])
@pytest.mark.parametrize(("name", "which", "form"), _BAD_FIXED)
def test_a_bad_fixed_argument_raises_inside_jit_as_it_does_eagerly(name, which, form, inside_jit):
    fn, args, bads = _fixed_argument_cases()[name]
    bad = bads[which]
    index, value, message = bad[:3]
    traced = bad[3] if len(bad) > 3 else (index + 1) % len(args) if len(args) > 1 else None
    call = list(args)
    call[index] = _forms(value)[form]
    if not inside_jit:
        with pytest.raises(ValueError, match=message):
            fn(*call)
        return
    if traced is None:
        with pytest.raises(ValueError, match=message):
            jax.jit(lambda dummy: fn(*call))(0.0)
        return

    def run(x):
        return fn(*(x if i == traced else a for i, a in enumerate(call)))

    with pytest.raises(ValueError, match=message):
        jax.jit(run)(args[traced])


_GOOD_FIXED = [
    (name, traced, form)
    for name, (_, args, _) in _fixed_argument_cases().items()
    for traced in range(len(args))
    for form in ("python", "numpy", "jax")
]


@pytest.mark.parametrize(("name", "traced", "form"), _GOOD_FIXED)
def test_good_fixed_arguments_of_any_type_match_the_all_traced_result(name, traced, form):
    fn, args, _ = _fixed_argument_cases()[name]
    want = jax.tree_util.tree_leaves(jax.jit(fn)(*args))
    fixed = [_forms(a)[form] for a in args]

    def run(x):
        return fn(*(x if i == traced else a for i, a in enumerate(fixed)))

    got = jax.tree_util.tree_leaves(jax.jit(run)(args[traced]))
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        scale = float(np.nanmax(np.abs(np.asarray(b)), initial=0.0))  # entries that cancel have no useful relative error
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5 * scale, equal_nan=True)


_TWO_DEVICES = """
import jax, jax.numpy as jnp, numpy as np
from jaxfne.fields import ephaptic as E

first, second = jax.devices("cpu")
on = lambda values, device: jax.device_put(jnp.asarray(values), device)
z, obs, slab = [0.0, -500.0], [50.0, 60.0], [[-300.0, -100.0]]
cases = {
    "matrix": (z, [obs], lambda src, o, s: E.disc_potential_matrix(src, 50.0, o, s)),
    "slab": (-500.0, [-300.0, -100.0], lambda src, lo, hi, s: E.slab_mean_axial_field_mv_per_mm(src, 50.0, lo, hi, 1.0, s)),
    "operator": (z, [slab], lambda src, o, s: E.planar_ephaptic_field_operator(src, 50.0, o, s)),
}
for name, (source, others, run) in cases.items():
    fixed = [on(o, first) for o in others]  # built outside the jitted function
    results = []
    for device in (second, first):
        src = on(source, device)
        results.append(np.asarray(jax.jit(lambda s: run(src, *fixed, s))(0.3)))
    np.testing.assert_array_equal(*results, err_msg=name)
print("ok")
"""


def test_fixed_arrays_on_two_devices_run_inside_jit():
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    done = subprocess.run([sys.executable, "-c", _TWO_DEVICES], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr[-2000:]


def test_a_list_holding_a_tracer_is_traced_as_a_whole():
    e = jnp.ones((3, 2))
    two = jnp.array([1.0, 1.0])
    out = jax.jit(lambda i: planar_ephaptic_coupling_matrix(e, [i, 1], two, 1.0))(5)
    assert np.all(np.isnan(np.asarray(out)[0])) and np.all(np.isfinite(np.asarray(out)[1]))


def test_complex_polarity_is_rejected():
    K = jnp.ones((2, 1, 1, 1), dtype=jnp.complex64)
    I_sp = jnp.ones((2, 2, 1, 1), dtype=jnp.complex64)
    bad_pol = np.array([1.0 + 0.5j, -1.0], dtype=np.complex64)
    with pytest.raises(ValueError, match="polarity"):
        decompose_population_pair_cross_spectra(K, I_sp, polarity=bad_pol)
    with pytest.raises(ValueError, match="polarity"):
        jax.jit(lambda src: decompose_population_pair_cross_spectra(K, src, polarity=bad_pol))(I_sp)
    with pytest.raises(ValueError, match="polarity"):
        jax.jit(decompose_population_pair_cross_spectra)(K, I_sp, bad_pol)


def test_classify_pair_cancellation_rejects_nonfinite_and_bool():
    for bad in (float("inf"), float("-inf"), 10**400, -(10**400)):
        for position in range(5):
            args = [-1.0, -1.0, -1.0, 0.5, 0.5]
            args[position] = bad
            with pytest.raises(ValueError, match="finite"):
                classify_pair_cancellation(*args)
    with pytest.raises(ValueError, match="finite"):
        classify_pair_cancellation(-1.0, float("inf"), float("-inf"), 0.5, 0.5)
    for bad_bool in (True, False, np.bool_(True), np.array(False), jnp.asarray(True)):
        for position in range(5):
            args = [-1.0, -1.0, -1.0, 0.5, 0.5]
            args[position] = bad_bool
            with pytest.raises(ValueError, match="bool"):
                classify_pair_cancellation(*args)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_field_spectral_promotes_low_precision_floats_to_float32(dtype):
    rng = np.random.default_rng(505)

    def low(a):
        return jnp.asarray(a, dtype=dtype)

    phi = low(rng.uniform(-300.0, 300.0, (3, 2, 2, 2, 2, 2)))
    out4 = decompose_extracellular_power_4comp(phi)
    assert out4["P_total"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out4["P_total"])))
    want4 = decompose_extracellular_power_4comp(phi.astype(jnp.float32))
    np.testing.assert_allclose(np.asarray(out4["P_total"]), np.asarray(want4["P_total"]), rtol=1e-5)

    K = low(rng.standard_normal((2, 2, 2, 3)))
    I4 = low(rng.standard_normal((3, 2, 2, 3)))
    out_pair = decompose_population_pair_cross_spectra(K, I4)
    assert out_pair["P_total"].dtype == jnp.float32
    assert out_pair["H_pq"].dtype == jnp.float32

    I3 = low(rng.uniform(-300.0, 300.0, (3, 3, 2)))
    out_endo = endogenous_cross_covariance_metrics(I3)
    assert out_endo["P_sum"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out_endo["P_sum"])))

    G = low(rng.standard_normal((2, 2)))
    B = low(rng.standard_normal((2, 2)))
    S = low(rng.standard_normal((2, 2, 2)))
    out_obs = spectral_field_observation(G, B, S)
    assert out_obs["P_phi"].dtype == jnp.float32
    assert out_obs["S_phi"].dtype == jnp.complex64

    layers = jnp.ones((1, 2), dtype=jnp.float32)
    bands = jnp.ones((1, 2), dtype=jnp.float32)
    out_ratio = fs.cross_to_self_power_ratio(phi, layers, bands)
    assert out_ratio["M"].dtype == jnp.float32
    assert out_ratio["P_self"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(out_ratio["P_self"])))
