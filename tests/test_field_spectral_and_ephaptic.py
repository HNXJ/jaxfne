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
)
from jaxfne.fields.ephaptic import (
    disc_on_axis_potential_v,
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
