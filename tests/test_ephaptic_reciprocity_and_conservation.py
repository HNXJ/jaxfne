"""Analytical, reciprocity, conservation, and calibration tests for O-0518-FIELD."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, special

from jaxfne.fields import (
    density_conservation_scale,
    disc_averaged_potential_matrix,
    disc_averaged_potential_v,
    disc_on_axis_potential_v,
    disc_potential_matrix,
    ephaptic_operator_diagnostics,
    finite_coherence_ephaptic_calibration,
    planar_ephaptic_field_operator,
)


def _overlap_scipy_ref_v(delta_um: float, r1_um: float, r2_um: float, current_pA: float = 1.0, sigma: float = 0.3) -> float:
    """Independent SciPy adaptive-quadrature reference of the 2D circle-circle overlap integral."""
    r1 = r1_um * 1e-6
    r2 = r2_um * 1e-6
    d = abs(delta_um) * 1e-6
    if r1 < r2:
        r1, r2 = r2, r1

    def overlap_area(s: float) -> float:
        if s <= r1 - r2:
            return math.pi * r2 * r2
        if s >= r1 + r2:
            return 0.0
        a1 = math.acos(max(-1.0, min(1.0, (r1 * r1 + s * s - r2 * r2) / (2.0 * r1 * s))))
        a2 = math.acos(max(-1.0, min(1.0, (r2 * r2 + s * s - r1 * r1) / (2.0 * r2 * s))))
        tri = 0.5 * math.sqrt(max(0.0, (-s + r1 + r2) * (s + r1 - r2) * (s - r1 + r2) * (s + r1 + r2)))
        return r1 * r1 * a1 + r2 * r2 * a2 - tri

    pts = [r1 - r2] if r1 > r2 else []
    val, _ = integrate.quad(
        lambda s: 2.0 * math.pi * s * overlap_area(s) / math.sqrt(s * s + d * d),
        0.0,
        r1 + r2,
        points=pts,
        limit=200,
        epsabs=1e-30,
        epsrel=1e-13,
    )
    return (current_pA * 1e-12) * val / (4.0 * math.pi * sigma * (math.pi * r1 * r1) * (math.pi * r2 * r2))


def _hankel_reference_v(delta_um: float, r1_um: float, r2_um: float, current_pA: float = 1.0, sigma: float = 0.3) -> float:
    """Independent Hankel-transform reference for two coaxial uniform thin discs (d > 0):
    G_avg(d, R1, R2) = (I / (pi * sigma * R1 * R2)) * int_0^inf [J1(k R1) J1(k R2) / k^2] exp(-k |d|) dk.
    """
    r1 = r1_um * 1e-6
    r2 = r2_um * 1e-6
    d = abs(delta_um) * 1e-6
    scale = max(r1, r2)
    u1, u2, ud = r1 / scale, r2 / scale, d / scale

    def integrand(k: float) -> float:
        if k == 0.0:
            return 0.25 * u1 * u2
        return (special.j1(k * u1) * special.j1(k * u2) / (k * k)) * math.exp(-k * ud)

    val, _ = integrate.quad(integrand, 0.0, np.inf, limit=400, epsabs=1e-14, epsrel=1e-12)
    return (current_pA * 1e-12) / (math.pi * sigma * scale * u1 * u2) * val


def test_disc_averaged_reciprocity_and_limits_f64():
    with jax.enable_x64():
        # Reciprocity for unequal radii
        for d, r1, r2 in [(0.0, 35.0, 180.0), (50.0, 40.0, 120.0), (200.0, 25.0, 250.0), (-75.0, 90.0, 15.0)]:
            g12 = float(disc_averaged_potential_v(d, r1, r2, current_pA=1.0, sigma_s_per_m=0.3))
            g21 = float(disc_averaged_potential_v(-d, r2, r1, current_pA=1.0, sigma_s_per_m=0.3))
            assert abs(g12 - g21) / max(abs(g12), 1e-30) < 1e-14

        # Exact coplanar self-resistance: 4 I / (3 pi^2 sigma R)
        R, cur, sig = 75.0, 2.5, 0.33
        expected_self = (4.0 * cur * 1e-12) / (3.0 * (math.pi ** 2) * sig * (R * 1e-6))
        got_self = float(disc_averaged_potential_v(0.0, R, R, current_pA=cur, sigma_s_per_m=sig))
        np.testing.assert_allclose(got_self, expected_self, rtol=1e-14, atol=0.0)

        # Point-receiver limit matches on-axis disc potential
        r_src = 120.0
        for d in [0.0, 40.0, 200.0]:
            got_pt = float(disc_averaged_potential_v(d, r_src, 1e-4 * r_src, current_pA=1.0, sigma_s_per_m=0.3))
            want_ax = float(disc_on_axis_potential_v(d, r_src, current_pA=1.0, sigma_s_per_m=0.3))
            np.testing.assert_allclose(got_pt, want_ax, rtol=1e-7, atol=0.0)

        # Far-field monopole limit: I / (4 pi sigma |d|)
        r1, r2, d_far = 50.0, 120.0, 100.0 * 120.0
        want_mono = (1.0 * 1e-12) / (4.0 * math.pi * 0.3 * (d_far * 1e-6))
        got_mono = float(disc_averaged_potential_v(d_far, r1, r2, current_pA=1.0, sigma_s_per_m=0.3))
        np.testing.assert_allclose(got_mono, want_mono, rtol=1e-4, atol=0.0)

        # Independent SciPy adaptive-quadrature checks for unequal radii
        # d = 0 via direct overlap integral (non-oscillatory); d > 0 via Hankel transform.
        ref0 = _overlap_scipy_ref_v(0.0, 40.0, 120.0, current_pA=1.0, sigma=0.3)
        got0 = float(disc_averaged_potential_v(0.0, 40.0, 120.0, current_pA=1.0, sigma_s_per_m=0.3))
        np.testing.assert_allclose(got0, ref0, rtol=1e-12, atol=0.0)
        for d, r1, r2 in [(50.0, 40.0, 120.0), (200.0, 40.0, 120.0)]:
            ref = _hankel_reference_v(d, r1, r2, current_pA=1.0, sigma=0.3)
            got = float(disc_averaged_potential_v(d, r1, r2, current_pA=1.0, sigma_s_per_m=0.3))
            np.testing.assert_allclose(got, ref, rtol=1e-11, atol=0.0)


def test_disc_averaged_reciprocity_matrix_vs_on_axis_and_f32():
    z = jnp.array([-300.0, -150.0, -50.0], dtype=jnp.float32)
    r = jnp.array([40.0, 120.0, 250.0], dtype=jnp.float32)
    slabs = jnp.array([[-320.0, -280.0], [-170.0, -130.0], [-70.0, -30.0]], dtype=jnp.float32)
    e = planar_ephaptic_field_operator(z, r, slabs, sigma_s_per_m=0.3)
    G_avg_32 = disc_averaged_potential_matrix(z, r, z, r, sigma_s_per_m=0.3)
    G_ax_32 = disc_potential_matrix(z, r, z, sigma_s_per_m=0.3)
    d_avg = ephaptic_operator_diagnostics(e, jnp.zeros((3, 3)), potential_matrix=G_avg_32)
    d_ax = ephaptic_operator_diagnostics(e, jnp.zeros((3, 3)), potential_matrix=G_ax_32)
    assert d_avg["potential_reciprocity_rel_err"] < 1e-6
    assert d_ax["potential_reciprocity_rel_err"] > 0.05

    with jax.enable_x64():
        z64 = jnp.array([-300.0, -150.0, -50.0], dtype=jnp.float64)
        r64 = jnp.array([40.0, 120.0, 250.0], dtype=jnp.float64)
        G_avg_64 = disc_averaged_potential_matrix(z64, r64, z64, r64, sigma_s_per_m=0.3)
        d_avg_64 = ephaptic_operator_diagnostics(e, jnp.zeros((3, 3)), potential_matrix=G_avg_64)
        assert d_avg_64["potential_reciprocity_rel_err"] < 1e-14


def test_disc_averaged_ad_jit_dtype_and_guards():
    with jax.enable_x64():
        # Gradient at delta_um == 0 is cleanly 0.0
        g0 = float(jax.grad(lambda d: disc_averaged_potential_v(d, 40.0, 120.0))(0.0))
        assert math.isfinite(g0) and g0 == 0.0

        # AD vs central finite difference wrt d, r1, r2
        eps = 1e-5
        for arg_idx, val in [(0, 50.0), (1, 40.0), (2, 120.0)]:
            def fn(x):
                args = [50.0, 40.0, 120.0]
                args[arg_idx] = x
                return disc_averaged_potential_v(*args)

            g_ad = float(jax.grad(fn)(val))
            g_fd = float((fn(val + eps) - fn(val - eps)) / (2.0 * eps))
            np.testing.assert_allclose(g_ad, g_fd, rtol=1e-7, atol=0.0)

    # float16 promotes to float32 cleanly without underflow
    out16 = jax.jit(disc_averaged_potential_v)(
        jnp.float16(50.0), jnp.float16(40.0), jnp.float16(120.0), jnp.float16(1.0), jnp.float16(0.3)
    )
    assert out16.dtype == jnp.float32
    assert bool(jnp.isfinite(out16)) and float(out16) > 0.0

    # Eager ValueError and traced NaN
    with pytest.raises(ValueError, match="source_radius_um"):
        disc_averaged_potential_v(10.0, -5.0, 50.0)
    with pytest.raises(ValueError, match="obs_radius_um"):
        disc_averaged_potential_v(10.0, 50.0, 0.0)
    with pytest.raises(ValueError, match="sigma_s_per_m"):
        disc_averaged_potential_v(10.0, 50.0, 50.0, sigma_s_per_m=0.0)
    nan_traced = jax.jit(lambda r: disc_averaged_potential_v(10.0, r, 50.0))(-1.0)
    assert bool(jnp.isnan(nan_traced))


def test_density_conservation_scale_invariants():
    with jax.enable_x64():
        n_sim, n_bio = 200.0, 2000.0

        # coherent_power / total_current conserves N^2 * beta^2 == n_sim^2
        b_coh = float(density_conservation_scale(n_sim, n_bio, conserve="coherent_power"))
        b_tot = float(density_conservation_scale(n_sim, n_bio, conserve="total_current"))
        assert b_coh == b_tot
        np.testing.assert_allclose((n_bio * b_coh) ** 2, n_sim ** 2, rtol=1e-14)
        np.testing.assert_allclose(n_bio * (b_coh ** 2), (n_sim ** 2) / n_bio, rtol=1e-14)

        # incoherent_power conserves N * beta^2 == n_sim
        b_inc = float(density_conservation_scale(n_sim, n_bio, conserve="incoherent_power"))
        np.testing.assert_allclose(n_bio * (b_inc ** 2), n_sim, rtol=1e-14)
        np.testing.assert_allclose((n_bio * b_inc) ** 2, n_sim * n_bio, rtol=1e-14)

        # finite_coherence_power matches endpoints and conserves beta^2 * N * (1 + c*(N-1))
        c_sim, c_bio = 0.05, 0.02
        b_fin = float(
            density_conservation_scale(
                n_sim, n_bio, conserve="finite_coherence_power", coherence_sim=c_sim, coherence_bio=c_bio
            )
        )
        np.testing.assert_allclose(
            (b_fin ** 2) * n_bio * (1.0 + c_bio * (n_bio - 1.0)),
            n_sim * (1.0 + c_sim * (n_sim - 1.0)),
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            float(density_conservation_scale(n_sim, n_bio, conserve="finite_coherence_power", coherence_sim=1.0, coherence_bio=1.0)),
            b_coh,
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            float(density_conservation_scale(n_sim, n_bio, conserve="finite_coherence_power", coherence_sim=0.0, coherence_bio=0.0)),
            b_inc,
            rtol=1e-14,
        )
        assert float(density_conservation_scale(n_sim, n_bio, conserve="per_cell_current")) == 1.0

        # AD and JIT
        g = float(jax.grad(lambda c: density_conservation_scale(n_sim, n_bio, conserve="finite_coherence_power", coherence_sim=0.1, coherence_bio=c))(0.02))
        assert math.isfinite(g) and g < 0.0

    with pytest.raises(ValueError, match="conserve"):
        density_conservation_scale(10.0, 20.0, conserve="unknown")
    with pytest.raises(ValueError, match="coherence_sim"):
        density_conservation_scale(10.0, 20.0, conserve="finite_coherence_power", coherence_sim=1.5)
    assert bool(jnp.isnan(jax.jit(lambda c: density_conservation_scale(10.0, 20.0, conserve="finite_coherence_power", coherence_sim=c))(1.5)))


def test_finite_coherence_ephaptic_calibration_modes_and_guards():
    z = jnp.array([-300.0, -150.0, -50.0])
    slabs = jnp.array([[-320.0, -280.0], [-170.0, -130.0], [-70.0, -30.0]])
    e = planar_ephaptic_field_operator(z, 50.0, slabs)
    idx = jnp.array([0, 1, 2], dtype=jnp.int32)
    gL = jnp.array([10.0, 12.0, 8.0])

    # Variance-scaling mode with explicit cross_to_self_ratio M_L(b) = c*(N-1)
    cal = finite_coherence_ephaptic_calibration(
        e, idx, gL, 0.05, n_sim=100.0, n_bio=100.0, cross_to_self_ratio=3.0, conserve="per_cell_current"
    )
    assert cal["calibration_mode"] == "variance_scaling"
    assert cal["coherence_acts_on"] == "field_variance_power"
    np.testing.assert_allclose(float(cal["power_factor"]), 4.0, rtol=1e-6)
    np.testing.assert_allclose(float(cal["rms_amplitude_factor"]), 2.0, rtol=1e-6)
    np.testing.assert_allclose(float(cal["alpha_calibrated"]), 2.0, rtol=1e-6)
    assert cal["coupling_matrix"].shape == (3, 3)

    # RMS-field calibration mode
    cal_rms = finite_coherence_ephaptic_calibration(
        e, idx, gL, 0.05, n_sim=100.0, n_bio=1000.0, coherence_sim=0.05,
        target_rms_mv_per_mm=1.2, model_rms_mv_per_mm=0.3,
    )
    assert cal_rms["calibration_mode"] == "rms_field"
    np.testing.assert_allclose(float(cal_rms["alpha_calibrated"]), 4.0, rtol=1e-6)
    np.testing.assert_allclose(float(cal_rms["power_factor"]), 16.0, rtol=1e-6)

    # Equivalence of cross_to_self_ratio = c * (n_bio - 1) and coherence_bio = c under default conserve
    c_bio = 0.05
    m_bio = c_bio * (100.0 - 1.0)
    cal_by_m = finite_coherence_ephaptic_calibration(
        e, idx, gL, 0.05, n_sim=100.0, n_bio=100.0, coherence_sim=0.0, cross_to_self_ratio=m_bio
    )
    cal_by_c = finite_coherence_ephaptic_calibration(
        e, idx, gL, 0.05, n_sim=100.0, n_bio=100.0, coherence_sim=0.0, coherence_bio=c_bio
    )
    np.testing.assert_allclose(float(cal_by_m["density_scale"]), float(cal_by_c["density_scale"]), rtol=1e-6)
    np.testing.assert_allclose(float(cal_by_m["alpha_calibrated"]), float(cal_by_c["alpha_calibrated"]), rtol=1e-6)
    np.testing.assert_allclose(float(cal_by_m["power_factor"]), 1.0, rtol=1e-6)
    np.testing.assert_allclose(float(cal_by_c["power_factor"]), 1.0, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(cal_by_m["coupling_matrix"]), np.asarray(cal_by_c["coupling_matrix"]), rtol=1e-6)

    # Guards
    with pytest.raises(ValueError, match="target_rms_mv_per_mm"):
        finite_coherence_ephaptic_calibration(e, idx, gL, 0.05, n_sim=100.0, target_rms_mv_per_mm=1.0)
    with pytest.raises(ValueError, match="cross_to_self_ratio"):
        finite_coherence_ephaptic_calibration(
            e, idx, gL, 0.05, n_sim=100.0, cross_to_self_ratio=2.0, coherence_bio=0.1
        )
    with pytest.raises(ValueError, match="cross_to_self_ratio"):
        finite_coherence_ephaptic_calibration(
            e, idx, gL, 0.05, n_sim=100.0, n_bio=10.0, cross_to_self_ratio=10.0
        )
