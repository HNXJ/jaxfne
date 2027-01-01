"""Regression tests for numerical, domain, AD, and dtype guards in jaxfne.fields.ephaptic."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.fields.ephaptic import (
    density_conservation_scale,
    disc_averaged_potential_matrix,
    disc_averaged_potential_v,
    disc_on_axis_potential_v,
    disc_potential_matrix,
    ephaptic_operator_diagnostics,
    finite_coherence_ephaptic_calibration,
    kirchhoff_planar_source_matrix,
    planar_ephaptic_coupling_matrix,
    planar_ephaptic_field_operator,
    slab_mean_axial_field_mv_per_mm,
)


def _basic_cal_inputs():
    e = jnp.ones((2, 2), dtype=jnp.float32)
    idx = jnp.array([0, 1], dtype=jnp.int32)
    gL = jnp.array([10.0, 10.0], dtype=jnp.float32)
    return e, idx, gL


# ---------------------------------------------------------------------------
# 1. finite_coherence_ephaptic_calibration: 1 < n_bio < 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jitted", [False, True])
def test_calibration_cross_to_self_ratio_between_1_and_2_n_bio(jitted):
    e, idx, gL = _basic_cal_inputs()

    def run_m(n_b, m_b):
        res = finite_coherence_ephaptic_calibration(
            e,
            idx,
            gL,
            0.1,
            n_sim=1.5,
            n_bio=n_b,
            coherence_sim=0.5,
            cross_to_self_ratio=m_b,
            conserve="finite_coherence_power",
        )
        return (
            res["density_scale"],
            res["finite_coherence_power_ratio"],
            res["power_factor"],
        )

    def run_c(n_b, c_b):
        res = finite_coherence_ephaptic_calibration(
            e,
            idx,
            gL,
            0.1,
            n_sim=1.5,
            n_bio=n_b,
            coherence_sim=0.5,
            coherence_bio=c_b,
            conserve="finite_coherence_power",
        )
        return (
            res["density_scale"],
            res["finite_coherence_power_ratio"],
            res["power_factor"],
        )

    fn_m = jax.jit(run_m) if jitted else run_m
    fn_c = jax.jit(run_c) if jitted else run_c

    # For n_bio = 1.5 and m_bio = 0.25, effective c_b = 0.25 / (1.5 - 1.0) = 0.5 == c_s.
    beta_m, fcpr_m, pf_m = fn_m(jnp.float32(1.5), jnp.float32(0.25))
    beta_c, _, _ = fn_c(jnp.float32(1.5), jnp.float32(0.5))
    np.testing.assert_allclose(float(beta_m), 1.0, rtol=1e-6)
    np.testing.assert_allclose(float(fcpr_m), 1.0, rtol=1e-6)
    np.testing.assert_allclose(float(pf_m), 1.0, rtol=1e-6)
    np.testing.assert_allclose(float(beta_m), float(beta_c), rtol=1e-6)


# ---------------------------------------------------------------------------
# 2. finite_coherence_ephaptic_calibration: traced RMS domain mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("t_rms", "m_rms"),
    [
        (-1.0, 0.5),
        (0.0, 0.5),
        (float("nan"), 0.5),
        (float("inf"), 0.5),
        (1.0, -0.5),
        (1.0, 0.0),
        (1.0, float("nan")),
        (1.0, float("inf")),
    ],
)
def test_calibration_traced_invalid_rms_masks_to_nan(t_rms, m_rms):
    e, idx, gL = _basic_cal_inputs()

    @jax.jit
    def run(t, m):
        res = finite_coherence_ephaptic_calibration(
            e,
            idx,
            gL,
            0.1,
            n_sim=10.0,
            n_bio=10.0,
            target_rms_mv_per_mm=t,
            model_rms_mv_per_mm=m,
        )
        return (
            res["alpha_calibrated"],
            res["power_factor"],
            res["rms_amplitude_factor"],
            res["coupling_matrix"],
        )

    alpha, pf, rms, coupling = run(jnp.float32(t_rms), jnp.float32(m_rms))
    assert math.isnan(float(alpha))
    assert math.isnan(float(pf))
    assert math.isnan(float(rms))
    assert bool(jnp.all(jnp.isnan(coupling)))


# ---------------------------------------------------------------------------
# 3. disc_averaged_potential_v: coplanar equal radii gradient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("x64", [False, True])
def test_disc_averaged_coplanar_equal_radii_gradients_finite(x64):
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        r0 = jnp.asarray(50.0, dtype=dtype)
        d0 = jnp.asarray(0.0, dtype=dtype)
        gd = float(jax.grad(lambda d: disc_averaged_potential_v(d, r0, r0))(d0))
        gr1 = float(jax.grad(lambda r: disc_averaged_potential_v(d0, r, r0))(r0))
        gr2 = float(jax.grad(lambda r: disc_averaged_potential_v(d0, r0, r))(r0))
        assert math.isfinite(gd) and gd == 0.0
        assert math.isfinite(gr1) and gr1 < 0.0
        assert math.isfinite(gr2) and gr2 < 0.0


# ---------------------------------------------------------------------------
# 4 & 6. kirchhoff_planar_source_matrix: overflow & traced tol shape/domain
# ---------------------------------------------------------------------------


def test_kirchhoff_overflow_does_not_silently_pass():
    # Eager float64 overflow in raw sum(|w|)
    for bad in (
        np.array([[1e308, 1e308]], dtype=np.float64),
        np.array([[1e308, -1e308, 1e308]], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="Kirchhoff conservation violated"):
            kirchhoff_planar_source_matrix(bad)
    ok_f64 = np.array([[1e308, -1e308]], dtype=np.float64)
    with jax.enable_x64():
        np.testing.assert_array_equal(np.asarray(kirchhoff_planar_source_matrix(ok_f64)), ok_f64)

    # Traced float32 overflow in raw sum(|w|)
    f = jax.jit(kirchhoff_planar_source_matrix)
    for bad_f32 in (
        jnp.array([[1e38, 1e38]], dtype=jnp.float32),
        jnp.array([[1e38, -1e38, 1e38]], dtype=jnp.float32),
    ):
        assert bool(jnp.all(jnp.isnan(f(bad_f32))))
    ok_f32 = jnp.array([[1e38, -1e38]], dtype=jnp.float32)
    np.testing.assert_array_equal(np.asarray(f(ok_f32)), np.asarray(ok_f32))


def test_kirchhoff_traced_tol_shape_and_domain():
    f = jax.jit(kirchhoff_planar_source_matrix)
    w_mix = jnp.array([[0.0, 0.0], [1.0, -1.0]], dtype=jnp.float32)
    for bad_tol in (-1.0, float("nan"), float("inf")):
        out = f(w_mix, jnp.float32(bad_tol))
        assert bool(jnp.all(jnp.isnan(out))), bad_tol
    with pytest.raises(ValueError, match="tol"):
        f(w_mix, jnp.array([1e-3], dtype=jnp.float32))
    with pytest.raises(ValueError, match="tol"):
        kirchhoff_planar_source_matrix(np.array([[1.0, -1.0]]), tol=np.array([1e-3]))


# ---------------------------------------------------------------------------
# 5 & 9. calibration ns/nb domain mask + extreme-scale ratio factoring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("conserve", "ns", "nb"),
    [
        ("finite_coherence_power", 0.5, 10.0),
        ("finite_coherence_power", 10.0, 0.5),
        ("finite_coherence_power", -2.0, 10.0),
        ("finite_coherence_power", float("nan"), 10.0),
        ("per_cell_current", 0.0, 10.0),
        ("per_cell_current", 10.0, -1.0),
    ],
)
@pytest.mark.parametrize("rms_mode", [False, True])
def test_calibration_traced_invalid_counts_mask_all_ratios(conserve, ns, nb, rms_mode):
    e, idx, gL = _basic_cal_inputs()

    @jax.jit
    def run(a, b):
        kw = dict(target_rms_mv_per_mm=1.0, model_rms_mv_per_mm=0.5) if rms_mode else {}
        res = finite_coherence_ephaptic_calibration(
            e, idx, gL, 0.1, n_sim=a, n_bio=b, conserve=conserve, **kw
        )
        return {
            k: res[k]
            for k in (
                "density_scale",
                "coherent_power_ratio",
                "incoherent_power_ratio",
                "finite_coherence_power_ratio",
                "rms_amplitude_factor",
                "power_factor",
                "alpha_calibrated",
                "coupling_matrix",
            )
        }

    res = run(jnp.float32(ns), jnp.float32(nb))
    for key in (
        "density_scale",
        "coherent_power_ratio",
        "incoherent_power_ratio",
        "finite_coherence_power_ratio",
        "rms_amplitude_factor",
        "power_factor",
        "alpha_calibrated",
    ):
        assert math.isnan(float(res[key])), key
    assert bool(jnp.all(jnp.isnan(res["coupling_matrix"])))


def test_density_conservation_and_calibration_avoid_float32_inf_over_inf():
    ns = jnp.float32(1e20)
    nb = jnp.float32(1e20)
    beta = density_conservation_scale(
        ns,
        nb,
        conserve="finite_coherence_power",
        coherence_sim=jnp.float32(0.5),
        coherence_bio=jnp.float32(0.5),
    )
    assert math.isfinite(float(beta))
    np.testing.assert_allclose(float(beta), 1.0, rtol=1e-5)

    e, idx, gL = _basic_cal_inputs()
    res = finite_coherence_ephaptic_calibration(
        e,
        idx,
        gL,
        0.1,
        n_sim=ns,
        n_bio=nb,
        coherence_sim=jnp.float32(0.5),
        coherence_bio=jnp.float32(0.5),
    )
    for key in (
        "density_scale",
        "coherent_power_ratio",
        "incoherent_power_ratio",
        "finite_coherence_power_ratio",
        "power_factor",
        "alpha_calibrated",
    ):
        assert math.isfinite(float(res[key])), key
        np.testing.assert_allclose(float(res[key]), 1.0, rtol=1e-5)


# ---------------------------------------------------------------------------
# 7. planar_ephaptic_field_operator: post-cast slab validation & dz overflow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jitted", [False, True])
def test_field_operator_rejects_slab_collapsing_on_cast(jitted):
    z = jnp.array([0.0], dtype=jnp.float32)
    slabs = np.array([[2**25, 2**25 + 1]], dtype=np.int32)
    if jitted:
        with pytest.raises(ValueError, match="slab_hi_um"):
            jax.jit(lambda zz: planar_ephaptic_field_operator(zz, 50.0, slabs))(z)
    else:
        with pytest.raises(ValueError, match="slab_hi_um"):
            planar_ephaptic_field_operator(z, 50.0, slabs)


def test_field_operator_huge_float32_slab_dz_does_not_overflow():
    z = jnp.array([0.0], dtype=jnp.float32)
    slabs = jnp.array([[-2e38, 2e38]], dtype=jnp.float32)
    out = planar_ephaptic_field_operator(z, jnp.float32(100.0), slabs, jnp.float32(0.3))
    assert bool(jnp.all(jnp.isfinite(out)))


# ---------------------------------------------------------------------------
# 8. ephaptic_operator_diagnostics: non-finite guard & scale-free rel error
# ---------------------------------------------------------------------------


def test_diagnostics_nonfinite_and_extreme_scales():
    eye = np.eye(2)
    for bad in (np.nan, np.inf):
        diag = ephaptic_operator_diagnostics(eye, np.array([[1.0, bad], [0.0, 1.0]]))
        assert math.isnan(diag["static_operator_spectral_radius"])
        assert math.isnan(diag["static_operator_contraction_margin"])

    base = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.float64)
    want = math.sqrt(8.0 / 6.0)
    for scale in (1e-40, 1.0, 1e300):
        mat = scale * base
        diag = ephaptic_operator_diagnostics(mat, eye, potential_matrix=mat)
        assert diag["potential_reciprocity_rel_err"] == pytest.approx(want, rel=1e-12), scale
        assert diag["field_symmetry_rel_err"] == pytest.approx(want, rel=1e-12), scale

    zero = np.zeros((2, 2))
    diag_z = ephaptic_operator_diagnostics(zero, zero, potential_matrix=zero)
    assert diag_z["potential_reciprocity_rel_err"] == 0.0
    assert diag_z["field_symmetry_rel_err"] == 0.0


# ---------------------------------------------------------------------------
# 10. disc_on_axis_potential_v & disc_averaged_potential_v extreme scales
# ---------------------------------------------------------------------------


def test_disc_on_axis_extreme_scales_and_tie_gradient():
    phi_tiny = disc_on_axis_potential_v(
        jnp.float32(0.0), jnp.float32(1e-17), jnp.float32(1.0), jnp.float32(0.3)
    )
    want_tiny = 1e-12 / (2.0 * math.pi * 0.3 * 1e-23)
    assert math.isfinite(float(phi_tiny))
    np.testing.assert_allclose(float(phi_tiny), want_tiny, rtol=1e-5)

    phi_far = disc_on_axis_potential_v(
        jnp.float32(1e26), jnp.float32(100.0), jnp.float32(1.0), jnp.float32(0.3)
    )
    want_far = 1e-12 / (4.0 * math.pi * 0.3 * 1e20)
    assert math.isfinite(float(phi_far)) and float(phi_far) > 0.0
    np.testing.assert_allclose(float(phi_far), want_far, rtol=1e-5)

    with jax.enable_x64():
        r = 42.0
        g_ad = float(jax.grad(lambda d: disc_on_axis_potential_v(d, r))(r))
        h = 1e-5
        g_fd = (
            float(disc_on_axis_potential_v(r + h, r)) - float(disc_on_axis_potential_v(r - h, r))
        ) / (2.0 * h)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6)


def test_disc_averaged_extreme_far_field_and_radius_ratio():
    phi_far = disc_averaged_potential_v(
        jnp.float32(1e25), jnp.float32(100.0), jnp.float32(100.0), jnp.float32(1.0), jnp.float32(0.3)
    )
    want_far = 1e-12 / (4.0 * math.pi * 0.3 * 1e19)
    assert math.isfinite(float(phi_far)) and float(phi_far) > 0.0
    np.testing.assert_allclose(float(phi_far), want_far, rtol=1e-4)

    phi_pt = disc_averaged_potential_v(
        jnp.float32(0.0), jnp.float32(100.0), jnp.float32(1e-8), jnp.float32(1.0), jnp.float32(0.3)
    )
    want_pt = disc_on_axis_potential_v(
        jnp.float32(0.0), jnp.float32(100.0), jnp.float32(1.0), jnp.float32(0.3)
    )
    assert math.isfinite(float(phi_pt))
    np.testing.assert_allclose(float(phi_pt), float(want_pt), rtol=1e-5)
    g_pt = float(
        jax.grad(lambda r2: disc_averaged_potential_v(jnp.float32(0.0), jnp.float32(100.0), r2))(
            jnp.float32(1e-8)
        )
    )
    assert math.isfinite(g_pt)


# ---------------------------------------------------------------------------
# 11. Reject bool / complex dtypes; promote fp16/bf16 in coupling matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_scalar", [True, np.bool_(True), np.array(True), 1.0 + 0.0j])
def test_ephaptic_functions_reject_bool_and_complex_scalars(bad_scalar):
    bad_arr = np.asarray([bad_scalar])
    with pytest.raises(ValueError, match="bool|real|complex"):
        disc_on_axis_potential_v(bad_scalar, 50.0)
    with pytest.raises(ValueError, match="bool|real|complex"):
        disc_on_axis_potential_v(0.0, bad_scalar)
    with pytest.raises(ValueError, match="bool|real|complex"):
        slab_mean_axial_field_mv_per_mm(0.0, 50.0, 10.0, 20.0, current_pA=bad_scalar)
    with pytest.raises(ValueError, match="bool|real|complex"):
        kirchhoff_planar_source_matrix(np.array([[bad_scalar, bad_scalar]]))
    with pytest.raises(ValueError, match="bool|real|complex"):
        kirchhoff_planar_source_matrix(np.array([[1.0, -1.0]]), tol=bad_scalar)
    with pytest.raises(ValueError, match="bool|real|complex"):
        disc_potential_matrix(bad_arr, 50.0, jnp.array([0.0]))
    with pytest.raises(ValueError, match="bool|real|complex"):
        planar_ephaptic_field_operator(jnp.array([0.0]), 50.0, np.array([[bad_scalar, bad_scalar]]))
    with pytest.raises(ValueError, match="bool|real|complex"):
        planar_ephaptic_coupling_matrix(
            jnp.array([[bad_scalar]]), jnp.array([0]), jnp.array([1.0]), 0.1
        )
    with pytest.raises(ValueError, match="bool|real|complex"):
        planar_ephaptic_coupling_matrix(
            jnp.ones((1, 1)), jnp.array([0]), bad_arr, 0.1
        )
    with pytest.raises(ValueError, match="bool|real|complex"):
        disc_averaged_potential_v(bad_scalar, 50.0, 50.0)
    with pytest.raises(ValueError, match="bool|real|complex"):
        disc_averaged_potential_matrix(bad_arr, 50.0, jnp.array([0.0]), 50.0)
    with pytest.raises(ValueError, match="bool|real|complex"):
        density_conservation_scale(bad_scalar, 10.0, conserve="per_cell_current")
    with pytest.raises(ValueError, match="bool|real|complex"):
        finite_coherence_ephaptic_calibration(
            jnp.ones((1, 1)),
            jnp.array([0], dtype=jnp.int32),
            jnp.array([1.0]),
            bad_scalar,
            n_sim=10.0,
        )


def test_coupling_matrix_rejects_complex_mask_and_promotes_low_precision():
    with pytest.raises(ValueError, match="real|complex"):
        planar_ephaptic_coupling_matrix(
            jnp.ones((1, 1)),
            jnp.array([0]),
            jnp.array([1.0]),
            0.1,
            local_mask=jnp.array([[1.0 + 0.0j]]),
        )
    for low_dtype in (jnp.float16, jnp.bfloat16):
        C = planar_ephaptic_coupling_matrix(
            jnp.ones((2, 2), dtype=low_dtype),
            jnp.array([0, 1], dtype=jnp.int32),
            jnp.array([10.0, 12.0], dtype=low_dtype),
            jnp.asarray(0.1, dtype=low_dtype),
            alpha=jnp.asarray(1.0, dtype=low_dtype),
        )
        assert C.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(C)))
