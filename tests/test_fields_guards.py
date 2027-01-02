"""Tests of fields guards, merged from 7 files; each part starts with its old file name."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import signal as scipy_signal

from jaxfne.analysis.field_spectral import (
    cross_to_self_power_ratio,
    spectral_field_observation,
)
from jaxfne.analysis.spectral import (
    _ref42_window,
    aperiodic_spectral_peak,
    bandpower_jax,
    fit_aperiodic,
    pairwise_phase_consistency,
    rate_welch_psd,
    ref42_lfp,
    ref42_phase_delay,
    spectrolaminar_psd_jax,
    spectrolaminar_readout_kernel_jax,
    welch_numpy,
)
from jaxfne.fields import diagnostics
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
from jaxfne.fields.head import (
    column_dipole,
    eeg_sphere_leadfield,
    folded_sphere_surface,
    line_source_lfp,
    signals_dipole,
    sphere_sensor_cap,
    tile_column_dipoles,
)
from jaxfne.fields.kernel_lfp import apply_probe_impedance, cable_cell
from jaxfne.fields.probes import CanonicalSource
from jaxfne.fields.proxy import (
    LinearReadout,
    cable_filter_report,
    cable_filter_sources,
    cable_filter_tau,
    construct_source_tensor,
    cross_area_coherence,
    csd_tensor,
    exponential_synaptic_trace,
    filtered_spike_source,
    make_laminar_connectivity,
    population_rate,
    project_laminar_sources,
    project_model_sources,
    spectrolaminar_bandpower,
    spectrolaminar_psd,
    spectrolaminar_readout,
    spectrolaminar_similarity,
    synaptic_current,
    validate_source_field_status,
)
from jaxfne.fields.solvers import (
    experimental_poisson_1d,
    experimental_poisson_1d_from_neuron_table,
    poisson_manifest_provenance,
)
from jaxfne.vis import core as vis_core

# --- ephaptic_guards ---
# Regression tests for numerical, domain, AD, and dtype guards in jaxfne.fields.ephaptic.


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


# --- fields_core_guards ---
# Guard and precision tests for fields core modules.


def _run_x64(code: str) -> str:
    env = dict(os.environ, JAX_ENABLE_X64="1", PYTHONPATH=".")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# cable_cell parent index validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sections",
    [
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=-2),
        ],
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=-1),
        ],
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=1),
        ],
        [
            dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=-2),
        ],
    ],
)
def test_cable_cell_rejects_invalid_parent(sections):
    with pytest.raises(ValueError):
        cable_cell(sections)


def test_cable_cell_accepts_valid_chain():
    cell = cable_cell(
        [
            dict(z0=0.0, z1=10.0, diam=2.0, n=2, parent=-1),
            dict(z0=10.0, z1=20.0, diam=1.0, n=1, parent=0),
        ]
    )
    assert cell.n_comp == 3
    assert cell.parent == (-1, 0, 1)


# ---------------------------------------------------------------------------
# apply_probe_impedance dtype, domain validation, and precision
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("in_dtype", [jnp.int32, jnp.float16])
def test_apply_probe_impedance_promotes_to_float32(in_dtype):
    sig = jnp.array([1, 2, 3, 4], dtype=in_dtype)
    out = apply_probe_impedance(
        sig,
        dt_ms=0.1,
        contact_impedance_mohm=1.0,
        shunt_capacitance_pf=10.0,
        input_impedance_mohm=1000.0,
    )
    assert out.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(out))


def test_apply_probe_impedance_rejects_empty_time_axis():
    sig = jnp.zeros((2, 0), dtype=jnp.float32)
    with pytest.raises(ValueError):
        apply_probe_impedance(
            sig,
            dt_ms=0.1,
            contact_impedance_mohm=1.0,
            shunt_capacitance_pf=10.0,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dt_ms=0.0, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=-0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=float("nan"), contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=float("inf"), contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=-1.0, shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=float("nan"), shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=float("inf"), shunt_capacitance_pf=10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=-1.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=float("nan")),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=float("inf")),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=0.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=-10.0),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=float("nan")),
        dict(dt_ms=0.1, contact_impedance_mohm=1.0, shunt_capacitance_pf=10.0, input_impedance_mohm=float("inf")),
    ],
)
def test_apply_probe_impedance_rejects_invalid_eager_params(kwargs):
    sig = jnp.ones((5,), dtype=jnp.float32)
    with pytest.raises(ValueError):
        apply_probe_impedance(sig, **kwargs)


@pytest.mark.parametrize(
    "bad_arg,val",
    [
        ("dt_ms", -0.5),
        ("contact_impedance_mohm", -1.0),
        ("shunt_capacitance_pf", -5.0),
        ("input_impedance_mohm", 0.0),
    ],
)
def test_apply_probe_impedance_masks_traced_invalid_params_with_nan(bad_arg, val):
    fn = jax.jit(
        lambda x, v: apply_probe_impedance(
            x,
            dt_ms=v if bad_arg == "dt_ms" else 0.1,
            contact_impedance_mohm=v if bad_arg == "contact_impedance_mohm" else 1.0,
            shunt_capacitance_pf=v if bad_arg == "shunt_capacitance_pf" else 10.0,
            input_impedance_mohm=v if bad_arg == "input_impedance_mohm" else 1000.0,
        )
    )
    out = fn(jnp.ones((4,), dtype=jnp.float32), jnp.asarray(val, dtype=jnp.float32))
    assert jnp.all(jnp.isnan(out))


def test_apply_probe_impedance_small_dt_over_tau_precision():
    sig = jnp.array([0.0, 1.0], dtype=jnp.float32)
    r_e = 1.0
    c_in = 1000.0
    r_in = 1e9
    dt_ms = 1e-6
    out = apply_probe_impedance(
        sig,
        dt_ms=dt_ms,
        contact_impedance_mohm=r_e,
        shunt_capacitance_pf=c_in,
        input_impedance_mohm=r_in,
    )
    tau_ms = (r_e * r_in / (r_e + r_in)) * c_in * 1e-3
    g_dc = r_in / (r_e + r_in)
    expected = g_dc * (-np.expm1(-dt_ms / tau_ms))
    np.testing.assert_allclose(float(out[1]), expected, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize(
    "r_e,r_in,c_in,dt_ms,expected_tau",
    [
        # r_e * r_in overflows float32 (~3.4e38) while r_e + r_in is finite.
        (1e20, 1e20, 1e-17, 0.5, 0.5),
        # Both r_e * r_in and r_e + r_in overflow float32.
        (3e38, 3e38, 1e-35, 1.0, 1.5),
    ],
)
def test_apply_probe_impedance_large_resistances_do_not_overflow(r_e, r_in, c_in, dt_ms, expected_tau):
    sig = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    out = apply_probe_impedance(
        sig,
        dt_ms=jnp.float32(dt_ms),
        contact_impedance_mohm=jnp.float32(r_e),
        shunt_capacitance_pf=jnp.float32(c_in),
        input_impedance_mohm=jnp.float32(r_in),
    )
    assert out.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(out))
    g_dc = 0.5
    a = np.exp(-dt_ms / expected_tau)
    one_minus_a = -np.expm1(-dt_ms / expected_tau)
    y0 = g_dc * 1.0
    y1 = a * y0 + g_dc * one_minus_a * 2.0
    y2 = a * y1 + g_dc * one_minus_a * 3.0
    np.testing.assert_allclose(np.asarray(out), [y0, y1, y2], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "param",
    ["dt_ms", "contact_impedance_mohm", "shunt_capacitance_pf", "input_impedance_mohm"],
)
@pytest.mark.parametrize("bad_bool", [True, np.bool_(True), np.array(True)])
def test_apply_probe_impedance_rejects_boolean_scalars(param, bad_bool):
    sig = jnp.ones((4,), dtype=jnp.float32)
    kwargs = dict(
        dt_ms=0.1,
        contact_impedance_mohm=1.0,
        shunt_capacitance_pf=10.0,
        input_impedance_mohm=1000.0,
    )
    kwargs[param] = bad_bool
    with pytest.raises(ValueError):
        apply_probe_impedance(sig, **kwargs)


def test_apply_probe_impedance_rejects_complex_signal():
    sig = jnp.array([1.0 + 0.5j, 2.0 - 0.5j], dtype=jnp.complex64)
    with pytest.raises(ValueError, match="complex"):
        apply_probe_impedance(
            sig,
            dt_ms=0.1,
            contact_impedance_mohm=1.0,
            shunt_capacitance_pf=10.0,
        )
# ---------------------------------------------------------------------------
# finite_coherence_ephaptic_calibration coherence validation & RMS dtype
# ---------------------------------------------------------------------------
_CONSERVE_MODES = (
    "finite_coherence_power",
    "per_cell_current",
    "total_current",
    "coherent_power",
    "incoherent_power",
)


@pytest.mark.parametrize("conserve", _CONSERVE_MODES)
@pytest.mark.parametrize("bad_coh", [-0.2, 1.2, float("nan"), float("inf")])
def test_finite_coherence_calibration_rejects_invalid_coherence_sim_all_modes(conserve, bad_coh):
    field_op = jnp.ones((2, 2), dtype=jnp.float32)
    obs_idx = jnp.array([0, 1], dtype=jnp.int32)
    g_l = jnp.array([1.0, 1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        finite_coherence_ephaptic_calibration(
            field_op,
            obs_idx,
            g_l,
            1.0,
            n_sim=10.0,
            n_bio=10.0,
            coherence_sim=bad_coh,
            coherence_bio=0.0,
            conserve=conserve,
        )


@pytest.mark.parametrize("conserve", ["per_cell_current", "total_current", "incoherent_power"])
@pytest.mark.parametrize("bad_coh", [-0.5, 1.5, float("nan")])
def test_finite_coherence_calibration_masks_traced_invalid_coherence_sim(conserve, bad_coh):
    field_op = jnp.ones((2, 2), dtype=jnp.float32)
    obs_idx = jnp.array([0, 1], dtype=jnp.int32)
    g_l = jnp.array([1.0, 1.0], dtype=jnp.float32)

    @jax.jit
    def _run(c_s):
        res = finite_coherence_ephaptic_calibration(
            field_op,
            obs_idx,
            g_l,
            1.0,
            n_sim=10.0,
            n_bio=10.0,
            coherence_sim=c_s,
            coherence_bio=0.0,
            conserve=conserve,
        )
        return (
            res["finite_coherence_power_ratio"],
            res["power_factor"],
            res["rms_amplitude_factor"],
            res["alpha_calibrated"],
        )

    fcpr, pf, rms, alpha = _run(jnp.asarray(bad_coh, dtype=jnp.float32))
    assert jnp.isnan(fcpr)
    assert jnp.isnan(pf)
    assert jnp.isnan(rms)
    assert jnp.isnan(alpha)


def test_finite_coherence_calibration_preserves_float64_rms():
    out = _run_x64(
        "import jax.numpy as jnp\n"
        "from jaxfne.fields.ephaptic import finite_coherence_ephaptic_calibration\n"
        "res = finite_coherence_ephaptic_calibration(\n"
        "    jnp.ones((2, 2), dtype=jnp.float32),\n"
        "    jnp.array([0, 1], dtype=jnp.int32),\n"
        "    jnp.array([1.0, 1.0], dtype=jnp.float32),\n"
        "    1.0,\n"
        "    n_sim=jnp.float32(10.0),\n"
        "    n_bio=jnp.float32(10.0),\n"
        "    target_rms_mv_per_mm=jnp.float64(1.0 + 1e-12),\n"
        "    model_rms_mv_per_mm=jnp.float64(1.0),\n"
        ")\n"
        "print(res['alpha_calibrated'].dtype, float(res['alpha_calibrated'] - 1.0))\n"
    )
    dtype_str, delta_str = out.split()
    assert dtype_str == "float64"
    assert abs(float(delta_str) - 1e-12) < 1e-14


# ---------------------------------------------------------------------------
# experimental_poisson_1d precision and input validation
# ---------------------------------------------------------------------------
def test_experimental_poisson_1d_respects_float32_with_float64_dx():
    out = _run_x64(
        "import numpy as np\n"
        "import jax.numpy as jnp\n"
        "from jaxfne.fields.solvers import experimental_poisson_1d\n"
        "s = jnp.array([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32)\n"
        "phi, res, man = experimental_poisson_1d(s, 1.0, np.float64(0.1), precision='float32')\n"
        "print(phi.dtype, res.dtype, man['precision'])\n"
    )
    assert out == "float32 float32 float32"


@pytest.mark.parametrize(
    "bad_sources",
    [
        jnp.array(1.0, dtype=jnp.float32),
        jnp.zeros((4, 2), dtype=jnp.float32),
        jnp.zeros((0,), dtype=jnp.float32),
    ],
)
def test_experimental_poisson_1d_rejects_bad_source_shape(bad_sources):
    with pytest.raises(ValueError):
        experimental_poisson_1d(bad_sources, 1.0, 0.1)


@pytest.mark.parametrize(
    "bad_cond",
    [
        jnp.ones((3, 1), dtype=jnp.float32),
        jnp.ones((3, 2), dtype=jnp.float32),
    ],
)
def test_experimental_poisson_1d_rejects_bad_conductivity_ndim(bad_cond):
    sources = jnp.array([1.0, -1.0, 0.5, -0.5], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, bad_cond, 0.1)


@pytest.mark.parametrize("bad_cond", [0.0, -1.0, float("nan"), float("inf")])
def test_experimental_poisson_1d_n1_rejects_invalid_scalar_conductivity(bad_cond):
    sources = jnp.array([0.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, bad_cond, 0.1)


@pytest.mark.parametrize("bad_cond", [0.0, -1.0, float("nan")])
def test_experimental_poisson_1d_n1_masks_traced_invalid_conductivity(bad_cond):
    fn = jax.jit(
        lambda s, c: experimental_poisson_1d(s, c, 0.1)[:2]
    )
    phi, res = fn(jnp.array([0.0], dtype=jnp.float32), jnp.asarray(bad_cond, dtype=jnp.float32))
    assert jnp.all(jnp.isnan(phi))
    assert jnp.all(jnp.isnan(res))


# ---------------------------------------------------------------------------
# experimental_poisson_1d_from_neuron_table validation and float64
# ---------------------------------------------------------------------------
def test_neuron_table_bridge_rejects_empty_table():
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table([], np.zeros(0), 1.0, 4)


@pytest.mark.parametrize("bad_bins", [0, 1, -2, True])
def test_neuron_table_bridge_rejects_invalid_n_bins(bad_bins):
    rows = [{"z": 0.0}, {"z": 1.0}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, bad_bins)


def test_neuron_table_bridge_rejects_non_1d_sources():
    rows = [{"z": 0.0}, {"z": 1.0}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.zeros((2, 1)), 1.0, 4)


def test_neuron_table_bridge_rejects_nonfinite_z():
    rows = [{"z": 0.0}, {"z": float("nan")}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4)


def test_neuron_table_bridge_preserves_float64_under_x64():
    out = _run_x64(
        "import numpy as np\n"
        "from jaxfne.fields.solvers import experimental_poisson_1d_from_neuron_table\n"
        "rows = [{'z': 0.0}, {'z': 1.0}, {'z': 2.0}]\n"
        "src = np.array([1.0, -0.5, -0.5], dtype=np.float64)\n"
        "phi, res, man = experimental_poisson_1d_from_neuron_table(rows, src, 1.0, 5, precision='float64')\n"
        "print(phi.dtype, res.dtype, man['precision'])\n"
    )
    assert out == "float64 float64 float64"


# ---------------------------------------------------------------------------
# line_source_lfp validation
# ---------------------------------------------------------------------------
def _valid_line_source_args():
    q = jnp.ones((2, 2), dtype=jnp.float32)
    pos = jnp.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.2]], dtype=jnp.float32)
    depths = jnp.array([0.0, 0.1, 0.2], dtype=jnp.float32)
    return q, pos, depths


@pytest.mark.parametrize("bad_kw", [{"conductivity": float("inf")}, {"min_distance": float("inf")}])
def test_line_source_lfp_rejects_infinite_scalars(bad_kw):
    q, pos, depths = _valid_line_source_args()
    kw = dict(min_distance=0.02, conductivity=1.0)
    kw.update(bad_kw)
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, depths, 0.1, **kw)


@pytest.mark.parametrize("bad_exy", [(0.0,), (0.0, 0.0, 0.0), (float("nan"), 0.0), (float("inf"), 0.0)])
def test_line_source_lfp_rejects_bad_electrode_xy(bad_exy):
    q, pos, depths = _valid_line_source_args()
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, depths, 0.1, min_distance=0.02, electrode_xy=bad_exy)


@pytest.mark.parametrize(
    "bad_depths",
    [
        jnp.array([], dtype=jnp.float32),
        jnp.array([0.0, float("nan")], dtype=jnp.float32),
        jnp.array([0.0, float("inf")], dtype=jnp.float32),
        jnp.zeros((2, 2), dtype=jnp.float32),
    ],
)
def test_line_source_lfp_rejects_bad_contact_depths(bad_depths):
    q, pos, _ = _valid_line_source_args()
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, bad_depths, 0.1, min_distance=0.02)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_line_source_lfp_rejects_nonfinite_positions(bad_val):
    q, pos, depths = _valid_line_source_args()
    bad_pos = pos.at[0, 0].set(bad_val)
    with pytest.raises(ValueError):
        line_source_lfp(q, bad_pos, depths, 0.1, min_distance=0.02)


# --- fields_diagnostics_guards ---
# Regression tests for guards and status reporting in jaxfne.fields.diagnostics.


def _valid_projection_inputs(
    t_steps: int = 4,
    n_emitters: int = 3,
    n_contacts: int = 5,
    kernel: jax.Array | None = None,
) -> dict[str, jax.Array]:
    if kernel is None:
        kernel = jnp.full((n_contacts, n_emitters), 1.0 / n_emitters, dtype=jnp.float32)
    return {
        "sources": jnp.ones((t_steps, n_emitters), dtype=jnp.float32),
        "positions": jnp.zeros((n_emitters, 3), dtype=jnp.float32),
        "kernel": kernel,
        "source_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
        "phi_e_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
        "csd_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
        "lfp_proxy": jnp.ones((t_steps, n_contacts), dtype=jnp.float32),
    }


def test_row_stochastic_status_reflects_row_normalization_validity() -> None:
    valid_report = diagnostics.validate_projection_invariants(
        **_valid_projection_inputs(),
        mode="row_normalize",
    )
    assert valid_report["field_admissibility"]["kernel_row_normalization_valid"] is True
    assert valid_report["field_admissibility"]["kernel_row_stochastic_status"] == "row_sum_valid"

    bad_kernel = jnp.full((5, 3), 2.0, dtype=jnp.float32)
    invalid_report = diagnostics.validate_projection_invariants(
        **_valid_projection_inputs(kernel=bad_kernel),
        mode="row_normalize",
    )
    assert invalid_report["field_admissibility"]["kernel_row_normalization_valid"] is False
    assert (
        invalid_report["field_admissibility"]["kernel_row_stochastic_status"]
        == "row_sum_invalid"
    )

    density_report = diagnostics.validate_projection_invariants(
        **_valid_projection_inputs(kernel=bad_kernel),
        mode="density_preserving",
    )
    assert density_report["field_admissibility"]["kernel_row_normalization_valid"] is None
    assert (
        density_report["field_admissibility"]["kernel_row_stochastic_status"]
        == "mode_valid_density_preserving"
    )


def test_row_stochastic_status_reports_traced_under_jit() -> None:
    seen: list[str] = []

    def fn(kernel: jax.Array) -> jax.Array:
        report = diagnostics.validate_projection_invariants(
            **_valid_projection_inputs(kernel=kernel),
            mode="row_normalize",
        )
        seen.append(report["field_admissibility"]["kernel_row_stochastic_status"])
        return report["field_admissibility"]["kernel_row_sum_max_abs_error_v024"]

    k = jnp.full((5, 3), 1.0 / 3.0, dtype=jnp.float32)
    jax.jit(fn)(k)
    assert seen == ["traced"]


def test_validate_projection_invariants_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        diagnostics.validate_projection_invariants(
            **_valid_projection_inputs(),
            mode="bogus_mode",
        )


def test_test_kernel_row_normalization_fixed_kernel_inside_jit() -> None:
    valid_kernel = jnp.full((5, 3), 1.0 / 3.0, dtype=jnp.float32)
    invalid_kernel = jnp.full((5, 3), 2.0, dtype=jnp.float32)

    def check_fixed(x: jax.Array, kernel: jax.Array) -> jax.Array:
        res = diagnostics._test_kernel_row_normalization(kernel)
        assert type(res["kernel_row_normalization_valid"]) is bool
        assert type(res["kernel_row_sum_max_abs_error"]) is float
        return x * float(res["kernel_row_normalization_valid"])

    assert float(jax.jit(lambda x: check_fixed(x, valid_kernel))(2.0)) == 2.0
    assert float(jax.jit(lambda x: check_fixed(x, invalid_kernel))(2.0)) == 0.0


def test_test_kernel_row_normalization_empty_kernel() -> None:
    empty = jnp.zeros((0, 3), dtype=jnp.float32)
    res = diagnostics._test_kernel_row_normalization(empty)
    assert res["kernel_row_normalization_valid"] is True
    assert res["kernel_row_sum_max_abs_error"] == 0.0
    assert res["kernel_row_stochastic_valid"] is True

    # Also safe under jit with traced empty kernel.
    out = jax.jit(
        lambda k: diagnostics._test_kernel_row_normalization(k)["kernel_row_sum_max_abs_error"]
    )(empty)
    assert float(out) == 0.0


def test_test_kernel_row_normalization_rejects_non_2d_kernel() -> None:
    with pytest.raises(ValueError, match="kernel must be 2D"):
        diagnostics._test_kernel_row_normalization(jnp.ones((3,), dtype=jnp.float32))
    with pytest.raises(ValueError, match="kernel must be 2D"):
        diagnostics._test_kernel_row_normalization(jnp.ones((2, 2, 2), dtype=jnp.float32))


def test_observation_operator_chain_rejects_extra_key_collisions() -> None:
    for key in (
        "execution_form",
        "operator_chain",
        "amplitude_semantics",
        "validation_status",
        "physical_claim",
    ):
        with pytest.raises(ValueError, match="override core receipt keys"):
            diagnostics.observation_operator_chain(
                execution_form="fused",
                source={"identity": "s"},
                field={"identity": "f"},
                probe={"identity": "p"},
                extra={key: "spoofed"},
            )

    ok = diagnostics.observation_operator_chain(
        execution_form="fused",
        source={"identity": "s"},
        field={"identity": "f"},
        probe={"identity": "p"},
        extra={"output_identity": "custom"},
    )
    assert ok["output_identity"] == "custom"


@pytest.mark.parametrize(
    "name,expected_identity",
    [
        ("meg_proxy", "meg_relative_proxy"),
        ("eeg_proxy", "eeg_proxy"),
        ("MEG", "meg_relative_proxy"),
        ("my-eeg-out", "eeg_proxy"),
        ("eeg_meg_proxy", "meg_relative_proxy"),
        ("omega_band", "omega_band"),
        ("peeg_test", "peeg_test"),
        ("omega", "omega"),
        ("peeg", "peeg"),
    ],
)
def test_linear_readout_observation_receipt_word_boundary_matching(
    name: str, expected_identity: str
) -> None:
    receipt = diagnostics.linear_readout_observation_receipt(
        name=name,
        leadfield_status="proxy",
        matrix_shape=(4, 3),
    )
    assert receipt["output_identity"] == expected_identity


def test_validate_projection_invariants_guards_ndim_2() -> None:
    base = _valid_projection_inputs()
    with pytest.raises(ValueError, match="sources must be 2D"):
        diagnostics.validate_projection_invariants(**{**base, "sources": jnp.ones((3,))})
    with pytest.raises(ValueError, match="kernel must be 2D"):
        diagnostics.validate_projection_invariants(**{**base, "kernel": jnp.ones((5,))})


@pytest.mark.parametrize(
    "field_name,expected_warning",
    [
        ("sources", "non_finite_sources"),
        ("positions", "non_finite_positions"),
        ("kernel", "non_finite_kernel"),
        ("source_proxy", "non_finite_source_proxy"),
        ("phi_e_proxy", "non_finite_phi_e_proxy"),
        ("csd_proxy", "non_finite_csd_proxy"),
        ("lfp_proxy", "non_finite_lfp_proxy"),
    ],
)
def test_validate_projection_invariants_warns_on_all_non_finite_arrays(
    field_name: str, expected_warning: str
) -> None:
    inputs = _valid_projection_inputs()
    arr = inputs[field_name]
    inputs[field_name] = arr.at[0, 0].set(jnp.nan)
    report = diagnostics.validate_projection_invariants(**inputs, mode="row_normalize")
    assert expected_warning in report["warnings"]


def test_validate_projection_invariants_warns_on_all_shape_mismatches() -> None:
    base = _valid_projection_inputs()

    bad_kernel = jnp.full((5, 2), 0.5, dtype=jnp.float32)
    assert "kernel_shape_mismatch" in diagnostics.validate_projection_invariants(
        **{**base, "kernel": bad_kernel}
    )["warnings"]

    assert "positions_shape_not_N_by_3" in diagnostics.validate_projection_invariants(
        **{**base, "positions": jnp.zeros((2, 3), dtype=jnp.float32)}
    )["warnings"]

    for name, expected in (
        ("source_proxy", "source_proxy_shape_mismatch"),
        ("phi_e_proxy", "phi_e_proxy_shape_mismatch"),
        ("csd_proxy", "csd_proxy_shape_mismatch"),
        ("lfp_proxy", "lfp_proxy_shape_mismatch"),
    ):
        report = diagnostics.validate_projection_invariants(
            **{**base, name: jnp.ones((4, 2), dtype=jnp.float32)}
        )
        assert expected in report["warnings"]


# --- solvers_guards ---
# Regression tests for overflow, scalar shape, bool, and receipt digest guards in solvers.py.


def test_poisson_1d_nonfinite_a_frob_denom_fails_closed():
    """Overflow of a_frob (and hence denom_num) to inf must not report numerical_converged=True."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    _, _, man = experimental_poisson_1d(sources, 1e20, 1.0, precision="float32")
    assert man["numerical_backward_error"] is None
    assert man["numerical_converged"] is False
    assert man["convergence_status"] == "failed"


def test_poisson_1d_nonfinite_b_norm_fails_closed():
    """Overflow of b_norm to inf in float32 must not report source_compatible=True."""
    # [2.5e38, 2.5e38, 0.0] has L2 norm > float32 max (~3.4e38) so b_norm is inf,
    # while b - b_perp is constant ~1.67e38 with finite float32 L2 norm (~2.89e38).
    sources = jnp.array([2.5e38, 2.5e38, 0.0], dtype=jnp.float32)
    _, _, man = experimental_poisson_1d(sources, 1.0, 1.0, precision="float32")
    assert man["source_compatibility_error"] is None
    assert man["source_compatible"] is False
    assert man["relative_residual_norm"] is None
    assert man["convergence_status"] == "failed"


@pytest.mark.parametrize("bad_dx", [np.array([0.1]), np.array([0.1, 0.2]), np.ones((2, 1))])
def test_poisson_1d_rejects_non_scalar_dx_eager(bad_dx):
    """Non-scalar dx must raise ValueError eagerly."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="scalar"):
        experimental_poisson_1d(sources, 1.0, bad_dx)


def test_poisson_1d_rejects_non_scalar_dx_traced():
    """Non-scalar dx must raise ValueError under jax.jit."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn = jax.jit(lambda dx: experimental_poisson_1d(sources, 1.0, dx)[0])
    with pytest.raises(ValueError, match="scalar"):
        fn(jnp.array([0.1, 0.2], dtype=jnp.float32))


@pytest.mark.parametrize(
    "bad_bool",
    [True, False, np.bool_(True), np.bool_(False), np.array(True), jnp.array(True)],
)
def test_poisson_1d_rejects_bool_dx_and_conductivity(bad_bool):
    """Boolean scalars and 0-d bool arrays must be rejected for dx and conductivity."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, 1.0, bad_bool)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, bad_bool, 0.1)


def test_poisson_1d_rejects_bool_array_conductivity():
    """1-d bool array conductivity must be rejected."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, np.array([True, True]), 0.1)
    with pytest.raises(ValueError):
        experimental_poisson_1d(sources, jnp.array([True, True]), 0.1)


def test_poisson_1d_rejects_traced_bool_dx_and_conductivity():
    """Traced 0-d bool inputs must be rejected under jax.jit."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn_dx = jax.jit(lambda d: experimental_poisson_1d(sources, 1.0, d)[0])
    fn_c = jax.jit(lambda c: experimental_poisson_1d(sources, c, 0.1)[0])
    with pytest.raises(ValueError):
        fn_dx(jnp.array(True))
    with pytest.raises(ValueError):
        fn_c(jnp.array(True))


@pytest.mark.parametrize(
    "bad_z",
    [True, False, np.bool_(True), np.array(True)],
)
def test_neuron_table_bridge_rejects_bool_z(bad_z):
    """Boolean z values in neuron_table must raise ValueError."""
    rows = [{"z": bad_z}, {"z": 2.0}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"z_min": False},
        {"z_min": np.bool_(False)},
        {"z_min": np.array(False)},
        {"z_max": True},
        {"z_max": np.bool_(True)},
        {"z_max": np.array(True)},
    ],
)
def test_neuron_table_bridge_rejects_bool_z_bounds(kwargs):
    """Boolean z_min or z_max must raise ValueError."""
    rows = [{"z": 0.2}, {"z": 0.8}]
    with pytest.raises(ValueError):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4, **kwargs)


@pytest.mark.parametrize("bad_digest", ["caf\u00e9", "\u03b1\u03b2\u03b3", "0" * 63 + "\u2603", None, 123])
def test_poisson_manifest_provenance_handles_non_ascii_digest(bad_digest):
    """Non-ASCII or non-string receipt digests must return UNKNOWN without raising TypeError."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    phi, _, man = experimental_poisson_1d(sources, 1.0, 1.0, precision="float32")
    tampered = dict(man)
    tampered["receipt"] = dict(man["receipt"], digest=bad_digest)
    assert poisson_manifest_provenance(tampered, phi) == "UNKNOWN"


def test_poisson_1d_jit_accepts_list_of_float_tracers_conductivity():
    """jax.jit must trace conductivity passed as a list of scalar float tracers without device_get failure."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn = jax.jit(lambda c0, c1: experimental_poisson_1d(sources, [c0, c1], 0.5)[:2])
    phi, residual = fn(jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(2.0, dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(phi))
    assert jnp.all(jnp.isfinite(residual))


def test_poisson_1d_jit_rejects_list_with_bool_tracer_conductivity():
    """jax.jit must reject conductivity list containing a bool tracer leaf."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    fn = jax.jit(lambda c0, c1: experimental_poisson_1d(sources, [c0, c1], 0.5)[0])
    with pytest.raises(ValueError, match="boolean"):
        fn(jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(True))


@pytest.mark.parametrize(
    "bad_cond",
    [
        [1.0, True],
        (1.0, False),
        [jnp.array(True), jnp.array(1.0)],
        np.array([1.0, True], dtype=object),
        np.array(True, dtype=object),
    ],
)
def test_poisson_1d_rejects_mixed_or_object_bool_conductivity(bad_cond):
    """Mixed bool/float sequences and object-dtype bool arrays must be rejected for conductivity."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d(sources, bad_cond, 0.1)


@pytest.mark.parametrize(
    "bad_dx",
    [
        np.array(True, dtype=object),
        np.array(False, dtype=object),
    ],
)
def test_poisson_1d_rejects_object_bool_dx(bad_dx):
    """Object-dtype 0-d bool arrays must be rejected for dx."""
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d(sources, 1.0, bad_dx)


@pytest.mark.parametrize(
    "bad_z",
    [
        np.array(True, dtype=object),
        np.array(False, dtype=object),
    ],
)
def test_neuron_table_bridge_rejects_object_bool_z(bad_z):
    """Object-dtype bool arrays in neuron_table z must raise ValueError."""
    rows = [{"z": bad_z}, {"z": 2.0}]
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"z_min": np.array(False, dtype=object)},
        {"z_max": np.array(True, dtype=object)},
    ],
)
def test_neuron_table_bridge_rejects_object_bool_z_bounds(kwargs):
    """Object-dtype bool arrays for z_min/z_max must raise ValueError."""
    rows = [{"z": 0.2}, {"z": 0.8}]
    with pytest.raises(ValueError, match="boolean"):
        experimental_poisson_1d_from_neuron_table(rows, np.array([1.0, -1.0]), 1.0, 4, **kwargs)


def test_poisson_1d_sanitizes_nonfinite_relative_metrics_when_b_norm_finite(monkeypatch):
    """Finite b_norm with overflowed residual must sanitize non-finite relative metrics to None for JSON safety."""
    orig_norm = jnp.linalg.norm
    sources = jnp.array([1.0, 0.0, -1.0], dtype=jnp.float32)

    def _fake_norm(x, *args, **kwargs):
        arr = jnp.asarray(x)
        # Force residual (first norm call) and b - b_perp (last norm call) to overflow while b_norm stays finite.
        if _fake_norm.calls in (0, 4):
            _fake_norm.calls += 1
            return jnp.asarray(jnp.inf, dtype=arr.dtype)
        _fake_norm.calls += 1
        return orig_norm(x, *args, **kwargs)

    _fake_norm.calls = 0
    monkeypatch.setattr(jnp.linalg, "norm", _fake_norm)
    _, _, man = experimental_poisson_1d(sources, 1.0, 1.0, precision="float32")
    assert man["relative_residual_norm"] is None
    assert man["source_compatibility_error"] is None
    assert man["source_compatible"] is False
    assert man["convergence_status"] == "failed"
    json.dumps(
        {
            "relative_residual_norm": man["relative_residual_norm"],
            "source_compatibility_error": man["source_compatibility_error"],
            "numerical_backward_error": man["numerical_backward_error"],
        },
        allow_nan=False,
    )


# --- proxy_guards ---
# Guard and numerical-contract tests for jaxfne.fields.proxy.


@contextmanager
def _x64_enabled():
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


class _StubModel:
    def __init__(self, positions, column_height_mm=None):
        self.params = {"positions": positions}
        if column_height_mm is not None:
            self.params["column_height_mm"] = column_height_mm


# ============================================================================
# spectrolaminar_psd fallback scaling and dt_ms validation
# ============================================================================
@pytest.mark.parametrize("n_samples", [512, 513])
def test_spectrolaminar_psd_fallback_matches_one_sided_density(monkeypatch, n_samples):
    """Fallback periodogram must match one-sided density scaling (unit^2 / Hz)."""

    def _fail_welch(x, fs_hz, *, nperseg=256, freq_max_hz=None):
        raise ValueError("forced fallback")

    monkeypatch.setattr(vis_core, "welch_psd", _fail_welch)
    dt_ms = 0.5
    fs = 1000.0 / dt_ms
    t = np.arange(n_samples) * (dt_ms / 1000.0)
    rng = np.random.default_rng(7)
    x = (np.sin(2.0 * np.pi * 40.0 * t) + 0.25 * rng.standard_normal(n_samples)).astype(np.float32)

    freqs, psd = spectrolaminar_psd(x, dt_ms=dt_ms, n_freqs=64, freq_min=5.0, freq_max=150.0)
    ref_f, ref_pxx = scipy_signal.periodogram(
        x, fs=fs, window="boxcar", detrend="constant", scaling="density"
    )
    expected = np.interp(np.asarray(freqs, dtype=np.float64), ref_f, ref_pxx)
    np.testing.assert_allclose(np.asarray(psd[:, 0]), expected, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True])
def test_spectrolaminar_psd_rejects_invalid_dt_ms(bad_dt):
    sig = np.ones((64, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="dt_ms"):
        spectrolaminar_psd(sig, dt_ms=bad_dt)


# ============================================================================
# spectrolaminar_readout subsampling order and n_contacts validation
# ============================================================================
def test_spectrolaminar_readout_preserves_depth_order_and_spans_range():
    """Subsampled contacts must stay ordered by depth and span shallow to deep."""
    depths = np.array([0.9, -0.6, 0.3, -0.2, 0.7, -0.9, 0.1, 0.5, -0.4, 0.8])
    n = len(depths)
    rng = np.random.default_rng(11)
    sig = rng.standard_normal((400, n)).astype(np.float32)
    neurons = {"area": ["V1"] * n, "pos_from_l4": depths}

    readout = spectrolaminar_readout(sig, neurons, area="V1", n_contacts=4, dt_ms=0.5)
    pos = np.asarray(readout["pos_from_l4"])
    assert pos.shape == (4,)
    assert np.all(np.diff(pos) >= 0.0), f"expected depth-ordered contacts, got {pos}"
    assert float(pos[0]) == pytest.approx(float(depths.min()))
    assert float(pos[-1]) == pytest.approx(float(depths.max()))


@pytest.mark.parametrize("bad_contacts", [0, -2, False, 2.5])
def test_spectrolaminar_readout_rejects_invalid_n_contacts(bad_contacts):
    sig = np.ones((100, 6), dtype=np.float32)
    neurons = {"area": ["V1"] * 6, "pos_from_l4": np.linspace(-0.5, 0.5, 6)}
    with pytest.raises(ValueError, match="n_contacts"):
        spectrolaminar_readout(sig, neurons, area="V1", n_contacts=bad_contacts)


# ============================================================================
# JIT tracer handling for CanonicalSource, width, and column_height_mm
# ============================================================================
def test_project_laminar_sources_jit_with_traced_width_and_column_height():
    sources = jnp.ones((16, 4), dtype=jnp.float32)
    positions = jnp.array(
        [[0.0, 0.0, 0.2], [0.0, 0.0, 0.5], [0.0, 0.0, 0.8], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )

    fn = jax.jit(
        lambda s, p, w, h: project_laminar_sources(
            s, p, n_contacts=6, width=w, column_height_mm=h
        )
    )
    out = fn(sources, positions, jnp.float32(0.15), jnp.float32(2.0))
    assert out.lfp_proxy.shape == (16, 6)
    assert out.diagnostics == {}
    assert bool(jnp.all(jnp.isfinite(out.lfp_proxy)))


def test_project_model_sources_jit_with_canonical_source_and_traced_width():
    positions = jnp.array(
        [[0.0, 0.0, 0.1], [0.0, 0.0, 0.4], [0.0, 0.0, 0.7], [0.0, 0.0, 0.9]],
        dtype=jnp.float32,
    )
    model = _StubModel(positions, column_height_mm=2.0)

    def _run(src, w):
        q = CanonicalSource(data=src, representation="relative", source_mode="test")
        return project_model_sources(model, q, n_contacts=5, width=w)

    out = jax.jit(_run)(jnp.ones((12, 4), dtype=jnp.float32), jnp.float32(0.12))
    assert out.lfp_proxy.shape == (12, 5)
    assert out.diagnostics == {}
    assert bool(jnp.all(jnp.isfinite(out.lfp_proxy)))


# ============================================================================
# cable_filter_sources validation
# ============================================================================
@pytest.mark.parametrize("bad_order", [True, False, 0, -1, 1.5, 2.0, float("nan")])
def test_cable_filter_sources_rejects_invalid_order(bad_order):
    sources = jnp.ones((16, 3), dtype=jnp.float32)
    tau_s = jnp.full((3,), 0.002, dtype=jnp.float32)
    with pytest.raises(ValueError, match="order"):
        cable_filter_sources(sources, tau_s, dt_ms=0.5, order=bad_order)


@pytest.mark.parametrize("bad_tau", [0.0, -0.001, float("nan"), float("inf")])
def test_cable_filter_sources_rejects_nonpositive_or_nonfinite_tau(bad_tau):
    sources = jnp.ones((16, 2), dtype=jnp.float32)
    tau_s = jnp.array([0.002, bad_tau], dtype=jnp.float32)
    with pytest.raises(ValueError, match="tau_s"):
        cable_filter_sources(sources, tau_s, dt_ms=0.5)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), True])
def test_cable_filter_sources_rejects_invalid_dt_ms(bad_dt):
    sources = jnp.ones((16, 2), dtype=jnp.float32)
    tau_s = jnp.full((2,), 0.002, dtype=jnp.float32)
    with pytest.raises(ValueError, match="dt_ms"):
        cable_filter_sources(sources, tau_s, dt_ms=bad_dt)


# ============================================================================
# csd_tensor ndim, dtype promotion, and dz validation
# ============================================================================
def test_csd_tensor_supports_1d_and_3d_and_promotes_integers():
    quad_1d = jnp.arange(6, dtype=jnp.int32) ** 2
    csd_1d = csd_tensor(quad_1d, dz=0.5)
    assert csd_1d.shape == (6,)
    assert jnp.issubdtype(csd_1d.dtype, jnp.floating)
    # Interior d^2(k^2)/dk^2 = 2 -> -(2)/dz^2 = -8
    np.testing.assert_allclose(np.asarray(csd_1d[1:-1]), -8.0, rtol=1e-5)

    phi_3d = jnp.broadcast_to(quad_1d.astype(jnp.float32), (2, 4, 6))
    csd_3d = csd_tensor(phi_3d, dz=0.5)
    assert csd_3d.shape == (2, 4, 6)
    np.testing.assert_allclose(np.asarray(csd_3d[..., 1:-1]), -8.0, rtol=1e-5)


def test_csd_tensor_rejects_scalar_input():
    with pytest.raises(ValueError, match="at least 1 dimension"):
        csd_tensor(jnp.float32(1.0), dz=0.1)


@pytest.mark.parametrize("bad_dz", [0.0, float("nan"), float("inf"), True])
def test_csd_tensor_rejects_invalid_dz(bad_dz):
    phi = jnp.ones((4, 5), dtype=jnp.float32)
    with pytest.raises(ValueError, match="dz"):
        csd_tensor(phi, dz=bad_dz)


# ============================================================================
# project_laminar_sources input validation
# ============================================================================
def test_project_laminar_sources_validates_shapes_and_scalars():
    sources = jnp.ones((10, 4), dtype=jnp.float32)
    positions = jnp.zeros((4, 3), dtype=jnp.float32)

    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        project_laminar_sources(sources, jnp.zeros((4, 2), dtype=jnp.float32))
    with pytest.raises(ValueError, match=r"\(T, N\)"):
        project_laminar_sources(jnp.ones((4,), dtype=jnp.float32), positions)
    with pytest.raises(ValueError, match=r"\(T, N\)"):
        project_laminar_sources(jnp.ones((10, 3), dtype=jnp.float32), positions)
    for bad_contacts in (0, -1, False, 1.5):
        with pytest.raises(ValueError, match="n_contacts"):
            project_laminar_sources(sources, positions, n_contacts=bad_contacts)
    for bad_width in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="width"):
            project_laminar_sources(sources, positions, width=bad_width)
    for bad_h in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="column_height_mm"):
            project_laminar_sources(sources, positions, column_height_mm=bad_h)


# ============================================================================
# dtype propagation under x64 and exponential_synaptic_trace tau validation
# ============================================================================
@pytest.mark.parametrize("bad_tau", [0.0, -1.0, float("nan"), float("inf"), True])
def test_exponential_synaptic_trace_rejects_invalid_tau_ms(bad_tau):
    spikes = jnp.ones((16, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="tau_ms"):
        exponential_synaptic_trace(spikes, tau_ms=bad_tau, dt_ms=0.5)


def test_proxy_helpers_preserve_float64_under_x64_and_float32_otherwise():
    with _x64_enabled():
        spikes64 = jnp.ones((64, 3), dtype=jnp.float64)
        w64 = jnp.eye(3, dtype=jnp.float64)
        trace64 = exponential_synaptic_trace(spikes64, tau_ms=5.0, dt_ms=0.5)
        assert trace64.dtype == jnp.float64
        curr64 = synaptic_current(spikes64, w64, tau_ms=5.0, dt_ms=0.5)
        assert curr64.dtype == jnp.float64
        src64, _ = filtered_spike_source(
            spikes64, {"cell_type": ["E", "PV", "E"]}, tau_ms=5.0, dt_ms=0.5
        )
        assert src64.dtype == jnp.float64

        spikes32 = jnp.ones((64, 3), dtype=jnp.float32)
        assert exponential_synaptic_trace(spikes32, tau_ms=5.0, dt_ms=0.5).dtype == jnp.float32

        sig64 = np.random.default_rng(0).standard_normal((256, 2)).astype(np.float64)
        freqs64, psd64 = spectrolaminar_psd(sig64, dt_ms=0.5, n_freqs=32)
        assert freqs64.dtype == jnp.float64
        assert psd64.dtype == jnp.float64
        bp64 = spectrolaminar_bandpower(psd64, freqs64)
        assert bp64["alpha_beta"].dtype == jnp.float64

        ro64 = spectrolaminar_readout(
            sig64,
            {"area": ["V1", "V1"], "pos_from_l4": np.array([-0.2, 0.2], dtype=np.float64)},
            area="V1",
            n_freqs=32,
            dt_ms=0.5,
        )
        assert ro64["freq_hz"].dtype == np.float64
        assert ro64["relative_power"].dtype == np.float64
        assert ro64["alpha_beta"].dtype == np.float64
        assert ro64["gamma"].dtype == np.float64

        tau64 = cable_filter_tau(["E", "PV"], jnp.array([0.2, 0.8], dtype=jnp.float64))
        assert tau64.dtype == jnp.float64


# ============================================================================
# cross_area_coherence 1D and frequency bound validation
# ============================================================================
def test_cross_area_coherence_rejects_non_1d_and_bad_freq_args():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(320)
    y = rng.standard_normal(320)

    with pytest.raises(ValueError, match="1D"):
        cross_area_coherence(x.reshape(16, 20), y.reshape(16, 20), dt_ms=0.5)
    with pytest.raises(ValueError, match="1D"):
        cross_area_coherence(x.reshape(1, -1), y, dt_ms=0.5)
    for bad_n_freqs in (0, -4, False, 10.5):
        with pytest.raises(ValueError, match="n_freqs"):
            cross_area_coherence(x, y, dt_ms=0.5, n_freqs=bad_n_freqs)
    # dt_ms=0.5 -> fs=2000 Hz, Nyquist=1000 Hz
    for fmin, fmax in (
        (-1.0, 50.0),
        (50.0, 50.0),
        (80.0, 50.0),
        (1.0, 1001.0),
        (float("nan"), 50.0),
        (1.0, float("inf")),
    ):
        with pytest.raises(ValueError, match="freq"):
            cross_area_coherence(x, y, dt_ms=0.5, freq_min=fmin, freq_max=fmax)


# ============================================================================
# construct_source_tensor dtype promotion, shape check, and spike_proxy report
# ============================================================================
@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bool_])
def test_construct_source_tensor_promotes_int_and_bool_before_scale(dtype):
    arr = jnp.array([[1, 0], [1, 1]], dtype=dtype)
    src_a, _ = construct_source_tensor(
        mode="total_membrane_current_proxy",
        total_membrane_current=arr,
        scale=0.5,
    )
    assert src_a.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(src_a), [[0.5, 0.0], [0.5, 0.5]])

    src_b, _ = construct_source_tensor(
        mode="decomposed_cap_ion_plus_synaptic_proxy",
        decomposed_cap_ion=arr,
        synaptic_current=arr,
        scale=0.25,
    )
    assert src_b.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(src_b), [[0.5, 0.0], [0.5, 0.5]])

    src_s, rep_s = construct_source_tensor(
        mode="spike_proxy",
        spike_proxy=arr,
        scale=0.5,
    )
    assert src_s.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(src_s), [[0.5, 0.0], [0.5, 0.5]])
    assert rep_s["double_count_evidence"]["synaptic_term"] == "not_applicable_spike_proxy"


def test_construct_source_tensor_rejects_decomposed_shape_mismatch():
    cap_ion = jnp.ones((4, 3), dtype=jnp.float32)
    syn = jnp.ones((1, 3), dtype=jnp.float32)
    with pytest.raises(ValueError, match="shape"):
        construct_source_tensor(
            mode="decomposed_cap_ion_plus_synaptic_proxy",
            decomposed_cap_ion=cap_ion,
            synaptic_current=syn,
        )


# ============================================================================
# cable_filter_sources tau_s rank check and cable_filter_report edge cases
# ============================================================================
@pytest.mark.parametrize("bad_tau_shape", [(), (3, 1), (1, 3)])
def test_cable_filter_sources_rejects_non_1d_tau_s(bad_tau_shape):
    sources = jnp.ones((8, 3), dtype=jnp.float32)
    tau_s = jnp.full(bad_tau_shape, 0.002, dtype=jnp.float32)
    with pytest.raises(ValueError, match="1D"):
        cable_filter_sources(sources, tau_s, dt_ms=0.5)


def test_cable_filter_report_handles_empty_and_nonpositive_and_overflow():
    empty_rep = cable_filter_report(jnp.array([], dtype=jnp.float32))
    assert empty_rep["tau_s_mean"] is None
    assert empty_rep["tau_s_min"] is None
    assert empty_rep["tau_s_max"] is None
    assert empty_rep["cutoff_hz_mean"] is None

    zero_rep = cable_filter_report(jnp.array([0.0, 0.01], dtype=jnp.float32))
    assert zero_rep["cutoff_hz_mean"] is None

    neg_rep = cable_filter_report(jnp.array([-0.01, 0.01], dtype=jnp.float32))
    assert neg_rep["cutoff_hz_mean"] is None

    tiny_rep = cable_filter_report(np.array([1e-320], dtype=np.float64))
    assert tiny_rep["cutoff_hz_mean"] is None


# ============================================================================
# filtered_spike_source rank and cell_type length checks
# ============================================================================
def test_filtered_spike_source_validates_spikes_ndim_and_cell_types():
    with pytest.raises(ValueError, match="2D"):
        filtered_spike_source(jnp.ones((8,), dtype=jnp.float32), {"cell_type": ["E"]})
    with pytest.raises(ValueError, match="cell_type"):
        filtered_spike_source(jnp.ones((8, 3), dtype=jnp.float32), {"cell_type": ["E", "PV"]})


# ============================================================================
# population_rate rejects bool and np.bool_ dt_ms
# ============================================================================
@pytest.mark.parametrize("bad_dt", [True, np.bool_(True), False, np.bool_(False)])
def test_population_rate_rejects_bool_dt_ms(bad_dt):
    spikes = jnp.ones((10, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="dt_ms"):
        population_rate(spikes, dt_ms=bad_dt)


# ============================================================================
# LinearReadout __post_init__ validates W.ndim == 2
# ============================================================================
@pytest.mark.parametrize("bad_w_shape", [(4,), (2, 3, 4)])
def test_linear_readout_rejects_non_2d_weights(bad_w_shape):
    with pytest.raises(ValueError, match="2D"):
        LinearReadout(name="bad", W=jnp.ones(bad_w_shape, dtype=jnp.float32))


# ============================================================================
# spectrolaminar_similarity empty gamma and mismatched correlation lengths
# ============================================================================
def test_spectrolaminar_similarity_handles_empty_gamma_and_mismatched_lengths():
    ro_empty_gamma = {"alpha_beta": np.array([0.8, 0.2]), "gamma": np.array([])}
    assert spectrolaminar_similarity(ro_empty_gamma) == 50.0

    ro_ok = {"alpha_beta": np.array([0.8, 0.2]), "gamma": np.array([0.2, 0.8])}
    assert spectrolaminar_similarity(ro_ok, np.array([0.8, 0.2]), np.array([])) == 50.0

    ro_mismatch = {"alpha_beta": np.array([0.8, 0.5, 0.2]), "gamma": np.array([0.2, 0.8])}
    score = spectrolaminar_similarity(ro_mismatch)
    assert np.isfinite(score)
    assert 0.0 <= score <= 100.0


# ============================================================================
# validate_source_field_status negated calibration strings
# ============================================================================
@pytest.mark.parametrize(
    "status,expected",
    [
        ("not_calibrated", False),
        ("non_calibrated", False),
        ("not-calibrated", False),
        ("non calibrated", False),
        ("un_calibrated", False),
        ("uncalibrated_izhikevich_native_current", False),
        ("calibrated_and_uncalibrated", False),
        ("recalibrated", False),
        ("calibrated", True),
        ("calibrated_empirical", True),
    ],
)
def test_validate_source_field_status_calibration_tokens(status, expected):
    report = validate_source_field_status(
        None,
        cfg_metadata={"source_calibration_status": status},
    )
    assert report["is_calibrated"] is expected


# ============================================================================
# make_laminar_connectivity local_decay_m and empty-area exclusions
# ============================================================================
@pytest.mark.parametrize("bad_decay", [0.0, -0.001, float("nan"), float("inf"), True])
def test_make_laminar_connectivity_rejects_invalid_local_decay_m(bad_decay):
    import pandas as pd

    neurons = pd.DataFrame(
        {"area": ["V1", "V1"], "layer": ["L2", "L4"], "cell_type": ["E", "E"]}
    )
    pos = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="local_decay_m"):
        make_laminar_connectivity(neurons, pos, local_decay_m=bad_decay)


def test_make_laminar_connectivity_excludes_empty_area_from_ff_fb():
    import pandas as pd

    # Empty-area neuron L2 E -> V2 (rank 1) L4 E would have delta=1 if "" got rank 0.
    # Also V2 (rank 1) L2 E -> empty-area L5 E would have delta=-1 (FB) if "" got rank 0.
    neurons = pd.DataFrame(
        {
            "area": ["", "V1", "V2"],
            "layer": ["L2", "L4", "L4"],
            "cell_type": ["E", "E", "E"],
        }
    )
    pos = np.zeros((3, 3), dtype=np.float32)
    out = make_laminar_connectivity(
        neurons, pos, seed=0, p_feedforward=1.0, p_feedback=1.0, p_local_e=0.0
    )
    W = np.asarray(out["W"])
    assert np.all(W[:, 0] == 0.0)
    assert np.all(W[0, :] == 0.0)

    neurons_fb = pd.DataFrame(
        {
            "area": ["", "V1", "V2"],
            "layer": ["L5", "L4", "L2"],
            "cell_type": ["E", "E", "E"],
        }
    )
    out_fb = make_laminar_connectivity(
        neurons_fb, pos, seed=0, p_feedforward=1.0, p_feedback=1.0, p_local_e=0.0
    )
    W_fb = np.asarray(out_fb["W"])
    assert np.all(W_fb[0, :] == 0.0)
    assert np.all(W_fb[:, 0] == 0.0)


# ============================================================================
# csd_tensor rejects complex inputs
# ============================================================================
@pytest.mark.parametrize("cdtype", [jnp.complex64])
def test_csd_tensor_rejects_complex_input(cdtype):
    phi = jnp.array([[1.0 + 2.0j, 2.0 + 1.0j, 3.0 + 0.0j, 4.0 - 1.0j]], dtype=cdtype)
    with pytest.raises(ValueError, match="complex"):
        csd_tensor(phi, dz=0.5)


# --- spectral_field_guards ---
# Regression tests for spectral and field_spectral numerical and domain guards.


def test_spectrolaminar_psd_nan_propagates_and_tiny_float32_preserved():
    freqs = jnp.array([10.0, 20.0], dtype=jnp.float32)

    # NaN in signal must propagate to PSD rather than collapsing to 0.
    sig_nan = jnp.ones((1, 16, 2), dtype=jnp.float32).at[0, 3, 1].set(jnp.nan)
    psd_nan = np.asarray(spectrolaminar_psd_jax(sig_nan, fs=1000.0, freqs=freqs))
    assert np.all(np.isfinite(psd_nan[:, 0]))
    assert np.all(np.isnan(psd_nan[:, 1]))

    # Sub-1e-19 float32 amplitudes whose squares underflow to 0 must stay nonzero.
    scale = np.float32(1e-25)
    base = jnp.ones((1, 16, 1), dtype=jnp.float32)
    ref = np.asarray(spectrolaminar_psd_jax(base, fs=1000.0, freqs=freqs))
    got = np.asarray(spectrolaminar_psd_jax(base * scale, fs=1000.0, freqs=freqs))
    assert np.all(got > 0.0)
    np.testing.assert_allclose(got, ref * scale, rtol=1e-5)

    # Exact zero still has finite zero AD gradient.
    zeros = jnp.zeros((1, 16, 1), dtype=jnp.float32)
    grad = np.asarray(jax.grad(lambda s: jnp.sum(spectrolaminar_psd_jax(s, 1000.0, freqs)))(zeros))
    assert np.all(np.isfinite(grad)) and np.all(grad == 0.0)


def test_spectrolaminar_psd_rejects_empty_time_and_handles_hann_n1_and_complex():
    freqs = jnp.array([10.0, 20.0], dtype=jnp.float32)

    for win in ("rectangular", "hann"):
        with pytest.raises(ValueError, match="n_steps"):
            spectrolaminar_psd_jax(jnp.zeros((1, 0, 2), dtype=jnp.float32), 1000.0, freqs, window=win)

    # Periodic Hann with n_steps == 1 matches scipy's hann(1, fftbins=True) == [1.0].
    sig_one = jnp.full((1, 1, 2), 3.0, dtype=jnp.float32)
    psd_one = np.asarray(spectrolaminar_psd_jax(sig_one, 1000.0, freqs, window="hann"))
    np.testing.assert_allclose(psd_one, 3.0, rtol=1e-6)

    # Complex signal with Hann window must preserve imaginary component and precision.
    with jax.enable_x64():
        t = jnp.arange(64, dtype=jnp.float64) / 1000.0
        sig_imag = (1j * jnp.exp(1j * 2.0 * jnp.pi * 25.0 * t))[None, :, None].astype(jnp.complex128)
        f64 = jnp.array([25.0, 50.0], dtype=jnp.float64)
        psd_hann = spectrolaminar_psd_jax(sig_imag, 1000.0, f64, window="hann")
        assert psd_hann.dtype == jnp.float64
        # Compare against explicit periodic Hann DFT oracle in float64.
        w = np.hanning(65)[:-1]
        spec = np.exp(-1j * 2.0 * np.pi * (np.array([25.0, 50.0])[:, None] / 1000.0) * np.arange(64)[None, :])
        ref = np.abs(spec @ (np.asarray(sig_imag[0, :, 0]) * w)) / 64.0
        np.testing.assert_allclose(np.asarray(psd_hann[:, 0]), ref, rtol=1e-12)
        assert float(psd_hann[0, 0]) > 0.4


def test_bandpower_masks_out_of_band_nonfinite_and_propagates_in_band_nan():
    freqs = jnp.array([5.0, 15.0, 20.0, 50.0], dtype=jnp.float32)
    band = jnp.array([10.0, 30.0], dtype=jnp.float32)

    # Out-of-band NaN / Inf must not poison in-band profile.
    psd_oob = jnp.array(
        [
            [jnp.nan, jnp.inf],
            [1.0, 2.0],
            [3.0, 2.0],
            [jnp.inf, jnp.nan],
        ],
        dtype=jnp.float32,
    )
    bp = np.asarray(bandpower_jax(psd_oob, freqs, band))
    np.testing.assert_allclose(bp, np.array([1.0, 1.0]), rtol=1e-6)

    # In-band NaN must propagate instead of silently returning zeros.
    psd_inb = jnp.array(
        [
            [1.0, 1.0],
            [jnp.nan, 2.0],
            [2.0, 2.0],
            [1.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    bp_nan = np.asarray(bandpower_jax(psd_inb, freqs, band))
    assert np.all(np.isnan(bp_nan))


def test_readout_kernel_normalizes_small_psd_without_floor_and_handles_zero():
    freqs = jnp.array([15.0, 40.0], dtype=jnp.float32)
    ab = jnp.array([10.0, 25.0], dtype=jnp.float32)
    gm = jnp.array([30.0, 60.0], dtype=jnp.float32)

    # Small PSD below 1e-12 must still sum to 1 across depth.
    psd_small = jnp.array([[1e-18, 3e-18], [2e-18, 2e-18]], dtype=jnp.float32)
    out = spectrolaminar_readout_kernel_jax(psd_small, freqs, ab, gm)
    rel = np.asarray(out["relative_power"])
    np.testing.assert_allclose(rel, np.array([[0.25, 0.75], [0.5, 0.5]]), rtol=1e-6)
    np.testing.assert_allclose(rel.sum(axis=1), np.ones(2), rtol=1e-6)

    # Exact zero row yields 0 with zero finite gradient; NaN propagates.
    psd_zero = jnp.zeros((2, 2), dtype=jnp.float32)
    out_z = spectrolaminar_readout_kernel_jax(psd_zero, freqs, ab, gm)
    assert np.all(np.asarray(out_z["relative_power"]) == 0.0)
    g = np.asarray(
        jax.grad(lambda p: jnp.sum(spectrolaminar_readout_kernel_jax(p, freqs, ab, gm)["relative_power"]))(
            psd_zero
        )
    )
    assert np.all(np.isfinite(g)) and np.all(g == 0.0)

    psd_nan = jnp.array([[jnp.nan, 1.0], [1.0, 2.0]], dtype=jnp.float32)
    rel_nan = np.asarray(spectrolaminar_readout_kernel_jax(psd_nan, freqs, ab, gm)["relative_power"])
    assert np.all(np.isnan(rel_nan[0]))
    np.testing.assert_allclose(rel_nan[1], np.array([1.0 / 3.0, 2.0 / 3.0]), rtol=1e-6)


def test_aperiodic_spectral_peak_ignores_nonfinite_peak_bins_and_rejects_all_nonfinite():
    freqs = np.linspace(10.0, 150.0, 141)
    pxx = 100.0 / (10.0 + freqs**1.5)
    # Plant a clear finite peak at 45 Hz and poison an earlier bin with NaN and another with Inf.
    pxx_dirty = pxx.copy()
    pxx_dirty[freqs == 25.0] = np.nan
    pxx_dirty[freqs == 30.0] = np.inf
    pxx_dirty[freqs == 45.0] *= 20.0
    res = aperiodic_spectral_peak(
        freqs, pxx_dirty, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0
    )
    assert res["peak_freq_Hz"] == pytest.approx(45.0)
    assert np.isfinite(res["peak_excess"])

    # If every bin inside the peak search band is non-finite, raise ValueError.
    pxx_bad = pxx.copy()
    pxx_bad[(freqs >= 20.0) & (freqs <= 80.0)] = np.nan
    with pytest.raises(ValueError, match="no finite power bins"):
        aperiodic_spectral_peak(
            freqs, pxx_bad, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0
        )


def test_welch_numpy_validates_window_overlap_n1_and_complex():
    x = np.linspace(0.0, 1.0, 64)
    with pytest.raises(ValueError, match="nperseg"):
        welch_numpy(x, 100.0, 0, 0)
    with pytest.raises(ValueError, match="nperseg"):
        welch_numpy(x, 100.0, -4, 0)
    with pytest.raises(ValueError, match="noverlap"):
        welch_numpy(x, 100.0, 16, -1)
    with pytest.raises(ValueError, match="noverlap"):
        welch_numpy(x, 100.0, 16, 16)
    with pytest.raises(ValueError, match="noverlap"):
        welch_numpy(x, 100.0, 16, 20)
    with pytest.raises(ValueError, match="real"):
        welch_numpy(x + 1j * x, 100.0, 16, 8)

    # nperseg == 1 matches scipy's hann(1, fftbins=True) == [1.0] convention.
    x_small = np.array([2.0, -2.0, 2.0])
    f, p = welch_numpy(x_small, 10.0, 1, 0)
    np.testing.assert_allclose(f, np.array([0.0]))
    np.testing.assert_allclose(p, np.array([4.0 / 10.0]), rtol=1e-12)


def test_cross_to_self_ratio_rejects_fixed_empty_bool_mask_inside_jit():
    phi = jnp.ones((2, 2, 1, 3, 4, 1), dtype=jnp.complex64)
    bad_layer = jnp.array([[True, False, False], [False, False, False]], dtype=jnp.bool_)
    ok_band = jnp.array([[True, True, False, False]], dtype=jnp.bool_)
    with pytest.raises(ValueError, match="layer_masks"):
        jax.jit(lambda p: cross_to_self_power_ratio(p, bad_layer, ok_band)["M"])(phi)

    ok_layer = jnp.array([[True, True, False]], dtype=jnp.bool_)
    bad_band = jnp.array([[False, False, False, False]], dtype=jnp.bool_)
    with pytest.raises(ValueError, match="band_masks"):
        jax.jit(lambda p: cross_to_self_power_ratio(p, ok_layer, bad_band)["M"])(phi)


def test_spectral_field_observation_rejects_zero_length_dimensions():
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((0, 2), dtype=jnp.float32),
            jnp.zeros((2, 3), dtype=jnp.float32),
            jnp.zeros((4, 3, 3), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((2, 0), dtype=jnp.float32),
            jnp.zeros((0, 3), dtype=jnp.float32),
            jnp.zeros((4, 3, 3), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((2, 3), dtype=jnp.float32),
            jnp.zeros((3, 0), dtype=jnp.float32),
            jnp.zeros((4, 0, 0), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="positive"):
        spectral_field_observation(
            jnp.zeros((2, 3, 0), dtype=jnp.float32),
            jnp.zeros((3, 2), dtype=jnp.float32),
            jnp.zeros((0, 2, 2), dtype=jnp.float32),
        )


def test_ref42_window_validates_dt_drop_and_keep():
    assert _ref42_window(1200, 0.01, drop_s=2.0, keep_s=10.0) == (200, 1200)
    for bad_dt in (0.0, -0.01, np.nan, np.inf):
        with pytest.raises(ValueError, match="dt_s"):
            _ref42_window(1000, bad_dt, drop_s=1.0, keep_s=2.0)
    for bad_drop in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="drop_s"):
            _ref42_window(1000, 0.01, drop_s=bad_drop, keep_s=2.0)
    for bad_keep in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="keep_s"):
            _ref42_window(1000, 0.01, drop_s=1.0, keep_s=bad_keep)


def test_spectrolaminar_psd_validates_fs_shapes_and_freqs_dtype():
    sig = jnp.ones((2, 16, 3), dtype=jnp.float32)
    freqs = jnp.array([10.0, 20.0], dtype=jnp.float32)

    for bad_fs in (0.0, -1000.0, float("nan"), float("inf"), float("-inf"), True, False, 1000.0 + 0j, "1000.0"):
        with pytest.raises(ValueError, match="fs"):
            spectrolaminar_psd_jax(sig, fs=bad_fs, freqs=freqs)

    for bad_sig in (
        jnp.ones((16,), dtype=jnp.float32),
        jnp.ones((16, 3), dtype=jnp.float32),
        jnp.ones((1, 2, 16, 3), dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="3-D"):
            spectrolaminar_psd_jax(bad_sig, fs=1000.0, freqs=freqs)

    with pytest.raises(ValueError, match="n_trials"):
        spectrolaminar_psd_jax(jnp.zeros((0, 16, 3), dtype=jnp.float32), fs=1000.0, freqs=freqs)
    with pytest.raises(ValueError, match="n_contacts"):
        spectrolaminar_psd_jax(jnp.zeros((2, 16, 0), dtype=jnp.float32), fs=1000.0, freqs=freqs)

    with pytest.raises(ValueError, match="real"):
        spectrolaminar_psd_jax(sig, fs=1000.0, freqs=jnp.array([10.0 + 1j, 20.0], dtype=jnp.complex64))
    for bad_freqs in (jnp.array(10.0, dtype=jnp.float32), jnp.array([[10.0, 20.0]], dtype=jnp.float32)):
        with pytest.raises(ValueError, match="1-D"):
            spectrolaminar_psd_jax(sig, fs=1000.0, freqs=bad_freqs)

    # Integer and low-precision freqs promote to at least float32 before phase reduction.
    t = jnp.arange(256, dtype=jnp.float32) / 1000.0
    tone = jnp.sin(2.0 * jnp.pi * 25.0 * t)[None, :, None]
    ref = np.asarray(spectrolaminar_psd_jax(tone, fs=1000.0, freqs=jnp.array([25.0, 50.0], dtype=jnp.float32)))
    got_i32 = np.asarray(spectrolaminar_psd_jax(tone, fs=1000.0, freqs=jnp.array([25, 50], dtype=jnp.int32)))
    got_f16 = np.asarray(spectrolaminar_psd_jax(tone, fs=1000.0, freqs=jnp.array([25.0, 50.0], dtype=jnp.float16)))
    np.testing.assert_allclose(got_i32, ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got_f16, ref, rtol=1e-6, atol=1e-6)

    with jax.enable_x64():
        t64 = jnp.arange(256, dtype=jnp.float64) / 1000.0
        tone64 = jnp.sin(2.0 * jnp.pi * 25.0 * t64)[None, :, None]
        f32 = jnp.array([25.0, 50.0], dtype=jnp.float32)
        f64 = jnp.array([25.0, 50.0], dtype=jnp.float64)
        got64 = spectrolaminar_psd_jax(tone64, fs=1000.0, freqs=f32)
        ref64 = spectrolaminar_psd_jax(tone64, fs=1000.0, freqs=f64)
        assert got64.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(got64), np.asarray(ref64), rtol=1e-12, atol=1e-12)


def test_bandpower_and_readout_kernel_require_band_range_shape_two():
    psd = jnp.ones((4, 3), dtype=jnp.float32)
    freqs = jnp.array([5.0, 15.0, 25.0, 40.0], dtype=jnp.float32)
    ok_band = jnp.array([10.0, 30.0], dtype=jnp.float32)

    for bad_band in (
        jnp.array(10.0, dtype=jnp.float32),
        jnp.array([10.0], dtype=jnp.float32),
        jnp.array([10.0, 20.0, 30.0], dtype=jnp.float32),
        jnp.array([[10.0], [20.0]], dtype=jnp.float32),
    ):
        with pytest.raises(ValueError, match="band_range"):
            bandpower_jax(psd, freqs, bad_band)
        with pytest.raises(ValueError, match="alpha_beta_range"):
            spectrolaminar_readout_kernel_jax(psd, freqs, bad_band, ok_band)
        with pytest.raises(ValueError, match="gamma_range"):
            spectrolaminar_readout_kernel_jax(psd, freqs, ok_band, bad_band)


def test_welch_numpy_validates_fs_integer_args_and_1d():
    x = np.linspace(0.0, 1.0, 64)
    for bad_fs in (0.0, -10.0, np.nan, np.inf, True, False, 10.0 + 0j, "10.0"):
        with pytest.raises(ValueError, match="fs"):
            welch_numpy(x, bad_fs, 16, 8)
    for bad_nperseg in (True, False, 16.0, 16.5, "16"):
        with pytest.raises(ValueError, match="nperseg"):
            welch_numpy(x, 100.0, bad_nperseg, 0)
    for bad_noverlap in (True, False, 8.0, 8.5, "8"):
        with pytest.raises(ValueError, match="noverlap"):
            welch_numpy(x, 100.0, 16, bad_noverlap)
    for bad_x in (np.array(1.0), np.ones((4, 16))):
        with pytest.raises(ValueError, match="1-D"):
            welch_numpy(bad_x, 100.0, 4, 2)


def test_rate_welch_psd_validates_parameters_and_rate_shape():
    rate = np.sin(2.0 * np.pi * 10.0 * np.arange(400) * 0.005)
    for bad_dt in (0.0, -0.005, np.nan, np.inf, True, False, 0.005 + 0j):
        with pytest.raises(ValueError, match="dt"):
            rate_welch_psd(rate, bad_dt, win_s=1.0, overlap_frac=0.5)
    for bad_win in (0.0, -1.0, np.nan, np.inf, True, False):
        with pytest.raises(ValueError, match="win_s"):
            rate_welch_psd(rate, 0.005, win_s=bad_win, overlap_frac=0.5)
    for bad_ov in (-0.1, 1.0, 1.5, np.nan, np.inf, True, False):
        with pytest.raises(ValueError, match="overlap_frac"):
            rate_welch_psd(rate, 0.005, win_s=1.0, overlap_frac=bad_ov)
    with pytest.raises(ValueError, match="real"):
        rate_welch_psd(rate + 1j * rate, 0.005, win_s=1.0, overlap_frac=0.5)
    with pytest.raises(ValueError, match="1-D"):
        rate_welch_psd(np.ones((2, 200)), 0.005, win_s=1.0, overlap_frac=0.5)


def test_fit_aperiodic_and_peak_validate_inputs_and_overflow(monkeypatch):
    freqs = np.linspace(10.0, 150.0, 141)
    pxx = 100.0 / (10.0 + freqs**1.5)
    keep = np.ones_like(freqs, dtype=bool)

    # Lists are accepted; default k_min=0.0 remains valid.
    pars = fit_aperiodic(freqs.tolist(), pxx.tolist(), keep.tolist())
    assert len(pars) == 3

    for bad_kmin in (-0.1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="k_min"):
            fit_aperiodic(freqs, pxx, keep, k_min=bad_kmin)
    with pytest.raises(ValueError, match="init_k"):
        fit_aperiodic(freqs, pxx, keep, k_min=2.0, init_k=1.0)
    for bad_chi_bounds in ((2.0, 2.0), (3.0, 1.0), (True, 5.0)):
        with pytest.raises(ValueError, match="chi_bounds"):
            fit_aperiodic(freqs, pxx, keep, chi_bounds=bad_chi_bounds)
    for bad_chi_bounds in (
        (1.0,),
        (0.0, 1.0, 2.0),
        (1.0, 2.0, 3.0),
        b"12",
        bytearray(b"12"),
        1,
        (x for x in (0.0, 5.0)),
    ):
        with pytest.raises(ValueError, match="chi_bounds must be a 2-tuple"):
            fit_aperiodic(freqs, pxx, keep, chi_bounds=bad_chi_bounds, init_chi=49.5)
    with pytest.raises(ValueError, match="init_chi"):
        fit_aperiodic(freqs, pxx, keep, chi_bounds=(0.0, 2.0), init_chi=3.0)
    with pytest.raises(ValueError, match="real"):
        fit_aperiodic(freqs + 1j, pxx, keep)
    with pytest.raises(ValueError, match="real"):
        fit_aperiodic(freqs, pxx + 1j, keep)

    # Negative/zero frequencies inside search band must not produce NaN argmax hijack.
    freqs_neg = np.concatenate([[-10.0, 0.0], freqs])
    pxx_neg = np.concatenate([[1.0, 1.0], pxx.copy()])
    pxx_neg[freqs_neg == 45.0] *= 20.0
    res_neg = aperiodic_spectral_peak(
        freqs_neg.tolist(), pxx_neg.tolist(), fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=-20.0, band_hi_hz=80.0
    )
    assert res_neg["peak_freq_Hz"] == pytest.approx(45.0)
    with pytest.raises(ValueError, match="no finite power bins"):
        aperiodic_spectral_peak(
            np.array([-5.0, 0.0, 10.0, 20.0, 30.0]),
            np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
            fit_lo_hz=10.0, fit_hi_hz=30.0, band_lo_hz=-10.0, band_hi_hz=0.0,
        )
    with pytest.raises(ValueError, match="real"):
        aperiodic_spectral_peak(freqs + 1j, pxx, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0)

    # Overflow in 10.0 ** aperiodic_log10(...) must clamp cleanly without warning or OverflowError.
    import warnings

    import jaxfne.analysis.spectral as spec_mod

    monkeypatch.setattr(spec_mod, "fit_aperiodic", lambda *a, **kw: (400.0, 1.0, 1.0))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        res_ov = aperiodic_spectral_peak(
            freqs, pxx, fit_lo_hz=10.0, fit_hi_hz=150.0, band_lo_hz=20.0, band_hi_hz=80.0
        )
    assert res_ov["background_Hz"] == np.finfo(float).max
    assert np.isfinite(res_ov["peak_excess"])
    assert not any("overflow" in str(w.message).lower() for w in rec)


def test_ref42_early_window_check_input_validation_and_constant_e_lfp(monkeypatch):
    import jaxfne.analysis.spectral as spec_mod

    # Window validation runs before fs division and kernel allocation.
    with pytest.raises(ValueError, match="dt_s"):
        ref42_lfp(np.zeros((10, 3)), 0.0, drop_s=0.1, keep_s=0.5)
    with pytest.raises(ValueError, match="dt_s"):
        ref42_phase_delay(np.zeros((10, 3)), 0.0, 35.0, drop_s=0.1, keep_s=0.5)

    def _forbid_kernel_alloc(*args, **kwargs):
        raise AssertionError("kernel allocated before _ref42_window check")

    monkeypatch.setattr(spec_mod._np, "arange", _forbid_kernel_alloc)
    with pytest.raises(ValueError, match="window"):
        ref42_lfp(np.zeros((10, 3)), 0.001, drop_s=0.1, keep_s=1.0)
    with pytest.raises(ValueError, match="window"):
        ref42_phase_delay(np.zeros((10, 3)), 0.001, 35.0, drop_s=0.1, keep_s=1.0)
    monkeypatch.undo()

    with pytest.raises(ValueError, match="lfp_sigma_ms"):
        ref42_lfp(np.zeros((100, 3)), 0.01, drop_s=0.1, keep_s=0.5, lfp_sigma_ms=True)

    counts = np.zeros((1200, 3), dtype=float)
    counts[:, 1] = 1.0
    counts[:, 2] = 2.0
    with pytest.raises(ValueError, match="real"):
        ref42_phase_delay(counts.astype(complex), 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    bad_nan = counts.copy()
    bad_nan[5, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ref42_phase_delay(bad_nan, 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    for bad_order in (True, False, 4.0, 2.5, 0, -2):
        with pytest.raises(ValueError, match="butter_order"):
            ref42_phase_delay(counts, 0.001, 35.0, drop_s=0.1, keep_s=0.5, butter_order=bad_order)
    for bad_f in (0.0, -35.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="f_peak_hz"):
            ref42_phase_delay(counts, 0.001, bad_f, drop_s=0.1, keep_s=0.5)
    for bad_h in (0.0, -5.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="half_band_hz"):
            ref42_phase_delay(counts, 0.001, 35.0, half_band_hz=bad_h, drop_s=0.1, keep_s=0.5)

    # All-zero E spikes (np.ptp(x) == 0.0) returns undefined phases/delay rather than fake 0 phase.
    out_zero = ref42_phase_delay(counts, 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    assert out_zero["delay_ms"] is None
    assert out_zero["phase_PV_rad"] is None
    assert out_zero["phase_SOM_rad"] is None
    assert out_zero["n_spikes_PV"] == 500
    assert out_zero["n_spikes_SOM"] == 1000

    # Constant nonzero E spikes also have zero peak-to-peak LFP.
    counts_const = counts.copy()
    counts_const[:, 0] = 3.0
    out_const = ref42_phase_delay(counts_const, 0.001, 35.0, drop_s=0.1, keep_s=0.5)
    assert out_const["delay_ms"] is None
    assert out_const["phase_PV_rad"] is None
    assert out_const["phase_SOM_rad"] is None


def test_pairwise_phase_consistency_rejects_complex_phases():
    with pytest.raises(ValueError, match="real"):
        pairwise_phase_consistency([np.array([0.1, 0.2 + 1j])])
    with pytest.raises(ValueError, match="real"):
        pairwise_phase_consistency([[0.0, 1.0j]])


# --- head_guards ---
# Regression and input-guard tests for jaxfne.fields.head.


class _StubSignals:
    def __init__(self, sources):
        self.sources = sources


class _StubModel_head_guards:
    def __init__(self, positions):
        self.params = {"positions": positions}


# ---------------------------------------------------------------------------
# Finding 1: promote integer / low-precision inputs before casting parameters
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("src_dtype", [jnp.int32, jnp.float16])
def test_signals_dipole_promotes_low_precision_sources_with_dendrite_length(src_dtype):
    q_f32 = jnp.asarray([[1.0, -2.0], [3.0, 1.0]], dtype=jnp.float32)
    q_low = q_f32.astype(src_dtype)
    pos = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    length = 0.5
    got = signals_dipole(_StubSignals(q_low), _StubModel_head_guards(pos), dendrite_length=length)
    want = signals_dipole(_StubSignals(q_f32), _StubModel_head_guards(pos), dendrite_length=length)
    assert got.dtype == jnp.float32
    assert np.abs(np.asarray(got)).max() > 0.0
    assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("pos_dtype", [jnp.int32, jnp.float16])
def test_line_source_lfp_promotes_low_precision_positions_and_gl_quadrature(pos_dtype):
    # Fractional dendrite_length, electrode_xy, and contact_depths must not be truncated
    # to zero when positions are int32/float16, and the Gauss-Legendre small-ratio branch
    # (|L| < 0.5 * r0) must run in float32 rather than integer dtype.
    q_f32 = jnp.asarray([[1.0, -2.0], [0.0, 3.0]], dtype=jnp.float32)
    pos_f32 = jnp.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 2.0]], dtype=jnp.float32)
    pos_low = pos_f32.astype(pos_dtype)
    q_low = q_f32.astype(pos_dtype)
    depths = [0.5, 1.5]
    length = 0.2
    exy = (0.5, 0.0)

    got = line_source_lfp(
        q_low,
        pos_low,
        depths,
        length,
        min_distance=0.1,
        electrode_xy=exy,
        conductivity=0.5,
    )
    want = line_source_lfp(
        q_f32,
        pos_f32,
        depths,
        length,
        min_distance=0.1,
        electrode_xy=exy,
        conductivity=0.5,
    )
    assert got.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(got)))
    assert np.abs(np.asarray(got)).max() > 0.0
    assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Finding 2: eeg_sphere_leadfield checks dipole radius against min electrode radius
# ---------------------------------------------------------------------------
def test_eeg_sphere_leadfield_checks_dipole_against_min_electrode_radius():
    # Radii spread is 0.05% (within the 0.1% spherical tolerance).
    # Mean radius is 0.10000, min radius is 0.09995.
    elec = np.asarray(
        [
            [0.09995, 0.0, 0.0],
            [-0.09995, 0.0, 0.0],
            [0.0, 0.10005, 0.0],
            [0.0, -0.10005, 0.0],
        ],
        dtype=np.float32,
    )
    dipole_pos = np.asarray([[0.0, 0.0, 0.09998]], dtype=np.float32)
    dipole_ori = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="inside the electrode sphere"):
        eeg_sphere_leadfield(elec, dipole_pos, dipole_ori, conductivity_s_per_m=0.33)


# ---------------------------------------------------------------------------
# Finding 3: finite & non-bool domain checks in folded_sphere_surface / sphere_sensor_cap
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_radius",
    [float("nan"), float("inf"), float("-inf"), 0.0, -0.05, True, np.bool_(True), jnp.bool_(True), 10**400],
)
def test_folded_sphere_surface_rejects_bad_radius(bad_radius):
    with pytest.raises(ValueError):
        folded_sphere_surface(4, radius_m=bad_radius)


@pytest.mark.parametrize(
    "bad_amp",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.01,
        0.068,
        0.1,
        False,
        np.bool_(False),
        jnp.bool_(True),
        jnp.bool_(False),
        10**400,
    ],
)
def test_folded_sphere_surface_rejects_bad_fold_amplitude(bad_amp):
    with pytest.raises(ValueError):
        folded_sphere_surface(4, radius_m=0.068, fold_amplitude_m=bad_amp)


@pytest.mark.parametrize(
    "bad_deg",
    [float("nan"), float("inf"), float("-inf"), 0.0, -10.0, 180.1, True, np.bool_(True), jnp.bool_(True), 10**400],
)
def test_folded_sphere_surface_rejects_bad_max_polar_deg(bad_deg):
    with pytest.raises(ValueError):
        folded_sphere_surface(4, max_polar_deg=bad_deg)


@pytest.mark.parametrize(
    "bad_radius",
    [float("nan"), float("inf"), float("-inf"), 0.0, -0.1, True, np.bool_(True), jnp.bool_(True), 10**400],
)
def test_sphere_sensor_cap_rejects_bad_radius(bad_radius):
    with pytest.raises(ValueError):
        sphere_sensor_cap(4, bad_radius)


@pytest.mark.parametrize(
    "bad_deg",
    [float("nan"), float("inf"), float("-inf"), 0.0, -5.0, 180.1, True, np.bool_(True), jnp.bool_(True), 10**400],
)
def test_sphere_sensor_cap_rejects_bad_max_polar_deg(bad_deg):
    with pytest.raises(ValueError):
        sphere_sensor_cap(4, 0.1, max_polar_deg=bad_deg)


def test_surface_and_cap_accept_boundary_values():
    pos, nrm = folded_sphere_surface(4, fold_amplitude_m=0.0, max_polar_deg=180.0)
    assert pos.shape == (4, 3) and nrm.shape == (4, 3)
    spos, snrm = sphere_sensor_cap(4, 0.1, max_polar_deg=180.0)
    assert spos.shape == (4, 3) and snrm.shape == (4, 3)


# ---------------------------------------------------------------------------
# Finding 4: tile_column_dipoles rejects T < 1
# ---------------------------------------------------------------------------
def test_tile_column_dipoles_rejects_empty_time_axis():
    real = jnp.zeros((3, 0), dtype=jnp.float32)
    with pytest.raises(ValueError, match="T >= 1"):
        tile_column_dipoles(real, 4, jax.random.PRNGKey(0))


# ---------------------------------------------------------------------------
# Finding 5: reject bool / np.bool_ / 0-D bool arrays in numeric/axis/count guards
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_cond", [10**400, jnp.bool_(True)])
def test_eeg_sphere_leadfield_rejects_overflow_and_jnp_bool_conductivity(bad_cond):
    elec, _ = sphere_sensor_cap(4, 0.1, 120.0)
    dip_pos = jnp.asarray([[0.0, 0.0, 0.05]], dtype=jnp.float32)
    dip_ori = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float32)
    with pytest.raises(ValueError):
        eeg_sphere_leadfield(elec, dip_pos, dip_ori, conductivity_s_per_m=bad_cond)


@pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), jnp.bool_(False)])
def test_bool_rejected_for_axis_and_scalar_guards(bad_bool):
    q = jnp.ones((2, 2), dtype=jnp.float32)
    pos = jnp.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.5]], dtype=jnp.float32)
    depths = jnp.asarray([0.0, 0.5], dtype=jnp.float32)
    elec, _ = sphere_sensor_cap(4, 0.1, 120.0)
    dip_pos = jnp.asarray([[0.0, 0.0, 0.05]], dtype=jnp.float32)
    dip_ori = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float32)

    with pytest.raises(ValueError):
        column_dipole(q, pos, axis=bad_bool)
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, depths, 0.1, min_distance=0.02, axis=bad_bool)
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, depths, 0.1, min_distance=0.02, conductivity=bad_bool)
    with pytest.raises(ValueError):
        line_source_lfp(q, pos, depths, 0.1, min_distance=bad_bool)
    with pytest.raises(ValueError):
        eeg_sphere_leadfield(elec, dip_pos, dip_ori, conductivity_s_per_m=bad_bool)


@pytest.mark.parametrize("bad_bool", [True, np.bool_(True), jnp.bool_(True)])
def test_bool_rejected_for_count_and_index_guards(bad_bool):
    real = jnp.ones((3, 5), dtype=jnp.float32)
    mask = jnp.asarray([True, False, False, False])
    with pytest.raises(ValueError):
        folded_sphere_surface(bad_bool)
    with pytest.raises(ValueError):
        sphere_sensor_cap(bad_bool, 0.1)
    with pytest.raises(ValueError):
        tile_column_dipoles(real, bad_bool, jax.random.PRNGKey(0))
    with pytest.raises(ValueError):
        tile_column_dipoles(
            real,
            4,
            jax.random.PRNGKey(0),
            in_phase=mask,
            in_phase_realization=bad_bool,
        )


def test_false_rejected_for_in_phase_realization():
    real = jnp.ones((3, 5), dtype=jnp.float32)
    mask = jnp.asarray([True, False, False, False])
    for bad_idx in (False, np.bool_(False), jnp.bool_(False)):
        with pytest.raises(ValueError):
            tile_column_dipoles(
                real,
                4,
                jax.random.PRNGKey(0),
                in_phase=mask,
                in_phase_realization=bad_idx,
            )


# ---------------------------------------------------------------------------
# Finding 6: shape and axis validation in column_dipole & signals_dipole
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_pos_shape", [(2, 2), (2, 4)])
def test_column_dipole_requires_positions_with_3_columns(bad_pos_shape):
    q = jnp.ones((3, 2), dtype=jnp.float32)
    pos = jnp.zeros(bad_pos_shape, dtype=jnp.float32)
    with pytest.raises(ValueError):
        column_dipole(q, pos)


def test_signals_dipole_checks_positions_and_axis_with_dendrite_length():
    q = jnp.ones((3, 2), dtype=jnp.float32)
    pos_ok = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    with pytest.raises(ValueError):
        signals_dipole(_StubSignals(q), _StubModel_head_guards(pos_ok[:1]), dendrite_length=0.5)
    with pytest.raises(ValueError):
        signals_dipole(_StubSignals(q), _StubModel_head_guards(jnp.zeros((2, 2), dtype=jnp.float32)), dendrite_length=0.5)
    with pytest.raises(ValueError):
        signals_dipole(_StubSignals(q), _StubModel_head_guards(pos_ok), axis=3, dendrite_length=0.5)
    with pytest.raises(ValueError):
        signals_dipole(_StubSignals(q), _StubModel_head_guards(pos_ok), axis=True, dendrite_length=0.5)
