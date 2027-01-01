"""Regression and input-guard tests for jaxfne.fields.head."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from jaxfne.fields.head import (
    column_dipole,
    eeg_sphere_leadfield,
    folded_sphere_surface,
    line_source_lfp,
    signals_dipole,
    sphere_sensor_cap,
    tile_column_dipoles,
)


class _StubSignals:
    def __init__(self, sources):
        self.sources = sources


class _StubModel:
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
    got = signals_dipole(_StubSignals(q_low), _StubModel(pos), dendrite_length=length)
    want = signals_dipole(_StubSignals(q_f32), _StubModel(pos), dendrite_length=length)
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
        signals_dipole(_StubSignals(q), _StubModel(pos_ok[:1]), dendrite_length=0.5)
    with pytest.raises(ValueError):
        signals_dipole(_StubSignals(q), _StubModel(jnp.zeros((2, 2), dtype=jnp.float32)), dendrite_length=0.5)
    with pytest.raises(ValueError):
        signals_dipole(_StubSignals(q), _StubModel(pos_ok), axis=3, dendrite_length=0.5)
    with pytest.raises(ValueError):
        signals_dipole(_StubSignals(q), _StubModel(pos_ok), axis=True, dendrite_length=0.5)
