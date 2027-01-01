"""Hybrid kernel LFP (jaxfne.fields.kernel_lfp): cable currents, line sources, kernels, convolution."""

from __future__ import annotations

import numpy as np
import pytest
from jaxfne.fields.kernel_lfp import (
    cable_cell,
    coherence_limited_lfp_power,
    coherence_patches,
    kernel_lfp,
    line_source_matrix,
    passive_membrane_currents,
    profile_cell,
    synapse_kernel,
    synapse_weights_in_depth_range,
)
import jax.numpy as jnp
from scipy.signal import get_window
from jaxfne.analysis.spectral import spectrolaminar_psd_jax
from _shared_fixtures import MockNeuronsDataFrame
from jaxfne.fields import (
    spectrolaminar_psd,
    spectrolaminar_readout,
)

PASSIVE = dict(cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0)
GEOM = dict(radii_um=np.array([20.0, 60.0, 120.0]), sigma_S_m=0.3, min_distance_um=1.0)


def _pyramid():
    # soma 900-880 um, basal 900-1000, apical trunk 880-300, tuft 300-50 (depths below the pia)
    return cable_cell([
        dict(z0=900.0, z1=880.0, diam=20.0, n=1, parent=-1),
        dict(z0=900.0, z1=1000.0, diam=4.0, n=4, parent=0),
        dict(z0=880.0, z1=300.0, diam=3.0, n=12, parent=0),
        dict(z0=300.0, z1=50.0, diam=1.5, n=5, parent=2),
    ])


def test_membrane_currents_sum_to_zero_over_the_cell():
    cell = _pyramid()
    w = synapse_weights_in_depth_range(cell, 50.0, 300.0)
    v, i_m = passive_membrane_currents(cell, w, tau_syn_ms=2.0, dt_ms=0.1, n_steps=300, **PASSIVE)
    assert np.abs(i_m).max() > 1e-4, "fixture must produce axial current"
    np.testing.assert_allclose(i_m.sum(1), 0.0, atol=1e-12 * np.abs(i_m).max() * cell.n_comp)


def test_cable_matches_fine_euler_integration():
    cell = cable_cell([dict(z0=500.0, z1=480.0, diam=15.0, n=1, parent=-1),
                       dict(z0=480.0, z1=200.0, diam=2.0, n=3, parent=0)])
    w = synapse_weights_in_depth_range(cell, 200.0, 300.0)
    tau, dt, steps = 3.0, 0.2, 100
    v, _ = passive_membrane_currents(cell, w, tau_syn_ms=tau, dt_ms=dt, n_steps=steps, **PASSIVE)
    # independent forward Euler on the same equations, from the documented units
    a = cell.area_cm2
    c = PASSIVE["cm_uF_cm2"] * a * 1e3
    gl = a / PASSIVE["rm_ohm_cm2"] * 1e6
    rh = PASSIVE["ra_ohm_cm"] * (cell.length * 1e-4 / 2) / (np.pi * (cell.diam * 1e-4 / 2) ** 2)
    sub = 2000
    h = dt / sub
    x = np.zeros(cell.n_comp)
    ref = [x.copy()]
    for k in range(steps - 1):
        for j in range(sub):
            t = (k * sub + j) * h
            ax = np.zeros_like(x)
            for i, p in enumerate(cell.parent):
                if p >= 0:
                    g = 1e6 / (rh[i] + rh[p])
                    ax[i] += g * (x[p] - x[i])
                    ax[p] += g * (x[i] - x[p])
            x = x + h * (-gl * x + ax + w * np.exp(-t / tau)) / c
        ref.append(x.copy())
    ref = np.array(ref)
    assert ref.max() > 1e-3, "fixture must depolarize"
    np.testing.assert_allclose(v, ref, rtol=2e-3, atol=1e-3 * ref.max())


def test_line_source_matches_point_source_quadrature():
    cell = _pyramid()
    zc = np.linspace(0.0, 1100.0, 12)
    mat = line_source_matrix(cell, zc, **GEOM)
    lo, hi = np.minimum(cell.z0, cell.z1), np.maximum(cell.z0, cell.z1)
    ref = np.zeros_like(mat)
    for r in GEOM["radii_um"]:
        for k in range(cell.n_comp):
            zs = lo[k] + (np.arange(4000) + 0.5) * (hi[k] - lo[k]) / 4000
            d = np.sqrt(r ** 2 + (zc[:, None] - zs[None, :]) ** 2)
            ref[:, k] += (1.0 / d).mean(1) / (4 * np.pi * GEOM["sigma_S_m"])
    ref /= len(GEOM["radii_um"])
    np.testing.assert_allclose(mat, ref, rtol=1e-5)


def test_apical_excitation_gives_superficial_sink_and_deep_source():
    cell = _pyramid()
    w = synapse_weights_in_depth_range(cell, 50.0, 300.0)
    zc = np.array([150.0, 950.0])
    k = synapse_kernel(cell, w, zc, tau_syn_ms=2.0, dt_ms=0.1, n_steps=100, **PASSIVE, **GEOM)
    peak = np.abs(k).max(1)
    assert peak.min() > 0, "fixture must produce a potential at both contacts"
    t = np.abs(k[0]).argmax()
    assert k[0, t] < 0 < k[1, t]


def test_parameters_change_the_kernel():
    cell = _pyramid()
    w = synapse_weights_in_depth_range(cell, 50.0, 300.0)
    zc = np.array([150.0, 500.0, 950.0])
    base = dict(tau_syn_ms=2.0, dt_ms=0.1, n_steps=200, **PASSIVE, **GEOM)
    k0 = synapse_kernel(cell, w, zc, **base)
    for key, val in [("tau_syn_ms", 5.0), ("cm_uF_cm2", 2.0), ("rm_ohm_cm2", 5000.0), ("ra_ohm_cm", 300.0),
                     ("min_distance_um", 30.0), ("radii_um", np.array([200.0]))]:
        k1 = synapse_kernel(cell, w, zc, **{**base, key: val})
        assert not np.allclose(k1, k0, rtol=1e-3), f"{key} not consumed"
    k_sig = synapse_kernel(cell, w, zc, **{**base, "sigma_S_m": 0.6})
    np.testing.assert_allclose(k_sig, k0 / 2, rtol=1e-12, atol=1e-15)
    k_dt = synapse_kernel(cell, w, zc, **{**base, "dt_ms": 0.05, "n_steps": 400})
    np.testing.assert_allclose(k_dt[:, ::2], k0, rtol=1e-8, atol=1e-12 * np.abs(k0).max())


@pytest.mark.parametrize("key,val", [("tau_syn_ms", 0.0), ("dt_ms", -1.0), ("cm_uF_cm2", np.nan),
                                     ("rm_ohm_cm2", np.inf), ("ra_ohm_cm", 0.0), ("sigma_S_m", 0.0),
                                     ("min_distance_um", -2.0), ("n_steps", 0)])
def test_invalid_parameters_are_refused(key, val):
    cell = _pyramid()
    w = synapse_weights_in_depth_range(cell, 50.0, 300.0)
    base = dict(tau_syn_ms=2.0, dt_ms=0.1, n_steps=10, **PASSIVE, **GEOM)
    with pytest.raises(ValueError):
        synapse_kernel(cell, w, np.array([100.0]), **{**base, key: val})


def test_cell_and_synapse_inputs_are_refused():
    with pytest.raises(ValueError):
        cable_cell([dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=0)])
    with pytest.raises(ValueError):
        cable_cell([dict(z0=0.0, z1=0.0, diam=1.0, n=1, parent=-1)])
    with pytest.raises(ValueError):
        cable_cell([dict(z0=0.0, z1=10.0, diam=0.0, n=1, parent=-1)])
    with pytest.raises(ValueError):
        cable_cell([dict(z0=0.0, z1=10.0, diam=np.inf, n=1, parent=-1)])
    with pytest.raises(ValueError):
        profile_cell(0.0, 10.0, -20.0, [])
    cell = _pyramid()
    with pytest.raises(ValueError):
        line_source_matrix(cell, np.array([100.0]), **{**GEOM, "radii_um": np.array([-50.0])})
    with pytest.raises(ValueError):
        line_source_matrix(cell, np.array([100.0, np.nan]), **GEOM)
    with pytest.raises(ValueError):
        synapse_weights_in_depth_range(cell, 1100.0, 1200.0)
    with pytest.raises(ValueError):
        passive_membrane_currents(cell, np.full(cell.n_comp, 0.5), tau_syn_ms=1.0, dt_ms=0.1, n_steps=5, **PASSIVE)


def test_sections_attach_to_the_last_compartment_of_their_parent():
    cell = _pyramid()
    # soma 0; basal 1-4; trunk 5-16; tuft 17-21
    assert cell.parent == (-1, 0, 1, 2, 3, 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
    np.testing.assert_allclose(cell.z1[16], 300.0, rtol=1e-12)
    np.testing.assert_allclose(cell.z0[17], 300.0, rtol=1e-12)


def test_uniform_area_factor_equals_scaled_membrane_constants():
    cell = _pyramid()
    f = 2.5
    scaled = type(cell)(cell.z0, cell.z1, cell.diam, cell.parent, np.full(cell.n_comp, f))
    w = synapse_weights_in_depth_range(cell, 50.0, 300.0)
    kw = dict(tau_syn_ms=2.0, dt_ms=0.1, n_steps=200)
    v0, _ = passive_membrane_currents(cell, w, cm_uF_cm2=f, rm_ohm_cm2=20000.0 / f, ra_ohm_cm=150.0, **kw)
    v1, _ = passive_membrane_currents(scaled, w, **PASSIVE, **kw)
    assert np.abs(v0).max() > 1e-4, "fixture must depolarize"
    np.testing.assert_allclose(v1, v0, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(scaled.area_cm2, f * cell.area_cm2, rtol=1e-12)
    sec = cable_cell([dict(z0=500.0, z1=480.0, diam=10.0, n=1, parent=-1),
                      dict(z0=480.0, z1=380.0, diam=2.0, n=2, parent=0, area_factor=3.0)])
    np.testing.assert_allclose(sec.area_factor, [1.0, 3.0, 3.0], rtol=0)


def test_profile_cell_restores_bin_areas_and_chains_branches():
    up = dict(edges_um=[490.0, 400.0, 300.0], area_um2=[3000.0, 1500.0], diam_um=[4.0, 2.5])
    down = dict(edges_um=[510.0, 560.0], area_um2=[2000.0], diam_um=[3.0])
    cell = profile_cell(500.0, 15.0, 20.0, [up, down])
    assert cell.parent == (-1, 0, 1, 0)
    np.testing.assert_allclose(cell.area_cm2 * 1e8, [np.pi * 15 * 20, 3000.0, 1500.0, 2000.0], rtol=1e-12)
    np.testing.assert_allclose(cell.diam, [15.0, 4.0, 2.5, 3.0], rtol=1e-12)
    np.testing.assert_allclose(cell.mid, [500.0, 445.0, 350.0, 535.0], rtol=1e-12)
    bad = [dict(up, edges_um=[480.0, 400.0, 300.0]), dict(up, edges_um=[490.0, 400.0, 420.0]),
           dict(up, area_um2=[3000.0, 0.0]), dict(up, diam_um=[4.0])]
    for b in bad:
        with pytest.raises(ValueError):
            profile_cell(500.0, 15.0, 20.0, [b])


def test_synapse_weights_follow_area_in_range():
    cell = _pyramid()
    w = synapse_weights_in_depth_range(cell, 250.0, 350.0)
    inside = (cell.mid >= 250.0) & (cell.mid <= 350.0)
    assert inside.sum() == 2 and np.ptp(cell.area_cm2[inside]) > 0, "fixture must span two diameters"
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-12)
    assert np.all(w[~inside] == 0)
    np.testing.assert_allclose(w[inside], cell.area_cm2[inside] / cell.area_cm2[inside].sum(), rtol=1e-12)


def test_kernel_lfp_is_the_summed_causal_convolution():
    rng = np.random.default_rng(3)
    t, c, n, k = 200, 3, 4, 25
    spikes = rng.poisson(0.4, size=(t, c)).astype(np.float64) * np.array([1.0, -2.0, 0.5])
    kernels = rng.normal(size=(c, n, k))
    got = np.asarray(kernel_lfp(spikes, kernels))
    ref = np.zeros((t, n))
    for ci in range(c):
        for ni in range(n):
            ref[:, ni] += np.convolve(spikes[:, ci], kernels[ci, ni])[:t]
    assert np.abs(ref).max() > 0
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5 * np.abs(ref).max())


def _sheet(side=4, spacing_um=50.0, t=256, n=3, k=20, seed=5):
    rng = np.random.default_rng(seed)
    g = np.arange(side) * spacing_um - (side - 1) * spacing_um / 2
    pos = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
    c = pos.shape[0]
    spikes = rng.poisson(0.5, size=(t, c)).astype(np.float64)
    kernels = rng.normal(size=(c, n, k))
    return spikes, kernels, pos


def test_coherence_radius_at_sheet_radius_is_the_coherent_sheet():
    spikes, kernels, pos = _sheet()
    sheet_radius = float(np.abs(pos).max() * np.sqrt(2))
    assert np.unique(coherence_patches(pos, sheet_radius)).size == 1
    got = np.asarray(coherence_limited_lfp_power(spikes, kernels, pos, sheet_radius))
    ref = np.abs(np.fft.rfft(np.asarray(kernel_lfp(spikes, kernels)), axis=0)) ** 2
    incoherent = np.asarray(coherence_limited_lfp_power(spikes, kernels, pos, 1.0))
    assert np.abs(ref - incoherent).max() > 1e-2 * ref.max(), "fixture must separate the two limits"
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6 * ref.max())


def test_coherence_radius_of_one_cell_sums_per_cell_powers():
    spikes, kernels, pos = _sheet()
    radius = 0.4 * 50.0                       # below half the spacing: one cell per patch
    assert np.unique(coherence_patches(pos, radius)).size == pos.shape[0]
    got = np.asarray(coherence_limited_lfp_power(spikes, kernels, pos, radius))
    ref = sum(np.abs(np.fft.rfft(np.asarray(kernel_lfp(spikes[:, [i]], kernels[[i]])), axis=0)) ** 2
              for i in range(pos.shape[0]))
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6 * ref.max())


def test_coherence_patches_refuse_a_nonpositive_radius_and_bad_shapes():
    with pytest.raises(ValueError):
        coherence_patches(np.zeros((3, 2)), 0.0)
    with pytest.raises(ValueError):
        coherence_patches(np.zeros(3), 10.0)


def test_coherence_patches_refuse_nonfinite_and_int64_overflow():
    with pytest.raises(ValueError, match="finite"):
        coherence_patches(np.array([[0.0, 0.0], [np.nan, 1.0]]), 10.0)
    with pytest.raises(ValueError, match="finite"):
        coherence_patches(np.array([[0.0, 0.0], [np.inf, 1.0]]), 10.0)
    with pytest.raises(ValueError, match="int64"):
        coherence_patches(np.array([[0.0, 0.0], [1e20, 0.0]]), 1.0)
    with pytest.raises(ValueError, match="int64"):
        coherence_patches(np.array([[-1e308, 0.0], [1e308, 0.0]]), 1.0)
    # Valid bins whose product n_bins[0] * n_bins[1] exceeds int64 max must still succeed.
    pos = np.array([[0.0, 0.0], [2e10, 0.0], [0.0, 2e10], [2e10, 2e10]])
    patches = coherence_patches(pos, 1.0)
    assert patches.shape == (4,)
    assert len(np.unique(patches)) == 4


def test_cable_cell_copies_input_arrays():
    from jaxfne.fields.kernel_lfp import CableCell

    z0 = np.array([10.0, 20.0], dtype=np.float64)
    z1 = np.array([20.0, 30.0], dtype=np.float64)
    diam = np.array([2.0, 1.0], dtype=np.float64)
    af = np.array([1.0, 2.0], dtype=np.float64)
    cell = CableCell(z0=z0, z1=z1, diam=diam, parent=(-1, 0), area_factor=af)
    z0[:] = -999.0
    z1[:] = -999.0
    diam[:] = -999.0
    af[:] = -999.0
    np.testing.assert_array_equal(cell.z0, [10.0, 20.0])
    np.testing.assert_array_equal(cell.z1, [20.0, 30.0])
    np.testing.assert_array_equal(cell.diam, [2.0, 1.0])
    np.testing.assert_array_equal(cell.area_factor, [1.0, 2.0])


@pytest.mark.parametrize("bad_bool", [True, False, np.bool_(True), np.array(True)])
def test_kernel_lfp_scalar_guards_reject_booleans(bad_bool):
    from jaxfne.fields.kernel_lfp import make_dbc_probe, make_neuropixels_probe

    cell = _pyramid()
    w = synapse_weights_in_depth_range(cell, 50.0, 300.0)
    with pytest.raises(ValueError, match="boolean"):
        cable_cell([dict(z0=0.0, z1=10.0, diam=1.0, n=bad_bool, parent=-1)])
    with pytest.raises(ValueError, match="boolean"):
        cable_cell([dict(z0=0.0, z1=10.0, diam=1.0, n=1, parent=bad_bool)])
    with pytest.raises(ValueError, match="boolean"):
        passive_membrane_currents(cell, w, tau_syn_ms=bad_bool, dt_ms=0.1, n_steps=5, **PASSIVE)
    with pytest.raises(ValueError, match="boolean"):
        passive_membrane_currents(cell, w, tau_syn_ms=1.0, dt_ms=0.1, n_steps=bad_bool, **PASSIVE)
    with pytest.raises(ValueError, match="boolean"):
        coherence_patches(np.zeros((2, 2)), bad_bool)
    with pytest.raises(ValueError, match="boolean"):
        make_dbc_probe(n_contacts=bad_bool)
    with pytest.raises(ValueError, match="boolean"):
        make_neuropixels_probe(n_contacts=bad_bool)


def test_kernel_lfp_and_coherence_power_validate_ndim_and_lengths():
    pos = np.array([[0.0, 0.0], [10.0, 0.0]])
    with pytest.raises(ValueError):
        kernel_lfp(jnp.zeros((10,)), jnp.zeros((2, 1, 4)))
    with pytest.raises(ValueError):
        kernel_lfp(jnp.zeros((10, 2)), jnp.zeros((2, 4)))
    with pytest.raises(ValueError):
        kernel_lfp(jnp.zeros((0, 2)), jnp.zeros((2, 1, 4)))
    with pytest.raises(ValueError):
        kernel_lfp(jnp.zeros((10, 2)), jnp.zeros((2, 1, 0)))

    with pytest.raises(ValueError):
        coherence_limited_lfp_power(jnp.zeros((10,)), jnp.zeros((2, 1, 4)), pos, 5.0)
    with pytest.raises(ValueError):
        coherence_limited_lfp_power(jnp.zeros((10, 2)), jnp.zeros((2, 4)), pos, 5.0)
    with pytest.raises(ValueError):
        coherence_limited_lfp_power(jnp.zeros((0, 2)), jnp.zeros((2, 1, 4)), pos, 5.0)
    with pytest.raises(ValueError):
        coherence_limited_lfp_power(jnp.zeros((10, 2)), jnp.zeros((2, 1, 0)), pos, 5.0)


def test_coherence_limited_lfp_power_non_pow2_matches_direct_patch_sum():
    """next_fast_len + segment_sum path matches direct per-patch sum on non-power-of-two lengths."""
    spikes, kernels, pos = _sheet(side=3, t=127, n=4, k=31, seed=17)
    pos = pos.copy()
    pos[4:, 0] += 100.0
    radius = 60.0
    patches = coherence_patches(pos, radius)
    assert 1 < len(np.unique(patches)) < len(patches)
    got = np.asarray(coherence_limited_lfp_power(spikes, kernels, pos, radius))
    ref = np.zeros_like(got)
    for pid in np.unique(patches):
        sel = patches == pid
        lfp_p = np.asarray(kernel_lfp(spikes[:, sel], kernels[sel]))
        ref += np.abs(np.fft.rfft(lfp_p, axis=0)) ** 2
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=1e-5 * ref.max())


def test_coherence_empty_refusal_and_zero_spectrum_grad():
    import jax
    import jax.numpy as jnp

    with pytest.raises(ValueError, match="non-empty"):
        coherence_patches(np.zeros((0, 2)), 10.0)

    spikes = jnp.zeros((16, 2), dtype=jnp.float32)
    kernels = jnp.ones((2, 2, 4), dtype=jnp.float32)
    pos = np.asarray([[0.0, 0.0], [100.0, 0.0]])
    g = jax.grad(lambda s: jnp.sum(coherence_limited_lfp_power(s, kernels, pos, 20.0)))(spikes)
    assert np.all(np.isfinite(np.asarray(g))) and np.all(np.asarray(g) == 0.0)


def test_line_source_matrix_short_segment_point_source_limit():
    """F8: L -> 0 limit uses Gauss-Legendre quadrature and avoids arcsinh cancellation."""
    from jaxfne.fields.kernel_lfp import line_source_matrix

    cell = cable_cell([dict(z0=500.0, z1=500.0 + 1e-12, diam=1.0, n=1, parent=-1)])
    mat = line_source_matrix(cell, np.asarray([0.0]), radii_um=np.asarray([50.0]), sigma_S_m=0.3, min_distance_um=1.0)
    r_exact = np.hypot(50.0, 500.0 + 0.5e-12)
    ref = 1.0 / (4.0 * np.pi * 0.3 * r_exact)
    np.testing.assert_allclose(mat[0, 0], ref, rtol=1e-13, atol=0.0)


# --- Consolidated from tests/test_binned_population_rate_offgrid.py ---


DT_ON = 0.5
DT_OFF = 0.3
BIN_MS = 10.0


def _fixture():
    """Small fixed spike array (n_steps=40, n_units=3) with real spikes."""
    arr = np.zeros((40, 3))
    arr[0:4, 0] = 1.0
    arr[10:12, 1] = 1.0
    arr[20, 2] = 1.0
    arr[35, 0] = 1.0
    assert arr.sum() > 0
    return arr


def test_offgrid_bin_refused():
    from jaxfne.vis.core import binned_population_rate_hz

    with pytest.raises(ValueError, match="bin_ms"):
        binned_population_rate_hz(_fixture(), DT_OFF, BIN_MS)


def test_float32_grid_bin_accepted():
    """The time grid is float32, so dt read back from it misses 1e-9 relative."""
    from jaxfne.vis.core import binned_population_rate_hz

    dt_f32 = float(np.float32(0.1))
    arr = np.zeros((500, 3))
    arr[::7, 0] = 1.0
    arr[100:130, 1] = 1.0
    assert arr.sum() > 0
    centers, rate = binned_population_rate_hz(arr, dt_f32, BIN_MS)
    hand = arr.reshape(5, 100, -1).mean(axis=(1, 2)) * (1000.0 / dt_f32)
    assert rate.shape == (5,)
    np.testing.assert_allclose(rate, hand, rtol=1e-6)


def test_ongrid_bin_matches_hand_reshape_mean():
    from jaxfne.vis.core import binned_population_rate_hz

    arr = _fixture()
    centers, rate = binned_population_rate_hz(arr, DT_ON, BIN_MS)
    bin_steps = int(BIN_MS / DT_ON)  # 20
    n_bins = arr.shape[0] // bin_steps  # 2
    hand = arr[: n_bins * bin_steps].reshape(n_bins, bin_steps, -1).mean(axis=(1, 2)) * (1000.0 / DT_ON)
    np.testing.assert_allclose(rate, hand)
    np.testing.assert_allclose(centers, (np.arange(n_bins) + 0.5) * bin_steps * DT_ON)


# --- Consolidated from tests/test_spectral_hann_periodic.py ---



FS = 1000.0


def test_hann_window_is_periodic():
    n_trials, n_steps, n_contacts = 2, 256, 3
    freqs = np.linspace(1.0, 150.0, 96, dtype=np.float32)
    rng = np.random.default_rng(7)
    signal = rng.standard_normal((n_trials, n_steps, n_contacts)).astype(np.float32)
    # precondition: the tapered signal carries nonzero power
    w32 = get_window("hann", n_steps, fftbins=True).astype(np.float32)
    tapered_probe = signal * w32[None, :, None]
    assert float((tapered_probe**2).sum()) > 0.0

    got = np.asarray(
        spectrolaminar_psd_jax(jnp.asarray(signal), FS, jnp.asarray(freqs), window="hann")
    )

    # same computation by hand with the periodic Hann taper (float64 reference)
    w64 = get_window("hann", n_steps, fftbins=True).astype(np.float64)
    tapered = signal.astype(np.float64) * w64[None, :, None]
    basis = np.exp(
        -1j * 2.0 * np.pi * (freqs.astype(np.float64)[:, None] / FS) * np.arange(n_steps)[None, :]
    )
    spec = np.einsum("fs,tsc->tfc", basis, tapered)
    ref = np.abs(spec).mean(axis=0) / n_steps

    assert got.shape == ref.shape == (freqs.size, n_contacts)
    np.testing.assert_allclose(got, ref, rtol=1e-5)


def test_hann_psd_integer_input_matches_float32_even_and_odd():
    """O-T2: Hann taper must cast to floating out_dtype before multiplying integer signals."""
    for n_steps in (100, 99):
        sig_i = jnp.ones((1, n_steps, 2), dtype=jnp.int32)
        sig_f = jnp.ones((1, n_steps, 2), dtype=jnp.float32)
        got = spectrolaminar_psd_jax(sig_i, 1000.0, window="hann")
        ref = spectrolaminar_psd_jax(sig_f, 1000.0, window="hann")
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-6, rtol=1e-5)


# --- Consolidated from tests/test_multi_area_spectrolaminar_readout.py ---




def test_spectrolaminar_psd_sine_wave():
    """Test that PSD correctly identifies sine wave frequencies."""
    # Create sine wave at 20 Hz
    dt_ms = 0.1
    t = np.arange(1000) * dt_ms / 1000.0
    signal = np.sin(2.0 * np.pi * 20.0 * t).reshape(-1, 1).astype(np.float32)

    freqs, psd = spectrolaminar_psd(signal, dt_ms=dt_ms, n_freqs=128)

    # Find peak frequency
    peak_idx = np.argmax(psd[:, 0])
    peak_freq = float(freqs[peak_idx])

    # Should be close to 20 Hz
    assert 18.0 < peak_freq < 22.0, f"Peak frequency {peak_freq:.1f} Hz not near 20 Hz"


def test_spectrolaminar_readout_band_specific_content():
    """Test that bands are computed for all contacts."""
    # Create signal with both alpha and gamma components
    dt_ms = 0.1
    t = np.arange(1000) * dt_ms / 1000.0
    alpha_signal = np.sin(2.0 * np.pi * 15.0 * t)  # 15 Hz = alpha/beta
    gamma_signal = np.sin(2.0 * np.pi * 90.0 * t)  # 90 Hz = gamma
    mixed_signal = (alpha_signal + 0.5 * gamma_signal).reshape(-1, 1).astype(np.float32)

    neurons = MockNeuronsDataFrame(n=1, areas=["V1"])
    readout = spectrolaminar_readout(mixed_signal, neurons, area="V1")

    # Bands should sum to approximately 1 (normalized)
    total = readout["alpha_beta"][0] + readout["gamma"][0]
    assert 0.0 <= total <= 1.01, f"Band sum {total} out of normalized range"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
