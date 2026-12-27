"""Machine-precision closure tests for proxy vs. Kirchhoff-closed LFP and dispersion decomposition."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.field_spectral import decompose_population_pair_cross_spectra
from jaxfne.fields.ephaptic import kirchhoff_planar_source_matrix
from jaxfne.fields.kernel_lfp import (
    cable_cell,
    line_source_matrix,
    passive_membrane_currents,
    synapse_weights_in_depth_range,
)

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
