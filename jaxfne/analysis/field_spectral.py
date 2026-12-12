"""Signed extracellular power, population-pair cross-spectral, and covariance decomposition.

Generalized, geometry-agnostic operators implemented in pure JAX with
``jax.lax.Precision.HIGHEST`` contractions for exact algebraic closure and
end-to-end differentiability.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import core as jax_core


def _is_traced(val: Any) -> bool:
    return isinstance(val, jax_core.Tracer)


def _check_finite_eager(arr: jax.Array, name: str) -> None:
    if not _is_traced(arr) and not bool(jnp.all(jnp.isfinite(arr))):
        raise ValueError(f"{name} must be finite")


def decompose_extracellular_power_4comp(phi_contrib: jax.Array) -> dict[str, jax.Array]:
    """Exact signed 4-component decomposition of extracellular field power.

    Parameters
    ----------
    phi_contrib : jax.Array
        Complex Fourier field contributions of shape
        ``(K_tapers, P_pops, M_cells, C_channels, F_freqs, R_comps)``.

    Returns
    -------
    dict[str, jax.Array]
        Dictionary containing ``P_total``, ``P_within_cell_same_comp``,
        ``P_within_cell_cross_comp``, ``P_within_pop_coherence``,
        ``P_cross_pop_coherence`` (all shape ``(C_channels, F_freqs)``),
        ``P_within_pop_rxr`` and ``P_cross_pop_rxr`` (shape
        ``(C_channels, F_freqs, R_comps, R_comps)``), and
        ``max_rel_closure_err``.
    """
    phi = jnp.asarray(phi_contrib)
    if phi.ndim != 6:
        raise ValueError(
            "phi_contrib must have shape (K_tapers, P_pops, M_cells, C_channels, F_freqs, R_comps), "
            f"got ndim={phi.ndim}"
        )
    if any(dim <= 0 for dim in phi.shape):
        raise ValueError(f"phi_contrib dimensions must all be positive, got {phi.shape}")
    _check_finite_eager(phi, "phi_contrib")

    K_tap = jnp.asarray(phi.shape[0], dtype=phi.real.dtype)
    prec = jax.lax.Precision.HIGHEST

    Phi_tot = jnp.sum(phi, axis=(1, 2, 5))  # (K, C, F)
    P_total = jnp.mean(jnp.real(Phi_tot * jnp.conj(Phi_tot)), axis=0)  # (C, F)

    P_same_comp = jnp.sum(
        jnp.mean(jnp.real(phi * jnp.conj(phi)), axis=0), axis=(0, 1, 4)
    )  # (C, F)

    Phi_cell = jnp.sum(phi, axis=5)  # (K, P, M, C, F)
    P_within_cell_tot = jnp.sum(
        jnp.mean(jnp.real(Phi_cell * jnp.conj(Phi_cell)), axis=0), axis=(0, 1)
    )  # (C, F)
    P_within_cell_cross_comp = P_within_cell_tot - P_same_comp

    Phi_pop_comp = jnp.sum(phi, axis=2)  # (K, P, C, F, R)
    T_within_rxr = (
        jnp.einsum("kpcfi,kpcfj->cfij", Phi_pop_comp, jnp.conj(Phi_pop_comp), precision=prec).real
        / K_tap
    )
    A_within_rxr = (
        jnp.einsum("kpmcfi,kpmcfj->cfij", phi, jnp.conj(phi), precision=prec).real / K_tap
    )
    P_within_pop_rxr = T_within_rxr - A_within_rxr
    P_within_pop_coherence = jnp.sum(P_within_pop_rxr, axis=(2, 3))

    Phi_tot_comp = jnp.sum(Phi_pop_comp, axis=1)  # (K, C, F, R)
    T_all_rxr = (
        jnp.einsum("kcfi,kcfj->cfij", Phi_tot_comp, jnp.conj(Phi_tot_comp), precision=prec).real
        / K_tap
    )
    P_cross_pop_rxr = T_all_rxr - T_within_rxr
    P_cross_pop_coherence = jnp.sum(P_cross_pop_rxr, axis=(2, 3))

    P_recon = P_same_comp + P_within_cell_cross_comp + P_within_pop_coherence + P_cross_pop_coherence
    max_abs = jnp.maximum(jnp.max(jnp.abs(P_total)), jnp.asarray(1e-30, dtype=P_total.dtype))
    max_rel_closure_err = jnp.max(jnp.abs(P_total - P_recon)) / max_abs

    return {
        "P_total": P_total,
        "P_within_cell_same_comp": P_same_comp,
        "P_within_cell_cross_comp": P_within_cell_cross_comp,
        "P_within_pop_coherence": P_within_pop_coherence,
        "P_cross_pop_coherence": P_cross_pop_coherence,
        "P_within_pop_rxr": P_within_pop_rxr,
        "P_cross_pop_rxr": P_cross_pop_rxr,
        "max_rel_closure_err": max_rel_closure_err,
    }


def classify_pair_cancellation(
    p_tot: float,
    t_real: float,
    t_quad: float,
    proj_cos: float,
    src_cos: float,
) -> str:
    """Classify the physical mechanism behind a signed cross-spectral pair contribution."""
    if float(p_tot) >= 0.0:
        return "positive"
    if abs(float(t_quad)) > abs(float(t_real)) and float(t_quad) < 0.0:
        return "quadrature_phase_interaction"
    if float(proj_cos) < 0.0 and float(src_cos) >= 0.0:
        return "opposite_projection_inphase_current"
    if float(proj_cos) >= 0.0 and float(src_cos) < 0.0:
        return "same_projection_antiphase_current"
    return "quadrature_phase_interaction"


def decompose_population_pair_cross_spectra(
    K_transfer: jax.Array,
    I_spectra: jax.Array,
    polarity: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Exact Q x Q population-pair cross-spectral and coherent/dispersion decomposition.

    Parameters
    ----------
    K_transfer : jax.Array
        Complex transfer tensor of shape ``(Q_pops, M_cells, C_channels, F_freqs)``.
    I_spectra : jax.Array
        Complex source spectra of shape ``(K_tapers, Q_pops, M_cells, F_freqs)``.
    polarity : jax.Array | None, optional
        Optional real polarity vector of shape ``(Q_pops,)`` for conductance-aligned
        source phase cosine.

    Returns
    -------
    dict[str, jax.Array]
        Contains ``P_total``, ``P_pair``, ``P_coh``, ``P_disp``, ``T_real``,
        ``T_quad``, ``H_pq``, ``S_pq``, ``coherency``, ``proj_cos``, ``src_cos``,
        ``src_cos_polarity_aligned``, ``max_pair_rel_closure_err``, and
        ``max_coh_disp_rel_closure_err``.
    """
    K_tr = jnp.asarray(K_transfer)
    I_sp = jnp.asarray(I_spectra)
    if K_tr.ndim != 4:
        raise ValueError(
            f"K_transfer must have shape (Q_pops, M_cells, C_channels, F_freqs), got ndim={K_tr.ndim}"
        )
    if I_sp.ndim != 4:
        raise ValueError(
            f"I_spectra must have shape (K_tapers, Q_pops, M_cells, F_freqs), got ndim={I_sp.ndim}"
        )
    if K_tr.shape[0] != I_sp.shape[1] or K_tr.shape[1] != I_sp.shape[2] or K_tr.shape[3] != I_sp.shape[3]:
        raise ValueError(
            f"K_transfer shape {K_tr.shape} incompatible with I_spectra shape {I_sp.shape}"
        )
    if any(dim <= 0 for dim in K_tr.shape) or I_sp.shape[0] <= 0:
        raise ValueError(f"Input dimensions must be positive, got K={K_tr.shape}, I={I_sp.shape}")
    _check_finite_eager(K_tr, "K_transfer")
    _check_finite_eager(I_sp, "I_spectra")

    if polarity is not None:
        pol = jnp.asarray(polarity, dtype=K_tr.real.dtype)
        if pol.shape != (K_tr.shape[0],):
            raise ValueError(f"polarity must have shape ({K_tr.shape[0]},), got {pol.shape}")
        _check_finite_eager(pol, "polarity")
    else:
        pol = jnp.ones((K_tr.shape[0],), dtype=K_tr.real.dtype)

    prec = jax.lax.Precision.HIGHEST
    K_tap = jnp.asarray(I_sp.shape[0], dtype=K_tr.real.dtype)
    eps = jnp.asarray(1e-30, dtype=K_tr.real.dtype)

    Phi_qmc = K_tr[None, :, :, :, :] * I_sp[:, :, :, None, :]  # (K, Q, M, C, F)
    Phi_pop = jnp.sum(Phi_qmc, axis=2)  # (K, Q, C, F)
    Phi_tot = jnp.sum(Phi_pop, axis=1)  # (K, C, F)
    P_total = jnp.mean(jnp.real(Phi_tot * jnp.conj(Phi_tot)), axis=0)  # (C, F)

    P_pair = (
        jnp.einsum("kqcf,kpcf->cfqp", Phi_pop, jnp.conj(Phi_pop), precision=prec).real / K_tap
    )  # (C, F, Q, Q)

    K_bar = jnp.mean(K_tr, axis=1)  # (Q, C, F)
    I_sum = jnp.sum(I_sp, axis=2)  # (K, Q, F)
    H_pq = jnp.transpose(K_bar[:, None, :, :] * jnp.conj(K_bar[None, :, :, :]), (2, 3, 0, 1))
    S_pq = jnp.einsum("kqf,kpf->fqp", I_sum, jnp.conj(I_sum), precision=prec) / K_tap

    T_real = H_pq.real * S_pq[None, :, :, :].real
    T_quad = -H_pq.imag * S_pq[None, :, :, :].imag
    P_coh = T_real + T_quad
    P_disp = P_pair - P_coh

    max_abs = jnp.maximum(jnp.max(jnp.abs(P_total)), eps)
    max_pair_rel_closure_err = jnp.max(jnp.abs(P_total - jnp.sum(P_pair, axis=(2, 3)))) / max_abs
    max_coh_disp_rel_closure_err = jnp.max(jnp.abs(P_pair - (P_coh + P_disp))) / max_abs

    S_diag = jnp.diagonal(S_pq.real, axis1=1, axis2=2)  # (F, Q)
    denom_coh = jnp.sqrt(jnp.maximum(S_diag[:, :, None] * S_diag[:, None, :], 0.0))
    coherency = jnp.abs(S_pq) / jnp.maximum(denom_coh, eps)
    proj_cos = H_pq.real / jnp.maximum(jnp.abs(H_pq), eps)
    src_cos = S_pq.real / jnp.maximum(jnp.abs(S_pq), eps)
    src_cos_pol = (pol[:, None] * pol[None, :])[None, :, :] * src_cos

    return {
        "P_total": P_total,
        "P_pair": P_pair,
        "P_coh": P_coh,
        "P_disp": P_disp,
        "T_real": T_real,
        "T_quad": T_quad,
        "H_pq": H_pq,
        "S_pq": S_pq,
        "coherency": coherency,
        "proj_cos": proj_cos,
        "src_cos": src_cos,
        "src_cos_polarity_aligned": src_cos_pol,
        "max_pair_rel_closure_err": max_pair_rel_closure_err,
        "max_coh_disp_rel_closure_err": max_coh_disp_rel_closure_err,
    }


def endogenous_cross_covariance_metrics(I_spectra: jax.Array) -> dict[str, jax.Array]:
    """Compute endogenous normalized cross-covariance vs. magnitude-squared coherence.

    Parameters
    ----------
    I_spectra : jax.Array
        Complex source spectra of shape ``(K_tapers, M_cells, F_freqs)`` with
        ``M_cells >= 2``.

    Returns
    -------
    dict[str, jax.Array]
        Contains ``P_sum``, ``P_auto``, ``P_cross``, ``rho_endog``, ``msc``,
        ``cross_power_frac``, and ``max_rel_closure_err`` (all frequency-resolved
        arrays of shape ``(F_freqs,)`` except ``max_rel_closure_err`` scalar).
    """
    I_sp = jnp.asarray(I_spectra)
    if I_sp.ndim != 3:
        raise ValueError(
            f"I_spectra must have shape (K_tapers, M_cells, F_freqs), got ndim={I_sp.ndim}"
        )
    K_int, M_int, F_int = I_sp.shape
    if K_int <= 0 or M_int < 2 or F_int <= 0:
        raise ValueError(
            f"I_spectra requires K_tapers >= 1, M_cells >= 2, F_freqs >= 1; got {I_sp.shape}"
        )
    _check_finite_eager(I_sp, "I_spectra")

    prec = jax.lax.Precision.HIGHEST
    K_tap = jnp.asarray(K_int, dtype=I_sp.real.dtype)
    M_f = jnp.asarray(M_int, dtype=I_sp.real.dtype)
    eps = jnp.asarray(1e-30, dtype=I_sp.real.dtype)

    S_cell = jnp.mean(jnp.real(I_sp * jnp.conj(I_sp)), axis=0)  # (M, F)
    I_sum = jnp.sum(I_sp, axis=1)  # (K, F)
    P_sum = jnp.mean(jnp.real(I_sum * jnp.conj(I_sum)), axis=0)  # (F,)
    P_auto = jnp.sum(S_cell, axis=0)  # (F,)
    P_cross = P_sum - P_auto  # (F,)

    rho_endog = P_cross / jnp.maximum((M_f - 1.0) * P_auto, eps)
    cross_power_frac = P_cross / jnp.maximum(P_sum, eps)

    C_mn = jnp.einsum("kmf,knf->fmn", I_sp, jnp.conj(I_sp), precision=prec) / K_tap  # (F, M, M)
    denom_mn = jnp.maximum(S_cell.T[:, :, None] * S_cell.T[:, None, :], eps)
    msc_mat = jnp.real(C_mn * jnp.conj(C_mn)) / denom_mn  # (F, M, M)
    off_mask = 1.0 - jnp.eye(M_int, dtype=I_sp.real.dtype)
    msc = jnp.sum(msc_mat * off_mask[None, :, :], axis=(1, 2)) / (M_f * (M_f - 1.0))

    max_rel_closure_err = jnp.max(jnp.abs(P_sum - (P_auto + P_cross))) / jnp.maximum(
        jnp.max(jnp.abs(P_sum)), eps
    )

    return {
        "P_sum": P_sum,
        "P_auto": P_auto,
        "P_cross": P_cross,
        "rho_endog": rho_endog,
        "msc": msc,
        "cross_power_frac": cross_power_frac,
        "max_rel_closure_err": max_rel_closure_err,
    }


def spectral_field_observation(
    G_sigma: jax.Array,
    B: jax.Array,
    S_I: jax.Array,
) -> dict[str, jax.Array]:
    """Propagate source cross-spectral density via ``S_phi(f) = G_sigma B S_I(f) B^H G_sigma^H``.

    Parameters
    ----------
    G_sigma : jax.Array
        Volume-conduction transfer matrix of shape ``(C_obs, M_src)`` or
        ``(C_obs, M_src, F_freqs)``.
    B : jax.Array
        Current-deposition matrix of shape ``(M_src, N_in)``.
    S_I : jax.Array
        Source cross-spectral density tensor of shape ``(F_freqs, N_in, N_in)``.

    Returns
    -------
    dict[str, jax.Array]
        Contains ``S_phi`` of shape ``(F_freqs, C_obs, C_obs)``, diagonal
        power spectrum ``P_phi`` of shape ``(C_obs, F_freqs)``, and
        ``hermitian_rel_err``.
    """
    G = jnp.asarray(G_sigma)
    B_mat = jnp.asarray(B)
    S = jnp.asarray(S_I)
    if G.ndim not in (2, 3):
        raise ValueError(f"G_sigma must be 2D or 3D, got shape {G.shape}")
    if B_mat.ndim != 2:
        raise ValueError(f"B must be 2D, got shape {B_mat.shape}")
    if S.ndim != 3 or S.shape[1] != S.shape[2]:
        raise ValueError(f"S_I must have shape (F_freqs, N_in, N_in), got {S.shape}")
    if G.shape[1] != B_mat.shape[0] or B_mat.shape[1] != S.shape[1]:
        raise ValueError(
            f"Incompatible shapes: G={G.shape}, B={B_mat.shape}, S_I={S.shape}"
        )
    if G.ndim == 3 and G.shape[2] != S.shape[0]:
        raise ValueError(f"G_sigma frequency axis {G.shape[2]} != S_I {S.shape[0]}")

    _check_finite_eager(G, "G_sigma")
    _check_finite_eager(B_mat, "B")
    _check_finite_eager(S, "S_I")

    prec = jax.lax.Precision.HIGHEST
    out_c_dtype = jnp.result_type(G, B_mat, S, jnp.complex64)
    G = jnp.asarray(G, dtype=out_c_dtype)
    B_mat = jnp.asarray(B_mat, dtype=out_c_dtype)
    S = jnp.asarray(S, dtype=out_c_dtype)

    if G.ndim == 2:
        A_2d = jnp.einsum("cm,mn->cn", G, B_mat, precision=prec)
        A = jnp.broadcast_to(A_2d[None, :, :], (S.shape[0], G.shape[0], B_mat.shape[1]))
    else:
        A = jnp.einsum("cmf,mn->fcn", G, B_mat, precision=prec)

    AS = jnp.einsum("fcn,fnm->fcm", A, S, precision=prec)
    S_phi = jnp.einsum("fcm,fdm->fcd", AS, jnp.conj(A), precision=prec)
    P_phi = jnp.diagonal(S_phi, axis1=1, axis2=2).real.T  # (C_obs, F_freqs)

    S_herm = jnp.swapaxes(jnp.conj(S_phi), 1, 2)
    eps = jnp.asarray(1e-30, dtype=P_phi.dtype)
    hermitian_rel_err = jnp.max(jnp.abs(S_phi - S_herm)) / jnp.maximum(jnp.max(jnp.abs(S_phi)), eps)
    S_sym = 0.5 * (S_phi + S_herm)
    eigs = jnp.linalg.eigvalsh(S_sym)
    min_eig = jnp.min(eigs, axis=1)
    min_eig_global = jnp.min(eigs)
    psd_violation = jnp.maximum(-min_eig_global, jnp.asarray(0.0, dtype=P_phi.dtype))

    return {
        "S_phi": S_phi,
        "P_phi": P_phi,
        "hermitian_rel_err": hermitian_rel_err,
        "min_eig": min_eig,
        "min_eig_global": min_eig_global,
        "psd_violation": psd_violation,
    }


__all__ = [
    "classify_pair_cancellation",
    "decompose_extracellular_power_4comp",
    "decompose_population_pair_cross_spectra",
    "endogenous_cross_covariance_metrics",
    "spectral_field_observation",
]
