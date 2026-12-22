"""Signed extracellular power, population-pair cross-spectral, and covariance decomposition.

Generalized, geometry-agnostic operators implemented in pure JAX with
``jax.lax.Precision.HIGHEST`` contractions for exact algebraic closure and
end-to-end differentiability.

Conventions shared by every function here:

* Spectra are used as given. Tapers are averaged with equal weight, so the caller supplies
  the taper normalization; one-sided power needs the usual factor 2 from the caller.
* Integer input is promoted to floating (or complex) on entry.
* Dimensionless outputs (coherences, cosines, ratios, relative closure errors) are computed
  from inputs divided by their peak magnitude, so none depends on the units of the sources
  and no fixed floor decides a value. Zero power gives 0 for each of them, and their
  gradients stay finite when a population or a cell is silent.
* A relative closure error is the largest absolute mismatch divided by the largest magnitude
  among the quantities compared, and is 0 when all of them are 0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..validation import _is_traced


def _check_finite_eager(arr: jax.Array, name: str) -> None:
    if not _is_traced(arr) and not bool(jnp.all(jnp.isfinite(arr))):
        raise ValueError(f"{name} must be finite")


def _inexact(x) -> jax.Array:
    """Array view of ``x``, with integer and boolean input promoted to floating."""
    arr = jnp.asarray(x)
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        arr = jnp.asarray(arr, dtype=jnp.result_type(arr.dtype, jnp.float32))
    return arr


def _real_dtype(*arrays: jax.Array):
    return jnp.zeros((), dtype=jnp.result_type(*arrays)).real.dtype


def _peak_normalized(x: jax.Array, axes: tuple[int, ...]) -> jax.Array:
    """``x`` divided by its peak magnitude over ``axes``; an all-zero slice stays zero.

    The scale is a constant for differentiation: every quantity built from the result is
    homogeneous of degree 0 in ``x``, so no derivative is lost.
    """
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(jax.lax.stop_gradient(x)), axis=axes, keepdims=True))
    return x / jnp.where(peak > 0, peak, jnp.ones_like(peak))


def _safe_sqrt(x: jax.Array) -> jax.Array:
    positive = x > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, x, jnp.ones_like(x))), jnp.zeros_like(x))


def _safe_abs(z: jax.Array) -> jax.Array:
    """``|z|`` with a finite gradient at 0."""
    return _safe_sqrt(jnp.real(z) ** 2 + jnp.imag(z) ** 2)


def _safe_ratio(num: jax.Array, den: jax.Array) -> jax.Array:
    """``num / den`` where ``den > 0``, else 0, with finite gradients in both cases."""
    positive = den > 0
    return jnp.where(positive, num / jnp.where(positive, den, jnp.ones_like(den)), jnp.zeros_like(num))


def _unit_phasor(z: jax.Array) -> jax.Array:
    """``z / |z|`` with 0 for ``z == 0``."""
    mag = _safe_abs(z)
    positive = mag > 0
    return jnp.where(positive, z / jnp.where(positive, mag, jnp.ones_like(mag)), jnp.zeros_like(z))


def _relative_closure_error(abs_err: jax.Array, *compared: jax.Array) -> jax.Array:
    """Largest ``abs_err`` over the largest magnitude among ``compared``; 0 when that is 0."""
    scale = jnp.max(jnp.stack([jnp.max(jnp.abs(a)) for a in compared]))
    return _safe_ratio(jnp.max(jnp.abs(abs_err)), scale)


def decompose_extracellular_power_4comp(phi_contrib: jax.Array) -> dict[str, jax.Array]:
    """Exact signed 4-component decomposition of extracellular field power.

    Parameters
    ----------
    phi_contrib : jax.Array
        Complex Fourier field contributions of shape
        ``(K_tapers, P_pops, M_cells, C_channels, F_freqs, R_comps)``. Tapers are averaged
        with equal weight; the caller supplies their normalization.

    Returns
    -------
    dict[str, jax.Array]
        Dictionary containing ``P_total``, ``P_within_cell_same_comp``,
        ``P_within_cell_cross_comp``, ``P_within_pop_coherence``,
        ``P_cross_pop_coherence`` (all shape ``(C_channels, F_freqs)``),
        ``P_within_pop_rxr`` and ``P_cross_pop_rxr`` (shape
        ``(C_channels, F_freqs, R_comps, R_comps)``), and
        ``max_rel_closure_err``: the larger of two relative errors, that of
        ``P_total`` against the sum of the four components and that of
        ``P_within_pop_coherence`` against
        ``mean_k sum_p (|sum_{m,r} phi|^2 - sum_m |sum_r phi|^2)``.
    """
    phi = _inexact(phi_contrib)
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
    total_err = _relative_closure_error(
        P_total - P_recon,
        P_total,
        P_same_comp,
        P_within_cell_cross_comp,
        P_within_pop_coherence,
        P_cross_pop_coherence,
    )

    # Within-population coherence from the population-summed and the per-cell field directly.
    Phi_pop_all = jnp.sum(Phi_pop_comp, axis=4)  # (K, P, C, F)
    pop_power = jnp.sum(jnp.mean(jnp.real(Phi_pop_all * jnp.conj(Phi_pop_all)), axis=0), axis=0)  # (C, F)
    within_direct = pop_power - P_within_cell_tot
    within_err = _relative_closure_error(
        P_within_pop_coherence - within_direct, pop_power, P_within_cell_tot, P_within_pop_coherence
    )
    max_rel_closure_err = jnp.maximum(total_err, within_err)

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
    """Classify the physical mechanism behind a signed cross-spectral pair contribution.

    Labels, tested in this order:

    * ``"positive"``: ``p_tot >= 0``.
    * ``"transfer_dispersion"``: the pair term is negative although the coherent part
      ``t_real + t_quad`` is not, so the negative sign comes from cell-to-cell transfer
      differences within the populations.
    * ``"quadrature_phase_interaction"``: ``|t_quad| > |t_real|`` with ``t_quad < 0``.
    * ``"opposite_projection_inphase_current"``: ``proj_cos < 0`` and ``src_cos >= 0``.
    * ``"same_projection_antiphase_current"``: ``proj_cos >= 0`` and ``src_cos < 0``.
    * ``"quadrature_phase_interaction"`` for every remaining case.

    Raises ``ValueError`` if any argument is NaN.
    """
    p_tot, t_real, t_quad, proj_cos, src_cos = (
        float(p_tot),
        float(t_real),
        float(t_quad),
        float(proj_cos),
        float(src_cos),
    )
    if any(v != v for v in (p_tot, t_real, t_quad, proj_cos, src_cos)):
        raise ValueError("classify_pair_cancellation arguments must not be NaN")
    if p_tot >= 0.0:
        return "positive"
    if t_real + t_quad >= 0.0:
        return "transfer_dispersion"
    if abs(t_quad) > abs(t_real) and t_quad < 0.0:
        return "quadrature_phase_interaction"
    if proj_cos < 0.0 and src_cos >= 0.0:
        return "opposite_projection_inphase_current"
    if proj_cos >= 0.0 and src_cos < 0.0:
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
        Complex source spectra of shape ``(K_tapers, Q_pops, M_cells, F_freqs)``, used as
        given; tapers are averaged with equal weight and the caller supplies their
        normalization.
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

        ``coherency`` is the magnitude ``|S_pq| / sqrt(S_qq S_pp)``; with one taper it is 1
        by construction. ``proj_cos`` and ``src_cos`` are the cosines of the phases of
        ``H_pq`` and ``S_pq``. All three, and the polarity-aligned cosine, are dimensionless
        and 0 for zero power. ``max_pair_rel_closure_err`` compares ``P_total`` with the sum
        of ``P_pair``. ``max_coh_disp_rel_closure_err`` compares ``P_disp = P_pair - P_coh``
        with the dispersion built from ``Phi_coh = K_bar * I_sum`` and
        ``Phi_res = sum_m (K - K_bar) I`` as ``coh res* + res coh* + res res*``.
    """
    K_tr = _inexact(K_transfer)
    I_sp = _inexact(I_spectra)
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

    rdt = _real_dtype(K_tr, I_sp)
    if polarity is not None:
        pol = jnp.asarray(polarity, dtype=rdt)
        if pol.shape != (K_tr.shape[0],):
            raise ValueError(f"polarity must have shape ({K_tr.shape[0]},), got {pol.shape}")
        _check_finite_eager(pol, "polarity")
    else:
        pol = jnp.ones((K_tr.shape[0],), dtype=rdt)

    prec = jax.lax.Precision.HIGHEST
    K_tap = jnp.asarray(I_sp.shape[0], dtype=rdt)

    Phi_qmc = K_tr[None, :, :, :, :] * I_sp[:, :, :, None, :]  # (K, Q, M, C, F)
    Phi_pop = jnp.sum(Phi_qmc, axis=2)  # (K, Q, C, F)
    Phi_tot = jnp.sum(Phi_pop, axis=1)  # (K, C, F)
    P_total = jnp.mean(jnp.real(Phi_tot * jnp.conj(Phi_tot)), axis=0)  # (C, F)

    def pair_power(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.einsum("kqcf,kpcf->cfqp", a, jnp.conj(b), precision=prec).real / K_tap

    P_pair = pair_power(Phi_pop, Phi_pop)  # (C, F, Q, Q)

    K_bar = jnp.mean(K_tr, axis=1)  # (Q, C, F)
    I_sum = jnp.sum(I_sp, axis=2)  # (K, Q, F)
    H_pq = jnp.transpose(K_bar[:, None, :, :] * jnp.conj(K_bar[None, :, :, :]), (2, 3, 0, 1))
    S_pq = jnp.einsum("kqf,kpf->fqp", I_sum, jnp.conj(I_sum), precision=prec) / K_tap

    T_real = H_pq.real * S_pq[None, :, :, :].real
    T_quad = -H_pq.imag * S_pq[None, :, :, :].imag
    P_coh = T_real + T_quad
    P_disp = P_pair - P_coh

    Phi_coh = K_bar[None, :, :, :] * I_sum[:, :, None, :]  # (K, Q, C, F)
    Phi_res = jnp.sum((K_tr - K_bar[:, None, :, :])[None] * I_sp[:, :, :, None, :], axis=2)  # (K, Q, C, F)
    P_disp_direct = pair_power(Phi_coh, Phi_res) + pair_power(Phi_res, Phi_coh) + pair_power(Phi_res, Phi_res)

    max_pair_rel_closure_err = _relative_closure_error(
        P_total - jnp.sum(P_pair, axis=(2, 3)), P_total, P_pair
    )
    max_coh_disp_rel_closure_err = _relative_closure_error(
        P_disp_direct - P_disp, P_pair, P_coh, P_disp, P_disp_direct
    )

    # Dimensionless quantities from peak-normalized inputs (per frequency / per channel and frequency).
    I_n = _peak_normalized(I_sp, (0, 1, 2))
    I_sum_n = jnp.sum(I_n, axis=2)
    S_n = jnp.einsum("kqf,kpf->fqp", I_sum_n, jnp.conj(I_sum_n), precision=prec) / K_tap
    root = _safe_sqrt(jnp.diagonal(S_n.real, axis1=1, axis2=2))  # (F, Q)
    S_mag = _safe_abs(S_n)
    coherency = _safe_ratio(S_mag, root[:, :, None] * root[:, None, :])
    src_cos = _safe_ratio(S_n.real, S_mag)
    src_cos_pol = (pol[:, None] * pol[None, :])[None, :, :] * src_cos
    phasor = _unit_phasor(_peak_normalized(K_bar, (0,)))  # (Q, C, F)
    proj_cos = jnp.transpose(jnp.real(phasor[:, None] * jnp.conj(phasor[None, :])), (2, 3, 0, 1))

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
        ``M_cells >= 2``, used as given; tapers are averaged with equal weight and the
        caller supplies their normalization.

    Returns
    -------
    dict[str, jax.Array]
        Contains ``P_sum``, ``P_auto``, ``P_cross``, ``rho_endog``, ``msc``,
        ``cross_power_frac``, and ``max_rel_closure_err`` (all frequency-resolved
        arrays of shape ``(F_freqs,)`` except ``max_rel_closure_err`` scalar).

        ``rho_endog = P_cross / ((M - 1) P_auto)``, ``cross_power_frac = P_cross / P_sum``
        and ``msc`` (the mean over ordered cell pairs of the magnitude-squared coherence;
        1 by construction with one taper) are dimensionless and 0 for zero power.
        ``max_rel_closure_err`` compares ``P_cross = P_sum - P_auto`` with the sum of the
        off-diagonal real parts of the cross-spectral matrix ``C_mn``.
    """
    I_sp = _inexact(I_spectra)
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
    rdt = _real_dtype(I_sp)
    K_tap = jnp.asarray(K_int, dtype=rdt)
    M_f = jnp.asarray(M_int, dtype=rdt)
    off_mask = 1.0 - jnp.eye(M_int, dtype=rdt)

    def moments(spectra: jax.Array):
        s_cell = jnp.mean(jnp.real(spectra * jnp.conj(spectra)), axis=0)  # (M, F)
        s_sum = jnp.sum(spectra, axis=1)  # (K, F)
        p_sum = jnp.mean(jnp.real(s_sum * jnp.conj(s_sum)), axis=0)  # (F,)
        p_auto = jnp.sum(s_cell, axis=0)  # (F,)
        c_mn = jnp.einsum("kmf,knf->fmn", spectra, jnp.conj(spectra), precision=prec) / K_tap  # (F, M, M)
        return s_cell, p_sum, p_auto, c_mn

    S_cell, P_sum, P_auto, C_mn = moments(I_sp)
    P_cross = P_sum - P_auto  # (F,)
    off_diag_sum = jnp.sum(jnp.real(C_mn) * off_mask[None, :, :], axis=(1, 2))
    max_rel_closure_err = _relative_closure_error(
        P_cross - off_diag_sum, P_sum, P_auto, P_cross, off_diag_sum
    )

    # Dimensionless quantities from peak-normalized spectra (per frequency).
    S_cell_n, P_sum_n, P_auto_n, C_n = moments(_peak_normalized(I_sp, (0, 1)))
    P_cross_n = P_sum_n - P_auto_n
    rho_endog = _safe_ratio(P_cross_n, (M_f - 1.0) * P_auto_n)
    cross_power_frac = _safe_ratio(P_cross_n, P_sum_n)
    root = _safe_sqrt(S_cell_n.T)  # (F, M)
    coh = _safe_ratio(_safe_abs(C_n), root[:, :, None] * root[:, None, :])
    msc = jnp.sum(coh * coh * off_mask[None, :, :], axis=(1, 2)) / (M_f * (M_f - 1.0))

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
        ``hermitian_rel_err``, plus the positive-semidefinite diagnostics of the
        Hermitian part of ``S_phi``:

        * ``min_eig``: smallest eigenvalue at each frequency, shape ``(F_freqs,)``;
        * ``min_eig_global``: smallest eigenvalue over all frequencies;
        * ``psd_violation``: ``max(-min_eig_global, 0)``, in the units of ``S_phi``;
        * ``psd_violation_rel``: ``psd_violation / max |eig|`` over all frequencies
          (0 when every eigenvalue is 0), independent of the units of ``S_phi``.
    """
    G = _inexact(G_sigma)
    B_mat = _inexact(B)
    S = _inexact(S_I)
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
    hermitian_rel_err = _relative_closure_error(S_phi - S_herm, S_phi)
    S_sym = 0.5 * (S_phi + S_herm)
    eigs = jnp.linalg.eigvalsh(S_sym)
    min_eig = jnp.min(eigs, axis=1)
    min_eig_global = jnp.min(eigs)
    psd_violation = jnp.maximum(-min_eig_global, jnp.asarray(0.0, dtype=P_phi.dtype))
    psd_violation_rel = _safe_ratio(psd_violation, jnp.max(jnp.abs(eigs)))

    return {
        "S_phi": S_phi,
        "P_phi": P_phi,
        "hermitian_rel_err": hermitian_rel_err,
        "min_eig": min_eig,
        "min_eig_global": min_eig_global,
        "psd_violation": psd_violation,
        "psd_violation_rel": psd_violation_rel,
    }


__all__ = [
    "classify_pair_cancellation",
    "decompose_extracellular_power_4comp",
    "decompose_population_pair_cross_spectra",
    "endogenous_cross_covariance_metrics",
    "spectral_field_observation",
]
