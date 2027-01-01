"""Signed extracellular power, population-pair cross-spectral, and covariance decomposition.

Generalized, geometry-agnostic operators implemented in pure JAX with
``jax.lax.Precision.HIGHEST`` contractions for exact algebraic closure and
end-to-end differentiability.

Conventions shared by every function here:

* Spectra are used as given. Tapers are averaged with equal weight, so the caller supplies
  the taper normalization. One-sided power needs the usual factor 2 from the caller, except
  at DC and, for an even-length transform, at the Nyquist bin.
* Integer input is promoted to floating (or complex) on entry.
* Dimensionless outputs (coherences, cosines, ratios) are computed from inputs divided by
  their peak magnitude (each population's summed current, each cell's current and each
  transfer entry by its own peak where the output compares them), so none depends on the
  units of the sources and no fixed floor decides a value. Zero power gives 0 for each of
  them except ``M`` of ``cross_to_self_power_ratio``, which is NaN there, and their gradients
  stay finite when a population or a cell is silent.
* Only an exact zero denominator is replaced: NaN input gives NaN in every output that
  depends on it.
* A relative closure error is the largest absolute mismatch divided by the largest magnitude
  among the quantities compared. It is computed from the returned powers, not the normalized
  ones: it is NaN where these overflow and 0 where all of them underflow to 0. A closure error
  does not bound the relative error of ``P_total`` when the parts nearly cancel. It is one
  number per call, relative to the largest power in the call, so a defect confined to a
  frequency that carries a small fraction of that power gives a value near rounding level;
  compare frequency by frequency when a weak band matters.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from ..validation import _asarray_fixed as _array, _holds_tracer, _is_traced


def _check_finite_eager(arr: jax.Array, name: str) -> None:
    # On the host: inside jit a jnp operation is traced even when ``arr`` itself is fixed.
    if not _is_traced(arr) and not np.all(np.isfinite(np.asarray(jax.device_get(arr)))):
        raise ValueError(f"{name} must be finite")


def _inexact(x) -> jax.Array:
    """Array view of ``x``, with integer, boolean, and 16-bit float input promoted to at least float32."""
    arr = _array(x)
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        return _array(arr, jnp.result_type(float))
    promoted = jnp.promote_types(arr.dtype, jnp.float32)
    if promoted != arr.dtype:
        return _array(arr, promoted)
    return arr


def _real_dtype(*arrays: jax.Array):
    return jnp.zeros((), dtype=jnp.result_type(*arrays)).real.dtype


def _peak_normalized(x: jax.Array, axes: tuple[int, ...]) -> jax.Array:
    """``x`` divided by its peak magnitude over ``axes``, rounded down to a power of two; an all-zero slice stays zero.

    A power of two makes the division exact, so integer-valued input that cancels still cancels
    to exactly 0; the largest magnitude of the result lies in ``[1, 2)``, or below 1 for a peak
    smaller than the smallest normal number. A NaN or infinite peak is kept as the scale, so the
    slice becomes NaN as with an unrounded peak.

    The scale is a constant for differentiation: every quantity built from the result is
    homogeneous of degree 0 in ``x``, so no derivative is lost.
    """
    return x / _peak_scale(x, axes)


def _peak_scale(x: jax.Array, axes: tuple[int, ...]) -> jax.Array:
    """The divisor of :func:`_peak_normalized`: the peak magnitude of ``x`` over ``axes`` rounded down to a power of two (1 for an all-zero slice)."""
    peak = jnp.max(jnp.abs(jax.lax.stop_gradient(x)), axis=axes, keepdims=True)
    # Clearing the mantissa bits is exact on every backend; ``jnp.ldexp`` is not (float64 on the GPU).
    info = jnp.finfo(peak.dtype)
    bits = jnp.maximum(peak, info.tiny).view(f"uint{info.bits}")
    power_of_two = (bits >> info.nmant << info.nmant).view(peak.dtype)
    scale = jnp.where(jnp.isfinite(peak), power_of_two, peak)
    return jnp.where(peak == 0, jnp.ones_like(peak), scale)


def _safe_sqrt(x: jax.Array) -> jax.Array:
    """``sqrt(x)`` with 0 for ``x == 0`` and a finite gradient there; NaN stays NaN."""
    zero = x == 0
    return jnp.where(zero, jnp.zeros_like(x), jnp.sqrt(jnp.where(zero, jnp.ones_like(x), x)))


def _safe_abs(z: jax.Array) -> jax.Array:
    """``|z|`` with a finite gradient at 0."""
    return _safe_sqrt(jnp.real(z) ** 2 + jnp.imag(z) ** 2)


def _safe_ratio(num: jax.Array, den: jax.Array) -> jax.Array:
    """``num / den``, with 0 where ``den == 0`` and finite gradients in both cases; NaN stays NaN."""
    zero = den == 0
    return jnp.where(zero, jnp.zeros_like(num), num / jnp.where(zero, jnp.ones_like(den), den))


def _relative_closure_error(abs_err: jax.Array, *compared: jax.Array) -> jax.Array:
    """Largest ``abs_err`` over the largest magnitude among ``compared``; 0 when that is 0."""
    scale = jnp.max(jnp.stack([jnp.max(jnp.abs(a)) for a in compared]))
    return _safe_ratio(jnp.max(jnp.abs(abs_err)), scale)


def _pair_power(a: jax.Array, b: jax.Array) -> jax.Array:
    """Taper-averaged real part of ``a_q conj(b_p)``, shape ``(C, F, Q, Q)``, from ``(K, Q, C, F)`` fields."""
    return jnp.einsum("kqcf,kpcf->cfqp", a, jnp.conj(b), precision=jax.lax.Precision.HIGHEST).real / a.shape[0]


def _four_comp_total_closure_error(
    P_total: jax.Array,
    P_same: jax.Array,
    P_cross_comp: jax.Array,
    P_within: jax.Array,
    P_cross_pop: jax.Array,
) -> jax.Array:
    """``P_total``, from the summed field, against the sum of the four components."""
    recon = P_same + P_cross_comp + P_within + P_cross_pop
    return _relative_closure_error(P_total - recon, P_total, P_same, P_cross_comp, P_within, P_cross_pop)


def _within_pop_closure_error(P_within: jax.Array, phi: jax.Array) -> jax.Array:
    """``P_within`` against ``mean_k sum_p (|sum_{m,r} phi|^2 - sum_m |sum_r phi|^2)`` computed from ``phi``."""
    Phi_pop = jnp.sum(phi, axis=(2, 5))  # (K, P, C, F)
    Phi_cell = jnp.sum(phi, axis=5)  # (K, P, M, C, F)
    pop_power = jnp.sum(jnp.mean(jnp.real(Phi_pop * jnp.conj(Phi_pop)), axis=0), axis=0)  # (C, F)
    cell_power = jnp.sum(jnp.mean(jnp.real(Phi_cell * jnp.conj(Phi_cell)), axis=0), axis=(0, 1))  # (C, F)
    return _relative_closure_error(P_within - (pop_power - cell_power), pop_power, cell_power, P_within)


def _pair_closure_error(P_total: jax.Array, P_pair: jax.Array) -> jax.Array:
    """``P_total``, from the summed field, against the sum of ``P_pair`` over the population pairs."""
    return _relative_closure_error(P_total - jnp.sum(P_pair, axis=(2, 3)), P_total, P_pair)


def _dispersion_closure_error(
    P_pair: jax.Array, P_coh: jax.Array, P_disp: jax.Array, K_tr: jax.Array, I_sp: jax.Array
) -> jax.Array:
    """``P_pair - P_coh`` and ``P_disp`` against the dispersion built from the fields.

    With ``Phi_coh = K_bar * I_sum`` and ``Phi_res = sum_m (K - K_bar) I`` the dispersion is
    ``coh res* + res coh* + res res*``.
    """
    K_bar = jnp.mean(K_tr, axis=1)  # (Q, C, F)
    I_sum = jnp.sum(I_sp, axis=2)  # (K, Q, F)
    Phi_coh = K_bar[None, :, :, :] * I_sum[:, :, None, :]  # (K, Q, C, F)
    Phi_res = jnp.sum((K_tr - K_bar[:, None, :, :])[None] * I_sp[:, :, :, None, :], axis=2)  # (K, Q, C, F)
    direct = _pair_power(Phi_coh, Phi_res) + _pair_power(Phi_res, Phi_coh) + _pair_power(Phi_res, Phi_res)
    return _relative_closure_error(
        jnp.stack([P_pair - P_coh - direct, P_disp - direct]), P_pair, P_coh, P_disp, direct
    )


def _endogenous_closure_error(P_sum: jax.Array, P_auto: jax.Array, P_cross: jax.Array, I_sp: jax.Array) -> jax.Array:
    """``P_sum - P_auto`` and ``P_cross`` against the off-diagonal real parts of the cross-spectral matrix."""
    M = I_sp.shape[1]
    c_mn = jnp.einsum("kmf,knf->fmn", I_sp, jnp.conj(I_sp), precision=jax.lax.Precision.HIGHEST) / I_sp.shape[0]
    off_diag_sum = jnp.sum(jnp.real(c_mn) * (1.0 - jnp.eye(M, dtype=P_sum.dtype))[None, :, :], axis=(1, 2))
    return _relative_closure_error(
        jnp.stack([P_sum - P_auto - off_diag_sum, P_cross - off_diag_sum]), P_sum, P_auto, P_cross, off_diag_sum
    )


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

    Phi_pop_comp = jnp.sum(phi, axis=2)  # (K, P, C, F, R)
    T_within_rxr = (
        jnp.einsum("kpcfi,kpcfj->cfij", Phi_pop_comp, jnp.conj(Phi_pop_comp), precision=prec).real
        / K_tap
    )
    A_within_rxr = (
        jnp.einsum("kpmcfi,kpmcfj->cfij", phi, jnp.conj(phi), precision=prec).real / K_tap
    )
    P_within_cell_cross_comp = jnp.sum(
        A_within_rxr * (1.0 - jnp.eye(phi.shape[5], dtype=A_within_rxr.dtype)), axis=(2, 3)
    )  # (C, F)
    P_within_pop_rxr = T_within_rxr - A_within_rxr
    P_within_pop_coherence = jnp.sum(P_within_pop_rxr, axis=(2, 3))

    Phi_tot_comp = jnp.sum(Phi_pop_comp, axis=1)  # (K, C, F, R)
    T_all_rxr = (
        jnp.einsum("kcfi,kcfj->cfij", Phi_tot_comp, jnp.conj(Phi_tot_comp), precision=prec).real
        / K_tap
    )
    P_cross_pop_rxr = T_all_rxr - T_within_rxr
    P_cross_pop_coherence = jnp.sum(P_cross_pop_rxr, axis=(2, 3))

    max_rel_closure_err = jnp.maximum(
        _four_comp_total_closure_error(
            P_total, P_same_comp, P_within_cell_cross_comp, P_within_pop_coherence, P_cross_pop_coherence
        ),
        _within_pop_closure_error(P_within_pop_coherence, phi),
    )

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


def _nonnegative_weights(x, n_cols: int, name: str, what: str, dtype) -> jax.Array:
    """Weights ``x`` as a real ``(rows, n_cols)`` array of ``dtype``; refused unless finite, non-negative, one row at least, none all zero."""
    if not _holds_tracer(x):
        raw_np = np.asarray(jax.device_get(x))
        if np.iscomplexobj(raw_np):
            raise ValueError(f"{name} must be real, got dtype {raw_np.dtype}")
        if raw_np.ndim != 2 or raw_np.shape[0] < 1 or raw_np.shape[1] != n_cols:
            raise ValueError(f"{name} must have shape (n_{what}s >= 1, {n_cols}), got {raw_np.shape}")
        if np.any(np.asarray(raw_np, dtype=np.float64) < 0.0):
            raise ValueError(f"{name} must be finite and non-negative")
    w = _array(x)
    if jnp.issubdtype(w.dtype, jnp.complexfloating):
        raise ValueError(f"{name} must be real, got dtype {w.dtype}")
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] != n_cols:
        raise ValueError(f"{name} must have shape (n_{what}s >= 1, {n_cols}), got {w.shape}")
    w = _array(w, dtype)
    if not _is_traced(w):
        w_np = np.asarray(jax.device_get(w), dtype=np.float64)
        if not np.all(np.isfinite(w_np)) or np.any(w_np < 0.0):
            raise ValueError(f"{name} must be finite and non-negative")
        if np.any(np.sum(w_np, axis=1) <= 0.0):
            raise ValueError(f"{name} has an empty {what}: every row needs a positive weight")
    return w


def _scaled_sums(weights: jax.Array, own: jax.Array, cross: jax.Array, scale: jax.Array):
    """``sum_n w[m,n] scale[n,k]^2 (own, cross)[n,k]`` for every row ``m``, in units of ``top[m,k]^2``, and ``top``.

    ``top`` is the largest scale (a power of two) among the terms with a weight and with ``own != 0``, so no term that
    matters leaves the floating-point range; 1 where there is none.
    """
    nonzero_w = weights[:, :, None] != 0
    used = nonzero_w & (own != 0)  # (m, n, k)
    scale = jnp.where(used, scale, 0.0)
    top = jnp.max(scale, axis=1)
    top = jnp.where(top == 0, jnp.ones_like(top), top)
    share = (scale / top[:, None, :]) ** 2
    prec = jax.lax.Precision.HIGHEST
    return (
        *(
            jnp.einsum(
                "mn,mnk,mnk->mk",
                weights,
                share,
                jnp.where(nonzero_w, x[None, :, :], 0.0),
                precision=prec,
            )
            for x in (own, cross)
        ),
        top,
    )


def cross_to_self_power_ratio(
    phi_contrib: jax.Array,
    layer_masks: jax.Array,
    band_masks: jax.Array,
) -> dict[str, jax.Array]:
    """Cross-to-self power ratio ``M_L(b)`` of the extracellular field per layer and frequency band.

    With ``Phi_p = sum_{m,r} phi`` the field of population ``p``::

        P_self(c,f)  = mean_k sum_p |Phi_p|^2
        P_cross(c,f) = mean_k sum_{p != q} Re(Phi_p conj(Phi_q)) = P_total - P_self
        M_L(b)       = sum_{c in L, f in b} P_cross / sum_{c in L, f in b} P_self

    The sums over channels and frequencies come first, then the ratio (never a mean of ratios).
    ``P_cross`` is summed over pairs directly, not as ``P_total - P_self``, so antiphase
    populations that cancel in ``P_total`` still give ``P_cross = -P_self`` without a difference of
    two large numbers. ``P_cross`` equals the sum of ``P_cross_pop_coherence`` of
    :func:`decompose_extracellular_power_4comp`.

    Parameters
    ----------
    phi_contrib : jax.Array
        Complex field contributions, shape ``(K_tapers, P_pops, M_cells, C_channels, F_freqs, R_comps)``.
    layer_masks : jax.Array
        Non-negative weights ``(L, C_channels)``; boolean masks are allowed. One row per layer.
    band_masks : jax.Array
        Non-negative weights ``(B, F_freqs)``; boolean masks are allowed. One row per band.

    Returns
    -------
    dict[str, jax.Array]
        ``M`` (shape ``(L, B)``), ``P_self`` and ``P_cross`` (the weighted sums, shape ``(L, B)``).
        With ``n`` populations ``-1 <= M <= n - 1``: ``M = 0`` for one population, ``n - 1`` for ``n``
        identical ones, ``-1`` for two opposite ones, and the mean over independent random phases is 0.
        ``M`` is dimensionless and unchanged by a common scale of the field and by relabelling the
        populations. It is computed from the field divided by its peak at each channel and frequency, so
        it stays valid for fields whose squares would leave the floating-point range, such as volts of
        order 1e-25 in float32, and for a weak layer beside a strong one, as long as the field itself is
        a normal number of its dtype. Contributions that cancel within one channel and frequency leave a
        rounding residue, which counts as field; a sum below about 1e-19 (float32) of the largest
        contribution counts as 0. ``P_self`` and ``P_cross`` are returned in the units of the input
        (power = field squared); where that range is left they underflow to 0 or overflow to ``inf`` in
        the dtype of the input, while ``M`` is still correct. Where ``P_self = 0`` the ratio is undefined
        and ``M`` is NaN (``P_cross`` is then 0 as well). The gradient is finite wherever ``M`` is.

    Raises
    ------
    ValueError
        By argument name: ``phi_contrib`` not 6-D, empty or non-finite; ``layer_masks`` or ``band_masks``
        of the wrong shape, negative, non-finite, or with a layer or band of zero weight.
        A fixed argument is checked the same way inside ``jax.jit`` as outside. The values of a traced
        argument are not checked; the bounds of ``M`` need non-negative weights.
    """
    from ..fields.ephaptic import _eager_when_fixed

    with _eager_when_fixed(phi_contrib, layer_masks, band_masks):
        phi = _inexact(phi_contrib)
        if phi.ndim != 6:
            raise ValueError(
                "phi_contrib must have shape (K_tapers, P_pops, M_cells, C_channels, F_freqs, R_comps), "
                f"got ndim={phi.ndim}"
            )
        if any(dim <= 0 for dim in phi.shape):
            raise ValueError(f"phi_contrib dimensions must all be positive, got {phi.shape}")
        _check_finite_eager(phi, "phi_contrib")
        rdt = _real_dtype(phi)
        n_chan, n_freq = phi.shape[3], phi.shape[4]
        wl = _nonnegative_weights(layer_masks, n_chan, "layer_masks", "layer", rdt)
        wb = _nonnegative_weights(band_masks, n_freq, "band_masks", "band", rdt)

    # Powers are built from the field divided by its peak at the same channel and frequency (a power of two, so
    # exact): |phi|^2 of a field in volts, or of a weak layer beside a strong one, can leave the float range
    # although the ratio is fine.
    scale = _peak_scale(phi, (0, 1, 2, 5))
    Phi_pop = jnp.sum(phi / scale, axis=(2, 5))  # (K, P, C, F)
    G = _pair_power(Phi_pop, Phi_pop)  # (C, F, P, P): mean_k Re(Phi_q conj(Phi_p))
    eye = jnp.eye(G.shape[-1], dtype=G.dtype)
    P_self_cf = jnp.sum(G * eye, axis=(2, 3))
    P_cross_cf = jnp.sum(G * (1.0 - eye), axis=(2, 3))
    # Channels first, then frequencies; each sum is taken relative to its strongest term that carries power.
    S_lf, X_lf, top_lf = _scaled_sums(wl, P_self_cf, P_cross_cf, scale.reshape(n_chan, n_freq))
    S_bl, X_bl, top_bl = _scaled_sums(wb, S_lf.T, X_lf.T, top_lf.T)
    S_n, X_n, top = S_bl.T, X_bl.T, top_bl.T  # (L, B)
    undefined = S_n == 0
    M = jnp.where(undefined, jnp.nan, X_n / jnp.where(undefined, jnp.ones_like(S_n), S_n))
    return {"M": M, "P_self": S_n * top * top, "P_cross": X_n * top * top}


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

    Raises ``ValueError`` if any argument is boolean or non-finite.
    """
    raw_args = (p_tot, t_real, t_quad, proj_cos, src_cos)
    if any(
        isinstance(v, (bool, np.bool_))
        or (isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.bool_))
        or (isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.bool_))
        for v in raw_args
    ):
        raise ValueError("classify_pair_cancellation arguments must be real numbers, not bool")
    converted = []
    for v in raw_args:
        try:
            converted.append(float(v))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"classify_pair_cancellation arguments must be finite real numbers, got {v!r}") from exc
    p_tot, t_real, t_quad, proj_cos, src_cos = converted
    if not all(math.isfinite(v) for v in converted):
        raise ValueError("classify_pair_cancellation arguments must be finite (not NaN or inf)")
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
        by construction for two active populations. ``proj_cos`` and ``src_cos`` are the
        cosines of the phases of ``H_pq`` and ``S_pq``. All three, and the polarity-aligned
        cosine, are dimensionless; they are 0 where the source power is 0, ``proj_cos`` where
        the mean transfer is 0. Each population's summed current is divided by its own peak over
        tapers (per frequency) before ``coherency`` and ``src_cos`` are formed, and each entry
        of ``K_bar`` by its own magnitude before ``proj_cos``, so a weak population keeps its
        phase. ``max_pair_rel_closure_err`` compares ``P_total`` with the sum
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
        pol = _array(polarity)
        if jnp.issubdtype(pol.dtype, jnp.complexfloating):
            raise ValueError(f"polarity must be real, got dtype {pol.dtype}")
        pol = _array(pol, rdt)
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

    P_pair = _pair_power(Phi_pop, Phi_pop)  # (C, F, Q, Q)

    K_bar = jnp.mean(K_tr, axis=1)  # (Q, C, F)
    I_sum = jnp.sum(I_sp, axis=2)  # (K, Q, F)
    H_pq = jnp.transpose(K_bar[:, None, :, :] * jnp.conj(K_bar[None, :, :, :]), (2, 3, 0, 1))
    S_pq = jnp.einsum("kqf,kpf->fqp", I_sum, jnp.conj(I_sum), precision=prec) / K_tap

    T_real = H_pq.real * S_pq[None, :, :, :].real
    T_quad = -H_pq.imag * S_pq[None, :, :, :].imag
    P_coh = T_real + T_quad
    P_disp = P_pair - P_coh

    max_pair_rel_closure_err = _pair_closure_error(P_total, P_pair)
    max_coh_disp_rel_closure_err = _dispersion_closure_error(P_pair, P_coh, P_disp, K_tr, I_sp)

    # Dimensionless quantities: each population's summed current is divided by its own peak over
    # tapers, and each entry of K_bar by its own magnitude, so a weak population keeps its phase.
    I_sum_n = _peak_normalized(I_sum, (0,))
    S_n = jnp.einsum("kqf,kpf->fqp", I_sum_n, jnp.conj(I_sum_n), precision=prec) / K_tap
    root = _safe_sqrt(jnp.diagonal(S_n.real, axis1=1, axis2=2))  # (F, Q)
    S_mag = _safe_abs(S_n)
    coherency = _safe_ratio(S_mag, root[:, :, None] * root[:, None, :])
    src_cos = _safe_ratio(S_n.real, S_mag)
    src_cos_pol = (pol[:, None] * pol[None, :])[None, :, :] * src_cos
    K_bar_n = _peak_normalized(K_bar, ())
    phasor = _safe_ratio(K_bar_n, _safe_abs(K_bar_n))  # (Q, C, F)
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
        and ``msc`` (the mean over ordered cell pairs of the magnitude-squared coherence) are
        dimensionless and 0 for zero power. With one taper every pair of active cells has
        coherence 1 by construction, so ``msc`` is the share of such pairs; a pair with a silent
        cell counts as 0.
        ``rho_endog`` and ``cross_power_frac`` use one scale per frequency; ``msc`` divides each
        cell by its own peak over tapers, so a weak cell keeps its coherence.
        ``cross_power_frac`` is 0 only when ``P_auto`` is 0; when ``P_sum`` is 0 and ``P_auto``
        is not (complete cancellation) it is ``-inf``.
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
        return s_cell, p_sum, p_auto

    _, P_sum, P_auto = moments(I_sp)
    P_cross = P_sum - P_auto  # (F,)
    max_rel_closure_err = _endogenous_closure_error(P_sum, P_auto, P_cross, I_sp)

    # rho_endog and cross_power_frac: one scale per frequency, so the cells stay comparable.
    _, P_sum_n, P_auto_n = moments(_peak_normalized(I_sp, (0, 1)))
    P_cross_n = P_sum_n - P_auto_n
    rho_endog = _safe_ratio(P_cross_n, (M_f - 1.0) * P_auto_n)
    silent = P_auto_n == 0
    cancelled = P_sum_n == 0
    cross_power_frac = jnp.where(
        silent,
        jnp.zeros_like(P_sum_n),
        jnp.where(
            cancelled,
            jnp.full_like(P_sum_n, -jnp.inf),
            P_cross_n / jnp.where(silent | cancelled, jnp.ones_like(P_sum_n), P_sum_n),
        ),
    )
    # msc: each cell is divided by its own peak over tapers, so a weak cell keeps its coherence.
    I_cell_n = _peak_normalized(I_sp, (0,))
    S_cell_n, _, _ = moments(I_cell_n)
    C_n = jnp.einsum("kmf,knf->fmn", I_cell_n, jnp.conj(I_cell_n), precision=prec) / K_tap  # (F, M, M)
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
        * ``psd_violation_rel``: the maximum over frequencies of
          ``max(-min_eig(f), 0) / max |eig(f)|`` (0 for a frequency whose eigenvalues are all 0),
          independent of the units of ``S_phi`` and of the strength of the other frequencies.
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
    if any(dim <= 0 for dim in (*G.shape, *B_mat.shape, *S.shape)):
        raise ValueError(
            f"Input dimensions must all be positive, got G={G.shape}, B={B_mat.shape}, S_I={S.shape}"
        )

    _check_finite_eager(G, "G_sigma")
    _check_finite_eager(B_mat, "B")
    _check_finite_eager(S, "S_I")

    prec = jax.lax.Precision.HIGHEST
    out_c_dtype = jnp.result_type(G, B_mat, S, jnp.complex64)
    G = _array(G, out_c_dtype)
    B_mat = _array(B_mat, out_c_dtype)
    S = _array(S, out_c_dtype)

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
    zero = jnp.asarray(0.0, dtype=P_phi.dtype)
    psd_violation = jnp.maximum(-min_eig_global, zero)
    psd_violation_rel = jnp.max(_safe_ratio(jnp.maximum(-min_eig, zero), jnp.max(jnp.abs(eigs), axis=1)))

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
    "cross_to_self_power_ratio",
    "decompose_extracellular_power_4comp",
    "decompose_population_pair_cross_spectra",
    "endogenous_cross_covariance_metrics",
    "spectral_field_observation",
]
