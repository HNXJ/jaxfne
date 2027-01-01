"""JAX-native spectral analysis and objectives for JAXFNE.

Docs: ``docs/reference/api/index.md`` spectral-analysis section
(https://jaxfne.readthedocs.io/en/latest/reference/api/): update when this module changes.

Provides JIT-compilable, batchable functions for calculating PSDs, bandpower
profiles, and similarity objectives.
"""

from functools import partial
from typing import Dict
import numpy as _np

import jax
import jax.numpy as jnp

# Similarity score scale and decay for the spectrolaminar motif objective (percent scale).
_SIMILARITY_SCALE = 100.0
_SIMILARITY_DECAY = 3.0


def _check_finite_real_scalar(
    value,
    name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if (
        isinstance(value, (bool, _np.bool_, complex, _np.complexfloating, str, bytes))
        or _np.iscomplexobj(value)
        or _np.ndim(value) != 0
    ):
        raise ValueError(f"{name} must be a non-bool finite real scalar, got {value!r}")
    arr = _np.asarray(value)
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a non-bool finite real scalar, got {value!r}")
    val = float(arr.item())
    if not _np.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    if nonnegative and val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _check_int_scalar(value, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, (bool, _np.bool_)) or not isinstance(value, (int, _np.integer)):
        raise ValueError(f"{name} must be a non-bool integer, got {value!r}")
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


@partial(jax.jit, static_argnames=("fs", "window"))
def spectrolaminar_psd_jax(
    signal: jax.Array,          # (n_trials, n_steps, n_contacts)
    fs: float = 1000.0,
    freqs: jax.Array | None = None,   # (n_freqs,)
    window: str = "rectangular",
) -> jax.Array:
    """Compute spectrolaminar PSD averaged across trials in a JAX-native way.

    Projects each contact's timeseries onto a bank of complex exponentials and
    averages the magnitude spectrum across trials; a JIT-compilable, batchable
    DFT at the requested target frequencies.

    Window/normalization convention: ``window`` selects the taper applied to
    each timeseries before projection: ``"rectangular"`` (default, no taper;
    the historical behavior, bit-identical) or ``"hann"`` (the periodic Hann,
    w[k] = 0.5 - 0.5 cos(2 pi k / N), matching scipy's ``hann`` with
    ``fftbins=True``). The projection uses
    an unnormalized rectangular DFT basis and divides by ``n_steps``; band
    profiles derived downstream are additionally peak-normalized per contact
    (see :func:`bandpower_jax`), so absolute amplitude scale is not preserved
    by ``bandpower_jax`` by construction.

    Parameters
    ----------
    signal : jax.Array
        Timeseries of shape ``(n_trials, n_steps, n_contacts)``.
    fs : float, default 1000.0
        Sampling frequency in Hz (static under JIT). For a ``dt_ms`` timestep,
        ``fs = 1000.0 / dt_ms``.
    freqs : jax.Array, optional
        Target frequencies of shape ``(n_freqs,)``. Default: 96 points linearly
        spaced over 1–150 Hz, the canonical spectrolaminar band.
    window : str, default "rectangular"
        Taper convention (static under JIT): ``"rectangular"`` or ``"hann"``
        (the periodic Hann).

    Returns
    -------
    jax.Array
        PSD heatmap of shape ``(n_freqs, n_contacts)``.
    """
    fs_val = _check_finite_real_scalar(fs, "fs", positive=True)
    if jnp.issubdtype(signal.dtype, jnp.floating):
        out_dtype = signal.dtype
    elif jnp.issubdtype(signal.dtype, jnp.complexfloating):
        out_dtype = jnp.zeros((), dtype=signal.dtype).real.dtype
    else:
        out_dtype = jnp.float32
    sig_shape = jnp.shape(signal)
    if len(sig_shape) != 3:
        raise ValueError(f"signal must be 3-D (n_trials, n_steps, n_contacts), got shape {sig_shape}")
    n_trials, n_steps, n_contacts = sig_shape
    if n_trials <= 0:
        raise ValueError(f"signal must have at least 1 trial, got n_trials={n_trials}")
    if n_steps <= 0:
        raise ValueError(f"signal must have at least 1 timestep, got n_steps={n_steps}")
    if n_contacts <= 0:
        raise ValueError(f"signal must have at least 1 contact, got n_contacts={n_contacts}")
    if window == "rectangular":
        tapered = signal
    elif window == "hann":
        # periodic Hann: w[k] = 0.5 - 0.5 cos(2 pi k / N), as scipy's
        # ``hann`` with ``fftbins=True`` (the ``welch_*`` convention)
        if n_steps == 1:
            taper = jnp.ones((1, 1, 1), dtype=out_dtype)
        else:
            taper = jnp.hanning(n_steps + 1)[:-1].astype(out_dtype)[None, :, None]
        if jnp.issubdtype(signal.dtype, jnp.inexact):
            tapered = signal * taper
        else:
            tapered = signal.astype(out_dtype) * taper
    else:
        raise ValueError(
            f"unsupported spectral window {window!r}; "
            "expected 'rectangular' or 'hann'"
        )
    if freqs is None:
        freqs = jnp.linspace(1.0, 150.0, 96, dtype=out_dtype)
    else:
        freqs = jnp.asarray(freqs)
        if jnp.issubdtype(freqs.dtype, jnp.complexfloating):
            raise ValueError(f"freqs must be real-valued, got dtype {freqs.dtype}")
        if freqs.ndim != 1:
            raise ValueError(f"freqs must be 1-D, got shape {freqs.shape}")
    freqs = freqs.astype(jnp.result_type(freqs, out_dtype, jnp.float32))
    # Phase of sample n in cycles is (f * n mod fs) / fs. Formed as (f / fs) * n in float32 it
    # loses ~log2(n) bits. f * 2**k and its remainder mod fs are exact, so sum the remainders
    # over the set bits k of n; only that short sum and the final division round.
    n_bits = max(1, (n_steps - 1).bit_length())
    pow2 = (2.0 ** jnp.arange(n_bits)).astype(freqs.dtype)
    fs_t = jnp.asarray(fs_val, dtype=freqs.dtype)
    rem_k = jax.lax.rem(freqs[:, None] * pow2[None, :], fs_t)
    bits = ((jnp.arange(n_steps)[:, None] >> jnp.arange(n_bits)[None, :]) & 1).astype(freqs.dtype)
    rem_n = jnp.einsum("fk,sk->fs", rem_k, bits, precision=jax.lax.Precision.HIGHEST)
    cycles = jax.lax.rem(rem_n, fs_t) / fs_t
    # basis: (n_freqs, n_steps)
    basis = jnp.exp(-1j * 2.0 * jnp.pi * cycles)
    # DFT projection: (n_freqs, n_steps) @ (n_trials, n_steps, n_contacts) -> (n_trials, n_freqs, n_contacts)
    spec = jnp.einsum("fs,tsc->tfc", basis, tapered, precision=jax.lax.Precision.HIGHEST)
    # Average magnitude across trials, normalized by timesteps (double-where guards AD at spec==0)
    nz = (spec.real != 0.0) | (spec.imag != 0.0)
    safe_spec = jnp.where(nz, spec, jnp.asarray(1.0 + 0.0j, dtype=spec.dtype))
    mag = jnp.where(nz, jnp.abs(safe_spec), jnp.asarray(0.0, dtype=out_dtype))
    psd = jnp.mean(mag, axis=0) / float(n_steps)
    return psd.astype(out_dtype)


@jax.jit
def bandpower_jax(
    psd: jax.Array,            # (n_freqs, n_contacts)
    freqs: jax.Array,          # (n_freqs,)
    band_range: jax.Array,     # (2,) e.g. jnp.array([10.0, 25.0])
) -> jax.Array:
    """Compute average power within a frequency band normalized by channel max.

    Parameters
    ----------
    psd : jax.Array
        PSD heatmap of shape (n_freqs, n_contacts).
    freqs : jax.Array
        Frequencies of shape (n_freqs,).
    band_range : jax.Array
        Band frequency range [min_hz, max_hz] of shape (2,).

    Returns
    -------
    jax.Array
        Normalized band power profile of shape (n_contacts,).
    """
    if jnp.shape(band_range) != (2,):
        raise ValueError(f"band_range must have shape (2,), got {jnp.shape(band_range)}")
    mask = (freqs >= band_range[0]) & (freqs <= band_range[1])
    sum_mask = jnp.sum(mask.astype(psd.dtype))
    safe_sum = jnp.where(sum_mask > 0.0, sum_mask, jnp.asarray(1.0, dtype=psd.dtype))
    masked_psd = jnp.where(mask[:, None], psd, jnp.asarray(0.0, dtype=psd.dtype))
    band_power = jnp.where(
        sum_mask > 0.0,
        jnp.sum(masked_psd, axis=0) / safe_sum,
        jnp.asarray(0.0, dtype=psd.dtype),
    )
    max_bp = jnp.max(band_power)
    nonpos = max_bp <= 0.0
    safe_max = jnp.where(nonpos, jnp.asarray(1.0, dtype=psd.dtype), max_bp)
    return jnp.where(nonpos, jnp.asarray(0.0, dtype=psd.dtype), band_power / safe_max)


@jax.jit
def spectrolaminar_readout_kernel_jax(
    psd: jax.Array,                # (n_freqs, n_contacts)
    freqs: jax.Array,              # (n_freqs,)
    alpha_beta_range: jax.Array,   # (2,)
    gamma_range: jax.Array,        # (2,)
) -> Dict[str, jax.Array]:
    """Batchable readout kernel computing relative power and normalized band profiles.

    Parameters
    ----------
    psd : jax.Array
        PSD heatmap of shape (n_freqs, n_contacts).
    freqs : jax.Array
        Frequencies of shape (n_freqs,).
    alpha_beta_range : jax.Array
        Alpha/Beta frequency range [min_hz, max_hz] of shape (2,).
    gamma_range : jax.Array
        Gamma frequency range [min_hz, max_hz] of shape (2,).

    Returns
    -------
    dict
        Dictionary containing relative power, alpha_beta profile, and gamma profile.
    """
    if jnp.shape(alpha_beta_range) != (2,):
        raise ValueError(f"alpha_beta_range must have shape (2,), got {jnp.shape(alpha_beta_range)}")
    if jnp.shape(gamma_range) != (2,):
        raise ValueError(f"gamma_range must have shape (2,), got {jnp.shape(gamma_range)}")
    depth_sum = jnp.sum(psd, axis=1, keepdims=True)
    nonpos = depth_sum <= 0.0
    safe_sum = jnp.where(nonpos, jnp.asarray(1.0, dtype=psd.dtype), depth_sum)
    relative_power = jnp.where(nonpos, jnp.asarray(0.0, dtype=psd.dtype), psd / safe_sum)
    
    ab_profile = bandpower_jax(psd, freqs, alpha_beta_range)
    gm_profile = bandpower_jax(psd, freqs, gamma_range)
    
    return {
        "relative_power": relative_power,
        "alpha_beta": ab_profile,
        "gamma": gm_profile,
    }


@jax.jit
def spectrolaminar_similarity_kernel_jax(
    alpha_beta: jax.Array,        # (n_contacts,)
    gamma: jax.Array,             # (n_contacts,)
    target_alpha_beta: jax.Array, # (n_contacts,)
    target_gamma: jax.Array,      # (n_contacts,)
) -> jax.Array:
    """Compute the profile similarity score in JAX.

    Parameters
    ----------
    alpha_beta : jax.Array
        Alpha/Beta profile of shape (n_contacts,).
    gamma : jax.Array
        Gamma profile of shape (n_contacts,).
    target_alpha_beta : jax.Array
        Target Alpha/Beta profile of shape (n_contacts,).
    target_gamma : jax.Array
        Target Gamma profile of shape (n_contacts,).

    Returns
    -------
    jax.Array
        Similarity score scalar.
    """
    mse_ab = jnp.mean((alpha_beta - target_alpha_beta) ** 2)
    mse_gamma = jnp.mean((gamma - target_gamma) ** 2)
    mse_total = mse_ab + mse_gamma
    similarity = _SIMILARITY_SCALE * jnp.exp(-_SIMILARITY_DECAY * mse_total)
    return jnp.clip(similarity, 0.0, _SIMILARITY_SCALE)


# Expose batched vectorization paths
spectrolaminar_similarity_candidates_jax = jax.vmap(
    spectrolaminar_similarity_kernel_jax,
    in_axes=(0, 0, None, None)
)

spectrolaminar_similarity_candidates_seeds_jax = jax.vmap(
    jax.vmap(spectrolaminar_similarity_kernel_jax, in_axes=(0, 0, None, None)),
    in_axes=(0, 0, None, None)
)


# --- CAMINOS lane estimators (T-32d stage 2: generic core homes) ----------------


def welch_numpy(x, fs, nperseg, noverlap):
    """Welch power density with periodic Hann windows (fallback, no scipy needed).

    Same convention as the scipy branch of :func:`welch_spectrum`,
    ``scipy.signal.welch(window="hann", detrend=False, scaling="density")``:
    the window is the periodic Hann ``np.hanning(nperseg + 1)[:-1]``, segments
    are not detrended, scale ``1 / (fs * sum(win**2))``, one-sided doubling off
    DC/Nyquist.
    """
    fs_val = _check_finite_real_scalar(fs, "fs", positive=True)
    nperseg_i = _check_int_scalar(nperseg, "nperseg", min_value=1)
    noverlap_i = _check_int_scalar(noverlap, "noverlap", min_value=0)
    if noverlap_i >= nperseg_i:
        raise ValueError(
            f"noverlap must satisfy 0 <= noverlap < nperseg ({nperseg_i}), got {noverlap_i}"
        )
    if _np.iscomplexobj(x):
        raise ValueError("welch_numpy supports real-valued signals only")
    x = _np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {x.shape}")
    step = nperseg_i - noverlap_i
    win = _np.ones(1, dtype=float) if nperseg_i == 1 else _np.hanning(nperseg_i + 1)[:-1]
    scale = 1.0 / (fs_val * float(_np.sum(win**2)))
    acc = None
    n = 0
    for start in range(0, len(x) - nperseg_i + 1, step):
        seg = x[start:start + nperseg_i]
        spec = _np.fft.rfft(win * seg)
        pxx = (spec.real**2 + spec.imag**2) * scale
        if nperseg_i % 2 == 0:
            pxx[1:-1] *= 2.0
        else:
            pxx[1:] *= 2.0
        acc = pxx if acc is None else acc + pxx
        n += 1
    if n == 0:
        raise ValueError("signal shorter than one window: %d < %d" % (len(x), nperseg_i))
    return _np.fft.rfftfreq(nperseg_i, 1.0 / fs_val), acc / n


def welch_spectrum(x, fs, nperseg, noverlap):
    """Welch density via scipy when present, else :func:`welch_numpy`."""
    try:
        from scipy.signal import welch as _welch
    except ImportError:
        return welch_numpy(x, fs, nperseg, noverlap)
    return _welch(x, fs=fs, window="hann", nperseg=nperseg,
                  noverlap=noverlap, detrend=False, scaling="density")


def aperiodic_log10(f, a, k, chi):
    """Aperiodic model in log10 power: log10 P = a - log10(k + f**chi)."""
    return a - _np.log10(k + _np.power(f, chi))


def fit_aperiodic(freqs, pxx, keep, *, k_min=0.0, chi_bounds=(0.0, 5.0),
                  init_k=1.0, init_chi=1.0):
    """Bounded least-squares fit of the aperiodic model on the bins in ``keep``.

    Bounds: k >= k_min, chi in chi_bounds, a free. Start: k0 = init_k,
    chi0 = init_chi, and a0 set so the model equals the median log10 power
    at the median fitted frequency. Returns ``(a, k, chi)``.
    """
    k_min_f = _check_finite_real_scalar(k_min, "k_min", nonnegative=True)
    if isinstance(chi_bounds, (str, bytes, bytearray)):
        raise ValueError("chi_bounds must be a 2-tuple of finite real scalars")
    try:
        if len(chi_bounds) != 2:
            raise ValueError("chi_bounds must be a 2-tuple of finite real scalars")
        chi_lo_raw, chi_hi_raw = chi_bounds
    except (TypeError, ValueError) as exc:
        raise ValueError("chi_bounds must be a 2-tuple of finite real scalars") from exc
    chi_lo = _check_finite_real_scalar(chi_lo_raw, "chi_bounds[0]")
    chi_hi = _check_finite_real_scalar(chi_hi_raw, "chi_bounds[1]")
    if not (chi_lo < chi_hi):
        raise ValueError(f"chi_bounds must satisfy lo < hi, got {chi_bounds!r}")
    init_k_f = _check_finite_real_scalar(init_k, "init_k")
    init_chi_f = _check_finite_real_scalar(init_chi, "init_chi")
    if init_k_f < k_min_f:
        raise ValueError(f"init_k must be >= k_min ({k_min_f}), got {init_k!r}")
    if not (chi_lo <= init_chi_f <= chi_hi):
        raise ValueError(f"init_chi must lie in chi_bounds ({chi_lo}, {chi_hi}), got {init_chi!r}")
    if _np.iscomplexobj(freqs) or _np.iscomplexobj(pxx):
        raise ValueError("freqs and pxx must be real-valued")
    freqs = _np.asarray(freqs, dtype=float)
    pxx = _np.asarray(pxx, dtype=float)
    f = freqs[keep]
    p_keep = pxx[keep]
    valid = _np.isfinite(f) & (f > 0) & _np.isfinite(p_keep)
    if int(_np.sum(valid)) < 3:
        raise ValueError(f"fit_aperiodic requires at least 3 finite positive-frequency bins, got {int(_np.sum(valid))}")
    f = f[valid]
    y = _np.log10(_np.maximum(p_keep[valid], _np.finfo(float).tiny))
    a0 = float(_np.median(y) + _np.log10(init_k_f + _np.median(f) ** init_chi_f))
    from scipy.optimize import curve_fit as _curve_fit

    popt, _ = _curve_fit(aperiodic_log10, f, y, p0=[a0, init_k_f, init_chi_f],
                         bounds=([-_np.inf, k_min_f, chi_lo],
                                 [_np.inf, _np.inf, chi_hi]),
                         maxfev=20000)
    return tuple(float(v) for v in popt)


def rate_welch_psd(rate, dt, *, win_s=1.0, overlap_frac=0.5):
    """Welch PSD of a rate trace: mean removed, Hann windows, fractional overlap."""
    if _np.iscomplexobj(rate):
        raise ValueError("rate_welch_psd supports real-valued rate traces only")
    x = _np.asarray(rate, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"rate must be 1-D, got shape {x.shape}")
    dt_f = _check_finite_real_scalar(dt, "dt", positive=True)
    win_f = _check_finite_real_scalar(win_s, "win_s", positive=True)
    ov_f = _check_finite_real_scalar(overlap_frac, "overlap_frac", nonnegative=True)
    if ov_f >= 1.0:
        raise ValueError(f"overlap_frac must satisfy 0 <= overlap_frac < 1, got {overlap_frac!r}")
    x = x - x.mean()
    fs = 1.0 / dt_f
    nperseg = int(round(win_f * fs))
    return welch_spectrum(x, fs, nperseg, int(nperseg * ov_f))


def aperiodic_spectral_peak(freqs, pxx, *, fit_lo_hz=10.0, fit_hi_hz=150.0,
                            band_lo_hz=20.0, band_hi_hz=80.0, excl_half_hz=8.0,
                            edge_hz=2.0):
    """Peak over the fitted aperiodic background, without the oscillation call.

    Returns a dict: ``peak_freq_Hz`` (f_pk), ``peak_excess`` (PE),
    ``background_Hz``, ``local_max``, ``edge_ok``, ``fit`` (refit) and
    ``fit_pass1`` (first fit).
    """
    if _np.iscomplexobj(freqs) or _np.iscomplexobj(pxx):
        raise ValueError("freqs and pxx must be real-valued")
    freqs = _np.asarray(freqs, dtype=float)
    pxx = _np.asarray(pxx, dtype=float)
    fit_band = (freqs >= fit_lo_hz) & (freqs <= fit_hi_hz)
    pk_idx = _np.flatnonzero((freqs >= band_lo_hz) & (freqs <= band_hi_hz))
    if pk_idx.size == 0:
        raise ValueError("no frequency bins in %g-%g Hz" % (band_lo_hz, band_hi_hz))
    pk_idx = pk_idx[_np.isfinite(freqs[pk_idx]) & (freqs[pk_idx] > 0) & _np.isfinite(pxx[pk_idx])]
    if pk_idx.size == 0:
        raise ValueError("no finite power bins in %g-%g Hz" % (band_lo_hz, band_hi_hz))
    pars1 = fit_aperiodic(freqs, pxx, fit_band)
    resid = (
        _np.log10(_np.maximum(pxx[pk_idx], _np.finfo(float).tiny))
        - aperiodic_log10(freqs[pk_idx], *pars1)
    )
    i = int(pk_idx[_np.argmax(resid)])
    f_pk = float(freqs[i])
    pars2 = fit_aperiodic(freqs, pxx,
                          fit_band & (_np.abs(freqs - f_pk) > excl_half_hz))
    log10_bg = float(aperiodic_log10(f_pk, *pars2))
    max_log10 = float(_np.log10(_np.finfo(float).max))
    min_log10 = float(_np.log10(_np.finfo(float).tiny))
    if _np.isnan(log10_bg):
        background = _np.nan
    elif log10_bg >= max_log10:
        background = float(_np.finfo(float).max)
    elif log10_bg <= min_log10:
        background = float(_np.finfo(float).tiny)
    else:
        background = max(float(10.0 ** log10_bg), float(_np.finfo(float).tiny))
    pe = float(pxx[i]) / background
    local_max = bool(0 < i < len(pxx) - 1 and pxx[i] > pxx[i - 1] and pxx[i] > pxx[i + 1])
    edge_ok = bool(abs(f_pk - band_lo_hz) > edge_hz
                   and abs(f_pk - band_hi_hz) > edge_hz)
    return {
        "peak_freq_Hz": f_pk,
        "peak_excess": pe,
        "background_Hz": background,
        "local_max": local_max,
        "edge_ok": edge_ok,
        "fit": pars2,
        "fit_pass1": pars1,
    }


def oscillation_call(peak_excess, edge_ok, pe_threshold=4.0):
    """Oscillation rule: PE >= pe_threshold with f_pk off the band edges."""
    return bool(peak_excess >= pe_threshold and edge_ok)


def _ref42_window(n_steps, dt_s, drop_s=2.0, keep_s=10.0):
    """Row bounds (first, end) of the analysed window."""
    dt_f = _check_finite_real_scalar(dt_s, "dt_s", positive=True)
    drop_f = _check_finite_real_scalar(drop_s, "drop_s", nonnegative=True)
    keep_f = _check_finite_real_scalar(keep_s, "keep_s", positive=True)
    fs = 1.0 / dt_f
    i0 = int(round(drop_f * fs))
    i1 = i0 + int(round(keep_f * fs))
    if n_steps < i1:
        raise ValueError("run has %d steps; the ref. 42 window needs %d" % (n_steps, i1))
    return i0, i1


def ref42_lfp(counts, dt_s, *, drop_s=2.0, keep_s=10.0, lfp_sigma_ms=1.0):
    """LFP proxy of the ref. 42 method: E spikes per bin, Gaussian-smoothed.

    The smoothing runs on the whole run, so the window edges are not
    truncated kernels.
    """
    c = _np.asarray(counts)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError("counts must be [steps, 3], got shape %r" % (c.shape,))
    i0, i1 = _ref42_window(c.shape[0], dt_s, drop_s, keep_s)
    sigma_ms = _check_finite_real_scalar(lfp_sigma_ms, "lfp_sigma_ms", positive=True)
    fs = 1.0 / float(dt_s)
    sigma = sigma_ms * 1e-3 * fs
    half = int(_np.ceil(4.0 * sigma))
    t = _np.arange(-half, half + 1, dtype=float)
    kernel = _np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= kernel.sum()
    lfp = _np.convolve(c[:, 0].astype(float), kernel, mode="same")
    return lfp[i0:i1]


def ref42_phase_delay(counts, dt_s, f_peak_hz, half_band_hz=5.0, *, drop_s=2.0,
                      keep_s=10.0, lfp_sigma_ms=1.0, butter_order=4):
    """PV->SOM delay by the ref. 42 phase method, from counts in [E | PV | SOM] order.

    Returns a dict: delay_ms, phase_PV_rad, phase_SOM_rad, n_spikes_PV,
    n_spikes_SOM, f_peak_Hz, half_band_Hz. Positive when SOM fires after PV;
    PV or SOM with no spikes in the window gives ``delay_ms`` None.
    """
    from scipy import signal as _signal

    c = _np.asarray(counts)
    if c.ndim != 2 or c.shape[1] != 3:
        raise ValueError("counts must be [steps, 3], got shape %r" % (c.shape,))
    i0, i1 = _ref42_window(c.shape[0], dt_s, drop_s, keep_s)
    if _np.iscomplexobj(c):
        raise ValueError("counts must be real-valued")
    c = _np.asarray(c, dtype=float)
    if not _np.all(_np.isfinite(c)):
        raise ValueError("counts must contain only finite values")
    f_peak = _check_finite_real_scalar(f_peak_hz, "f_peak_hz", positive=True)
    half = _check_finite_real_scalar(half_band_hz, "half_band_hz", positive=True)
    butter_order_i = _check_int_scalar(butter_order, "butter_order", min_value=1)
    fs = 1.0 / float(dt_s)
    if not (0.0 < half < f_peak and f_peak + half < fs / 2.0):
        raise ValueError("band must satisfy 0 < half_band_hz < f_peak_hz and "
                         "f_peak_hz + half_band_hz < Nyquist (got half=%r, f=%r)" % (half, f_peak))
    x = ref42_lfp(c, dt_s, drop_s=drop_s, keep_s=keep_s, lfp_sigma_ms=lfp_sigma_ms)
    w = c[i0:i1]
    if _np.ptp(x) == 0.0:
        pv_sum = float(w[:, 1].sum())
        som_sum = float(w[:, 2].sum())
        return {
            "delay_ms": None,
            "phase_PV_rad": None,
            "phase_SOM_rad": None,
            "n_spikes_PV": int(round(pv_sum)) if pv_sum > 0 else 0,
            "n_spikes_SOM": int(round(som_sum)) if som_sum > 0 else 0,
            "f_peak_Hz": f_peak,
            "half_band_Hz": half,
        }
    sos = _signal.butter(butter_order_i,
                         [(f_peak - half) / (fs / 2.0), (f_peak + half) / (fs / 2.0)],
                         btype="bandpass", output="sos")
    phase = _np.angle(_signal.hilbert(_signal.sosfiltfilt(sos, x)))

    def group_phase(col):
        n = w[:, col].sum()
        if n <= 0:
            return None, 0
        return float(_np.angle(_np.sum(w[:, col] * _np.exp(1j * phase)))), int(round(n))

    pv_phi, n_pv = group_phase(1)
    som_phi, n_som = group_phase(2)
    delay_ms = None
    if pv_phi is not None and som_phi is not None:
        d = float(_np.angle(_np.exp(1j * (som_phi - pv_phi))))
        delay_ms = d / (2.0 * _np.pi * f_peak) * 1e3
    return {"delay_ms": delay_ms, "phase_PV_rad": pv_phi, "phase_SOM_rad": som_phi,
            "n_spikes_PV": n_pv, "n_spikes_SOM": n_som,
            "f_peak_Hz": f_peak, "half_band_Hz": half}


def pairwise_phase_consistency(phase_groups):
    """Pairwise phase consistency (PPC) per neuron (paper ref. 36).

    For one neuron with ``n >= 2`` spike phases ``phi_1..phi_n`` (radians):

        PPC = (|sum_k exp(i phi_k)|**2 - n) / (n * (n - 1))

    which equals the mean of ``cos(phi_i - phi_j)`` over the ``n(n-1)/2``
    unordered pairs ``i < j`` (Vinck et al. 2012, J Comput Neurosci; cited as
    ref. 36 in the paper, whose Methods say only "the pairwise
    phase-consistency measure, PPC").

    A neuron with fewer than 2 spikes has no PPC and gets NaN.

    Parameters
    ----------
    phase_groups : sequence of array-like
        One 1-D array of spike phases (radians) per neuron; ragged lengths and
        empty groups are allowed.

    Returns
    -------
    per_neuron : ndarray of float
        Per-neuron PPC; NaN where a neuron has fewer than 2 spikes.
    mean : float
        Population mean over the neurons that have a value (``np.nanmean``);
        NaN when no neuron has a value.
    """
    groups = list(phase_groups)
    per = _np.full(len(groups), _np.nan)
    for i, ph in enumerate(groups):
        if _np.iscomplexobj(ph):
            raise ValueError("pairwise_phase_consistency supports real-valued phases only")
        ph = _np.asarray(ph, dtype=float).ravel()
        n = ph.size
        if n < 2:
            continue
        s = _np.abs(_np.sum(_np.exp(1j * ph)))
        per[i] = (s * s - n) / (n * (n - 1.0))
    mean = float(_np.nanmean(per)) if _np.any(~_np.isnan(per)) else _np.nan
    return per, mean
