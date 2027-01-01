"""Spectral Granger causality and directionality (NumPy only).

Geweke (1982) spectral decomposition of a bivariate vector-autoregressive
fit: ``granger_spectral`` fits ``VAR(order)`` to two simultaneously sampled
traces by least squares and decomposes the spectral density matrix, so
``gc_xy[f]`` is the directed influence ``x -> y`` at ``freqs_hz[f]`` and
``gc_yx[f]`` the reverse. ``directionality_index`` is the paper's DAI
form (Mejias et al. 2016, Eq. 1)::

    DAI(f) = (GC_{x->y}(f) - GC_{y->x}(f)) / (GC_{x->y}(f) + GC_{y->x}(f)).

No engine import: both functions take and return plain NumPy arrays, so
lane scorers can call them on binned spike trains or rate traces without
touching the simulator.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


_MAX_AF_COND = 1e12
_MAX_SPECTRAL_RADIUS = 1.0 - 1e-12


def _as_real_array(name: str, values: Any) -> np.ndarray:
    """Convert values to a float ndarray, rejecting bool, complex, and non-numeric dtypes."""
    raw = np.asarray(values)
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must be real numeric, not bool")
    if np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric, not complex")
    if not (
        np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)
    ):
        raise ValueError(f"{name} must be real numeric, got dtype {raw.dtype!r}")
    return raw.astype(float, copy=False)


def _checked_trace(name: str, values: Any, n: int | None = None) -> np.ndarray:
    """Finite 1-D float trace, refusing the rest by name."""
    arr = _as_real_array(f"granger {name}", values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"granger {name} is not realized: it takes a non-empty 1-D trace; "
            f"got shape {arr.shape!r}"
        )
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"granger {name} must stay finite")
    if n is not None and arr.size != n:
        raise ValueError(
            f"granger traces disagree: {name} has {arr.size} samples, "
            f"expected {n}"
        )
    return arr


def granger_spectral(
    x: Any,
    y: Any,
    dt_ms: float,
    order: int,
    freqs_hz: Any,
) -> dict[str, np.ndarray]:
    """Spectral Granger causality between two traces (Geweke 1982).

    Fits a bivariate ``VAR(order)`` by least squares to demeaned traces, forms
    the spectral transfer ``H(f) = A(f)^{-1}`` with
    ``A(f) = I - sum_k A_k exp(-2j pi f k dt)`` and the spectral density
    ``S(f) = H(f) Sigma H(f)*``, then::

        gc_{x->y}(f) = ln(S_yy / (S_yy - (Sigma_xx - Sigma_xy^2/Sigma_yy) |H_yx|^2)).

    ``dt_ms`` is finite and > 0; ``order`` is an int >= 1; traces are 1-D and
    need at least ``3 * order`` samples after the lag window (fewer leave the
    least-squares fit underdetermined and are refused); every ``freqs_hz``
    entry lies in ``(0, Nyquist]`` in a 1-D array (anything else is refused,
    never clipped). Rank-deficient design matrices, non-stationary VAR fits
    (companion spectral radius >= 1), singular residual covariances,
    ill-conditioned transfers, and non-positive Geweke denominators are
    refused. Returns ``{"freqs_hz", "gc_xy", "gc_yx"}`` float arrays
    (``gc_xy`` is ``x -> y``). Non-negative up to least-squares noise:
    tiny negative values from an exactly uncoupled fit clip at 0.0.
    """
    if isinstance(dt_ms, (bool, np.bool_)) or (
        isinstance(dt_ms, np.ndarray) and np.issubdtype(dt_ms.dtype, np.bool_)
    ):
        raise ValueError(
            f"granger dt_ms={dt_ms!r} is not realized: it takes a finite value > 0"
        )
    try:
        dt = float(dt_ms)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"granger dt_ms={dt_ms!r} is not realized: it takes a finite value > 0"
        ) from exc
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(
            f"granger dt_ms={dt_ms!r} is not realized: it takes a finite value > 0"
        )
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError(
            f"granger order={order!r} is not realized: it takes an int >= 1"
        )
    order = int(order)
    if order < 1:
        raise ValueError(
            f"granger order={order!r} is not realized: it takes an int >= 1"
        )
    xa = _checked_trace("x", x)
    ya = _checked_trace("y", y, n=xa.size)
    n = xa.size
    if n - order < 3 * order:
        raise ValueError(
            f"granger series (n={n}) too short for order={order}: the "
            f"least-squares fit needs at least {3 * order} post-lag samples; "
            "pass longer traces or a smaller order"
        )
    if float(np.ptp(xa)) == 0.0 or float(np.ptp(ya)) == 0.0:
        raise ValueError(
            "granger_spectral: a constant series (zero variance) has no directed spectrum; "
            "the spectra are undefined, not zero"
        )
    freqs = _as_real_array("granger freqs_hz", freqs_hz)
    if freqs.ndim != 1 or freqs.size == 0 or not bool(np.isfinite(freqs).all()):
        raise ValueError(
            f"granger freqs_hz takes a non-empty 1-D finite array; got shape {freqs.shape!r}"
        )
    nyquist = 1000.0 / (2.0 * dt)
    if bool((freqs <= 0.0).any()) or bool((freqs > nyquist).any()):
        raise ValueError(
            f"granger freqs_hz={freqs!r} is not realized: every entry lies in "
            f"(0, Nyquist] with Nyquist={nyquist} Hz at dt_ms={dt}"
        )
    # Demean and independently rescale each channel: gc_xy/gc_yx and companion
    # eigenvalues are invariant under diagonal scaling D = diag(sx, sy), and
    # neither A_k nor Sigma is returned.
    xa = xa - float(np.mean(xa))
    ya = ya - float(np.mean(ya))
    sx = float(np.max(np.abs(xa)))
    sy = float(np.max(np.abs(ya)))
    if not (math.isfinite(sx) and math.isfinite(sy) and sx > 0.0 and sy > 0.0):
        raise ValueError(
            "granger_spectral: demeaned series must stay finite with positive scale"
        )
    xa = xa / sx
    ya = ya / sy
    # VAR(order) by least squares: Y = Z @ B, Z rows are the 2*order lags.
    cols = []
    for k in range(1, order + 1):
        cols.append(xa[order - k : n - k])
        cols.append(ya[order - k : n - k])
    Z = np.column_stack(cols)
    Y = np.column_stack([xa[order:], ya[order:]])
    coef, _, rank, _ = np.linalg.lstsq(Z, Y, rcond=None)
    if rank < 2 * order:
        raise ValueError(
            f"granger VAR({order}) design matrix is rank-deficient "
            f"(rank={rank} < {2 * order})"
        )
    resid = Y - Z @ coef
    dof = resid.shape[0] - 2 * order
    sigma = (resid.T @ resid) / dof
    # VAR coefficient matrices A_k (2x2 each): coef rows alternate x/y lags.
    Aks = np.zeros((order, 2, 2))
    for k in range(order):
        Aks[k, 0, 0] = coef[2 * k, 0]
        Aks[k, 0, 1] = coef[2 * k + 1, 0]
        Aks[k, 1, 0] = coef[2 * k, 1]
        Aks[k, 1, 1] = coef[2 * k + 1, 1]
    dim = 2 * order
    companion = np.zeros((dim, dim), dtype=float)
    for k in range(order):
        companion[:2, 2 * k : 2 * (k + 1)] = Aks[k]
    if order > 1:
        companion[2:, : dim - 2] = np.eye(dim - 2)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
    if not math.isfinite(spectral_radius) or spectral_radius >= _MAX_SPECTRAL_RADIUS:
        raise ValueError(
            f"granger VAR({order}) fit is non-stationary "
            f"(companion spectral radius={spectral_radius:.6g} >= 1.0)"
        )
    sxx, sxy, syy = float(sigma[0, 0]), float(sigma[0, 1]), float(sigma[1, 1])
    if not (math.isfinite(sxx) and math.isfinite(sxy) and math.isfinite(syy)):
        raise ValueError(
            "granger_spectral: residual covariance under the VAR fit is non-finite"
        )
    if not (sxx > 0.0 and syy > 0.0):
        raise ValueError(
            "granger_spectral: a series has zero residual variance under the VAR fit "
            "(constant or exactly predicted), so its directed spectra are undefined, not zero"
        )
    cond_xx = sxx - sxy * sxy / syy
    cond_yy = syy - sxy * sxy / sxx
    if not (
        math.isfinite(cond_xx)
        and math.isfinite(cond_yy)
        and cond_xx > 1e-12 * sxx
        and cond_yy > 1e-12 * syy
    ):
        raise ValueError(
            "granger_spectral: residual covariance is singular (collinear innovations), "
            "so the directed spectra are undefined"
        )
    gc_xy = np.zeros_like(freqs)
    gc_yx = np.zeros_like(freqs)
    eye = np.eye(2)
    for i, f in enumerate(freqs.tolist()):
        phase = -2.0 * math.pi * float(f) * (dt / 1000.0)
        Af = eye - sum(
            Aks[k] * complex(math.cos(phase * (k + 1)), math.sin(phase * (k + 1)))
            for k in range(order)
        )
        cond_af = float(np.linalg.cond(Af))
        if not math.isfinite(cond_af) or cond_af >= _MAX_AF_COND:
            raise ValueError(
                f"granger VAR({order}) transfer is ill-conditioned or singular at f={f} Hz "
                f"(cond={cond_af:.3e}): the fit is degenerate there; pass a smaller order"
            )
        try:
            H = np.linalg.inv(Af)
        except np.linalg.LinAlgError:
            raise ValueError(
                f"granger VAR({order}) transfer is singular at f={f} Hz: "
                "the fit is degenerate there (near-unit-root dynamics); "
                "pass a smaller order"
            )
        S = H @ sigma @ H.conj().T
        s_yy, s_xx = float(S[1, 1].real), float(S[0, 0].real)
        if not (math.isfinite(s_yy) and math.isfinite(s_xx) and s_yy > 0.0 and s_xx > 0.0):
            raise ValueError(
                f"granger VAR({order}) spectral density is non-positive or non-finite at f={f} Hz"
            )
        den_xy = syy * abs(H[1, 1] + (sxy / syy) * H[1, 0]) ** 2
        den_yx = sxx * abs(H[0, 0] + (sxy / sxx) * H[0, 1]) ** 2
        if not (
            math.isfinite(den_xy)
            and den_xy > 0.0
            and math.isfinite(den_yx)
            and den_yx > 0.0
        ):
            raise ValueError(
                f"granger VAR({order}) Geweke denominator is non-positive or non-finite at f={f} Hz"
            )
        val_xy = math.log1p(cond_xx * abs(H[1, 0]) ** 2 / den_xy)
        val_yx = math.log1p(cond_yy * abs(H[0, 1]) ** 2 / den_yx)
        if not (math.isfinite(val_xy) and math.isfinite(val_yx)):
            raise ValueError(
                f"granger VAR({order}) produced non-finite spectral causality at f={f} Hz"
            )
        gc_xy[i] = val_xy
        gc_yx[i] = val_yx
    return {
        "freqs_hz": freqs.copy(),
        "gc_xy": np.maximum(gc_xy, 0.0),
        "gc_yx": np.maximum(gc_yx, 0.0),
    }


def directionality_index(gc_xy: Any, gc_yx: Any) -> np.ndarray:
    """Directionality (DAI) index from two directed spectra (Mejias Eq. 1).

    Elementwise ``(gc_xy - gc_yx) / (gc_xy + gc_yx)`` over scalars or
    broadcastable arrays; ``0/0`` (no coupling either way) reads as 0.0,
    never NaN. Finite, non-negative inputs only.
    """
    a = _as_real_array("directionality gc_xy", gc_xy)
    b = _as_real_array("directionality gc_yx", gc_yx)
    try:
        a, b = np.broadcast_arrays(a, b)
    except ValueError:
        raise ValueError(
            f"directionality shapes {a.shape} and {b.shape} do not broadcast"
        )
    if not bool(np.isfinite(a).all()) or not bool(np.isfinite(b).all()):
        raise ValueError("directionality inputs must stay finite")
    if bool((a < 0.0).any()) or bool((b < 0.0).any()):
        raise ValueError("directionality inputs must be non-negative")
    scale = np.maximum(a, b)
    out = np.zeros_like(scale, dtype=float)
    nz = scale > 0.0
    a_scaled = a[nz] / scale[nz]
    b_scaled = b[nz] / scale[nz]
    out[nz] = (a_scaled - b_scaled) / (a_scaled + b_scaled)
    return out
