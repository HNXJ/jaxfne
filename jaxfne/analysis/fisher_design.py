"""Differentiable Fisher-information design helper for multi-protocol identifiability.

For observables ``y_k(theta)`` (one JAX-differentiable callable per protocol) with additive Gaussian
noise of std ``sigma``, the noise-whitened Jacobian is ``J = d y / d theta / sigma`` stacked over
protocols and the Fisher information is ``I = J^T J``. The singular spectrum of ``J`` gives the rank
(identifiable directions), the right-singular vectors below tolerance give the unidentifiable
subspace, and the condition number ``s_max / s_min`` gives the worst-direction sensitivity. Comparing
a single protocol with a protocol set (:func:`protocol_gain`) measures how much an added condition
resolves a degeneracy (e.g. the ``(s, sigma) -> (c s, c sigma)`` scale mode under one LFP condition).

Parameters are whatever coordinates ``theta`` is given in (use log-parameters for scale modes).
Forward-mode AD (``jax.jacfwd``) makes ``J`` exact to the observable's own precision; enable x64 when
the rank decision needs ``~1e-16`` separation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["FisherReport", "fisher_report", "protocol_gain", "whitened_jacobian"]


@dataclass(frozen=True)
class FisherReport:
    """Identifiability summary at one ``theta``.

    ``jacobian`` is ``[m, p]`` (noise-whitened, protocols stacked); ``fisher = jacobian.T @ jacobian``;
    ``singular_values`` has ``min(m, p)`` entries, descending; ``rank`` counts those above ``rank_tol``;
    ``null_space`` is ``[p, p - rank]`` (orthonormal columns, the unidentifiable directions);
    ``condition`` is ``s_max / s_min`` when ``rank == p``, else ``inf``.
    """

    jacobian: np.ndarray
    fisher: np.ndarray
    singular_values: np.ndarray
    rank: int
    rank_tol: float
    null_space: np.ndarray
    condition: float


def _theta(theta) -> jax.Array:
    arr = np.asarray(theta)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"theta must be a non-empty 1-D array; got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
        raise ValueError("theta must be a finite real array")
    return jnp.asarray(arr if np.issubdtype(arr.dtype, np.floating) else arr.astype(float))


def _sigma(noise_sigma, m: int) -> np.ndarray:
    raw = np.asarray(noise_sigma)
    if (
        raw.dtype == np.bool_
        or not np.issubdtype(raw.dtype, np.number)
        or np.iscomplexobj(raw)
    ):
        raise ValueError(
            f"noise_sigma must be a positive finite real scalar or a length-{m} vector; got dtype {raw.dtype}"
        )
    s = raw.astype(float, copy=False)
    if s.ndim == 0:
        s = np.full(m, float(s))
    if s.shape != (m,) or not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError(
            f"noise_sigma must be a positive finite scalar or a length-{m} vector; got shape {s.shape}"
        )
    return s


def _raw_jacobian(observable: Callable, th: jax.Array) -> np.ndarray:
    """Un-whitened ``[m, p]`` Jacobian in the observable's own dtype (its eps sets the rank tolerance)."""

    def _flat_obs(t: jax.Array) -> jax.Array:
        return jnp.ravel(observable(t))

    out = jax.eval_shape(_flat_obs, th)
    if np.issubdtype(out.dtype, np.complexfloating):
        raise ValueError("observable must be real-valued; got complex Jacobian")
    if not np.issubdtype(out.dtype, np.inexact):
        raise ValueError("observable must return inexact real values")
    jac = np.asarray(jax.jacfwd(_flat_obs)(th))
    if jac.ndim != 2 or jac.shape[1] != th.size:
        raise ValueError(f"observable must map theta [{th.size}] to an array; got Jacobian shape {jac.shape}")
    if np.iscomplexobj(jac):
        raise ValueError("observable must be real-valued; got complex Jacobian")
    if not np.issubdtype(jac.dtype, np.inexact):
        raise ValueError("observable must return inexact real values")
    if not np.all(np.isfinite(jac)):
        raise ValueError("observable Jacobian is not finite at theta")
    return jac


def whitened_jacobian(observable: Callable, theta, *, noise_sigma=1.0) -> np.ndarray:
    """``[m, p]`` Jacobian of ``observable(theta)`` (flattened to ``m`` outputs) divided by ``noise_sigma``.

    ``noise_sigma`` is a positive scalar or a length-``m`` vector (per-output std).
    """
    jac = _raw_jacobian(observable, _theta(theta))
    whitened = jac / _sigma(noise_sigma, jac.shape[0])[:, None]
    if not np.all(np.isfinite(whitened)):
        raise ValueError("whitened Jacobian is not finite after dividing by noise_sigma")
    return whitened


def fisher_report(
    observables: Sequence[Callable],
    theta,
    *,
    noise_sigma=1.0,
    rank_tol: float | None = None,
) -> FisherReport:
    """Stack the whitened Jacobians of ``observables`` at ``theta`` and summarise identifiability.

    ``noise_sigma``: positive scalar (all rows) or a vector over the stacked rows.
    ``rank_tol``: absolute singular-value threshold; default ``max(m, p) * eps * s_max`` with ``eps`` of
    the coarsest observable Jacobian dtype (float32 unless all observables are float64), so a float32
    run uses ``~1e-7``.
    """
    obs = list(observables)
    if not obs or not all(callable(f) for f in obs):
        raise ValueError("observables must be a non-empty sequence of callables")
    if rank_tol is not None:
        tol_arr = np.asarray(rank_tol)
        if (
            isinstance(rank_tol, (bool, np.bool_))
            or tol_arr.ndim != 0
            or not np.issubdtype(tol_arr.dtype, np.number)
            or np.iscomplexobj(tol_arr)
        ):
            raise ValueError(f"rank_tol must be a finite value >= 0; got {rank_tol!r}")
        try:
            tol_val = float(tol_arr.item())
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"rank_tol must be a finite value >= 0; got {rank_tol!r}") from exc
        if not (np.isfinite(tol_val) and tol_val >= 0.0):
            raise ValueError(f"rank_tol must be a finite value >= 0; got {rank_tol!r}")
        rank_tol = tol_val
    th = _theta(theta)
    raw = [_raw_jacobian(f, th) for f in obs]
    eps = max(float(np.finfo(j.dtype).eps) for j in raw)  # coarsest observable precision, not sigma's
    stacked = np.vstack(raw)
    stacked = stacked / _sigma(noise_sigma, stacked.shape[0])[:, None]
    if not np.all(np.isfinite(stacked)):
        raise ValueError("whitened Jacobian is not finite after dividing by noise_sigma")
    m, p = stacked.shape
    _, s, vh = np.linalg.svd(stacked, full_matrices=True)
    tol = float(rank_tol) if rank_tol is not None else float(max(m, p) * eps * (s[0] if s.size else 0.0))
    rank = int(np.sum(s > tol))
    condition = float(s[0] / s[p - 1]) if rank == p and s[p - 1] > 0 else float("inf")
    return FisherReport(
        jacobian=stacked,
        fisher=stacked.T @ stacked,
        singular_values=s,
        rank=rank,
        rank_tol=tol,
        null_space=vh[rank:].T.copy(),
        condition=condition,
    )


def protocol_gain(single: FisherReport, multi: FisherReport) -> dict[str, float | int]:
    """Compare a single-protocol report with a protocol-set report at the same ``theta``.

    ``sv_min_gain`` is ``s_p(multi) / s_p(single)`` (the ``p``-th singular value, ``0`` when fewer than
    ``p`` rows; denominator floored at the smallest positive float), so a resolved degeneracy gives a
    large finite number.
    """
    p = single.fisher.shape[0]
    if multi.fisher.shape[0] != p:
        raise ValueError(f"reports have different parameter counts: {p} vs {multi.fisher.shape[0]}")

    def smin(r: FisherReport) -> float:
        return float(r.singular_values[p - 1]) if r.singular_values.size >= p else 0.0

    num = smin(multi)
    den = max(smin(single), float(np.finfo(float).tiny))
    with np.errstate(over="ignore"):
        gain = float(np.float64(num) / np.float64(den))
    if np.isinf(gain) and gain > 0:
        gain = float(np.finfo(float).max)
    return {
        "rank_single": single.rank,
        "rank_multi": multi.rank,
        "cond_single": single.condition,
        "cond_multi": multi.condition,
        "sv_min_gain": gain,
    }
