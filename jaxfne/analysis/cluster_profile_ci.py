"""Cluster/session block-bootstrap, profile-likelihood, and Hessian-conditioning diagnostics.

Internal analysis helpers for autocorrelated time-series and hierarchical parameter fits
(analogous to :mod:`jaxfne.analysis.fisher_design`), preventing anti-conservative
bin-level confidence intervals when observations exhibit temporal or within-session
dependence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

__all__ = [
    "ClusterBootstrapCIReport",
    "HessianConditionReport",
    "ProfileCIResult",
    "cluster_block_indices",
    "cluster_bootstrap_ci",
    "hessian_conditioning",
    "profile_likelihood_ci",
]


@dataclass(frozen=True)
class HessianConditionReport:
    """Spectral conditioning summary of the loss Hessian at ``theta``."""

    hessian: np.ndarray
    eigenvalues: np.ndarray
    is_positive_definite: bool
    condition_number: float
    effective_rank: int
    rank_tol: float
    ill_conditioned_directions: np.ndarray


@dataclass(frozen=True)
class ClusterBootstrapCIReport:
    """Comparison of cluster/block bootstrap against matched i.i.d. bootstrap."""

    estimate: float
    se_cluster: float
    ci_cluster_low: float
    ci_cluster_high: float
    se_iid: float | None
    ci_iid_low: float | None
    ci_iid_high: float | None
    variance_inflation_factor: float | None
    n_clusters: int
    n_boot: int
    alpha: float


@dataclass(frozen=True)
class ProfileCIResult:
    """Profile-likelihood confidence interval along one parameter coordinate."""

    param_index: int
    theta_hat: float
    loss_hat: float
    grid: np.ndarray
    profile_loss: np.ndarray
    threshold_loss: float
    delta_threshold: float
    ci_low: float | None
    ci_high: float | None
    bounded_low: bool
    bounded_high: bool
    alpha: float
    dof: int
    scale_factor: float


def _as_finite_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError(f"{name} must be a non-empty 1-D array; got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_alpha(alpha: float) -> float:
    a = float(alpha)
    if not np.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha!r}")
    return a


def hessian_conditioning(
    loss_fn: Callable[[jax.Array], jax.Array],
    theta,
    *,
    rank_tol: float | None = None,
) -> HessianConditionReport:
    """Compute the symmetrized exact Hessian spectrum and ill-conditioned directions.

    ``effective_rank`` counts eigenvalues with ``|lambda| > rank_tol * max(|lambda|)``.
    ``condition_number`` is ``lambda_max / lambda_min`` when strictly positive definite
    (all eigenvalues positive and above tolerance), else ``inf``.
    When ``rank_tol`` is ``None``, defaults to ``p * eps`` using the machine epsilon of
    the Hessian's output dtype (e.g. float32 unless x64 is enabled).
    """
    tol_override: float | None = None
    if rank_tol is not None:
        tol_override = float(rank_tol)
        if not np.isfinite(tol_override) or tol_override < 0.0:
            raise ValueError(f"rank_tol must be finite and non-negative; got {rank_tol!r}")

    th_np = _as_finite_1d(theta, "theta")
    th = jnp.asarray(th_np)
    hess_raw = np.asarray(jax.hessian(loss_fn)(th))
    if np.iscomplexobj(hess_raw):
        raise ValueError("Hessian must be real-valued")
    eps = (
        float(np.finfo(hess_raw.dtype).eps)
        if np.issubdtype(hess_raw.dtype, np.floating)
        else float(np.finfo(float).eps)
    )
    hess = hess_raw.astype(float)
    if hess.shape != (th_np.size, th_np.size) or not np.all(np.isfinite(hess)):
        raise ValueError(f"Hessian must be finite with shape ({th_np.size}, {th_np.size}); got {hess.shape}")
    hess_sym = 0.5 * (hess + hess.T)
    tol = tol_override if tol_override is not None else float(th_np.size * eps)

    # eigh returns ascending order; reverse to descending
    evals_asc, evecs_asc = np.linalg.eigh(hess_sym)
    evals = evals_asc[::-1]
    evecs = evecs_asc[:, ::-1]

    max_abs = float(np.max(np.abs(evals)))
    if max_abs == 0.0:
        return HessianConditionReport(
            hessian=hess_sym,
            eigenvalues=evals,
            is_positive_definite=False,
            condition_number=float("inf"),
            effective_rank=0,
            rank_tol=tol,
            ill_conditioned_directions=evecs.copy(),
        )

    cutoff = tol * max_abs
    active = np.abs(evals) > cutoff
    effective_rank = int(np.sum(active))
    is_pd = bool(np.all(evals > cutoff))
    cond = float(evals[0] / evals[-1]) if is_pd else float("inf")
    ill_dirs = evecs[:, ~active]

    return HessianConditionReport(
        hessian=hess_sym,
        eigenvalues=evals,
        is_positive_definite=is_pd,
        condition_number=cond,
        effective_rank=effective_rank,
        rank_tol=tol,
        ill_conditioned_directions=ill_dirs,
    )


def cluster_block_indices(
    n_samples: int,
    *,
    block_size: int | None = None,
    cluster_ids: Sequence | np.ndarray | None = None,
) -> list[np.ndarray]:
    """Partition ``0..n_samples-1`` into contiguous blocks or explicit cluster ID groups.

    Exactly one of ``block_size`` or ``cluster_ids`` must be provided.
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
        raise ValueError(f"n_samples must be a positive integer; got {n_samples!r}")
    if (block_size is None) == (cluster_ids is None):
        raise ValueError("Specify exactly one of block_size or cluster_ids")

    n = int(n_samples)
    if block_size is not None:
        if not isinstance(block_size, (int, np.integer)) or block_size <= 0:
            raise ValueError(f"block_size must be a positive integer; got {block_size!r}")
        bs = int(block_size)
        return [np.arange(start, min(start + bs, n), dtype=int) for start in range(0, n, bs)]

    ids = np.asarray(cluster_ids)
    if ids.ndim != 1 or ids.size != n:
        raise ValueError(f"cluster_ids must be 1-D of length {n}; got shape {ids.shape}")
    unique_ids = []
    seen = set()
    for val in ids.tolist():
        if val not in seen:
            seen.add(val)
            unique_ids.append(val)
    return [np.flatnonzero(ids == cid).astype(int) for cid in unique_ids]


def cluster_bootstrap_ci(
    fit_fn: Callable[[np.ndarray], float],
    data,
    *,
    cluster_ids: Sequence | np.ndarray | None = None,
    block_size: int | None = None,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    compare_iid: bool = True,
) -> ClusterBootstrapCIReport:
    """Compute percentile cluster/block-bootstrap CIs and optional i.i.d. comparison.

    Resamples whole clusters or contiguous time blocks with replacement to preserve
    within-cluster or temporal autocorrelation. ``variance_inflation_factor`` is
    ``(se_cluster / se_iid) ** 2`` when ``compare_iid=True`` and ``se_iid > 0``,
    else ``None``. Raises ``ValueError`` if any bootstrap replicate is non-finite.
    """
    a = _validate_alpha(alpha)
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 2:
        raise ValueError(f"n_boot must be an integer >= 2; got {n_boot!r}")

    arr = np.asarray(data)
    if arr.ndim == 0 or arr.shape[0] < 2:
        raise ValueError(f"data must have at least 2 observations along axis 0; got shape {arr.shape}")

    n = int(arr.shape[0])
    blocks = cluster_block_indices(n, block_size=block_size, cluster_ids=cluster_ids)
    n_clusters = len(blocks)
    if n_clusters < 2:
        raise ValueError(f"Need at least 2 clusters/blocks to bootstrap; got {n_clusters}")

    est = float(fit_fn(arr))
    if not np.isfinite(est):
        raise ValueError(f"fit_fn(data) returned non-finite estimate: {est!r}")

    rng = np.random.default_rng(seed)
    boot_cluster = np.empty(int(n_boot), dtype=float)
    for b in range(int(n_boot)):
        draw = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([blocks[k] for k in draw])
        val = float(fit_fn(arr[idx]))
        if not np.isfinite(val):
            raise ValueError(f"fit_fn returned non-finite cluster bootstrap replicate at draw {b}: {val!r}")
        boot_cluster[b] = val

    q_lo, q_hi = 100.0 * (0.5 * a), 100.0 * (1.0 - 0.5 * a)
    se_cluster = float(np.std(boot_cluster, ddof=1))
    ci_cl_lo, ci_cl_hi = (float(x) for x in np.percentile(boot_cluster, [q_lo, q_hi]))

    se_iid: float | None = None
    ci_iid_lo: float | None = None
    ci_iid_hi: float | None = None
    vif: float | None = None

    if compare_iid:
        boot_iid = np.empty(int(n_boot), dtype=float)
        for b in range(int(n_boot)):
            idx = rng.integers(0, n, size=n)
            val = float(fit_fn(arr[idx]))
            if not np.isfinite(val):
                raise ValueError(f"fit_fn returned non-finite i.i.d. bootstrap replicate at draw {b}: {val!r}")
            boot_iid[b] = val
        se_iid = float(np.std(boot_iid, ddof=1))
        ci_iid_lo, ci_iid_hi = (float(x) for x in np.percentile(boot_iid, [q_lo, q_hi]))
        vif = float((se_cluster / se_iid) ** 2) if se_iid > 0.0 else None

    return ClusterBootstrapCIReport(
        estimate=est,
        se_cluster=se_cluster,
        ci_cluster_low=ci_cl_lo,
        ci_cluster_high=ci_cl_hi,
        se_iid=se_iid,
        ci_iid_low=ci_iid_lo,
        ci_iid_high=ci_iid_hi,
        variance_inflation_factor=vif,
        n_clusters=n_clusters,
        n_boot=int(n_boot),
        alpha=a,
    )


def _interpolate_crossings(
    grid: np.ndarray,
    profile_loss: np.ndarray,
    threshold: float,
    theta_hat: float,
) -> tuple[float | None, float | None, bool, bool]:
    if not np.isfinite(threshold) or not np.isfinite(theta_hat):
        raise ValueError(f"threshold and theta_hat must be finite; got {threshold!r}, {theta_hat!r}")
    if not np.all(np.isfinite(profile_loss)):
        bad = np.flatnonzero(~np.isfinite(profile_loss)).tolist()
        raise ValueError(f"profile_loss must contain only finite values; non-finite at indices {bad}")
    nearest = int(np.argmin(np.abs(grid - theta_hat)))
    if profile_loss[nearest] > threshold:
        raise ValueError(
            f"profile_loss at nearest grid point to theta_hat ({grid[nearest]!r}) "
            f"exceeds threshold ({profile_loss[nearest]!r} > {threshold!r})"
        )

    above = profile_loss > threshold
    left_mask = grid <= theta_hat
    right_mask = grid >= theta_hat

    ci_low: float | None = None
    bounded_low = False
    left_idx = np.flatnonzero(left_mask & above)
    if left_idx.size > 0:
        i = int(left_idx[-1])
        bounded_low = True
        if i + 1 < grid.size and profile_loss[i + 1] <= threshold:
            denom = profile_loss[i + 1] - profile_loss[i]
            if np.isfinite(denom) and denom != 0.0:
                frac = (threshold - profile_loss[i]) / denom
                ci_low = float(grid[i] + frac * (grid[i + 1] - grid[i]))
            else:
                ci_low = float(grid[i])
        else:
            ci_low = float(grid[i])

    ci_high: float | None = None
    bounded_high = False
    right_idx = np.flatnonzero(right_mask & above)
    if right_idx.size > 0:
        j = int(right_idx[0])
        bounded_high = True
        if j - 1 >= 0 and profile_loss[j - 1] <= threshold:
            denom = profile_loss[j] - profile_loss[j - 1]
            if np.isfinite(denom) and denom != 0.0:
                frac = (threshold - profile_loss[j - 1]) / denom
                ci_high = float(grid[j - 1] + frac * (grid[j] - grid[j - 1]))
            else:
                ci_high = float(grid[j])
        else:
            ci_high = float(grid[j])

    if ci_low is not None and ci_high is not None and ci_low > ci_high:
        raise ValueError(f"Interpolated CI is inverted: ci_low ({ci_low!r}) > ci_high ({ci_high!r})")

    return ci_low, ci_high, bounded_low, bounded_high


def profile_likelihood_ci(
    loss_fn: Callable[[jax.Array], jax.Array],
    theta_hat,
    param_index: int,
    grid,
    *,
    alpha: float = 0.05,
    dof: int = 1,
    optimize_nuisance: bool = True,
    scale_factor: float = 1.0,
    maxiter: int = 200,
) -> ProfileCIResult:
    """Compute a profile-likelihood confidence interval for ``theta[param_index]``.

    ``loss_fn`` is treated as a negative log-likelihood (so the threshold is
    ``loss_hat + 0.5 * scale_factor * chi2_{1 - alpha}(dof)``). When
    ``optimize_nuisance=True`` and ``len(theta_hat) > 1``, nuisance coordinates are
    re-minimized with BFGS using exact ``jax.value_and_grad`` gradients.
    """
    a = _validate_alpha(alpha)
    if not isinstance(dof, (int, np.integer)) or dof < 1:
        raise ValueError(f"dof must be a positive integer; got {dof!r}")
    sf = float(scale_factor)
    if not np.isfinite(sf) or sf <= 0.0:
        raise ValueError(f"scale_factor must be finite and positive; got {scale_factor!r}")
    if not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError(f"maxiter must be a positive integer; got {maxiter!r}")

    th_hat = _as_finite_1d(theta_hat, "theta_hat")
    p = th_hat.size
    if not isinstance(param_index, (int, np.integer)) or not (0 <= int(param_index) < p):
        raise ValueError(f"param_index must be in [0, {p - 1}]; got {param_index!r}")
    idx = int(param_index)

    g = np.sort(_as_finite_1d(grid, "grid"))
    if g.size < 2:
        raise ValueError("grid must contain at least 2 points")

    loss_hat = float(loss_fn(jnp.asarray(th_hat)))
    if not np.isfinite(loss_hat):
        raise ValueError(f"loss_fn(theta_hat) returned non-finite value: {loss_hat!r}")

    nuisance_idx = np.array([k for k in range(p) if k != idx], dtype=int)
    profile_loss = np.empty(g.size, dtype=float)

    if optimize_nuisance and nuisance_idx.size > 0:
        def _build_full(val: float, nuis: jax.Array) -> jax.Array:
            full = jnp.zeros((p,), dtype=nuis.dtype)
            full = full.at[idx].set(jnp.asarray(val, dtype=nuis.dtype))
            return full.at[nuisance_idx].set(nuis)

        vg_cache = jax.jit(jax.value_and_grad(lambda nuis, val: loss_fn(_build_full(val, nuis))))

        def _val_and_grad(nuis_np: np.ndarray, val: float) -> tuple[float, np.ndarray]:
            lv, gv = vg_cache(jnp.asarray(nuis_np), float(val))
            return float(lv), np.asarray(gv, dtype=float)

        th_val = float(th_hat[idx])
        right_indices = np.flatnonzero(g >= th_val)
        left_indices = np.flatnonzero(g < th_val)[::-1]
        for branch in (right_indices, left_indices):
            nuis_init = th_hat[nuisance_idx].copy()
            for k in branch:
                res = minimize(
                    _val_and_grad,
                    nuis_init,
                    args=(float(g[k]),),
                    method="BFGS",
                    jac=True,
                    options={"maxiter": int(maxiter)},
                )
                if res.success and np.isfinite(res.fun) and np.all(np.isfinite(res.x)):
                    profile_loss[k] = float(res.fun)
                    nuis_init = res.x.copy()
                else:
                    profile_loss[k] = float("nan")
                    nuis_init = th_hat[nuisance_idx].copy()
    else:
        for k, val in enumerate(g):
            th_eval = th_hat.copy()
            th_eval[idx] = float(val)
            profile_loss[k] = float(loss_fn(jnp.asarray(th_eval)))

    delta = 0.5 * sf * float(chi2.ppf(1.0 - a, df=int(dof)))
    threshold = loss_hat + delta
    ci_low, ci_high, bounded_low, bounded_high = _interpolate_crossings(
        g, profile_loss, threshold, float(th_hat[idx])
    )

    return ProfileCIResult(
        param_index=idx,
        theta_hat=float(th_hat[idx]),
        loss_hat=loss_hat,
        grid=g,
        profile_loss=profile_loss,
        threshold_loss=threshold,
        delta_threshold=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        bounded_low=bounded_low,
        bounded_high=bounded_high,
        alpha=a,
        dof=int(dof),
        scale_factor=sf,
    )
