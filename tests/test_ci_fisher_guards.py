"""Regression guards for cluster/profile CI, Hessian conditioning, and Fisher design."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.cluster_profile_ci import (
    _interpolate_crossings,
    cluster_bootstrap_ci,
    hessian_conditioning,
    profile_likelihood_ci,
)
from jaxfne.analysis.fisher_design import fisher_report, whitened_jacobian


# --- H3: _interpolate_crossings non-finite and degenerate-threshold guards ---


def test_interpolate_crossings_rejects_nan_profile_loss():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([np.nan, 0.5, 0.0, 0.5, 5.0])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_pos_inf_left_crossing():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([np.inf, 0.5, 0.0, 0.5, 5.0])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_pos_inf_right_crossing():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([5.0, 0.5, 0.0, 0.5, np.inf])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_neg_inf_profile_loss():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([5.0, -np.inf, 0.0, 0.5, 5.0])
    with pytest.raises(ValueError, match="finite"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_rejects_theta_hat_above_threshold():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([10.0, 5.0, 3.0, 5.0, 10.0])
    with pytest.raises(ValueError, match="threshold"):
        _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)


def test_interpolate_crossings_positive_control_linear_exact():
    grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    loss = np.array([4.0, 1.0, 0.0, 1.0, 4.0])
    lo, hi, b_lo, b_hi = _interpolate_crossings(grid, loss, threshold=2.0, theta_hat=0.0)
    assert b_lo is True and b_hi is True
    assert lo == pytest.approx(-1.0 - 1.0 / 3.0)
    assert hi == pytest.approx(1.0 + 1.0 / 3.0)
    assert lo < 0.0 < hi


# --- M14: hessian_conditioning default dtype eps & profile_likelihood_ci outward sweep ---


def test_hessian_conditioning_float32_default_rank_tol_and_explicit_override():
    assert not jax.config.read("jax_enable_x64")
    # Diagonal entries 1.0 and 1e-7 (above 1e-10, below float32 default 2 * eps ~ 2.38e-7)
    def loss_f32(th):
        return 0.5 * (th[0] ** 2 + jnp.float32(1e-7) * th[1] ** 2)

    theta = np.zeros(2, dtype=np.float32)
    rep_default = hessian_conditioning(loss_f32, theta)
    want_tol = 2 * float(np.finfo(np.float32).eps)
    assert rep_default.rank_tol == pytest.approx(want_tol, rel=1e-6)
    assert rep_default.effective_rank == 1
    assert rep_default.is_positive_definite is False

    # Explicit rank_tol overrides default
    rep_explicit = hessian_conditioning(loss_f32, theta, rank_tol=1e-10)
    assert rep_explicit.rank_tol == pytest.approx(1e-10)
    assert rep_explicit.effective_rank == 2
    assert rep_explicit.is_positive_definite is True


def test_profile_likelihood_ci_sweeps_outward_from_theta_hat(monkeypatch):
    import jaxfne.analysis.cluster_profile_ci as mod

    seen_vals: list[float] = []
    seen_inits: list[float] = []
    orig_minimize = mod.minimize

    def spy_minimize(fun, x0, args=(), **kwargs):
        seen_vals.append(float(args[0]))
        seen_inits.append(float(np.asarray(x0)[0]))
        return orig_minimize(fun, x0, args=args, **kwargs)

    monkeypatch.setattr(mod, "minimize", spy_minimize)

    with jax.enable_x64():
        theta_hat = np.array([0.0, 2.0])

        def coupled_loss(th):
            return 0.5 * th[0] ** 2 + 0.5 * (th[1] - (2.0 + th[0])) ** 2

        grid = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
        prof = profile_likelihood_ci(coupled_loss, theta_hat, 0, grid, optimize_nuisance=True)

    assert prof.bounded_low and prof.bounded_high
    # Right branch visited ascending from theta_hat (0 -> 1 -> 2 -> 3),
    # left branch visited descending from theta_hat (-1 -> -2 -> -3)
    assert seen_vals == [0.0, 1.0, 2.0, 3.0, -1.0, -2.0, -3.0]
    # Both branches must start from th_hat[nuisance_idx] == 2.0
    assert seen_inits[0] == pytest.approx(2.0)
    assert seen_inits[4] == pytest.approx(2.0)


def test_profile_likelihood_ci_nonconverged_step_resets_and_fails_closed(monkeypatch):
    import jaxfne.analysis.cluster_profile_ci as mod

    seen_inits: list[float] = []
    seen_vals: list[float] = []
    orig_minimize = mod.minimize

    def spy_minimize(fun, x0, args=(), **kwargs):
        val = float(args[0])
        seen_vals.append(val)
        seen_inits.append(float(np.asarray(x0)[0]))
        res = orig_minimize(fun, x0, args=args, **kwargs)
        if val == 1.0:
            # Simulate a failed optimization returning a wildly shifted x
            res.success = False
            res.x = np.array([999.0])
            res.fun = 0.25
        return res

    monkeypatch.setattr(mod, "minimize", spy_minimize)

    with jax.enable_x64():
        theta_hat = np.array([0.0, 2.0])

        def loss(th):
            return 0.5 * th[0] ** 2 + 0.5 * (th[1] - (2.0 + 0.5 * th[0])) ** 2

        grid = np.array([-2.0, 0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="finite"):
            profile_likelihood_ci(loss, theta_hat, 0, grid, optimize_nuisance=True)

    # After failure at val == 1.0, next point (val == 2.0) must reset to th_hat[nuisance_idx] == 2.0
    idx_after = seen_vals.index(2.0)
    assert seen_inits[idx_after] == pytest.approx(2.0)


def test_profile_likelihood_ci_nonfinite_loss_fails_closed():
    with jax.enable_x64():
        theta_hat = np.array([1.0, 0.0])

        def log_loss(th):
            return 0.5 * (th[0] - 1.0) ** 2 + 0.5 * th[1] ** 2 + jnp.where(th[0] <= 0.0, jnp.inf, 0.0)

        grid = np.array([-1.0, 0.0, 1.0, 2.0, 4.0])
        with pytest.raises(ValueError, match="finite"):
            profile_likelihood_ci(log_loss, theta_hat, 0, grid, optimize_nuisance=True)


# --- M15: cluster_bootstrap_ci non-finite replicates and se_iid == 0 ---


def test_cluster_bootstrap_ci_rejects_nonfinite_cluster_replicate():
    data = np.arange(12, dtype=float)
    calls = 0

    def bad_fit(x):
        nonlocal calls
        calls += 1
        if calls == 4:
            return float("nan")
        return float(np.mean(x))

    with pytest.raises(ValueError, match="non-finite"):
        cluster_bootstrap_ci(bad_fit, data, block_size=3, n_boot=10, seed=0, compare_iid=False)


def test_cluster_bootstrap_ci_rejects_nonfinite_iid_replicate():
    data = np.arange(12, dtype=float)
    calls = 0

    def bad_fit(x):
        nonlocal calls
        calls += 1
        # Full data (1) + cluster boot (10) succeed; i.i.d. boot fails on call 13
        if calls == 13:
            return float("inf")
        return float(np.mean(x))

    with pytest.raises(ValueError, match="non-finite"):
        cluster_bootstrap_ci(bad_fit, data, block_size=3, n_boot=10, seed=0, compare_iid=True)


def test_cluster_bootstrap_ci_zero_se_iid_returns_none_vif():
    data = np.full(20, 3.0)
    rep = cluster_bootstrap_ci(
        lambda x: float(np.mean(x)),
        data,
        block_size=5,
        n_boot=20,
        seed=0,
        compare_iid=True,
    )
    assert rep.se_iid == 0.0
    assert rep.se_cluster == 0.0
    assert rep.variance_inflation_factor is None


# --- M16: fisher_design complex observable, mixed dtype eps, whitening overflow ---


def test_fisher_design_rejects_complex_observable():
    def obs_complex(th):
        return jnp.array([th[0] + 1j * th[1], th[0] - 1j * th[1]])

    with pytest.raises(ValueError, match="real"):
        whitened_jacobian(obs_complex, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="real"):
        fisher_report([obs_complex], np.array([1.0, 2.0]))


def test_fisher_report_mixed_dtypes_uses_coarsest_eps():
    with jax.enable_x64():
        x32 = jnp.linspace(0.5, 2.0, 5, dtype=jnp.float32)
        A32 = jnp.stack([x32, x32 * jnp.float32(1.0 + 4e-7)], axis=1)

        def obs_f32(th):
            return A32 @ th.astype(jnp.float32)

        def obs_f64(th):
            return jnp.array([th[0] + th[1]], dtype=jnp.float64) * 1e-12

        rep = fisher_report([obs_f32, obs_f64], np.zeros(2, dtype=np.float64))
        want_tol = max(rep.jacobian.shape) * float(np.finfo(np.float32).eps) * rep.singular_values[0]
        assert rep.rank_tol == pytest.approx(want_tol, rel=1e-6)
        assert rep.rank == 1


def test_fisher_design_rejects_whitening_overflow():
    def obs_huge(th):
        return jnp.array([1e200 * th[0], 1e200 * th[1]])

    with jax.enable_x64():
        with pytest.raises(ValueError, match="finite"):
            whitened_jacobian(obs_huge, np.array([1.0, 1.0]), noise_sigma=1e-200)
        with pytest.raises(ValueError, match="finite"):
            fisher_report([obs_huge], np.array([1.0, 1.0]), noise_sigma=1e-200)
