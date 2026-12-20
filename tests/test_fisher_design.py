"""Differentiable Fisher/Jacobian design helper (`jaxfne.analysis.fisher_design`).

Closed forms: a linear observable has J = A / sigma; the product observable y = exp(eta0 + eta1) x is
scale-degenerate (rank 1, null direction (1, -1)/sqrt(2)); a second protocol that sees eta1 alone
resolves it. Controls: sigma scaling, finite differences on a nonlinear map, planted refusals.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.analysis.fisher_design import (
    FisherReport,
    fisher_report,
    protocol_gain,
    whitened_jacobian,
)

X = np.linspace(0.5, 2.0, 7)


def _product(eta):
    return jnp.exp(eta[0] + eta[1]) * jnp.asarray(X, dtype=eta.dtype)


def _second_only(eta):
    return jnp.exp(eta[1]) * jnp.asarray(X[:4], dtype=eta.dtype)


def test_linear_observable_matches_closed_form():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 3))
    sigma = 0.25
    with jax.enable_x64():
        rep = fisher_report([lambda th: jnp.asarray(A) @ th], np.zeros(3), noise_sigma=sigma)
    np.testing.assert_allclose(rep.jacobian, A / sigma, rtol=1e-12)
    np.testing.assert_allclose(rep.fisher, A.T @ A / sigma**2, rtol=1e-12)
    np.testing.assert_allclose(rep.singular_values, np.linalg.svd(A / sigma, compute_uv=False), rtol=1e-12)
    assert rep.rank == 3 and rep.null_space.shape == (3, 0)
    assert rep.condition == pytest.approx(rep.singular_values[0] / rep.singular_values[-1])


def test_scale_degeneracy_is_rank_deficient_with_the_exact_null_direction():
    with jax.enable_x64():
        rep = fisher_report([_product], np.array([0.3, -0.2]))
    assert rep.rank == 1 and rep.null_space.shape == (2, 1)
    assert abs(float(rep.null_space[:, 0] @ np.array([1.0, -1.0]) / np.sqrt(2.0))) > 1 - 1e-12
    assert np.isinf(rep.condition)


def test_second_protocol_resolves_the_degeneracy_and_reports_the_gain():
    theta = np.array([0.3, -0.2])
    with jax.enable_x64():
        single = fisher_report([_product], theta)
        multi = fisher_report([_product, _second_only], theta)
    assert multi.rank == 2 and multi.null_space.shape == (2, 0)
    assert np.isfinite(multi.condition) and multi.condition < 50.0
    g = protocol_gain(single, multi)
    assert g["rank_single"] == 1 and g["rank_multi"] == 2
    assert g["sv_min_gain"] > 1e12 and g["cond_single"] == np.inf


def test_noise_scaling_and_heteroscedastic_rows():
    A = np.arange(1.0, 7.0).reshape(3, 2)
    f = lambda th: jnp.asarray(A) @ th  # noqa: E731
    with jax.enable_x64():
        r1 = fisher_report([f], np.ones(2), noise_sigma=1.0)
        r2 = fisher_report([f], np.ones(2), noise_sigma=2.0)
        rv = fisher_report([f], np.ones(2), noise_sigma=np.array([1.0, 2.0, 4.0]))
    np.testing.assert_allclose(r2.singular_values, r1.singular_values / 2.0, rtol=1e-12)
    np.testing.assert_allclose(rv.jacobian, A / np.array([[1.0], [2.0], [4.0]]), rtol=1e-12)


def test_jacobian_matches_central_finite_differences_on_a_nonlinear_map():
    f = lambda th: jnp.stack([jnp.sin(th[0]) * th[1], jnp.exp(-th[0] * th[1]), th[0] ** 2])  # noqa: E731
    theta = np.array([0.7, 1.3])
    h = 1e-6
    with jax.enable_x64():
        J = whitened_jacobian(f, theta)
        fd = np.stack(
            [(np.asarray(f(jnp.asarray(theta + h * e))) - np.asarray(f(jnp.asarray(theta - h * e)))) / (2 * h)
             for e in np.eye(2)],
            axis=1,
        )
    np.testing.assert_allclose(J, fd, rtol=1e-7, atol=1e-9)


def test_report_is_a_frozen_numpy_dataclass():
    with jax.enable_x64():
        rep = fisher_report([_product], np.array([0.1, 0.2]))
    assert isinstance(rep, FisherReport)
    assert isinstance(rep.fisher, np.ndarray) and isinstance(rep.singular_values, np.ndarray)
    with pytest.raises(Exception):
        rep.rank = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"observables": []}, "observables"),
        ({"observables": [_product], "theta": np.zeros((2, 2))}, "theta"),
        ({"observables": [_product], "theta": np.array([0.0, np.nan])}, "theta"),
        ({"observables": [_product], "noise_sigma": 0.0}, "noise_sigma"),
        ({"observables": [_product], "noise_sigma": -1.0}, "noise_sigma"),
        ({"observables": [_product], "noise_sigma": np.ones(3)}, "noise_sigma"),
        ({"observables": [lambda th: jnp.log(th[0] * 0.0)], "theta": np.array([1.0, 1.0])}, "finite"),
        ({"observables": [_product], "rank_tol": -1.0}, "rank_tol"),
    ],
)
def test_bad_inputs_are_refused_by_name(kwargs, match):
    kw = {"theta": np.array([0.3, -0.2]), **kwargs}
    with pytest.raises(ValueError, match=match):
        fisher_report(kw.pop("observables"), kw.pop("theta"), **kw)
