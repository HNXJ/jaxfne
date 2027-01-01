"""Regression tests for guards in homeostatic_ei, solvers, rate, and adex_destexhe."""

from __future__ import annotations

import inspect
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_homeostatic_ei import (
    _homeostasis_cubic_penalty_coupled,
    _soft_bound,
    make_minimal_ei_params,
    simulate_homeostatic_ei,
)
from jaxfne.emitters_rate import (
    check_relu_fixed_point_and_stability,
    make_rate_params,
    simulate_rate_edge,
)
from jaxfne.solvers import (
    DiffraxSolver,
    EulerSolver,
    SolverConfig,
    _checked_steps,
    euler_scan,
    solve_ode,
)


def _decay(y, t):
    return -y


# ---------------------------------------------------------------------------
# H1: freeze_G / freeze_H bypass rule call and bounding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bound_mode", ["minimal", "stable"])
def test_freeze_g_and_h_bypass_rules_and_bounds(bound_mode):
    base = make_minimal_ei_params(2, G_max=5.0, H_min=0.1, H_max=10.0)
    # Place G0 and H0 strictly off the midpoint (and even outside bounds).
    G_frozen = jnp.array([[7.5, -6.5], [0.2, 8.1]])
    H_frozen = jnp.array([12.5, -0.5])
    params = replace(base, G0=G_frozen, H0=H_frozen)

    def boom_cond(x, H, G, is_e):
        raise AssertionError("cond_fn must not be called when freeze_G=True")

    def boom_homeo(x, H, is_e):
        raise AssertionError("homeo_fn must not be called when freeze_H=True")

    _, _, _, G_hist, H_hist, diag = simulate_homeostatic_ei(
        params,
        n_steps=5,
        dt_ms=0.5,
        key=jax.random.PRNGKey(0),
        conductance_rule=boom_cond,
        homeostasis_rule=boom_homeo,
        freeze_G=True,
        freeze_H=True,
        bound_mode=bound_mode,
    )
    assert not bool(diag["error"])
    for t in range(5):
        np.testing.assert_array_equal(np.asarray(G_hist[t]), np.asarray(G_frozen))
        np.testing.assert_array_equal(np.asarray(H_hist[t]), np.asarray(H_frozen))


# ---------------------------------------------------------------------------
# H2: simulate_homeostatic_ei return annotation is a 6-tuple
# ---------------------------------------------------------------------------


def test_simulate_homeostatic_ei_return_annotation_is_6_tuple():
    ann = inspect.signature(simulate_homeostatic_ei).return_annotation
    if isinstance(ann, str):
        assert ann.count("jax.Array") == 5 and "dict[str, Any]" in ann, ann
    else:
        assert len(ann.__args__) == 6, ann


# ---------------------------------------------------------------------------
# M1: emitters_homeostatic_ei validation & empty-population cross guard
# ---------------------------------------------------------------------------


def test_soft_bound_refuses_invalid_or_overflowing_bounds():
    v = jnp.array(0.0)
    with pytest.raises(ValueError, match="lo < hi"):
        _soft_bound(v, jnp.array(1.0), jnp.array(1.0))
    with pytest.raises(ValueError, match="lo < hi"):
        _soft_bound(v, jnp.array(2.0), jnp.array(1.0))
    with pytest.raises(ValueError, match="finite"):
        _soft_bound(v, jnp.array(-1e38, dtype=jnp.float32), jnp.array(3e38, dtype=jnp.float32))
    with pytest.raises(ValueError, match="finite"):
        _soft_bound(v, jnp.array(float("nan")), jnp.array(1.0))


def test_cubic_penalty_coupled_zero_cross_when_population_empty():
    x = jnp.array([2.5, 3.0])
    H = jnp.array([1.0, 1.0])
    # All-E: no I population exists, so cross term must be zero.
    dH_all_e = _homeostasis_cubic_penalty_coupled(x, H, jnp.array([True, True]))
    expected_e = -(x - 1.0) * H
    np.testing.assert_allclose(np.asarray(dH_all_e), np.asarray(expected_e), atol=1e-6)
    # All-I: no E population exists, so cross term must be zero.
    dH_all_i = _homeostasis_cubic_penalty_coupled(x, H, jnp.array([False, False]))
    np.testing.assert_allclose(np.asarray(dH_all_i), np.asarray(expected_e), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt_ms": 0.0},
        {"dt_ms": -0.5},
        {"dt_ms": float("nan")},
        {"dt_ms": float("inf")},
        {"dt_ms": True},
        {"n_steps": 0},
        {"n_steps": -2},
        {"n_steps": True},
    ],
)
def test_simulate_homeostatic_ei_refuses_bad_step_args(kwargs):
    params = make_minimal_ei_params(2)
    call_kwargs = dict(n_steps=4, dt_ms=0.5, key=jax.random.PRNGKey(0))
    call_kwargs.update(kwargs)
    with pytest.raises(ValueError):
        simulate_homeostatic_ei(params, **call_kwargs)


def test_simulate_homeostatic_ei_refuses_bad_params_and_schedule():
    base = make_minimal_ei_params(2)
    key = jax.random.PRNGKey(0)

    bad_params = [
        replace(base, tau_x_ms=jnp.array(0.0)),
        replace(base, tau_G_ms=jnp.array(-1.0)),
        replace(base, tau_H_ms=jnp.array(float("nan"))),
        replace(base, G_min=jnp.array(5.0), G_max=jnp.array(5.0)),
        replace(base, H_min=jnp.array(10.0), H_max=jnp.array(5.0)),
        replace(base, x_min=jnp.array(2.0), x_max=jnp.array(2.0)),
        replace(base, labels=("E",)),
    ]
    for p in bad_params:
        with pytest.raises(ValueError):
            simulate_homeostatic_ei(p, n_steps=4, dt_ms=0.5, key=key)

    with pytest.raises(ValueError):
        simulate_homeostatic_ei(
            replace(base, H_min=jnp.array(-0.5)),
            n_steps=4,
            dt_ms=0.5,
            key=key,
            activation_rule="cubic",
            homeostasis_rule="cubic_penalty",
        )

    with pytest.raises(ValueError):
        simulate_homeostatic_ei(
            base,
            n_steps=4,
            dt_ms=0.5,
            key=key,
            drive_schedule=jnp.zeros((3, 2)),
        )


# ---------------------------------------------------------------------------
# H3 & M7: solvers.py grid validation, euler_scan, and solver_type refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "t_start,t_end,dt",
    [
        (0.0, 1.0, 0.0),
        (0.0, 1.0, -0.1),
        (0.0, 1.0, float("nan")),
        (0.0, 1.0, float("inf")),
        (float("nan"), 1.0, 0.1),
        (0.0, float("inf"), 0.1),
        (2.0, 1.0, 0.1),
    ],
)
def test_checked_steps_and_solvers_refuse_invalid_time_grid(t_start, t_end, dt):
    with pytest.raises(ValueError):
        _checked_steps(t_start, t_end, dt)
    with pytest.raises(ValueError):
        EulerSolver(dt=dt).solve(_decay, jnp.ones(2), t_start, t_end)
    with pytest.raises(ValueError):
        DiffraxSolver(dt=dt).solve(_decay, jnp.ones(2), t_start, t_end)


@pytest.mark.parametrize("bad_n", [-1, True, np.bool_(True), 1.5])
def test_euler_scan_refuses_bad_n_steps(bad_n):
    with pytest.raises(ValueError):
        euler_scan(jnp.ones(2), 0.0, 0.1, bad_n, _decay)


def test_solve_ode_euler_refuses_solver_type():
    cfg = SolverConfig(method="euler", dt=0.1, solver_type="dopri5")
    with pytest.raises(ValueError, match="solver_type"):
        solve_ode(cfg, _decay, jnp.ones(2), 0.0, 1.0)


# ---------------------------------------------------------------------------
# M2 & M3: emitters_rate validation and NaN rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_steps,dt_ms",
    [
        (True, 0.5),
        (np.bool_(True), 0.5),
        (4, True),
        (4, np.bool_(True)),
        (4, "0.5"),
    ],
)
def test_simulate_rate_edge_refuses_bool_and_str_step_args(n_steps, dt_ms):
    params = make_rate_params(["E"])
    empty_i = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError):
        simulate_rate_edge(
            params,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=empty_i,
            edge_post=empty_i,
            edge_weight=np.zeros(0),
            edge_delay_steps=empty_i,
            drive=np.zeros(1),
        )


@pytest.mark.parametrize(
    "field,val",
    [
        ("tau_ms", np.array([float("nan")])),
        ("gain", np.array([float("inf")])),
        ("sigma", np.array([float("nan")])),
        ("sigma", np.array([-0.1])),
        ("r0", np.array([-0.1])),
    ],
)
def test_simulate_rate_edge_refuses_nonfinite_and_negative_params(field, val):
    params = replace(make_rate_params(["E"]), **{field: val})
    empty_i = np.zeros(0, dtype=np.int64)
    with pytest.raises(ValueError):
        simulate_rate_edge(
            params,
            n_steps=4,
            dt_ms=0.5,
            edge_pre=empty_i,
            edge_post=empty_i,
            edge_weight=np.zeros(0),
            edge_delay_steps=empty_i,
            drive=np.zeros(1),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau_ms": float("nan")},
        {"dt_ms": float("inf")},
        {"tol": float("nan")},
        {"W": np.array([[float("nan")]])},
        {"u": np.array([float("inf")])},
        {"r_sim": np.array([float("nan")])},
    ],
)
def test_check_relu_fixed_point_refuses_nonfinite_inputs(kwargs):
    base = dict(
        W=np.array([[0.2]], dtype=np.float64),
        u=np.array([1.0], dtype=np.float64),
        r_sim=np.array([1.25], dtype=np.float64),
        tau_ms=20.0,
        dt_ms=0.5,
        tol=1e-4,
    )
    base.update(kwargs)
    with pytest.raises(ValueError):
        check_relu_fixed_point_and_stability(**base)


# ---------------------------------------------------------------------------
# M8: subset_drive_kwargs refuses empty targets
# ---------------------------------------------------------------------------


def test_subset_drive_kwargs_refuses_empty_targets(monkeypatch):
    from types import SimpleNamespace

    import jaxfne._construct_adex as construct_adex
    from jaxfne.adex_destexhe import subset_drive_kwargs

    monkeypatch.setattr(
        construct_adex,
        "adex_external_drive_kwargs",
        lambda model, sim: {"ext_targets": np.zeros(0, dtype=np.int64)},
    )
    sim = SimpleNamespace(poisson_drive={"seed": 0})
    with pytest.raises(ValueError, match="ext_targets|target"):
        subset_drive_kwargs(object(), sim, 0.5)
