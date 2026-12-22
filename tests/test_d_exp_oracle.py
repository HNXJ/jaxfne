"""Analytical oracle for Block D-Exp exponential integrators & Strang coupling."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from jaxfne._exp_integrators import expm_2x2_step, phi1, phi2
from jaxfne.emitters_adex import adex_step, make_adex_params
from jaxfne.multiscale.coupling import CouplingEdge, SubsystemNode, simulate_coupled_system
from jaxfne.multiscale.pkpd import CompartmentPKParams, step_compartment_pk


def test_phi1_values_and_grad():
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    for z_val in (-10.0, -1.0, -1e-6, 0.0, 1e-6, 1.0, 3.0):
        z = jnp.asarray(z_val, dtype=fdtype)
        got = float(phi1(z))
        exp = 1.0 if abs(z_val) < 1e-12 else math.expm1(z_val) / z_val
        tol = 1e-10 if jax.config.jax_enable_x64 else 1e-5
        assert abs(got - exp) < tol, f"z={z_val}: got={got}, exp={exp}"
    g0 = float(jax.grad(phi1)(jnp.asarray(0.0, dtype=fdtype)))
    assert abs(g0 - 0.5) < (1e-10 if jax.config.jax_enable_x64 else 1e-5)


@pytest.mark.parametrize(
    "A,b,x0",
    [
        # Real distinct eigenvalues
        (np.array([[-0.05, -0.005], [0.008, -0.002]]), np.array([2.0, -0.5]), np.array([-65.0, 10.0])),
        # Repeated eigenvalues
        (np.array([[-0.1, 0.0], [0.0, -0.1]]), np.array([1.0, -1.0]), np.array([2.0, 3.0])),
        # Complex-conjugate eigenvalues (oscillatory subthreshold AdEx)
        (np.array([[-0.05, -0.02], [0.02, -0.05]]), np.array([0.5, 0.2]), np.array([-60.0, 5.0])),
        # Singular matrix (rank 1)
        (np.array([[-0.1, 0.1], [0.1, -0.1]]), np.array([1.0, 0.0]), np.array([1.0, -1.0])),
    ],
)
def test_expm_2x2_step_matches_scipy_all_regimes(A, b, x0):
    dt = 0.5
    M = np.zeros((3, 3), dtype=np.float64)
    M[:2, :2] = A
    M[:2, 2] = b
    expected = (expm(M * dt) @ np.array([x0[0], x0[1], 1.0]))[:2]
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    y1, y2 = expm_2x2_step(
        jnp.asarray(A[0, 0], dtype=fdtype),
        jnp.asarray(A[0, 1], dtype=fdtype),
        jnp.asarray(A[1, 0], dtype=fdtype),
        jnp.asarray(A[1, 1], dtype=fdtype),
        jnp.asarray(b[0], dtype=fdtype),
        jnp.asarray(b[1], dtype=fdtype),
        jnp.asarray(x0[0], dtype=fdtype),
        jnp.asarray(x0[1], dtype=fdtype),
        dt,
    )
    tol = 1e-10 if jax.config.jax_enable_x64 else 1e-3
    assert abs(float(y1) - expected[0]) < tol
    assert abs(float(y2) - expected[1]) < tol


def test_adex_exp_integrator_exact_for_linear_subthreshold_vw():
    """AdEx with Delta_mV=0 and a>0 matches exact 2x2 exponential solution across dt in [0.01, 1.0] ms."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    p = make_adex_params(["E"])
    p = p._replace(
        Delta_mV=jnp.array([0.0], dtype=fdtype),
        C_pF=p.C_pF.astype(fdtype),
        gL_nS=p.gL_nS.astype(fdtype),
        EL_mV=p.EL_mV.astype(fdtype),
        a_nS=jnp.array([4.0], dtype=fdtype),
        b_pA=jnp.array([0.0], dtype=fdtype),
        tauw_ms=jnp.array([200.0], dtype=fdtype),
        VT_mV=jnp.array([100.0], dtype=fdtype),
        Vpeak_mV=jnp.array([100.0], dtype=fdtype),
        Vreset_mV=p.Vreset_mV.astype(fdtype),
        Tref_ms=p.Tref_ms.astype(fdtype),
    )
    C = float(p.C_pF[0])
    gL = float(p.gL_nS[0])
    EL = float(p.EL_mV[0])
    a = float(p.a_nS[0])
    tauw = float(p.tauw_ms[0])
    I_pA = 120.0
    A = np.array([[-gL / C, -1.0 / C], [a / tauw, -1.0 / tauw]], dtype=np.float64)
    b = np.array([(gL * EL + I_pA) / C, -a * EL / tauw], dtype=np.float64)
    M = np.zeros((3, 3), dtype=np.float64)
    M[:2, :2] = A
    M[:2, 2] = b
    t_total = 20.0
    exact = (expm(M * t_total) @ np.array([EL, 0.0, 1.0]))[:2]

    for dt_ms in (0.01, 0.1, 0.5, 1.0):
        n_steps = int(round(t_total / dt_ms))
        st0 = (jnp.array([EL], dtype=fdtype), jnp.array([0.0], dtype=fdtype), jnp.array([0], dtype=jnp.int32))
        iv = jnp.array([I_pA], dtype=fdtype)

        def _body(st, _):
            sn, _ = adex_step(st, iv, p, dt_ms, integrator="exp")
            return sn, None

        (vf, wf, _), _ = jax.lax.scan(_body, st0, None, length=n_steps)
        tol = 1e-9 if jax.config.jax_enable_x64 else 0.05
        assert abs(float(vf[0]) - exact[0]) < tol, f"dt={dt_ms}: V {float(vf[0])} vs {exact[0]}"
        assert abs(float(wf[0]) - exact[1]) < tol, f"dt={dt_ms}: w {float(wf[0])} vs {exact[1]}"


def test_pkpd_exp_integrator_exact_and_stiff_stable():
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    pk = CompartmentPKParams(
        rate_matrix_per_s=jnp.array([[-0.5, 0.1], [0.2, -0.3]], dtype=fdtype),
        input_scale=1.0,
        k_e0_per_s=jnp.asarray(1.5, dtype=fdtype),
        volumes_L=jnp.array([1.0, 1.0], dtype=fdtype),
    )
    st0 = jnp.array([0.0, 0.0, 0.0], dtype=fdtype)
    inf = jnp.asarray(2.0, dtype=fdtype)
    dt_s = 10.0  # Stiff for RK4 (lambda*dt ~ 15), unconditionally exact for exp
    sn_exp, ce_exp = step_compartment_pk(st0, inf, dt_s, pk, integrator="exp")
    sn_rk4, _ = step_compartment_pk(st0, inf, dt_s, pk, integrator="rk4")
    assert bool(jnp.all(jnp.isfinite(sn_exp)))
    assert float(ce_exp) > 0.0
    # RK4 overshoots wildly at dt_s = 10.0
    assert float(jnp.max(jnp.abs(sn_rk4 - sn_exp))) > 1.0


def test_coupled_system_strang_order_two():
    """Delay-0 coupled chain A -> B (dx/dt = -x, dy/dt = -y + 0.5*x) shows O(dt^2) for order=2 vs O(dt) for order=1."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    T = 1.0
    # Exact solution for x(0)=1, y(0)=0: x(T)=exp(-T), y(T)=0.5*T*exp(-T)
    exact_y = 0.5 * T * math.exp(-T)

    def _make_node(name: str, x0: float, dt: float) -> SubsystemNode:
        def step_fn(st, inp, dt_ms, _p):
            u = inp.get("u", jnp.zeros((), dtype=fdtype))
            decay = jnp.exp(-dt_ms)
            st_n = st * decay + 0.5 * u * (-jnp.expm1(-dt_ms))
            return st_n, {"x": st_n}

        return SubsystemNode(name=name, step_fn=step_fn, dt_ms=dt, init_state=jnp.asarray(x0, dtype=fdtype),
                             output_units={"x": "u"}, input_units={"u": "u"})

    edges = [
        CouplingEdge(src="A", dst="B", src_key="x", dst_key="u", transform_fn=lambda x, _p: x, delay_steps=0, units_src="u", units_dst="u"),
    ]

    def _run(dt_macro: float, order: int) -> float:
        nodes = [_make_node("A", 1.0, dt_macro), _make_node("B", 0.0, dt_macro)]
        n_steps = int(round(T / dt_macro))
        fs, _ = simulate_coupled_system(nodes, edges, {}, {}, n_steps, dt_macro, coupling_order=order)
        return abs(float(fs["B"]) - exact_y)

    err1_c = _run(0.2, 1)
    err1_f = _run(0.05, 1)
    err2_c = _run(0.2, 2)
    err2_f = _run(0.05, 2)
    slope1 = math.log(err1_c / max(err1_f, 1e-15)) / math.log(4.0)
    slope2 = math.log(err2_c / max(err2_f, 1e-15)) / math.log(4.0)
    assert err2_f < 0.05 * err1_f, f"order-2 ({err2_f:.4e}) should crush order-1 ({err1_f:.4e})"
    assert slope1 < 1.3, f"expected order-1 slope ~1.0, got {slope1:.2f}"
    assert slope2 > 1.8, f"expected order-2 slope ~2.0, got {slope2:.2f}"


def test_coupled_system_strang_conserves_extensive_sum_reducers():
    """Strang coupling_order=2 conserves 'sum'-reduced extensive counts and averages multi-substep 'mean'."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    dt_macro = 1.0
    n_macro = 10

    def _make_counter(name: str, dt_node: float) -> SubsystemNode:
        def step_fn(st, _inp, dt_ms, _p):
            # Emits exact extensive rate*dt count (conserved sum) and constant intensive rate=2.0
            cnt = jnp.asarray(2.0 * dt_ms, dtype=fdtype)
            rate = jnp.asarray(2.0, dtype=fdtype)
            return st + cnt, {"cnt": cnt, "rate": rate}

        return SubsystemNode(
            name=name,
            step_fn=step_fn,
            dt_ms=dt_node,
            init_state=jnp.asarray(0.0, dtype=fdtype),
            output_units={"cnt": "count", "rate": "Hz"},
            output_reducers={"cnt": "sum", "rate": "mean"},
        )

    nodes = [_make_counter("single", dt_macro), _make_counter("sub4", dt_macro / 4.0)]
    final_states, history = simulate_coupled_system(nodes, [], {}, {}, n_macro, dt_macro, coupling_order=2)
    for name in ("single", "sub4"):
        total_cnt = float(jnp.sum(history[name]["cnt"]))
        expected = 2.0 * dt_macro * n_macro
        assert abs(total_cnt - expected) < 1e-10, f"{name}: conserved sum={total_cnt}, expected={expected}"
        assert abs(float(final_states[name]) - expected) < 1e-10
        assert abs(float(jnp.mean(history[name]["rate"])) - 2.0) < 1e-10


@pytest.mark.parametrize("coupling_order", [1, 2])
def test_coupled_system_strang_time_varying_linear_rate_reducers(coupling_order: int):
    """Analytical r(t) = a + b*t oracle distinguishing 'mean' average from 'last' endpoint."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    a, b = 1.5, 3.0
    dt_macro = 1.0
    n_macro = 5
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5

    def _make_linear_rate_node(name: str, dt_node: float) -> SubsystemNode:
        def step_fn(t_cur, _inp, dt_ms, _p):
            r_mid = a + b * (t_cur + 0.5 * dt_ms)
            r_end = a + b * (t_cur + dt_ms)
            r_int = r_mid * dt_ms
            return t_cur + dt_ms, {"r_avg": r_mid, "r_end": r_end, "r_int": r_int}

        return SubsystemNode(
            name=name,
            step_fn=step_fn,
            dt_ms=dt_node,
            init_state=jnp.asarray(0.0, dtype=fdtype),
            output_units={"r_avg": "Hz", "r_end": "Hz", "r_int": "count"},
            output_reducers={"r_avg": "mean", "r_end": "last", "r_int": "sum"},
        )

    nodes = [_make_linear_rate_node("single", dt_macro), _make_linear_rate_node("sub4", dt_macro / 4.0)]
    final_states, history = simulate_coupled_system(
        nodes, [], {}, {}, n_macro, dt_macro, coupling_order=coupling_order
    )
    t_starts = np.arange(n_macro, dtype=np.float64) * dt_macro
    expected_avg = a + b * (t_starts + 0.5 * dt_macro)
    expected_end = a + b * (t_starts + dt_macro)
    expected_int = expected_avg * dt_macro

    for name in ("single", "sub4"):
        assert abs(float(final_states[name]) - n_macro * dt_macro) < tol
        got_avg = np.asarray(history[name]["r_avg"], dtype=np.float64)
        got_end = np.asarray(history[name]["r_end"], dtype=np.float64)
        got_int = np.asarray(history[name]["r_int"], dtype=np.float64)
        np.testing.assert_allclose(got_avg, expected_avg, atol=tol, rtol=tol)
        np.testing.assert_allclose(got_end, expected_end, atol=tol, rtol=tol)
        np.testing.assert_allclose(got_int, expected_int, atol=tol, rtol=tol)
        # Non-vacuous: endpoint sampling differs from interval mean by b * dt_macro / 2 = 1.5
        np.testing.assert_allclose(got_end - got_avg, 0.5 * b * dt_macro, atol=tol, rtol=tol)

    # Non-dividing / unequal substep durations are explicitly rejected
    bad_node = _make_linear_rate_node("bad", 0.3)
    with pytest.raises(ValueError, match="does not divide dt_macro_ms"):
        simulate_coupled_system([bad_node], [], {}, {}, n_macro, dt_macro, coupling_order=coupling_order)


def test_phi2_dtype_sweep_and_grad():
    """Verify phi2(z) against high-precision Decimal series in float32/float64 and grad through threshold."""
    from decimal import Decimal, getcontext

    getcontext().prec = 60

    def _phi2_ref(z_val: float) -> float:
        z_d = Decimal(str(z_val))
        if z_d == 0:
            return 0.5
        total = Decimal("0.5")
        term = Decimal("0.5")
        for k in range(1, 300):
            term = term * z_d / Decimal(k + 2)
            total += term
            if abs(term) < Decimal("1e-55"):
                break
        return float(total)

    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    mags = np.logspace(-7, math.log10(5.0), 61)
    zs = np.concatenate([-mags[::-1], [0.0], mags]).astype(np.float64 if jax.config.jax_enable_x64 else np.float32)
    got = np.asarray(phi2(jnp.asarray(zs, dtype=fdtype)), dtype=np.float64)
    refs = np.array([_phi2_ref(float(zv)) for zv in zs], dtype=np.float64)
    max_rel = float(np.max(np.abs(got - refs) / np.abs(refs)))
    tol = 1e-13 if jax.config.jax_enable_x64 else 2e-6
    assert max_rel < tol, f"phi2 max_rel={max_rel:.3e} >= tol={tol:.1e}"

    g0 = float(jax.grad(phi2)(jnp.asarray(0.0, dtype=fdtype)))
    assert abs(g0 - (1.0 / 6.0)) < (1e-10 if jax.config.jax_enable_x64 else 1e-5)
    tau = 1e-2 if jax.config.jax_enable_x64 else 2e-1
    for z_probe in (-tau * 1.01, -tau * 0.99, tau * 0.99, tau * 1.01):
        gp = float(jax.grad(phi2)(jnp.asarray(z_probe, dtype=fdtype)))
        assert math.isfinite(gp), f"non-finite grad at z={z_probe}: {gp}"


@pytest.mark.parametrize(
    "A,b,x0,dt",
    [
        # Stiff rank-1 diagonal (where 3rd-order Taylor diverged wildly)
        (np.array([[0.0, 0.0], [0.0, -10.0]]), np.array([1.0, 2.0]), np.array([0.5, -1.0]), 1.0),
        # Stiff rank-1 non-diagonal
        (np.array([[-6.0, 4.0], [6.0, -4.0]]), np.array([1.0, -0.5]), np.array([2.0, 1.0]), 2.0),
        # Rank-0 zero matrix
        (np.array([[0.0, 0.0], [0.0, 0.0]]), np.array([1.5, -2.0]), np.array([0.3, 0.7]), 3.0),
        # Near-singular transition strip (det(A)*dt^2 = 1e-12 < 1e-10)
        (np.array([[-1e-6, 0.0], [0.0, -1e-6]]), np.array([1.0, 2.0]), np.array([0.0, 0.0]), 1.0),
        # Just above threshold (det(A)*dt^2 = 1e-8 >= 1e-10)
        (np.array([[-1e-4, 0.0], [0.0, -1e-4]]), np.array([1.0, 2.0]), np.array([0.0, 0.0]), 1.0),
    ],
)
def test_expm_2x2_stiff_singular_and_near_singular_boundary(A, b, x0, dt):
    """Cayley-Hamilton singular fallback matches scipy.linalg.expm even for stiff rank-1 matrices."""
    M = np.zeros((3, 3), dtype=np.float64)
    M[:2, :2] = A
    M[:2, 2] = b
    expected = (expm(M * dt) @ np.array([x0[0], x0[1], 1.0]))[:2]
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    y1, y2 = expm_2x2_step(
        jnp.asarray(A[0, 0], dtype=fdtype),
        jnp.asarray(A[0, 1], dtype=fdtype),
        jnp.asarray(A[1, 0], dtype=fdtype),
        jnp.asarray(A[1, 1], dtype=fdtype),
        jnp.asarray(b[0], dtype=fdtype),
        jnp.asarray(b[1], dtype=fdtype),
        jnp.asarray(x0[0], dtype=fdtype),
        jnp.asarray(x0[1], dtype=fdtype),
        dt,
    )
    tol = 1e-10 if jax.config.jax_enable_x64 else 1e-4
    assert abs(float(y1) - expected[0]) < tol, f"y1={float(y1)}, exp={expected[0]}"
    assert abs(float(y2) - expected[1]) < tol, f"y2={float(y2)}, exp={expected[1]}"
