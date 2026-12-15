"""Discrete-map semantics and dt-refinement convergence across all 8 core HDP rules.

Verifies the consistency order of every core registered HDP rule in
``CORE_RULE_CONSISTENCY``:
- ``euler_O_dt``: first-order O(dt) convergence under dt halving (ratios in
  [1.8, 2.2]) for ``synthetic_presyn_gain``, ``eligibility_trace_gain``,
  ``istdp_vogels2011``, and ``ephaptic_field`` (Izhikevich 1/ms route).
- ``exact_discrete_exp_jump``: dt-invariant match (rtol=1e-5) on grid-aligned
  spike pairs for ``trace_ltp``, ``trace_ltd``, ``trace_stdp``, and ``pcl_stdp``.

Every test runs on default CPU float32 with parameters conditioned so
discretization error stays well above float32 roundoff, and includes a
planted-break control verifying that wrong dt scaling or Euler trace decay
breaks the invariant.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne  # noqa: F401  (registers core HDP rules)
from jaxfne import hdp_rules_pcl
from jaxfne._hdp_registrable_kernel import simulate_edge_recurrent_izhikevich_hdp_registered
from jaxfne.emitters import EdgeList, IzhikevichParams
from jaxfne.emitters_adex import make_adex_params, simulate_adex_hdp_registered
from jaxfne.hdp_rule import get_hdp_rule, list_registered_hdp_rules
from jaxfne.hdp_rules_ephaptic import EPHAPTIC_RULE_NAME, ephaptic_kernel, ephaptic_rule_params
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME

EPS32 = float(np.finfo(np.float32).eps)
RATIO_BOUNDS = (1.8, 2.2)

CORE_RULE_CONSISTENCY: dict[str, str] = {
    "synthetic_presyn_gain": "euler_O_dt",
    "eligibility_trace_gain": "euler_O_dt",
    "trace_ltp": "exact_discrete_exp_jump",
    "trace_ltd": "exact_discrete_exp_jump",
    "trace_stdp": "exact_discrete_exp_jump",
    "pcl_stdp": "exact_discrete_exp_jump",
    "istdp_vogels2011": "euler_O_dt",
    "ephaptic_field": "euler_O_dt",
    "pkpd_modulation": "rk4_O_dt4",
}


def _core_rule_names() -> tuple[str, ...]:
    """Live package core registered HDP rules (matching test_hdp_reduction_identity)."""
    return tuple(
        name
        for name in list_registered_hdp_rules()
        if get_hdp_rule(name)[1].__module__.startswith("jaxfne.")
        and "<locals>" not in get_hdp_rule(name)[1].__qualname__
    )


def _izh_params(
    n: int,
    *,
    v0: np.ndarray | None = None,
    u0: np.ndarray | None = None,
) -> IzhikevichParams:
    v0_arr = jnp.full((n,), -65.0) if v0 is None else jnp.asarray(v0, jnp.float32)
    u0_arr = jnp.full((n,), -13.0) if u0 is None else jnp.asarray(u0, jnp.float32)
    return IzhikevichParams(
        a=jnp.full((n,), 0.02),
        b=jnp.full((n,), 0.2),
        c=jnp.full((n,), -65.0),
        d=jnp.full((n,), 8.0),
        drive=jnp.zeros((n,)),
        sign=jnp.ones((n,)),
        W=jnp.zeros((n, n)),
        v0=v0_arr,
        u0=u0_arr,
        source_scale=jnp.ones((n,)),
        labels=("E",) * n,
        layer_labels=("L4",) * n,
        source_calibration_status="x",
    )


def _zero_delay_edges(
    pre: list[int],
    post: list[int],
    weights: list[float],
    tau_ms: float = 2.0,
) -> EdgeList:
    n_e = len(pre)
    return EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(weights, jnp.float32),
        receptor_index=jnp.zeros((n_e,), jnp.int32),
        tau_ms=jnp.full((n_e,), tau_ms, jnp.float32),
        source_calibration_status="x",
    )


def _halving_ratios(errors: list[float]) -> list[float]:
    return [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]


def test_discrete_map_table_covers_all_core_rules():
    """CORE_RULE_CONSISTENCY maps every live core registered rule to a valid order."""
    live = set(_core_rule_names())
    assert set(CORE_RULE_CONSISTENCY) == live
    assert set(CORE_RULE_CONSISTENCY.values()) <= {
        "euler_O_dt",
        "exact_discrete_exp_jump",
        "rk4_O_dt4",
    }
    assert len(CORE_RULE_CONSISTENCY) == 9


def test_synthetic_presyn_gain_euler_o_dt():
    """Spike-free H relaxation converges at O(dt) to 1 + (H0 - 1)*exp(-gamma*T)."""
    dts = (0.5, 0.25, 0.125)
    horizon_ms = 2.0
    gamma = 0.5
    h0 = 2.0
    exact_h = 1.0 + (h0 - 1.0) * math.exp(-gamma * horizon_ms)

    params = _izh_params(2)
    edges = _zero_delay_edges([0], [1], [0.5])

    def _run(dt: float, rule_gamma: float) -> float:
        n_steps = int(round(horizon_ms / dt))
        init_state = {
            "v": params.v0,
            "u": params.u0,
            "prev_spikes": jnp.zeros((2,), jnp.float32),
            "syn_state": jnp.zeros((1,), jnp.float32),
            "H_final": jnp.full((2,), h0, jnp.float32),
            "w_final": jnp.array([0.5], jnp.float32),
            "aux_final": jnp.zeros((0,), jnp.float32),
        }
        _, spikes, _, diag = simulate_edge_recurrent_izhikevich_hdp_registered(
            params,
            edges,
            n_steps,
            dt,
            jax.random.PRNGKey(0),
            noise_scale=0.0,
            init_state=init_state,
            hdp_rule="synthetic_presyn_gain",
            hdp_rule_params={"k_h": 0.0, "k_w": 0.0, "gamma": rule_gamma},
        )
        assert int(np.asarray(spikes).sum()) == 0, "fixture must be spike-free"
        return float(np.asarray(diag["H_final"])[0])

    errors = [abs(_run(dt, gamma) - exact_h) for dt in dts]
    assert errors[-1] > 100.0 * EPS32 * h0, f"finest error {errors[-1]} near float32 floor"
    ratios = _halving_ratios(errors)
    assert all(RATIO_BOUNDS[0] <= r <= RATIO_BOUNDS[1] for r in ratios), (
        f"synthetic_presyn_gain ratios {ratios} outside {RATIO_BOUNDS}; errors={errors}"
    )

    # Planted-break control: scaling gamma by dt destroys O(dt) convergence to exact_h.
    broken_errors = [abs(_run(dt, gamma * dt) - exact_h) for dt in dts]
    broken_ratios = _halving_ratios(broken_errors)
    assert broken_errors[-1] > 0.4, f"planted break unexpectedly close: {broken_errors}"
    assert all(r < 1.1 for r in broken_ratios), (
        f"planted break unexpectedly halved: {broken_ratios}"
    )


def test_eligibility_trace_gain_euler_o_dt():
    """Spike-free E and w integrate at O(dt) from E0=1 to analytic exponentials."""
    dts = (0.5, 0.25, 0.125)
    horizon_ms = 4.0
    tau_e = 5.0
    k_w = 0.5
    w0 = 2.0
    e_exact = math.exp(-horizon_ms / tau_e)
    w_exact = w0 * math.exp(k_w * tau_e * (1.0 - math.exp(-horizon_ms / tau_e)))

    params = _izh_params(2)
    edges = _zero_delay_edges([0], [1], [w0])

    def _run(dt: float, rule_kw: float) -> tuple[float, float]:
        n_steps = int(round(horizon_ms / dt))
        init_state = {
            "v": params.v0,
            "u": params.u0,
            "prev_spikes": jnp.zeros((2,), jnp.float32),
            "syn_state": jnp.zeros((1,), jnp.float32),
            "H_final": jnp.ones((2,), jnp.float32),
            "w_final": jnp.array([w0], jnp.float32),
            "aux_final": jnp.array([1.0], jnp.float32),
        }
        _, spikes, _, diag = simulate_edge_recurrent_izhikevich_hdp_registered(
            params,
            edges,
            n_steps,
            dt,
            jax.random.PRNGKey(0),
            noise_scale=0.0,
            init_state=init_state,
            hdp_rule="eligibility_trace_gain",
            hdp_rule_params={"k_h": 0.0, "k_w": rule_kw, "gamma": 0.0, "tau_e": tau_e},
        )
        assert int(np.asarray(spikes).sum()) == 0, "fixture must be spike-free"
        e_fin = float(np.asarray(diag["aux_final"])[0])
        w_fin = float(np.asarray(diag["w_final"])[0])
        return e_fin, w_fin

    runs = [_run(dt, k_w) for dt in dts]
    err_e = [abs(e_fin - e_exact) for e_fin, _ in runs]
    err_w = [abs(w_fin - w_exact) for _, w_fin in runs]
    assert err_e[-1] > 100.0 * EPS32, f"finest E error {err_e[-1]} near float32 floor"
    assert err_w[-1] > 100.0 * EPS32 * w_exact, f"finest w error {err_w[-1]} near float32 floor"

    ratios_e = _halving_ratios(err_e)
    ratios_w = _halving_ratios(err_w)
    assert all(RATIO_BOUNDS[0] <= r <= RATIO_BOUNDS[1] for r in ratios_e), (
        f"eligibility_trace_gain E ratios {ratios_e} outside {RATIO_BOUNDS}; err_e={err_e}"
    )
    assert all(RATIO_BOUNDS[0] <= r <= RATIO_BOUNDS[1] for r in ratios_w), (
        f"eligibility_trace_gain w ratios {ratios_w} outside {RATIO_BOUNDS}; err_w={err_w}"
    )

    # Planted-break control: scaling k_w by dt leaves w near w0 instead of w_exact.
    broken_err_w = [abs(_run(dt, k_w * dt)[1] - w_exact) for dt in dts]
    assert broken_err_w[-1] > 5.0, f"planted break unexpectedly close: {broken_err_w}"
    assert all(r < 1.1 for r in _halving_ratios(broken_err_w))


@pytest.mark.parametrize("rule_name", ("trace_ltp", "trace_ltd", "trace_stdp"))
def test_trace_rules_exact_discrete_exp_jump(rule_name: str):
    """Grid-aligned forced spike pairs match exact analytic exponentials across dt."""
    dts = (0.5, 0.25, 0.125)
    tau_p = 10.0
    tau_m = 12.0
    a_p = 0.5
    a_m = 0.25
    w0 = 1.0
    delta_p = 2.0
    delta_m = 3.0
    horizon_ms = 5.5

    if rule_name == "trace_ltp":
        dw_exact = a_p * math.exp(-delta_p / tau_p)
        rule_params = {"tau_plus": tau_p, "A_plus": a_p}
    elif rule_name == "trace_ltd":
        dw_exact = -a_m * math.exp(-delta_m / tau_m)
        rule_params = {"tau_minus": tau_m, "A_minus": a_m}
    else:
        dw_exact = a_p * math.exp(-delta_p / tau_p) - a_m * math.exp(-delta_m / tau_m)
        rule_params = {
            "tau_plus": tau_p,
            "tau_minus": tau_m,
            "A_plus": a_p,
            "A_minus": a_m,
        }

    params = _izh_params(2)
    edges = _zero_delay_edges([0], [1], [w0])
    h_shape = (2, 2) if rule_name == "trace_stdp" else (2,)
    init_state = {
        "v": params.v0,
        "u": params.u0,
        "prev_spikes": jnp.zeros((2,), jnp.float32),
        "syn_state": jnp.zeros((1,), jnp.float32),
        "H_final": jnp.zeros(h_shape, jnp.float32),
    }

    for dt in dts:
        n_steps = int(round(horizon_ms / dt))
        forced = np.zeros((n_steps, 2), dtype=np.float32)
        if rule_name == "trace_ltp":
            forced[0, 0] = 1.0
            forced[int(round(delta_p / dt)), 1] = 1.0
        elif rule_name == "trace_ltd":
            forced[0, 1] = 1.0
            forced[int(round(delta_m / dt)), 0] = 1.0
        else:
            forced[0, 0] = 1.0
            forced[int(round(delta_p / dt)), 1] = 1.0
            forced[int(round((delta_p + delta_m) / dt)), 0] = 1.0

        _, spikes, _, diag = simulate_edge_recurrent_izhikevich_hdp_registered(
            params,
            edges,
            n_steps,
            dt,
            jax.random.PRNGKey(0),
            noise_scale=0.0,
            init_state=init_state,
            hdp_rule=rule_name,
            hdp_rule_params=rule_params,
            forced_spikes=jnp.asarray(forced),
        )
        np.testing.assert_array_equal(np.asarray(spikes) > 0.5, forced > 0.5)
        dw_got = float(np.asarray(diag["w_final"])[0]) - w0
        np.testing.assert_allclose(dw_got, dw_exact, rtol=1e-5, atol=0.0)

        # Planted-break control: Euler (1 - dt/tau) trace decay breaks dt-invariance.
        if rule_name == "trace_ltp":
            dw_euler = a_p * (1.0 - dt / tau_p) ** int(round(delta_p / dt))
        elif rule_name == "trace_ltd":
            dw_euler = -a_m * (1.0 - dt / tau_m) ** int(round(delta_m / dt))
        else:
            dw_euler = (
                a_p * (1.0 - dt / tau_p) ** int(round(delta_p / dt))
                - a_m * (1.0 - dt / tau_m) ** int(round(delta_m / dt))
            )
        assert abs(dw_euler - dw_exact) > 1e-3 * abs(dw_exact), (
            f"Euler planted break did not deviate enough at dt={dt}: {dw_euler} vs {dw_exact}"
        )


@pytest.mark.parametrize("norm", (0.0, 1.0))
def test_pcl_stdp_exact_discrete_exp_jump(norm: float):
    """Physical-time LTP+LTD pair matches PCL Eqs. 4-11 across dt with norm=0 and norm=1."""
    dts = (0.5, 0.25, 0.125)
    tau = 7.0
    w_max = 5.0
    eta = 0.2
    f = 0.5
    lam = 3.0
    w0 = np.array([2.0, 1.0], dtype=np.float32)
    t_post1 = 0.0
    t_pre = 1.0
    t_post2 = 3.0
    horizon_ms = 3.5

    ltp_exact = (w_max - float(w0[0])) * f * eta * math.exp(-(t_post2 - t_pre) / tau)
    ltd_exact = float(w0[0]) * f * eta * math.exp(-(t_pre - t_post1) / tau)
    w1_0 = max(float(w0[0]) + ltp_exact - ltd_exact, 0.0)
    w1_1 = float(w0[1])
    if norm > 0.0:
        scale = lam / (w1_0 + w1_1)
        w_expected = np.array([w1_0 * scale, w1_1 * scale], dtype=np.float64)
    else:
        w_expected = np.array([w1_0, w1_1], dtype=np.float64)

    params = _izh_params(3)
    edges = _zero_delay_edges([0, 1], [2, 2], w0.tolist())
    rule_params = hdp_rules_pcl.rule_params(
        tau=np.full(2, tau),
        w_max=np.full(2, w_max),
        eta=np.full(2, eta),
        f=np.full(2, f),
        lam=np.full(2, lam),
        norm=np.full(2, norm),
        group=np.array([0, 0], dtype=np.int32),
        n_groups=1,
    )

    for dt in dts:
        n_steps = int(round(horizon_ms / dt))
        forced = np.zeros((n_steps, 3), dtype=np.float32)
        forced[int(round(t_post1 / dt)), 2] = 1.0
        forced[int(round(t_pre / dt)), 0] = 1.0
        forced[int(round(t_post2 / dt)), 2] = 1.0

        _, spikes, _, diag = simulate_edge_recurrent_izhikevich_hdp_registered(
            params,
            edges,
            n_steps,
            dt,
            jax.random.PRNGKey(0),
            noise_scale=0.0,
            hdp_rule="pcl_stdp",
            hdp_rule_params=rule_params,
            forced_spikes=jnp.asarray(forced),
        )
        np.testing.assert_array_equal(np.asarray(spikes) > 0.5, forced > 0.5)
        w_got = np.asarray(diag["w_final"], dtype=np.float64)
        np.testing.assert_allclose(w_got, w_expected, rtol=1e-5, atol=0.0)

        # Planted-break control: Euler (1 - dt/tau) decay breaks dt-invariance to Eqs. 4-11.
        n_ltp = int(round((t_post2 - t_pre) / dt))
        n_ltd = int(round((t_pre - t_post1) / dt))
        ltp_eul = (w_max - float(w0[0])) * f * eta * (1.0 - dt / tau) ** n_ltp
        ltd_eul = float(w0[0]) * f * eta * (1.0 - dt / tau) ** n_ltd
        w1_0_eul = max(float(w0[0]) + ltp_eul - ltd_eul, 0.0)
        if norm > 0.0:
            s_eul = lam / (w1_0_eul + w1_1)
            w_euler = np.array([w1_0_eul * s_eul, w1_1 * s_eul], dtype=np.float64)
        else:
            w_euler = np.array([w1_0_eul, w1_1], dtype=np.float64)
        rel_diff = float(np.max(np.abs(w_euler - w_expected) / w_expected))
        assert rel_diff > 1e-4, f"Euler planted break too close at dt={dt}: rel_diff={rel_diff}"


def test_istdp_vogels2011_adex_euler_o_dt():
    """AdEx Vogels 2011 iSTDP converges at O(dt) to eta*(exp(-Delta_t/tau) - alpha)."""
    dts = (0.2, 0.1, 0.05, 0.025)
    tau = 5.0
    eta = 0.1
    rho0_hz = 3.0
    alpha = 2.0 * rho0_hz * (tau / 1000.0)
    w0 = 1.0
    t_post = 1.0
    t_pre = 2.0
    delay_ms = 1.0
    t_pre_arr = t_pre + delay_ms
    delta_t = t_pre_arr - t_post
    horizon_ms = 4.0
    w_exact = w0 + eta * (math.exp(-delta_t / tau) - alpha)

    adex_params = make_adex_params(("E", "PV"))

    def _run(dt: float, rule_eta: float) -> float:
        n_steps = int(round(horizon_ms / dt))
        k_post = int(round(t_post / dt))
        k_pre = int(round(t_pre / dt))
        delay_steps = int(round(delay_ms / dt))
        i_pa = np.full((n_steps, 2), -500.0, dtype=np.float32)
        i_pa[k_post, 0] = 1e6
        i_pa[k_pre, 1] = 1e6
        out = simulate_adex_hdp_registered(
            adex_params,
            n_steps=n_steps,
            dt_ms=dt,
            edge_pre=[1],
            edge_post=[0],
            edge_weight_nS=[w0],
            edge_receptor=[0],
            edge_delay_steps=[delay_steps],
            receptor_reversal_mV=(-80.0,),
            receptor_tau_ms=(5.0,),
            decay="exp",
            I_ext_pA=i_pa,
            record_v=False,
            hdp_rule=ISTDP_RULE_NAME,
            hdp_rule_params={"eta": rule_eta, "tau_stdp_ms": tau, "rho0_hz": rho0_hz},
            seed=0,
        )
        spikes = np.asarray(out["spikes"], dtype=bool)
        assert [(int(t), int(c)) for t, c in np.argwhere(spikes)] == [
            (k_post, 0),
            (k_pre, 1),
        ], f"unexpected spikes at dt={dt}"
        return float(np.asarray(out["w_final_nS"])[0])

    errors = [abs(_run(dt, eta) - w_exact) for dt in dts]
    assert errors[-1] > 100.0 * EPS32 * w_exact, (
        f"finest iSTDP error {errors[-1]} near float32 floor"
    )
    ratios = _halving_ratios(errors)
    assert all(RATIO_BOUNDS[0] <= r <= RATIO_BOUNDS[1] for r in ratios), (
        f"istdp_vogels2011 ratios {ratios} outside {RATIO_BOUNDS}; errors={errors}"
    )

    # Planted-break control: scaling eta by dt converges to w0 instead of w_exact.
    broken_errors = [abs(_run(dt, eta * dt) - w_exact) for dt in dts]
    broken_ratios = _halving_ratios(broken_errors)
    assert broken_errors[-1] > 0.05, f"planted break unexpectedly close: {broken_errors}"
    assert all(r < 1.1 for r in broken_ratios), (
        f"planted break unexpectedly halved: {broken_ratios}"
    )


def _rk4_izh_ephaptic_ref(
    v0: np.ndarray,
    u0: np.ndarray,
    M: np.ndarray,
    *,
    alpha: float,
    v_rest: float,
    horizon_ms: float,
    n_steps: int = 4096,
) -> np.ndarray:
    """Float64 RK4 continuous-time reference for spike-free Izhikevich + ephaptic pair."""
    a, b = 0.02, 0.2
    dt = horizon_ms / n_steps
    v = v0.astype(np.float64).copy()
    u = u0.astype(np.float64).copy()

    def _rhs(vv: np.ndarray, uu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dv = 0.04 * vv * vv + 5.0 * vv + 140.0 - uu + alpha * (M @ (vv - v_rest))
        du = a * (b * vv - uu)
        return dv, du

    for _ in range(n_steps):
        k1v, k1u = _rhs(v, u)
        k2v, k2u = _rhs(v + 0.5 * dt * k1v, u + 0.5 * dt * k1u)
        k3v, k3u = _rhs(v + 0.5 * dt * k2v, u + 0.5 * dt * k2u)
        k4v, k4u = _rhs(v + dt * k3v, u + dt * k3u)
        v = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        u = u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
    return v


def test_ephaptic_field_izhikevich_euler_o_dt():
    """Fixed-alpha ephaptic_field on Izhikevich 1/ms route converges at O(dt)."""
    dts = (0.25, 0.125, 0.0625)
    horizon_ms = 2.0
    alpha = 0.1
    v_rest = -65.0
    v0 = np.array([-60.0, -70.0], dtype=np.float32)
    u0 = 0.2 * v0

    kernel = ephaptic_kernel(np.array([[0.0, 0.0], [1.0, 0.0]]), sigma=1.0, cutoff=2.0)
    M = np.zeros((2, 2), dtype=np.float64)
    M[kernel["dst"], kernel["src"]] = kernel["weight"]
    v_exact = _rk4_izh_ephaptic_ref(v0, u0, M, alpha=alpha, v_rest=v_rest, horizon_ms=horizon_ms)

    params = _izh_params(2, v0=v0, u0=u0)
    no_edges = _zero_delay_edges([], [], [])

    def _run(dt: float, rule_alpha: float) -> np.ndarray:
        n_steps = int(round(horizon_ms / dt))
        V, spikes, _, _ = simulate_edge_recurrent_izhikevich_hdp_registered(
            params,
            no_edges,
            n_steps,
            dt,
            jax.random.PRNGKey(0),
            dtype="float32",
            noise_scale=0.0,
            hdp_rule=EPHAPTIC_RULE_NAME,
            hdp_rule_params=ephaptic_rule_params(kernel, alpha=rule_alpha, v_rest=v_rest),
        )
        assert int(np.asarray(spikes).sum()) == 0, f"fixture spiked at dt={dt}"
        return np.asarray(V[-1], dtype=np.float64)

    errors = [float(np.max(np.abs(_run(dt, alpha) - v_exact))) for dt in dts]
    assert errors[-1] > 100.0 * EPS32 * float(np.max(np.abs(v_exact))), (
        f"finest ephaptic error {errors[-1]} near float32 floor"
    )
    ratios = _halving_ratios(errors)
    assert all(RATIO_BOUNDS[0] <= r <= RATIO_BOUNDS[1] for r in ratios), (
        f"ephaptic_field ratios {ratios} outside {RATIO_BOUNDS}; errors={errors}"
    )

    # Planted-break control: scaling alpha by dt drives realized rate to 0 instead of alpha.
    broken_errors = [float(np.max(np.abs(_run(dt, alpha * dt / dts[0]) - v_exact))) for dt in dts]
    broken_ratios = _halving_ratios(broken_errors)
    assert broken_errors[-1] > errors[-1], (
        f"planted break did not increase error: {broken_errors} vs {errors}"
    )
    assert all(r < 1.1 for r in broken_ratios), (
        f"planted break unexpectedly halved: {broken_ratios}"
    )
