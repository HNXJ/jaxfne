"""Regression tests for mathematical and validation fixes in protocol W modules."""

from __future__ import annotations

import json
import math

import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.w1a_omega_plasticity import (
    W1aConfig,
    integrate_prescribed_delta_h,
    omega_continuous_forgetting,
    omega_continuous_writing,
    omega_discrete_exact_constant_delta,
    omega_infinity,
    rectangular_delta_h_schedule,
    simulate_rectangular_pulse,
    weight_from_omega,
)
from jaxfne.w1b_shadow_plasticity import (
    W1bConfig,
    build_two_node_circuit,
    f1_delta_h_continuous,
    h_pre_step_trace,
    omega_f1_continuous_convolution,
    omega_f1_no_forgetting_limit,
    run_rbd_shadow_w1b,
)
from jaxfne.w2_parameter_expression import (
    W2FrozenOmegaState,
    W2ProtocolConfig,
    build_w2_circuit,
    postsynaptic_response_b,
    run_w2_expression,
    run_w2_monotonic_sweep,
)
from jaxfne.w3_stability_analysis import (
    W3NominalParameters,
    analytical_reduced_jacobian_continuous,
    antisymmetric_reduction_blocks,
    continuous_reduced_from_step,
    derive_b_hw_symbolic_path,
    pack_state,
    run_w3_stability_analysis,
)
from jaxfne.w3a_stability_analysis import (
    STATE_LABELS as W3A_STATE_LABELS,
    detect_period,
    floquet_summary,
    reduced_stability_from_b_hw,
)
from jaxfne.w3b_parameter_domain import (
    Regime,
    W3bFrozenGates,
    W3bParameterPoint,
    classify_regime,
    floquet_margin_nonneutral,
    validate_period_for_floquet,
)


# ---------------------------------------------------------------------------
# W1a: dtype preservation, scalar validation, overflow/zero-drive handling
# ---------------------------------------------------------------------------


def test_w1a_weight_from_omega_preserves_fractional_w0_with_int_omega():
    cfg = W1aConfig(w0=1.5)
    got = float(weight_from_omega(1, cfg))
    expected = 1.5 * math.e
    assert got == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau_w": True},
        {"tau_w": float("nan")},
        {"tau_w": float("inf")},
        {"kappa_w": False},
        {"kappa_w": float("nan")},
        {"lambda_w": True},
        {"lambda_w": float("inf")},
        {"w0": True},
        {"w0": float("nan")},
        {"dt": False},
        {"dt": float("inf")},
    ],
)
def test_w1a_config_rejects_bool_and_nonfinite_scalars(kwargs):
    with pytest.raises(ValueError):
        W1aConfig(**kwargs)


def test_w1a_helpers_reject_bool_and_nonfinite_scalars():
    cfg = W1aConfig()
    with pytest.raises(ValueError):
        omega_infinity(float("nan"), cfg)
    with pytest.raises(ValueError):
        omega_infinity(True, cfg)
    with pytest.raises(ValueError):
        omega_discrete_exact_constant_delta(True, 0.1, cfg=cfg)
    with pytest.raises(ValueError):
        omega_discrete_exact_constant_delta(5, float("inf"), cfg=cfg)
    with pytest.raises(ValueError):
        omega_continuous_writing(float("nan"), 0.1, cfg=cfg)
    with pytest.raises(ValueError):
        omega_continuous_forgetting(1.0, 0.1, float("nan"), cfg=cfg)
    with pytest.raises(ValueError):
        rectangular_delta_h_schedule(True, 2, 0.1, cfg=cfg)
    with pytest.raises(ValueError):
        rectangular_delta_h_schedule(2, 2, float("nan"), cfg=cfg)
    with pytest.raises(ValueError):
        integrate_prescribed_delta_h(jnp.zeros(3), omega_0=float("nan"), cfg=cfg)
    with pytest.raises(ValueError):
        simulate_rectangular_pulse(
            pulse_duration_steps=2, post_steps=2, delta_h=0.1, omega_0=True, cfg=cfg
        )


def test_w1a_discrete_exact_handles_overflow_and_zero_drive():
    # Unstable Euler step |a| > 1 with large n would overflow a**n.
    cfg = W1aConfig(tau_w=1.0, lambda_w=3.0, dt=1.0, kappa_w=1.0)
    assert cfg.euler_a == pytest.approx(-2.0)
    assert omega_discrete_exact_constant_delta(10000, 0.0, omega_0=0.0, cfg=cfg) == 0.0
    # At exact steady state, overflow in a**n must not produce NaN.
    w_inf = omega_infinity(1.0, cfg)
    assert omega_discrete_exact_constant_delta(10000, 1.0, omega_0=w_inf, cfg=cfg) == pytest.approx(w_inf)
    # Away from steady state, returns signed infinity rather than raising OverflowError.
    val_even = omega_discrete_exact_constant_delta(10000, 0.0, omega_0=1.0, cfg=cfg)
    val_odd = omega_discrete_exact_constant_delta(10001, 0.0, omega_0=1.0, cfg=cfg)
    assert math.isinf(val_even) and val_even > 0.0
    assert math.isinf(val_odd) and val_odd < 0.0


# ---------------------------------------------------------------------------
# W1b: perturbation jump at t0 > 0, empty h_post, scalar validation
# ---------------------------------------------------------------------------


def test_w1b_perturbation_jump_captured_at_nonzero_t0():
    cfg = W1bConfig(
        w1a=W1aConfig(tau_w=100.0, kappa_w=1.0, lambda_w=0.1, dt=1.0),
        delta_h=0.35,
        perturbation_step=5,
        tau_h_ms=40.0,
    )
    params, edges = build_two_node_circuit(cfg)
    out = run_rbd_shadow_w1b(params, edges, n_steps=15, seed=0, cfg=cfg)
    assert float(out["delta_h_ab"][0]) == pytest.approx(0.0, abs=1e-6)
    assert float(out["delta_h_ab"][5]) == pytest.approx(0.35, abs=1e-6)
    assert float(out["shadow"]["omega_ab"][5]) != pytest.approx(0.0, abs=1e-5)


def test_w1b_h_pre_step_trace_handles_empty_input():
    h_post = jnp.empty((0, 2), dtype=jnp.float64)
    h_init = jnp.ones((2,), dtype=jnp.float64)
    h_pre = h_pre_step_trace(h_post, h_init)
    assert h_pre.shape == (0, 2)


def test_w1b_validation_rejects_bool_and_bad_tau_h():
    cfg_bool = W1bConfig(perturbation_step=True)
    params, edges = build_two_node_circuit(cfg_bool)
    with pytest.raises(ValueError):
        run_rbd_shadow_w1b(params, edges, n_steps=10, seed=0, cfg=cfg_bool)
    cfg_ok = W1bConfig()
    with pytest.raises(ValueError):
        omega_f1_continuous_convolution(1.0, 0.2, cfg=cfg_ok.w1a, tau_h=0.0)
    with pytest.raises(ValueError):
        omega_f1_continuous_convolution(1.0, 0.2, cfg=cfg_ok.w1a, tau_h=float("nan"))
    with pytest.raises(ValueError):
        omega_f1_continuous_convolution(1.0, 0.2, cfg=cfg_ok.w1a, tau_h=True)
    w1a_zero = W1aConfig(lambda_w=0.0)
    with pytest.raises(ValueError):
        omega_f1_no_forgetting_limit(0.2, cfg=w1a_zero, tau_h=-5.0)
    with pytest.raises(ValueError):
        f1_delta_h_continuous(1.0, 0.2, float("inf"))


# ---------------------------------------------------------------------------
# W2: sign, response window, and unique finite omega_levels validation
# ---------------------------------------------------------------------------


def test_w2_validates_sign_window_and_omega_levels():
    omega = W2FrozenOmegaState()
    with pytest.raises(ValueError):
        omega.coupling_ab(sign=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        omega.coupling_ba(sign=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_w2_circuit(omega, sign_ab=2)  # type: ignore[arg-type]
    cfg = W2ProtocolConfig()
    with pytest.raises(ValueError):
        postsynaptic_response_b(jnp.zeros((cfg.n_steps, 2)), cfg=cfg, sign_ab=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        W2ProtocolConfig(n_steps=20, response_start=10, response_end=10)
    with pytest.raises(ValueError):
        W2ProtocolConfig(n_steps=20, response_start=-1, response_end=5)
    with pytest.raises(ValueError):
        W2ProtocolConfig(n_steps=20, response_start=5, response_end=21)
    with pytest.raises(ValueError):
        W2ProtocolConfig(omega_levels=(0.0, 0.0))
    with pytest.raises(ValueError):
        W2ProtocolConfig(omega_levels=(0.0, float("nan")))
    with pytest.raises(ValueError):
        W2ProtocolConfig(omega_levels=(True, 0.5))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_w2_expression(omega, cfg=cfg, sign_ab=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_w2_monotonic_sweep(cfg, sign_ab=2)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# W3: projection scaling, b_HW formula, stability inequality, labels, JSON
# ---------------------------------------------------------------------------


def test_w3_projection_scaling_preserves_identity_and_reduced_rates():
    labels = ["v_A", "v_B", "u_A", "u_B", "syn_AB", "syn_BA", "H_A", "H_B", "omega_AB", "omega_BA"]
    j_id = np.eye(10, dtype=np.float64)
    red_id = antisymmetric_reduction_blocks(j_id, state_labels=labels)
    np.testing.assert_allclose(red_id["J_red_step"], np.eye(2), atol=1e-15)

    p = W3NominalParameters(tau_h_ms=80.0, tau_w_ms=100.0, kappa_w=1.0, lambda_w=0.1, dt_ms=1.0)
    out = run_w3_stability_analysis(p)
    assert out["state_ordering"] == labels
    red_step = np.asarray(out["reduced_antisymmetric"]["from_full_step_projection"]["J_red_step"])
    expected_step = np.array([[1.0 - 1.0 / 80.0, 0.0], [2.0 / 100.0, 1.0 - 0.1 / 100.0]])
    np.testing.assert_allclose(red_step, expected_step, atol=1e-12)

    red_cont = out["reduced_antisymmetric"]["continuous_logm_estimate"]
    assert red_cont["a_H"] == pytest.approx(1.0 / 80.0, rel=0.02)
    assert red_cont["lambda_eff"] == pytest.approx(0.1 / 100.0, rel=0.02)
    assert red_cont["spectral"]["stable"] is True


def test_w3_b_hw_dimensionless_matches_analytical_reduced_jacobian():
    p = W3NominalParameters(tau_h_ms=80.0, tau_w_ms=100.0, kappa_h=0.05, i_ref=1.0, w0=6.0, kappa_w=1.0, lambda_w=0.1)
    syn_val = 0.2
    z_active = pack_state(
        jnp.array([-65.0, -65.0]),
        jnp.array([-13.0, -13.0]),
        jnp.array([syn_val, syn_val]),
        jnp.array([1.0, 1.0]),
        jnp.array([0.0, 0.0]),
    )
    b_path = derive_b_hw_symbolic_path(p, z_active)
    b_hw = b_path["b_HW_from_autodiff"]
    expected_b_hw = -(p.kappa_h / p.i_ref) * p.w0 * syn_val
    assert b_hw == pytest.approx(expected_b_hw, rel=1e-12)

    j_red = analytical_reduced_jacobian_continuous(p, b_hw)
    assert j_red[0, 1] == pytest.approx(expected_b_hw / p.tau_h_ms, rel=1e-12)


def test_w3_stability_inequality_cancels_tau_h_and_tau_w():
    p = W3NominalParameters(tau_h_ms=80.0, tau_w_ms=100.0, kappa_w=1.0, lambda_w=0.1)
    out = run_w3_stability_analysis(p)
    # At silent rest b_HW = 0 -> a_H * lambda_W - 2 * kappa_W * b_HW = 0.1
    assert out["stability_gate"]["reduced_inequality_value"] == pytest.approx(0.1, rel=1e-12)
    assert out["stability_gate"]["reduced_inequality_form"] == "a_H * lambda_W > 2 * kappa_W * b_HW"


def test_w3_continuous_reduced_inequality_matches_det_j_cont():
    labels = ["v_A", "v_B", "u_A", "u_B", "syn_AB", "syn_BA", "H_A", "H_B", "omega_AB", "omega_BA"]
    # Build a step map whose continuous reduced generator has known nonzero b_HW.
    dt = 0.01
    j_c = np.array([[-0.0125, -0.002], [0.02, -0.001]])
    from scipy.linalg import expm

    j_red_step = expm(j_c * dt)
    j_full = np.eye(10, dtype=np.float64) * 0.5
    # Place antisymmetric block on (H_A, H_B) indices 6,7 and (omega_AB, omega_BA) indices 8,9.
    j_full[6:8, 6:8] = 0.5 * np.array([[j_red_step[0, 0], -j_red_step[0, 0]], [-j_red_step[0, 0], j_red_step[0, 0]]])
    j_full[6:8, 8:10] = 0.5 * np.array([[j_red_step[0, 1], -j_red_step[0, 1]], [-j_red_step[0, 1], j_red_step[0, 1]]])
    j_full[8:10, 6:8] = 0.5 * np.array([[j_red_step[1, 0], -j_red_step[1, 0]], [-j_red_step[1, 0], j_red_step[1, 0]]])
    j_full[8:10, 8:10] = 0.5 * np.array([[j_red_step[1, 1], -j_red_step[1, 1]], [-j_red_step[1, 1], j_red_step[1, 1]]])
    out = continuous_reduced_from_step(j_full, dt=dt, state_labels=labels)
    expected_det = float(np.linalg.det(j_c))
    assert out["stability_inequality_aH_lambda_vs_2kappa_bHW"] == pytest.approx(expected_det, rel=1e-9)


def test_w3_unstable_mode_json_serializable_for_complex_eigenvalue():
    # Trigger discrete instability via large kappa_w / small tau_w (complex or negative real mode).
    p = W3NominalParameters(tau_w_ms=1.0, lambda_w=2.5, dt_ms=1.0, kappa_w=1.0)
    out = run_w3_stability_analysis(p)
    assert out["stability_gate"]["discrete_pass"] is False
    mode = out["full_step_jacobian"]["first_unstable_mode"]
    assert mode is not None
    # Must be strictly JSON-serializable.
    json.dumps(mode)
    ev = mode["leading_eigenvalue"]
    assert abs(complex(ev["real"], ev["imag"])) > 1.0


# ---------------------------------------------------------------------------
# W3a: detect_period, stability inequality, floquet_summary, STATE_LABELS
# ---------------------------------------------------------------------------


def test_w3a_state_labels_match_pack_order():
    assert W3A_STATE_LABELS == [
        "v_A",
        "v_B",
        "u_A",
        "u_B",
        "syn_AB",
        "syn_BA",
        "H_A",
        "H_B",
        "omega_AB",
        "omega_BA",
    ]


def test_w3a_detect_period_finds_true_period_not_one():
    cycle = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float64)
    trace = np.tile(cycle, (20, 1))
    res = detect_period(trace, max_period=10, tol=1e-6)
    assert res["found"] is True
    assert res["period"] == 3


def test_w3a_detect_period_validates_inputs():
    trace = np.zeros((20, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        detect_period(trace, max_period=0, tol=1e-4)
    with pytest.raises(ValueError):
        detect_period(trace, max_period=True, tol=1e-4)
    bad = trace.copy()
    bad[5, 0] = np.nan
    res = detect_period(bad, max_period=5, tol=1e-4)
    assert res["found"] is False
    assert res["reason"] == "nonfinite_trace"


def test_w3a_floquet_summary_does_not_drop_unstable_nonneutral_mode():
    out = floquet_summary(np.diag([2.0, 0.5]), near_critical=0.01)
    assert out["spectral_radius_subleading"] == pytest.approx(2.0)
    assert out["floquet_margin_subleading"] == pytest.approx(-1.0)
    assert out["stable_subleading"] is False

    out_slightly_unstable = floquet_summary(
        np.diag([1.03, 0.5]), near_critical=0.01, neutral_tol=0.05
    )
    assert out_slightly_unstable["spectral_radius_subleading"] == pytest.approx(1.03)
    assert out_slightly_unstable["floquet_margin_subleading"] == pytest.approx(-0.03)
    assert out_slightly_unstable["stable_subleading"] is False

    out_neutral = floquet_summary(np.diag([1.0, 0.5]), near_critical=0.01)
    assert out_neutral["spectral_radius_subleading"] == pytest.approx(0.5)
    assert out_neutral["stable_subleading"] is True


def test_w3a_reduced_stability_inequality_matches_det_sign():
    p = W3NominalParameters(tau_h_ms=80.0, tau_w_ms=100.0, kappa_w=1.0, lambda_w=0.1)
    # b_HW = 0.04 -> 1*0.1 - 2*1*0.04 = 0.02 > 0
    ok = reduced_stability_from_b_hw(p, 0.04)
    assert ok["stability_inequality"] == pytest.approx(0.02, rel=1e-12)
    assert ok["stability_inequality_pass"] is True
    assert ok["det_positive"] is True
    assert ok["gain_bound_form"] == "a_H * lambda_W > 2 * kappa_W * b_HW"
    # b_HW = 0.06 -> 1*0.1 - 2*1*0.06 = -0.02 < 0
    bad = reduced_stability_from_b_hw(p, 0.06)
    assert bad["stability_inequality"] == pytest.approx(-0.02, rel=1e-12)
    assert bad["stability_inequality_pass"] is False
    assert bad["det_positive"] is False


# ---------------------------------------------------------------------------
# W3b: nonneutral unstable guard, non-finite classify_regime, dynamic p.c
# ---------------------------------------------------------------------------


def test_w3b_floquet_margin_nonneutral_keeps_unstable_and_rejects_nan():
    out_unstable = floquet_margin_nonneutral(np.diag([1.03, 0.5]), epsilon_neutral=0.05)
    assert out_unstable["rho_nonneutral"] == pytest.approx(1.03)
    assert out_unstable["m_F"] == pytest.approx(-0.03)

    m_nan = np.array([[np.nan, 0.0], [0.0, 0.5]])
    out_nan = floquet_margin_nonneutral(m_nan, epsilon_neutral=0.05)
    assert math.isnan(out_nan["m_F"])
    assert math.isnan(out_nan["rho_nonneutral"])
    assert out_nan["all_multipliers_neutral"] is False


def test_w3b_floquet_margin_nonneutral_excludes_at_most_one_near_plus_one():
    # Flip mode at -1 must NOT be treated as neutral.
    out_flip = floquet_margin_nonneutral(np.diag([-1.0, 0.5]), epsilon_neutral=0.05)
    assert out_flip["rho_nonneutral"] == pytest.approx(1.0)
    assert out_flip["m_F"] == pytest.approx(0.0)
    assert out_flip["all_multipliers_neutral"] is False

    # Neimark-Sacker pair exp(+-i*pi/3) must NOT be treated as neutral.
    theta = math.pi / 3.0
    c, s = math.cos(theta), math.sin(theta)
    m_ns = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 0.5]])
    out_ns = floquet_margin_nonneutral(m_ns, epsilon_neutral=0.05)
    assert out_ns["rho_nonneutral"] == pytest.approx(1.0)
    assert out_ns["m_F"] == pytest.approx(0.0)
    assert out_ns["all_multipliers_neutral"] is False

    # Single near-unit multiplier at 0.99 IS excluded as neutral.
    out_one = floquet_margin_nonneutral(np.diag([0.99, 0.5]), epsilon_neutral=0.05)
    assert out_one["rho_nonneutral"] == pytest.approx(0.5)
    assert out_one["m_F"] == pytest.approx(0.5)

    # At most one near-1+0j candidate is dropped when multiple sit near 1.
    out_two = floquet_margin_nonneutral(np.diag([0.99, 0.98, 0.5]), epsilon_neutral=0.05)
    assert out_two["rho_nonneutral"] == pytest.approx(0.98)
    assert out_two["m_F"] == pytest.approx(0.02)


def test_w3b_classify_regime_returns_unclassified_on_nonfinite():
    gates = W3bFrozenGates()
    assert (
        classify_regime(
            mean_syn=0.1, l_hdp=1e-5, r_tau=10.0, m_f=float("nan"), floquet_available=True, gates=gates
        )
        == Regime.UNCLASSIFIED
    )
    assert (
        classify_regime(
            mean_syn=float("nan"), l_hdp=1e-5, r_tau=10.0, m_f=0.5, floquet_available=True, gates=gates
        )
        == Regime.UNCLASSIFIED
    )
    assert (
        classify_regime(
            mean_syn=0.1, l_hdp=float("inf"), r_tau=10.0, m_f=0.5, floquet_available=True, gates=gates
        )
        == Regime.UNCLASSIFIED
    )
    assert (
        classify_regime(
            mean_syn=0.1, l_hdp=1e-5, r_tau=float("nan"), m_f=0.5, floquet_available=True, gates=gates
        )
        == Regime.UNCLASSIFIED
    )


def test_w3b_validate_period_uses_provided_reset_potential():
    gates = W3bFrozenGates()
    trace = np.full((10, 10), -58.0, dtype=np.float64)
    # With default c=-65.0 (-64.5 threshold), -58.0 is not detected as a reset.
    res_default = validate_period_for_floquet(trace, {"found": True, "period": 3}, gates=gates)
    assert res_default["valid"] is False
    # With c=-58.0 (-57.5 threshold), -58.0 IS detected as a reset.
    res_custom = validate_period_for_floquet(
        trace, {"found": True, "period": 3}, gates=gates, c=-58.0
    )
    assert res_custom["valid"] is True
