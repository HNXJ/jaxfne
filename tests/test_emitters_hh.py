"""Tests for the HH conductance kernel in ``jaxfne/emitters_hh.py``.

Fail-first: written before the module exists; on the baseline tree the import
fails. Reference values: PORT_SPEC.md sections 2-4 (classic HH kinetics,
tanh graded synapses, OU channel of gsdr/models.py Inoise, Fig. 6 run values
in misc/main.py, read as data). CPU-only, float32, small grids.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters_hh import (
    HH_CELL_TYPE_DEFAULTS,
    HHMorphology,
    graded_syn_current,
    graded_syn_step,
    hh_step,
    make_hh_params,
    ou_step,
    simulate_hh,
)

DT_MS = 0.1


def _one_cell_params():
    return make_hh_params(["E"])


def _scan_hh_v_m(state0, inj, params, n_steps: int):
    """Run ``n_steps`` of ``hh_step`` under ``jax.lax.scan`` returning (v[:, 0], m[:, 0])."""
    @jax.jit
    def _run(s0, i_inj):
        def _step(carry, _):
            nxt = hh_step(carry, i_inj, params, DT_MS)
            return nxt, (nxt[0][0], nxt[1][0])

        _, (vs, ms) = jax.lax.scan(_step, s0, None, length=n_steps)
        return vs, ms

    return _run(state0, inj)


def _drive_rates(i_inj, n_steps=6000):
    """Spike count of one cell under constant depolarizing current."""
    params = _one_cell_params()
    v = jnp.asarray([-65.0], dtype=jnp.float32)
    m = jnp.asarray([0.05], dtype=jnp.float32)
    h = jnp.asarray([0.6], dtype=jnp.float32)
    n = jnp.asarray([0.32], dtype=jnp.float32)
    inj = jnp.asarray([float(i_inj)], dtype=jnp.float32)
    vs, _ = _scan_hh_v_m((v, m, h, n), inj, params, n_steps)
    v_seq = np.concatenate([np.array([-65.0], dtype=np.float32), np.asarray(vs)])
    count = int(np.sum((v_seq[:-1] < -20.0) & (v_seq[1:] >= -20.0)))
    return count, float(v_seq[-1])


def test_hh_single_cell_spikes_under_drive():
    count, peak_holder = _drive_rates(10.0)
    assert count > 0, "driven HH cell must spike (fixture must spike)"


def test_hh_spike_peak_overshoots_zero():
    params = _one_cell_params()
    v = jnp.asarray([-65.0], dtype=jnp.float32)
    m = jnp.asarray([0.05], dtype=jnp.float32)
    h = jnp.asarray([0.6], dtype=jnp.float32)
    n = jnp.asarray([0.32], dtype=jnp.float32)
    inj = jnp.asarray([10.0], dtype=jnp.float32)
    vs, _ = _scan_hh_v_m((v, m, h, n), inj, params, 6000)
    peak = max(-100.0, float(np.max(np.asarray(vs))))
    assert peak > 0.0, "HH spike peak must overshoot 0 mV, got %r" % peak


def test_hh_single_cell_quiet_at_rest():
    count, _ = _drive_rates(0.0)
    assert count == 0, "undriven HH cell must not spike, got %r spikes" % count


def test_hh_rate_current_curve_increases():
    low, _ = _drive_rates(6.0)
    high, _ = _drive_rates(12.0)
    assert high > 0, "strong drive must spike (fixture must spike)"
    assert high >= low, "rate must not fall with stronger drive: %r vs %r" % (high, low)


def test_hh_defaults_are_classic_values():
    for ctype in ("E", "Ig", "Il"):
        d = HH_CELL_TYPE_DEFAULTS[ctype]
        assert d["gNa_mS_cm2"] == 120.0
        assert d["gK_mS_cm2"] == 36.0
        assert d["gL_mS_cm2"] == 0.3
        assert d["ENa_mV"] == 50.0
        assert d["EK_mV"] == -77.0
        assert d["EL_mV"] == -54.3
        assert d["Cm_uF_cm2"] == 1.0


def test_make_hh_params_refuses_unknown_cell_type():
    with pytest.raises(ValueError, match="unknown HH cell type"):
        make_hh_params(["E", "PV"])


def test_make_hh_params_refuses_unknown_field():
    with pytest.raises(ValueError, match="unknown HH parameter field"):
        make_hh_params(["E"], overrides={"E": {"gNa_zzz": 1.0}})


def test_make_hh_params_refuses_absent_type_override():
    with pytest.raises(ValueError, match="not in labels"):
        make_hh_params(["E"], overrides={"Ig": {"gNa_mS_cm2": 100.0}})


def test_graded_synapse_steady_state():
    # Clamped depolarized presynaptic voltage: s -> tauD/(tauD+tauR).
    s = jnp.asarray([0.1], dtype=jnp.float32)
    for _ in range(2000):
        s = graded_syn_step(s, jnp.asarray([20.0]), tau_d=2.0, tau_r=0.2,
                            slope=5.0, v_th=-20.0, dt=DT_MS)
    assert abs(float(s[0]) - 2.0 / 2.2) < 0.01, \
        "s_inf must equal tauD/(tauD+tauR), got %r" % float(s[0])


def test_graded_synapse_decays_when_silent():
    s = jnp.asarray([0.5], dtype=jnp.float32)
    for _ in range(2000):
        s = graded_syn_step(s, jnp.asarray([-70.0]), tau_d=2.0, tau_r=0.2,
                            slope=5.0, v_th=-20.0, dt=DT_MS)
    assert float(s[0]) < 0.05, "silent synapse must decay below 0.05, got %r" % float(s[0])


def test_graded_syn_current_sign_convention():
    # Outward-positive: excitatory (E_rev=0) at rest drives inward (negative).
    i_ampa = float(graded_syn_current(2.5, 0.5, -65.0, 0.0))
    assert i_ampa < 0.0, "AMPA current at rest must be inward, got %r" % i_ampa
    i_gaba = float(graded_syn_current(5.0, 0.5, -65.0, -80.0))
    assert i_gaba > 0.0, "GABAa current at rest must be outward, got %r" % i_gaba


def _scan_ou(key, n0, *, mean: float, sigma: float, tau: float, n_steps: int):
    @jax.jit
    def _run(k, n_init):
        def _step(carry, _):
            n_cur, k_cur = carry
            k_cur, sub = jax.random.split(k_cur)
            n_nxt = ou_step(n_cur, sub, mean=mean, sigma=sigma, tau=tau, dt=DT_MS)
            return (n_nxt, k_cur), n_nxt

        (n_final, _), trace = jax.lax.scan(_step, (n_init, k), None, length=n_steps)
        return n_final, trace

    return _run(key, n0)


def test_ou_stationary_moments():
    key = jax.random.PRNGKey(0)
    n = jnp.asarray(0.0)
    _, trace = _scan_ou(key, n, mean=0.0, sigma=0.05, tau=20.0, n_steps=60000)
    arr = np.asarray(trace)[5000:]
    assert abs(arr.mean()) < 0.015, "OU mean must be ~0, got %r" % arr.mean()
    assert abs(arr.var() - 0.05 ** 2) / 0.05 ** 2 < 0.15, \
        "OU variance must be ~sigma^2, got %r" % arr.var()


def test_ou_zero_sigma_relaxes_to_mean():
    key = jax.random.PRNGKey(3)
    n = jnp.asarray(1.0)
    n_final, _ = _scan_ou(key, n, mean=0.0, sigma=0.0, tau=20.0, n_steps=2000)
    assert abs(float(n_final)) < 0.01, "sigma=0 OU must relax to mean, got %r" % float(n_final)


def _two_cell_kwargs(**over):
    params = make_hh_params(["E", "Ig"])
    kw = dict(
        params=params,
        n_steps=3000,
        dt_ms=DT_MS,
        edge_pre=[0],
        edge_post=[1],
        edge_weight=[4.0],
        edge_receptor=[0],
        receptor_e_rev=(0.0, -80.0),
        receptor_tau_r=(0.2, 0.5),
        receptor_tau_d=(2.0, 5.0),
        receptor_slope=(5.0, 5.0),
        receptor_vth=(-20.0, -20.0),
        ou_tau=[20.0, 20.0],
        ou_sigma=[0.0, 0.0],
        ou_key=jax.random.PRNGKey(0),
        I_ext=None,
    )
    kw.update(over)
    return kw


def test_simulate_hh_driven_cell_spikes_and_shapes():
    i_ext = np.zeros((3000, 2), dtype=np.float32)
    i_ext[:, 0] = 10.0
    out = simulate_hh(**_two_cell_kwargs(I_ext=i_ext))
    assert out["spikes"].shape == (3000, 2)
    assert out["V_mV"].shape == (3000, 2)
    assert int(np.asarray(out["spikes"])[:, 0].sum()) > 0, \
        "driven cell must spike (fixture must spike)"


def test_simulate_hh_excitation_propagates():
    i_ext = np.zeros((6000, 2), dtype=np.float32)
    i_ext[:, 0] = 10.0
    out = simulate_hh(**_two_cell_kwargs(n_steps=6000, I_ext=i_ext,
                                         edge_weight=[8.0]))
    assert int(np.asarray(out["spikes"])[:, 1].sum()) > 0, \
        "strong AMPA drive must make the follower spike"


def test_simulate_hh_is_deterministic_given_key():
    out1 = simulate_hh(**_two_cell_kwargs(ou_sigma=[0.03, 0.03]))
    out2 = simulate_hh(**_two_cell_kwargs(ou_sigma=[0.03, 0.03]))
    np.testing.assert_array_equal(np.asarray(out1["V_mV"]), np.asarray(out2["V_mV"]))


def test_simulate_hh_refuses_partial_edges():
    kw = _two_cell_kwargs()
    del kw["edge_post"]
    with pytest.raises(ValueError, match="all given or all None"):
        simulate_hh(**kw)


def test_simulate_hh_refuses_receptor_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        simulate_hh(**_two_cell_kwargs(receptor_tau_d=(2.0,)))


def test_simulate_hh_refuses_nonpositive_tau():
    with pytest.raises(ValueError, match="tau"):
        simulate_hh(**_two_cell_kwargs(receptor_tau_d=(0.0, 5.0)))


def test_simulate_hh_refuses_negative_weight():
    with pytest.raises(ValueError, match="edge_weight"):
        simulate_hh(**_two_cell_kwargs(edge_weight=[-1.0]))


def test_simulate_hh_refuses_bad_drive_shape():
    with pytest.raises(ValueError, match="I_ext_pA|I_ext"):
        simulate_hh(**_two_cell_kwargs(I_ext=np.zeros((10, 5), dtype=np.float32)))


def test_simulate_hh_refuses_unconsumed_delay_kwarg():
    with pytest.raises(TypeError):
        simulate_hh(**_two_cell_kwargs(edge_delay_steps=[1]))


# --- Fidelity F1-F4 (PORT_SPEC.md fidelity order: integration, then units) ---

def test_hh_step_stays_finite_under_drive_dt01():
    """Explicit Euler goes NaN at step 21 under I=10/dt=0.1 (diag_nan.py);
    exponential-Euler gates + backward-Euler voltage must stay finite."""
    params = _one_cell_params()
    v = jnp.asarray([-70.0], dtype=jnp.float32)
    from jaxfne.emitters_hh import hh_gate_inf

    m0, h0, n0 = hh_gate_inf(jnp.asarray([-70.0], dtype=jnp.float32))
    m = jnp.asarray([float(m0[0])], dtype=jnp.float32)
    h = jnp.asarray([float(h0[0])], dtype=jnp.float32)
    n = jnp.asarray([float(n0[0])], dtype=jnp.float32)
    inj = jnp.asarray([10.0], dtype=jnp.float32)
    vs, ms = _scan_hh_v_m((v, m, h, n), inj, params, 3000)
    v_arr = np.asarray(vs)
    m_arr = np.asarray(ms)
    assert np.all(np.isfinite(v_arr)), "V went non-finite under drive"
    assert np.all(np.isfinite(m_arr)), "m went non-finite under drive"
    v_seq = np.concatenate([np.array([-70.0], dtype=np.float32), v_arr])
    count = int(np.sum((v_seq[:-1] < -20.0) & (v_seq[1:] >= -20.0)))
    assert count > 0, "driven HH cell must spike (fixture must spike)"


def test_hh_gate_update_is_exponential_euler():
    """One gate update must equal the exact exponential-Euler step at frozen
    rates (jaxley solver_gate.solve_gate_exponential, read as data)."""
    from jaxfne.emitters_hh import hh_gate_inf

    params = _one_cell_params()
    v = jnp.asarray([-70.0], dtype=jnp.float32)
    m0, h0, n0 = hh_gate_inf(v)
    state = (v, jnp.asarray([float(m0[0])], dtype=jnp.float32),
             jnp.asarray([float(h0[0])], dtype=jnp.float32),
             jnp.asarray([float(n0[0])], dtype=jnp.float32))
    inj = jnp.asarray([0.0], dtype=jnp.float32)
    (v1, m1, h1, n1) = hh_step(state, inj, params, DT_MS)
    vv = -70.0 + 65.0
    am = 0.1 * (25.0 - vv) / (np.exp((25.0 - vv) / 10.0) - 1.0)
    bm = 4.0 * np.exp(-vv / 18.0)
    tau = 1.0 / (am + bm)
    expected = float(m0[0]) * np.exp(-DT_MS / tau) + (am * tau) * (1.0 - np.exp(-DT_MS / tau))
    assert abs(float(m1[0]) - expected) < 1e-4, \
        "m update must be exponential Euler, got %r vs %r" % (float(m1[0]), expected)


def test_hh_defaults_e_leak_minus_54_3():
    """eLeak is -54.3 in the reference HH channel (jaxley channels/hh.py)."""
    for ctype in ("E", "Ig", "Il"):
        assert HH_CELL_TYPE_DEFAULTS[ctype]["EL_mV"] == -54.3, \
            "EL must be the reference -54.3 mV, got %r" % HH_CELL_TYPE_DEFAULTS[ctype]["EL_mV"]


def test_hh_rest_voltage_minus_70():
    """Reference compartments init at v=-70 mV (jaxley compartment.py)."""
    from jaxfne.emitters_hh import HH_V_REST_MV

    assert HH_V_REST_MV == -70.0, "rest/V0 must be -70 mV, got %r" % HH_V_REST_MV


def test_hh_gate_inf_is_fixed_point():
    """Gate init is the rate fixed point at V0 (jaxley HH.init_state)."""
    from jaxfne.emitters_hh import HH_V_REST_MV, hh_gate_inf

    v = jnp.asarray([HH_V_REST_MV], dtype=jnp.float32)
    m0, h0, n0 = hh_gate_inf(v)
    params = _one_cell_params()
    inj = jnp.asarray([0.0], dtype=jnp.float32)
    (v1, m1, h1, n1) = hh_step(
        (v, jnp.asarray([float(m0[0])], dtype=jnp.float32),
         jnp.asarray([float(h0[0])], dtype=jnp.float32),
         jnp.asarray([float(n0[0])], dtype=jnp.float32)),
        inj, params, DT_MS)
    np.testing.assert_allclose(float(m1[0]), float(m0[0]), rtol=1e-6, atol=0.0,
                               err_msg="m must sit at its fixed point without drive")
    np.testing.assert_allclose(float(h1[0]), float(h0[0]), rtol=1e-6, atol=0.0,
                               err_msg="h must sit at its fixed point without drive")
    np.testing.assert_allclose(float(n1[0]), float(n0[0]), rtol=1e-6, atol=0.0,
                               err_msg="n must sit at its fixed point without drive")


def test_simulate_hh_no_nan_under_drive_dt01():
    """Single driven cell over 600 ms at dt=0.1: finite trace, real spikes."""
    params = _one_cell_params()
    n_steps = 6000
    i_ext = np.full((n_steps, 1), 10.0, dtype=np.float32)
    out = simulate_hh(params, n_steps=n_steps, dt_ms=DT_MS,
                      receptor_e_rev=(0.0,), receptor_tau_r=(0.2,),
                      receptor_tau_d=(2.0,), receptor_slope=(5.0,),
                      receptor_vth=(-20.0,), I_ext=i_ext,
                      ou_key=jax.random.PRNGKey(0))
    v = np.asarray(out["V_mV"])[:, 0]
    assert np.all(np.isfinite(v)), "V trace must stay finite under drive"
    spikes = int(np.asarray(out["spikes"])[:, 0].sum())
    assert spikes > 0, "driven cell must spike (fixture must spike)"


def test_simulate_hh_noise_gain_one_reproduces_default():
    """Lane-4e residual X: ``noise_gain=1.0`` is bit-exactly the default."""
    kw0 = _two_cell_kwargs(ou_sigma=[0.03, 0.03])
    out0 = simulate_hh(**kw0)
    out1 = simulate_hh(**_two_cell_kwargs(ou_sigma=[0.03, 0.03],
                                          noise_gain=1.0))
    np.testing.assert_array_equal(np.asarray(out0["V_mV"]),
                                  np.asarray(out1["V_mV"]))


def test_simulate_hh_noise_gain_zero_silences_noise():
    """``noise_gain=0.0`` equals an all-zero sigma run (same key stream)."""
    out0 = simulate_hh(**_two_cell_kwargs(ou_sigma=[0.0, 0.0]))
    out1 = simulate_hh(**_two_cell_kwargs(ou_sigma=[0.03, 0.03],
                                          noise_gain=0.0))
    np.testing.assert_array_equal(np.asarray(out0["V_mV"]),
                                  np.asarray(out1["V_mV"]))
    assert float(np.asarray(out1["ou"]).max()) == 0.0


def test_simulate_hh_noise_gain_moves_realized_noise():
    """Doubling the gain doubles the realized OU state (same key)."""
    out1 = simulate_hh(**_two_cell_kwargs(ou_sigma=[0.03, 0.03],
                                          noise_gain=1.0))
    out2 = simulate_hh(**_two_cell_kwargs(ou_sigma=[0.03, 0.03],
                                          noise_gain=2.0))
    ou1 = np.asarray(out1["ou"])
    ou2 = np.asarray(out2["ou"])
    assert np.all(np.isfinite(ou2)), "gained OU state must stay finite"
    np.testing.assert_allclose(ou2, 2.0 * ou1, rtol=1e-5)


def test_simulate_hh_refuses_bad_noise_gain():
    for bad in (-1.0, float("nan"), float("inf"), "loud"):
        with pytest.raises(ValueError, match="noise_gain"):
            simulate_hh(**_two_cell_kwargs(ou_sigma=[0.03, 0.03],
                                           noise_gain=bad))


def test_hh_rate_coeffs_ad_and_float32_near_singularities():
    """``hh_gate_inf`` must have finite AD gradients and accurate float32 values at singularities."""
    from jaxfne.emitters_hh import hh_gate_inf

    # Singularities at vv=25 (v=-40 mV) and vv=10 (v=-55 mV), plus nearby points.
    vs = jnp.asarray([-55.0, -55.0 + 1e-4, -40.0, -40.0 + 1e-4], dtype=jnp.float32)
    for v_val in vs:
        grads = jax.grad(lambda x: sum(hh_gate_inf(x)))(v_val)
        assert np.isfinite(float(grads)), f"non-finite grad at v={float(v_val)}"

    # Sweep near v=-40 mV (u ~ 0 for alpha_m) in float32 against exact float64 Taylor limit.
    offsets = np.asarray([-1e-3, -1e-4, -1e-5, 0.0, 1e-5, 1e-4, 1e-3], dtype=np.float32)
    v32 = jnp.asarray(-40.0, dtype=jnp.float32) + jnp.asarray(offsets, dtype=jnp.float32)
    m32, _, _ = hh_gate_inf(v32)
    u64 = (25.0 - (np.asarray(v32, dtype=np.float64) + 65.0)) / 10.0
    u64_safe = np.where(np.abs(u64) < 1e-7, 1.0, u64)
    am64 = np.where(np.abs(u64) < 1e-7, 1.0 - 0.5 * u64, u64 / np.expm1(u64_safe))
    bm64 = 4.0 * np.exp(-(np.asarray(v32, dtype=np.float64) + 65.0) / 18.0)
    m64 = am64 / (am64 + bm64)
    np.testing.assert_allclose(np.asarray(m32), m64, rtol=1e-6, atol=0.0)


def test_exp_euler_gate_small_dt_over_tau_float32_accuracy():
    """``_exp_euler_gate`` preserves float32 accuracy at tiny dt/tau via expm1."""
    from jaxfne.emitters_hh import _exp_euler_gate

    x0 = jnp.asarray(0.2, dtype=jnp.float32)
    dt = jnp.asarray(1e-5, dtype=jnp.float32)
    alpha = jnp.asarray(0.7, dtype=jnp.float32)
    beta = jnp.asarray(0.3, dtype=jnp.float32)
    got = float(_exp_euler_gate(x0, dt, alpha, beta))
    tau64 = 1.0 / (0.7 + 0.3)
    x_inf64 = 0.7 * tau64
    want64 = 0.2 + (x_inf64 - 0.2) * (-np.expm1(-1e-5 / tau64))
    np.testing.assert_allclose(got, want64, rtol=1e-6, atol=1e-10)


def test_x_over_expm1_accuracy_ad_continuity_and_asymptotics():
    """Qualify _x_over_expm1 value, AD grad, boundary continuity, and asymptotics."""
    import math
    from jaxfne.emitters_hh import _x_over_expm1

    def _ref(x: float) -> tuple[float, float]:
        if abs(x) < 1e-12:
            return 1.0, -0.5
        exm1 = math.expm1(x)
        ex = math.exp(x)
        return x / exm1, (exm1 - x * ex) / (exm1 * exm1)

    g_fn = jax.grad(lambda z: _x_over_expm1(z))
    pts = [-20.0, -1.0, -1.01e-2, -9.9e-3, -1e-4, 0.0, 1e-4, 9.9e-3, 1.01e-2, 1.0, 15.0]
    for x in pts:
        rv, rg = _ref(x)
        v32 = float(_x_over_expm1(jnp.float32(x)))
        dv32 = float(g_fn(jnp.float32(x)))
        assert np.isfinite(v32) and np.isfinite(dv32)
        np.testing.assert_allclose(v32, rv, rtol=1e-6, atol=0.0, err_msg=f"f32 val x={x}")
        np.testing.assert_allclose(dv32, rg, rtol=1e-5, atol=1e-5, err_msg=f"f32 grad x={x}")

    # Continuity across |x| = 1e-2 boundary in float32
    for sign in (-1.0, 1.0):
        v_in = float(_x_over_expm1(jnp.float32(sign * (1e-2 - 1e-7))))
        v_out = float(_x_over_expm1(jnp.float32(sign * (1e-2 + 1e-7))))
        assert abs(v_out - v_in) < 1e-6

    # Asymptotic monotone decay for x > 20 and linear growth for x <= -20
    v25 = float(_x_over_expm1(jnp.float32(25.0)))
    v50 = float(_x_over_expm1(jnp.float32(50.0)))
    v100 = float(_x_over_expm1(jnp.float32(100.0)))
    v1e4 = float(_x_over_expm1(jnp.float32(1e4)))
    assert 0.0 <= v1e4 <= v100 < v50 < v25 < 1e-7
    for x_pos in (25.0, 50.0, 100.0, 1e4):
        dv = float(g_fn(jnp.float32(x_pos)))
        assert np.isfinite(dv) and dv <= 0.0
    v_neg100 = float(_x_over_expm1(jnp.float32(-100.0)))
    dv_neg100 = float(g_fn(jnp.float32(-100.0)))
    np.testing.assert_allclose(v_neg100, 100.0, rtol=1e-6)
    np.testing.assert_allclose(dv_neg100, -1.0, atol=1e-6)


def test_x_over_expm1_all_boundaries_precisions_and_ad():
    """Qualify _x_over_expm1 across all transition cutoffs, asymptotes, float32/float64, and AD."""
    import math
    import jaxfne.emitters_hh as ehh

    small_cut = float(getattr(ehh, "_X_OVER_EXPM1_SMALL", 2e-2))
    large_cut = float(getattr(ehh, "_X_OVER_EXPM1_LARGE", 20.0))

    def _ref(x: float) -> tuple[float, float]:
        if abs(x) < 1e-2:
            # Analytic series avoids float64 cancellation in (expm1(x) - x*exp(x))/exm1^2
            x2 = x * x
            val = 1.0 - 0.5 * x + x2 * (1.0 / 12.0 - x2 / 720.0 + (x2 * x2) / 30240.0)
            grad = -0.5 + x * (1.0 / 6.0 + x2 * (-1.0 / 180.0 + x2 / 5040.0))
            return val, grad
        if x > 700.0:
            return 0.0, 0.0
        exm1 = math.expm1(x)
        ex = math.exp(x)
        return x / exm1, (exm1 - x * ex) / (exm1 * exm1)

    g_fn = jax.grad(lambda z: ehh._x_over_expm1(z))

    # Include legacy 1e-2 / 2e-2 / 20.0 points AND dynamic transition cutoffs
    pts = [
        -20.0,
        -1.0,
        -0.1,
        -2.01e-2,
        -(2e-2 + 1e-6),
        -(2e-2 - 1e-6),
        -1.01e-2,
        -9.9e-3,
        -1e-4,
        0.0,
        1e-4,
        9.9e-3,
        1.01e-2,
        2e-2 - 1e-6,
        2e-2 + 1e-6,
        2.01e-2,
        0.1,
        1.0,
        15.0,
        -(small_cut + 1e-4),
        -(small_cut + 1e-6),
        -(small_cut - 1e-6),
        small_cut - 1e-6,
        small_cut + 1e-6,
        small_cut + 1e-4,
    ]
    for x in pts:
        rv, rg = _ref(x)
        v32 = float(ehh._x_over_expm1(jnp.float32(x)))
        dv32 = float(g_fn(jnp.float32(x)))
        assert np.isfinite(v32) and np.isfinite(dv32)
        np.testing.assert_allclose(v32, rv, rtol=1e-6, atol=0.0, err_msg=f"f32 val x={x}")
        np.testing.assert_allclose(dv32, rg, rtol=5e-6, atol=1e-6, err_msg=f"f32 grad x={x}")

    # Continuity across +/- small_cut in float32 (compare against true delta)
    for sign in (-1.0, 1.0):
        x_in = sign * (small_cut - 1e-6)
        x_out = sign * (small_cut + 1e-6)
        v_in = float(ehh._x_over_expm1(jnp.float32(x_in)))
        v_out = float(ehh._x_over_expm1(jnp.float32(x_out)))
        r_in, _ = _ref(x_in)
        r_out, _ = _ref(x_out)
        assert abs((v_out - v_in) - (r_out - r_in)) < 1e-6, (
            f"f32 jump at sign={sign} small_cut={small_cut}: {abs((v_out - v_in) - (r_out - r_in))}"
        )

    # No tie-kink in grad at 20.0 or large_cut in float32
    for x_b in (20.0 - 1e-5, 20.0, 20.0 + 1e-5, large_cut - 1e-5, large_cut, large_cut + 1e-5):
        rv, rg = _ref(x_b)
        v32 = float(ehh._x_over_expm1(jnp.float32(x_b)))
        dv32 = float(g_fn(jnp.float32(x_b)))
        assert np.isfinite(v32) and np.isfinite(dv32)
        np.testing.assert_allclose(v32, rv, rtol=1e-5, atol=1e-18, err_msg=f"f32 val boundary x={x_b}")
        np.testing.assert_allclose(dv32, rg, rtol=1e-5, atol=1e-18, err_msg=f"f32 grad boundary x={x_b}")

    # Extreme asymptotics
    for x_pos in (25.0, 50.0, 100.0, 1e4, 1e30):
        v32 = float(ehh._x_over_expm1(jnp.float32(x_pos)))
        dv32 = float(g_fn(jnp.float32(x_pos)))
        assert np.isfinite(v32) and np.isfinite(dv32) and 0.0 <= v32 and dv32 <= 0.0
    for x_neg in (-100.0, -1e4):
        np.testing.assert_allclose(float(ehh._x_over_expm1(jnp.float32(x_neg))), -x_neg, rtol=1e-6)
        np.testing.assert_allclose(float(g_fn(jnp.float32(x_neg))), -1.0, atol=1e-6)

    # Full float64 qualification across all boundaries
    with jax.enable_x64():
        g64_fn = jax.grad(lambda z: ehh._x_over_expm1(z))
        for x in pts + [20.0 - 1e-6, 20.0, 20.0 + 1e-6, large_cut - 1e-6, large_cut, large_cut + 1e-6]:
            rv, rg = _ref(x)
            v64 = float(ehh._x_over_expm1(jnp.float64(x)))
            dv64 = float(g64_fn(jnp.float64(x)))
            assert np.isfinite(v64) and np.isfinite(dv64)
            np.testing.assert_allclose(v64, rv, rtol=1e-14, atol=1e-18, err_msg=f"f64 val x={x}")
            np.testing.assert_allclose(dv64, rg, rtol=1e-13, atol=1e-18, err_msg=f"f64 grad x={x}")
        for sign in (-1.0, 1.0):
            x_in64 = sign * (small_cut - 1e-9)
            x_out64 = sign * (small_cut + 1e-9)
            v_in64 = float(ehh._x_over_expm1(jnp.float64(x_in64)))
            v_out64 = float(ehh._x_over_expm1(jnp.float64(x_out64)))
            r_in64, _ = _ref(x_in64)
            r_out64, _ = _ref(x_out64)
            assert abs((v_out64 - v_in64) - (r_out64 - r_in64)) < 1e-14


def _dense_hh_multi_v_ref(params, morph: HHMorphology, i_ext, n_steps: int, dt_ms: float):
    """Reference multi-compartment HH voltage trace using dense jnp.linalg.solve."""
    import jaxfne.emitters_hh as ehh

    mx = ehh._check_morphology(morph)
    C = mx["n_comp"]
    N = int(jnp.shape(params.gNa_mS_cm2)[0])
    dtype = jnp.asarray(params.gNa_mS_cm2).dtype
    cm_j = jnp.asarray(params.Cm_uF_cm2, dtype)
    gna_j = jnp.asarray(params.gNa_mS_cm2, dtype)
    gk_j = jnp.asarray(params.gK_mS_cm2, dtype)
    gl_j = jnp.asarray(params.gL_mS_cm2, dtype)
    ena_j = jnp.asarray(params.ENa_mV, dtype)
    ek_j = jnp.asarray(params.EK_mV, dtype)
    el_j = jnp.asarray(params.EL_mV, dtype)
    la = jnp.asarray(mx["link_child"], jnp.int32)
    lb = jnp.asarray(mx["link_parent"], jnp.int32)
    ax0 = jnp.asarray(mx["axial_base"][:, 0], dtype) / cm_j[:, None]
    ax1 = jnp.asarray(mx["axial_base"][:, 1], dtype) / cm_j[:, None]
    eye_c = jnp.eye(C, dtype=dtype)

    v = jnp.full((N, C), ehh.HH_V_REST_MV, dtype)
    m = jnp.full((N, C), 0.2, dtype)
    h = jnp.full((N, C), 0.2, dtype)
    n = jnp.full((N, C), 0.2, dtype)
    i_t = jnp.zeros((N, C), dtype).at[:, 0].set(jnp.asarray(i_ext, dtype))

    def step(carry, _):
        v_c, m_c, h_c, n_c = carry
        am, bm, ah, bh, an, bn = ehh._hh_rate_coeffs(v_c)
        m_c = ehh._exp_euler_gate(m_c, dt_ms, am, bm)
        h_c = ehh._exp_euler_gate(h_c, dt_ms, ah, bh)
        n_c = ehh._exp_euler_gate(n_c, dt_ms, an, bn)
        g_na = gna_j[:, None] * m_c ** 3 * h_c
        g_k = gk_j[:, None] * n_c ** 4
        g_l = gl_j[:, None] * jnp.ones((N, C), dtype)
        g_tot = g_na + g_k + g_l
        cm_c = cm_j[:, None]
        c_tot = g_na * ena_j[:, None] + g_k * ek_j[:, None] + g_l * el_j[:, None] + i_t
        diag = 1.0 + dt_ms * g_tot / cm_c
        diag = diag.at[:, la].add(dt_ms * ax0)
        diag = diag.at[:, lb].add(dt_ms * ax1)
        mat = eye_c[None, :, :] * diag[:, :, None]
        mat = mat.at[:, la, lb].add(-dt_ms * ax0)
        mat = mat.at[:, lb, la].add(-dt_ms * ax1)
        rhs = v_c + dt_ms * c_tot / cm_c
        v_new = jnp.linalg.solve(mat, rhs[..., None]).squeeze(-1)
        return (v_new, m_c, h_c, n_c), v_new

    _, vs = jax.lax.scan(step, (v, m, h, n), None, length=n_steps)
    return vs


def test_simulate_hh_multi_hines_branched_tree_parity_and_grad():
    C = 16
    parents = tuple([-1] + [(k - 1) // 2 for k in range(1, C)])
    lengths = tuple(12.0 + 3.0 * (k % 4) for k in range(C))
    radii = tuple(1.0 + 0.25 * (k % 3) for k in range(C))
    morph = HHMorphology(parents=parents, length_um=lengths, radius_um=radii, ra_ohmcm=3500.0)

    with jax.enable_x64():
        params64 = make_hh_params(["E", "Ig", "E"])
        i_ext64 = jnp.asarray([12.0, 4.0, 0.0], dtype=jnp.float64)
        out64 = simulate_hh(params64, n_steps=40, dt_ms=0.05, morphology=morph, I_ext=i_ext64, record_v=True)
        ref64 = _dense_hh_multi_v_ref(params64, morph, i_ext64, n_steps=40, dt_ms=0.05)
        np.testing.assert_allclose(np.asarray(out64["V_mV"]), np.asarray(ref64), rtol=1e-12, atol=1e-12)

        def loss_fn(i_vec):
            res = simulate_hh(params64, n_steps=20, dt_ms=0.05, morphology=morph, I_ext=i_vec, record_v=True)
            return jnp.mean(res["V_mV"][-1])

        grad_ad = np.asarray(jax.grad(loss_fn)(i_ext64))
        assert np.all(np.isfinite(grad_ad))
        eps = 1e-6
        for idx in range(3):
            ei = np.zeros(3)
            ei[idx] = eps
            fd = float(loss_fn(i_ext64 + ei) - loss_fn(i_ext64 - ei)) / (2 * eps)
            np.testing.assert_allclose(grad_ad[idx], fd, rtol=1e-5, atol=1e-7)

    params32 = make_hh_params(["E", "Ig", "E"])
    i_ext32 = jnp.asarray([12.0, 4.0, 0.0], dtype=jnp.float32)
    out32 = simulate_hh(params32, n_steps=40, dt_ms=0.05, morphology=morph, I_ext=i_ext32, record_v=True)
    ref32 = _dense_hh_multi_v_ref(params32, morph, i_ext32, n_steps=40, dt_ms=0.05)
    np.testing.assert_allclose(np.asarray(out32["V_mV"]), np.asarray(ref32), rtol=1e-4, atol=1e-4)


def test_simulate_hh_multi_hines_deep_chain_parity():
    C = 20
    parents = tuple([-1] + list(range(C - 1)))
    morph = HHMorphology(
        parents=parents,
        length_um=(15.0,) * C,
        radius_um=(1.2,) * C,
        ra_ohmcm=4000.0,
    )
    with jax.enable_x64():
        params64 = make_hh_params(["E", "Ig"])
        i_ext64 = jnp.asarray([10.0, 2.0], dtype=jnp.float64)
        out64 = simulate_hh(params64, n_steps=20, dt_ms=0.05, morphology=morph, I_ext=i_ext64, record_v=True)
        ref64 = _dense_hh_multi_v_ref(params64, morph, i_ext64, n_steps=20, dt_ms=0.05)
        np.testing.assert_allclose(np.asarray(out64["V_mV"]), np.asarray(ref64), rtol=1e-12, atol=1e-12)


def test_simulate_hh_multi_i_ext_nA_grad_parity():
    C = 6
    morph = HHMorphology(
        parents=(-1, 0, 0, 1, 1, 2),
        length_um=(15.0,) * C,
        radius_um=(1.2,) * C,
        ra_ohmcm=3500.0,
    )
    with jax.enable_x64():
        params64 = make_hh_params(["E", "Ig"])
        i_na = jnp.asarray([0.05, 0.01], dtype=jnp.float64)

        def loss_fn(cur_na):
            out = simulate_hh(
                params64,
                n_steps=15,
                dt_ms=0.05,
                morphology=morph,
                I_ext_nA=cur_na,
                record_v=True,
            )
            return jnp.mean(out["V_mV"][-1])

        g_ad = np.asarray(jax.grad(loss_fn)(i_na), dtype=np.float64)
        assert np.all(np.isfinite(g_ad)) and np.any(g_ad != 0.0)
        eps = 1e-7
        for idx in range(2):
            ei = np.zeros(2)
            ei[idx] = eps
            fd = float(loss_fn(i_na + ei) - loss_fn(i_na - ei)) / (2 * eps)
            np.testing.assert_allclose(g_ad[idx], fd, rtol=1e-5, atol=1e-7)
