"""Analytical oracle for Block D-HybridAD:
1. Sub-step threshold-crossing ISI accuracy: O(dt^2) vs O(dt) on grid.
2. Exact spike-time derivative dT/dI via jax.grad (zero surrogate sigmoid!).
3. Checkpointed simulate_adex(..., checkpoint_every=K) matches uncheckpointed forward,
   jax.grad, and forward-mode jax.jacfwd (and integrates cleanly with fisher_report).
4. Unified spike-derivative width identity: _surrogate_sigmoid_width_mV(dx, w) matches
   emitters.spike_sigmoid_beta(dx, 1/w) and multiscale.mechanisms._spike_indicator.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from jaxfne._exp_integrators import _surrogate_sigmoid_width_mV
from jaxfne.analysis.fisher_design import fisher_report
from jaxfne.emitters import spike_sigmoid_beta
from jaxfne.emitters_adex import adex_step, make_adex_params, simulate_adex
from jaxfne.multiscale.mechanisms import _spike_indicator


def _make_lif_adex(fdtype):
    p = make_adex_params(["E"])
    return p._replace(
        C_pF=jnp.array([200.0], dtype=fdtype),
        gL_nS=jnp.array([10.0], dtype=fdtype),
        EL_mV=jnp.array([-70.0], dtype=fdtype),
        VT_mV=jnp.array([-50.0], dtype=fdtype),
        Vpeak_mV=jnp.array([-50.0], dtype=fdtype),
        Vreset_mV=jnp.array([-70.0], dtype=fdtype),
        Delta_mV=jnp.array([0.0], dtype=fdtype),
        a_nS=jnp.array([0.0], dtype=fdtype),
        b_pA=jnp.array([0.0], dtype=fdtype),
        tauw_ms=jnp.array([100.0], dtype=fdtype),
        Tref_ms=jnp.array([0.0], dtype=fdtype),
    )


def _exact_lif_first_spike_ms(I_pA: float, C: float = 200.0, gL: float = 10.0, EL: float = -70.0, Vth: float = -50.0) -> float:
    tau = C / gL
    v_inf = EL + I_pA / gL
    return tau * math.log((v_inf - EL) / (v_inf - Vth))


def test_substep_event_time_second_order_accuracy_and_exact_grad():
    """Sub-step crossing gives O(dt^2) spike-time accuracy and exact analytic dT/dI via jax.grad."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    p = _make_lif_adex(fdtype)
    I_val = 300.0
    t_exact = _exact_lif_first_spike_ms(I_val)
    # Exact dT/dI = -tau * (1/gL) / (v_inf - Vth)
    tau = 200.0 / 10.0
    v_inf = -70.0 + I_val / 10.0
    dt_di_exact = -tau * (1.0 / 10.0) / (v_inf - (-50.0)) + tau * (1.0 / 10.0) / (v_inf - (-70.0))

    errs_sub = []
    errs_grid = []
    for dt_ms in (1.0, 0.25):
        n_steps = int(math.ceil((t_exact + 5.0) / dt_ms))
        v = jnp.array([-70.0], dtype=fdtype)
        w = jnp.array([0.0], dtype=fdtype)
        ref = jnp.array([0], dtype=jnp.int32)
        iv = jnp.array([I_val], dtype=fdtype)
        t_sub = t_grid = None
        for k in range(n_steps):
            (v, w, ref), spk, delta = adex_step(
                (v, w, ref), iv, p, dt_ms, integrator="exp", substep_events=True, return_crossing_dt=True
            )
            if bool(spk[0]):
                t_sub = k * dt_ms + float(delta[0])
                t_grid = (k + 1) * dt_ms
                break
        assert t_sub is not None and t_grid is not None
        errs_sub.append(abs(t_sub - t_exact))
        errs_grid.append(abs(t_grid - t_exact))

    assert errs_sub[-1] < errs_grid[-1], f"substep {errs_sub[-1]:.4e} should beat grid {errs_grid[-1]:.4e}"
    # Sub-step crossing error is O(theta*(1-theta)*dt^2); verify sub-millisecond accuracy & >>10x beat vs grid at dt=1.0
    assert errs_sub[0] < 0.05 * errs_grid[0], f"substep {errs_sub[0]:.4e} vs grid {errs_grid[0]:.4e}"
    assert errs_sub[1] < 0.05 * errs_grid[1], f"substep {errs_sub[1]:.4e} vs grid {errs_grid[1]:.4e}"

    # Differentiate through exact crossing offset at the spiking step (zero surrogate sigmoid!)
    dt_grad = 0.1
    n_pre = int(math.floor(t_exact / dt_grad))

    def _first_spike_time(I_scalar):
        v = jnp.array([-70.0], dtype=fdtype)
        w = jnp.array([0.0], dtype=fdtype)
        ref = jnp.array([0], dtype=jnp.int32)
        iv = jnp.array([I_scalar], dtype=fdtype)
        for _ in range(n_pre):
            (v, w, ref), _ = adex_step((v, w, ref), iv, p, dt_grad, integrator="exp")
        _, _, delta = adex_step((v, w, ref), iv, p, dt_grad, integrator="exp", substep_events=True, return_crossing_dt=True)
        return n_pre * dt_grad + delta[0]

    got_grad = float(jax.grad(_first_spike_time)(jnp.asarray(I_val, dtype=fdtype)))
    assert abs(got_grad - dt_di_exact) / abs(dt_di_exact) < 0.05, f"got={got_grad:.5f}, exact={dt_di_exact:.5f}"


def test_simulate_adex_checkpointed_matches_forward_grad_jacfwd_and_fisher():
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    p = _make_lif_adex(fdtype)
    # Use soft subthreshold membrane mean so gradient is well-defined without surrogate
    def _obs(i_vec):
        out = simulate_adex(
            p, n_steps=50, dt_ms=0.2, decay="exp", I_ext_pA=i_vec, checkpoint_every=None
        )
        return jnp.atleast_1d(out["V"][0])

    def _obs_ckpt(i_vec):
        out = simulate_adex(
            p, n_steps=50, dt_ms=0.2, decay="exp", I_ext_pA=i_vec, checkpoint_every=10
        )
        return jnp.atleast_1d(out["V"][0])

    i0 = jnp.array([150.0], dtype=fdtype)
    v_ref = float(_obs(i0)[0])
    v_chk = float(_obs_ckpt(i0)[0])
    assert abs(v_ref - v_chk) < (1e-12 if jax.config.jax_enable_x64 else 1e-5)

    g_ref = float(jax.grad(lambda x: _obs(x)[0])(i0)[0])
    g_chk = float(jax.grad(lambda x: _obs_ckpt(x)[0])(i0)[0])
    jf_chk = float(jax.jacfwd(_obs_ckpt)(i0)[0, 0])
    tol = 1e-5
    assert abs(g_ref - g_chk) / max(abs(g_ref), 1e-12) < tol
    assert abs(g_ref - jf_chk) / max(abs(g_ref), 1e-12) < tol

    # Clean compatibility with fisher_report
    rep = fisher_report([_obs_ckpt], i0, noise_sigma=0.5)
    assert rep.rank == 1 and rep.condition == 1.0


def test_unified_surrogate_width_equivalence():
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    width = 2.5
    for dx_val in (-3.0, -0.5, 0.0, 1.2):
        dx = jnp.asarray(dx_val, dtype=fdtype)
        _, g_uni = jax.jvp(lambda z: _surrogate_sigmoid_width_mV(z, jnp.asarray(width, dtype=fdtype)), (dx,), (jnp.ones_like(dx),))
        _, g_beta = jax.jvp(lambda z: spike_sigmoid_beta(z, jnp.asarray(1.0 / width, dtype=fdtype)), (dx,), (jnp.ones_like(dx),))
        _, g_mech = jax.jvp(lambda z: _spike_indicator(z, 0.0, "ste", width), (dx,), (jnp.ones_like(dx),))
        tol = 1e-12 if jax.config.jax_enable_x64 else 1e-6
        assert abs(float(g_uni) - float(g_beta)) < tol
        assert abs(float(g_uni) - float(g_mech)) < tol


def test_combined_exp_and_substep_post_reset_refractory_and_grad_convergence():
    """Combined integrator='exp' + substep_events=True matches fine reference on post-reset (V, w)
    for both Tref_ms=0.0 and Tref_ms=2.0, and yields finite converging d(V, w)/dI."""
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    base_p = _make_lif_adex(fdtype)
    for tref_ms in (0.0, 2.0):
        p = base_p._replace(
            a_nS=jnp.array([4.0], dtype=fdtype),
            b_pA=jnp.array([50.0], dtype=fdtype),
            tauw_ms=jnp.array([100.0], dtype=fdtype),
            Tref_ms=jnp.array([tref_ms], dtype=fdtype),
        )
        # Start just below threshold so cell spikes inside every tested dt_ms
        v0 = jnp.array([-50.5], dtype=fdtype)
        w0 = jnp.array([10.0], dtype=fdtype)
        ref0 = jnp.array([0], dtype=jnp.int32)
        I_val = 400.0
        t_end = 1.0

        # Fine reference at dt=0.005 ms
        dt_ref = 0.005
        n_ref = int(round(t_end / dt_ref))
        st_ref = (v0, w0, ref0)
        iv = jnp.array([I_val], dtype=fdtype)
        for _ in range(n_ref):
            st_ref, _ = adex_step(st_ref, iv, p, dt_ref, integrator="exp", substep_events=True)
        v_ref, w_ref = float(st_ref[0][0]), float(st_ref[1][0])

        errs_v_exp = []
        errs_w_exp = []
        grads_w = []
        for dt_ms in (0.5, 0.25, 0.1):
            n_s = int(round(t_end / dt_ms))

            def _sim(i_scalar, *, integ="exp"):
                st = (v0, w0, ref0)
                iv_s = jnp.atleast_1d(i_scalar)
                for _ in range(n_s):
                    st, _ = adex_step(st, iv_s, p, dt_ms, integrator=integ, substep_events=True)
                return st[0][0], st[1][0]

            ve, we = _sim(jnp.asarray(I_val, dtype=fdtype), integ="exp")
            errs_v_exp.append(abs(float(ve) - v_ref))
            errs_w_exp.append(abs(float(we) - w_ref))
            gw = float(jax.grad(lambda x: _sim(x, integ="exp")[1])(jnp.asarray(I_val, dtype=fdtype)))
            assert math.isfinite(gw), f"tref={tref_ms}, dt={dt_ms}: non-finite dw/dI={gw}"
            grads_w.append(gw)

        if tref_ms > 0.0:
            assert max(errs_v_exp) == 0.0, f"Refractory cell must stay clamped at Vreset: {errs_v_exp}"
        else:
            assert errs_v_exp[-1] < 0.05, f"Free post-reset V error too large: {errs_v_exp}"
        assert errs_w_exp[-1] < 0.2, f"Post-reset w error too large: {errs_w_exp}"
        assert abs(grads_w[-1] - grads_w[-2]) < 0.5, f"dw/dI failed to converge: {grads_w}"


def test_substep_events_refuses_a_refractory_time_shorter_than_the_step():
    """With 0 < Tref_ms < dt_ms a spiking cell stays clamped for the rest of its step, so the next
    spike comes late (Tref 0.3 ms, dt 1 ms: ISI 9.0 ms against 8.4 ms at a 0.005 ms step). The
    option refuses concrete values by name; traced values pass; Tref == 0 and Tref >= dt run."""
    import pytest

    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    base = _make_lif_adex(fdtype)
    st = (jnp.array([-50.5], dtype=fdtype), jnp.array([0.0], dtype=fdtype), jnp.array([0], dtype=jnp.int32))
    iv = jnp.array([600.0], dtype=fdtype)

    def run(tref, dt_ms=1.0):
        p = base._replace(Tref_ms=jnp.array([tref], dtype=fdtype))
        return adex_step(st, iv, p, dt_ms, integrator="exp", substep_events=True)

    for bad in (0.3, 0.99):
        with pytest.raises(ValueError, match=r"substep_events.*Tref_ms"):
            run(bad)
    # Control: a refusal that fires for every value would hide a broken condition.
    for ok in (0.0, 1.0, 2.0):
        _, spk = run(ok)
        assert bool(spk[0])
    # Tref == dt is valid at every step size: float32(0.7) and float32(0.9) lie just below 0.7 and 0.9.
    for same in (0.1, 0.7, 0.9):
        run(same, dt_ms=same)
    # Without the option the same cell is not refused.
    adex_step(st, iv, base._replace(Tref_ms=jnp.array([0.3], dtype=fdtype)), 1.0)
    # A traced Tref_ms cannot be checked and passes.
    traced = jax.jit(
        lambda t: adex_step(st, iv, base._replace(Tref_ms=t), 1.0, integrator="exp", substep_events=True)[1]
    )
    assert bool(traced(jnp.array([0.3], dtype=fdtype))[0])


def _two_cell_step(tref, dt_ms):
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    p = make_adex_params(["E", "E"])._replace(Tref_ms=jnp.asarray(tref, dtype=fdtype))
    st = (jnp.full((2,), -50.5, dtype=fdtype), jnp.zeros((2,), dtype=fdtype), jnp.zeros((2,), dtype=jnp.int32))
    iv = jnp.full((2,), 600.0, dtype=fdtype)
    return adex_step(st, iv, p, dt_ms, integrator="exp", substep_events=True)


def test_substep_events_refusal_checks_every_cell_against_every_step():
    import pytest

    refused = [
        ([0.0, 0.5], 1.0),  # a mixed population: one short cell is enough
        ([2.0, 0.5], 1.0),  # the short cell is the second one
        ([0.05, 0.05], 0.1),  # the margin is relative to dt_ms, not dt_ms squared
        ([0.3, 0.3], jnp.array([1.0, 1.0])),  # a per-cell step array
        ([2.0, 0.3], jnp.array([1.0, 1.0])),
        ([1.0, 1.0], jnp.array([1.0, 2.0])),  # short only against the step of the second cell
    ]
    for tref, dt_ms in refused:
        with pytest.raises(ValueError, match=r"substep_events.*Tref_ms"):
            _two_cell_step(tref, dt_ms)
    for tref, dt_ms in (([0.0, 2.0], 1.0), ([1.0, 2.0], 1.0), ([0.0, 0.0], jnp.array([1.0, 2.0])), ([2.0, 2.0], jnp.array([1.0, 2.0]))):
        _two_cell_step(tref, dt_ms)
    # Tref equal to dt passes at the float32 rounding of the value.
    _two_cell_step([0.7, 0.7], 0.7)
    # A traced dt_ms is not checked.
    fdtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    # (the parameters are built outside the jitted function, so Tref_ms itself is concrete)
    p = make_adex_params(["E", "E"])._replace(Tref_ms=jnp.asarray([0.3, 0.3], dtype=fdtype))
    st = (jnp.full((2,), -50.5, dtype=fdtype), jnp.zeros((2,), dtype=fdtype), jnp.zeros((2,), dtype=jnp.int32))
    iv = jnp.full((2,), 600.0, dtype=fdtype)
    jitted = jax.jit(lambda dt: adex_step(st, iv, p, dt, integrator="exp", substep_events=True)[1])
    assert jitted(jnp.asarray(1.0, dtype=fdtype)).shape == (2,)
