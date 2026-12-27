"""Red-first adversarial regression tests for P0 numerical reliability defects B1-B8."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne
from jaxfne.emitters_lif import (
    _safe_int_dot_sum,
    poisson_bg_conductance_step,
)
from jaxfne.hdp_rule import HDPRuleContext, get_hdp_rule
import jaxfne.hdp_rules_pkpd  # noqa: F401
from jaxfne.hdp_rules_multiscale import register_macro_bridge_rule
from jaxfne.multiscale.mechanisms import CustomPopulationSpec
from jaxfne.multiscale.pkpd import hill_occupancy
from jaxfne.optim.agsdr import agsdr_optax_transform
from jaxfne.optim.core import _run_optax_clipped_loop


def test_b1_run_optax_clipped_loop_matches_best_theta_and_best_loss() -> None:
    """B1: Under an overshooting LR, best_loss MUST equal loss_fn(best_theta) exactly."""
    optax = pytest.importorskip("optax")
    def loss_fn(th: jax.Array) -> jax.Array:
        return jnp.sum((th - jnp.array([1.0, 1.0], dtype=th.dtype)) ** 2)

    init_th = jnp.array([0.8, 0.8], dtype=jnp.float32)
    # Huge learning rate forces immediate overshoot from 0.8 past 1.0 to clip bound
    tx = optax.sgd(learning_rate=10.0)
    best_th, best_loss, hist, _ = _run_optax_clipped_loop(
        loss_fn=loss_fn,
        init_theta=init_th,
        lo=jnp.array([-5.0, -5.0], dtype=jnp.float32),
        hi=jnp.array([5.0, 5.0], dtype=jnp.float32),
        tx=tx,
        n_steps=4,
        scalar=False,
    )
    true_best_loss = float(loss_fn(jnp.asarray(best_th, dtype=jnp.float32)))
    assert abs(true_best_loss - best_loss) < 1e-6, f"best_loss={best_loss} != loss(best_theta)={true_best_loss}"
    assert best_loss <= float(loss_fn(init_th)) + 1e-7
    # Every history entry must also pair theta with its own loss
    for row in hist:
        r_loss = float(loss_fn(jnp.asarray(row["theta"], dtype=jnp.float32)))
        assert abs(r_loss - row["loss"]) < 1e-5, f"step {row['step']}: hist loss={row['loss']} != loss(theta)={r_loss}"


def test_b2_tune_source_scale_optax_accepts_optax_adamw() -> None:
    """B2: _tune_source_scale_optax passes params=scale_cur so optax_adamw works and matches best_loss."""
    pytest.importorskip("optax")
    cfg = (
        jaxfne.configuration()
        .network(n=20, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    model = jaxfne.construct(cfg)
    sim = jaxfne.simulation(duration_ms=20.0, dt_ms=0.1, seed=0)
    baseline = model.simulate(sim)
    target = float(abs(baseline.field.source_proxy).mean()) * 2.0
    objective = jaxfne.objective().loss("hit_target", metric="source_proxy_abs_mean", target=target)
    from jaxfne.optim import optax_adamw
    optimizer = optax_adamw(learning_rate=0.05, weight_decay=0.01, differentiability_status="declared_surrogate")
    res = model.tune(objectives=objective, optimizer=optimizer, simulation=sim, steps=10)
    assert res.summary["tuning_status"] == "differentiable_source_scale_loop_v0.1"
    assert math.isfinite(res.best_score)
    assert res.history[-1]["loss"] < res.history[0]["loss"]
    # Verify exact B1 correspondence between best_score and re-evaluated best_scale
    raw_proxy = baseline.field.source_proxy
    expected_best = float((res.best_parameters["source_scale"] * abs(raw_proxy).mean() - target) ** 2)
    assert abs(expected_best - res.best_score) <= 1e-5 * max(1.0, abs(res.best_score))


@pytest.mark.x64
def test_b3_x64_no_float32_truncation_in_optim_and_agsdr() -> None:
    """B3: Under x64=True, _run_optax_clipped_loop and agsdr_optax_transform preserve float64 precision."""
    optax = pytest.importorskip("optax")
    alpha_exact = 1.0 / 3.0
    tx = agsdr_optax_transform(optax.sgd(1.0), mode="static_gsdr", static_alpha=alpha_exact)
    params = jnp.array([1.0], dtype=jnp.float64)
    g_s = jnp.array([1.0], dtype=jnp.float64)
    g_r = jnp.array([0.0], dtype=jnp.float64)
    st = tx.init(params)
    _, st = tx.update(g_s, st, params, aux_updates=g_r)
    assert st.cached_alpha.dtype == jnp.float64
    assert abs(float(st.cached_alpha) - alpha_exact) < 1e-14, f"float32 truncation: {float(st.cached_alpha)!r}"

    # Verify _run_optax_clipped_loop preserves float64 gradient precision
    def loss_fn(th: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum((th - jnp.array([1.0 + 1e-10, 2.0 - 1e-10], dtype=jnp.float64)) ** 2)

    init_th = jnp.array([1.0, 2.0], dtype=jnp.float64)
    best_th, best_loss, hist, _ = _run_optax_clipped_loop(
        loss_fn=loss_fn,
        init_theta=init_th,
        lo=jnp.array([-5.0, -5.0], dtype=jnp.float64),
        hi=jnp.array([5.0, 5.0], dtype=jnp.float64),
        tx=optax.sgd(1.0),
        n_steps=2,
        scalar=False,
    )
    assert hist[0]["grad_norm"] > 0.0
    assert abs(best_th[0] - (1.0 + 1e-10)) < 1e-14
    assert best_loss < 1e-28


def test_b4_hill_occupancy_autodiff_at_zero_for_all_hill_n() -> None:
    """B4: Distinguish exact analytical, regularized, and surrogate-zero Hill derivatives."""
    # Invalid option validation
    with pytest.raises(ValueError):
        hill_occupancy(jnp.asarray(0.5), 1.5, 1.0, grad_mode="unknown")
    with pytest.raises(ValueError):
        hill_occupancy(jnp.asarray(0.5), 1.5, 1.0, grad_mode="regularized", c_eps=0.0)
    with pytest.raises(ValueError):
        hill_occupancy(jnp.asarray(0.5), 1.5, 1.0, grad_mode="exact", c_eps=1e-4)

    # 1. Exact analytical partials at c > 0 across (n = 0.5, 1.0, 2.0) and all 4 arguments
    c_val, ec_val, em_val = 0.4, 1.5, 2.5
    for n_val in (0.5, 1.0, 2.0):
        c_t = jnp.asarray(c_val, dtype=jnp.float32)
        ec_t = jnp.asarray(ec_val, dtype=jnp.float32)
        n_t = jnp.asarray(n_val, dtype=jnp.float32)
        em_t = jnp.asarray(em_val, dtype=jnp.float32)
        g_c, g_ec, g_n, g_em = jax.grad(
            lambda c, ec, n, em: hill_occupancy(c, ec, n, em, grad_mode="exact"),
            argnums=(0, 1, 2, 3),
        )(c_t, ec_t, n_t, em_t)
        c_p = c_val ** n_val
        ec_p = ec_val ** n_val
        d2 = (ec_p + c_p) ** 2
        assert abs(float(g_c) - (em_val * n_val * ec_p * (c_val ** (n_val - 1.0)) / d2)) < 1e-5
        assert abs(float(g_ec) - (-em_val * n_val * c_p * (ec_val ** (n_val - 1.0)) / d2)) < 1e-5
        assert abs(float(g_n) - (em_val * c_p * ec_p * (math.log(c_val) - math.log(ec_val)) / d2)) < 1e-5
        assert abs(float(g_em) - (c_p / (ec_p + c_p))) < 1e-5

    # 2. Exact mode at c == 0: ec/n/e_max partials are 0 (no NaN); d/dc(0+) reflects true math
    for n_val in (0.5, 1.0, 2.0):
        g_ec, g_n, g_em = jax.grad(
            lambda c, ec, n, em: hill_occupancy(c, ec, n, em, grad_mode="exact"),
            argnums=(1, 2, 3),
        )(
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(1.5, dtype=jnp.float32),
            jnp.asarray(n_val, dtype=jnp.float32),
            jnp.asarray(2.0, dtype=jnp.float32),
        )
        assert float(g_ec) == 0.0 and float(g_n) == 0.0 and float(g_em) == 0.0

    g_c_exact_half = float(
        jax.grad(lambda c: hill_occupancy(c, 1.5, 0.5, 2.0, grad_mode="exact"))(jnp.asarray(0.0, dtype=jnp.float32))
    )
    g_c_exact_one = float(
        jax.grad(lambda c: hill_occupancy(c, 2.0, 1.0, 3.0, grad_mode="exact"))(jnp.asarray(0.0, dtype=jnp.float32))
    )
    g_c_exact_two = float(
        jax.grad(lambda c: hill_occupancy(c, 1.5, 2.0, 2.0, grad_mode="exact"))(jnp.asarray(0.0, dtype=jnp.float32))
    )
    assert math.isinf(g_c_exact_half) and g_c_exact_half > 0.0
    assert abs(g_c_exact_one - 1.5) < 1e-6  # e_max / ec50 = 3.0 / 2.0
    assert g_c_exact_two == 0.0

    # 3. Regularized mode: f(0) == 0 and finite d/dc(0+) matches analytical formula & right FD
    eps = 1e-3
    f0_reg = float(hill_occupancy(jnp.asarray(0.0, dtype=jnp.float32), 1.5, 0.5, 2.0, grad_mode="regularized", c_eps=eps))
    assert f0_reg == 0.0
    g_reg_0 = float(
        jax.grad(lambda c: hill_occupancy(c, 1.5, 0.5, 2.0, grad_mode="regularized", c_eps=eps))(
            jnp.asarray(0.0, dtype=jnp.float32)
        )
    )
    exp_reg_0 = 2.0 * 0.5 * (eps ** -0.5) / (1.5 ** 0.5)
    assert math.isfinite(g_reg_0) and abs(g_reg_0 - exp_reg_0) / exp_reg_0 < 1e-5
    h = 1e-5
    fd_reg_0 = (
        float(hill_occupancy(jnp.asarray(h, dtype=jnp.float32), 1.5, 0.5, 2.0, grad_mode="regularized", c_eps=eps))
        - f0_reg
    ) / h
    assert abs(g_reg_0 - fd_reg_0) / exp_reg_0 < 5e-3

    # 4. Surrogate-zero mode: exact forward, exact n==1 and n==2, explicit 0.0 surrogate at n==0.5 cusp
    assert float(hill_occupancy(jnp.asarray(0.0), 1.5, 0.5, grad_mode="surrogate_zero")) == 0.0
    assert float(
        jax.grad(lambda c: hill_occupancy(c, 1.5, 0.5, 2.0, grad_mode="surrogate_zero"))(
            jnp.asarray(0.0, dtype=jnp.float32)
        )
    ) == 0.0
    assert abs(
        float(
            jax.grad(lambda c: hill_occupancy(c, 2.0, 1.0, 3.0, grad_mode="surrogate_zero"))(
                jnp.asarray(0.0, dtype=jnp.float32)
            )
        )
        - 1.5
    ) < 1e-6
    assert float(
        jax.grad(lambda c: hill_occupancy(c, 1.5, 2.0, 2.0, grad_mode="surrogate_zero"))(
            jnp.asarray(0.0, dtype=jnp.float32)
        )
    ) == 0.0


def test_b5_safe_int_dot_sum_exact_eager_and_jit_saturation() -> None:
    """B5: Exact 64-bit overflow detection; JIT returns fail-closed sentinel -1 (never silent 2^31-1)."""
    from jaxfne.emitters_lif import (
        count_outgoing_synaptic_events,
        count_outgoing_synaptic_events_edgelist,
    )

    if jax.config.jax_enable_x64:
        res, ovf = _safe_int_dot_sum(
            jnp.array([2**31], dtype=jnp.int64),
            jnp.array([1], dtype=jnp.int64),
            return_overflow=True,
        )
        assert int(res) == 2**31 and not bool(ovf)
        return

    jit_fn = jax.jit(_safe_int_dot_sum)
    jit_ovf_fn = jax.jit(lambda s, d: _safe_int_dot_sum(s, d, return_overflow=True))

    # Exact int32 max (2**31 - 1) succeeds in BOTH eager and JIT with NO float32 rounding gap!
    s_max = jnp.array([2**31 - 1], dtype=jnp.int32)
    d_one = jnp.array([1], dtype=jnp.int32)
    assert int(_safe_int_dot_sum(s_max, d_one)) == 2**31 - 1
    assert int(jit_fn(s_max, d_one)) == 2**31 - 1
    c_max, ovf_max = jit_ovf_fn(s_max, d_one)
    assert int(c_max) == 2**31 - 1 and not bool(ovf_max)

    # Exact int32 max + 1 (2**31): OverflowError eager, fail-closed sentinel -1 under JIT
    s_ovf = jnp.array([2**30, 2**30], dtype=jnp.int32)
    d_ovf = jnp.array([1, 1], dtype=jnp.int32)
    with pytest.raises(OverflowError):
        _safe_int_dot_sum(s_ovf, d_ovf)
    sent = int(jit_fn(s_ovf, d_ovf))
    assert sent == -1, f"Expected fail-closed sentinel -1, got {sent}"
    c_e, ovf_e = _safe_int_dot_sum(s_ovf, d_ovf, return_overflow=True)
    c_j, ovf_j = jit_ovf_fn(s_ovf, d_ovf)
    assert int(c_e) == -1 and bool(ovf_e) is True
    assert int(c_j) == -1 and bool(ovf_j) is True

    # Verify both public wrappers honor return_overflow=True and JIT sentinel consistency
    spk_ok = jnp.array([1, 1], dtype=jnp.int32)
    w_ok = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    ep_ok = jnp.array([0, 1], dtype=jnp.int32)
    cd, od = jax.jit(lambda s, w: count_outgoing_synaptic_events(s, w, return_overflow=True))(spk_ok, w_ok)
    ce, oe = jax.jit(lambda s, ep: count_outgoing_synaptic_events_edgelist(s, ep, n_pre=2, return_overflow=True))(
        spk_ok, ep_ok
    )
    assert int(cd) == 2 and not bool(od)
    assert int(ce) == 2 and not bool(oe)

    # Sticky >= 2^64 overflow bit: 5 terms of (2^31 - 1)^2 exceed 2^64
    s_huge = jnp.full((5,), 2**31 - 1, dtype=jnp.int32)
    d_huge = jnp.full((5,), 2**31 - 1, dtype=jnp.int32)
    with pytest.raises(OverflowError, match="2\\^64"):
        _safe_int_dot_sum(s_huge, d_huge)
    ch, oh = jit_ovf_fn(s_huge, d_huge)
    assert int(ch) == -1 and bool(oh) is True

    # Negative input guard: ValueError eager, fail-closed sentinel (-1, True) under JIT
    s_neg = jnp.array([-1, 2], dtype=jnp.int32)
    d_pos = jnp.array([1, 1], dtype=jnp.int32)
    with pytest.raises(ValueError, match="non-negative"):
        _safe_int_dot_sum(s_neg, d_pos)
    cn, on = jit_ovf_fn(s_neg, d_pos)
    assert int(cn) == -1 and bool(on) is True


def test_b6_poisson_bg_conductance_autocorrelation_non_unit_dt() -> None:
    """B6: Docstring & behavior match Corr(g_t, g_{t+h}) = exp(-h * dt_ms / tau_ms) for dt_ms != 1."""
    doc = poisson_bg_conductance_step.__doc__ or ""
    assert "exp(-h * dt_ms / tau_ms)" in doc
    dt_ms, tau_ms, rate_hz, w = 0.25, 2.0, 200.0, 0.05
    n_burn, n_steps, n_batch = 80, 1200, 128

    @jax.jit
    def _sim():
        k0 = jax.random.PRNGKey(42)
        g0 = jnp.zeros((n_batch,), dtype=jnp.float32)

        def _body(carry, i):
            g, k = carry
            k, sk = jax.random.split(k)
            g_next, _ = poisson_bg_conductance_step(sk, g, rate_hz=rate_hz, dt_ms=dt_ms, weight=w, tau_ms=tau_ms)
            return (g_next, k), g_next

        _, gs = jax.lax.scan(_body, (g0, k0), jnp.arange(n_burn + n_steps))
        return gs[n_burn:]

    g_mat = np.asarray(_sim(), dtype=np.float64)
    g_c = g_mat - g_mat.mean()
    var = float(np.mean(g_c * g_c))
    lag_h = 8  # 8 * 0.25 ms = 2.0 ms == tau_ms -> exp(-1)
    cov_h = float(np.mean(g_c[:-lag_h] * g_c[lag_h:]))
    emp_corr = cov_h / var
    exp_corr = math.exp(-lag_h * dt_ms / tau_ms)
    assert abs(emp_corr - exp_corr) < 0.05, f"emp={emp_corr:.4f} vs exp={exp_corr:.4f}"


def test_b7_macro_bridge_step0_exact_rate_and_zero_wfb() -> None:
    """B7: At step_idx == 0, macro bridge divides by dt (not macro_stride * dt), and w_fb=0 has zero hold bias."""
    def _step_fn(st, inputs, dt_ms, params):
        r = inputs["r_in"]
        return jnp.array([r], dtype=st.dtype), {"y": r}

    spec = CustomPopulationSpec(
        name="_test_b7_macro",
        init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=_step_fn,
    )
    desc = register_macro_bridge_rule(
        "_test_b7_macro_rule",
        spec,
        n_macro_state=1,
        macro_stride=10,
        macro_input_key="r_in",
        output_key="y",
        delay_steps=0,
    )
    _, rule_fn = get_hdp_rule(desc.name)
    dt_ms = 0.5
    aux0 = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    ctx = HDPRuleContext(
        H=jnp.zeros((2,), dtype=jnp.float32),
        aux=aux0,
        v=jnp.zeros((2,), dtype=jnp.float32),
        u=jnp.zeros((2,), dtype=jnp.float32),
        spikes=jnp.ones((2,), dtype=jnp.float32),  # 100% spike on step 0 -> 2000 Hz!
        prev_spikes=jnp.zeros((2,), dtype=jnp.float32),
        syn_state=jnp.zeros((2,), dtype=jnp.float32),
        w=jnp.zeros((4,), dtype=jnp.float32),
        pre=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        post=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
        exc_mask=jnp.ones((4,), dtype=bool),
        dt=jnp.float32(dt_ms),
        n_neurons=2,
        rule_params={**desc.default_params, "w_fb": 1.0},
        key=jax.random.PRNGKey(0),
    )
    upd = rule_fn(ctx)
    aux1 = ctx.aux + upd.j_aux
    # Exact rate at step 0: 1 spike / (0.5 ms * 1e-3 s/ms) = 2000 Hz (NOT 200 Hz!)
    assert abs(float(aux1[0]) - 2000.0) < 1e-2, f"Expected 2000 Hz at step 0, got {float(aux1[0])}"

    # Verify _hold_macro branch (step_idx == 1) with w_fb == 0.0 and nonzero prev_bias produces zero hold bias
    ctx_hold = HDPRuleContext(
        H=jnp.full((2,), 5.0, dtype=jnp.float32),
        aux=aux1,
        v=jnp.zeros((2,), dtype=jnp.float32),
        u=jnp.zeros((2,), dtype=jnp.float32),
        spikes=jnp.zeros((2,), dtype=jnp.float32),
        prev_spikes=jnp.ones((2,), dtype=jnp.float32),
        syn_state=jnp.zeros((2,), dtype=jnp.float32),
        w=jnp.zeros((4,), dtype=jnp.float32),
        pre=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
        post=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
        exc_mask=jnp.ones((4,), dtype=bool),
        dt=jnp.float32(dt_ms),
        n_neurons=2,
        rule_params={**desc.default_params, "w_fb": 0.0},
        key=jax.random.PRNGKey(1),
    )
    upd_hold = rule_fn(ctx_hold)
    aux2 = ctx_hold.aux + upd_hold.j_aux
    target_bias_hold = aux2[-2]
    jb_hold = upd_hold.j_theta["drive_bias"]
    assert jnp.isfinite(target_bias_hold) and jnp.all(jnp.isfinite(jb_hold))
    assert abs(float(target_bias_hold)) < 1e-6, f"Expected zero target_bias on hold with w_fb=0.0, got {float(target_bias_hold)}"
    assert jnp.allclose(jb_hold, -float(aux1[-2]), atol=1e-2), f"Expected jb to cancel prev_bias, got {jb_hold}"


def test_b8_pkpd_strong_inhibition_no_sign_flip_jump() -> None:
    """B8: gain_w < -1.0 floors w_scale cleanly at min_w_scale > 0 with no reset-to-1 jump."""
    desc, rule_fn = get_hdp_rule("pkpd_modulation")
    params = {
        **desc.default_params,
        "gain_w": -1.5,
        "ec50": 0.5,
        "hill_n": 1.0,
        "infusion_rate": 5.0,
        "k_e0_per_s": 5.0,
    }
    aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    scales = []
    for _ in range(40):
        ctx = HDPRuleContext(
            H=jnp.zeros((2,), dtype=jnp.float32),
            aux=aux,
            v=jnp.zeros((2,), dtype=jnp.float32),
            u=jnp.zeros((2,), dtype=jnp.float32),
            spikes=jnp.zeros((2,), dtype=jnp.float32),
            prev_spikes=jnp.zeros((2,), dtype=jnp.float32),
            syn_state=jnp.zeros((2,), dtype=jnp.float32),
            w=jnp.ones((4,), dtype=jnp.float32),
            pre=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
            post=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
            exc_mask=jnp.zeros((4,), dtype=bool),
            dt=jnp.float32(50.0),
            n_neurons=2,
            rule_params=params,
            key=jax.random.PRNGKey(0),
        )
        upd = rule_fn(ctx)
        aux = aux + upd.j_aux
        assert bool(jnp.all(jnp.isfinite(upd.j_theta["edge_weight"])))
        scales.append(float(aux[5]))

    assert min(scales) > 0.0, f"w_scale hit <= 0: min={min(scales)}"
    # During constant infusion, w_scale must decrease monotonically without jumping back up!
    diffs = np.diff(scales)
    assert float(np.max(diffs)) <= 1e-6, f"Discontinuous upward jump detected: max_diff={np.max(diffs)}"

    # Reversible washout recovery: setting infusion_rate=0 returns w_scale cleanly upward toward 1.0
    wash_params = {**params, "infusion_rate": 0.0}
    w_before_wash = scales[-1]
    for _ in range(160):
        ctx = HDPRuleContext(
            H=jnp.zeros((2,), dtype=jnp.float32),
            aux=aux,
            v=jnp.zeros((2,), dtype=jnp.float32),
            u=jnp.zeros((2,), dtype=jnp.float32),
            spikes=jnp.zeros((2,), dtype=jnp.float32),
            prev_spikes=jnp.zeros((2,), dtype=jnp.float32),
            syn_state=jnp.zeros((2,), dtype=jnp.float32),
            w=jnp.ones((4,), dtype=jnp.float32),
            pre=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
            post=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
            exc_mask=jnp.zeros((4,), dtype=bool),
            dt=jnp.float32(50.0),
            n_neurons=2,
            rule_params=wash_params,
            key=jax.random.PRNGKey(0),
        )
        upd = rule_fn(ctx)
        aux = aux + upd.j_aux
    assert float(aux[5]) > w_before_wash

    # Non-positive concrete min_w_scale is rejected eagerly
    with pytest.raises(ValueError, match="min_w_scale"):
        rule_fn(
            HDPRuleContext(
                H=jnp.zeros((2,), dtype=jnp.float32),
                aux=aux,
                v=jnp.zeros((2,), dtype=jnp.float32),
                u=jnp.zeros((2,), dtype=jnp.float32),
                spikes=jnp.zeros((2,), dtype=jnp.float32),
                prev_spikes=jnp.zeros((2,), dtype=jnp.float32),
                syn_state=jnp.zeros((2,), dtype=jnp.float32),
                w=jnp.ones((4,), dtype=jnp.float32),
                pre=jnp.array([0, 0, 1, 1], dtype=jnp.int32),
                post=jnp.array([0, 1, 0, 1], dtype=jnp.int32),
                exc_mask=jnp.zeros((4,), dtype=bool),
                dt=jnp.float32(50.0),
                n_neurons=2,
                rule_params={**params, "min_w_scale": 0.0},
                key=jax.random.PRNGKey(0),
            )
        )


def test_optax_adamw_root_export() -> None:
    """optax_adamw is importable and callable from root jaxfne."""
    import jaxfne

    assert hasattr(jaxfne, "optax_adamw") and callable(jaxfne.optax_adamw)
    spec = jaxfne.optax_adamw(learning_rate=1e-2)
    assert spec.optimizer == "optax_adamw"


def test_macro_bridge_rate_is_spike_count_over_elapsed_time_at_every_macro_update() -> None:
    """With macro_stride > 1 the micro rate handed to the macro model is the masked spike count
    divided by (masked cells * elapsed time), by hand: the first update has one step elapsed, later
    ones a whole stride."""
    spec = CustomPopulationSpec(
        name="_test_macro_rate",
        init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=lambda st, inputs, dt_ms, params: (
            jnp.array([inputs["r_in"]], dtype=st.dtype), {"y": inputs["r_in"]}),
    )
    stride, dt_ms = 4, 0.5
    desc = register_macro_bridge_rule(
        "_test_macro_rate_rule", spec, n_macro_state=1, macro_stride=stride,
        macro_input_key="r_in", output_key="y", delay_steps=0,
    )
    _, rule_fn = get_hdp_rule(desc.name)
    mask = jnp.array([1.0, 1.0, 1.0, 0.0], dtype=jnp.float32)  # three micro cells; cell 3 must not count
    masked_counts = [2, 1, 3, 0, 1]  # spikes of the three masked cells at steps 0..4
    aux = jnp.zeros((len(desc.aux_coords),), dtype=jnp.float32)
    rates = {}
    for step, count in enumerate(masked_counts):
        spikes = jnp.array([1.0 if i < count else 0.0 for i in range(3)] + [1.0], dtype=jnp.float32)
        ctx = HDPRuleContext(
            H=jnp.zeros((4,), dtype=jnp.float32), aux=aux, v=jnp.zeros((4,), dtype=jnp.float32),
            u=jnp.zeros((4,), dtype=jnp.float32), spikes=spikes,
            prev_spikes=jnp.zeros((4,), dtype=jnp.float32), syn_state=jnp.zeros((4,), dtype=jnp.float32),
            w=jnp.zeros((1,), dtype=jnp.float32), pre=jnp.array([0], dtype=jnp.int32),
            post=jnp.array([1], dtype=jnp.int32), exc_mask=jnp.ones((1,), dtype=bool),
            dt=jnp.float32(dt_ms), n_neurons=4,
            rule_params={**desc.default_params, "micro_mask": mask, "w_fb": 0.0},
            key=jax.random.PRNGKey(0),
        )
        aux = ctx.aux + rule_fn(ctx).j_aux
        if step in (0, stride):
            rates[step] = float(aux[0])
    # step 0: 2 spikes, one step (0.5 ms) elapsed; step 4: steps 1..4 hold 1+3+0+1 = 5 spikes over 2.0 ms
    assert rates[0] == pytest.approx(2 / (3 * 0.5e-3), rel=1e-5)
    assert rates[stride] == pytest.approx(5 / (3 * 2.0e-3), rel=1e-5)
