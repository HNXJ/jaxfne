"""Analytical, memory-trace, STDP, and paradigm tests for Wacongne et al. (2012)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from artifacts.etudes.papers.wacongne2012.wacongne2012_api import (
    WacongneConfig,
    build_network,
    make_tone_schedule,
    simulate_protocol,
    simulate_single_neuron,
    single_receptor_step,
)


def test_w2_receptor_analytical_and_rk4_controls():
    cfg = WacongneConfig(dt_ms=0.1)
    # 1. Single-spike AMPA (tau=2ms) and GABA (tau=10ms) exponential decay
    s_a = jnp.array([1.0], dtype=jnp.float32)
    s_g = jnp.array([1.0], dtype=jnp.float32)
    x_n = jnp.array([1.0], dtype=jnp.float32)
    s_n = jnp.array([0.0], dtype=jnp.float32)
    zero = jnp.array([0.0], dtype=jnp.float32)

    n_steps = 200  # 20.0 ms
    for _ in range(n_steps):
        s_a, s_g, x_n, s_n = single_receptor_step(s_a, s_g, x_n, s_n, zero, zero, cfg)

    t = n_steps * cfg.dt_ms
    np.testing.assert_allclose(float(s_a[0]), math.exp(-t / cfg.tau_AMPA_ms), rtol=1e-4)
    np.testing.assert_allclose(float(s_g[0]), math.exp(-t / cfg.tau_GABA_ms), rtol=1e-4)
    assert 0.0 <= float(s_n[0]) <= 1.0

    # 2. 2-state saturating NMDA vs high-res RK4 (dt=0.01ms)
    dt_ref = 0.01
    x_ref, s_ref = 1.0, 0.0
    for _ in range(int(round(t / dt_ref))):
        x_mid = x_ref * math.exp(-0.5 * dt_ref / cfg.tau_NMDA_rise_ms)
        x_end = x_ref * math.exp(-dt_ref / cfg.tau_NMDA_rise_ms)
        k1 = -s_ref / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_ref * (1.0 - s_ref)
        k2 = -(s_ref + 0.5 * dt_ref * k1) / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_mid * (
            1.0 - (s_ref + 0.5 * dt_ref * k1)
        )
        k3 = -(s_ref + 0.5 * dt_ref * k2) / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_mid * (
            1.0 - (s_ref + 0.5 * dt_ref * k2)
        )
        k4 = -(s_ref + dt_ref * k3) / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_end * (
            1.0 - (s_ref + dt_ref * k3)
        )
        s_ref = min(1.0, max(0.0, s_ref + (dt_ref / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)))
        x_ref = x_end
    np.testing.assert_allclose(float(s_n[0]), s_ref, rtol=1e-2, atol=1e-4)


def test_w2_izhikevich_rs_vs_fs_and_rheobase():
    n_steps = 400  # 200 ms at dt=0.5
    i_ext = jnp.full((n_steps,), 10.0, dtype=jnp.float32)
    _, spk_rs = simulate_single_neuron(n_steps, i_ext, a=0.02, b=0.2, c=-65.0, d=8.0, dt_ms=0.5)
    _, spk_fs = simulate_single_neuron(n_steps, i_ext, a=0.10, b=0.2, c=-65.0, d=2.0, dt_ms=0.5)
    assert int(jnp.sum(spk_fs)) > int(jnp.sum(spk_rs)) > 3

    # Silent at zero drive
    _, spk_zero = simulate_single_neuron(n_steps, jnp.zeros((n_steps,), dtype=jnp.float32), dt_ms=0.5)
    assert int(jnp.sum(spk_zero)) == 0


def test_w3_delay_line_wave_propagation_and_stdp_latency():
    cfg = WacongneConfig(dt_ms=0.5)
    net = build_network(cfg, seed=0)

    # 1. Single A tone at 50 ms -> wave propagates along M_A_E over ~350-450 ms
    n_steps = 1100  # 550 ms
    sched_single = make_tone_schedule(n_steps, cfg.dt_ms, [(50.0, "A")], cfg.tone_amp, cfg.tone_dur_ms)
    res_wave = simulate_protocol(
        cfg, net, sched_single, plasticity_on=False, seed=0, record_delay_line=True
    )
    spk_ma = res_wave["spk_M_A_E"]  # (1100, 400)
    # Check silent baseline before 50 ms
    assert float(np.mean(spk_ma[:80, :])) < 0.01

    # Find median spike time of early (20..40) vs middle (180..200) vs late (340..360) stages
    def stage_latency_ms(lo: int, hi: int) -> tuple[float, float]:
        t_idx, _ = np.where(spk_ma[:, lo:hi] > 0.0)
        if t_idx.size == 0:
            return float("nan"), float("nan")
        times = t_idx * cfg.dt_ms
        return float(np.median(times)), float(np.std(times))

    t_early, sd_early = stage_latency_ms(20, 40)
    t_mid, _ = stage_latency_ms(180, 200)
    t_late, sd_late = stage_latency_ms(340, 360)
    assert np.isfinite(t_early) and np.isfinite(t_mid) and np.isfinite(t_late)
    assert t_early < t_mid < t_late
    assert 200.0 <= (t_late - 50.0) <= 450.0
    assert sd_late >= sd_early

    # 2. Repeated A -> B (150 ms ISI) learns M_A -> P_B peak > M_A -> P_A
    events = []
    for k in range(25):
        t0 = 50.0 + k * 450.0
        events.append((t0, "A"))
        events.append((t0 + 150.0, "B"))
    n_learn = int((50.0 + 25 * 450.0 + 200.0) / cfg.dt_ms)
    sched_learn = make_tone_schedule(n_learn, cfg.dt_ms, events, cfg.tone_amp, cfg.tone_dur_ms)
    res_learn = simulate_protocol(cfg, net, sched_learn, plasticity_on=True, seed=1)
    W_MP = res_learn["W_MP_final"]  # (800, 80): rows 0..399 M_A, cols 0..39 P_A, 40..79 P_B
    w_ma_pa = float(np.mean(W_MP[:400, :40]))
    w_ma_pb = float(np.mean(W_MP[:400, 40:]))
    assert w_ma_pb > w_ma_pa


def test_w4_fast_omission_and_nmda_dissociation():
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import run_fig7_omission_study

    cfg = WacongneConfig(dt_ms=0.5)
    res = run_fig7_omission_study(cfg, n_seeds=1, n_train_pairs=35, n_test_pairs=25)
    m = res["metrics"]
    assert m["omit_PB_ampa"][0] > m["aonly_PB_ampa"][0]
    assert m["omit_DB_rate"][0] < m["std_DB_rate"][0]
    assert res["expr_nmda_PB_ampa_retained_frac"] > 0.50
    assert res["learn_nmda_PB_ampa_reduction_frac"] > 0.60


def test_w5_fast_oddball_and_deterministic_repeatability():
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import run_fig2_fig4_oddball_study

    cfg = WacongneConfig(dt_ms=0.5)
    net = build_network(cfg, seed=0)
    sched = make_tone_schedule(400, cfg.dt_ms, [(50.0, "A"), (150.0, "B")], cfg.tone_amp, cfg.tone_dur_ms)
    r1 = simulate_protocol(cfg, net, sched, plasticity_on=True, seed=7)
    r2 = simulate_protocol(cfg, net, sched, plasticity_on=True, seed=7)
    np.testing.assert_allclose(r1["rate_D_B"], r2["rate_D_B"], atol=1e-6)
    np.testing.assert_allclose(r1["W_MP_final"], r2["W_MP_final"], atol=1e-6)

    res_odd = run_fig2_fig4_oddball_study(cfg, n_seeds=1, n_tones=80)
    p10 = res_odd["by_prob"]["10pct"]
    assert p10["stats_D_rate"]["mean_a"] > p10["stats_D_rate"]["mean_b"]
    assert p10["smmn_layer_nmda_mean"] > 0.0
