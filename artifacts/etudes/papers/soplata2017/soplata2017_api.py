"""JaxFNE replication of Soplata et al. (2017) thalamocortical propofol model.

Reproduces the literal DynaSim equations and runscript parameters from
``asoplata/propofol-coupling-2017-mechanisms`` (``L0_literal`` lineage) as well
as a cleaned numerical lineage (``L1_clean``) for step-size and bug-impact audits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class SoplataConfig:
    n_tc: int = 50
    n_re: int = 50
    dt_ms: float = 0.01
    lineage: str = "L0_literal"  # "L0_literal" | "L1_clean"
    swapped_ih: bool = True
    seed: int = 0
    # Conductances (paper runscript overrides)
    g_ampa: float = 0.08
    g_gabaa_base: float = 0.069
    tau_gabaa_base: float = 5.0
    g_gabab: float = 0.001
    g_esyn: float = 0.05
    prob_cxn: float = 0.5
    poisson_rate_hz: float = 12.0


def _v_over_expm1(x: jax.Array) -> jax.Array:
    """Compute x / (exp(x) - 1) safely around x = 0."""
    small = jnp.abs(x) < 1e-6
    safe_x = jnp.where(small, 1.0, x)
    taylor = 1.0 - 0.5 * x + (x * x) / 12.0 - (x ** 4) / 720.0
    return jnp.where(small, taylor, safe_x / jnp.expm1(safe_x))


def _na_rates(v_s: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    # 0.32 * (13 - Vs) / (exp((13 - Vs)/4) - 1) = 1.28 * ((13 - Vs)/4) / expm1((13 - Vs)/4)
    alpha_m = 1.28 * _v_over_expm1((13.0 - v_s) / 4.0)
    # 0.28 * (Vs - 40) / (exp((Vs - 40)/5) - 1) = 1.40 * ((Vs - 40)/5) / expm1((Vs - 40)/5)
    beta_m = 1.40 * _v_over_expm1((v_s - 40.0) / 5.0)
    alpha_h = 0.128 * jnp.exp((17.0 - v_s) / 18.0)
    beta_h = 4.0 / (1.0 + jnp.exp((40.0 - v_s) / 5.0))
    return alpha_m, beta_m, alpha_h, beta_h


def _k_rates(v_s: jax.Array) -> tuple[jax.Array, jax.Array]:
    # 0.032 * (15 - Vs) / (exp((15 - Vs)/5) - 1) = 0.16 * ((15 - Vs)/5) / expm1((15 - Vs)/5)
    alpha_n = 0.16 * _v_over_expm1((15.0 - v_s) / 5.0)
    beta_n = 0.5 * jnp.exp((10.0 - v_s) / 40.0)
    return alpha_n, beta_n


def _precompute_poisson_conductance(
    n_pre: int,
    n_post: int,
    total_ms: float,
    dt_ms: float,
    rate_hz: float,
    prob_cxn: float,
    seed: int,
    normalize_peak: bool = False,
) -> np.ndarray:
    """Replicate GeneratePoissonUncorr.m + netcon in NumPy (causal double-exp)."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(total_ms / dt_ms))
    # Causal kernel: tau_i=10, tau_1=1, tau_d=2, tau_r=0.5
    t_k = np.arange(0.0, 50.0, dt_ms)
    u = np.maximum(t_k - 1.0, 0.0)
    psp = np.where(t_k > 1.0, (10.0 / 1.5) * (np.exp(-u / 2.0) - np.exp(-u / 0.5)), 0.0)
    psp = psp[psp > 1e-12]
    if normalize_peak and len(psp) > 0:
        psp = psp / np.max(psp)
    # Zero-pad for causal 'same' convolution matching DynaSim
    psp_pad = np.concatenate([np.zeros(len(psp), dtype=np.float64), psp])

    spikes = (rng.random((n_pre, n_steps)) < (rate_hz * dt_ms / 1000.0)).astype(np.float64)
    g_pre = np.zeros((n_pre, n_steps), dtype=np.float64)
    for i in range(n_pre):
        g_pre[i] = np.convolve(spikes[i], psp_pad, mode="same")
    netcon = (rng.random((n_pre, n_post)) < prob_cxn).astype(np.float64) / float(n_pre)
    # Output shape: (n_steps, n_post)
    return (g_pre.T @ netcon).astype(np.float64)


def simulate_soplata_network(
    cfg: SoplataConfig,
    *,
    total_ms: float,
    spm_schedule: np.ndarray | float = 1.0,
    g_h_schedule: np.ndarray | float = 0.0032,
    i_app_tc_schedule: np.ndarray | float = 0.3,
    i_app_re_schedule: np.ndarray | float = 0.3,
    use_poisson: bool = False,
    square_amp: float = 0.0,
    square_freq_hz: float = 0.6,
    poisson_square_mod: bool = False,
    sample_dt_ms: float = 1.0,
) -> dict[str, Any]:
    """Run Soplata et al. (2017) 50-TC + 50-RE network with 1 ms downsampled observables."""
    n_tc = cfg.n_tc
    n_re = cfg.n_re
    dt = float(cfg.dt_ms)
    inner_steps = max(1, int(round(sample_dt_ms / dt)))
    n_outer = int(round(total_ms / (inner_steps * dt)))

    is_clean = cfg.lineage == "L1_clean"
    f_nernst = 96485.3 if is_clean else 96846.0
    f_ca = 96485.3 if is_clean else 96489.0
    e_ampa = 0.0 if is_clean else 1.0
    e_esyn = 0.0 if is_clean else 1.0
    re_self_mask = jnp.asarray(
        (1.0 - np.eye(n_re)) if is_clean else np.ones((n_re, n_re)),
        dtype=jnp.float64,
    ) / float(n_re)

    def _to_outer(arr: np.ndarray | float) -> jax.Array:
        if np.ndim(arr) == 0:
            return jnp.full((n_outer,), float(arr), dtype=jnp.float64)
        a = np.asarray(arr, dtype=np.float64)
        if len(a) != n_outer:
            raise ValueError(f"Expected schedule length {n_outer}, got {len(a)}")
        return jnp.asarray(a, dtype=jnp.float64)

    spm_arr = _to_outer(spm_schedule)
    gh_arr = _to_outer(g_h_schedule)
    itc_arr = _to_outer(i_app_tc_schedule)
    ire_arr = _to_outer(i_app_re_schedule)

    if use_poisson:
        g_ptc = _precompute_poisson_conductance(
            n_tc, n_tc, n_outer * inner_steps * dt, dt, cfg.poisson_rate_hz, cfg.prob_cxn, cfg.seed + 101, normalize_peak=is_clean
        )
        g_pre = _precompute_poisson_conductance(
            n_re, n_re, n_outer * inner_steps * dt, dt, cfg.poisson_rate_hz, cfg.prob_cxn, cfg.seed + 202, normalize_peak=is_clean
        )
        g_ptc_j = jnp.asarray(g_ptc.reshape(n_outer, inner_steps, n_tc), dtype=jnp.float64)
        g_pre_j = jnp.asarray(g_pre.reshape(n_outer, inner_steps, n_re), dtype=jnp.float64)
    else:
        g_ptc_j = jnp.zeros((n_outer, inner_steps, n_tc), dtype=jnp.float64)
        g_pre_j = jnp.zeros((n_outer, inner_steps, n_re), dtype=jnp.float64)

    rng = np.random.default_rng(cfg.seed)
    init_state = {
        "v_tc": jnp.zeros((n_tc,), dtype=jnp.float64),
        "m_na_tc": jnp.asarray(0.05 + 0.1 * rng.random(n_tc), dtype=jnp.float64),
        "h_na_tc": jnp.asarray(0.54 + 0.1 * rng.random(n_tc), dtype=jnp.float64),
        "n_k_tc": jnp.asarray(0.1 * rng.random(n_tc), dtype=jnp.float64),
        "h_t_tc": jnp.asarray(0.34 + 0.1 * rng.random(n_tc), dtype=jnp.float64),
        "ca_tc": jnp.asarray(0.0001 * rng.random(n_tc), dtype=jnp.float64),
        "c1_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "p0_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "o1_h": jnp.zeros((n_tc,), dtype=jnp.float64),
        "v_re": jnp.zeros((n_re,), dtype=jnp.float64),
        "m_na_re": jnp.asarray(0.05 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "h_na_re": jnp.asarray(0.54 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "n_k_re": jnp.asarray(0.34 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "m_t_re": jnp.asarray(0.04 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "h_t_re": jnp.asarray(0.34 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "s_ampa": jnp.full((n_tc,), 0.1, dtype=jnp.float64),
        "s_gabaa": jnp.asarray(0.1 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "r_gabab": jnp.full((n_re,), 0.1, dtype=jnp.float64),
        "g_gabab": jnp.full((n_re,), 0.1, dtype=jnp.float64),
    }

    t_grid = jnp.arange(n_outer * inner_steps, dtype=jnp.float64).reshape(n_outer, inner_steps) * dt

    def _euler_step(st, step_in):
        t_ms, spm, g_h, i_tc_app, i_re_app, gp_tc, gp_re = step_in
        v_tc = st["v_tc"]
        v_re = st["v_re"]

        # Square-wave cortical slow wave (0.6 Hz, {0, 1} gate and {0, A_sq} current)
        sq_gate = jnp.where(jnp.sin(2.0 * jnp.pi * square_freq_hz * t_ms / 1000.0) >= 0.0, 1.0, 0.0)
        i_sq = square_amp * sq_gate
        pois_w = sq_gate if poisson_square_mod else 1.0

        # --- TC currents ---
        am_tc, bm_tc, ah_tc, bh_tc = _na_rates(v_tc + 35.0)
        i_na_tc = 90.0 * (st["m_na_tc"] ** 3) * st["h_na_tc"] * (v_tc - 50.0)
        an_tc, bn_tc = _k_rates(v_tc + 25.0)
        i_k_tc = 10.0 * (st["n_k_tc"] ** 4) * (v_tc + 100.0)

        ca_safe = jnp.maximum(st["ca_tc"], 1e-12)
        e_t_tc = 1000.0 * (8.31441 * 309.15) / (2.0 * f_nernst) * jnp.log(2.0 / ca_safe)
        v_t_tc = v_tc + 2.0
        m_t_inf_tc = 1.0 / (1.0 + jnp.exp(-(v_t_tc + 57.0) / 6.2))
        h_t_inf_tc = 1.0 / (1.0 + jnp.exp((v_t_tc + 81.0) / 4.0))
        tau_h_tc = (30.8 + (211.4 + jnp.exp((v_t_tc + 113.2) / 5.0)) / (1.0 + jnp.exp((v_t_tc + 84.0) / 3.2))) / 3.73
        i_t_tc = 2.0 * (m_t_inf_tc ** 2) * st["h_t_tc"] * (v_tc - e_t_tc)

        tau_s_h = 20.0 + 1000.0 / (jnp.exp((v_tc + 71.5) / 14.2) + jnp.exp(-(v_tc + 89.0) / 11.6))
        h_inf_h = 1.0 / (1.0 + jnp.exp((v_tc + 75.0) / 5.5))
        alpha_h_cur = h_inf_h / tau_s_h
        beta_h_cur = (1.0 - h_inf_h) / tau_s_h
        i_h_tc = g_h * (st["o1_h"] + 2.0 * (1.0 - st["c1_h"] - st["o1_h"])) * (v_tc + 43.0)

        i_leak_tc = 0.01 * (v_tc + 70.0)
        i_kleak_tc = 0.0172 * (v_tc + 100.0)

        # --- RE currents ---
        am_re, bm_re, ah_re, bh_re = _na_rates(v_re + 55.0)
        i_na_re = 200.0 * (st["m_na_re"] ** 3) * st["h_na_re"] * (v_re - 50.0)
        an_re, bn_re = _k_rates(v_re + 55.0)
        i_k_re = 20.0 * (st["n_k_re"] ** 4) * (v_re + 100.0)

        v_t_re = v_re + 4.0
        m_t_inf_re = 1.0 / (1.0 + jnp.exp(-(v_t_re + 50.0) / 7.4))
        tau_m_re = (3.0 + 1.0 / (jnp.exp((v_t_re + 25.0) / 10.0) + jnp.exp(-(v_t_re + 100.0) / 15.0))) / 6.81
        h_t_inf_re = 1.0 / (1.0 + jnp.exp((v_t_re + 78.0) / 5.0))
        tau_h_re = (85.0 + 1.0 / (jnp.exp((v_t_re + 46.0) / 4.0) + jnp.exp(-(v_t_re + 405.0) / 50.0))) / 3.73
        i_t_re = 3.0 * (st["m_t_re"] ** 2) * st["h_t_re"] * (v_re - 120.0)
        i_leak_re = 0.05 * (v_re + 90.0)

        # --- Synapses ---
        s_gabaa_mean = jnp.mean(st["s_gabaa"])
        s_gabaa_re_to_re = st["s_gabaa"] @ re_self_mask
        s_ampa_mean = jnp.mean(st["s_ampa"])
        g4 = st["g_gabab"] ** 4
        gabab_mean = jnp.mean(g4 / (g4 + 100.0))

        i_gabaa_tc = cfg.g_gabaa_base * spm * s_gabaa_mean * (v_tc + 80.0)
        i_gabab_tc = cfg.g_gabab * gabab_mean * (v_tc + 95.0)
        i_pois_tc = cfg.g_esyn * gp_tc * (v_tc - e_esyn) * pois_w

        i_ampa_re = cfg.g_ampa * s_ampa_mean * (v_re - e_ampa)
        i_gabaa_re = cfg.g_gabaa_base * spm * s_gabaa_re_to_re * (v_re + 80.0)
        i_pois_re = cfg.g_esyn * gp_re * (v_re - e_esyn) * pois_w

        # --- Derivatives ---
        dv_tc = i_tc_app + i_sq - i_na_tc - i_k_tc - i_t_tc - i_h_tc - i_leak_tc - i_kleak_tc - i_gabaa_tc - i_gabab_tc - i_pois_tc
        dv_re = i_re_app + i_sq - i_na_re - i_k_re - i_t_re - i_leak_re - i_ampa_re - i_gabaa_re - i_pois_re

        dca_tc = jnp.maximum(-10.0 * i_t_tc / (2.0 * f_ca), 0.0) + (0.00024 - st["ca_tc"]) / 5.0
        dc1 = beta_h_cur * st["o1_h"] - alpha_h_cur * st["c1_h"]
        dp0 = 0.0004 * (1.0 - st["p0_h"]) - 0.0004 * ((st["ca_tc"] / 0.002) ** 4) * st["p0_h"]
        p_term = (1.0 - st["p0_h"]) if cfg.swapped_ih else st["p0_h"]
        do1 = 0.001 * (1.0 - st["c1_h"] - st["o1_h"]) - 0.001 * (p_term / 0.01) * st["o1_h"]

        trans_tc = 1.0 + jnp.tanh(v_tc / 4.0)
        trans_re = 1.0 + jnp.tanh(v_re / 4.0)
        ds_ampa = 5.0 * trans_tc * (1.0 - st["s_ampa"]) - st["s_ampa"] / 2.0
        ds_gabaa = 2.0 * trans_re * (1.0 - st["s_gabaa"]) - st["s_gabaa"] / (cfg.tau_gabaa_base * spm)
        dr_gabab = 0.5 * (2.0 * trans_re) * (1.0 - st["r_gabab"]) - 0.0012 * st["r_gabab"]
        dg_gabab = 0.18 * st["r_gabab"] - 0.034 * st["g_gabab"]

        v_tc_n = v_tc + dt * dv_tc
        v_re_n = v_re + dt * dv_re
        spk_tc = ((v_tc < -20.0) & (v_tc_n >= -20.0)).astype(jnp.float64)
        spk_re = ((v_re < -20.0) & (v_re_n >= -20.0)).astype(jnp.float64)

        nxt = {
            "v_tc": v_tc_n,
            "m_na_tc": jnp.clip(st["m_na_tc"] + dt * (am_tc * (1.0 - st["m_na_tc"]) - bm_tc * st["m_na_tc"]), 0.0, 1.0),
            "h_na_tc": jnp.clip(st["h_na_tc"] + dt * (ah_tc * (1.0 - st["h_na_tc"]) - bh_tc * st["h_na_tc"]), 0.0, 1.0),
            "n_k_tc": jnp.clip(st["n_k_tc"] + dt * (an_tc * (1.0 - st["n_k_tc"]) - bn_tc * st["n_k_tc"]), 0.0, 1.0),
            "h_t_tc": jnp.clip(st["h_t_tc"] + dt * ((h_t_inf_tc - st["h_t_tc"]) / tau_h_tc), 0.0, 1.0),
            "ca_tc": jnp.maximum(1e-12, st["ca_tc"] + dt * dca_tc),
            "c1_h": st["c1_h"] + dt * dc1,
            "p0_h": st["p0_h"] + dt * dp0,
            "o1_h": st["o1_h"] + dt * do1,
            "v_re": v_re_n,
            "m_na_re": jnp.clip(st["m_na_re"] + dt * (am_re * (1.0 - st["m_na_re"]) - bm_re * st["m_na_re"]), 0.0, 1.0),
            "h_na_re": jnp.clip(st["h_na_re"] + dt * (ah_re * (1.0 - st["h_na_re"]) - bh_re * st["h_na_re"]), 0.0, 1.0),
            "n_k_re": jnp.clip(st["n_k_re"] + dt * (an_re * (1.0 - st["n_k_re"]) - bn_re * st["n_k_re"]), 0.0, 1.0),
            "m_t_re": jnp.clip(st["m_t_re"] + dt * ((m_t_inf_re - st["m_t_re"]) / tau_m_re), 0.0, 1.0),
            "h_t_re": jnp.clip(st["h_t_re"] + dt * ((h_t_inf_re - st["h_t_re"]) / tau_h_re), 0.0, 1.0),
            "s_ampa": jnp.clip(st["s_ampa"] + dt * ds_ampa, 0.0, 1.0),
            "s_gabaa": jnp.clip(st["s_gabaa"] + dt * ds_gabaa, 0.0, 1.0),
            "r_gabab": jnp.clip(st["r_gabab"] + dt * dr_gabab, 0.0, 1.0),
            "g_gabab": jnp.maximum(0.0, st["g_gabab"] + dt * dg_gabab),
        }
        return nxt, (spk_tc, spk_re)

    def _outer_step(st, outer_in):
        t_row, spm, g_h, i_tc, i_re, gp_tc_row, gp_re_row = outer_in

        def _inner(s, idx):
            return _euler_step(s, (t_row[idx], spm, g_h, i_tc, i_re, gp_tc_row[idx], gp_re_row[idx]))

        st_end, (spk_tc_sub, spk_re_sub) = jax.lax.scan(_inner, st, jnp.arange(inner_steps))
        return st_end, (
            jnp.mean(st_end["v_tc"]),
            st_end["v_tc"][0],
            jnp.mean(st_end["v_re"]),
            jnp.sum(spk_tc_sub),
            jnp.sum(spk_re_sub),
        )

    @jax.jit
    def _run(st0, t_g, spm_a, gh_a, itc_a, ire_a, gptc, gpre):
        _, out = jax.lax.scan(_outer_step, st0, (t_g, spm_a, gh_a, itc_a, ire_a, gptc, gpre))
        return out

    v_tc_mean, v_tc_0, v_re_mean, spk_tc_cnt, spk_re_cnt = _run(
        init_state, t_grid, spm_arr, gh_arr, itc_arr, ire_arr, g_ptc_j, g_pre_j
    )
    t_out_ms = (np.arange(n_outer, dtype=np.float64) + 1.0) * (inner_steps * dt)
    return {
        "t_ms": t_out_ms,
        "v_tc_mean": np.asarray(v_tc_mean),
        "v_tc_0": np.asarray(v_tc_0),
        "v_re_mean": np.asarray(v_re_mean),
        "tc_rate_hz": np.asarray(spk_tc_cnt) / (float(n_tc) * inner_steps * dt * 1e-3),
        "re_rate_hz": np.asarray(spk_re_cnt) / (float(n_re) * inner_steps * dt * 1e-3),
    }


def compute_peak_alpha_metrics(v_trace: np.ndarray, dt_s: float = 1e-3, transient_s: float = 1.0) -> dict[str, float]:
    """Compute Welch/FFT peak frequency, alpha (8-13 Hz) power, and total power after transient."""
    n_skip = int(round(transient_s / dt_s))
    x = np.asarray(v_trace[n_skip:], dtype=np.float64)
    if len(x) < 16:
        return {"peak_hz": 0.0, "alpha_power": 0.0, "total_power": 0.0, "alpha_frac": 0.0}
    x0 = x - np.mean(x)
    fft = np.fft.rfft(x0)
    freqs = np.fft.rfftfreq(len(x0), d=dt_s)
    psd = (np.abs(fft) ** 2) / (len(x0) ** 2)
    if len(x0) % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    band = (freqs >= 1.0) & (freqs <= 40.0)
    alpha = (freqs >= 8.0) & (freqs <= 13.0)
    peak_hz = float(freqs[band][np.argmax(psd[band])]) if np.any(band) else 0.0
    alpha_p = float(np.sum(psd[alpha]))
    tot_p = float(np.sum(psd[band]))
    return {
        "peak_hz": peak_hz,
        "alpha_power": alpha_p,
        "total_power": tot_p,
        "alpha_frac": alpha_p / max(1e-30, tot_p),
    }


def compute_tort_pac(
    v_trace: np.ndarray,
    dt_s: float = 1e-3,
    f_slow: tuple[float, float] = (0.4, 1.5),
    f_fast: tuple[float, float] = (7.0, 15.0),
    n_bins: int = 18,
) -> dict[str, Any]:
    """Compute Tort et al. (2008) KL modulation index and preferred slow-wave phase (rad)."""
    from scipy.signal import butter, filtfilt, hilbert

    x = np.asarray(v_trace, dtype=np.float64)
    x = x - np.mean(x)
    fs = 1.0 / dt_s
    b_lo, a_lo = butter(3, [f_slow[0] / (0.5 * fs), f_slow[1] / (0.5 * fs)], btype="band")
    b_hi, a_hi = butter(3, [f_fast[0] / (0.5 * fs), f_fast[1] / (0.5 * fs)], btype="band")
    x_lo = filtfilt(b_lo, a_lo, x)
    x_hi = filtfilt(b_hi, a_hi, x)
    phase = np.angle(hilbert(x_lo))  # [-pi, pi], 0 = peak, +/-pi = trough
    amp = np.abs(hilbert(x_hi))
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean_amp = np.zeros(n_bins, dtype=np.float64)
    for k in range(n_bins):
        mask = (phase >= edges[k]) & (phase < edges[k + 1])
        mean_amp[k] = float(np.mean(amp[mask])) if np.any(mask) else 0.0
    p = mean_amp / max(1e-30, float(np.sum(mean_amp)))
    p_safe = np.maximum(p, 1e-12)
    kl = float(np.sum(p_safe * np.log(p_safe * n_bins)) / np.log(n_bins))
    pref_idx = int(np.argmax(mean_amp))
    pref_rad = float(centers[pref_idx])
    return {
        "mi": kl,
        "preferred_phase_rad": pref_rad,
        "phase_label": "peak-max" if abs(pref_rad) < (0.5 * np.pi) else "trough-max",
        "bin_centers_rad": centers.tolist(),
        "mean_amp_dist": p.tolist(),
    }


def compute_swo_drive_pac(
    v_trace: np.ndarray,
    t_ms: np.ndarray,
    *,
    square_freq_hz: float = 0.6,
    f_fast: tuple[float, float] = (7.0, 15.0),
    n_bins: int = 18,
) -> dict[str, Any]:
    """Compute Tort KL MI & preferred phase relative to the exogenous SWO drive phase (0=UP peak, +-pi=DOWN trough)."""
    from scipy.signal import butter, filtfilt, hilbert

    x = np.asarray(v_trace, dtype=np.float64) - np.mean(v_trace)
    dt_s = float(np.median(np.diff(t_ms))) * 1e-3
    fs = 1.0 / dt_s
    b_hi, a_hi = butter(3, [f_fast[0] / (0.5 * fs), f_fast[1] / (0.5 * fs)], btype="band")
    amp = np.abs(hilbert(filtfilt(b_hi, a_hi, x)))
    # sin(2*pi*f*t) = cos(2*pi*f*t - pi/2); so phase = wrap(2*pi*f*t - pi/2) puts UP=+1 at 0 rad and DOWN=-1 at +-pi rad
    raw_ph = 2.0 * np.pi * square_freq_hz * (np.asarray(t_ms, dtype=np.float64) * 1e-3) - 0.5 * np.pi
    phase = np.angle(np.exp(1j * raw_ph))
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean_amp = np.zeros(n_bins, dtype=np.float64)
    for k in range(n_bins):
        mask = (phase >= edges[k]) & (phase < edges[k + 1])
        mean_amp[k] = float(np.mean(amp[mask])) if np.any(mask) else 0.0
    p = mean_amp / max(1e-30, float(np.sum(mean_amp)))
    p_safe = np.maximum(p, 1e-12)
    kl = float(np.sum(p_safe * np.log(p_safe * n_bins)) / np.log(n_bins))
    peak_bin_rad = float(centers[int(np.argmax(mean_amp))])
    circ_rad = float(np.angle(np.sum(mean_amp * np.exp(1j * centers))))
    return {
        "mi": kl,
        "preferred_phase_rad": circ_rad,
        "peak_bin_rad": peak_bin_rad,
        "phase_label": "peak-max" if abs(circ_rad) < (0.5 * np.pi) else "trough-max",
        "up_amp_mean": float(np.mean(amp[np.abs(phase) < 0.5 * np.pi])),
        "down_amp_mean": float(np.mean(amp[np.abs(phase) >= 0.5 * np.pi])),
    }


def simulate_soplata_batch(
    cfg: SoplataConfig,
    *,
    spm_vec: np.ndarray,
    g_h_vec: np.ndarray,
    i_app_vec: np.ndarray,
    total_ms: float = 4000.0,
    sample_dt_ms: float = 1.0,
) -> dict[str, np.ndarray]:
    """Vmapped batch runner over (spm, g_h, i_app) for fast regime-plane & Fig. 6 sweeps."""
    n_tc = cfg.n_tc
    n_re = cfg.n_re
    dt = float(cfg.dt_ms)
    inner_steps = max(1, int(round(sample_dt_ms / dt)))
    n_outer = int(round(total_ms / (inner_steps * dt)))
    is_clean = cfg.lineage == "L1_clean"
    f_nernst = 96485.3 if is_clean else 96846.0
    f_ca = 96485.3 if is_clean else 96489.0
    e_ampa = 0.0 if is_clean else 1.0
    re_self_mask = jnp.asarray((1.0 - np.eye(n_re)) if is_clean else np.ones((n_re, n_re)), dtype=jnp.float64) / float(n_re)

    rng = np.random.default_rng(cfg.seed)
    st0 = {
        "v_tc": jnp.zeros((n_tc,), dtype=jnp.float64),
        "m_na_tc": jnp.asarray(0.05 + 0.1 * rng.random(n_tc), dtype=jnp.float64),
        "h_na_tc": jnp.asarray(0.54 + 0.1 * rng.random(n_tc), dtype=jnp.float64),
        "n_k_tc": jnp.asarray(0.1 * rng.random(n_tc), dtype=jnp.float64),
        "h_t_tc": jnp.asarray(0.34 + 0.1 * rng.random(n_tc), dtype=jnp.float64),
        "ca_tc": jnp.asarray(0.0001 * rng.random(n_tc), dtype=jnp.float64),
        "c1_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "p0_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "o1_h": jnp.zeros((n_tc,), dtype=jnp.float64),
        "v_re": jnp.zeros((n_re,), dtype=jnp.float64),
        "m_na_re": jnp.asarray(0.05 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "h_na_re": jnp.asarray(0.54 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "n_k_re": jnp.asarray(0.34 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "m_t_re": jnp.asarray(0.04 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "h_t_re": jnp.asarray(0.34 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "s_ampa": jnp.full((n_tc,), 0.1, dtype=jnp.float64),
        "s_gabaa": jnp.asarray(0.1 + 0.1 * rng.random(n_re), dtype=jnp.float64),
        "r_gabab": jnp.full((n_re,), 0.1, dtype=jnp.float64),
        "g_gabab": jnp.full((n_re,), 0.1, dtype=jnp.float64),
    }

    def _run_one(spm, g_h, i_app):
        def _inner(st, _):
            v_tc, v_re = st["v_tc"], st["v_re"]
            am_tc, bm_tc, ah_tc, bh_tc = _na_rates(v_tc + 35.0)
            i_na_tc = 90.0 * (st["m_na_tc"] ** 3) * st["h_na_tc"] * (v_tc - 50.0)
            an_tc, bn_tc = _k_rates(v_tc + 25.0)
            i_k_tc = 10.0 * (st["n_k_tc"] ** 4) * (v_tc + 100.0)
            ca_safe = jnp.maximum(st["ca_tc"], 1e-12)
            e_t_tc = 1000.0 * (8.31441 * 309.15) / (2.0 * f_nernst) * jnp.log(2.0 / ca_safe)
            v_t_tc = v_tc + 2.0
            m_t_inf_tc = 1.0 / (1.0 + jnp.exp(-(v_t_tc + 57.0) / 6.2))
            h_t_inf_tc = 1.0 / (1.0 + jnp.exp((v_t_tc + 81.0) / 4.0))
            tau_h_tc = (30.8 + (211.4 + jnp.exp((v_t_tc + 113.2) / 5.0)) / (1.0 + jnp.exp((v_t_tc + 84.0) / 3.2))) / 3.73
            i_t_tc = 2.0 * (m_t_inf_tc ** 2) * st["h_t_tc"] * (v_tc - e_t_tc)
            tau_s_h = 20.0 + 1000.0 / (jnp.exp((v_tc + 71.5) / 14.2) + jnp.exp(-(v_tc + 89.0) / 11.6))
            h_inf_h = 1.0 / (1.0 + jnp.exp((v_tc + 75.0) / 5.5))
            i_h_tc = g_h * (st["o1_h"] + 2.0 * (1.0 - st["c1_h"] - st["o1_h"])) * (v_tc + 43.0)
            i_leak_tc = 0.01 * (v_tc + 70.0)
            i_kleak_tc = 0.0172 * (v_tc + 100.0)

            am_re, bm_re, ah_re, bh_re = _na_rates(v_re + 55.0)
            i_na_re = 200.0 * (st["m_na_re"] ** 3) * st["h_na_re"] * (v_re - 50.0)
            an_re, bn_re = _k_rates(v_re + 55.0)
            i_k_re = 20.0 * (st["n_k_re"] ** 4) * (v_re + 100.0)
            v_t_re = v_re + 4.0
            m_t_inf_re = 1.0 / (1.0 + jnp.exp(-(v_t_re + 50.0) / 7.4))
            tau_m_re = (3.0 + 1.0 / (jnp.exp((v_t_re + 25.0) / 10.0) + jnp.exp(-(v_t_re + 100.0) / 15.0))) / 6.81
            h_t_inf_re = 1.0 / (1.0 + jnp.exp((v_t_re + 78.0) / 5.0))
            tau_h_re = (85.0 + 1.0 / (jnp.exp((v_t_re + 46.0) / 4.0) + jnp.exp(-(v_t_re + 405.0) / 50.0))) / 3.73
            i_t_re = 3.0 * (st["m_t_re"] ** 2) * st["h_t_re"] * (v_re - 120.0)
            i_leak_re = 0.05 * (v_re + 90.0)

            s_gabaa_mean = jnp.mean(st["s_gabaa"])
            s_gabaa_re_to_re = st["s_gabaa"] @ re_self_mask
            s_ampa_mean = jnp.mean(st["s_ampa"])
            g4 = st["g_gabab"] ** 4
            gabab_mean = jnp.mean(g4 / (g4 + 100.0))

            dv_tc = i_app - i_na_tc - i_k_tc - i_t_tc - i_h_tc - i_leak_tc - i_kleak_tc - cfg.g_gabaa_base * spm * s_gabaa_mean * (v_tc + 80.0) - cfg.g_gabab * gabab_mean * (v_tc + 95.0)
            dv_re = i_app - i_na_re - i_k_re - i_t_re - i_leak_re - cfg.g_ampa * s_ampa_mean * (v_re - e_ampa) - cfg.g_gabaa_base * spm * s_gabaa_re_to_re * (v_re + 80.0)

            dca_tc = jnp.maximum(-10.0 * i_t_tc / (2.0 * f_ca), 0.0) + (0.00024 - st["ca_tc"]) / 5.0
            dc1 = ((1.0 - h_inf_h) / tau_s_h) * st["o1_h"] - (h_inf_h / tau_s_h) * st["c1_h"]
            dp0 = 0.0004 * (1.0 - st["p0_h"]) - 0.0004 * ((st["ca_tc"] / 0.002) ** 4) * st["p0_h"]
            p_term = (1.0 - st["p0_h"]) if cfg.swapped_ih else st["p0_h"]
            do1 = 0.001 * (1.0 - st["c1_h"] - st["o1_h"]) - 0.001 * (p_term / 0.01) * st["o1_h"]
            trans_tc = 1.0 + jnp.tanh(v_tc / 4.0)
            trans_re = 1.0 + jnp.tanh(v_re / 4.0)
            ds_ampa = 5.0 * trans_tc * (1.0 - st["s_ampa"]) - st["s_ampa"] / 2.0
            ds_gabaa = 2.0 * trans_re * (1.0 - st["s_gabaa"]) - st["s_gabaa"] / (cfg.tau_gabaa_base * spm)
            dr_gabab = 0.5 * (2.0 * trans_re) * (1.0 - st["r_gabab"]) - 0.0012 * st["r_gabab"]
            dg_gabab = 0.18 * st["r_gabab"] - 0.034 * st["g_gabab"]

            nxt = {
                "v_tc": v_tc + dt * dv_tc,
                "m_na_tc": jnp.clip(st["m_na_tc"] + dt * (am_tc * (1.0 - st["m_na_tc"]) - bm_tc * st["m_na_tc"]), 0.0, 1.0),
                "h_na_tc": jnp.clip(st["h_na_tc"] + dt * (ah_tc * (1.0 - st["h_na_tc"]) - bh_tc * st["h_na_tc"]), 0.0, 1.0),
                "n_k_tc": jnp.clip(st["n_k_tc"] + dt * (an_tc * (1.0 - st["n_k_tc"]) - bn_tc * st["n_k_tc"]), 0.0, 1.0),
                "h_t_tc": jnp.clip(st["h_t_tc"] + dt * ((h_t_inf_tc - st["h_t_tc"]) / tau_h_tc), 0.0, 1.0),
                "ca_tc": jnp.maximum(1e-12, st["ca_tc"] + dt * dca_tc),
                "c1_h": st["c1_h"] + dt * dc1,
                "p0_h": st["p0_h"] + dt * dp0,
                "o1_h": st["o1_h"] + dt * do1,
                "v_re": v_re + dt * dv_re,
                "m_na_re": jnp.clip(st["m_na_re"] + dt * (am_re * (1.0 - st["m_na_re"]) - bm_re * st["m_na_re"]), 0.0, 1.0),
                "h_na_re": jnp.clip(st["h_na_re"] + dt * (ah_re * (1.0 - st["h_na_re"]) - bh_re * st["h_na_re"]), 0.0, 1.0),
                "n_k_re": jnp.clip(st["n_k_re"] + dt * (an_re * (1.0 - st["n_k_re"]) - bn_re * st["n_k_re"]), 0.0, 1.0),
                "m_t_re": jnp.clip(st["m_t_re"] + dt * ((m_t_inf_re - st["m_t_re"]) / tau_m_re), 0.0, 1.0),
                "h_t_re": jnp.clip(st["h_t_re"] + dt * ((h_t_inf_re - st["h_t_re"]) / tau_h_re), 0.0, 1.0),
                "s_ampa": jnp.clip(st["s_ampa"] + dt * ds_ampa, 0.0, 1.0),
                "s_gabaa": jnp.clip(st["s_gabaa"] + dt * ds_gabaa, 0.0, 1.0),
                "r_gabab": jnp.clip(st["r_gabab"] + dt * dr_gabab, 0.0, 1.0),
                "g_gabab": jnp.maximum(0.0, st["g_gabab"] + dt * dg_gabab),
            }
            return nxt, None

        def _outer(st, _):
            st_e, _ = jax.lax.scan(_inner, st, None, length=inner_steps)
            return st_e, st_e["v_tc"][0]

        _, v0_tr = jax.lax.scan(_outer, st0, None, length=n_outer)
        return v0_tr

    @jax.jit
    def _vmap_run(s_v, g_v, i_v):
        return jax.vmap(_run_one)(s_v, g_v, i_v)

    v_batch = _vmap_run(
        jnp.asarray(spm_vec, dtype=jnp.float64),
        jnp.asarray(g_h_vec, dtype=jnp.float64),
        jnp.asarray(i_app_vec, dtype=jnp.float64),
    )
    return {"v_tc_0_batch": np.asarray(v_batch)}
