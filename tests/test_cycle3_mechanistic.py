"""Bounded mechanistic proofs on unresolved replication findings (Cycle 3)."""

from __future__ import annotations

import numpy as np


def test_vogels2011_anticorrelation_fixed_point_shift():
    """Prove inhibitory anti-correlation C_IE(u > 0) < 0 shifts fixed-point rate r_E* > rho0."""
    rng = np.random.default_rng(2011)
    dt_s = 0.001
    n_steps = 120_000  # 120 s
    tau_stdp = 0.020
    rho0 = 3.0
    alpha = 2.0 * rho0 * tau_stdp
    decay = np.exp(-dt_s / tau_stdp)

    # 1. Uncorrelated Poisson control: E[dw] = 0 => r_E* == rho0 (3.0 Hz)
    r_i = 10.0
    sp_i = rng.poisson(r_i * dt_s, size=n_steps) > 0
    sp_e_ctrl = rng.poisson(rho0 * dt_s, size=n_steps) > 0
    x_pre = 0.0
    x_post = 0.0
    dw_sum = 0.0
    for t in range(n_steps):
        x_pre *= decay
        x_post *= decay
        if sp_i[t]:
            dw_sum += x_post - alpha
            x_pre += 1.0
        if sp_e_ctrl[t]:
            dw_sum += x_pre
            x_post += 1.0
    drift_ctrl = dw_sum / (n_steps * dt_s * r_i * 2.0 * tau_stdp)
    assert abs(drift_ctrl) < 0.25

    # 2. Inhibitory anti-correlation at lag k >= 1: C_IE(u > 0) < 0 makes E[dw | r_E = rho0] < 0,
    # weakening inhibition until r_E* > rho0 (proving sign of shift, not the 4.13 Hz magnitude).
    tau_inh = 0.015
    suppress_amp = 0.75
    inh_kernel = np.concatenate([[0.0], np.exp(-np.arange(1, 80) * dt_s / tau_inh)])
    sp_i_2 = rng.poisson(r_i * dt_s, size=n_steps) > 0
    supp = np.convolve(sp_i_2.astype(float), inh_kernel)[:n_steps]
    mod = np.maximum(0.0, 1.0 - suppress_amp * np.clip(supp, 0.0, 1.0))
    mod_norm = mod / np.mean(mod)
    sp_e_at_rho0 = rng.random(n_steps) < (rho0 * mod_norm * dt_s)

    xp, xq, acc = 0.0, 0.0, 0.0
    for t in range(n_steps):
        xp *= decay
        xq *= decay
        if sp_i_2[t]:
            acc += xq - alpha
            xp += 1.0
        if sp_e_at_rho0[t]:
            acc += xp
            xq += 1.0
    drift_rho0 = acc / (n_steps * dt_s * r_i * 2.0 * tau_stdp)
    assert drift_rho0 < -0.20  # Negative dw reduces inhibition, pushing r_E* > rho0


def test_mazzoni2015_sgt1b_gamma_phase_discretization_bound():
    """Falsify pure ZOH/Euler discretization at dt=0.2 ms as source of ~22 deg gamma lag."""
    dt_s = 0.0002  # 0.2 ms
    freqs_hz = np.linspace(30.0, 80.0, 51)
    omega = 2.0 * np.pi * freqs_hz

    for tau_s in (0.002, 0.005):  # AMPA 2 ms, GABA 5 ms
        # Continuous 1/(1 + i*w*tau) vs ZOH discrete (1 - a)/(1 - a*exp(-i*w*dt))
        h_cont = 1.0 / (1.0 + 1j * omega * tau_s)
        a = np.exp(-dt_s / tau_s)
        h_disc = (1.0 - a) / (1.0 - a * np.exp(-1j * omega * dt_s))
        phase_diff_deg = np.degrees(np.angle(h_disc) - np.angle(h_cont))
        # ZOH discretization error alone is strictly < 3 deg (far smaller than ~22 deg);
        # dendritic/axial propagation delay remains an untested physical hypothesis.
        assert float(np.max(np.abs(phase_diff_deg))) < 3.0


def test_p056_deep_broadband_pole_damping_and_vip_sensitivity():
    """Verify reduced 5-state linearized laminar motif stays low-Q in 8-25 Hz until gain rises."""
    # Reduced 5-state linearized motif: [E_sup, PV_sup, E_deep, SOM_deep, VIP]
    tau_s = np.array([0.009, 0.006, 0.011, 0.009, 0.008])  # s -> 8-25 Hz oscillatory band
    W = np.array([
        [+0.55, -0.80, +0.15, -0.35, +0.00],
        [+0.70, -0.30, +0.10, -0.15, +0.00],
        [+0.25, -0.15, +0.55, -0.85, +0.00],
        [+0.10, -0.05, +0.75, -0.25, -0.45],
        [+0.20, +0.00, +0.15, -0.20, -0.10],
    ])

    def _jacobian(gain: float, vip_som: float) -> np.ndarray:
        Wm = W.copy()
        Wm[3, 4] = vip_som
        return (-np.eye(5) + gain * Wm) / tau_s[:, None]

    def _pole_q_and_hz(evals: np.ndarray) -> list[tuple[float, float]]:
        return [
            (float(abs(ev) / (2.0 * abs(ev.real))), float(abs(ev.imag) / (2.0 * np.pi)))
            for ev in evals
            if abs(ev.imag) > 1e-6
        ]

    eig_base = np.linalg.eigvals(_jacobian(gain=1.0, vip_som=-0.45))
    assert np.all(eig_base.real < 0.0)
    osc_base = _pole_q_and_hz(eig_base)
    assert osc_base
    assert any(8.0 <= f_hz <= 25.0 for _, f_hz in osc_base)
    # Q < 1/sqrt(2): damped focus without resonant magnitude peak in |H(i*omega)|
    assert max(q for q, _ in osc_base) < 1.0 / np.sqrt(2.0)

    # VIP -> SOM disinhibition increases steady-state E_deep susceptibility in the linear motif
    dc_base = np.linalg.solve(-_jacobian(1.0, -0.45), np.array([0.0, 0.0, 0.0, 0.0, 1.0]))[2]
    dc_strong = np.linalg.solve(-_jacobian(1.0, -0.75), np.array([0.0, 0.0, 0.0, 0.0, 1.0]))[2]
    assert dc_strong > dc_base

    # Elevated gain remains stable while pushing 8-25 Hz poles to Q > 1.0
    eig_hi = np.linalg.eigvals(_jacobian(gain=2.2, vip_som=-0.45))
    assert np.all(eig_hi.real < 0.0)
    osc_hi = _pole_q_and_hz(eig_hi)
    assert any(q > 1.0 and 8.0 <= f_hz <= 25.0 for q, f_hz in osc_hi)
