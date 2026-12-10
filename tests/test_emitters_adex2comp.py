"""Qualification and regression tests for ``jaxfne.emitters_adex2comp`` (Phase A).

Covers Q1-Q8, Qualifications A/B/C, linear substep vs complete nonlinear
integrator stability, kernel_lfp passive cable equivalence, network parity
against ``simulate_adex``, per-edge vs per-receptor compartment routing,
same-step and scheduled external drive, group streaming, and fail-closed
parameter validation.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import emitters_adex as ea
from jaxfne import emitters_adex2comp as ea2
from jaxfne.fields.kernel_lfp import cable_cell, passive_membrane_currents

_REV = (0.0, -80.0, -80.0)
_TAU = (2.0, 8.0, 15.0)


def _default_dtype():
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def _poisson_conductance_trains(
    n_steps: int,
    dt_ms: float,
    seed: int,
    rates_hz: tuple[float, ...] = (40.0, 20.0, 12.0),
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = (2.5, 5.0, 5.0)
    g = np.zeros((n_steps, len(rates_hz)), dtype=np.float64)
    for c, (rate, w_nS, tau) in enumerate(zip(rates_hz, weights, _TAU)):
        dec = math.exp(-dt_ms / tau)
        hits = rng.random(n_steps) < (rate * dt_ms * 1e-3)
        acc = 0.0
        for t in range(n_steps):
            acc = acc * dec + (w_nS if hits[t] else 0.0)
            g[t, c] = acc
    return g


def _step_sequence(
    p2: ea2.AdEx2CompParams,
    n_steps: int,
    dt_ms: float,
    *,
    I_ext_s: np.ndarray | float = 0.0,
    I_ext_d: np.ndarray | float = 0.0,
    g_s: np.ndarray | None = None,
    g_d: np.ndarray | None = None,
    rev_mV: tuple[float, ...] = _REV,
    dtype=None,
    V0_s: float | None = None,
    V0_d: float | None = None,
) -> dict[str, np.ndarray]:
    if dtype is None:
        dtype = _default_dtype()
    r_cnt = len(rev_mV)
    comp_is_dend = jnp.asarray([False] * r_cnt + [True] * r_cnt, dtype=jnp.bool_)
    rev_j = jnp.asarray(list(rev_mV) + list(rev_mV), dtype=dtype)
    Is_arr = np.broadcast_to(np.asarray(I_ext_s, dtype=np.float64), (n_steps,))
    Id_arr = np.broadcast_to(np.asarray(I_ext_d, dtype=np.float64), (n_steps,))
    gs_arr = np.zeros((n_steps, r_cnt), dtype=np.float64) if g_s is None else np.asarray(g_s, dtype=np.float64)
    gd_arr = np.zeros((n_steps, r_cnt), dtype=np.float64) if g_d is None else np.asarray(g_d, dtype=np.float64)
    g_all = jnp.asarray(np.concatenate([gs_arr, gd_arr], axis=1)[:, None, :], dtype=dtype)
    Is_j = jnp.asarray(Is_arr[:, None], dtype=dtype)
    Id_j = jnp.asarray(Id_arr[:, None], dtype=dtype)

    Vs0 = jnp.asarray(p2.ELs_mV if V0_s is None else [V0_s], dtype=dtype)
    Vd0 = jnp.asarray(p2.ELd_mV if V0_d is None else [V0_d], dtype=dtype)
    w0 = jnp.zeros((1,), dtype=dtype)
    ref0 = jnp.zeros((1,), dtype=jnp.int32)

    def _body(carry, x):
        g_t, is_t, id_t = x
        nxt, spk, diag = ea2.adex2comp_step(
            carry, g_t, rev_j, comp_is_dend, is_t, id_t, p2, dt_ms=dt_ms
        )
        return nxt, (
            nxt[0][0],
            nxt[1][0],
            nxt[2][0],
            spk[0],
            diag["I_ax_solved"][0],
            diag["I_ax_raw"][0],
            diag["I_ax_active"][0],
            diag["I_reset_pA"][0],
            diag["Im_s"][0],
            diag["Im_d"][0],
        )

    _, out = jax.lax.scan(_body, (Vs0, Vd0, w0, ref0), (g_all, Is_j, Id_j))
    keys = (
        "V_s",
        "V_d",
        "w",
        "spikes",
        "I_ax_solved",
        "I_ax_raw",
        "I_ax_active",
        "I_reset_pA",
        "Im_s",
        "Im_d",
    )
    return {k: np.asarray(v) for k, v in zip(keys, out)}


@pytest.mark.x64
def test_q1_decoupling_gc_zero_and_1comp():
    """Q1: g_c = 0 guarantees bitwise 0.0 mV somatic invariance across float64 and float32."""
    dt = 0.1
    n_steps = 2500
    t_ms = np.arange(n_steps) * dt
    I_s = 120.0 + 40.0 * np.sin(2.0 * np.pi * 12.0 * t_ms * 1e-3)
    I_d = 350.0 + 180.0 * np.cos(2.0 * np.pi * 25.0 * t_ms * 1e-3)
    base = ea.make_adex_params(["E"])

    for dtype, np_dtype in ((jnp.float64, np.float64), (jnp.float32, np.float32)):
        p_zero_base = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=0.0)
        p_zero = jax.tree_util.tree_map(
            lambda x: x.astype(dtype) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
            p_zero_base,
        )
        r_quiet = ea2.simulate_adex2comp(
            p_zero,
            n_steps=n_steps,
            dt_ms=dt,
            decay="exp",
            I_ext_s_pA=I_s[:, None].astype(np_dtype),
            I_ext_d_pA=np.zeros((n_steps, 1), np_dtype),
            record_v=True,
        )
        assert r_quiet["V_s_mV"].dtype == dtype
        r_driven = ea2.simulate_adex2comp(
            p_zero,
            n_steps=n_steps,
            dt_ms=dt,
            decay="exp",
            I_ext_s_pA=I_s[:, None].astype(np_dtype),
            I_ext_d_pA=I_d[:, None].astype(np_dtype),
            record_v=True,
        )
        assert np.max(np.abs(r_driven["V_s_mV"] - r_quiet["V_s_mV"])) == 0.0
        assert np.array_equal(r_driven["spikes"], r_quiet["spikes"])
        assert np.max(np.abs(r_driven["I_ax_solved_pA"])) == 0.0
        assert np.max(np.abs(r_driven["V_d_mV"] - r_quiet["V_d_mV"])) > 10.0

    # Planted falsifier: non-zero coupling breaks somatic invariance
    p_coupled_base = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=1e-2)
    p_coupled = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        p_coupled_base,
    )
    r_c = ea2.simulate_adex2comp(
        p_coupled,
        n_steps=n_steps,
        dt_ms=dt,
        decay="exp",
        I_ext_s_pA=I_s[:, None],
        I_ext_d_pA=I_d[:, None],
        record_v=True,
    )
    r_q = ea2.simulate_adex2comp(
        p_zero,
        n_steps=n_steps,
        dt_ms=dt,
        decay="exp",
        I_ext_s_pA=I_s[:, None],
        I_ext_d_pA=np.zeros((n_steps, 1)),
        record_v=True,
    )
    assert np.max(np.abs(r_c["V_s_mV"] - r_q["V_s_mV"])) > 1e-3


@pytest.mark.x64
def test_q2_isopotential_reduction_and_qualification_a_contrast():
    """Q2 + Qual A: matched partition converges O(1/g_c) to 1-comp; unadjusted dendrite doubles load."""
    dt = 0.05
    n_steps = 4000
    t_ms = np.arange(n_steps) * dt
    I_s_sub = 40.0 + 20.0 * np.sin(2.0 * np.pi * 10.0 * t_ms * 1e-3)
    I_d_sub = 30.0 + 15.0 * np.cos(2.0 * np.pi * 17.0 * t_ms * 1e-3)
    g_s = _poisson_conductance_trains(n_steps, dt, seed=201, rates_hz=(10.0, 15.0, 5.0))
    g_d = _poisson_conductance_trains(n_steps, dt, seed=202, rates_hz=(15.0, 5.0, 20.0))

    base = ea.make_adex_params(["E"])
    p_1c = ea2.make_adex2comp_matched_params(base, alpha_soma=1.0, g_c_nS=0.0)
    ref_sub = _step_sequence(p_1c, n_steps, dt, I_ext_s=I_s_sub + I_d_sub, g_s=g_s + g_d)
    ref_spk = _step_sequence(p_1c, n_steps, dt, I_ext_s=I_s_sub + 140.0 + I_d_sub, g_s=g_s + g_d)

    gaps = []
    diffs = []
    for gc in (1.0, 10.0, 100.0, 1000.0, 10000.0, 1e6):
        p = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=gc)
        r_sub = _step_sequence(p, n_steps, dt, I_ext_s=I_s_sub, I_ext_d=I_d_sub, g_s=g_s, g_d=g_d)
        gaps.append(float(np.max(np.abs(r_sub["V_s"] - r_sub["V_d"]))))
        diffs.append(float(np.max(np.abs(r_sub["V_s"] - ref_sub["V_s"]))))

    assert all(gaps[i + 1] < gaps[i] for i in range(len(gaps) - 1))
    assert gaps[-1] < 5e-4
    assert diffs[-1] < 5e-4

    p_iso = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=1e6)
    r_spk = _step_sequence(p_iso, n_steps, dt, I_ext_s=I_s_sub + 140.0, I_ext_d=I_d_sub, g_s=g_s, g_d=g_d)
    assert int(np.sum(r_spk["spikes"])) == int(np.sum(ref_spk["spikes"])) > 0

    # Qualification A contrast: unadjusted (Cs=200, Cd=200, gLs=10, gLd=10) doubles C_eff & gL_eff
    p_unadj = ea2.make_adex2comp_explicit_params(
        ["E"], Cs_pF=200.0, Cd_pF=200.0, gLs_nS=10.0, gLd_nS=10.0, gc_nS=1e6
    )
    r_unadj = _step_sequence(p_unadj, n_steps, dt, I_ext_s=I_s_sub, I_ext_d=I_d_sub, g_s=g_s, g_d=g_d)
    assert float(np.max(np.abs(r_unadj["V_s"] - ref_sub["V_s"]))) > 1.0

    base_doubled = ea.make_adex_params(["E"], overrides={"E": {"C_pF": 400.0, "gL_nS": 20.0}})
    p_1c_doubled = ea2.make_adex2comp_matched_params(base_doubled, alpha_soma=1.0, g_c_nS=0.0)
    ref_doubled = _step_sequence(p_1c_doubled, n_steps, dt, I_ext_s=I_s_sub + I_d_sub, g_s=g_s + g_d)
    assert float(np.max(np.abs(r_unadj["V_s"] - ref_doubled["V_s"]))) < 5e-4


def test_q2_isopotential_reduction_f32():
    """Q2 in default float32 (CPU/GPU): monotone O(1/g_c) reduction within float32 precision."""
    dt = 0.05
    n_steps = 2000
    t_ms = np.arange(n_steps) * dt
    I_s_sub = 40.0 + 20.0 * np.sin(2.0 * np.pi * 10.0 * t_ms * 1e-3)
    I_d_sub = 30.0 + 15.0 * np.cos(2.0 * np.pi * 17.0 * t_ms * 1e-3)
    base = ea.make_adex_params(["E"])
    p_1c = ea2.make_adex2comp_matched_params(base, alpha_soma=1.0, g_c_nS=0.0)
    ref_sub = _step_sequence(p_1c, n_steps, dt, I_ext_s=I_s_sub + I_d_sub, dtype=jnp.float32)
    ref_spk = _step_sequence(p_1c, n_steps, dt, I_ext_s=I_s_sub + 140.0 + I_d_sub, dtype=jnp.float32)

    gaps = []
    diffs = []
    for gc in (1.0, 100.0, 1e6):
        p = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=gc)
        r_sub = _step_sequence(p, n_steps, dt, I_ext_s=I_s_sub, I_ext_d=I_d_sub, dtype=jnp.float32)
        gaps.append(float(np.max(np.abs(r_sub["V_s"] - r_sub["V_d"]))))
        diffs.append(float(np.max(np.abs(r_sub["V_s"] - ref_sub["V_s"]))))

    assert gaps[1] < gaps[0] and gaps[2] < gaps[1]
    assert gaps[-1] < 2e-3
    assert diffs[-1] < 2e-3
    p_iso = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=1e6)
    r_spk = _step_sequence(p_iso, n_steps, dt, I_ext_s=I_s_sub + 140.0, I_ext_d=I_d_sub, dtype=jnp.float32)
    assert int(np.sum(r_spk["spikes"])) == int(np.sum(ref_spk["spikes"])) > 0


@pytest.mark.x64
def test_q3_analytical_impedance_reciprocity_and_kernel_lfp_crosscheck():
    """Q3: Passive impedance matches Z(omega) = [G + i*omega*C]^{-1} and kernel_lfp CableCell."""
    p = ea2.make_adex2comp_explicit_params(
        ["E"],
        Cs_pF=100.0,
        Cd_pF=100.0,
        gLs_nS=5.0,
        gLd_nS=5.0,
        gc_nS=10.0,
        overrides={"E": {"a_nS": 0.0, "Delta_mV": 0.0, "Vpeak_mV": 1e6}},
    )
    G_mat = np.array([[15.0, -10.0], [-10.0, 15.0]], dtype=np.float64)
    C_mat = np.diag([100.0, 100.0])
    freqs = (5.0, 10.0, 20.0, 40.0, 80.0, 120.0)

    errs = []
    for dt_ms in (0.2, 0.1, 0.05, 0.025):
        T_ms = 2000.0
        n_steps = int(round(T_ms / dt_ms))
        i_burn = n_steps // 2
        t_ms = np.arange(n_steps) * dt_ms
        max_rel = 0.0
        for f in freqs:
            om = 2.0 * math.pi * f * 1e-3
            Z_ana = np.linalg.inv(G_mat + 1j * om * C_mat)
            assert abs(Z_ana[0, 1] - Z_ana[1, 0]) < 1e-12
            I_amp = 20.0
            I_cos = I_amp * np.cos(2.0 * math.pi * f * (t_ms + dt_ms) * 1e-3)
            rs = _step_sequence(p, n_steps, dt_ms, I_ext_s=I_cos, I_ext_d=0.0)
            rd = _step_sequence(p, n_steps, dt_ms, I_ext_s=0.0, I_ext_d=I_cos)
            kern = np.exp(-1j * 2.0 * math.pi * f * (t_ms[i_burn:] + dt_ms) * 1e-3)
            norm = 2.0 / (kern.size * I_amp)
            Z_ss = norm * np.sum((rs["V_s"][i_burn:] - -65.0) * kern)
            Z_ds = norm * np.sum((rs["V_d"][i_burn:] - -65.0) * kern)
            Z_sd = norm * np.sum((rd["V_s"][i_burn:] - -65.0) * kern)
            Z_dd = norm * np.sum((rd["V_d"][i_burn:] - -65.0) * kern)
            for z_sim, z_ref in ((Z_ss, Z_ana[0, 0]), (Z_ds, Z_ana[1, 0]), (Z_sd, Z_ana[0, 1]), (Z_dd, Z_ana[1, 1])):
                max_rel = max(max_rel, float(abs(z_sim - z_ref) / abs(z_ref)))
        errs.append(max_rel)

    assert all(errs[i + 1] < errs[i] for i in range(len(errs) - 1))
    assert errs[-1] < 0.02

    # Cross-check against kernel_lfp.passive_membrane_currents on a matched 2-comp CableCell
    cell = cable_cell([
        {"z0": 500.0, "z1": 400.0, "diam": 10.0, "n": 1, "parent": -1},
        {"z0": 400.0, "z1": 300.0, "diam": 10.0, "n": 1, "parent": 0},
    ])
    cm = 1.0  # uF/cm2
    rm = 10000.0  # ohm*cm2 -> tau_m = 10 ms
    ra = 150.0
    c_nF = cm * cell.area_cm2 * 1e3
    gl_uS = cell.area_cm2 / rm * 1e6
    r_half = ra * (cell.length * 1e-4 / 2.0) / (np.pi * (cell.diam * 1e-4 / 2.0) ** 2)
    gc_uS = 1e6 / (r_half[0] + r_half[1])
    # Convert nF -> pF (*1e3), uS -> nS (*1e3), nA -> pA (*1e3)
    p_cable = ea2.make_adex2comp_explicit_params(
        ["E"],
        Cs_pF=float(c_nF[0] * 1e3),
        Cd_pF=float(c_nF[1] * 1e3),
        gLs_nS=float(gl_uS[0] * 1e3),
        gLd_nS=float(gl_uS[1] * 1e3),
        gc_nS=float(gc_uS * 1e3),
        ELs_mV=0.0,
        ELd_mV=0.0,
        overrides={"E": {"a_nS": 0.0, "Delta_mV": 0.0, "Vreset_mV": 0.0, "Vpeak_mV": 1e6}},
    )
    dt_c = 0.01
    n_c = 1000
    v_ref, im_ref = passive_membrane_currents(
        cell, np.array([0.0, 1.0]), tau_syn_ms=5.0, dt_ms=dt_c, n_steps=n_c,
        cm_uF_cm2=cm, rm_ohm_cm2=rm, ra_ohm_cm=ra,
    )
    t_c = np.arange(n_c) * dt_c
    I_d_pA = 1000.0 * np.exp(-(t_c + 0.5 * dt_c) / 5.0)
    r_c = _step_sequence(p_cable, n_c, dt_c, I_ext_s=0.0, I_ext_d=I_d_pA)
    # Compare post-step trajectory (expm shifts by 1 dt step relative to initial V=0;
    # fast axial mode tau_ax ~ 0.03 ms gives ~0.025 mV O(dt) transient difference)
    assert float(np.max(np.abs(r_c["V_s"][:-1] - v_ref[1:, 0]))) < 0.05
    assert float(np.max(np.abs(r_c["V_d"][:-1] - v_ref[1:, 1]))) < 0.05
    assert float(np.max(np.abs(im_ref.sum(axis=1)))) < 1e-12


@pytest.mark.x64
def test_q4_capacitance_weighted_charge_conservation_and_kirchhoff():
    """Q4: Asymmetric C_s/C_d conserves C_s*V_s + C_d*V_d and Kirchhoff Im_s + Im_d == 0."""
    # Pure axial relaxation (gL_s -> eps, gL_d = 0) to test capacitance-weighted charge conservation
    p_pure = ea2.make_adex2comp_explicit_params(
        ["E"],
        Cs_pF=60.0,
        Cd_pF=140.0,
        gLs_nS=1e-15,
        gLd_nS=0.0,
        gc_nS=25.0,
        ELs_mV=-65.0,
        ELd_mV=-65.0,
        overrides={"E": {"a_nS": 0.0, "Delta_mV": 0.0, "Vpeak_mV": 1e6}},
    )
    r_pure = _step_sequence(p_pure, 500, 0.1, V0_s=-70.0, V0_d=-50.0)
    q0 = 60.0 * (-70.0) + 140.0 * (-50.0)
    q_traj = 60.0 * r_pure["V_s"] + 140.0 * r_pure["V_d"]
    q_tol = 1e-9 if jax.config.jax_enable_x64 else 0.05
    assert float(np.max(np.abs(q_traj - q0))) < q_tol
    v_eq = q0 / 200.0  # -56.0 mV
    assert abs(float(r_pure["V_s"][-1]) - v_eq) < 1e-4
    assert abs(float(r_pure["V_d"][-1]) - v_eq) < 1e-4

    # Full spiking + refractory Kirchhoff conservation with asymmetric compartments
    dt = 0.05
    n_steps = 6000
    g_s = _poisson_conductance_trains(n_steps, dt, seed=401)
    g_d = _poisson_conductance_trains(n_steps, dt, seed=402)
    p_asym = ea2.make_adex2comp_explicit_params(
        ["E"], Cs_pF=120.0, Cd_pF=280.0, gLs_nS=6.0, gLd_nS=14.0, gc_nS=15.0
    )
    r_spk = _step_sequence(p_asym, n_steps, dt, I_ext_s=340.0, I_ext_d=150.0, g_s=g_s, g_d=g_d)
    assert int(np.sum(r_spk["spikes"])) > 5
    max_kcl = float(np.max(np.abs(r_spk["Im_s"] + r_spk["Im_d"])))
    kcl_tol = 1e-9 if jax.config.jax_enable_x64 else 0.2
    assert max_kcl < kcl_tol


@pytest.mark.x64
def test_q5_numerical_dt_convergence_and_charge_covariance():
    """Q5: Monotone O(dt) convergence for V_s and V_d and exact realized-charge covariance."""
    T_ms = 400.0
    p = ea2.make_adex2comp_matched_params(ea.make_adex_params(["E"]), alpha_soma=0.5, g_c_nS=10.0)
    dts = (0.2, 0.1, 0.05, 0.025, 0.0125)
    runs = {}
    max_cov_err = 0.0
    for dt in dts:
        n_steps = int(round(T_ms / dt))
        t_ms = np.arange(n_steps) * dt
        g_s = np.stack([
            3.0 + 1.5 * np.sin(2.0 * math.pi * 15.0 * t_ms * 1e-3),
            4.0 + 2.0 * np.cos(2.0 * math.pi * 65.0 * t_ms * 1e-3),
            2.0 + 1.0 * np.sin(2.0 * math.pi * 18.0 * t_ms * 1e-3),
        ], axis=1)
        g_d = np.stack([
            4.0 + 2.0 * np.cos(2.0 * math.pi * 20.0 * t_ms * 1e-3),
            1.0 + 0.5 * np.sin(2.0 * math.pi * 70.0 * t_ms * 1e-3),
            6.0 + 3.0 * np.cos(2.0 * math.pi * 16.0 * t_ms * 1e-3),
        ], axis=1)
        res = _step_sequence(p, n_steps, dt, I_ext_s=110.0, I_ext_d=80.0, g_s=g_s, g_d=g_d)
        for ci, rev in enumerate(_REV):
            q_exact = float(np.sum(g_d[:, ci] * (rev - res["V_d"])) * dt * 1e-3)
            cov_gv = float(np.mean((g_d[:, ci] - np.mean(g_d[:, ci])) * (res["V_d"] - np.mean(res["V_d"]))))
            q_decomp = T_ms * 1e-3 * (float(np.mean(g_d[:, ci])) * (rev - float(np.mean(res["V_d"]))) - cov_gv)
            max_cov_err = max(max_cov_err, abs(q_exact - q_decomp) / max(abs(q_exact), 1.0))
        runs[dt] = res

    cov_tol = 1e-13 if jax.config.jax_enable_x64 else 1e-6
    assert max_cov_err < cov_tol
    ref = runs[0.0125]
    rmse_s, rmse_d = [], []
    for dt in dts[:-1]:
        stride = int(round(dt / 0.0125))
        idx = np.arange(stride - 1, ref["V_s"].size, stride)
        rmse_s.append(float(np.sqrt(np.mean((runs[dt]["V_s"] - ref["V_s"][idx]) ** 2))))
        rmse_d.append(float(np.sqrt(np.mean((runs[dt]["V_d"] - ref["V_d"][idx]) ** 2))))
    assert all(rmse_s[i + 1] < rmse_s[i] for i in range(len(rmse_s) - 1))
    assert all(rmse_d[i + 1] < rmse_d[i] for i in range(len(rmse_d) - 1))


@pytest.mark.x64
def test_q6_existing_adex_single_cell_and_network_parity():
    """Q6: Matches emitters_adex.adex_step and simulate_adex at alpha_soma=1.0 / g_c=0."""
    # Single-cell subthreshold and f-I parity against adex_step
    base = ea.make_adex_params(["E"])
    p_iso = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=1e6)
    p_1c = ea2.make_adex2comp_matched_params(base, alpha_soma=1.0, g_c_nS=0.0)

    def _run_1c(I_pA: float, n_s: int, dt_val: float):
        dt_j = _default_dtype()
        V = jnp.array([-65.0], dtype=dt_j)
        w = jnp.array([0.0], dtype=dt_j)
        ref = jnp.array([0], dtype=jnp.int32)
        I_vec = jnp.array([I_pA], dtype=dt_j)

        def _b(carry, _):
            nxt, spk = ea.adex_step(carry, I_vec, base, dt_val)
            return nxt, (nxt[0][0], spk[0])

        _, (vs, spks) = jax.lax.scan(_b, (V, w, ref), None, length=n_s)
        return np.asarray(vs), int(np.sum(spks))

    v_1c, _ = _run_1c(100.0, 8000, 0.025)
    r_1c = _step_sequence(p_1c, 8000, 0.025, I_ext_s=100.0)
    r_iso = _step_sequence(p_iso, 8000, 0.025, I_ext_s=100.0)
    assert float(np.sqrt(np.mean((r_1c["V_s"] - v_1c) ** 2))) < 5e-3
    assert float(np.sqrt(np.mean((r_iso["V_s"] - v_1c) ** 2))) < 5e-3

    for cur in (0.0, 100.0, 220.0, 320.0):
        _, s_ref = _run_1c(cur, 5000, 0.1)
        s_iso = int(np.sum(_step_sequence(p_iso, 5000, 0.1, I_ext_s=cur)["spikes"]))
        assert abs(s_ref - s_iso) <= 1

    # Network parity: N=32 sparse network against simulate_adex across delivery/step_order/decay
    N = 32
    rng = np.random.default_rng(606)
    labels = ["E"] * 24 + ["PV"] * 8
    net_base = ea.make_adex_params(labels)
    pre = rng.integers(0, N, size=160, dtype=np.int32)
    post = rng.integers(0, N, size=160, dtype=np.int32)
    rec = (pre >= 24).astype(np.int32)
    w_nS = np.where(rec == 0, 1.8, 4.5).astype(np.float64)
    delay = rng.integers(1, 6, size=160, dtype=np.int32)
    ext_t = np.arange(0, 24, dtype=np.int32)
    key = jax.random.PRNGKey(17)

    for decay in ("exp", "euler"):
        for step_order in ("default", "brian2"):
            for delivery in ("all_edges", "event"):
                ref_net = ea.simulate_adex(
                    net_base,
                    n_steps=400,
                    dt_ms=0.1,
                    edge_pre=pre,
                    edge_post=post,
                    edge_weight_nS=w_nS,
                    edge_receptor=rec,
                    edge_delay_steps=delay,
                    receptor_reversal_mV=(0.0, -80.0),
                    receptor_tau_ms=(2.0, 8.0),
                    decay=decay,
                    step_order=step_order,
                    ext_targets=ext_t,
                    ext_lambda=0.05,
                    ext_weight_nS=2.0,
                    ext_receptor=0,
                    ext_delay_steps=2,
                    key=key,
                    record_v=True,
                    edge_delivery=delivery,
                )
                comp_net = ea2.simulate_adex2comp(
                    net_base,
                    n_steps=400,
                    dt_ms=0.1,
                    alpha_soma=1.0,
                    g_c_nS=0.0,
                    receptor_comp=(0, 0),
                    edge_pre=pre,
                    edge_post=post,
                    edge_weight_nS=w_nS,
                    edge_receptor=rec,
                    edge_delay_steps=delay,
                    receptor_reversal_mV=(0.0, -80.0),
                    receptor_tau_ms=(2.0, 8.0),
                    decay=decay,
                    step_order=step_order,
                    ext_targets=ext_t,
                    ext_lambda=0.05,
                    ext_weight_nS=2.0,
                    ext_receptor=0,
                    ext_delay_steps=2,
                    key=key,
                    record_v=True,
                    edge_delivery=delivery,
                )
                assert np.array_equal(np.asarray(comp_net["spikes"]), np.asarray(ref_net["spikes"]))
                assert float(np.max(np.abs(np.asarray(comp_net["V_s_mV"]) - np.asarray(ref_net["V_mV"])))) < 0.1


def test_q7_q8_targeting_sensitivity_receptor_and_edge_comp():
    """Q7/Q8: Dendritic vs somatic SST targeting sensitivity and edge_compartment equivalence."""
    dt = 0.1
    n_steps = 4000
    g_ampa_d = _poisson_conductance_trains(n_steps, dt, seed=701, rates_hz=(140.0, 0.0, 0.0))
    g_sst = _poisson_conductance_trains(n_steps, dt, seed=702, rates_hz=(0.0, 0.0, 60.0))
    base = ea.make_adex_params(["E"])

    # Q8 negative control at g_c = 0
    p0 = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=0.0)
    r_no = _step_sequence(p0, n_steps, dt, I_ext_s=230.0, g_d=g_ampa_d)
    r_dsst = _step_sequence(p0, n_steps, dt, I_ext_s=230.0, g_d=g_ampa_d + g_sst)
    assert float(np.max(np.abs(r_dsst["V_s"] - r_no["V_s"]))) == 0.0
    assert np.array_equal(r_dsst["spikes"], r_no["spikes"])

    # Q7 positive control at g_c = 5, 10, 20 nS
    for gc in (5.0, 10.0, 20.0):
        pg = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=gc)
        r_t0 = _step_sequence(pg, n_steps, dt, I_ext_s=230.0, g_d=g_ampa_d + g_sst)
        r_t1 = _step_sequence(pg, n_steps, dt, I_ext_s=230.0, g_s=g_sst, g_d=g_ampa_d)
        assert float(np.max(np.abs(r_t0["V_s"] - r_t1["V_s"]))) > 0.5
        assert float(np.sqrt(np.mean(r_t0["I_ax_solved"] ** 2))) > 5.0

    # Sparse network equivalence: receptor_comp=(0, 1) vs edge_compartment=(0, 1)
    p_net = ea2.make_adex2comp_matched_params(ea.make_adex_params(["E", "E"]), alpha_soma=0.5, g_c_nS=15.0)
    common = dict(
        n_steps=200,
        dt_ms=0.1,
        edge_pre=np.array([0, 0], dtype=np.int32),
        edge_post=np.array([1, 1], dtype=np.int32),
        edge_weight_nS=np.array([8.0, 6.0]),
        edge_receptor=np.array([0, 1], dtype=np.int32),
        edge_delay_steps=np.array([1, 1], dtype=np.int32),
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 12.0),
        decay="exp",
        I_ext_s_pA=np.array([260.0, 0.0]),
        record_v=True,
    )
    r_rc = ea2.simulate_adex2comp(p_net, receptor_comp=(0, 1), **common)
    r_ec = ea2.simulate_adex2comp(p_net, edge_compartment=np.array([0, 1], dtype=np.int32), **common)
    assert np.max(np.abs(np.asarray(r_rc["V_s_mV"]) - np.asarray(r_ec["V_s_mV"]))) == 0.0
    assert np.max(np.abs(np.asarray(r_rc["V_d_mV"]) - np.asarray(r_ec["V_d_mV"]))) == 0.0

    # ext_comp=0 vs ext_comp=1 sensitivity
    ext_kw = dict(
        n_steps=200,
        dt_ms=0.1,
        receptor_comp=(0,),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        ext_targets=np.array([0], dtype=np.int32),
        ext_lambda=0.4,
        ext_weight_nS=5.0,
        ext_receptor=0,
        ext_delay_steps=1,
        key=jax.random.PRNGKey(9),
        record_v=True,
    )
    p_one = ea2.make_adex2comp_matched_params(ea.make_adex_params(["E"]), alpha_soma=0.5, g_c_nS=10.0)
    r_es = ea2.simulate_adex2comp(p_one, ext_comp=0, **ext_kw)
    r_ed = ea2.simulate_adex2comp(p_one, ext_comp=1, **ext_kw)
    assert float(np.max(np.abs(np.asarray(r_es["V_d_mV"]) - np.asarray(r_ed["V_d_mV"])))) > 1.0


@pytest.mark.x64
def test_spike_reset_current_accounting_qualification_b():
    """Qual B: Explicit I_ax_solved, I_ax_raw, I_ax_active, I_reset_pA separation."""
    base = ea.make_adex_params(["E"])
    for gc in (20.0, 1e6):
        p = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=gc)
        r = _step_sequence(p, 1500, 0.1, I_ext_s=300.0, I_ext_d=50.0)
        spk = r["spikes"]
        assert int(np.sum(spk)) > 0
        # KCL holds at every step using Im_s, Im_d
        kcl_tol = 1e-9 if jax.config.jax_enable_x64 else 0.05
        assert float(np.max(np.abs(r["Im_s"] + r["Im_d"]))) < kcl_tol
        # Discontinuous reset current is strictly non-zero on spike steps and 0 elsewhere
        assert np.all(r["I_reset_pA"][spk] < 0.0)
        assert np.all(r["I_reset_pA"][~spk] == 0.0)
        # On spike steps, I_ax_active == 0 and I_ax_raw reflects reset jump while I_ax_solved is pre-reset
        assert np.all(r["I_ax_active"][spk] == 0.0)
        assert float(np.max(np.abs(r["I_ax_raw"][spk] - r["I_ax_solved"][spk]))) > 10.0


def test_linear_substep_vs_complete_nonlinear_stability():
    """D2 stability qualification: stiff linear substep stays finite; Euler decay/w limits explicit."""
    base = ea.make_adex_params(["E"])
    p_stiff = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=1e6)
    g_huge = np.zeros((500, 3), dtype=np.float64)
    g_huge[:, 1] = 1e4  # 10 uS dendritic shunting conductance
    r_stiff = _step_sequence(p_stiff, 500, 0.1, I_ext_s=150.0, I_ext_d=300.0, g_d=g_huge, dtype=jnp.float32)
    assert np.all(np.isfinite(r_stiff["V_s"]))
    assert np.all(np.isfinite(r_stiff["V_d"]))
    assert float(np.max(np.abs(r_stiff["V_s"] - r_stiff["V_d"]))) < 0.5

    # Complete nonlinear integrator stability: Euler receptor decay dt >= tau is refused
    with pytest.raises(ValueError, match="decay='euler' requires receptor_tau_ms > dt_ms"):
        ea2.simulate_adex2comp(
            p_stiff,
            n_steps=10,
            dt_ms=2.0,
            receptor_comp=(0,),
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(2.0,),
            decay="euler",
        )


def test_fail_closed_validation_schedules_same_step_and_streaming():
    """Qual C + kernel completeness: fail-closed validation, ext_delay=0, schedules, streaming, JIT."""
    base = ea.make_adex_params(["E", "PV"])
    # Missing explicit alpha_soma / g_c_nS with AdExParams is refused
    with pytest.raises(ValueError, match="explicit alpha_soma and g_c_nS are required"):
        ea2.simulate_adex2comp(base, n_steps=10, dt_ms=0.1, decay="exp")

    # Non-None alpha_soma / g_c_nS with AdEx2CompParams is refused
    p2 = ea2.make_adex2comp_matched_params(base, alpha_soma=(0.5, 1.0), g_c_nS=(20.0, 0.0))
    with pytest.raises(ValueError, match="must be None when passing AdEx2CompParams"):
        ea2.simulate_adex2comp(p2, n_steps=10, dt_ms=0.1, alpha_soma=0.5, decay="exp")

    # 1-comp cell with Cd=0 refuses non-zero gLd or gc
    with pytest.raises(ValueError, match="Cd_pF == 0.0"):
        ea2.make_adex2comp_explicit_params(
            ["E"], Cs_pF=200.0, Cd_pF=0.0, gLs_nS=10.0, gLd_nS=5.0, gc_nS=0.0
        )

    # Bools, NaNs, and invalid ext_comp refused
    with pytest.raises(ValueError, match="not bool"):
        ea2.make_adex2comp_matched_params(base, alpha_soma=True, g_c_nS=10.0)
    with pytest.raises(ValueError, match="finite"):
        ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=float("nan"))
    with pytest.raises(ValueError, match="ext_comp must be 0 or 1"):
        ea2.simulate_adex2comp(p2, n_steps=10, dt_ms=0.1, ext_comp=True, decay="exp")

    # Mutually exclusive edge_compartment and receptor_comp
    with pytest.raises(ValueError, match="mutually exclusive"):
        ea2.simulate_adex2comp(
            p2,
            n_steps=10,
            dt_ms=0.1,
            receptor_comp=(0,),
            edge_compartment=np.array([0], dtype=np.int32),
            edge_pre=np.array([0], dtype=np.int32),
            edge_post=np.array([1], dtype=np.int32),
            edge_weight_nS=np.array([1.0]),
            edge_receptor=np.array([0], dtype=np.int32),
            edge_delay_steps=np.array([1], dtype=np.int32),
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(2.0,),
            decay="exp",
        )

    # Same-step drive (ext_delay_steps=0) refused under brian2, active at step 0 under default
    with pytest.raises(ValueError, match="ext_delay_steps=0"):
        ea2.simulate_adex2comp(
            p2,
            n_steps=10,
            dt_ms=0.1,
            receptor_comp=(0,),
            receptor_reversal_mV=(0.0,),
            receptor_tau_ms=(2.0,),
            decay="exp",
            step_order="brian2",
            ext_targets=np.array([0], dtype=np.int32),
            ext_lambda=5.0,
            ext_weight_nS=5.0,
            ext_receptor=0,
            ext_delay_steps=0,
            key=jax.random.PRNGKey(1),
        )

    r_same = ea2.simulate_adex2comp(
        p2,
        n_steps=10,
        dt_ms=0.1,
        receptor_comp=(0,),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        ext_targets=np.array([0], dtype=np.int32),
        ext_lambda=20.0,
        ext_weight_nS=5.0,
        ext_receptor=0,
        ext_delay_steps=0,
        key=jax.random.PRNGKey(1),
        record_v=True,
    )
    assert float(r_same["V_s_mV"][0, 0]) > -65.0

    # 1D and 2D ext_lambda schedules + group_masks streaming exactness
    sched_1d = np.linspace(0.0, 2.0, 20)
    gm = np.array([[True, False], [False, True]], dtype=bool)
    r_sched = ea2.simulate_adex2comp(
        p2,
        n_steps=20,
        dt_ms=0.1,
        receptor_comp=(0,),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        ext_targets=np.array([0, 1], dtype=np.int32),
        ext_lambda=sched_1d,
        ext_weight_nS=2.0,
        ext_receptor=0,
        ext_delay_steps=1,
        key=jax.random.PRNGKey(2),
        record_v=True,
        group_masks=gm,
    )
    assert np.allclose(np.asarray(r_sched["v_s_mean_mV"]), np.asarray(r_sched["V_s_mV"]), atol=1e-12)
    assert np.allclose(np.asarray(r_sched["i_ax_solved_sum_pA"]), np.asarray(r_sched["I_ax_solved_pA"]), atol=1e-12)

    sched_2d = np.column_stack([sched_1d, np.zeros(20)])
    r_2d = ea2.simulate_adex2comp(
        p2,
        n_steps=20,
        dt_ms=0.1,
        receptor_comp=(0,),
        receptor_reversal_mV=(0.0,),
        receptor_tau_ms=(2.0,),
        decay="exp",
        ext_targets=np.array([0, 1], dtype=np.int32),
        ext_lambda=sched_2d,
        ext_weight_nS=2.0,
        ext_receptor=0,
        ext_delay_steps=1,
        key=jax.random.PRNGKey(2),
        record_v=True,
    )
    assert float(np.max(np.abs(np.asarray(r_2d["V_s_mV"][:, 1]) - -65.0))) == 0.0

    # Illustrative defaults are explicitly tagged and non-canonical
    ill = ea2.illustrative_adex2comp_defaults()
    assert ill["status"] == "illustrative_example_only"


def test_adex2comp_group_std_float32_accuracy_and_uniform_ad():
    """Group std uses centered two-pass variance in float32 and has finite grad on uniform groups."""
    base2 = ea.make_adex_params(["E", "E"])
    p2 = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        ea2.make_adex2comp_matched_params(base2, alpha_soma=0.5, g_c_nS=5.0),
    )
    gm = np.array([[True, True]], dtype=bool)
    # Tiny asymmetric somatic drive produces ~1e-3 mV spread around -65 mV (cancels in E[V^2]-E[V]^2).
    i_s = jnp.asarray([[0.0, 0.5]] * 5, dtype=jnp.float32)
    out = ea2.simulate_adex2comp(
        p2,
        n_steps=5,
        dt_ms=0.1,
        decay="exp",
        I_ext_s_pA=i_s,
        record_v=True,
        group_masks=gm,
    )
    vs = np.asarray(out["V_s_mV"], dtype=np.float64)
    want_std = np.std(vs, axis=1, keepdims=True)
    got_std = np.asarray(out["v_s_std_mV"], dtype=np.float64)
    assert np.all(want_std > 1e-4)
    np.testing.assert_allclose(got_std, want_std, rtol=1e-4, atol=1e-6)

    # Uniform group (zero drive -> zero std): gradient wrt I_ext_s_pA must stay finite.
    def _uniform_loss(i_ext):
        res = ea2.simulate_adex2comp(
            p2,
            n_steps=3,
            dt_ms=0.1,
            decay="exp",
            I_ext_s_pA=i_ext,
            group_masks=gm,
        )
        return jnp.sum(res["v_s_std_mV"] + res["v_d_std_mV"])

    g = jax.grad(_uniform_loss)(jnp.zeros((3, 2), dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(g))), f"non-finite grad on uniform group: {g}"


def test_adex2comp_step_gc_zero_and_stiff_ad_dt_limit_and_tracer_params():
    base = ea.make_adex_params(["E"])
    state = (
        jnp.asarray([-58.0], dtype=jnp.float32),
        jnp.asarray([-63.0], dtype=jnp.float32),
        jnp.asarray([5.0], dtype=jnp.float32),
        jnp.asarray([0], dtype=jnp.int32),
    )
    g_nS = jnp.asarray([[0.5]], dtype=jnp.float32)
    rev = jnp.asarray([0.0], dtype=jnp.float32)
    comp_d = jnp.asarray([True])
    i_s = jnp.asarray([50.0], dtype=jnp.float32)
    i_d = jnp.asarray([10.0], dtype=jnp.float32)

    def _loss_gc(gc_val, dt=0.1):
        p = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=gc_val)
        (vs, vd, _, _), _, diag = ea2.adex2comp_step(state, g_nS, rev, comp_d, i_s, i_d, p, dt_ms=dt)
        return jnp.sum(vs + 0.5 * vd + diag["I_ax_solved"])

    # At g_c = 0.0, gradient wrt g_c_nS must be non-zero and match central FD.
    g0 = float(jax.grad(lambda g: _loss_gc(g))(jnp.asarray(0.0, dtype=jnp.float32)))
    eps0 = 1e-3
    fd0 = (float(_loss_gc(jnp.asarray(eps0, dtype=jnp.float32))) - float(_loss_gc(jnp.asarray(0.0, dtype=jnp.float32)))) / eps0
    assert abs(g0) > 1e-2
    np.testing.assert_allclose(g0, fd0, rtol=1e-2, atol=1e-3)

    # At stiff g_c = 1e4 in float32, grad must stay accurate (no catastrophic cancellation).
    g_stiff = float(jax.grad(lambda g: _loss_gc(g))(jnp.asarray(1e4, dtype=jnp.float32)))
    assert np.isfinite(g_stiff)

    # Tracer alpha_soma / g_c_nS passed via AdExParams route under jax.grad
    def _loss_matched(alpha, gc_val):
        (vs, vd, _, _), _, _ = ea2.adex2comp_step(
            state, g_nS, rev, comp_d, i_s, i_d, base, alpha_soma=alpha, g_c_nS=gc_val, dt_ms=0.1
        )
        return jnp.sum(vs**2 + vd**2)

    ga, gg = jax.grad(_loss_matched, argnums=(0, 1))(
        jnp.asarray(0.5, dtype=jnp.float32), jnp.asarray(10.0, dtype=jnp.float32)
    )
    assert np.isfinite(float(ga)) and np.isfinite(float(gg))

    # dt -> 0 limit: Im_s and Im_d remain finite and KCL-balanced (Im_s + Im_d == 0)
    p10 = ea2.make_adex2comp_matched_params(base, alpha_soma=0.5, g_c_nS=10.0)
    _, _, diag_small_dt = ea2.adex2comp_step(state, g_nS, rev, comp_d, i_s, i_d, p10, dt_ms=1e-6)
    im_s = float(diag_small_dt["Im_s"][0])
    im_d = float(diag_small_dt["Im_d"][0])
    assert np.isfinite(im_s) and np.isfinite(im_d)
    np.testing.assert_allclose(im_s + im_d, 0.0, atol=1e-4)


def test_make_adex2comp_explicit_params_tracer_grad():
    """F5: make_adex2comp_explicit_params supports JAX tracers under jax.grad."""
    def _loss_explicit(gc_val):
        p = ea2.make_adex2comp_explicit_params(
            ["E"], Cs_pF=100.0, Cd_pF=100.0, gLs_nS=5.0, gLd_nS=5.0, gc_nS=gc_val
        )
        (vs, vd, _, _), _, _ = ea2.adex2comp_step(
            (jnp.asarray([-60.0]), jnp.asarray([-68.0]), jnp.asarray([0.0]), jnp.asarray([0], dtype=jnp.int32)),
            jnp.zeros((1, 1)),
            jnp.asarray([0.0]),
            jnp.asarray([False]),
            jnp.asarray([10.0]),
            jnp.zeros(1),
            p,
            dt_ms=0.1,
        )
        return jnp.sum(vs**2 + vd**2)

    gg = float(jax.grad(_loss_explicit)(jnp.float32(10.0)))
    assert np.isfinite(gg) and abs(gg) > 0.0
