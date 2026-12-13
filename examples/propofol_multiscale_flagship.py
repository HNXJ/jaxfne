"""Independent Published-Literature Multiscale Demonstration: Propofol PK/PD -> Thalamocortical -> Whole-Brain EEG.

PROVENANCE BOUNDARY:
    This is an independent, published-literature demonstration constructed solely from:
    - Schnider et al. (1998), Anesthesiology 88:1170-1182 (3-compartment propofol PK + k_e0),
    - Kitamura et al. (2003) / Ching et al. (2010), PNAS 107(52):22665-22670 (GABA_A Hill PD
      and thalamocortical I_T / I_h alpha-rhythm rebound mechanism),
    - Jansen & Rit (1995), Biol. Cybern. 73:357-366 (4 cortical neural-mass regions),
    - Sarvas / Frank spherical-head EEG + 1D laminar Poisson CSD.
    It is explicitly distinct from any forthcoming collaborative tutorial specifications.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import replace
import json
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jaxfne as jtfne
from jaxfne.emitters_jansen_rit import JansenRitParams, jansen_rit_rhs

jms = jtfne.multiscale


def schnider1998_pk_params(
    age_yr: float = 40.0, weight_kg: float = 70.0, height_cm: float = 170.0, sex: str = "M"
) -> jms.CompartmentPKParams:
    """Schnider et al. (1998) 3-compartment propofol PK + k_e0 = 0.456 min^-1 (in s^-1)."""
    lbm = (
        1.1 * weight_kg - 128.0 * (weight_kg / height_cm) ** 2
        if sex == "M"
        else 1.07 * weight_kg - 148.0 * (weight_kg / height_cm) ** 2
    )
    v1 = 4.27
    v2 = 18.9 - 0.391 * (age_yr - 53.0)
    v3 = 238.0
    cl1 = 1.89 + 0.0456 * (weight_kg - 77.0) - 0.0681 * (lbm - 59.0) + 0.0264 * (height_cm - 177.0)
    cl2 = 1.29 - 0.024 * (age_yr - 53.0)
    cl3 = 0.836
    k10 = (cl1 / v1) / 60.0
    k12 = (cl2 / v1) / 60.0
    k21 = (cl2 / v2) / 60.0
    k13 = (cl3 / v1) / 60.0
    k31 = (cl3 / v3) / 60.0
    k_e0 = 0.456 / 60.0
    rate_mat = jnp.array(
        [
            [-(k10 + k12 + k13), k21, k31],
            [k12, -k21, 0.0],
            [k13, 0.0, -k31],
        ],
        dtype=jnp.float64,
    )
    return jms.CompartmentPKParams(
        rate_matrix_per_s=rate_mat,
        input_scale=1.0,
        k_e0_per_s=k_e0,
        volumes_L=jnp.array([v1, v2, v3], dtype=jnp.float64),
    )


def _exp_euler(g: jax.Array, g_inf: jax.Array, dt: float, tau: float) -> jax.Array:
    """Exact exponential-Euler gate update, unconditionally bounded in [0, 1]."""
    return g_inf + (g - g_inf) * jnp.exp(-dt / tau)


def build_thalamocortical_channels() -> tuple[jms.ChannelSpec, ...]:
    """Build pure-JAX ChannelSpecs: 2-gate HH (Na, K), custom T-type Ca (I_T), and HCN (I_h)."""
    na = jms.ChannelSpec(
        name="na",
        n_gates=2,
        e_rev_mV=50.0,
        init_gates=lambda v, p: jnp.stack(
            [jax.nn.sigmoid((v + 34.0) / 5.0), jax.nn.sigmoid(-(v + 58.0) / 4.5)], axis=-1
        ),
        step_gates=lambda g, v, dt, p: jnp.stack(
            [
                _exp_euler(g[..., 0], jax.nn.sigmoid((v + 34.0) / 5.0), dt, 0.1),
                _exp_euler(g[..., 1], jax.nn.sigmoid(-(v + 58.0) / 4.5), dt, 2.5),
            ],
            axis=-1,
        ),
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 3) * g[..., 1],
    )
    k = jms.ChannelSpec(
        name="k",
        n_gates=1,
        e_rev_mV=-85.0,
        init_gates=lambda v, p: jax.nn.sigmoid((v + 32.0) / 7.0)[..., None],
        step_gates=lambda g, v, dt, p: _exp_euler(
            g[..., 0], jax.nn.sigmoid((v + 32.0) / 7.0), dt, 3.0
        )[..., None],
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 4),
    )
    # Custom Ching et al. (2010) thalamic T-type calcium channel (m_T activation, voltage-dependent h_T)
    ca_t = jms.ChannelSpec(
        name="ca_t",
        n_gates=2,
        e_rev_mV=120.0,
        init_gates=lambda v, p: jnp.stack(
            [jax.nn.sigmoid((v + 60.0) / 5.0), jax.nn.sigmoid(-(v + 68.0) / 4.0)], axis=-1
        ),
        step_gates=lambda g, v, dt, p: jnp.stack(
            [
                _exp_euler(g[..., 0], jax.nn.sigmoid((v + 60.0) / 5.0), dt, 2.0),
                _exp_euler(
                    g[..., 1],
                    jax.nn.sigmoid(-(v + 68.0) / 4.0),
                    dt,
                    15.0 + 25.0 * jax.nn.sigmoid(-(v + 65.0) / 5.0),
                ),
            ],
            axis=-1,
        ),
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2) * g[..., 1],
    )
    # Custom hyperpolarization-activated depolarizing pacemaker current (I_h)
    hcn = jms.ChannelSpec(
        name="hcn",
        n_gates=1,
        e_rev_mV=-40.0,
        init_gates=lambda v, p: jax.nn.sigmoid(-(v + 74.0) / 5.5)[..., None],
        step_gates=lambda g, v, dt, p: _exp_euler(
            g[..., 0], jax.nn.sigmoid(-(v + 74.0) / 5.5), dt, 45.0
        )[..., None],
        conductance=lambda g, v, p: p["g_bar"] * g[..., 0],
    )
    return na, k, ca_t, hcn


def _jr_rk4_step(
    state: jax.Array,
    p_in: jax.Array,
    dt_s: float,
    jr: JansenRitParams,
    B_eff: jax.Array,
    b_eff: jax.Array,
) -> jax.Array:
    args = (jr.A, B_eff, jr.a, b_eff, jr.C1, jr.C2, jr.C3, jr.C4, jr.e0, jr.v0, jr.r)
    k1 = jansen_rit_rhs(state, p_in, *args)
    k2 = jansen_rit_rhs(state + 0.5 * dt_s * k1, p_in, *args)
    k3 = jansen_rit_rhs(state + 0.5 * dt_s * k2, p_in, *args)
    k4 = jansen_rit_rhs(state + dt_s * k3, p_in, *args)
    return state + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


_COMPILED_SIMS: dict[tuple[int, str, float, float], Any] = {}


def _get_compiled_runner(n_macro: int, spike_mode: str, dt_macro: float = 2.0, dt_micro: float = 0.2):
    key = (n_macro, spike_mode, float(dt_macro), float(dt_micro))
    if key in _COMPILED_SIMS:
        return _COMPILED_SIMS[key]
    if len(_COMPILED_SIMS) >= 2:
        _COMPILED_SIMS.clear()
        jax.clear_caches()

    delay_macro = int(round(10.0 / dt_macro))
    pk_params = schnider1998_pk_params()
    pk_node = jms.make_pkpd_node(
        "pkpd",
        pk_params,
        {
            "gaba_mod": {
                "base": 1.0,
                "ec50_key": "ec50",
                "gain_key": "gain",
                "hill_n": 1.8,
                "unit": "dimensionless",
            }
        },
        dt_ms=dt_macro,
    )

    na, k, ca_t, hcn = build_thalamocortical_channels()
    init_py, step_py = jms.build_conductance_cell_step(
        (na, k),
        g_axial_mS_cm2=0.8,
        e_leak_mV=-66.0,
        spike_thresh_mV=-20.0,
        spike_mode=spike_mode,
        surrogate_beta=2.5,
    )
    init_tc, step_tc = jms.build_conductance_cell_step(
        (na, k, ca_t, hcn),
        g_axial_mS_cm2=0.0,
        g_leak_mS_cm2=0.08,
        e_leak_mV=-65.0,
        spike_thresh_mV=-20.0,
        spike_mode=spike_mode,
        surrogate_beta=2.5,
    )
    init_re, step_re = jms.build_conductance_cell_step(
        (na, k, ca_t),
        g_axial_mS_cm2=0.0,
        g_leak_mS_cm2=0.1,
        e_leak_mV=-68.0,
        spike_thresh_mV=-20.0,
        spike_mode=spike_mode,
        surrogate_beta=2.5,
    )

    def tc_column_init() -> dict[str, Any]:
        return {
            "py": init_py(jnp.array(-65.0, dtype=jnp.float64), {}),
            "tc": init_tc(jnp.array(-64.0, dtype=jnp.float64), {}),
            "re": init_re(jnp.array(-68.0, dtype=jnp.float64), {}),
            "s_ampa_tc": jnp.array(0.0, dtype=jnp.float64),
            "s_gaba_re": jnp.array(0.0, dtype=jnp.float64),
            "s_ampa_py": jnp.array(0.0, dtype=jnp.float64),
        }

    def tc_column_step(st, inp, dt_ms, p):
        g_mod = inp.get("gaba_mod", jnp.array(1.0, dtype=jnp.float64))
        fb = inp.get("macro_fb", jnp.array(0.0, dtype=jnp.float64))
        tau_gaba = 6.5 * (1.0 + 2.4 * (g_mod - 1.0))

        # TC fires fast tonic spikes at baseline; propofol-prolonged RE GABA_A hyperpolarizes TC into I_T/I_h rebound
        i_gaba_tc = -0.55 * g_mod * st["s_gaba_re"] * (st["tc"]["v_soma_mV"] + 85.0)
        i_ampa_tc = -0.15 * st["s_ampa_py"] * (st["tc"]["v_soma_mV"] - 0.0)
        tc_n, obs_tc = step_tc(
            st["tc"], {"i_ext_uA_cm2": 2.2 + i_gaba_tc + i_ampa_tc + 0.08 * fb}, dt_ms, p["tc"]
        )

        # RE receives AMPA excitation from TC + minimal background drive
        i_ampa_re = -0.85 * st["s_ampa_tc"] * (st["re"]["v_soma_mV"] - 0.0)
        re_n, obs_re = step_re(st["re"], {"i_ext_uA_cm2": 0.10 + i_ampa_re}, dt_ms, p["re"])

        # 2-comp PY receives TC thalamocortical AMPA drive + macro feedback + local inhibition
        i_tc_py = -0.65 * st["s_ampa_tc"] * (st["py"]["v_soma_mV"] - 0.0)
        i_inh_py = -0.05 * g_mod * (st["py"]["v_soma_mV"] + 80.0)
        py_n, obs_py = step_py(
            st["py"],
            {"i_ext_uA_cm2": 0.75 + i_tc_py + i_inh_py + 0.15 * fb, "i_ext_dend_uA_cm2": 0.35 + 0.5 * i_tc_py},
            dt_ms,
            p["py"],
        )

        # Saturating synaptic gating variables in [0, 1]
        s_ampa_tc_n = st["s_ampa_tc"] * jnp.exp(-dt_ms / 4.0) + (1.0 - st["s_ampa_tc"]) * (1.0 - jnp.exp(-0.5 * dt_ms * obs_tc["spike"]))
        s_gaba_re_n = st["s_gaba_re"] * jnp.exp(-dt_ms / tau_gaba) + (1.0 - st["s_gaba_re"]) * (1.0 - jnp.exp(-0.5 * dt_ms * obs_re["spike"]))
        s_ampa_py_n = st["s_ampa_py"] * jnp.exp(-dt_ms / 4.0) + (1.0 - st["s_ampa_py"]) * (1.0 - jnp.exp(-0.4 * dt_ms * obs_py["spike"]))

        next_st = {
            "py": py_n,
            "tc": tc_n,
            "re": re_n,
            "s_ampa_tc": s_ampa_tc_n,
            "s_gaba_re": s_gaba_re_n,
            "s_ampa_py": s_ampa_py_n,
        }
        return next_st, {
            "py_v_mV": obs_py["v_soma_mV"],
            "tc_v_mV": obs_tc["v_soma_mV"],
            "py_rate_Hz": 55.0 * obs_py["spike"],
            "i_axial_nA": obs_py["i_axial_nA"],
        }

    tc_node = jms.SubsystemNode(
        "tc_col",
        tc_column_step,
        dt_ms=dt_micro,
        init_state=tc_column_init(),
        output_units={"py_v_mV": "mV", "tc_v_mV": "mV", "py_rate_Hz": "Hz", "i_axial_nA": "nA"},
        input_units={"gaba_mod": "dimensionless", "macro_fb": "mV"},
    )

    jr_p = JansenRitParams(
        A=3.25, B=22.0, a=100.0, b=50.0,
        C1=135.0, C2=108.0, C3=33.75, C4=33.75,
        e0=2.5, v0=6.0, r=0.56, dt=0.0005, n_steps=1,
    )

    def jr4_step(st, inp, dt_ms, p):
        ff = inp.get("micro_ff", jnp.array(0.0, dtype=jnp.float64))
        g_mod = inp.get("gaba_mod", jnp.array(1.0, dtype=jnp.float64))
        b_eff = jr_p.b / (1.0 + 0.12 * (g_mod - 1.0))
        B_eff = jr_p.B
        psp = st[:, 1] - st[:, 2]
        w_inter = 14.0
        coup = w_inter * (jnp.roll(psp, 1) + jnp.roll(psp, -1) - 2.0 * psp)
        drive = jnp.array([65.0, 62.0, 60.0, 58.0], dtype=jnp.float64) + jnp.array([ff, 0.0, 0.0, 0.0]) + coup
        st_n = jax.vmap(lambda sr, dr: _jr_rk4_step(sr, dr, dt_ms * 1e-3, jr_p, B_eff, b_eff))(st, drive)
        psp_n = st_n[:, 1] - st_n[:, 2]
        return st_n, {"psp_mV": psp_n, "frontal_psp_mV": psp_n[0]}

    jr4_node = jms.SubsystemNode(
        "jr4",
        jr4_step,
        dt_ms=0.5,
        init_state=jnp.zeros((4, 6), dtype=jnp.float64),
        output_units={"psp_mV": "mV", "frontal_psp_mV": "mV"},
        input_units={"gaba_mod": "dimensionless", "micro_ff": "Hz"},
    )

    edges = [
        jms.CouplingEdge("pkpd", "tc_col", "gaba_mod", "gaba_mod", lambda x, p: x, delay_steps=0, units_src="dimensionless", units_dst="dimensionless"),
        jms.CouplingEdge("pkpd", "jr4", "gaba_mod", "gaba_mod", lambda x, p: x, delay_steps=0, units_src="dimensionless", units_dst="dimensionless"),
        jms.CouplingEdge("tc_col", "jr4", "py_rate_Hz", "micro_ff", lambda x, p: x, delay_steps=delay_macro, units_src="Hz", units_dst="Hz"),
        jms.CouplingEdge("jr4", "tc_col", "frontal_psp_mV", "macro_fb", lambda x, p: p["w_fb"] * x, delay_steps=delay_macro, units_src="mV", units_dst="mV"),
    ]

    n_ind = 1800
    dt_ind_s = 0.1
    t_ind = np.arange(n_ind, dtype=np.float64) * dt_ind_s
    inf_base = jnp.asarray(np.where(t_ind < 20.0, 3.0, 0.10), dtype=jnp.float64)
    pos = jnp.array(
        [[0.0, 0.04, 0.065], [0.0, 0.045, 0.062], [0.0, 0.01, 0.072], [0.0, -0.025, 0.068], [0.0, -0.045, 0.060]],
        dtype=jnp.float64,
    )
    ori = jnp.tile(jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float64), (5, 1))
    ang = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    sens = jnp.asarray(
        np.column_stack([0.055 * np.cos(ang), 0.055 * np.sin(ang), np.full(8, 0.0712)]),
        dtype=jnp.float64,
    )

    @jax.jit
    def _compiled_run(
        dose_scale: jax.Array,
        ec50_v: jax.Array,
        pd_gain_v: jax.Array,
        w_fb_v: jax.Array,
        g_t_tc_v: jax.Array,
        g_h_tc_v: jax.Array,
    ):
        def _loss(ec50_arg: jax.Array, pd_gain_arg: jax.Array, w_fb_arg: jax.Array):
            inf_ind = inf_base * dose_scale
            ext = {"pkpd": {"infusion": jnp.full((n_macro,), 0.10 * dose_scale, dtype=jnp.float64)}}

            def _ind_step(pk_st, inf_s):
                nxt, ce = jms.step_compartment_pk(pk_st, inf_s, dt_ind_s, pk_params)
                return nxt, (nxt[0], ce)

            pk_end, (c1_ind, ce_ind) = jax.lax.scan(_ind_step, pk_node.init_state, inf_ind)
            pk_coupled = replace(pk_node, init_state=pk_end)

            params = {
                "pkpd": {"ec50": ec50_arg, "gain": pd_gain_arg},
                "tc_col": {
                    "py": {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}},
                    "tc": {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}, "ca_t": {"g_bar": g_t_tc_v}, "hcn": {"g_bar": g_h_tc_v}},
                    "re": {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}, "ca_t": {"g_bar": 1.8}},
                },
                "edges": {"jr4->tc_col:frontal_psp_mV->macro_fb": {"w_fb": w_fb_arg}},
            }
            _, hist = jms.simulate_coupled_system(
                [pk_coupled, tc_node, jr4_node], edges, params, ext, n_macro, dt_macro, strict_units=True
            )
            i_ax = hist["tc_col"]["i_axial_nA"]
            phys_dip = jms.conserved_dipole_sources(i_ax, z_soma_m=0.0005, z_dend_m=0.0015)
            psp_all = hist["jr4"]["psp_mV"]
            dips = [phys_dip["dipole_Am"]] + [
                jms.population_dipole_from_psp(psp_all[:, r], 1.5e-11, ori[r + 1])["dipole_Am"] for r in range(4)
            ]
            classes = ["physical_dipolar"] + ["neural_mass_dipole_proxy"] * 4
            eeg_V, prov = jms.combine_multiscale_eeg(dips, pos, ori, sens, classes)
            eeg_post = eeg_V[n_macro // 2 :, 0]
            obj = jnp.mean((eeg_post - jnp.mean(eeg_post)) ** 2)
            return obj, (hist, eeg_V, phys_dip["net_current_nA"], c1_ind, ce_ind)

        return jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(ec50_v, pd_gain_v, w_fb_v)

    _COMPILED_SIMS[key] = _compiled_run
    return _compiled_run


def run_propofol_condition(
    *,
    infusion_mg_per_s: float = 12.0,
    ec50_ug_ml: float = 2.0,
    pd_gain: float = 1.6,
    w_fb: float = 1.0,
    g_t_tc: float = 8.0,
    g_h_tc: float = 1.0,
    total_ms: float = 2000.0,
    dt_macro: float = 2.0,
    dt_micro: float = 0.2,
    spike_mode: str = "smooth",
) -> dict[str, Any]:
    """Run one condition of the Schnider (1998) + Ching (2010) + Jansen-Rit multiscale model."""
    jax.config.update("jax_enable_x64", True)
    n_macro = int(round(total_ms / dt_macro))
    t_ind = np.arange(1800, dtype=np.float64) * 0.1
    runner = _get_compiled_runner(n_macro, spike_mode, dt_macro=dt_macro, dt_micro=dt_micro)
    (eeg_var, (hist, eeg_V, net_current_nA, c1_ind, ce_ind)), (g_ec50, g_gain, g_wfb) = runner(
        jnp.array(infusion_mg_per_s / 12.0, dtype=jnp.float64),
        jnp.array(ec50_ug_ml, dtype=jnp.float64),
        jnp.array(pd_gain, dtype=jnp.float64),
        jnp.array(w_fb, dtype=jnp.float64),
        jnp.array(g_t_tc, dtype=jnp.float64),
        jnp.array(g_h_tc, dtype=jnp.float64),
    )

    # Eager laminar CSD & Kirchhoff check
    i_ax_np = np.asarray(hist["tc_col"]["i_axial_nA"])
    phi_csd, _, csd_info = jms.laminar_csd_from_dipole(i_ax_np, dz_bin_m=0.0001, n_bins=21, idx_soma=5, idx_dend=15)

    # Alpha (8-14 Hz) PSD on steady-state second half (1.0..2.0 s, fs = 500 Hz)
    sig = np.asarray(eeg_V[n_macro // 2 :, 0])
    sig = sig - np.mean(sig)
    freqs = np.fft.rfftfreq(len(sig), d=dt_macro * 1e-3)
    psd = (np.abs(np.fft.rfft(sig)) ** 2) / len(sig)
    alpha_mask = (freqs >= 8.0) & (freqs <= 14.0)
    alpha_power = float(np.sum(psd[alpha_mask]))

    # CSD alpha power (difference between dend and soma bins)
    csd_sig = np.asarray(phi_csd[n_macro // 2 :, 15] - phi_csd[n_macro // 2 :, 5])
    csd_sig = csd_sig - np.mean(csd_sig)
    csd_psd = (np.abs(np.fft.rfft(csd_sig)) ** 2) / len(csd_sig)
    csd_alpha_power = float(np.sum(csd_psd[alpha_mask]))

    return {
        "c_effect_final": float(hist["pkpd"]["c_effect"][-1]),
        "gaba_mod_final": float(hist["pkpd"]["gaba_mod"][-1]),
        "alpha_power_V2": alpha_power,
        "csd_alpha_power": csd_alpha_power,
        "eeg_var_V2": float(eeg_var),
        "grad_ec50": float(g_ec50),
        "grad_pd_gain": float(g_gain),
        "grad_w_fb": float(g_wfb),
        "max_eeg_uV": float(np.max(np.abs(np.asarray(eeg_V))) * 1e6),
        "max_i_axial_nA": float(np.max(np.abs(i_ax_np))),
        "max_net_current_nA": float(jnp.max(jnp.abs(net_current_nA))),
        "csd_source_compatible": bool(csd_info["source_compatible"]),
        "csd_compat_error": float(csd_info["source_compatibility_error"]),
        "freqs_hz": freqs.tolist(),
        "psd_V2": psd.tolist(),
        "t_ms": (np.arange(n_macro) * dt_macro).tolist(),
        "t_ind_s": t_ind.tolist(),
        "c1_ind": np.asarray(c1_ind).tolist(),
        "ce_ind": np.asarray(ce_ind).tolist(),
        "occ_ind": np.asarray(
            jms.hill_occupancy(ce_ind, ec50_ug_ml, 1.8, 1.0)
        ).tolist(),
        "ce_trace": np.asarray(hist["pkpd"]["c_effect"]).tolist(),
        "occ_trace": np.asarray(hist["pkpd"]["gaba_mod_occ"]).tolist(),
        "tc_v_trace": np.asarray(hist["tc_col"]["tc_v_mV"]).tolist(),
        "py_v_trace": np.asarray(hist["tc_col"]["py_v_mV"]).tolist(),
        "eeg_s0_uV": (np.asarray(eeg_V[:, 0]) * 1e6).tolist(),
        "csd_diff_trace": (np.asarray(phi_csd[:, 15] - phi_csd[:, 5])).tolist(),
    }


def qualify_propofol_multiscale() -> dict[str, Any]:
    """Run mathematical and biological qualification checks on the propofol multiscale demo."""
    jax.config.update("jax_enable_x64", True)

    # 0. Cold vs warm execution timing (clear cache first)
    _COMPILED_SIMS.clear()
    jax.clear_caches()
    t0_cold = time.perf_counter()
    _ = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=2000.0)
    cold_s = float(time.perf_counter() - t0_cold)
    t0_warm = time.perf_counter()
    _ = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=2000.0)
    warm_s = float(time.perf_counter() - t0_warm)

    # 1. Numerical convergence across dt_micro in (0.2, 0.1, 0.05) ms and dt_macro in (2.0, 1.0) ms
    conv: dict[str, Any] = {}
    for dt_mac, dt_mic in ((2.0, 0.2), (2.0, 0.1), (2.0, 0.05), (1.0, 0.2)):
        b = run_propofol_condition(infusion_mg_per_s=0.0, dt_macro=dt_mac, dt_micro=dt_mic, total_ms=2000.0)
        p = run_propofol_condition(infusion_mg_per_s=12.0, dt_macro=dt_mac, dt_micro=dt_mic, total_ms=2000.0)
        conv[f"mac{dt_mac}_mic{dt_mic}"] = {
            "ce_final": p["c_effect_final"],
            "base_alpha_V2": b["alpha_power_V2"],
            "prop_alpha_V2": p["alpha_power_V2"],
            "alpha_ratio": p["alpha_power_V2"] / max(1e-30, b["alpha_power_V2"]),
        }
    ce_vals = [v["ce_final"] for v in conv.values()]
    ce_spread = float(max(ce_vals) - min(ce_vals))

    # 2. Scale-interface semantics: 10 ms delay causality, strict_units refusal, spike_mode comparison
    n_a = jms.SubsystemNode(
        "a",
        lambda s, i, d, p: (i.get("u", jnp.array(0.0, dtype=jnp.float64)), {"o": s}),
        dt_ms=2.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"o": "Hz"},
        input_units={"u": "Hz"},
    )
    n_b = jms.SubsystemNode(
        "b",
        lambda s, i, d, p: (i.get("in", jnp.array(0.0, dtype=jnp.float64)), {"y": s}),
        dt_ms=2.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"y": "Hz"},
        input_units={"in": "Hz"},
    )
    u_imp = jnp.zeros((20,), dtype=jnp.float64).at[1].set(1.0)
    _, h0 = jms.simulate_coupled_system(
        [n_a, n_b], [jms.CouplingEdge("a", "b", "o", "in", lambda x, p: x, delay_steps=0, units_src="Hz", units_dst="Hz")],
        {}, {"a": {"u": u_imp}}, 20, 2.0, strict_units=True,
    )
    _, h5 = jms.simulate_coupled_system(
        [n_a, n_b], [jms.CouplingEdge("a", "b", "o", "in", lambda x, p: x, delay_steps=5, units_src="Hz", units_dst="Hz")],
        {}, {"a": {"u": u_imp}}, 20, 2.0, strict_units=True,
    )
    delay_lag_ms = float((int(jnp.argmax(h5["b"]["y"])) - int(jnp.argmax(h0["b"]["y"]))) * 2.0)

    unit_refusal_ok = False
    n_bad = jms.SubsystemNode("b", n_b.step_fn, dt_ms=2.0, init_state=n_b.init_state, output_units={"y": "mV"}, input_units={"in": "mV"})
    try:
        jms.simulate_coupled_system(
            [n_a, n_bad], [jms.CouplingEdge("a", "b", "o", "in", lambda x, p: x, delay_steps=5, units_src="Hz", units_dst="mV")],
            {}, {"a": {"u": u_imp}}, 5, 2.0, strict_units=True,
        )
    except ValueError:
        unit_refusal_ok = True

    spike_modes: dict[str, Any] = {}
    for sm in ("hard", "ste", "smooth"):
        r_sm = run_propofol_condition(infusion_mg_per_s=12.0, spike_mode=sm, total_ms=2000.0)
        spike_modes[sm] = {
            "alpha_power_V2": r_sm["alpha_power_V2"],
            "grad_ec50": r_sm["grad_ec50"],
            "grad_w_fb": r_sm["grad_w_fb"],
        }

    # 3. Gradient accuracy: short-horizon (80 ms) AD vs central FD (eps=1e-5) + long-horizon (2000 ms) chaos disclosure
    eps = 1e-5
    sh_c = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=80.0)
    sh_ec_p = run_propofol_condition(infusion_mg_per_s=12.0, ec50_ug_ml=2.0 + eps, total_ms=80.0)["eeg_var_V2"]
    sh_ec_m = run_propofol_condition(infusion_mg_per_s=12.0, ec50_ug_ml=2.0 - eps, total_ms=80.0)["eeg_var_V2"]
    fd_ec50_sh = (sh_ec_p - sh_ec_m) / (2.0 * eps)
    sh_gn_p = run_propofol_condition(infusion_mg_per_s=12.0, pd_gain=1.6 + eps, total_ms=80.0)["eeg_var_V2"]
    sh_gn_m = run_propofol_condition(infusion_mg_per_s=12.0, pd_gain=1.6 - eps, total_ms=80.0)["eeg_var_V2"]
    fd_gain_sh = (sh_gn_p - sh_gn_m) / (2.0 * eps)
    sh_fb_p = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0 + eps, total_ms=80.0)["eeg_var_V2"]
    sh_fb_m = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0 - eps, total_ms=80.0)["eeg_var_V2"]
    fd_wfb_sh = (sh_fb_p - sh_fb_m) / (2.0 * eps)

    def _rel(a: float, b: float) -> float:
        return abs(a - b) / max(1e-30, abs(b))

    lg_c = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=2000.0)
    lg_ec_p = run_propofol_condition(infusion_mg_per_s=12.0, ec50_ug_ml=2.0 + eps, total_ms=2000.0)["eeg_var_V2"]
    lg_ec_m = run_propofol_condition(infusion_mg_per_s=12.0, ec50_ug_ml=2.0 - eps, total_ms=2000.0)["eeg_var_V2"]
    fd_ec50_lg = (lg_ec_p - lg_ec_m) / (2.0 * eps)
    lg_fb_p = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0 + eps, total_ms=2000.0)["eeg_var_V2"]
    lg_fb_m = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0 - eps, total_ms=2000.0)["eeg_var_V2"]
    fd_wfb_lg = (lg_fb_p - lg_fb_m) / (2.0 * eps)

    # 4. Observation units & biological scale audit
    # Single-neuron dipole: i_axial_nA * 1e-9 A/nA * dz_m (1e-3 m) ~ 1e-13..1e-12 A*m -> ~0.1-1 nV scalp EEG.
    # Scaling to N_col = 1e4 synchronous pyramidal neurons yields ~1e-9 A*m (~0.1-1 uV EEG); macro JR proxies
    # use dipole_moment_scale = 1.5e-11 A*m/mV (~1.5e-10 A*m), giving total scalp EEG ~0.01-0.2 uV (unscaled single-column).
    return {
        "provenance": {
            "pk_model": "quantitative_published_schnider1998",
            "tc_circuit": "qualitative_mechanistic_ching2010_inspired",
            "macro_dipole": "phenomenological_neural_mass_proxy",
            "distinction": "qualitative_phenomenon_reproduction_not_quantitative_reference_fit",
        },
        "efficiency": {
            "cold_compile_plus_run_s": cold_s,
            "warm_run_s": warm_s,
            "compile_speedup": cold_s / max(1e-9, warm_s),
        },
        "convergence": {
            "grid": conv,
            "ce_spread_ug_ml": ce_spread,
        },
        "scale_interface": {
            "delay_lag_ms": delay_lag_ms,
            "strict_units_refusal": unit_refusal_ok,
            "spike_modes": spike_modes,
        },
        "gradients_float64": {
            "short_horizon_80ms": {
                "ad_ec50": sh_c["grad_ec50"],
                "fd_ec50": fd_ec50_sh,
                "rel_err_ec50": _rel(sh_c["grad_ec50"], fd_ec50_sh),
                "ad_pd_gain": sh_c["grad_pd_gain"],
                "fd_pd_gain": fd_gain_sh,
                "rel_err_pd_gain": _rel(sh_c["grad_pd_gain"], fd_gain_sh),
                "ad_w_fb": sh_c["grad_w_fb"],
                "fd_w_fb": fd_wfb_sh,
                "rel_err_w_fb": _rel(sh_c["grad_w_fb"], fd_wfb_sh),
            },
            "long_horizon_2000ms_lyapunov_regime": {
                "ad_ec50": lg_c["grad_ec50"],
                "fd_ec50": fd_ec50_lg,
                "ad_w_fb": lg_c["grad_w_fb"],
                "fd_w_fb": fd_wfb_lg,
                "note": "Long-horizon oscillatory/spiking adjoints exhibit Lyapunov sensitivity growth relative to central FD.",
            },
        },
        "observation_units": {
            "single_py_max_i_axial_nA": lg_c["max_i_axial_nA"],
            "single_py_dipole_dz_m": 0.001,
            "single_py_max_eeg_uV": lg_c["max_eeg_uV"],
            "macrocolumn_1e4_cells_max_eeg_uV": lg_c["max_eeg_uV"] * 1e4,
            "csd_units": "linear_current_nA_mapped_to_1D_Neumann_Poisson_potential_proxy_volumetric_s_k=I_k/(A_k*dz_k)",
            "kirchhoff_max_net_current_nA": lg_c["max_net_current_nA"],
            "csd_source_compat_error": lg_c["csd_compat_error"],
        },
    }


def main() -> None:
    base = run_propofol_condition(infusion_mg_per_s=0.0, w_fb=1.0)
    prop = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0)
    no_it_ih = run_propofol_condition(infusion_mg_per_s=12.0, g_t_tc=0.0, g_h_tc=0.0, w_fb=1.0)
    no_pd = run_propofol_condition(infusion_mg_per_s=12.0, pd_gain=0.0, w_fb=1.0)
    no_fb = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=0.0)

    print(f"Baseline alpha={base['alpha_power_V2']:.3e} (CSD={base['csd_alpha_power']:.3e}, TC V=[{min(base['tc_v_trace']):.1f},{max(base['tc_v_trace']):.1f}]), Propofol alpha={prop['alpha_power_V2']:.3e} (CSD={prop['csd_alpha_power']:.3e}, Ce={prop['c_effect_final']:.2f}, TC V=[{min(prop['tc_v_trace']):.1f},{max(prop['tc_v_trace']):.1f}])")
    print(f"No IT/Ih alpha={no_it_ih['alpha_power_V2']:.3e} (TC V=[{min(no_it_ih['tc_v_trace']):.1f},{max(no_it_ih['tc_v_trace']):.1f}]), Zero PD gain alpha={no_pd['alpha_power_V2']:.3e}, No feedback alpha={no_fb['alpha_power_V2']:.3e}")

    # Save compact receipts & render Fig 13 if inside repo
    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "paper/source_to_field/data/propofol_multiscale_receipts.json"
    fig_path = repo_root / "paper/source_to_field/figures/fig13_multiscale_propofol.pdf"
    if data_path.parent.exists():
        compact = {
            k: {
                "c_effect_final": v["c_effect_final"],
                "gaba_mod_final": v["gaba_mod_final"],
                "alpha_power_V2": v["alpha_power_V2"],
                "csd_alpha_power": v["csd_alpha_power"],
                "grad_ec50": v["grad_ec50"],
                "grad_w_fb": v["grad_w_fb"],
                "max_net_current_nA": v["max_net_current_nA"],
                "csd_compat_error": v["csd_compat_error"],
            }
            for k, v in [("baseline", base), ("propofol", prop), ("no_it_ih", no_it_ih), ("no_pd_gain", no_pd), ("no_macro_fb", no_fb)]
        }
        data_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
        t_ind_s = np.asarray(prop["t_ind_s"])
        t_ms = np.asarray(prop["t_ms"])
        axes[0, 0].plot(t_ind_s, prop["c1_ind"], "0.55", lw=1.2, ls=":", label="Plasma C1 (ug/mL)")
        axes[0, 0].plot(t_ind_s, prop["ce_ind"], "b-", lw=1.8, label="Effect-site Ce (ug/mL)")
        axes[0, 0].axvspan(178.0, 180.0, color="gold", alpha=0.35, label="Coupled 2 s window")
        ax0r = axes[0, 0].twinx()
        ax0r.plot(t_ind_s, prop["occ_ind"], "r--", lw=1.5, label="GABA_A occupancy")
        axes[0, 0].set_title("A. Schnider (1998) 180 s PK & Hill GABA_A Engagement")
        axes[0, 0].set_xlabel("Induction time (s)"); axes[0, 0].set_ylabel("Concentration (ug/mL)", color="b")
        ax0r.set_ylabel("Occupancy", color="r"); axes[0, 0].legend(loc="center right", fontsize=7.5); axes[0, 0].grid(alpha=0.25)

        axes[0, 1].plot(t_ms[-250:], prop["tc_v_trace"][-250:], "b-", lw=1.4, label="TC (Propofol)")
        axes[0, 1].plot(t_ms[-250:], base["tc_v_trace"][-250:], "0.5", ls="--", lw=1.2, label="TC (Baseline)")
        axes[0, 1].set_title("B. Thalamocortical TC Rebound (Custom I_T / I_h)")
        axes[0, 1].set_xlabel("Time (ms)"); axes[0, 1].set_ylabel("V_TC (mV)"); axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.25)

        freqs = np.asarray(prop["freqs_hz"])
        fmask = (freqs >= 2.0) & (freqs <= 30.0)
        axes[1, 0].semilogy(freqs[fmask], np.asarray(prop["psd_V2"])[fmask], "b-", lw=1.8, label="Propofol (I_T+I_h)")
        axes[1, 0].semilogy(freqs[fmask], np.asarray(base["psd_V2"])[fmask], "k--", lw=1.3, label="Baseline (Ce=0)")
        axes[1, 0].semilogy(freqs[fmask], np.asarray(no_it_ih["psd_V2"])[fmask], "r:", lw=1.5, label="No I_T/I_h")
        axes[1, 0].axvspan(8.0, 14.0, color="0.88", alpha=0.6, label="Alpha (8-14 Hz)")
        axes[1, 0].set_title("C. Multiscale Scalp EEG PSD & Controls")
        axes[1, 0].set_xlabel("Frequency (Hz)"); axes[1, 0].set_ylabel("PSD (V^2)"); axes[1, 0].legend(fontsize=7.5); axes[1, 0].grid(alpha=0.25)

        lbls = ["Baseline", "Propofol\n(coupled)", "No I_T/I_h", "Zero PD\ngain", "No macro\nfeedback"]
        vals = [base["alpha_power_V2"], prop["alpha_power_V2"], no_it_ih["alpha_power_V2"], no_pd["alpha_power_V2"], no_fb["alpha_power_V2"]]
        axes[1, 1].bar(np.arange(len(lbls)), np.asarray(vals) * 1e16, color=["0.6", "#1f77b4", "#d62728", "#ff7f0e", "#9467bd"])
        axes[1, 1].set_xticks(np.arange(len(lbls))); axes[1, 1].set_xticklabels(lbls, fontsize=8)
        axes[1, 1].set_title("D. 8-14 Hz Alpha Power Across Controls")
        axes[1, 1].set_ylabel("Alpha power (10^-16 V^2)"); axes[1, 1].grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(fig_path, bbox_inches="tight", dpi=160)
        plt.close(fig)

        qual = qualify_propofol_multiscale()
        qual_path = repo_root / "paper/source_to_field/data/propofol_multiscale_qualification.json"
        qual_path.write_text(json.dumps(qual, indent=2), encoding="utf-8")
        print("Qualification short-horizon AD rel errs:", qual["gradients_float64"]["short_horizon_80ms"])
        print("Qualification convergence Ce spread:", qual["convergence"]["ce_spread_ug_ml"])


if __name__ == "__main__":
    main()
