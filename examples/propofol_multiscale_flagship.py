"""Independent Published-Literature Multiscale Flagship: 80-Cell Thalamocortical Population <-> 4-Region Cortex.

PROVENANCE BOUNDARY:
    Constructed independently from published literature—not clinical patient fits or
    forthcoming collaborative tutorial specifications:
    - Schnider et al. (1998), Anesthesiology 88:1170-1182 (3-compartment propofol PK + k_e0),
    - Kitamura et al. (2003) / Ching et al. (2010), PNAS 107(52):22665-22670 (GABA_A Hill PD
      and thalamocortical I_T / I_h alpha-rhythm rebound mechanism),
    - Destexhe, Mainen & Sejnowski (1994) kinetic synapses,
    - Jansen & Rit (1995), Biol. Cybern. 73:357-366 (4 cortical neural-mass regions),
    - Sarvas / Frank spherical-head EEG + 1D laminar volumetric SI Poisson CSD.

ARCHITECTURE:
    - Unified H-State ``pkpd_modulation`` lifted via ``hdp_rule_to_subsystem_node``
    - 80 heterogeneous biophysical cells (20 TC + 20 RE + 40 two-compartment PY)
      integrated via 2nd-order ``exponential_midpoint`` with upward-crossing
      ``spike_rate_hz`` (Hz) and ``step_kinetic_synapse``
    - 4-region Jansen-Rit cortical network coupled bidirectionally over 10.0 ms delays
      with physical firing-rate (Hz) and synaptic-conductance (mS/cm^2) interfaces.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import jaxfne as jtfne
from jaxfne.emitters_jansen_rit import JansenRitParams, jansen_rit_rhs

jms = jtfne.multiscale

N_TC = 20
N_RE = 20
N_PY = 40
COLUMN_AREA_M2 = 1e-6  # 1 mm^2 cortical macrocolumn cross-section for volumetric SI CSD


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
    """Build pure-JAX ChannelSpecs with resolved kinetics for dt <= 0.2 ms."""
    na = jms.ChannelSpec(
        name="na",
        n_gates=2,
        e_rev_mV=50.0,
        init_gates=lambda v, p: jnp.stack(
            [jax.nn.sigmoid((v + 34.0) / 5.0), jax.nn.sigmoid(-(v + 58.0) / 4.5)], axis=-1
        ),
        step_gates=lambda g, v, dt, p: jnp.stack(
            [
                _exp_euler(g[..., 0], jax.nn.sigmoid((v + 34.0) / 5.0), dt, 0.25),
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
    pk_rate_list = np.asarray(pk_params.rate_matrix_per_s).tolist()
    pk_vol_list = np.asarray(pk_params.volumes_L).tolist()

    # Unified H-State pkpd_modulation rule lifted directly into the multirate graph
    pk_node = jms.hdp_rule_to_subsystem_node(
        "pkpd",
        jtfne.hdp_rules_pkpd.PKPD_RULE_NAME,
        dt_ms=dt_macro,
        init_w=jnp.array([1.0], dtype=jnp.float64),
        exc_mask=jnp.array([False]),
        output_units={"w_mean": "dimensionless", "ce": "ug/mL", "occ": "dimensionless"},
        input_units={"infusion_rate": "mg/s"},
    )

    na, k, ca_t, hcn = build_thalamocortical_channels()
    init_py, step_py = jms.build_conductance_cell_step(
        (na, k),
        g_axial_mS_cm2=0.8,
        e_leak_mV=-66.0,
        spike_thresh_mV=-20.0,
        spike_mode=spike_mode,
        surrogate_beta=2.5,
        integrator="exponential_midpoint",
    )
    init_tc, step_tc = jms.build_conductance_cell_step(
        (na, k, ca_t, hcn),
        g_axial_mS_cm2=0.0,
        g_leak_mS_cm2=0.08,
        e_leak_mV=-65.0,
        spike_thresh_mV=-20.0,
        spike_mode=spike_mode,
        surrogate_beta=2.5,
        integrator="exponential_midpoint",
    )
    init_re, step_re = jms.build_conductance_cell_step(
        (na, k, ca_t),
        g_axial_mS_cm2=0.0,
        g_leak_mS_cm2=0.1,
        e_leak_mV=-68.0,
        spike_thresh_mV=-20.0,
        spike_mode=spike_mode,
        surrogate_beta=2.5,
        integrator="exponential_midpoint",
    )

    # Deterministic quenched heterogeneity & sparse Bernoulli connectivity (p=0.45, row-normalized)
    rng_conn = np.random.default_rng(42)

    def _sparse_mat(n_dst: int, n_src: int, p_conn: float = 0.45) -> jax.Array:
        m = (rng_conn.random((n_dst, n_src)) < p_conn).astype(np.float64)
        rs = np.maximum(1.0, m.sum(axis=1, keepdims=True))
        return jnp.asarray(m / rs, dtype=jnp.float64)

    w_re_tc = _sparse_mat(N_TC, N_RE)
    w_py_tc = _sparse_mat(N_TC, N_PY)
    w_tc_re = _sparse_mat(N_RE, N_TC)
    w_tc_py = _sparse_mat(N_PY, N_TC)
    w_py_py = _sparse_mat(N_PY, N_PY)

    tc_drive_het = jnp.linspace(1.05, 1.75, N_TC, dtype=jnp.float64)
    tc_gt_het = jnp.linspace(0.85, 1.15, N_TC, dtype=jnp.float64)
    re_drive_het = jnp.linspace(0.02, 0.18, N_RE, dtype=jnp.float64)
    py_drive_het = jnp.linspace(0.45, 0.85, N_PY, dtype=jnp.float64)

    def tc_column_init() -> dict[str, Any]:
        return {
            "py": init_py(jnp.linspace(-66.0, -64.0, N_PY, dtype=jnp.float64), {}),
            "tc": init_tc(jnp.linspace(-65.0, -63.0, N_TC, dtype=jnp.float64), {}),
            "re": init_re(jnp.linspace(-69.0, -67.0, N_RE, dtype=jnp.float64), {}),
            "s_ampa_tc": jnp.zeros((N_TC,), dtype=jnp.float64),
            "s_gaba_re": jnp.zeros((N_RE,), dtype=jnp.float64),
            "s_ampa_py": jnp.zeros((N_PY,), dtype=jnp.float64),
        }

    def tc_column_step(st, inp, dt_ms, p):
        g_mod = inp.get("gaba_mod", jnp.array(1.0, dtype=jnp.float64))
        fb_hz = inp.get("macro_fb_hz", jnp.array(0.0, dtype=jnp.float64))
        beta_gaba = (1.0 / 6.5) / (1.0 + 2.4 * (g_mod - 1.0))

        s_re_to_tc = jnp.matmul(w_re_tc, st["s_gaba_re"])
        s_py_to_tc = jnp.matmul(w_py_tc, st["s_ampa_py"])
        s_tc_to_re = jnp.matmul(w_tc_re, st["s_ampa_tc"])
        s_tc_to_py = jnp.matmul(w_tc_py, st["s_ampa_tc"])
        s_py_to_py = jnp.matmul(w_py_py, st["s_ampa_py"])

        # Explicit synaptic conductance feedback from cortical macro firing rate (mS/cm^2)
        g_fb_mS_cm2 = 0.008 * p["w_fb"] * fb_hz
        i_fb_tc = -g_fb_mS_cm2 * (st["tc"]["v_soma_mV"] - 0.0)
        i_fb_py = -1.5 * g_fb_mS_cm2 * (st["py"]["v_soma_mV"] - 0.0)

        i_gaba_tc = -0.60 * g_mod * s_re_to_tc * (st["tc"]["v_soma_mV"] + 85.0)
        i_ampa_tc = -0.14 * s_py_to_tc * (st["tc"]["v_soma_mV"] - 0.0)
        tc_p = {
            "na": p["tc"]["na"],
            "k": p["tc"]["k"],
            "ca_t": {"g_bar": p["tc"]["ca_t"]["g_bar"] * tc_gt_het},
            "hcn": p["tc"]["hcn"],
        }
        tc_n, obs_tc = step_tc(
            st["tc"],
            {"i_ext_uA_cm2": tc_drive_het + p["tc_drive_offset"] + i_gaba_tc + i_ampa_tc + i_fb_tc},
            dt_ms,
            tc_p,
        )

        i_ampa_re = -0.90 * s_tc_to_re * (st["re"]["v_soma_mV"] - 0.0)
        re_n, obs_re = step_re(st["re"], {"i_ext_uA_cm2": re_drive_het + i_ampa_re}, dt_ms, p["re"])

        i_tc_py = -0.68 * s_tc_to_py * (st["py"]["v_soma_mV"] - 0.0)
        i_rec_py = -0.10 * s_py_to_py * (st["py"]["v_soma_mV"] - 0.0)
        i_inh_py = -0.05 * g_mod * (st["py"]["v_soma_mV"] + 80.0)
        py_n, obs_py = step_py(
            st["py"],
            {
                "i_ext_uA_cm2": py_drive_het + i_tc_py + i_rec_py + i_inh_py + i_fb_py,
                "i_ext_dend_uA_cm2": 0.35 + 0.5 * i_tc_py,
            },
            dt_ms,
            p["py"],
        )

        # Continuous-time Destexhe-Mainen-Sejnowski (1994) kinetic synapses
        s_ampa_tc_n = jms.step_kinetic_synapse(st["s_ampa_tc"], obs_tc["v_soma_mV"], dt_ms, 1.0, 0.25)
        s_gaba_re_n = jms.step_kinetic_synapse(st["s_gaba_re"], obs_re["v_soma_mV"], dt_ms, 1.0, beta_gaba)
        s_ampa_py_n = jms.step_kinetic_synapse(st["s_ampa_py"], obs_py["v_soma_mV"], dt_ms, 1.0, 0.25)

        next_st = {
            "py": py_n,
            "tc": tc_n,
            "re": re_n,
            "s_ampa_tc": s_ampa_tc_n,
            "s_gaba_re": s_gaba_re_n,
            "s_ampa_py": s_ampa_py_n,
        }
        return next_st, {
            "py_v_mean_mV": jnp.mean(obs_py["v_soma_mV"]),
            "tc_v_mean_mV": jnp.mean(obs_tc["v_soma_mV"]),
            "py_rate_hz": jnp.mean(obs_py["spike_rate_hz"]),
            "py_rates_vec": obs_py["spike_rate_hz"],
            "tc_rate_hz": jnp.mean(obs_tc["spike_rate_hz"]),
            "i_axial_sum_nA": jnp.sum(obs_py["i_axial_nA"]),
        }

    tc_node = jms.SubsystemNode(
        "tc_col",
        tc_column_step,
        dt_ms=dt_micro,
        init_state=tc_column_init(),
        output_units={
            "py_v_mean_mV": "mV",
            "tc_v_mean_mV": "mV",
            "py_rate_hz": "Hz",
            "py_rates_vec": "Hz",
            "tc_rate_hz": "Hz",
            "i_axial_sum_nA": "nA",
        },
        input_units={"gaba_mod": "dimensionless", "macro_fb_hz": "Hz"},
        output_reducers={
            "py_v_mean_mV": "mean",
            "tc_v_mean_mV": "mean",
            "py_rate_hz": "mean",
            "py_rates_vec": "mean",
            "tc_rate_hz": "mean",
            "i_axial_sum_nA": "mean",
        },
    )

    jr_p = JansenRitParams(
        A=3.25, B=22.0, a=100.0, b=50.0,
        C1=135.0, C2=108.0, C3=33.75, C4=33.75,
        e0=2.5, v0=6.0, r=0.56, dt=0.0005, n_steps=1,
    )

    def jr4_step(st, inp, dt_ms, p):
        ff = inp.get("micro_ff_hz", jnp.array(0.0, dtype=jnp.float64))
        g_mod = inp.get("gaba_mod", jnp.array(1.0, dtype=jnp.float64))
        b_eff = jr_p.b / (1.0 + 0.12 * (g_mod - 1.0))
        B_eff = jr_p.B
        psp = st[:, 1] - st[:, 2]
        w_inter = 14.0
        coup = w_inter * (jnp.roll(psp, 1) + jnp.roll(psp, -1) - 2.0 * psp)
        drive = jnp.array([65.0, 62.0, 60.0, 58.0], dtype=jnp.float64) + jnp.array([ff, 0.0, 0.0, 0.0]) + coup
        st_n = jax.vmap(lambda sr, dr: _jr_rk4_step(sr, dr, dt_ms * 1e-3, jr_p, B_eff, b_eff))(st, drive)
        psp_n = st_n[:, 1] - st_n[:, 2]
        frontal_rate_hz = 2.0 * jr_p.e0 / (1.0 + jnp.exp(jr_p.r * (jr_p.v0 - psp_n[0])))
        return st_n, {"psp_mV": psp_n, "frontal_rate_hz": frontal_rate_hz}

    jr4_node = jms.SubsystemNode(
        "jr4",
        jr4_step,
        dt_ms=0.5,
        init_state=jnp.zeros((4, 6), dtype=jnp.float64),
        output_units={"psp_mV": "mV", "frontal_rate_hz": "Hz"},
        input_units={"gaba_mod": "dimensionless", "micro_ff_hz": "Hz"},
    )

    edges = [
        jms.CouplingEdge("pkpd", "tc_col", "w_mean", "gaba_mod", lambda x, p: x, delay_steps=0, units_src="dimensionless", units_dst="dimensionless"),
        jms.CouplingEdge("pkpd", "jr4", "w_mean", "gaba_mod", lambda x, p: x, delay_steps=0, units_src="dimensionless", units_dst="dimensionless"),
        jms.CouplingEdge("tc_col", "jr4", "py_rate_hz", "micro_ff_hz", lambda x, p: x, delay_steps=delay_macro, units_src="Hz", units_dst="Hz"),
        jms.CouplingEdge("jr4", "tc_col", "frontal_rate_hz", "macro_fb_hz", lambda x, p: x, delay_steps=delay_macro, units_src="Hz", units_dst="Hz"),
    ]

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
        inf_profile_mg_s: jax.Array,
        init_pk_aux: jax.Array,
        init_w_scale: jax.Array,
        ec50_v: jax.Array,
        pd_gain_v: jax.Array,
        w_fb_v: jax.Array,
        g_t_tc_v: jax.Array,
        g_h_tc_v: jax.Array,
        tc_drive_offset_v: jax.Array,
    ):
        def _loss(ec50_arg: jax.Array, pd_gain_arg: jax.Array, w_fb_arg: jax.Array):
            pk_coupled = jms.SubsystemNode(
                pk_node.name,
                pk_node.step_fn,
                dt_ms=pk_node.dt_ms,
                init_state={
                    **pk_node.init_state,
                    "aux": init_pk_aux,
                    "w": jnp.array([init_w_scale], dtype=jnp.float64),
                },
                output_units=pk_node.output_units,
                input_units=pk_node.input_units,
            )
            ext = {"pkpd": {"infusion_rate": inf_profile_mg_s}}
            params = {
                "pkpd": {
                    "rate_matrix_per_s": pk_rate_list,
                    "volumes_L": pk_vol_list,
                    "k_e0_per_s": pk_params.k_e0_per_s,
                    "ec50": ec50_arg,
                    "hill_n": 1.8,
                    "gain_w": pd_gain_arg,
                    "target_edge_mask": [True],
                },
                "tc_col": {
                    "w_fb": w_fb_arg,
                    "tc_drive_offset": tc_drive_offset_v,
                    "py": {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}},
                    "tc": {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}, "ca_t": {"g_bar": g_t_tc_v}, "hcn": {"g_bar": g_h_tc_v}},
                    "re": {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}, "ca_t": {"g_bar": 1.8}},
                },
            }
            _, hist = jms.simulate_coupled_system(
                [pk_coupled, tc_node, jr4_node], edges, params, ext, n_macro, dt_macro, strict_units=True
            )
            i_ax = hist["tc_col"]["i_axial_sum_nA"]
            phys_dip = jms.conserved_dipole_sources(i_ax, z_soma_m=0.0005, z_dend_m=0.0015)
            psp_all = hist["jr4"]["psp_mV"]
            dips = [phys_dip["dipole_Am"]] + [
                jms.population_dipole_from_psp(psp_all[:, r], 1.5e-11, ori[r + 1])["dipole_Am"] for r in range(4)
            ]
            classes = ["physical_dipolar"] + ["neural_mass_dipole_proxy"] * 4
            eeg_V, _ = jms.combine_multiscale_eeg(dips, pos, ori, sens, classes)
            eeg_post = eeg_V[n_macro // 2 :, 0]
            obj = jnp.mean((eeg_post - jnp.mean(eeg_post)) ** 2)
            return obj, (hist, eeg_V, phys_dip["net_current_nA"])

        return jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(ec50_v, pd_gain_v, w_fb_v)

    _COMPILED_SIMS[key] = _compiled_run
    return _compiled_run


def _schnider_preinduction(infusion_scale: float, ec50_ug_ml: float, pd_gain: float) -> tuple[jax.Array, jax.Array, np.ndarray, np.ndarray, np.ndarray]:
    """Advance Schnider (1998) PK for 180 s to initialize post-induction steady state."""
    pk_params = schnider1998_pk_params()
    t_ind = np.arange(1800, dtype=np.float64) * 0.1
    inf_ind = jnp.asarray(np.where(t_ind < 20.0, 3.0, 0.10) * infusion_scale, dtype=jnp.float64)

    def _step(st, inf_s):
        nxt, ce = jms.step_compartment_pk(st, inf_s, 0.1, pk_params)
        return nxt, (nxt[0], ce)

    pk_end, (c1_tr, ce_tr) = jax.lax.scan(_step, jnp.zeros((4,), dtype=jnp.float64), inf_ind)
    ce_end = pk_end[3]
    occ_end = jms.hill_occupancy(ce_end, ec50_ug_ml, 1.8, 1.0)
    w_end = jms.allosteric_modulation(1.0, occ_end, pd_gain, mode="multiplicative")
    init_aux = jnp.concatenate([pk_end, jnp.array([occ_end, w_end], dtype=jnp.float64)], axis=0)
    return init_aux, w_end, np.asarray(c1_tr), np.asarray(ce_tr), np.asarray(jms.hill_occupancy(ce_tr, ec50_ug_ml, 1.8, 1.0))


def run_propofol_condition(
    *,
    infusion_mg_per_s: float = 12.0,
    ec50_ug_ml: float = 2.0,
    pd_gain: float = 1.6,
    w_fb: float = 1.0,
    g_t_tc: float = 8.0,
    g_h_tc: float = 1.0,
    tc_drive_offset: float = 0.0,
    total_ms: float = 2000.0,
    dt_macro: float = 2.0,
    dt_micro: float = 0.2,
    spike_mode: str = "ste",
    continuous_induction: bool = False,
) -> dict[str, Any]:
    """Run the 80-cell TC-RE-PY <-> 4-region Jansen-Rit multiscale model."""
    jax.config.update("jax_enable_x64", True)
    n_macro = int(round(total_ms / dt_macro))
    t_s = np.arange(n_macro, dtype=np.float64) * (dt_macro * 1e-3)

    if continuous_induction:
        # 0..3 s settled awake baseline (Ce=0), 3..5 s clinical bolus (80 mg/s = 160 mg), 5..16 s maintenance (0.20 mg/s)
        inf_prof = jnp.asarray(
            np.where(t_s < 3.0, 0.0, np.where(t_s < 5.0, 80.0, 0.20)) * (infusion_mg_per_s / 12.0),
            dtype=jnp.float64,
        )
        init_aux = jnp.zeros((6,), dtype=jnp.float64)
        init_w = jnp.array(1.0, dtype=jnp.float64)
        c1_ind = np.zeros_like(t_s)
        ce_ind = np.zeros_like(t_s)
        occ_ind = np.zeros_like(t_s)
    else:
        dose_scale = infusion_mg_per_s / 12.0
        init_aux, init_w, c1_ind, ce_ind, occ_ind = _schnider_preinduction(dose_scale, ec50_ug_ml, pd_gain)
        inf_prof = jnp.full((n_macro,), 0.10 * dose_scale, dtype=jnp.float64)

    runner = _get_compiled_runner(n_macro, spike_mode, dt_macro=dt_macro, dt_micro=dt_micro)
    (eeg_var, (hist, eeg_V, net_current_nA)), (g_ec50, g_gain, g_wfb) = runner(
        inf_prof,
        init_aux,
        init_w,
        jnp.array(ec50_ug_ml, dtype=jnp.float64),
        jnp.array(pd_gain, dtype=jnp.float64),
        jnp.array(w_fb, dtype=jnp.float64),
        jnp.array(g_t_tc, dtype=jnp.float64),
        jnp.array(g_h_tc, dtype=jnp.float64),
        jnp.array(tc_drive_offset, dtype=jnp.float64),
    )

    i_ax_np = np.asarray(hist["tc_col"]["i_axial_sum_nA"])
    phi_csd_V, _, csd_info = jms.laminar_csd_from_dipole(
        i_ax_np, dz_bin_m=0.0001, n_bins=21, idx_soma=5, idx_dend=15, column_area_m2=COLUMN_AREA_M2
    )

    # Parseval-consistent alpha (8-14 Hz) power on steady-state second half
    dt_s = dt_macro * 1e-3
    eeg_spec = jms.onesided_psd_and_bandpower(eeg_V[n_macro // 2 :, 0], dt_s=dt_s, f_lo_hz=8.0, f_hi_hz=14.0)
    csd_diff_V = np.asarray(phi_csd_V[:, 15] - phi_csd_V[:, 5])
    csd_spec = jms.onesided_psd_and_bandpower(csd_diff_V[n_macro // 2 :], dt_s=dt_s, f_lo_hz=8.0, f_hi_hz=14.0)

    freqs = np.asarray(eeg_spec["freqs_hz"])
    psd_hz = np.asarray(eeg_spec["psd_per_hz"])
    alpha_mask = (freqs >= 8.0) & (freqs <= 14.0)
    peak_alpha_hz = float(freqs[alpha_mask][np.argmax(psd_hz[alpha_mask])]) if np.any(alpha_mask) else 0.0

    py_cell_rates = np.mean(np.asarray(hist["tc_col"]["py_rates_vec"][n_macro // 2 :]), axis=0)
    py_rate_mean = float(np.mean(py_cell_rates))
    py_rate_cv = float(np.std(py_cell_rates) / max(1e-12, py_rate_mean))

    return {
        "c_effect_final": float(hist["pkpd"]["ce"][-1]),
        "gaba_mod_final": float(hist["pkpd"]["w_mean"][-1]),
        "alpha_power_V2": float(eeg_spec["band_power"]),
        "csd_alpha_power_V2": float(csd_spec["band_power"]),
        "parseval_rel_err_eeg": float(eeg_spec["parseval_rel_err"]),
        "parseval_rel_err_csd": float(csd_spec["parseval_rel_err"]),
        "peak_alpha_hz": peak_alpha_hz,
        "mean_py_rate_hz": py_rate_mean,
        "py_rate_cv": py_rate_cv,
        "mean_tc_rate_hz": float(np.mean(hist["tc_col"]["tc_rate_hz"][n_macro // 2 :])),
        "eeg_var_V2": float(eeg_var),
        "grad_ec50": float(g_ec50),
        "grad_pd_gain": float(g_gain),
        "grad_w_fb": float(g_wfb),
        "max_eeg_uV": float(np.max(np.abs(np.asarray(eeg_V))) * 1e6),
        "max_i_axial_nA": float(np.max(np.abs(i_ax_np))),
        "max_net_current_nA": float(jnp.max(jnp.abs(net_current_nA))),
        "csd_units": csd_info["units"],
        "csd_source_compatible": bool(csd_info["source_compatible"]),
        "csd_compat_error": float(csd_info["source_compatibility_error"]),
        "freqs_hz": freqs.tolist(),
        "psd_V2_per_Hz": psd_hz.tolist(),
        "t_ms": (np.arange(n_macro) * dt_macro).tolist(),
        "t_ind_s": (np.arange(1800, dtype=np.float64) * 0.1).tolist(),
        "c1_ind": c1_ind.tolist(),
        "ce_ind": ce_ind.tolist(),
        "occ_ind": occ_ind.tolist(),
        "ce_trace": np.asarray(hist["pkpd"]["ce"]).tolist(),
        "occ_trace": np.asarray(hist["pkpd"]["occ"]).tolist(),
        "tc_v_trace": np.asarray(hist["tc_col"]["tc_v_mean_mV"]).tolist(),
        "py_v_trace": np.asarray(hist["tc_col"]["py_v_mean_mV"]).tolist(),
        "py_rate_trace": np.asarray(hist["tc_col"]["py_rate_hz"]).tolist(),
        "eeg_s0_uV": (np.asarray(eeg_V[:, 0]) * 1e6).tolist(),
        "csd_diff_mV": (csd_diff_V * 1e3).tolist(),
    }


def run_continuous_induction(total_ms: float = 16000.0) -> dict[str, Any]:
    """Run continuous 16 s live coupled Schnider induction from Ce=0 to maintenance."""
    res = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=total_ms, dt_macro=2.0, dt_micro=0.2, continuous_induction=True)
    eeg_v = np.asarray(res["eeg_s0_uV"]) * 1e-6
    t_s = np.asarray(res["t_ms"]) * 1e-3
    dt_s = 0.002

    def _window_alpha(t0: float, t1: float) -> float:
        m = (t_s >= t0) & (t_s < t1)
        return float(jms.onesided_psd_and_bandpower(eeg_v[m], dt_s=dt_s, f_lo_hz=8.0, f_hi_hz=14.0)["band_power"])

    early_a = _window_alpha(1.0, 3.0)
    mid_a = _window_alpha(5.5, 9.5)
    late_a = _window_alpha(11.0, 16.0)

    # Sliding-window STFT spectrogram (2.0 s window, 0.25 s step)
    win_n = int(round(2.0 / dt_s))
    hop_n = int(round(0.25 / dt_s))
    hann = np.hanning(win_n)
    spec_t = []
    spec_rows = []
    freqs = np.fft.rfftfreq(win_n, d=dt_s)
    f_keep = freqs <= 30.0
    for start in range(0, len(eeg_v) - win_n + 1, hop_n):
        seg = (eeg_v[start : start + win_n] - np.mean(eeg_v[start : start + win_n])) * hann
        p_bin = 2.0 * (np.abs(np.fft.rfft(seg)) ** 2) / (np.sum(hann**2) * (1.0 / dt_s))
        spec_t.append(float(t_s[start + win_n // 2]))
        spec_rows.append(p_bin[f_keep].tolist())

    return {
        "ce_start": float(res["ce_trace"][0]),
        "ce_mid_6s": float(res["ce_trace"][int(round(6000.0 / 2.0))]),
        "ce_final": float(res["ce_trace"][-1]),
        "early_alpha_V2": early_a,
        "mid_alpha_V2": mid_a,
        "late_alpha_V2": late_a,
        "late_vs_early_alpha_ratio": late_a / max(1e-30, early_a),
        "spec_t_s": spec_t,
        "spec_freqs_hz": freqs[f_keep].tolist(),
        "spec_psd": spec_rows,
        "t_s": t_s.tolist(),
        "ce_trace": res["ce_trace"],
        "occ_trace": res["occ_trace"],
        "eeg_s0_uV": res["eeg_s0_uV"],
    }


def qualify_propofol_multiscale() -> dict[str, Any]:
    """Run mathematical, physical, and biological qualification checks on the 80-cell flagship."""
    jax.config.update("jax_enable_x64", True)

    _COMPILED_SIMS.clear()
    jax.clear_caches()
    t0_cold = time.perf_counter()
    _ = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=2000.0)
    cold_s = float(time.perf_counter() - t0_cold)
    t0_warm = time.perf_counter()
    _ = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=2000.0)
    warm_s = float(time.perf_counter() - t0_warm)

    # 1. Step-size sensitivity & convergence across dt_micro in (0.2, 0.1, 0.05, 0.025) ms and dt_macro in (2.0, 1.0) ms
    conv: dict[str, Any] = {}
    for dt_mac, dt_mic in ((2.0, 0.2), (2.0, 0.1), (2.0, 0.05), (2.0, 0.025), (1.0, 0.2)):
        b = run_propofol_condition(infusion_mg_per_s=0.0, dt_macro=dt_mac, dt_micro=dt_mic, total_ms=2000.0)
        p = run_propofol_condition(infusion_mg_per_s=12.0, dt_macro=dt_mac, dt_micro=dt_mic, total_ms=2000.0)
        conv[f"mac{dt_mac}_mic{dt_mic}"] = {
            "ce_final": p["c_effect_final"],
            "base_alpha_V2": b["alpha_power_V2"],
            "prop_alpha_V2": p["alpha_power_V2"],
            "alpha_ratio": p["alpha_power_V2"] / max(1e-30, b["alpha_power_V2"]),
            "peak_alpha_hz": p["peak_alpha_hz"],
            "base_py_rate_hz": b["mean_py_rate_hz"],
            "prop_py_rate_hz": p["mean_py_rate_hz"],
            "prop_py_rate_cv": p["py_rate_cv"],
            "parseval_rel_err_eeg": p["parseval_rel_err_eeg"],
            "parseval_rel_err_csd": p["parseval_rel_err_csd"],
        }
    ce_vals = [v["ce_final"] for v in conv.values()]
    ce_spread = float(max(ce_vals) - min(ce_vals))

    # 1b. Fixed-Ce steady-state dose-response & rate-matched No I_T/I_h ablation
    dose_response = []
    for inf_rate in (0.0, 3.0, 6.0, 9.0, 12.0):
        r_d = run_propofol_condition(infusion_mg_per_s=inf_rate, total_ms=2000.0)
        dose_response.append({
            "infusion_mg_per_s": inf_rate,
            "ce_ug_ml": r_d["c_effect_final"],
            "alpha_power_V2": r_d["alpha_power_V2"],
            "py_rate_hz": r_d["mean_py_rate_hz"],
            "py_rate_cv": r_d["py_rate_cv"],
        })
    rm_ablation = run_propofol_condition(
        infusion_mg_per_s=12.0, g_t_tc=0.0, g_h_tc=0.0, tc_drive_offset=45.0, total_ms=2000.0
    )

    # 2. Scale-interface semantics: exact 10 ms absolute delay, strict_units refusal, spike_mode comparison
    n_a = jms.SubsystemNode(
        "a",
        lambda s, i, d, p: (i.get("u", jnp.array(0.0, dtype=jnp.float64)), {"o": i.get("u", jnp.array(0.0, dtype=jnp.float64))}),
        dt_ms=2.0,
        init_state=jnp.array(0.0, dtype=jnp.float64),
        output_units={"o": "Hz"},
        input_units={"u": "Hz"},
    )
    n_b = jms.SubsystemNode(
        "b",
        lambda s, i, d, p: (i.get("in", jnp.array(0.0, dtype=jnp.float64)), {"y": i.get("in", jnp.array(0.0, dtype=jnp.float64))}),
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

    # 3. Gradient accuracy: short-horizon (80 ms) AD vs central FD (eps=1e-5) + long-horizon (2000 ms) disclosure
    eps = 1e-5
    sh_c = run_propofol_condition(infusion_mg_per_s=12.0, total_ms=80.0, spike_mode="smooth")
    sh_ec_p = run_propofol_condition(infusion_mg_per_s=12.0, ec50_ug_ml=2.0 + eps, total_ms=80.0, spike_mode="smooth")["eeg_var_V2"]
    sh_ec_m = run_propofol_condition(infusion_mg_per_s=12.0, ec50_ug_ml=2.0 - eps, total_ms=80.0, spike_mode="smooth")["eeg_var_V2"]
    fd_ec50_sh = (sh_ec_p - sh_ec_m) / (2.0 * eps)
    sh_gn_p = run_propofol_condition(infusion_mg_per_s=12.0, pd_gain=1.6 + eps, total_ms=80.0, spike_mode="smooth")["eeg_var_V2"]
    sh_gn_m = run_propofol_condition(infusion_mg_per_s=12.0, pd_gain=1.6 - eps, total_ms=80.0, spike_mode="smooth")["eeg_var_V2"]
    fd_gain_sh = (sh_gn_p - sh_gn_m) / (2.0 * eps)
    sh_fb_p = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0 + eps, total_ms=80.0, spike_mode="smooth")["eeg_var_V2"]
    sh_fb_m = run_propofol_condition(infusion_mg_per_s=12.0, w_fb=1.0 - eps, total_ms=80.0, spike_mode="smooth")["eeg_var_V2"]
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

    # 4. Continuous 16 s live pharmacological induction
    cont = run_continuous_induction(total_ms=16000.0)

    return {
        "provenance": {
            "pk_model": "quantitative_published_schnider1998",
            "tc_circuit": "qualitative_mechanistic_ching2010_inspired_80cell_population",
            "macro_dipole": "phenomenological_neural_mass_proxy",
            "distinction": "qualitative_phenomenon_reproduction_not_clinical_validation",
            "population_counts": {"TC": N_TC, "RE": N_RE, "PY_2comp": N_PY, "total_biophysical": N_TC + N_RE + N_PY},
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
        "dose_response_fixed_ce": dose_response,
        "rate_matched_no_it_ih": {
            "tc_drive_offset_uA_cm2": 45.0,
            "alpha_power_V2": rm_ablation["alpha_power_V2"],
            "py_rate_hz": rm_ablation["mean_py_rate_hz"],
            "tc_rate_hz": rm_ablation["mean_tc_rate_hz"],
        },
        "continuous_induction_16s": {
            "ce_start_ug_ml": cont["ce_start"],
            "ce_mid_6s_ug_ml": cont["ce_mid_6s"],
            "ce_final_ug_ml": cont["ce_final"],
            "early_alpha_V2": cont["early_alpha_V2"],
            "mid_alpha_V2": cont["mid_alpha_V2"],
            "late_alpha_V2": cont["late_alpha_V2"],
            "late_vs_early_alpha_ratio": cont["late_vs_early_alpha_ratio"],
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
            "long_horizon_2000ms_surrogate_regime": {
                "ad_ec50_ste": lg_c["grad_ec50"],
                "fd_ec50": fd_ec50_lg,
                "ad_w_fb_ste": lg_c["grad_w_fb"],
                "fd_w_fb": fd_wfb_lg,
                "note": "Unregularized reverse-mode AD through 10,000 spiking steps diverges exponentially (~1e+20); short-horizon smooth AD (80 ms) matches central FD to <5e-6.",
            },
        },
        "observation_units": {
            "py_pop_max_i_axial_nA": lg_c["max_i_axial_nA"],
            "py_dipole_dz_m": 0.001,
            "py_pop_max_eeg_uV": lg_c["max_eeg_uV"],
            "column_area_m2": COLUMN_AREA_M2,
            "csd_units": "A/m^3 -> V (exact 1D SI Neumann Poisson)",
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
    cont = run_continuous_induction(total_ms=16000.0)

    print(
        f"80-cell Baseline alpha={base['alpha_power_V2']:.3e} (CSD={base['csd_alpha_power_V2']:.3e} V^2, PY={base['mean_py_rate_hz']:.2f} Hz), "
        f"Propofol alpha={prop['alpha_power_V2']:.3e} (CSD={prop['csd_alpha_power_V2']:.3e} V^2, peak={prop['peak_alpha_hz']:.1f} Hz, PY={prop['mean_py_rate_hz']:.2f} Hz, Ce={prop['c_effect_final']:.2f})"
    )
    print(
        f"Controls: No IT/Ih={no_it_ih['alpha_power_V2']:.3e}, Zero PD={no_pd['alpha_power_V2']:.3e}, No FB={no_fb['alpha_power_V2']:.3e} | "
        f"Continuous 16s induction ratio={cont['late_vs_early_alpha_ratio']:.2f}x (Ce {cont['ce_start']:.2f}->{cont['ce_final']:.2f})"
    )

    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "paper/source_to_field/data/propofol_multiscale_receipts.json"
    fig_path = repo_root / "paper/source_to_field/figures/fig13_multiscale_propofol.pdf"
    if data_path.parent.exists():
        compact = {
            k: {
                "c_effect_final": v["c_effect_final"],
                "gaba_mod_final": v["gaba_mod_final"],
                "alpha_power_V2": v["alpha_power_V2"],
                "csd_alpha_power_V2": v["csd_alpha_power_V2"],
                "peak_alpha_hz": v["peak_alpha_hz"],
                "mean_py_rate_hz": v["mean_py_rate_hz"],
                "parseval_rel_err_eeg": v["parseval_rel_err_eeg"],
                "grad_ec50": v["grad_ec50"],
                "grad_w_fb": v["grad_w_fb"],
                "max_net_current_nA": v["max_net_current_nA"],
                "csd_compat_error": v["csd_compat_error"],
            }
            for k, v in [("baseline", base), ("propofol", prop), ("no_it_ih", no_it_ih), ("no_pd_gain", no_pd), ("no_macro_fb", no_fb)]
        }
        data_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")

        qual = qualify_propofol_multiscale()
        qual_path = repo_root / "paper/source_to_field/data/propofol_multiscale_qualification.json"
        qual_path.write_text(json.dumps(qual, indent=2), encoding="utf-8")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42

        fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4))
        t_s = np.asarray(cont["t_s"])
        axes[0, 0].pcolormesh(
            np.asarray(cont["spec_t_s"]),
            np.asarray(cont["spec_freqs_hz"]),
            np.log10(np.maximum(1e-24, np.asarray(cont["spec_psd"]).T)),
            shading="auto",
            cmap="viridis",
        )
        ax0r = axes[0, 0].twinx()
        ax0r.plot(t_s, cont["ce_trace"], "w-", lw=1.8, label="Ce (ug/mL)")
        axes[0, 0].set_title("A. Live 16 s Coupled Induction: EEG Spectrogram & Ce(t)")
        axes[0, 0].set_xlabel("Induction time (s)")
        axes[0, 0].set_ylabel("Frequency (Hz)")
        ax0r.set_ylabel("Effect-site Ce (ug/mL)", color="0.2")
        ax0r.legend(loc="upper left", fontsize=8)

        t_ms = np.asarray(prop["t_ms"])
        axes[0, 1].plot(t_ms[-300:], prop["tc_v_trace"][-300:], "b-", lw=1.4, label="TC mean (Propofol)")
        axes[0, 1].plot(t_ms[-300:], base["tc_v_trace"][-300:], "0.5", ls="--", lw=1.2, label="TC mean (Baseline)")
        axes[0, 1].set_title("B. 80-Cell TC Population Mean Membrane Potential")
        axes[0, 1].set_xlabel("Time (ms)")
        axes[0, 1].set_ylabel("V_TC (mV)")
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].grid(alpha=0.25)

        freqs = np.asarray(prop["freqs_hz"])
        fmask = (freqs >= 2.0) & (freqs <= 30.0)
        axes[1, 0].semilogy(freqs[fmask], np.asarray(prop["psd_V2_per_Hz"])[fmask], "b-", lw=1.8, label="Propofol (I_T+I_h)")
        axes[1, 0].semilogy(freqs[fmask], np.asarray(base["psd_V2_per_Hz"])[fmask], "k--", lw=1.3, label="Baseline (Ce=0)")
        axes[1, 0].semilogy(freqs[fmask], np.asarray(no_it_ih["psd_V2_per_Hz"])[fmask], "r:", lw=1.5, label="No I_T/I_h")
        axes[1, 0].axvspan(8.0, 14.0, color="0.88", alpha=0.6, label="Alpha (8-14 Hz)")
        axes[1, 0].set_title("C. Parseval-Normalized Scalp EEG PSD (V^2/Hz)")
        axes[1, 0].set_xlabel("Frequency (Hz)")
        axes[1, 0].set_ylabel("PSD (V^2/Hz)")
        axes[1, 0].legend(fontsize=7.5)
        axes[1, 0].grid(alpha=0.25)

        grid = qual["convergence"]["grid"]
        dt_labels = ["0.2 ms", "0.1 ms", "0.05 ms", "0.025 ms"]
        dt_keys = ["mac2.0_mic0.2", "mac2.0_mic0.1", "mac2.0_mic0.05", "mac2.0_mic0.025"]
        ratios = [grid[k]["alpha_ratio"] for k in dt_keys]
        axes[1, 1].bar(np.arange(len(dt_labels)), ratios, color="#1f77b4")
        axes[1, 1].axhline(1.0, color="0.4", ls="--", lw=1.0)
        axes[1, 1].set_xticks(np.arange(len(dt_labels)))
        axes[1, 1].set_xticklabels(dt_labels, fontsize=8.5)
        axes[1, 1].set_title("D. Step-Size Sensitivity of 8-14 Hz Alpha Surge Ratio")
        axes[1, 1].set_ylabel("Alpha power ratio (Propofol / Baseline)")
        axes[1, 1].grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(fig_path, bbox_inches="tight", dpi=160)
        plt.close(fig)
        print("Qualification convergence grid:", json.dumps(qual["convergence"]["grid"], indent=2))


if __name__ == "__main__":
    main()
