"""Three-Cell Minimal Motif Tutorial: Pharmacological Thalamocortical-Cortical Coupling.

TUTORIAL SCOPE:
    This is a minimal 3-cell (1 TC + 1 RE + 1 two-compartment PY) pedagogical motif
    demonstrating JaxFNE's unified H-State PK/PD + multirate coupling + SI CSD/EEG API
    with timestep-convergent ``exponential_midpoint`` integration, kinetic synapses,
    and Parseval-consistent spectral power. For the full heterogeneous 80-cell
    biophysical population circuit with continuous 16 s pharmacological induction, see
    ``examples/propofol_multiscale_flagship.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp

import jaxfne as jtfne
from jaxfne.emitters_jansen_rit import JansenRitParams, jansen_rit_rhs


def _exp_euler(g: jax.Array, g_inf: jax.Array, dt: float, tau: float) -> jax.Array:
    return g_inf + (g - g_inf) * jnp.exp(-dt / tau)


def run_three_cell_motif(
    *,
    infusion_mg_per_s: float = 12.0,
    dt_macro: float = 2.0,
    dt_micro: float = 0.2,
    total_ms: float = 1200.0,
) -> dict[str, float]:
    """Run the minimal 3-cell TC-RE-PY <-> Jansen-Rit tutorial motif."""
    jax.config.update("jax_enable_x64", True)
    jms = jtfne.multiscale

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

    init_py, step_py = jms.build_conductance_cell_step(
        (na, k), g_axial_mS_cm2=0.8, e_leak_mV=-66.0, spike_thresh_mV=-20.0, integrator="exponential_midpoint"
    )
    init_tc, step_tc = jms.build_conductance_cell_step(
        (na, k, ca_t, hcn), g_leak_mS_cm2=0.08, e_leak_mV=-65.0, spike_thresh_mV=-20.0, integrator="exponential_midpoint"
    )
    init_re, step_re = jms.build_conductance_cell_step(
        (na, k, ca_t), g_leak_mS_cm2=0.1, e_leak_mV=-68.0, spike_thresh_mV=-20.0, integrator="exponential_midpoint"
    )

    def _tc_step(st, inp, dt_ms, p):
        g_mod = inp.get("gaba_mod", jnp.array(1.0, dtype=jnp.float64))
        fb_hz = inp.get("macro_fb_hz", jnp.array(0.0, dtype=jnp.float64))
        beta_gaba = (1.0 / 6.5) / (1.0 + 2.4 * (g_mod - 1.0))
        i_fb = -0.008 * fb_hz * (st["tc"]["v_soma_mV"] - 0.0)
        tc_n, obs_tc = step_tc(
            st["tc"],
            {"i_ext_uA_cm2": 2.2 - 0.55 * g_mod * st["s_re"] * (st["tc"]["v_soma_mV"] + 85.0) + i_fb},
            dt_ms,
            {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}, "ca_t": {"g_bar": 8.0}, "hcn": {"g_bar": 1.0}},
        )
        re_n, obs_re = step_re(
            st["re"],
            {"i_ext_uA_cm2": 0.10 - 0.85 * st["s_tc"] * (st["re"]["v_soma_mV"] - 0.0)},
            dt_ms,
            {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}, "ca_t": {"g_bar": 1.8}},
        )
        py_n, obs_py = step_py(
            st["py"],
            {
                "i_ext_uA_cm2": 0.75 - 0.65 * st["s_tc"] * (st["py"]["v_soma_mV"] - 0.0) + 1.5 * i_fb,
                "i_ext_dend_uA_cm2": 0.35 - 0.32 * st["s_tc"] * (st["py"]["v_soma_mV"] - 0.0),
            },
            dt_ms,
            {"na": {"g_bar": 90.0}, "k": {"g_bar": 35.0}},
        )
        s_tc_n = jms.step_kinetic_synapse(st["s_tc"], obs_tc["v_soma_mV"], dt_ms, 1.0, 0.25)
        s_re_n = jms.step_kinetic_synapse(st["s_re"], obs_re["v_soma_mV"], dt_ms, 1.0, beta_gaba)
        return (
            {"py": py_n, "tc": tc_n, "re": re_n, "s_tc": s_tc_n, "s_re": s_re_n},
            {"py_rate_hz": obs_py["spike_rate_hz"], "i_axial_nA": obs_py["i_axial_nA"]},
        )

    tc_node = jms.SubsystemNode(
        "tc_motif",
        _tc_step,
        dt_ms=dt_micro,
        init_state={
            "py": init_py(jnp.array(-65.0, dtype=jnp.float64), {}),
            "tc": init_tc(jnp.array(-64.0, dtype=jnp.float64), {}),
            "re": init_re(jnp.array(-68.0, dtype=jnp.float64), {}),
            "s_tc": jnp.array(0.0, dtype=jnp.float64),
            "s_re": jnp.array(0.0, dtype=jnp.float64),
        },
        output_units={"py_rate_hz": "Hz", "i_axial_nA": "nA"},
        input_units={"gaba_mod": "dimensionless", "macro_fb_hz": "Hz"},
        output_reducers={"py_rate_hz": "mean", "i_axial_nA": "mean"},
    )

    pk_node = jms.hdp_rule_to_subsystem_node(
        "pkpd",
        jtfne.hdp_rules_pkpd.PKPD_RULE_NAME,
        dt_ms=dt_macro,
        init_w=jnp.array([1.0], dtype=jnp.float64),
        exc_mask=jnp.array([True]),
        output_units={"w_mean": "dimensionless", "ce": "ug/mL"},
        input_units={"infusion_rate": "mg/s"},
    )

    jr_p = JansenRitParams(A=3.25, B=22.0, a=100.0, b=50.0, C1=135.0, C2=108.0, C3=33.75, C4=33.75, e0=2.5, v0=6.0, r=0.56, dt=0.0005, n_steps=1)

    def _jr_step(st, inp, dt_ms, p):
        ff = inp.get("micro_ff_hz", jnp.array(0.0, dtype=jnp.float64))
        args = (jr_p.A, jr_p.B, jr_p.a, jr_p.b, jr_p.C1, jr_p.C2, jr_p.C3, jr_p.C4, jr_p.e0, jr_p.v0, jr_p.r)
        dt_s = dt_ms * 1e-3
        k1 = jansen_rit_rhs(st, 65.0 + ff, *args)
        k2 = jansen_rit_rhs(st + 0.5 * dt_s * k1, 65.0 + ff, *args)
        k3 = jansen_rit_rhs(st + 0.5 * dt_s * k2, 65.0 + ff, *args)
        k4 = jansen_rit_rhs(st + dt_s * k3, 65.0 + ff, *args)
        st_n = st + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        psp = st_n[1] - st_n[2]
        fb_hz = 2.0 * jr_p.e0 / (1.0 + jnp.exp(jr_p.r * (jr_p.v0 - psp)))
        return st_n, {"psp_mV": psp, "fb_hz": fb_hz}

    jr_node = jms.SubsystemNode(
        "jr",
        _jr_step,
        dt_ms=0.5,
        init_state=jnp.zeros((6,), dtype=jnp.float64),
        output_units={"psp_mV": "mV", "fb_hz": "Hz"},
        input_units={"micro_ff_hz": "Hz"},
    )

    d_steps = int(round(10.0 / dt_macro))
    edges = [
        jms.CouplingEdge("pkpd", "tc_motif", "w_mean", "gaba_mod", lambda x, p: x, delay_steps=0, units_src="dimensionless", units_dst="dimensionless"),
        jms.CouplingEdge("tc_motif", "jr", "py_rate_hz", "micro_ff_hz", lambda x, p: x, delay_steps=d_steps, units_src="Hz", units_dst="Hz"),
        jms.CouplingEdge("jr", "tc_motif", "fb_hz", "macro_fb_hz", lambda x, p: x, delay_steps=d_steps, units_src="Hz", units_dst="Hz"),
    ]

    n_macro = int(round(total_ms / dt_macro))
    ext = {"pkpd": {"infusion_rate": jnp.full((n_macro,), infusion_mg_per_s, dtype=jnp.float64)}}
    params = {
        "pkpd": {
            "k_e0_per_s": 2.0,
            "ec50": 0.5,
            "gain_w": 1.2,
            "volumes_L": [1.0, 1.0, 1.0],
            "target_edge_mask": [True],
        }
    }
    _, hist = jms.simulate_coupled_system([pk_node, tc_node, jr_node], edges, params, ext, n_macro, dt_macro, strict_units=True)

    phi_v, _, csd_info = jms.laminar_csd_from_dipole(
        hist["tc_motif"]["i_axial_nA"], dz_bin_m=1e-4, n_bins=21, idx_soma=5, idx_dend=15, column_area_m2=1e-6
    )
    spec = jms.onesided_psd_and_bandpower(phi_v[n_macro // 2 :, 15] - phi_v[n_macro // 2 :, 5], dt_s=dt_macro * 1e-3, f_lo_hz=8.0, f_hi_hz=14.0)
    return {
        "ce_final_ug_ml": float(hist["pkpd"]["ce"][-1]),
        "mean_py_rate_hz": float(jnp.mean(hist["tc_motif"]["py_rate_hz"][n_macro // 2 :])),
        "csd_alpha_V2": float(spec["band_power"]),
        "parseval_rel_err": float(spec["parseval_rel_err"]),
        "csd_compat_err": float(csd_info["source_compatibility_error"]),
    }


if __name__ == "__main__":
    print("Baseline 3-cell motif:", run_three_cell_motif(infusion_mg_per_s=0.0))
    print("Dosed 3-cell motif:", run_three_cell_motif(infusion_mg_per_s=4.0))
