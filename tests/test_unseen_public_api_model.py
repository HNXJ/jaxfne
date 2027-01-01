"""Independent unseen public-API extensibility test (strictly ``import jaxfne as jtfne`` only).

Builds a completely novel multiscale model NOT present anywhere in JaxFNE:
1. Morris-Lecar biophysical conductance population (custom Ca/K ``ChannelSpec``s, ``exponential_midpoint``)
2. 1-compartment agonist PK/PD modulation via H-State ``pkpd_modulation`` (``hdp_rule_to_subsystem_node``)
3. 2-region Wilson-Cowan E/I neural-mass ring (``CustomPopulationSpec``) coupled bidirectionally
   with delayed physical-unit edges (``Hz <-> Hz``, ``nS``, ``strict_units=True``)
4. Conserved dipolar EEG + Parseval-consistent band power + exact ``float64`` AD vs FD.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp

import jaxfne as jtfne


def test_unseen_morris_lecar_wilson_cowan_public_api():
    """Verify full public-API extensibility on a previously unseen model."""
    jax.config.update("jax_enable_x64", True)
    jms = jtfne.multiscale

    # 1. Custom Morris-Lecar Ca (fast instantaneous) and K (delayed rectifier) channels
    ml_ca = jms.ChannelSpec(
        name="ml_ca_unseen",
        n_gates=1,
        e_rev_mV=120.0,
        init_gates=lambda v, p: (0.5 * (1.0 + jnp.tanh((v + 1.2) / 18.0)))[..., None],
        step_gates=lambda g, v, dt, p: (0.5 * (1.0 + jnp.tanh((v + 1.2) / 18.0)))[..., None],
        conductance=lambda g, v, p: p["g_ca"] * g[..., 0],
    )
    ml_k = jms.ChannelSpec(
        name="ml_k_unseen",
        n_gates=1,
        e_rev_mV=-84.0,
        init_gates=lambda v, p: (0.5 * (1.0 + jnp.tanh((v - 2.0) / 30.0)))[..., None],
        step_gates=lambda g, v, dt, p: (
            (0.5 * (1.0 + jnp.tanh((v - 2.0) / 30.0)))[..., None]
            + (g - (0.5 * (1.0 + jnp.tanh((v - 2.0) / 30.0)))[..., None])
            * jnp.exp(-dt * 0.04 * jnp.cosh((v - 2.0) / 60.0))[..., None]
        ),
        conductance=lambda g, v, p: p["g_k"] * g[..., 0],
    )

    init_ml, step_ml = jms.build_conductance_cell_step(
        (ml_ca, ml_k),
        c_m_uF_cm2=2.0,
        g_leak_mS_cm2=0.2,
        e_leak_mV=-60.0,
        g_axial_mS_cm2=0.5,
        spike_thresh_mV=-10.0,
        spike_mode="smooth",
        surrogate_beta=2.0,
        integrator="exponential_midpoint",
    )

    def _ml_pop_step(st, inp, dt_ms, p):
        g_mod = inp.get("g_mod", jnp.array(1.0, dtype=jnp.float64))
        fb_hz = inp.get("wc_fb_hz", jnp.array(0.0, dtype=jnp.float64))
        i_fb = -0.02 * g_mod * fb_hz * (st["v_soma_mV"] + 75.0)
        st_n, obs = step_ml(
            st,
            {"i_ext_uA_cm2": p["i_drive"] + i_fb, "i_ext_dend_uA_cm2": 2.0},
            dt_ms,
            {"ml_ca_unseen": {"g_ca": 4.4}, "ml_k_unseen": {"g_k": 8.0}},
        )
        return st_n, {
            "rate_hz": jnp.mean(obs["spike_rate_hz"]),
            "i_axial_nA": jnp.sum(obs["i_axial_nA"]),
        }

    ml_node = jms.SubsystemNode(
        "ml_pop",
        _ml_pop_step,
        dt_ms=0.2,
        init_state=init_ml(jnp.full((6,), -55.0, dtype=jnp.float64), {}),
        output_units={"rate_hz": "Hz", "i_axial_nA": "nA"},
        input_units={"g_mod": "dimensionless", "wc_fb_hz": "Hz"},
        output_reducers={"rate_hz": "mean", "i_axial_nA": "last"},
    )

    # 2. H-State pkpd_modulation lifted into the multirate graph
    pk_node = jms.hdp_rule_to_subsystem_node(
        "pkpd",
        jtfne.hdp_rules_pkpd.PKPD_RULE_NAME,
        dt_ms=1.0,
        init_w=jnp.array([1.0], dtype=jnp.float64),
        exc_mask=jnp.array([True]),
        output_units={"w_mean": "dimensionless", "ce": "ug/mL"},
        input_units={"infusion_rate": "mg/s"},
    )

    # 3. Custom 2-region Wilson-Cowan macro population
    def _wc_step(st, inp, dt_ms, p):
        e_rate = st[:, 0]
        i_rate = st[:, 1]
        ff = inp.get("ml_ff_hz", jnp.array(0.0, dtype=jnp.float64))
        ext_e = jnp.array([1.2 + 0.05 * ff, 1.0], dtype=jnp.float64) + 0.3 * jnp.roll(e_rate, 1)
        de = (-e_rate + jax.nn.sigmoid(1.6 * e_rate - 1.5 * i_rate + ext_e)) / 0.015
        di = (-i_rate + jax.nn.sigmoid(1.5 * e_rate - 0.5 * i_rate)) / 0.025
        dt_s = dt_ms * 1e-3
        st_n = jnp.stack([e_rate + dt_s * de, i_rate + dt_s * di], axis=-1)
        return st_n, {"e0_hz": 40.0 * st_n[0, 0]}

    wc_spec = jms.CustomPopulationSpec(
        name="wc_2region_unseen",
        init_fn=lambda p: jnp.full((2, 2), 0.1, dtype=jnp.float64),
        step_fn=_wc_step,
        output_units={"e0_hz": "Hz"},
        input_units={"ml_ff_hz": "Hz"},
    )
    wc_node = jms.SubsystemNode(
        "wc",
        wc_spec.step_fn,
        dt_ms=0.5,
        init_state=wc_spec.init_fn({}),
        output_units=wc_spec.output_units,
        input_units=wc_spec.input_units,
    )

    edges = [
        jms.CouplingEdge("pkpd", "ml_pop", "w_mean", "g_mod", lambda x, p: x, delay_steps=0, units_src="dimensionless", units_dst="dimensionless"),
        jms.CouplingEdge("ml_pop", "wc", "rate_hz", "ml_ff_hz", lambda x, p: x, delay_steps=2, units_src="Hz", units_dst="Hz"),
        jms.CouplingEdge("wc", "ml_pop", "e0_hz", "wc_fb_hz", lambda x, p: p["w_fb"] * x, delay_steps=2, units_src="Hz", units_dst="Hz"),
    ]

    def _run(inf_rate: float, ec50: jax.Array, w_fb: jax.Array):
        ext = {"pkpd": {"infusion_rate": jnp.full((60,), inf_rate, dtype=jnp.float64)}}
        params = {
            "pkpd": {
                "k_e0_per_s": 10.0,
                "ec50": ec50,
                "gain_w": 2.5,
                "volumes_L": [1.0, 1.0, 1.0],
                "target_edge_mask": [True],
            },
            "ml_pop": {"i_drive": jnp.linspace(45.0, 65.0, 6, dtype=jnp.float64)},
            "edges": {"wc->ml_pop:e0_hz->wc_fb_hz": {"w_fb": w_fb}},
        }
        _, hist = jms.simulate_coupled_system([pk_node, ml_node, wc_node], edges, params, ext, 60, 1.0, strict_units=True)
        dip = jms.conserved_dipole_sources(hist["ml_pop"]["i_axial_nA"], 0.0005, 0.0015)
        spec = jms.onesided_psd_and_bandpower(dip["dipole_Am"], dt_s=1e-3, f_lo_hz=1.0, f_hi_hz=50.0)
        return jnp.sum(hist["wc"]["e0_hz"] ** 2), spec["parseval_rel_err"], jnp.max(jnp.abs(dip["net_current_nA"]))

    out0, p_err0, kcl0 = _run(0.0, jnp.array(0.2, dtype=jnp.float64), jnp.array(1.0, dtype=jnp.float64))
    out_drug, p_err1, kcl1 = _run(50.0, jnp.array(0.2, dtype=jnp.float64), jnp.array(1.0, dtype=jnp.float64))
    assert abs(float(out_drug) - float(out0)) > 1e-2
    assert float(p_err0) < 1e-12 and float(p_err1) < 1e-12
    assert float(kcl0) == 0.0 and float(kcl1) == 0.0

    # Exact float64 AD vs central FD wrt ec50
    ec0 = jnp.array(0.2, dtype=jnp.float64)
    g_ad = float(jax.grad(lambda e: _run(50.0, e, jnp.array(1.0, dtype=jnp.float64))[0])(ec0))
    eps = 1e-6
    g_fd = float((_run(50.0, ec0 + eps, jnp.array(1.0, dtype=jnp.float64))[0] - _run(50.0, ec0 - eps, jnp.array(1.0, dtype=jnp.float64))[0]) / (2.0 * eps))
    assert abs(g_ad - g_fd) / max(1e-12, abs(g_fd)) < 1e-5
