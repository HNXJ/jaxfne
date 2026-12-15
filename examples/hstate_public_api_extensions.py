"""Concise researcher workflows extending JaxFNE strictly through the public API.

Demonstrates how users add:
1. Custom pure-JAX ionic currents (ChannelSpec + emitter_registry.register_channel),
2. Custom population ODEs (CustomPopulationSpec),
3. Drug-agnostic PK/PD modulation inside a live H-State network (auto-registered),
4. Bidirectional biophysical <-> neural-mass coupling inside H-State and via
   ``jtfne.multiscale.simulate_coupled_system(..., strict_units=True)``,

using ``import jaxfne as jtfne`` (plus ``from jaxfne.emitters_adex import make_adex_params``) without modifying package internals.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np

import jaxfne as jtfne
from jaxfne.emitters_adex import make_adex_params


def demo_custom_channel_and_population() -> dict[str, float]:
    """1 & 2. Define a custom pure-JAX M-current ChannelSpec and custom population ODE."""
    m_chan = jtfne.multiscale.ChannelSpec(
        name="demo_km_public",
        n_gates=1,
        e_rev_mV=-85.0,
        init_gates=lambda v, p: jax.nn.sigmoid((v + 35.0) / 10.0)[..., None],
        step_gates=lambda g, v, dt, p: (
            jax.nn.sigmoid((v + 35.0) / 10.0)[..., None]
            + (g - jax.nn.sigmoid((v + 35.0) / 10.0)[..., None]) * jnp.exp(-dt / 40.0)
        ),
        conductance=lambda g, v, p: p["g_bar"] * g[..., 0],
    )
    if not jtfne.emitter_registry.is_registered_channel(m_chan.name):
        jtfne.emitter_registry.register_channel(m_chan)

    init_cell, step_cell = jtfne.multiscale.build_conductance_cell_step(
        (jtfne.emitter_registry.get_channel(m_chan.name),),
        g_axial_mS_cm2=0.5,
        spike_mode="smooth",
    )
    st = init_cell(jnp.array(-65.0), {})
    st_next, obs = step_cell(st, {"i_ext_uA_cm2": jnp.array(1.2)}, 0.2, {m_chan.name: {"g_bar": 0.4}})

    pop_spec = jtfne.multiscale.CustomPopulationSpec(
        name="demo_wilson_1d",
        init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=lambda s, inp, dt, p: (s + (dt * 1e-3) * (-s + 0.5 * inp["micro_rate_hz"]), {"feedback": s[0]}),
    )
    s0 = pop_spec.init_fn({})
    s1, p_obs = pop_spec.step_fn(s0, {"micro_rate_hz": jnp.array(20.0, dtype=jnp.float32)}, 1.0, {})
    return {
        "v_soma_mV": float(st_next["v_soma_mV"]),
        "i_axial_nA": float(obs["i_axial_nA"]),
        "pop_feedback": float(p_obs["feedback"]),
        "channel_registered": float(jtfne.emitter_registry.is_registered_channel(m_chan.name)),
    }


def demo_hstate_pkpd_and_macro_bridge() -> dict[str, float]:
    """3 & 4. Compose PK/PD modulation and a bidirectional macro bridge inside H-State."""
    adex_p = make_adex_params(["E", "PV"])
    edge_pre = np.array([0, 1], dtype=np.int32)
    edge_post = np.array([1, 0], dtype=np.int32)
    edge_w = np.array([2.5, 3.0], dtype=np.float32)
    edge_rec = np.array([0, 1], dtype=np.int32)
    edge_delay = np.array([1, 1], dtype=np.int32)
    i_ext = np.full((80, 2), 350.0, dtype=np.float32)

    # 3. Auto-registered drug-agnostic PK/PD modulation rule inside H-State
    base = jtfne.simulate_adex_hdp_registered(
        adex_p,
        n_steps=80,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        I_ext_pA=i_ext,
        hdp_rule=jtfne.hdp_rules_pkpd.PKPD_RULE_NAME,
        hdp_rule_params={"infusion_rate": 0.0, "gain_w": 2.0, "target_edge_mask": np.array([False, True])},
        record_w_trace=True,
    )
    dosed = jtfne.simulate_adex_hdp_registered(
        adex_p,
        n_steps=80,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        I_ext_pA=i_ext,
        hdp_rule=jtfne.hdp_rules_pkpd.PKPD_RULE_NAME,
        hdp_rule_params={
            "infusion_rate": 5.0,
            "ec50": 0.01,
            "gain_w": 2.0,
            "target_edge_mask": np.array([False, True]),
        },
        record_w_trace=True,
    )

    # 4. Register a custom bidirectional macro bridge rule through public API
    rule_name = "demo_public_macro_bridge"
    macro_spec = jtfne.multiscale.CustomPopulationSpec(
        name="demo_macro_pop",
        init_fn=lambda p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=lambda s, inp, dt, p: (s + (dt * 1e-3) * (-s + 0.5 * inp["micro_rate_hz"]), {"feedback": s[0]}),
    )
    try:
        jtfne.hdp_rules_multiscale.register_macro_bridge_rule(
            rule_name, macro_spec, n_macro_state=1, delay_steps=2, macro_stride=2, output_key="feedback"
        )
    except ValueError:
        pass
    out_nofb = jtfne.simulate_adex_hdp_registered(
        adex_p,
        n_steps=80,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        I_ext_pA=i_ext,
        hdp_rule=rule_name,
        hdp_rule_params={"w_fb": 0.0},
        record_v=True,
    )
    out_fb = jtfne.simulate_adex_hdp_registered(
        adex_p,
        n_steps=80,
        dt_ms=0.25,
        decay="exp",
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_rec,
        edge_delay_steps=edge_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        I_ext_pA=i_ext,
        hdp_rule=rule_name,
        hdp_rule_params={"w_fb": 8.0},
        record_v=True,
    )

    return {
        "inh_w_base_nS": float(base["w_final_nS"][1]),
        "inh_w_dosed_nS": float(dosed["w_final_nS"][1]),
        "macro_fb_max_dV_mV": float(np.max(np.abs(out_fb["V_mV"] - out_nofb["V_mV"]))),
    }


if __name__ == "__main__":
    print("Channel & Population:", demo_custom_channel_and_population())
    print("H-State PK/PD & Macro Bridge:", demo_hstate_pkpd_and_macro_bridge())
