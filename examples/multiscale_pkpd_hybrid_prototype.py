"""ILLUSTRATIVE PROTOTYPE — NOT A QUALIFIED BIOLOGICAL REPLICATION.

Demonstrates composing the four general-purpose ``jaxfne.multiscale`` foundations:
1. Custom pure-JAX ion channels (``ChannelSpec``, including a custom low-threshold
   T-type-like channel) + 2-compartment biophysical column (``dt = 0.1 ms``),
2. Modular 2-compartment PK + effect-site + Hill PD node (``dt = 2.0 ms``),
3. Bidirectional delayed coupling (``5 ms`` delay) to a 3-region Jansen-Rit
   neural-mass network (``dt = 0.5 ms``),
4. Conserved laminar CSD (1D Poisson) + spherical-head multiscale EEG + ``jax.grad``
   sensitivity wrt PD ``ec50`` and feedback coupling weight.

All pharmacological and circuit choices here are illustrative only and await
reference propofol equations and tutorial specifications.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.emitters_jansen_rit import JansenRitParams, jansen_rit_rhs
import jaxfne.multiscale as jms


def _jr_rk4_step(state: jax.Array, p_in: jax.Array, dt_s: float, jr: JansenRitParams) -> jax.Array:
    """Advance one Jansen-Rit column by ``dt_s`` seconds using RK4."""
    args = (jr.A, jr.B, jr.a, jr.b, jr.C1, jr.C2, jr.C3, jr.C4, jr.e0, jr.v0, jr.r)
    k1 = jansen_rit_rhs(state, p_in, *args)
    k2 = jansen_rit_rhs(state + 0.5 * dt_s * k1, p_in, *args)
    k3 = jansen_rit_rhs(state + 0.5 * dt_s * k2, p_in, *args)
    k4 = jansen_rit_rhs(state + dt_s * k3, p_in, *args)
    return state + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def build_illustrative_channels() -> tuple[jms.ChannelSpec, ...]:
    """Define illustrative Na, K, custom low-threshold Ca-T, and PD-modulated GABAa channels."""
    na = jms.ChannelSpec(
        name="na",
        n_gates=1,
        e_rev_mV=50.0,
        init_gates=lambda v, p: jnp.full(v.shape + (1,), 0.05, dtype=v.dtype),
        step_gates=lambda g, v, dt, p: g + dt * (jax.nn.sigmoid((v + 35.0) / 5.0)[..., None] - g) / 0.5,
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2),
    )
    k = jms.ChannelSpec(
        name="k",
        n_gates=1,
        e_rev_mV=-77.0,
        init_gates=lambda v, p: jnp.full(v.shape + (1,), 0.3, dtype=v.dtype),
        step_gates=lambda g, v, dt, p: g + dt * (jax.nn.sigmoid((v + 40.0) / 8.0)[..., None] - g) / 2.5,
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2),
    )
    # Custom user-defined low-threshold calcium-like channel (m_T activation, h_T inactivation)
    ca_t = jms.ChannelSpec(
        name="ca_t",
        n_gates=2,
        e_rev_mV=120.0,
        init_gates=lambda v, p: jnp.stack([jnp.full_like(v, 0.05), jnp.full_like(v, 0.4)], axis=-1),
        step_gates=lambda g, v, dt, p: jnp.stack(
            [
                g[..., 0] + dt * (jax.nn.sigmoid((v + 55.0) / 6.0) - g[..., 0]) / 3.0,
                g[..., 1] + dt * (jax.nn.sigmoid(-(v + 68.0) / 5.0) - g[..., 1]) / 35.0,
            ],
            axis=-1,
        ),
        conductance=lambda g, v, p: p["g_bar"] * (g[..., 0] ** 2) * g[..., 1],
    )
    return na, k, ca_t


def run_prototype(save_preview_path: str | None = None) -> dict[str, float]:
    jax.config.update("jax_enable_x64", True)

    # 1. PK/PD node (dt = 2.0 ms) — illustrative 2-compartment PK + Hill GABA modulation
    pk_params = jms.CompartmentPKParams(
        rate_matrix_per_s=jnp.array([[-0.35, 0.12], [0.18, -0.12]], dtype=jnp.float64),
        input_scale=1.0,
        k_e0_per_s=0.8,
        volumes_L=jnp.array([1.0, 2.5], dtype=jnp.float64),
    )
    pkpd_node = jms.make_pkpd_node(
        "pkpd",
        pk_params,
        {"gaba_mod": {"base": 1.0, "ec50_key": "ec50", "gain_key": "gain", "hill_n": 1.5, "unit": "dimensionless"}},
        dt_ms=2.0,
    )

    # 2. Custom 2-compartment biophysical node (dt = 0.1 ms)
    init_cell, step_cell = jms.build_conductance_cell_step(
        build_illustrative_channels(),
        g_axial_mS_cm2=0.6,
        spike_thresh_mV=-20.0,
        spike_mode="smooth",
        surrogate_beta=2.0,
    )

    def biophys_step(st, inp, dt_ms, p):
        g_mod = inp.get("gaba_mod", jnp.array(1.0, dtype=jnp.float64))
        fb_drive = inp.get("macro_fb", jnp.array(0.0, dtype=jnp.float64))
        # Modulated inhibitory conductance hyperpolarizes soma in proportion to g_mod
        i_inh = -0.35 * g_mod * (st["v_soma_mV"] + 75.0)
        cell_inp = {
            "i_ext_uA_cm2": inp.get("i_stim", jnp.array(0.0, dtype=jnp.float64)) + i_inh + fb_drive,
            "i_ext_dend_uA_cm2": jnp.array(0.5, dtype=jnp.float64),
        }
        st_n, obs = step_cell(st, cell_inp, dt_ms, p)
        return st_n, obs

    biophys_node = jms.SubsystemNode(
        name="biophys",
        step_fn=biophys_step,
        dt_ms=0.1,
        init_state=init_cell(jnp.array(-65.0, dtype=jnp.float64), {}),
        output_units={"spike": "fraction", "i_axial_nA": "nA", "v_soma_mV": "mV"},
        input_units={"gaba_mod": "dimensionless", "macro_fb": "uA_cm2", "i_stim": "uA_cm2"},
    )

    # 3. 3-region Jansen-Rit neural-mass node (dt = 0.5 ms) via CustomPopulationSpec
    jr_p = JansenRitParams(
        A=3.25, B=22.0, a=100.0, b=50.0,
        C1=135.0, C2=108.0, C3=33.75, C4=33.75,
        e0=2.5, v0=6.0, r=0.56, dt=0.0005, n_steps=1,
    )
    def _jr_step(st, inp, dt_ms, p):
        drive = (
            jnp.array([140.0, 125.0, 120.0], dtype=jnp.float64)
            + jnp.array([inp.get("micro_ff", 0.0), 0.0, 0.0], dtype=jnp.float64)
            + 12.0 * (jnp.roll(st[:, 1] - st[:, 2], 1) - (st[:, 1] - st[:, 2]))
        )
        st_n = jax.vmap(lambda s_r, d_r: _jr_rk4_step(s_r, d_r, dt_ms * 1e-3, jr_p))(st, drive)
        return st_n, {"psp_mV": st_n[:, 1] - st_n[:, 2], "region0_psp_mV": st_n[0, 1] - st_n[0, 2]}

    jr_spec = jms.CustomPopulationSpec(
        name="jr_3region",
        init_fn=lambda p: jnp.zeros((3, 6), dtype=jnp.float64),
        step_fn=_jr_step,
        output_units={"psp_mV": "mV", "region0_psp_mV": "mV"},
        input_units={"micro_ff": "Hz"},
    )
    jr_node = jms.SubsystemNode(
        name=jr_spec.name,
        step_fn=jr_spec.step_fn,
        dt_ms=0.5,
        init_state=jr_spec.init_fn({}),
        output_units=jr_spec.output_units,
        input_units=jr_spec.input_units,
    )

    # Explicit conversion edges (unit conversions cross units: fraction->Hz, mV->uA_cm2)
    edges_typed = [
        jms.CouplingEdge("pkpd", "biophys", "gaba_mod", "gaba_mod", lambda x, p: x, 0, "dimensionless", "dimensionless"),
        jms.CouplingEdge("biophys", "jr_3region", "spike", "micro_ff", lambda x, p: 80.0 * x, 2, "fraction", "Hz"),
        jms.CouplingEdge("jr_3region", "biophys", "region0_psp_mV", "macro_fb", lambda x, p: p["w_fb"] * 0.05 * x, 2, "mV", "uA_cm2"),
    ]

    n_macro = 250  # 500 ms total at dt_macro = 2.0 ms
    ext = {
        "pkpd": {"infusion": jnp.where(jnp.arange(n_macro) >= 25, 2.0, 0.0).astype(jnp.float64)},
        "biophys": {"i_stim": jnp.full((n_macro,), 2.2, dtype=jnp.float64)},
    }

    pos = jnp.array([[0.0, 0.0, 0.072], [0.025, 0.0, 0.070], [-0.025, 0.0, 0.070], [0.0, 0.025, 0.070]], dtype=jnp.float64)
    ori = jnp.tile(jnp.array([[0.0, 0.0, 1.0]], dtype=jnp.float64), (4, 1))
    sens = jnp.array(
        [[0.0, 0.0, 0.09], [0.04, 0.0, 0.0806], [-0.04, 0.0, 0.0806], [0.0, 0.04, 0.0806]], dtype=jnp.float64
    )

    def _forward(ec50: jax.Array, w_fb: jax.Array):
        params = {
            "pkpd": {"ec50": ec50, "gain": 2.5},
            "biophys": {"na": {"g_bar": 22.0}, "k": {"g_bar": 8.0}, "ca_t": {"g_bar": 1.2}},
            "edges": {"jr_3region->biophys:region0_psp_mV->macro_fb": {"w_fb": w_fb}},
        }
        # Note: explicit unit conversions cross units (fraction->Hz, mV->uA_cm2), so strict_units=False here
        _, hist = jms.simulate_coupled_system(
            [pkpd_node, biophys_node, jr_node], edges_typed, params, ext, n_macro, 2.0, strict_units=False
        )
        i_ax = hist["biophys"]["i_axial_nA"]
        phys_dip = jms.conserved_dipole_sources(i_ax, z_soma_m=0.0005, z_dend_m=0.0015)
        _, _, csd_info = jms.laminar_csd_from_dipole(i_ax, dz_bin_m=0.0001, n_bins=21, idx_soma=5, idx_dend=15)
        psp_all = hist["jr_3region"]["psp_mV"]  # (T, 3)
        dips = [phys_dip["dipole_Am"]] + [
            jms.population_dipole_from_psp(psp_all[:, r], 2e-11, ori[r + 1])["dipole_Am"] for r in range(3)
        ]
        classes = ["physical_dipolar", "neural_mass_dipole_proxy", "neural_mass_dipole_proxy", "neural_mass_dipole_proxy"]
        eeg_V, prov = jms.combine_multiscale_eeg(dips, pos, ori, sens, classes)
        eeg_power = jnp.mean(eeg_V ** 2)
        return eeg_power, (hist, eeg_V, prov, csd_info)

    ec50_0 = jnp.array(0.45, dtype=jnp.float64)
    w_fb_0 = jnp.array(1.0, dtype=jnp.float64)
    (eeg_pow, (hist, eeg_V, prov, _)), (g_ec50, g_wfb) = jax.value_and_grad(
        _forward, argnums=(0, 1), has_aux=True
    )(ec50_0, w_fb_0)
    _, _, csd_info = jms.laminar_csd_from_dipole(
        np.asarray(hist["biophys"]["i_axial_nA"]), dz_bin_m=0.0001, n_bins=21, idx_soma=5, idx_dend=15
    )

    if save_preview_path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t_ms = np.arange(n_macro) * 2.0
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5))
        fig.suptitle("ILLUSTRATIVE PROTOTYPE (Not a Qualified Replication): PK/PD -> Biophysical <-> Neural Mass -> EEG", fontsize=10.5, fontweight="bold")
        axes[0, 0].plot(t_ms, np.asarray(hist["pkpd"]["c_effect"]), label="c_effect")
        axes[0, 0].plot(t_ms, np.asarray(hist["pkpd"]["gaba_mod"]), label="gaba_mod")
        axes[0, 0].set_title("A. PK/PD (dt=2.0 ms)"); axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.25)
        axes[0, 1].plot(t_ms, np.asarray(hist["biophys"]["v_soma_mV"]), label="V_soma (mV)")
        axes[0, 1].set_title("B. Custom 2-Comp + Ca_T (dt=0.1 ms)"); axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.25)
        axes[1, 0].plot(t_ms, np.asarray(hist["jr_3region"]["psp_mV"]))
        axes[1, 0].set_title("C. 3-Region Neural Mass PSPs (dt=0.5 ms)"); axes[1, 0].grid(alpha=0.25)
        axes[1, 1].plot(t_ms, np.asarray(eeg_V[:, 0]) * 1e6)
        axes[1, 1].set_title("D. Multiscale Scalp EEG Sensor 0 (uV)"); axes[1, 1].grid(alpha=0.25)
        for ax in axes.flat:
            ax.set_xlabel("Time (ms)")
        fig.tight_layout()
        fig.savefig(save_preview_path, dpi=140)
        plt.close(fig)

    summary = {
        "eeg_power_V2": float(eeg_pow),
        "grad_eeg_power_wrt_ec50": float(g_ec50),
        "grad_eeg_power_wrt_w_fb": float(g_wfb),
        "csd_source_compatible": bool(csd_info["source_compatible"]),
        "csd_compat_error": float(csd_info["source_compatibility_error"]),
        "c_effect_final": float(hist["pkpd"]["c_effect"][-1]),
    }
    print("ILLUSTRATIVE PROTOTYPE SUMMARY:", summary)
    return summary


if __name__ == "__main__":
    preview = os.environ.get("JAXFNE_PROTOTYPE_PREVIEW")
    run_prototype(save_preview_path=preview)
