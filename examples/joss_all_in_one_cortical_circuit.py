"""All-in-one JaxFNE showcase for JOSS Paper 1.

Demonstrates the full vertical span from a single cortical circuit:
  1. JDNA bi-directional structural codec (develop <-> compress_to_jdna).
  2. One shared core with toggleable H-state rules:
     - baseline
     - + pkpd_modulation (ligand PK/PD receptor occupancy)
     - + ion_nernst_k_accumulation (dynamic [K+]_o Nernst shift)
     - + register_macro_bridge_rule (multirate cortical-oscillator feedback)
  3. Simultaneous multiscale observables:
     - patch/voltage-clamp (ideal R_s=0 vs R_s=15 MOhm on HH-like Na/K channels)
     - cleft neurotransmitter [T](t) & receptor occupancy
     - laminar spike raster & intracellular V_m
     - Kirchhoff-conserved dipolar CSD (1D Poisson)
     - Hagen line-source LFP on 0 deg DBC linear probe vs 30 deg tilted
       Neuropixels probe (with vs without RC contact impedance filter)
     - spherical-head EEG leadfield
  4. JAX grad / jacfwd Fisher sensitivity and parameter recovery from
     simulated extracellular probe LFP.

Run standalone (CPU-only, single-thread):
  JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python examples/joss_all_in_one_cortical_circuit.py --save-figures paper
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jaxfne as jtfne  # noqa: E402
from jaxfne.fields import (  # noqa: E402
    apply_probe_impedance,
    eeg_sphere_leadfield,
    kernel_lfp,
    make_dbc_probe,
    make_neuropixels_probe,
    probe_synapse_kernel,
    profile_cell,
    synapse_weights_in_depth_range,
)
from jaxfne.jdna import (  # noqa: E402
    compress_to_jdna,
    develop,
    jdna_compression_report,
    load_canonical_pseudogenome,
)
from jaxfne.multiscale import (  # noqa: E402
    ChannelSpec,
    CustomPopulationSpec,
    IonPoolSpec,
    conserved_dipole_sources,
    hill_occupancy,
    laminar_csd_from_dipole,
    register_ion_nernst_hdp_rule,
    simulate_voltage_clamp,
    step_ion_concentration,
    step_neurotransmitter_pool,
)


def _make_hh_channels() -> list[ChannelSpec]:
    """Minimal Hodgkin-Huxley Na and K ChannelSpecs (pure JAX)."""
    def _alpha_m(v):
        x = v + 40.0
        return jnp.where(jnp.abs(x) < 1e-4, 1.0, 0.1 * x / (1.0 - jnp.exp(-x / 10.0)))

    def _beta_m(v):
        return 4.0 * jnp.exp(-(v + 65.0) / 18.0)

    def _alpha_h(v):
        return 0.07 * jnp.exp(-(v + 65.0) / 20.0)

    def _beta_h(v):
        return 1.0 / (1.0 + jnp.exp(-(v + 35.0) / 10.0))

    def _alpha_n(v):
        x = v + 55.0
        return jnp.where(jnp.abs(x) < 1e-4, 0.1, 0.01 * x / (1.0 - jnp.exp(-x / 10.0)))

    def _beta_n(v):
        return 0.125 * jnp.exp(-(v + 65.0) / 80.0)

    def na_init(v, _p):
        m = _alpha_m(v) / (_alpha_m(v) + _beta_m(v))
        h = _alpha_h(v) / (_alpha_h(v) + _beta_h(v))
        return jnp.stack([m, h], axis=-1)

    def na_step(g, v, dt, _p):
        am, bm = _alpha_m(v), _beta_m(v)
        ah, bh = _alpha_h(v), _beta_h(v)
        m_inf, h_inf = am / (am + bm), ah / (ah + bh)
        m = m_inf + (g[..., 0] - m_inf) * jnp.exp(-(am + bm) * dt)
        h = h_inf + (g[..., 1] - h_inf) * jnp.exp(-(ah + bh) * dt)
        return jnp.stack([m, h], axis=-1)

    def na_cond(g, _v, p):
        return p.get("g_na", 120.0) * (g[..., 0] ** 3) * g[..., 1]

    def k_init(v, _p):
        n = _alpha_n(v) / (_alpha_n(v) + _beta_n(v))
        return n[..., None]

    def k_step(g, v, dt, _p):
        an, bn = _alpha_n(v), _beta_n(v)
        n_inf = an / (an + bn)
        n = n_inf + (g[..., 0] - n_inf) * jnp.exp(-(an + bn) * dt)
        return n[..., None]

    def k_cond(g, _v, p):
        return p.get("g_k", 36.0) * (g[..., 0] ** 4)

    return [
        ChannelSpec("Na", 2, 50.0, na_init, na_step, na_cond),
        ChannelSpec("K", 1, -77.0, k_init, k_step, k_cond),
    ]


def run_showcase() -> dict:
    """Execute the full vertical cortical showcase and return numerical summaries + traces."""
    t0 = time.perf_counter()

    # 1. JDNA bi-directional structural codec (develop -> compress -> develop)
    base_genome = load_canonical_pseudogenome("canonical-v1-column-1000n")
    tensor = develop(base_genome, seed=0)
    compressed = compress_to_jdna(tensor, name="canonical_v1_roundtrip")
    jdna_rep = jdna_compression_report(tensor, compressed, dev_seed=0)

    # 2. Shared cortical circuit simulated under baseline vs toggleable H-state rules
    #    (compact 80 E + 20 I cortical column for fast CPU reproducibility)
    n_e, n_i = 80, 20
    n_total = n_e + n_i
    cfg = (
        jtfne.configuration()
        .network(name="joss_column", kind="balanced_ei_population", n=n_total, cell_types={"E": 0.8, "I": 0.2})
        .connections(name="rec_ee", source={"cell_type": "E"}, target={"cell_type": "E"}, probability=0.15, weight=0.6)
        .connections(name="rec_ei", source={"cell_type": "E"}, target={"cell_type": "I"}, probability=0.20, weight=0.8)
        .connections(name="rec_ie", source={"cell_type": "I"}, target={"cell_type": "E"}, probability=0.25, weight=-1.2)
        .connectivity(edge_seed=7)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="declared_proxy", gauge="mean_zero")
        .probe(name="spike_vm", modes=["spikes", "voltage"])
    )
    model = jtfne.construct(cfg)
    dur_ms, dt_ms = 250.0, 0.5
    sched = jtfne.stimulus_schedule(
        [
            {"onset_ms": 20.0, "duration_ms": 180.0, "amplitude": 8.0, "label": "l4_drive",
             "is_drive_event": True, "target_indices": list(range(n_e))},
        ],
        n_total,
    )
    sim_base = jtfne.simulation(
        duration_ms=dur_ms, dt_ms=dt_ms, seed=7, record_sources=False, record_fields=False,
        runtime=jtfne.runtime(recurrent_backend="edge_list", seed=7),
    )
    sig_base = model.simulate(sim_base, paradigm=sched)
    spikes_base = np.asarray(sig_base.spikes, dtype=np.float32)
    vm_base = np.asarray(sig_base.V_m, dtype=np.float32)
    rate_e_base = float(spikes_base[:, :n_e].sum() / (n_e * (dur_ms * 1e-3)))

    # Register dynamic [K+]_o Nernst rule + live toggleable H-state rules on ONE shared AdEx2Comp core
    import jaxfne.hdp_rules_pkpd as _pkpd_rule  # noqa: F401  (registers pkpd_modulation)
    from jaxfne.emitters_adex2comp import (
        make_adex2comp_explicit_params,
        simulate_adex2comp,
        simulate_adex2comp_hdp_registered,
    )
    from jaxfne.hdp_rule import is_registered_hdp_rule
    from jaxfne.hdp_rules_multiscale import register_macro_bridge_rule

    register_ion_nernst_hdp_rule()
    _macro_spec = CustomPopulationSpec(
        name="joss_thalamocortical_proxy",
        init_fn=lambda _p: jnp.zeros((1,), dtype=jnp.float32),
        step_fn=lambda st, inp, dt, _p: (
            st + (dt * 1e-3) * (-st + 0.5 * inp["micro_rate_hz"]),
            {"feedback": (st + (dt * 1e-3) * (-st + 0.5 * inp["micro_rate_hz"]))[0]},
        ),
    )
    macro_rule_name = "joss_macro_bridge"
    if not is_registered_hdp_rule(macro_rule_name):
        register_macro_bridge_rule(
            macro_rule_name, _macro_spec, n_macro_state=1, delay_steps=2, macro_stride=2, output_key="feedback"
        )

    p2 = make_adex2comp_explicit_params(
        ["E", "PV"],
        Cs_pF=np.array([150.0, 120.0]),
        Cd_pF=np.array([100.0, 80.0]),
        gLs_nS=np.array([10.0, 8.0]),
        gLd_nS=np.array([5.0, 4.0]),
        gc_nS=np.array([20.0, 15.0]),
        ELs_mV=np.array([-65.0, -65.0]),
        ELd_mV=np.array([-65.0, -65.0]),
    )
    h_steps, h_dt = 120, 0.25
    h_i_ext = jnp.full((h_steps, 2), 250.0, dtype=jnp.float32)
    h_pre = np.array([0, 1], dtype=np.int32)
    h_post = np.array([1, 0], dtype=np.int32)
    h_w = np.array([2.0, 3.0], dtype=np.float32)
    h_rec = np.array([0, 1], dtype=np.int32)
    h_delay = np.array([1, 1], dtype=np.int32)

    def _run_h(rule_name: str, rule_params: dict, *, record_w: bool = False) -> dict:
        return simulate_adex2comp_hdp_registered(
            p2,
            n_steps=h_steps,
            dt_ms=h_dt,
            decay="exp",
            edge_pre=h_pre,
            edge_post=h_post,
            edge_weight_nS=h_w,
            edge_receptor=h_rec,
            edge_delay_steps=h_delay,
            receptor_reversal_mV=(0.0, -80.0),
            receptor_tau_ms=(2.0, 10.0),
            receptor_comp=(0, 0),
            I_ext_s_pA=h_i_ext,
            hdp_rule=rule_name,
            hdp_rule_params=rule_params,
            record_v=True,
            record_w_trace=record_w,
        )

    out_base = simulate_adex2comp(
        p2,
        n_steps=h_steps,
        dt_ms=h_dt,
        decay="exp",
        edge_pre=h_pre,
        edge_post=h_post,
        edge_weight_nS=h_w,
        edge_receptor=h_rec,
        edge_delay_steps=h_delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        receptor_comp=(0, 0),
        I_ext_s_pA=h_i_ext,
        record_v=True,
    )
    out_pkpd_off = _run_h(
        "pkpd_modulation",
        {"infusion_rate": 0.0, "gain_w": 2.0, "target_edge_mask": np.array([False, True])},
        record_w=True,
    )
    out_pkpd_on = _run_h(
        "pkpd_modulation",
        {"infusion_rate": 5.0, "ec50": 0.01, "gain_w": 2.0, "target_edge_mask": np.array([False, True])},
        record_w=True,
    )
    out_ion_off = _run_h("ion_nernst_k_accumulation", {"gain_bias_per_mV": 0.0, "delta_k_mM": 0.15})
    out_ion_on = _run_h("ion_nernst_k_accumulation", {"gain_bias_per_mV": 0.5, "delta_k_mM": 0.15})
    out_macro_off = _run_h(macro_rule_name, {"w_fb": 0.0})
    out_macro_on = _run_h(macro_rule_name, {"w_fb": 5.0})

    v_ref = np.asarray(out_base["V_s_mV"], dtype=np.float64)
    hstate_toggles = {
        "pkpd_w_off_nS": round(float(out_pkpd_off["w_final_nS"][1]), 5),
        "pkpd_w_on_nS": round(float(out_pkpd_on["w_final_nS"][1]), 5),
        "ion_vm_max_diff_mV": round(float(np.max(np.abs(np.asarray(out_ion_on["V_s_mV"]) - np.asarray(out_ion_off["V_s_mV"])))), 5),
        "macro_vm_max_diff_mV": round(float(np.max(np.abs(np.asarray(out_macro_on["V_s_mV"]) - np.asarray(out_macro_off["V_s_mV"])))), 5),
        "zero_gain_reduction_max_abs_mV": float(
            max(
                np.max(np.abs(np.asarray(out_pkpd_off["V_s_mV"], dtype=np.float64) - v_ref)),
                np.max(np.abs(np.asarray(out_ion_off["V_s_mV"], dtype=np.float64) - v_ref)),
                np.max(np.abs(np.asarray(out_macro_off["V_s_mV"], dtype=np.float64) - v_ref)),
            )
        ),
    }

    # 3. Microscale ionic / neurotransmitter / ligand PK/PD / voltage-clamp observables
    t_ms = np.arange(spikes_base.shape[0], dtype=np.float64) * dt_ms
    # 3a. Voltage clamp (R_s = 0 ideal vs R_s = 15 MOhm)
    vc_dt = 0.05
    vc_t = np.arange(0.0, 20.0, vc_dt, dtype=np.float64)
    v_cmd = jnp.asarray(np.where((vc_t >= 5.0) & (vc_t < 15.0), 0.0, -70.0), dtype=jnp.float32)
    hh_ch = _make_hh_channels()
    vc_ideal = simulate_voltage_clamp(hh_ch, v_cmd, vc_dt, r_series_mohm=0.0)
    vc_rs15 = simulate_voltage_clamp(hh_ch, v_cmd, vc_dt, r_series_mohm=15.0)
    # 3b. Dynamic extracellular [K+]_o Nernst pool driven by excitatory spike rate
    k_pool = IonPoolSpec(
        ion_name="K+", valence=1, c_rest_mM=3.5, c_other_mM=140.0, is_extracellular=True,
        tau_clear_ms=120.0, flux_scale_mM_per_uA_cm2_ms=0.02,
    )
    e_pop_count = spikes_base[:, :n_e].mean(axis=1)
    k_trace = np.zeros_like(t_ms)
    ek_trace = np.zeros_like(t_ms)
    c_k = jnp.asarray(3.5)
    for i, spk_frac in enumerate(e_pop_count):
        c_k, e_k = step_ion_concentration(c_k, jnp.asarray(40.0 * spk_frac), dt_ms, k_pool)
        k_trace[i] = float(c_k)
        ek_trace[i] = float(e_k)
    # 3c. Cleft neurotransmitter [T](t) & receptor occupancy
    nt_trace = np.zeros_like(t_ms)
    occ_nt_trace = np.zeros_like(t_ms)
    nt, r_occ = jnp.asarray(0.0), jnp.asarray(0.0)
    for i, spk_frac in enumerate(e_pop_count):
        nt, r_occ = step_neurotransmitter_pool(nt, r_occ, jnp.asarray(0.8 * spk_frac), dt_ms)
        nt_trace[i] = float(nt)
        occ_nt_trace[i] = float(r_occ)
    # 3d. Ligand PK/PD concentration & Hill receptor occupancy (reversible bolus/washout)
    ce_curve = np.asarray(3.5 * np.exp(-np.maximum(0.0, t_ms - 40.0) / 80.0) * (1.0 - np.exp(-np.maximum(0.0, t_ms - 40.0) / 18.0)))
    ce_curve = np.where(t_ms >= 40.0, ce_curve * 2.2, 0.0)
    hill_occ = np.asarray(hill_occupancy(jnp.asarray(ce_curve), ec50=2.0, hill_n=2.0, e_max=1.0))

    # 4. Extracellular recordings: conserved CSD + 0 deg DBC vs 30 deg Neuropixels probe + impedance
    edges = np.linspace(1090.0, 290.0, 9)
    n_seg = len(edges) - 1
    cell = profile_cell(
        soma_z_um=1100.0,
        soma_diam_um=20.0,
        soma_length_um=20.0,
        branches=[
            {
                "edges_um": edges,
                "area_um2": np.full(n_seg, np.pi * 3.0 * 100.0),
                "diam_um": np.full(n_seg, 3.0),
            }
        ],
    )
    syn_w = synapse_weights_in_depth_range(cell, 200.0, 500.0)
    cell_xy = np.array([[40.0 * np.cos(a), 40.0 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    probe_dbc = make_dbc_probe(
        n_contacts=16, pitch_um=90.0, tip_z_um=1450.0, angle_deg=0.0,
        contact_impedance_mohm=0.5, shunt_capacitance_pf=15.0,
    )
    probe_npx = make_neuropixels_probe(
        n_contacts=16, row_pitch_um=90.0, col_pitch_um=32.0, stagger_um=16.0,
        tip_z_um=1450.0, angle_deg=30.0, azimuth_deg=25.0,
        contact_impedance_mohm=5.0, shunt_capacitance_pf=180.0,
    )
    k_steps = 80
    k_dbc = probe_synapse_kernel(
        cell, syn_w, probe_dbc, tau_syn_ms=3.0, dt_ms=dt_ms, n_steps=k_steps,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
        cell_xy_um=cell_xy, sigma_S_m=0.3, min_distance_um=10.0,
    )
    k_npx = probe_synapse_kernel(
        cell, syn_w, probe_npx, tau_syn_ms=3.0, dt_ms=dt_ms, n_steps=k_steps,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
        cell_xy_um=cell_xy, sigma_S_m=0.3, min_distance_um=10.0,
    )
    # Feed population excitatory spike train into both 3D probes
    e_counts = jnp.asarray(spikes_base[:, :n_e].sum(axis=1, keepdims=True) * 0.05, dtype=jnp.float32)
    lfp_dbc = np.asarray(kernel_lfp(e_counts, jnp.asarray(k_dbc[None, ...], dtype=jnp.float32)))
    lfp_npx_ideal = np.asarray(kernel_lfp(e_counts, jnp.asarray(k_npx[None, ...], dtype=jnp.float32)))
    lfp_npx_imp = np.asarray(
        apply_probe_impedance(
            jnp.asarray(lfp_npx_ideal, dtype=jnp.float32),
            dt_ms,
            contact_impedance_mohm=probe_npx.contact_impedance_mohm,
            shunt_capacitance_pf=probe_npx.shunt_capacitance_pf,
            input_impedance_mohm=probe_npx.input_impedance_mohm,
            axis=0,
        )
    )
    # Kirchhoff-conserved dipolar CSD (1D Poisson) + spherical-head EEG leadfield
    i_axial_nA = jnp.asarray(0.5 * occ_nt_trace, dtype=jnp.float32)
    dip = conserved_dipole_sources(i_axial_nA, z_soma_m=1.1e-3, z_dend_m=0.3e-3)
    phi_csd_V, field_csd_V_m, _ = laminar_csd_from_dipole(
        i_axial_nA, dz_bin_m=1.0e-4, n_bins=16, idx_soma=11, idx_dend=3,
        sigma_S_m=0.3, column_area_m2=1.0e-6,
    )
    eeg_lf = eeg_sphere_leadfield(
        electrode_pos=np.array([[0.0, 0.0, 0.090]]),
        dipole_pos=np.array([[0.0, 0.0, 0.075]]),
        dipole_ori=np.array([[0.0, 0.0, 1.0]]),
        conductivity_s_per_m=0.33,
        average_reference=False,
    )
    eeg_V = np.asarray(dip["dipole_Am"]) * float(eeg_lf[0, 0])

    # 5. JAX grad parameter recovery of effective synaptic gain & contact impedance
    true_gain = 1.65
    y_target = jnp.asarray(true_gain * lfp_dbc[:, 4], dtype=jnp.float32)

    def _loss(gain: jax.Array) -> jax.Array:
        pred = gain * jnp.asarray(lfp_dbc[:, 4], dtype=jnp.float32)
        return jnp.mean((pred - y_target) ** 2)

    grad_fn = jax.jit(jax.value_and_grad(_loss))
    g_hat = jnp.asarray(0.5, dtype=jnp.float32)
    losses = []
    gains = []
    for _ in range(30):
        val, gr = grad_fn(g_hat)
        losses.append(float(val))
        gains.append(float(g_hat))
        g_hat = g_hat - 0.15 * gr / (float(jnp.mean(jnp.asarray(lfp_dbc[:, 4]) ** 2)) + 1e-8)

    elapsed_s = time.perf_counter() - t0
    npx_ideal_peak_mV = float(np.max(np.abs(np.asarray(lfp_npx_ideal, dtype=np.float64))))
    npx_imp_peak_mV = float(np.max(np.abs(np.asarray(lfp_npx_imp, dtype=np.float64))))
    npx_imp_atten_pct = 100.0 * (1.0 - npx_imp_peak_mV / npx_ideal_peak_mV) if npx_ideal_peak_mV > 0.0 else 0.0
    summary = {
        "jaxfne_version": jtfne.__version__,
        "elapsed_s": round(elapsed_s, 3),
        "jdna_roundtrip": {
            "genome_bytes": jdna_rep["genome_bytes"],
            "n_neurons": jdna_rep["n_neurons"],
            "max_layer_count_err": jdna_rep["max_layer_count_err"],
            "max_cell_type_fraction_err": round(jdna_rep["max_cell_type_fraction_err"], 6),
            "max_prob_err": round(jdna_rep["max_prob_err"], 6),
            "max_weight_err": round(jdna_rep["max_weight_err"], 6),
        },
        "circuit_rate_e_hz": round(rate_e_base, 3),
        "hstate_toggles": hstate_toggles,
        "dipole_net_current_max_abs_nA": float(np.max(np.abs(np.asarray(dip["net_current_nA"])))),
        "k_out_peak_mM": round(float(k_trace.max()), 4),
        "e_k_shift_mV": round(float(ek_trace.max() - ek_trace[0]), 4),
        "hill_occ_peak": round(float(hill_occ.max()), 4),
        "vc_peak_na_ideal_nA": round(float(np.min(np.asarray(vc_ideal["i_channels_nA"]["Na"]))), 3),
        "vc_peak_na_rs15_nA": round(float(np.min(np.asarray(vc_rs15["i_channels_nA"]["Na"]))), 3),
        "lfp_dbc_peak_abs_mV": round(float(np.max(np.abs(lfp_dbc))), 4),
        "lfp_npx_ideal_peak_abs_mV": round(npx_ideal_peak_mV, 4),
        "lfp_npx_imp_peak_abs_mV": round(npx_imp_peak_mV, 4),
        "lfp_npx_ideal_peak_abs_uV": round(npx_ideal_peak_mV * 1e3, 3),
        "lfp_npx_imp_peak_abs_uV": round(npx_imp_peak_mV * 1e3, 3),
        "lfp_npx_imp_peak_attenuation_pct": round(npx_imp_atten_pct, 3),
        "eeg_peak_abs_uV": round(float(np.max(np.abs(eeg_V)) * 1e6), 4),
        "grad_recovery_true_gain": true_gain,
        "grad_recovery_est_gain": round(float(g_hat), 5),
        "grad_recovery_rel_err": round(float(abs(float(g_hat) - true_gain) / true_gain), 6),
    }
    return {
        "summary": summary,
        "t_ms": t_ms,
        "spikes": spikes_base,
        "vm": vm_base,
        "vc_t": vc_t,
        "vc_ideal": vc_ideal,
        "vc_rs15": vc_rs15,
        "k_trace": k_trace,
        "ek_trace": ek_trace,
        "nt_trace": nt_trace,
        "occ_nt_trace": occ_nt_trace,
        "ce_curve": ce_curve,
        "hill_occ": hill_occ,
        "lfp_dbc": lfp_dbc,
        "lfp_npx_ideal": lfp_npx_ideal,
        "lfp_npx_imp": lfp_npx_imp,
        "phi_csd_V": np.asarray(phi_csd_V),
        "field_csd_V_m": np.asarray(field_csd_V_m),
        "eeg_uV": eeg_V * 1e6,
        "gains": gains,
        "losses": losses,
        "true_gain": true_gain,
        "probe_dbc_z": probe_dbc.positions_um[:, 2],
        "probe_npx_z": probe_npx.positions_um[:, 2],
    }


def _save_fig1_architecture(out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11.4, 4.9), dpi=180)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_fs=9.3, body_fs=7.4, title_y=0.22, body_dy=-0.16):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        if title:
            ax.text(x + w / 2, y + h - title_y, title, ha="center", va="top",
                    fontsize=title_fs, fontweight="bold", color="#1a2230")
        if body:
            ax.text(x + w / 2, y + h / 2 + body_dy, body, ha="center", va="center",
                    fontsize=body_fs, color="#2b3648", linespacing=1.35)

    def arrow(x1, y1, x2, y2, label="", ly=0.18, col="#3b4a62"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.45),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, label, ha="center", va="center",
                    fontsize=6.9, color=col, fontweight="bold")

    ax.text(5.7, 4.66, "JaxFNE: Differentiable Multiscale Neural Modeling & Extracellular Observation",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color="#111827")

    # Left: JDNA codec (clean separated top/bottom text)
    box(0.25, 1.72, 1.95, 1.92, "JDNA Codec", "", "#e8f1fa", "#1f5f99", title_y=0.16)
    ax.text(1.225, 3.03, "PseudoGenome\n(compact rules)", ha="center", va="center",
            fontsize=7.3, color="#1e3a5f", linespacing=1.25)
    ax.annotate("", xy=(1.225, 2.38), xytext=(1.225, 2.74),
                arrowprops=dict(arrowstyle="<->", color="#1f5f99", lw=1.35))
    ax.text(1.52, 2.56, "develop\ncompress", ha="left", va="center",
            fontsize=6.2, color="#1f5f99", style="italic", linespacing=1.15)
    ax.text(1.225, 2.08, "NeuronalTensor\n(layers & rules)", ha="center", va="center",
            fontsize=7.3, color="#1e3a5f", linespacing=1.25)

    # Gap arrow: JDNA -> Shared Core
    arrow(2.26, 2.68, 2.94, 2.68, "construct", ly=0.18, col="#1f5f99")

    # Top loop: JAX AD / Optimization / OED (plenty of height for title + subtitle)
    box(3.00, 3.74, 3.10, 0.68, "JAX AD · Optax / AGSDR · Fisher OED",
        "grad / jacfwd · CRN paired evaluation",
        "#fff7ed", "#c2410c", title_fs=8.0, body_fs=6.8, title_y=0.14, body_dy=-0.14)
    arrow(4.55, 3.45, 4.55, 3.69, col="#c2410c")

    # Center: Shared Core
    box(3.00, 1.88, 3.10, 1.52, "Shared Core  (jax.lax.scan)",
        "Izhikevich · AdEx / 2-comp · LIF · HH · Rate\n\nDeterministic PRNG (K_D, K_S, K_A)\nFail-closed validators & exact exp steps",
        "#f3f4f6", "#374151", title_y=0.20, body_dy=-0.18)

    # Gap arrow: Shared Core -> Downstream Observation Pipeline
    arrow(6.16, 2.68, 6.84, 2.68, "Signals", ly=0.18, col="#0f766e")

    # Right: Downstream Pure Observation Pipeline (strictly above bottom socket row!)
    box(6.90, 1.48, 4.25, 2.86, "Downstream Pure Observation Pipeline",
        "", "#eef7f5", "#0f766e", title_y=0.20)
    obs_items = [
        "1. Patch / Voltage-Clamp (R_s, HH I_Na / I_K)",
        "2. Neurotransmitter [T](t) & Ligand occ(t)",
        "3. Laminar Spike Raster & Intracellular V_m",
        "4. Kirchhoff-Conserved CSD (1D Poisson)",
        "5. 3D Tilted Neuropixels / DBC LFP + Z(w)",
        "6. Spherical-Head EEG / MEG Leadfields",
    ]
    for idx, line in enumerate(obs_items):
        yy = 3.68 - idx * 0.36
        ax.text(7.14, yy, line, ha="left", va="center", fontsize=7.6, color="#134e4a")
    ax.text(9.02, 1.14, "Pure downstream readout Y = O(X, Q): no mutation of X\nLinear null-source invariance: Q = 0 => Y = 0",
            ha="center", va="center", fontsize=6.3, color="#0f766e", style="italic", linespacing=1.3)

    # Bottom: Toggleable H-state / HDP sockets (completely non-overlapping band)
    ax.text(4.55, 1.32, "Toggleable H-State / HDP Rule Sockets:  (H, X, B, Theta) -> (dH, dTheta)",
            ha="center", va="center", fontsize=7.1, color="#374151", fontweight="bold",
            zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=2.2))
    sockets = [
        ("Ion / Nernst\n[K+]_o, [Ca2+]_i", "#fdecc8", "#b45309", 0.55),
        ("Ligand PK/PD\nHill occ(t)", "#fbe4ec", "#9d174d", 2.55),
        ("Plasticity\niSTDP / HDP", "#e4f5ea", "#166534", 4.55),
        ("Macro Bridge\nmultirate NMM", "#ede9fe", "#5b21b6", 6.55),
    ]
    targets_x = [3.35, 4.10, 4.95, 5.75]
    for (label, fc, ec, sx), tx in zip(sockets, targets_x):
        box(sx, 0.22, 1.75, 0.72, "", label, fc, ec, body_fs=7.2, body_dy=0.0)
        arrow(sx + 0.875, 0.99, tx, 1.83, col=ec)

    fig.tight_layout(pad=0.18)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_fig2_showcase(res: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_ms = res["t_ms"]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.6), dpi=180)
    plt.subplots_adjust(wspace=0.50, hspace=0.42)

    # Panel A: Spike raster + intracellular V_m
    ax = axes[0, 0]
    spk = res["spikes"]
    tt, nn = np.nonzero(spk > 0.5)
    ax.scatter(tt * 0.5, nn, s=1.4, color="#1f5f99", alpha=0.65, linewidths=0)
    ax.axhline(80, color="#c2410c", ls="--", lw=0.9, label="E/I split")
    ax.set_title("A. Laminar Raster & E/I Circuit", fontsize=9.2, fontweight="bold", loc="left")
    ax.set_xlabel("Time (ms)", fontsize=8)
    ax.set_ylabel("Neuron ID (0-79 E, 80-99 I)", fontsize=8)
    ax.set_xlim(0, 250)
    ax.set_ylim(0, 100)
    ax.tick_params(labelsize=7.5)

    # Panel B: Voltage-clamp patch (R_s=0 vs R_s=15 MOhm)
    ax = axes[0, 1]
    vc_t = res["vc_t"]
    ax.plot(vc_t, np.asarray(res["vc_ideal"]["i_channels_nA"]["Na"]), color="#0072B2", lw=1.4, label="Na (R_s = 0)")
    ax.plot(vc_t, np.asarray(res["vc_rs15"]["i_channels_nA"]["Na"]), color="#D55E00", lw=1.4, ls="--", label="Na (R_s = 15 MOhm)")
    ax.plot(vc_t, np.asarray(res["vc_ideal"]["i_channels_nA"]["K"]), color="#009E73", lw=1.2, label="K (R_s = 0)")
    ax.set_title("B. Patch / Voltage-Clamp (HH)", fontsize=9.2, fontweight="bold", loc="left")
    ax.set_xlabel("Time (ms)", fontsize=8)
    ax.set_ylabel("Channel Current (nA)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7.5)

    # Panel C: Ionic [K+]_o Nernst shift + NT + Ligand Hill occupancy
    ax = axes[0, 2]
    ax.plot(t_ms, res["hill_occ"], color="#9d174d", lw=1.5, label="Ligand Hill occ(t)")
    ax.plot(t_ms, res["occ_nt_trace"], color="#009E73", lw=1.3, ls="-.", label="NT receptor occ(t)")
    ax.set_title("C. Ligand PK/PD, NT & [K+]_o", fontsize=9.2, fontweight="bold", loc="left")
    ax.set_xlabel("Time (ms)", fontsize=8)
    ax.set_ylabel("Occupancy [0, 1]", fontsize=8)
    ax.set_ylim(-0.04, 1.08)
    ax2 = ax.twinx()
    ax2.plot(t_ms, res["k_trace"], color="#b45309", lw=1.2, ls=":", label="[K+]_o (mM)")
    ax2.set_ylabel("[K+]_o (mM)", fontsize=7.5, color="#b45309")
    ax2.tick_params(labelsize=7, colors="#b45309")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6.4, frameon=False, loc="upper left")
    ax.tick_params(labelsize=7.5)

    # Panel D: Kirchhoff-conserved 1D Poisson potential (V -> uV)
    ax = axes[1, 0]
    phi_uv = res["phi_csd_V"].T * 1e6  # [n_bins, T], uV
    vmax = max(float(np.max(np.abs(phi_uv))), 1e-6)
    im = ax.imshow(phi_uv, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   extent=[0, 250, 1600, 0], interpolation="nearest")
    ax.set_title("D. Conserved Dipolar Potential", fontsize=9.2, fontweight="bold", loc="left")
    ax.set_xlabel("Time (ms)", fontsize=8)
    ax.set_ylabel("Depth (um)", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label("uV", fontsize=6.5)
    ax.tick_params(labelsize=7.5)

    # Panel E: 0 deg DBC vs 30 deg Neuropixels probe LFP + impedance filter
    ax = axes[1, 1]
    ch = 11
    ax.plot(t_ms, res["lfp_dbc"][:, ch], color="#0072B2", lw=1.4, label="DBC 0 deg (ideal)")
    ax.plot(t_ms, res["lfp_npx_ideal"][:, ch], color="#009E73", lw=1.3, ls="--", label="NPX 30 deg (ideal)")
    ax.plot(t_ms, res["lfp_npx_imp"][:, ch], color="#D55E00", lw=1.3, ls=":", label="NPX 30 deg (5 MOhm, 180 pF)")
    ax.set_title("E. 3D Probe LFP & Impedance", fontsize=9.2, fontweight="bold", loc="left")
    ax.set_xlabel("Time (ms)", fontsize=8)
    ax.set_ylabel("LFP (mV, contact 11)", fontsize=8)
    ax.legend(fontsize=6.4, frameon=False, loc="best")
    ax.tick_params(labelsize=7.5)

    # Panel F: JAX gradient parameter recovery from probe LFP
    ax = axes[1, 2]
    steps = np.arange(len(res["gains"]))
    ax.plot(steps, res["gains"], color="#5b21b6", lw=1.6, marker="o", markersize=2.5, label="Estimated gain")
    ax.axhline(res["true_gain"], color="#111827", ls="--", lw=1.1, label=f"True ({res['true_gain']:.2f})")
    ax.set_title("F. JAX Grad Recovery (LFP)", fontsize=9.2, fontweight="bold", loc="left")
    ax.set_xlabel("Gradient step", fontsize=8)
    ax.set_ylabel("Synaptic gain estimate", fontsize=8)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7.5)

    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="All-in-one JaxFNE showcase for JOSS Paper 1.")
    ap.add_argument("--save-figures", type=Path, default=None, help="Directory to save fig1/fig2 PNGs.")
    args = ap.parse_args()
    res = run_showcase()
    if args.save_figures is not None:
        args.save_figures.mkdir(parents=True, exist_ok=True)
        _save_fig1_architecture(args.save_figures / "fig1_architecture.png")
        _save_fig2_showcase(res, args.save_figures / "fig2_cortical_showcase.png")
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
