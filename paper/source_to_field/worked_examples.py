"""Executable worked examples and multi-seed flagship analysis for the JaxFNE preprint.

Verified against ``jaxfne==0.5.19``; v0.5.18 gives the same ``Model.tune()`` results in example 5.
Usage:
  python paper/source_to_field/worked_examples.py --examples-only
  python paper/source_to_field/worked_examples.py --all
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

import jaxfne as jtfne
from jaxfne.core import _model_with_scalar_parameter
from jaxfne.emitters_adex2comp import make_adex2comp_explicit_params, simulate_adex2comp
from jaxfne.emitters_hh import HHMorphology, make_hh_params, simulate_hh
from jaxfne.emitters_lif import lif_network_params_from_labels, simulate_lif_edge
from jaxfne.fields.head import line_source_lfp
from jaxfne.fields.solvers import experimental_poisson_1d
from jaxfne.hdp_rules_ephaptic import EPHAPTIC_RULE_NAME, ephaptic_kernel, ephaptic_rule_params

DEFAULT_OUT_DIR = Path(
    os.environ.get("JAXFNE_PREPRINT_CACHE", str(Path(tempfile.gettempdir()) / "jaxfne_preprint"))
)
OUT_SUMMARY = DEFAULT_OUT_DIR / "worked_examples_summary.json"
OUT_BRUNEL = DEFAULT_OUT_DIR / "brunel_rasters.npz"
OUT_MULTISEED = DEFAULT_OUT_DIR / "flagship_multiseed.json"


def example_1_single_neuron() -> dict[str, Any]:
    """Example 1: Single-neuron Hodgkin-Huxley AP and f-I curve."""
    params = make_hh_params(["E"])
    dt_ms, n_steps = 0.025, 1600
    i_ext = jnp.zeros((n_steps, 1))
    i_ext = i_ext.at[200:1000, 0].set(10.0)
    res_supra = simulate_hh(params, n_steps=n_steps, dt_ms=dt_ms, I_ext=i_ext, record_v=True)
    v_supra = np.asarray(res_supra["V_mV"][:, 0])

    # Negative control: sodium channel blockade (g_Na = 0)
    params_block = make_hh_params(["E"], overrides={"E": {"gNa_mS_cm2": 0.0}})
    res_block = simulate_hh(params_block, n_steps=n_steps, dt_ms=dt_ms, I_ext=i_ext, record_v=True)
    v_block = np.asarray(res_block["V_mV"][:, 0])

    return {
        "ap_peak_mV": float(np.max(v_supra)),
        "ahp_min_mV": float(np.min(v_supra)),
        "blocked_peak_mV": float(np.max(v_block)),
        "n_spikes": int(np.sum(res_supra["spikes"])),
    }


def example_2_dendritic_integration() -> dict[str, Any]:
    """Example 2: Branched cable (Hines) and two-compartment AdEx axial currents."""
    # 2a. Passive 20-compartment cable with Hines elimination
    n_comp = 20
    morph = HHMorphology(
        parents=list(range(-1, n_comp - 1)),
        length_um=[25.0] * n_comp,
        radius_um=[1.0] * n_comp,
        ra_ohmcm=200.0,
    )
    p_cable = make_hh_params(["E"], overrides={"E": {"gNa_mS_cm2": 0.0, "gK_mS_cm2": 0.0, "gL_mS_cm2": 0.3, "EL_mV": -65.0}})
    i_soma = jnp.zeros((800, 1)).at[100:, 0].set(0.2)
    hh_out = simulate_hh(p_cable, n_steps=800, dt_ms=0.05, I_ext_nA=i_soma, morphology=morph, record_v=True)
    v_soma_end = float(hh_out["V_mV"][-1, 0, 0])
    v_dist_end = float(hh_out["V_mV"][-1, 0, -1])

    # 2b. Two-compartment AdEx somatic vs dendritic response + axial current
    p2 = make_adex2comp_explicit_params(
        ["E"],
        Cs_pF=np.array([150.0]),
        Cd_pF=np.array([100.0]),
        gLs_nS=np.array([10.0]),
        gLd_nS=np.array([5.0]),
        gc_nS=np.array([25.0]),
        ELs_mV=np.array([-65.0]),
        ELd_mV=np.array([-65.0]),
    )
    i_dend = jnp.zeros((1000, 1)).at[200:800, 0].set(180.0)
    out2 = simulate_adex2comp(p2, n_steps=1000, dt_ms=0.1, decay="exp", I_ext_d_pA=i_dend, record_v=True)
    return {
        "cable_soma_depol_mV": float(v_soma_end - (-65.0)),
        "cable_distal_depol_mV": float(v_dist_end - (-65.0)),
        "adex2comp_spikes": int(np.sum(out2["spikes"])),
        "adex2comp_max_i_ax_pA": float(np.max(np.abs(out2["I_ax_solved_pA"]))),
    }


def example_3_network_dynamics() -> dict[str, Any]:
    """Example 3: Construct and simulate a laminar E/I column via Configuration/construct/simulate."""
    cfg = (
        jtfne.configuration()
        .network(n=64)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="lfp", n_contacts=8)
    )
    model = jtfne.construct(cfg)
    signals = model.simulate(jtfne.simulation(duration_ms=200.0, dt_ms=0.5, seed=0))
    spk = np.asarray(signals.get("spk"))
    mean_rate_hz = float(np.mean(spk) / (0.5e-3))
    return {
        "n_neurons": int(spk.shape[1]),
        "n_steps": int(spk.shape[0]),
        "mean_rate_hz": mean_rate_hz,
        "has_lfp": signals.get("lfp") is not None,
    }


def example_4_extracellular_fields() -> dict[str, Any]:
    """Example 4: Line-source LFP, layered 1D Poisson potential, and ephaptic feedback."""
    # 4a. Line-source LFP from a balanced two-compartment dipole (KCL conserved)
    source = jnp.array([[1.0]])  # (T=1, N=1) nA
    positions = jnp.array([[50.0, 0.0, 200.0]])  # (N=1, 3) um
    contact_depths = jnp.linspace(-100.0, 500.0, 11)
    dendrite_length = jnp.array([200.0])  # um
    phi_lfp = np.asarray(
        line_source_lfp(source, positions, contact_depths, dendrite_length, min_distance=10.0, conductivity=0.3)
    )[0]

    # 4b. Layered 1D Poisson solve (sigma: 0.2 -> 0.6 S/m)
    n_z, dz_mm = 41, 0.05
    z = np.arange(n_z) * dz_mm
    src = jnp.asarray(np.sin(2.0 * np.pi * z / (n_z * dz_mm)), dtype=jnp.float32)
    src = src - jnp.mean(src)
    sigma_face = jnp.where(jnp.arange(n_z - 1) < 20, 0.2, 0.6)
    phi_1d, _, p_info = experimental_poisson_1d(src, sigma_face, dz_mm)

    # 4c. Ephaptic kernel construction
    pos = np.column_stack([np.zeros(8), np.zeros(8), np.linspace(0.0, 350.0, 8)])
    k_eph = ephaptic_kernel(pos, sigma=250.0, cutoff=600.0, normalize="row")
    rp = ephaptic_rule_params(k_eph, alpha=0.032, v_rest=-65.0)
    return {
        "line_source_peak_abs": float(np.max(np.abs(phi_lfp))),
        "poisson_status": str(p_info["convergence_status"]),
        "poisson_max_abs": float(jnp.max(jnp.abs(phi_1d))),
        "ephaptic_rule_name": str(EPHAPTIC_RULE_NAME),
        "ephaptic_alpha": float(rp["alpha"]),
    }


def example_5_parameter_estimation() -> dict[str, Any]:
    """Example 5: Soft-rate tuning via Model.tune() and direct jax.grad through Poisson 1D."""
    cfg = (
        jtfne.configuration()
        .network(n=32)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="r", n_contacts=4)
    )
    model = jtfne.construct(cfg)
    obj = jtfne.rate_targets({"all": list(range(32))}, {"all": 15.0})
    sim = jtfne.simulation(duration_ms=50.0, dt_ms=0.1, seed=0)
    tuned = model.tune(
        objectives=obj,
        optimizer=jtfne.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate"),
        simulation=sim,
        parameter="drive_gain",
        steps=12,
    )
    hist = tuned.summary.get("gradient_history", [])

    # The loss uses a sigmoid surrogate of the rate; compare it with the spikes at the first, best and last gain.
    # The surrogate counts upward crossings of -45 mV, so it misses the first spike of a neuron that is above it at the
    # first sample. Without Optax there is no history and nothing to compare.
    best = min(range(len(hist)), key=lambda k: hist[k]["loss"]) if hist else None
    gains = [float(hist[k]["value"]) for k in (0, best, -1)] if hist else []
    neuron_s = 32 * 0.05
    spikes, onset, onset_end_ms, surrogate_hz = [], [], [], []
    for gain in gains:
        signals = _model_with_scalar_parameter(model, "drive_gain", gain).simulate(sim)
        s = jax.nn.sigmoid((signals.V_m + 45.0) / 5.0)
        surrogate_hz.append(float(jnp.sum(jax.nn.relu(s[1:] - s[:-1]))) / neuron_s)
        v, fired = np.asarray(signals.V_m), np.asarray(signals.spikes) > 0
        crossed = np.cumsum((v[1:] >= -45.0) & (v[:-1] < -45.0), axis=0) > 0
        at_onset = fired & ~np.vstack([np.zeros((1, v.shape[1]), dtype=bool), crossed])
        spikes.append(int(fired.sum()))
        onset.append(int(at_onset.sum()))
        onset_end_ms.append(float(np.nonzero(at_onset.any(axis=1))[0].max()) * 0.1)

    # Direct AD through experimental_poisson_1d in float64
    with jax.enable_x64():
        src = jnp.sin(jnp.linspace(0.0, 2.0 * jnp.pi, 41))
        src = src - jnp.mean(src)

        def loss_fn(sigma_face: jax.Array) -> jax.Array:
            phi, _, _ = experimental_poisson_1d(src, sigma_face, 0.05, precision="float64")
            return jnp.sum(phi ** 2)

        g_sigma = jax.grad(loss_fn)(jnp.full((40,), 0.3, dtype=jnp.float64))

    return {
        "tuning_status": str(tuned.summary.get("tuning_status", "")),
        "same_model_unchanged": bool(tuned.summary.get("same_model_unchanged", True)),
        "tune_steps": len(hist),
        "tune_loss_start": float(hist[0]["loss"]) if hist else None,
        "tune_loss_end": float(hist[-1]["loss"]) if hist else None,
        "best_score": float(tuned.summary.get("best_score", float("inf"))),
        "best_step": best + 1 if hist else None,
        "drive_gain": gains,
        "spikes": spikes,
        "onset_spikes": onset,
        "onset_end_ms": onset_end_ms,
        "spike_rate_hz": [k / neuron_s for k in spikes],
        "later_spike_rate_hz": [(k - o) / neuron_s for k, o in zip(spikes, onset, strict=True)],
        "surrogate_rate_hz": surrogate_hz,
        "poisson_grad_norm": float(jnp.linalg.norm(g_sigma)),
    }


def example_6_continuous_source_to_field() -> dict[str, Any]:
    """Example 6: Continuous Model -> I_ax -> balanced dipole B -> 1D Poisson -> Jacobian sensitivity."""
    with jax.enable_x64():
        p2 = make_adex2comp_explicit_params(
            ["E", "E"],
            Cs_pF=np.array([100.0, 100.0]),
            Cd_pF=np.array([100.0, 100.0]),
            gLs_nS=np.array([5.0, 5.0]),
            gLd_nS=np.array([5.0, 5.0]),
            gc_nS=np.array([15.0, 15.0]),
            ELs_mV=np.array([-65.0, -65.0]),
            ELd_mV=np.array([-65.0, -65.0]),
        )
        # Balanced dipolar deposition onto 5 depth bins (1^T B = 0)
        B = jnp.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 0.0],
                [-1.0, 0.0],
                [0.0, -1.0],
            ],
            dtype=jnp.float64,
        )
        i_d_unit = jnp.ones((40, 2), dtype=jnp.float64)
        sigma_face = jnp.array([0.3, 0.3, 0.6, 0.6], dtype=jnp.float64)

        def forward_lfp(theta: jax.Array) -> jax.Array:
            i_drive, s0 = theta[0], theta[1]
            out = simulate_adex2comp(
                p2, n_steps=40, dt_ms=0.2, decay="exp", I_ext_d_pA=i_drive * i_d_unit, record_v=True
            )
            s_tx = jnp.matmul(out["I_ax_solved_pA"] * 1e-3, B.T, precision=jax.lax.Precision.HIGHEST)
            sig = sigma_face * (s0 / 0.3)
            phi_tx = jax.vmap(lambda s: experimental_poisson_1d(s, sig, 0.1, precision="float64")[0])(s_tx)
            return phi_tx.reshape(-1)

        theta0 = jnp.array([120.0, 0.3], dtype=jnp.float64)
        out0 = simulate_adex2comp(p2, n_steps=40, dt_ms=0.2, decay="exp", I_ext_d_pA=120.0 * i_d_unit, record_v=True)
        s_last = jnp.matmul(out0["I_ax_solved_pA"][-1] * 1e-3, B.T)
        _, _, man = experimental_poisson_1d(s_last, sigma_face, 0.1, precision="float64")
        jac = np.asarray(jax.jacfwd(forward_lfp)(theta0))
        sv = np.linalg.svd(jac, compute_uv=False)
        return {
            "source_compatibility_error": float(man["source_compatibility_error"]),
            "numerical_backward_error": float(man["numerical_backward_error"]),
            "convergence_status": str(man["convergence_status"]),
            "jac_sv_max": float(sv[0]),
            "jac_sv_min": float(sv[-1]),
        }


def generate_brunel_rasters(out_path: Path = OUT_BRUNEL) -> None:
    """Generate E/I spike rasters for all 4 Brunel (2000) regimes for Figure 5."""
    n_e, n_i = 800, 200
    n_tot = n_e + n_i
    c_e, c_i = 80, 20
    j_exc, tau_m, v_th, dt_ms = 0.5, 20.0, 20.0, 0.1
    nu_thr_khz = v_th / (c_e * j_exc * tau_m)

    pts_cfg = {"SR": (3.0, 2.0), "SI_fast": (6.0, 4.0), "AI": (5.0, 2.0), "SI_slow": (4.5, 0.9)}
    save_dict: dict[str, np.ndarray] = {}
    for name, (g_v, eta_v) in pts_cfg.items():
        dur_ms = 1200.0 if name == "SI_slow" else 600.0
        rng = np.random.default_rng(10)
        pre_l, post_l, w_l = [], [], []
        for dst in range(n_tot):
            e_src = rng.choice(n_e, size=c_e, replace=False)
            i_src = n_e + rng.choice(n_i, size=c_i, replace=False)
            pre_l.extend([e_src, i_src])
            post_l.extend([np.full(c_e, dst, np.int32), np.full(c_i, dst, np.int32)])
            w_l.extend([np.full(c_e, j_exc, np.float32), np.full(c_i, -g_v * j_exc, np.float32)])
        pre_a = np.concatenate(pre_l).astype(np.int32)
        post_a = np.concatenate(post_l).astype(np.int32)
        w_a = np.concatenate(w_l).astype(np.float32)
        delay_steps = np.full(pre_a.shape[0], int(round(1.5 / dt_ms)), dtype=np.int32)
        n_steps = int(round(dur_ms / dt_ms))
        i_ext = rng.poisson(eta_v * nu_thr_khz * c_e * dt_ms, size=(n_steps, n_tot)) * j_exc
        p = lif_network_params_from_labels(
            tuple(["E"] * n_e + ["PV"] * n_i),
            lif_overrides={
                "E": {"tau_m_ms": tau_m, "v_thresh_mV": v_th, "v_reset_mV": 10.0, "t_ref_ms": 2.0, "tau_syn_ms": 0.5, "eta_rp_mV": 0.0, "v_min_mV": -1e6, "delta_sra_mV": 0.0},
                "PV": {"tau_m_ms": tau_m, "v_thresh_mV": v_th, "v_reset_mV": 10.0, "t_ref_ms": 2.0, "tau_syn_ms": 0.5, "eta_rp_mV": 0.0, "v_min_mV": -1e6, "delta_sra_mV": 0.0},
            },
            dtype="float32",
        )
        p = dataclasses.replace(p, tau_syn_ms=jnp.zeros((n_tot,), jnp.float32))
        out = simulate_lif_edge(
            p,
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=jnp.asarray(pre_a, jnp.int32),
            edge_post=jnp.asarray(post_a, jnp.int32),
            edge_weight=jnp.asarray(w_a, jnp.float32),
            edge_delay_steps=jnp.asarray(delay_steps, jnp.int32),
            I_ext_pA=jnp.asarray(i_ext, jnp.float32),
            V0_mV=jnp.zeros((n_tot,), jnp.float32),
        )
        # Keep a clean 200 ms stationary window after transient (subsample 150 neurons: 120 E + 30 I)
        w_start = int(round((dur_ms - 200.0) / dt_ms))
        spk = np.asarray(out["spikes"], dtype=np.float32)[w_start:]
        sel = np.concatenate([np.arange(120), n_e + np.arange(30)])
        t_idx, n_idx = np.where(spk[:, sel] > 0.5)
        save_dict[f"{name}_t_ms"] = t_idx.astype(np.float32) * dt_ms
        save_dict[f"{name}_nid"] = n_idx.astype(np.int32)
        save_dict[f"{name}_rate_hz"] = (np.mean(spk, axis=1) / (dt_ms / 1000.0)).astype(np.float32)

    # Also generate a genuine 1,000-cell (800 E + 200 I) 300 ms Izhikevich E/I raster for Fig. 5F
    cfg_1k = (
        jtfne.configuration()
        .network(n=1000)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="spk", n_contacts=4)
    )
    m_1k = jtfne.construct(cfg_1k)
    sig_1k = m_1k.simulate(jtfne.simulation(duration_ms=300.0, dt_ms=0.5, seed=0))
    spk_1k = np.asarray(sig_1k.get("spk"), dtype=np.float32)
    is_exc_1k = np.array([row.get("cell_type") == "E" for row in m_1k.neuron_table()], dtype=bool)
    ti_1k, ni_1k = np.where(spk_1k[:, ::4] > 0.5)
    save_dict["izh1k_t_ms"] = ti_1k.astype(np.float32) * 0.5
    save_dict["izh1k_nid"] = (ni_1k * 4).astype(np.int32)
    save_dict["izh1k_is_exc"] = is_exc_1k[ni_1k * 4]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **save_dict)


def run_multiseed_flagship(out_json: Path = OUT_MULTISEED) -> dict[str, Any]:
    """Run 5 independent noise realizations for the closed-loop inverse problem."""
    from scripts.replications import flagship_closed_loop as fc

    t0 = time.perf_counter()
    seeds = [42, 43, 44, 45, 46]
    theta_init_pert = np.array([180.0, 0.45, 2.7, 9.75, 0.016], dtype=np.float64)
    with jax.enable_x64():
        static = fc._build_circuit_static()
        eta_true = np.log(fc.THETA_TRUE)
        eta_init = np.log(theta_init_pert)
        train_idx = jnp.asarray(fc.TRAIN_ELEC, dtype=jnp.int32)
        held_idx = jnp.asarray(fc.HELDOUT_ELEC, dtype=jnp.int32)

        @jax.jit
        def obs_base(eta: jax.Array) -> jax.Array:
            tr = fc._forward_trial(jnp.exp(eta), static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"]))
            return tr["phi_tx"][:, train_idx].reshape(-1)

        @jax.jit
        def obs_pert(eta: jax.Array) -> jax.Array:
            tr = fc._forward_trial(jnp.exp(eta), static, static["stim_base_jnp"], static["cal_drive_jnp"])
            return tr["phi_tx"][:, train_idx].reshape(-1)

        @jax.jit
        def obs_hold(eta: jax.Array) -> jax.Array:
            tr = fc._forward_trial(jnp.exp(eta), static, static["stim_hold_jnp"], static["hold_cal_jnp"])
            return tr["phi_tx"][:, held_idx].reshape(-1)

        @jax.jit
        def obs_isopot_base(eta4: jax.Array) -> jax.Array:
            th5 = jnp.array([jnp.exp(eta4[0]), jnp.exp(eta4[1]), jnp.exp(eta4[2]), 1e4, jnp.exp(eta4[3])], dtype=jnp.float64)
            tr = fc._forward_trial(th5, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"]), isopotential=True)
            return tr["phi_tx"][:, train_idx].reshape(-1)

        @jax.jit
        def obs_isopot_pert(eta4: jax.Array) -> jax.Array:
            th5 = jnp.array([jnp.exp(eta4[0]), jnp.exp(eta4[1]), jnp.exp(eta4[2]), 1e4, jnp.exp(eta4[3])], dtype=jnp.float64)
            tr = fc._forward_trial(th5, static, static["stim_base_jnp"], static["cal_drive_jnp"], isopotential=True)
            return tr["phi_tx"][:, train_idx].reshape(-1)

        @jax.jit
        def obs_isopot_hold(eta4: jax.Array) -> jax.Array:
            th5 = jnp.array([jnp.exp(eta4[0]), jnp.exp(eta4[1]), jnp.exp(eta4[2]), 1e4, jnp.exp(eta4[3])], dtype=jnp.float64)
            tr = fc._forward_trial(th5, static, static["stim_hold_jnp"], static["hold_cal_jnp"], isopotential=True)
            return tr["phi_tx"][:, held_idx].reshape(-1)

        y_base_clean = np.asarray(obs_base(jnp.asarray(eta_true)))
        y_pert_clean = np.asarray(obs_pert(jnp.asarray(eta_true)))
        y_hold_clean = np.asarray(obs_hold(jnp.asarray(eta_true)))
        sigma_eps = 0.02 * float(np.std(y_base_clean))

        J_base = np.asarray(jax.jacfwd(obs_base)(jnp.asarray(eta_true))) / sigma_eps
        J_pert = np.asarray(jax.jacfwd(obs_pert)(jnp.asarray(eta_true))) / sigma_eps
        J_multi = np.vstack([J_base, J_pert])
        _, sv_base, _ = np.linalg.svd(J_base, full_matrices=False)
        _, sv_multi, _ = np.linalg.svd(J_multi, full_matrices=False)
        kappa_j_p1 = float(sv_base[0] / sv_base[-1])
        kappa_j_p2 = float(sv_multi[0] / sv_multi[-1])

        bounds_5 = [
            (np.log(20.0), np.log(500.0)),
            (np.log(0.05), np.log(2.0)),
            (np.log(0.5), np.log(8.0)),
            (np.log(1.0), np.log(100.0)),
            (np.log(0.001), np.log(0.048)),
        ]
        bounds_isopot = [bounds_5[0], bounds_5[1], bounds_5[2], bounds_5[4]]
        eta_init_isopot = np.array([eta_init[0], eta_init[1], eta_init[2], eta_init[4]], dtype=np.float64)

        per_seed = []
        for s in seeds:
            rng = np.random.default_rng(s)
            yb_np = y_base_clean + rng.normal(0.0, sigma_eps, size=y_base_clean.shape)
            yp_np = y_pert_clean + rng.normal(0.0, sigma_eps, size=y_pert_clean.shape)
            yb = jnp.asarray(yb_np)
            yp = jnp.asarray(yp_np)

            @jax.jit
            def loss_p1(eta: jax.Array) -> tuple[jax.Array, jax.Array]:
                def _f(e):
                    r = (obs_base(e) - yb) / sigma_eps
                    return 0.5 * jnp.mean(r ** 2)
                return jax.value_and_grad(_f)(eta)

            @jax.jit
            def loss_p2(eta: jax.Array) -> tuple[jax.Array, jax.Array]:
                def _f(e):
                    r1 = (obs_base(e) - yb) / sigma_eps
                    r2 = (obs_pert(e) - yp) / sigma_eps
                    return 0.5 * (jnp.mean(r1 ** 2) + jnp.mean(r2 ** 2))
                return jax.value_and_grad(_f)(eta)

            @jax.jit
            def loss_noeph(eta4: jax.Array) -> tuple[jax.Array, jax.Array]:
                def _f(e4):
                    th5 = jnp.concatenate([jnp.exp(e4), jnp.array([0.0], dtype=jnp.float64)])
                    tr1 = fc._forward_trial(th5, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"]))
                    tr2 = fc._forward_trial(th5, static, static["stim_base_jnp"], static["cal_drive_jnp"])
                    r1 = (tr1["phi_tx"][:, train_idx].reshape(-1) - yb) / sigma_eps
                    r2 = (tr2["phi_tx"][:, train_idx].reshape(-1) - yp) / sigma_eps
                    return 0.5 * (jnp.mean(r1 ** 2) + jnp.mean(r2 ** 2))
                return jax.value_and_grad(_f)(eta4)

            @jax.jit
            def loss_isopot(eta4: jax.Array) -> tuple[jax.Array, jax.Array]:
                def _f(e4):
                    r1 = (obs_isopot_base(e4) - yb) / sigma_eps
                    r2 = (obs_isopot_pert(e4) - yp) / sigma_eps
                    return 0.5 * (jnp.mean(r1 ** 2) + jnp.mean(r2 ** 2))
                return jax.value_and_grad(_f)(eta4)

            eta_p1, _ = fc._fit_lbfgs(loss_p1, eta_init, bounds_5)
            eta_p2, _ = fc._fit_lbfgs(loss_p2, eta_init, bounds_5)
            eta_noeph4, _ = fc._fit_lbfgs(loss_noeph, eta_init[:4], bounds_5[:4])
            eta_iso4, _ = fc._fit_lbfgs(loss_isopot, eta_init_isopot, bounds_isopot)

            th_p1 = np.exp(eta_p1)
            th_p2 = np.exp(eta_p2)
            err_p1 = (np.abs(th_p1 - fc.THETA_TRUE) / fc.THETA_TRUE * 100.0).tolist()
            err_p2 = (np.abs(th_p2 - fc.THETA_TRUE) / fc.THETA_TRUE * 100.0).tolist()

            yb_p1 = np.asarray(obs_base(jnp.asarray(eta_p1)))
            yb_p2 = np.asarray(obs_base(jnp.asarray(eta_p2)))
            th5_noeph = jnp.concatenate([jnp.exp(jnp.asarray(eta_noeph4)), jnp.array([0.0], dtype=jnp.float64)])
            yb_noeph = np.asarray(
                fc._forward_trial(th5_noeph, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"]))["phi_tx"][:, train_idx]
            ).reshape(-1)
            yh_noeph = np.asarray(
                fc._forward_trial(th5_noeph, static, static["stim_hold_jnp"], static["hold_cal_jnp"])["phi_tx"][:, held_idx]
            ).reshape(-1)
            yb_iso = np.asarray(obs_isopot_base(jnp.asarray(eta_iso4)))
            yh_iso = np.asarray(obs_isopot_hold(jnp.asarray(eta_iso4)))

            per_seed.append({
                "seed": s,
                "p1_rel_err_pct": err_p1,
                "p2_rel_err_pct": err_p2,
                "p1_train_obs_nrmse": fc._nrmse(yb_p1, yb_np),
                "p1_train_clean_nrmse": fc._nrmse(yb_p1, y_base_clean),
                "p1_heldout_nrmse": fc._nrmse(np.asarray(obs_hold(jnp.asarray(eta_p1))), y_hold_clean),
                "p2_train_obs_nrmse": fc._nrmse(yb_p2, yb_np),
                "p2_train_clean_nrmse": fc._nrmse(yb_p2, y_base_clean),
                "p2_heldout_nrmse": fc._nrmse(np.asarray(obs_hold(jnp.asarray(eta_p2))), y_hold_clean),
                "noeph_p2_train_obs_nrmse": fc._nrmse(yb_noeph, yb_np),
                "noeph_p2_train_clean_nrmse": fc._nrmse(yb_noeph, y_base_clean),
                "noeph_p2_heldout_nrmse": fc._nrmse(yh_noeph, y_hold_clean),
                "isopot_p2_train_obs_nrmse": fc._nrmse(yb_iso, yb_np),
                "isopot_p2_train_clean_nrmse": fc._nrmse(yb_iso, y_base_clean),
                "isopot_p2_heldout_nrmse": fc._nrmse(yh_iso, y_hold_clean),
            })

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        return {
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
        }

    p1_arr = np.array([r["p1_rel_err_pct"] for r in per_seed])
    p2_arr = np.array([r["p2_rel_err_pct"] for r in per_seed])
    model_summary = {
        m: {
            "train_obs_nrmse": _stats([r[f"{m}_train_obs_nrmse"] for r in per_seed]),
            "train_clean_nrmse": _stats([r[f"{m}_train_clean_nrmse"] for r in per_seed]),
            "heldout_nrmse": _stats([r[f"{m}_heldout_nrmse"] for r in per_seed]),
        }
        for m in ("p2", "p1", "noeph_p2", "isopot_p2")
    }
    out = {
        "schema": "jaxfne.flagship_multiseed.v2",
        "jaxfne_version": jtfne.__version__,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "theta_true": fc.THETA_TRUE.tolist(),
        "theta_init": theta_init_pert.tolist(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "kappa_jw_p1": kappa_j_p1,
        "kappa_fisher_p1": kappa_j_p1 ** 2,
        "kappa_jw_p2": kappa_j_p2,
        "kappa_fisher_p2": kappa_j_p2 ** 2,
        "p1_err_median_pct": np.median(p1_arr, axis=0).tolist(),
        "p1_err_min_pct": p1_arr.min(axis=0).tolist(),
        "p1_err_max_pct": p1_arr.max(axis=0).tolist(),
        "p1_err_mean_pct": p1_arr.mean(axis=0).tolist(),
        "p1_err_sd_pct": p1_arr.std(axis=0, ddof=1).tolist(),
        "p2_err_median_pct": np.median(p2_arr, axis=0).tolist(),
        "p2_err_min_pct": p2_arr.min(axis=0).tolist(),
        "p2_err_max_pct": p2_arr.max(axis=0).tolist(),
        "p2_err_mean_pct": p2_arr.mean(axis=0).tolist(),
        "p2_err_sd_pct": p2_arr.std(axis=0, ddof=1).tolist(),
        "p2_err_max_overall_pct": float(p2_arr.max()),
        "models": model_summary,
        "per_seed": per_seed,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples-only", action="store_true", help="Run only the 6 standalone worked examples (default).")
    parser.add_argument("--all", action="store_true", help="Also generate Brunel rasters and run 5-seed flagship analysis (requires repo root).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON/NPZ artifacts.")
    args = parser.parse_args()

    out_summary = args.out_dir / "worked_examples_summary.json"
    out_brunel = args.out_dir / "brunel_rasters.npz"
    out_multiseed = args.out_dir / "flagship_multiseed.json"

    summary = {
        "jaxfne_version": str(jtfne.__version__),
        "ex1_single_neuron": example_1_single_neuron(),
        "ex2_dendritic": example_2_dendritic_integration(),
        "ex3_network": example_3_network_dynamics(),
        "ex4_fields": example_4_extracellular_fields(),
        "ex5_estimation": example_5_parameter_estimation(),
        "ex6_continuous_pipeline": example_6_continuous_source_to_field(),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"jaxfne={jtfne.__version__} | 6 worked examples OK")

    if args.all and not args.examples_only:
        generate_brunel_rasters(out_brunel)
        print(f"Brunel 4-regime rasters saved: {out_brunel}")
        ms = run_multiseed_flagship(out_multiseed)
        print(
            f"5-seed flagship OK in {ms['wall_s']}s | "
            f"max P2 err={ms['p2_err_max_overall_pct']:.3f}% | "
            f"kappa(Jw): {ms['kappa_jw_p1']:.2e} -> {ms['kappa_jw_p2']:.2f} | "
            f"kappa(I): {ms['kappa_fisher_p1']:.2e} -> {ms['kappa_fisher_p2']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
