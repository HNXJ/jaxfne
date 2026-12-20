"""Reproducible GPU/CPU suite for Milestone B3: Macaque Propofol Multiscale Programme."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jaxfne as jtfne  # noqa: E402

assert "site-packages" not in jtfne.__file__, "P-025: imported jaxfne from site-packages instead of repo root"
from artifacts.etudes.papers.propofol_macaque_multiscale.multiscale_propofol_api import (  # noqa: E402
    VALID_ABLATIONS,
    MacaqueMultiscaleConfig,
    compute_nhp_calibration_and_identifiability,
    eisen_infusion_schedule_mg_per_s,
    make_macaque_pk_params,
    simulate_macaque_multiscale,
    summarize_epoch_biomarkers,
)

jms = jtfne.multiscale


def _simulate_realtime_pk_90min(weight_kg: float, load_rate: float, maint_rate: float) -> dict[str, Any]:
    """Simulate real-time 90-minute Eisen et al. (2024) PK trajectory (0-30 load, 30-60 maint, 60-90 recovery)."""
    import jax
    import jax.numpy as jnp

    pk_p = make_macaque_pk_params(weight_kg=weight_kg)
    dt_s = 5.0
    n_steps = int(round(90.0 * 60.0 / dt_s))
    t_min = np.arange(n_steps, dtype=np.float64) * (dt_s / 60.0)
    inf_mg_s = eisen_infusion_schedule_mg_per_s(
        t_min, weight_kg=weight_kg, load_mg_kg_min=load_rate, maint_mg_kg_min=maint_rate, recovery_after_min=60.0
    )

    def _step(st, inp):
        return jms.step_compartment_pk(st, inp, dt_s, pk_p)

    _, ce_tr = jax.lax.scan(_step, jnp.zeros((4,), dtype=jnp.float64), jnp.asarray(inf_mg_s, dtype=jnp.float64))
    ce_np = np.asarray(ce_tr)
    return {
        "t_min": t_min.tolist(),
        "ce_ug_ml": ce_np.tolist(),
        "ce_30min": float(ce_np[int(round(30.0 * 60.0 / dt_s))]),
        "ce_60min": float(ce_np[int(round(60.0 * 60.0 / dt_s))]),
        "ce_90min": float(ce_np[-1]),
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 5-model ablation across Awake (ce=0) and LOC (ce=3.4 ug/mL)
    ablation_rows: dict[str, Any] = {}
    for abl in VALID_ABLATIONS:
        cfg = MacaqueMultiscaleConfig(ablation=abl, n_tc=20, n_re=20)
        sim_aw = simulate_macaque_multiscale(cfg, n_macro_steps=2000, fixed_ce_ug_ml=0.0)
        sim_loc = simulate_macaque_multiscale(cfg, n_macro_steps=2000, fixed_ce_ug_ml=3.4)
        bm_aw = summarize_epoch_biomarkers(sim_aw, transient_ms=500)
        bm_loc = summarize_epoch_biomarkers(sim_loc, transient_ms=500)
        ablation_rows[abl] = {
            "awake": bm_aw,
            "loc": bm_loc,
            "tau_ratio_loc_vs_awake": bm_loc["var1_tau_s"] / max(1e-6, bm_aw["var1_tau_s"]),
            "alpha_ratio_loc_vs_awake": bm_loc["eeg_alpha_power"] / max(1e-30, bm_aw["eeg_alpha_power"]),
            "fef_stg_corr_delta_pct": 100.0
            * (abs(bm_loc["fef_stg_corr"]) - abs(bm_aw["fef_stg_corr"]))
            / max(1e-6, abs(bm_aw["fef_stg_corr"])),
        }
        print(
            f"{abl}: rate {bm_aw['cort_rate_hz']:.2f}->{bm_loc['cort_rate_hz']:.2f} Hz, "
            f"TC_peak={bm_loc['tc_alpha_peak_hz']:.1f} Hz, tau_ratio={ablation_rows[abl]['tau_ratio_loc_vs_awake']:.2f}x",
            flush=True,
        )

    # 2. NHP1 calibration, FIM identifiability & held-out NHP2 prediction
    cfg_m5 = MacaqueMultiscaleConfig(ablation="M5_bidirectional", n_tc=20, n_re=20)
    theta_nom = {
        "ec50_ug_ml": cfg_m5.ec50_ug_ml,
        "tc_to_cort_gain": cfg_m5.tc_to_cort_gain,
        "cort_to_tc_gain": cfg_m5.cort_to_tc_gain,
        "nmm_lambda_max_add": cfg_m5.nmm_lambda_max_add,
    }
    cal = compute_nhp_calibration_and_identifiability(cfg_m5, theta_nom, n_macro_steps=2000)
    print(f"Sensitivity: cond(J_w)={cal['cond_j_whitened']:.2f}, svals={[round(x, 3) for x in cal['singular_values']]}", flush=True)

    # 2b. Matched-DC control for M5 cortical feedback (~0.059 uA/cm^2 at LOC -> i_app_tc_base=0.309)
    cfg_m4_dc = MacaqueMultiscaleConfig(ablation="M4_unidirectional", n_tc=20, n_re=20, i_app_tc_base=0.309)
    sim_m4_dc = simulate_macaque_multiscale(cfg_m4_dc, n_macro_steps=2000, fixed_ce_ug_ml=3.4)
    bm_m4_dc = summarize_epoch_biomarkers(sim_m4_dc, transient_ms=500)
    print(f"M4_matched_dc (i_app=0.309): TC_peak={bm_m4_dc['tc_alpha_peak_hz']:.1f} Hz, alpha_frac={bm_m4_dc['tc_alpha_frac']:.3f}", flush=True)

    # 3. Real-time 90-min Eisen NHP1 & NHP2 PK + time-compressed continuous IV induction-recovery trajectory
    pk_nhp1_90m = _simulate_realtime_pk_90min(6.6, 0.58, 0.32)
    pk_nhp2_90m = _simulate_realtime_pk_90min(13.0, 0.285, 0.075)

    # 12 s continuous micro-macro IV trajectory (0-2s awake, 2-6s loading, 6-8s maint, 8-12s recovery)
    n_cont = 12000
    t_cont_s = np.arange(n_cont, dtype=np.float64) * 1e-3
    # Compressed PK time_scale=450x so 12s maps 90 min of PK evolution continuously alongside 0.01ms TC dynamics
    inf_cont = np.where(t_cont_s < 2.0, 0.0, np.where(t_cont_s < 5.5, 0.08, np.where(t_cont_s < 8.0, 0.035, 0.0)))
    cfg_cont = MacaqueMultiscaleConfig(ablation="M5_bidirectional", n_tc=20, n_re=20, pk_time_scale=450.0)
    sim_cont = simulate_macaque_multiscale(cfg_cont, n_macro_steps=n_cont, infusion_mg_per_s=inf_cont, weight_kg=6.6)

    # 3b. Q3 Quasi-static 5-point M5 check vs 450x rapid-sweep ascending/descending rates
    ce_qs = [0.0, 2.0, 4.0, 8.0, 12.0]
    qs_rates = []
    for ce_val in ce_qs:
        sim_q = simulate_macaque_multiscale(cfg_m5, n_macro_steps=1000, fixed_ce_ug_ml=ce_val)
        qs_rates.append(float(np.mean(sim_q["cort_rate_hz"][500:])))

    cont_rate = np.mean(sim_cont["cort_rate_hz"], axis=1)
    ce_tr = sim_cont["ce_ug_ml"]
    idx_peak = int(np.argmax(ce_tr))
    asc_lags, desc_lags = [], []
    for ce_val, r_qs in zip(ce_qs, qs_rates):
        if ce_val == 0.0:
            asc_lags.append(abs(float(np.mean(cont_rate[500:2000])) - r_qs))
            desc_lags.append(abs(float(np.mean(cont_rate[10500:12000])) - r_qs))
        else:
            i_asc = int(np.argmin(np.abs(ce_tr[: idx_peak + 1] - ce_val)))
            i_desc = idx_peak + int(np.argmin(np.abs(ce_tr[idx_peak:] - ce_val)))
            asc_lags.append(abs(float(np.mean(cont_rate[max(0, i_asc - 50) : i_asc + 50])) - r_qs))
            desc_lags.append(abs(float(np.mean(cont_rate[max(0, i_desc - 50) : i_desc + 50])) - r_qs))

    compression_qual = {
        "ce_grid_ug_ml": ce_qs,
        "quasistatic_cort_rate_hz": qs_rates,
        "max_abs_ascending_lag_hz": float(max(asc_lags)),
        "max_abs_descending_lag_hz": float(max(desc_lags)),
        "qualification": (
            "Non-adiabatic rapid-sweep visualization (pk_time_scale=450.0 compresses tau_PK/tau_neural by 450x); "
            "not equivalent to real-time 90-min induction-recovery."
        ),
    }

    # 4. dt convergence check on M5 (dt_tc=0.01 vs 0.005 ms)
    cfg_fine = MacaqueMultiscaleConfig(ablation="M5_bidirectional", n_tc=10, n_re=10, dt_tc_ms=0.005)
    cfg_coarse = MacaqueMultiscaleConfig(ablation="M5_bidirectional", n_tc=10, n_re=10, dt_tc_ms=0.01)
    sim_c = simulate_macaque_multiscale(cfg_coarse, n_macro_steps=1000, fixed_ce_ug_ml=3.4)
    sim_f = simulate_macaque_multiscale(cfg_fine, n_macro_steps=1000, fixed_ce_ug_ml=3.4)
    bm_c = summarize_epoch_biomarkers(sim_c, transient_ms=300)
    bm_f = summarize_epoch_biomarkers(sim_f, transient_ms=300)

    receipts = {
        "schema_version": "jaxfne.propofol_macaque_receipts.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "disclaimers": {
            "clinical_protocol_optimization": "Exploratory computational modeling only; no clinical dosing optimization claimed.",
            "monkey_to_human_translation": "Macaque parameters and allometric PK approximation are not validated for human clinical translation.",
            "preserved_negative_results": [
                "Oddball high-gamma shift (82 -> 40 Hz, Xiong 2024) is not reproduced without explicit stimulus-oddball circuitry.",
                "Literal Liang (2015) S1 Eq. 11-22 adiabatic NMM alone keeps PE flat (~0.93) without thalamocortical alpha.",
            ],
        },
        "five_model_ablation": ablation_rows,
        "calibration_and_identifiability": cal,
        "eisen_90min_pk": {
            "nhp1": {"ce_30min": pk_nhp1_90m["ce_30min"], "ce_60min": pk_nhp1_90m["ce_60min"], "ce_90min": pk_nhp1_90m["ce_90min"]},
            "nhp2": {"ce_30min": pk_nhp2_90m["ce_30min"], "ce_60min": pk_nhp2_90m["ce_60min"], "ce_90min": pk_nhp2_90m["ce_90min"]},
        },
        "continuous_iv_summary": {
            "awake_rate_hz": float(np.mean(sim_cont["cort_rate_hz"][500:2000])),
            "loc_rate_hz": float(np.mean(sim_cont["cort_rate_hz"][6000:8000])),
            "recovery_rate_hz": float(np.mean(sim_cont["cort_rate_hz"][10500:12000])),
            "ce_peak_ug_ml": float(np.max(sim_cont["ce_ug_ml"])),
            "pk_time_scale_compression": 450.0,
            "compression_qualification": compression_qual,
        },
        "dt_convergence_m5": {
            "dt_0.01_cort_rate_hz": bm_c["cort_rate_hz"],
            "dt_0.005_cort_rate_hz": bm_f["cort_rate_hz"],
            "dt_0.01_tc_rate_hz": bm_c["tc_rate_hz"],
            "dt_0.005_tc_rate_hz": bm_f["tc_rate_hz"],
            "dt_0.01_tc_peak_hz": bm_c["tc_alpha_peak_hz"],
            "dt_0.005_tc_peak_hz": bm_f["tc_alpha_peak_hz"],
            "dt_0.01_tau_s": bm_c["var1_tau_s"],
            "dt_0.005_tau_s": bm_f["var1_tau_s"],
        },
        "m4_matched_dc_control": bm_m4_dc,
    }
    (out_dir / "propofol_macaque_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")

    # Figures (4 PDFs)
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    # Fig 1: 5-model ablation
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    names = [a.replace("_", "\n") for a in VALID_ABLATIONS]
    x = np.arange(len(VALID_ABLATIONS))
    axes[0].bar(x - 0.18, [ablation_rows[a]["awake"]["cort_rate_hz"] for a in VALID_ABLATIONS], 0.35, label="Awake")
    axes[0].bar(x + 0.18, [ablation_rows[a]["loc"]["cort_rate_hz"] for a in VALID_ABLATIONS], 0.35, label="LOC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=7.5)
    axes[0].set_ylabel("Cortical Rate (Hz)")
    axes[0].set_title("A. Firing Rate Suppression (M1-M5)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    tc_peaks_plot = [
        ablation_rows[a]["loc"]["tc_alpha_peak_hz"] if a in ("M1_tc_only", "M4_unidirectional", "M5_bidirectional") else 0.0
        for a in VALID_ABLATIONS
    ]
    axes[1].bar(x, tc_peaks_plot, color="tab:purple")
    axes[1].axhspan(8.0, 13.0, color="0.85", alpha=0.5, label="8-13 Hz alpha")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=7.5)
    axes[1].set_ylabel("TC Peak Freq (Hz)")
    axes[1].set_title("B. Regime-Specific TC Alpha Shift (M5)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].bar(x, [ablation_rows[a]["tau_ratio_loc_vs_awake"] for a in VALID_ABLATIONS], color="tab:orange")
    axes[2].axhline(2.0, color="k", ls="--", label="Eisen 2024 ~2.0x")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, fontsize=7.5)
    axes[2].set_ylabel("VAR(1) tau_LOC / tau_Awake")
    axes[2].set_title("C. Stability Timescale Ratio")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_5model_ablation.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Calibration & Identifiability
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].semilogy(np.arange(1, len(cal["singular_values"]) + 1), cal["singular_values"], "bo-", lw=2)
    axes[0].set_xticks(np.arange(1, len(cal["singular_values"]) + 1))
    axes[0].set_xlabel("Singular Mode Index")
    axes[0].set_ylabel("Whitened Log-Sensitivity Singular Value")
    axes[0].set_title(f"A. Sensitivity Spectrum (cond(J_w) = {cal['cond_j_whitened']:.1f})")
    axes[0].grid(alpha=0.25)

    idx_b = np.arange(3)
    lbls = ["Rate (Hz)", "tau ratio", "log10 SW"]
    targs = [t if t is not None else 0.0 for t in cal["nhp1_targets"]]
    axes[1].bar(idx_b[:2] - 0.25, targs[:2], 0.25, label="Published Benchmark")
    axes[1].bar(idx_b, cal["nhp1_loc_vector"], 0.25, label="NHP1 Nominal Eval")
    axes[1].bar(idx_b + 0.25, cal["nhp2_heldout_vector"], 0.25, label="NHP2 Benchmark")
    axes[1].set_xticks(idx_b)
    axes[1].set_xticklabels(lbls, fontsize=8)
    axes[1].set_title("B. NHP1 Nominal Eval & NHP2 Benchmark")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_macaque_calibration_identifiability.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Continuous IV induction-recovery + 90-min Eisen PK
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.5))
    axes[0].plot(pk_nhp1_90m["t_min"], pk_nhp1_90m["ce_ug_ml"], "b-", label="NHP1 (0.58/0.32)")
    axes[0].plot(pk_nhp2_90m["t_min"], pk_nhp2_90m["ce_ug_ml"], "g--", label="NHP2 (0.285/0.075)")
    axes[0].set_ylabel("C_eff (ug/mL)")
    axes[0].set_xlabel("Real Time (min)")
    axes[0].set_title("A. Eisen et al. (2024) 90-min PK Profiles (Allometric Approx.)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(t_cont_s, sim_cont["ce_ug_ml"], "r-", lw=1.5, label="C_eff (compressed 450x)")
    axes[1].set_ylabel("C_eff (ug/mL)")
    axes[1].set_title("B. Continuous IV Propofol Induction -> Maintenance -> Recovery (M5)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].plot(t_cont_s, np.mean(sim_cont["cort_rate_hz"], axis=1), "k-", lw=1.0, label="Cortical Rate (Hz)")
    axes[2].set_ylabel("Rate (Hz)")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_continuous_iv_induction_recovery.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Multiscale EEG & CSD provenance
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    sl = slice(6000, 7500)
    axes[0].plot(t_cont_s[sl], sim_cont["eeg_v"][sl, 0] * 1e6, "k-", lw=0.8, label="Total EEG (uV)")
    axes[0].plot(t_cont_s[sl], sim_cont["eeg_phys_v"][sl, 0] * 1e6, "b--", lw=0.8, label="Physical TC Dipole (uV)")
    axes[0].set_title("A. Multiscale EEG Provenance during LOC")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Potential (uV)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    psd_aw = jms.onesided_psd_and_bandpower(sim_cont["eeg_v"][500:2000, 0], 1e-3, 0.5, 40.0)
    psd_loc = jms.onesided_psd_and_bandpower(sim_cont["eeg_v"][6000:7500, 0], 1e-3, 0.5, 40.0)
    f = np.asarray(psd_aw["freqs_hz"])
    mask = (f >= 0.5) & (f <= 35.0)
    axes[1].semilogy(f[mask], np.asarray(psd_aw["psd_per_hz"])[mask], "0.5", label="Awake")
    axes[1].semilogy(f[mask], np.asarray(psd_loc["psd_per_hz"])[mask], "r-", label="Propofol LOC")
    axes[1].set_title("B. Multiscale EEG PSD (Awake vs LOC)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD (V^2/Hz)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_laminar_csd_eeg_pac.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Completed Macaque Propofol Multiscale suite in {receipts['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
