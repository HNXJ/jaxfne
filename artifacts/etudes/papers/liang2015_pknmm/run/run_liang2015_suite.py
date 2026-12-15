"""Reproducible GPU/CPU replication suite for Liang et al. (2015) PK-NMM."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.liang2015_pknmm.liang2015_api import (  # noqa: E402
    VOLUNTEERS,
    LiangConfig,
    simulate_liang_cohort_batch,
    simulate_liang_pknmm,
    simulate_subject_pk,
    sliding_pe_and_sfs,
)


def _epoch_psd(seeg: np.ndarray, t_s: np.ndarray, t_center: float, fs: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    half = 5.0
    mask = (t_s >= t_center - half) & (t_s < t_center + half)
    x = seeg[mask]
    if len(x) < 16:
        return np.array([1.0]), np.array([0.0])
    x0 = x - np.mean(x)
    fft = np.fft.rfft(x0)
    freqs = np.fft.rfftfreq(len(x0), d=1.0 / fs)
    psd = (np.abs(fft) ** 2) / (len(x0) * fs)
    return freqs, psd


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compare L0_smax11 (literal Table A 1.1) vs L0_smax10 (1.0) on Subject #1
    s1_11 = simulate_liang_pknmm(LiangConfig(lineage="L0_smax11", seed=0), 1)
    s1_10 = simulate_liang_pknmm(LiangConfig(lineage="L0_smax10", seed=0), 1)
    m_11 = sliding_pe_and_sfs(s1_11["seeg"])
    m_10 = sliding_pe_and_sfs(s1_10["seeg"])
    print(
        f"Subject #1 lineage check: smax11 he0=[{s1_11['he_0'].min():.2f}, {s1_11['he_0'].max():.2f}] PE_min={m_11['pe'].min():.3f} | "
        f"smax10 he0=[{s1_10['he_0'].min():.2f}, {s1_10['he_0'].max():.2f}] PE_min={m_10['pe'].min():.3f}",
        flush=True,
    )

    # 2. Run all 9 volunteers under literal L0_smax11 in one vmapped GPU launch
    cfg = LiangConfig(lineage="L0_smax11", seed=0)
    cohort = simulate_liang_cohort_batch(cfg)
    subj_results = {}
    pe_con, pe_unc, pe_rec = [], [], []
    norm_curves = []
    t_norm_grid = np.linspace(0.0, 2.0, 201)

    for sid in sorted(VOLUNTEERS):
        res = cohort[sid]
        met = sliding_pe_and_sfs(res["seeg"], bandpass_hz=(0.5, 47.0))
        sub = res["subject"]
        t_loc = float(sub["t_loc_s"])
        t_roc = float(sub["t_roc_s"])
        t_m = met["t_s"]

        c_mask = t_m < max(15.0, float(sub["t_obj_s"]))
        u_end = float(sub["t_num_s"]) if sub["t_num_s"] is not None else t_roc
        u_mask = (t_m >= t_loc) & (t_m <= u_end)
        r_mask = t_m >= (t_roc - 10.0)

        pe_c = float(np.median(met["pe"][c_mask])) if np.any(c_mask) else float(met["pe"][0])
        pe_u = float(np.median(met["pe"][u_mask])) if np.any(u_mask) else float(np.min(met["pe"]))
        pe_r = float(np.median(met["pe"][r_mask])) if np.any(r_mask) else float(met["pe"][-1])
        pe_con.append(pe_c)
        pe_unc.append(pe_u)
        pe_rec.append(pe_r)

        sfs_lit_c = float(np.median(met["sfs_literal_eq9"][c_mask]))
        sfs_lit_u = float(np.median(met["sfs_literal_eq9"][u_mask]))
        sfs_std_c = float(np.median(met["sfs_standard_rampil"][c_mask]))
        sfs_std_u = float(np.median(met["sfs_standard_rampil"][u_mask]))

        norm_curves.append(np.interp(t_norm_grid, res["t_s"] / t_loc, res["lambda_t"]))
        subj_results[str(sid)] = {
            "ce_peak_ug_ml": float(np.max(res["c_eff"])),
            "lambda_peak": float(np.max(res["lambda_t"])),
            "he0_range_mV": [float(np.min(res["he_0"])), float(np.max(res["he_0"]))],
            "pe_conscious": pe_c,
            "pe_unconscious": pe_u,
            "pe_recovery": pe_r,
            "sfs_lit_conscious": sfs_lit_c,
            "sfs_lit_unconscious": sfs_lit_u,
            "sfs_std_conscious": sfs_std_c,
            "sfs_std_unconscious": sfs_std_u,
        }
        print(
            f"Subj #{sid}: Ce_max={np.max(res['c_eff']):.2f}, PE C/U/R={pe_c:.3f}/{pe_u:.3f}/{pe_r:.3f}, "
            f"SFS_lit C->U={sfs_lit_c:.3f}->{sfs_lit_u:.3f}",
            flush=True,
        )

    # 3. Fig. 9: Weight sensitivity (60, 80, 100, 120 kg)
    wt_curves = {}
    for w in (60.0, 80.0, 100.0, 120.0):
        pk_w = simulate_subject_pk(sex="M", age=35.0, weight=w, height=178.0, t_loc_s=300.0, t_end_s=500.0, dt_s=0.1)
        wt_curves[str(int(w))] = {
            "ce_max": float(np.max(pk_w["c_eff"])),
            "lam_max": float(np.max(pk_w["lambda_t"])),
            "t_s": pk_w["t_s"][::50].tolist(),
            "c_eff": pk_w["c_eff"][::50].tolist(),
            "lambda_t": pk_w["lambda_t"][::50].tolist(),
        }

    # 4. Fig. 6 PSD for Subject #1 across states I, II, III
    f1, p_con = _epoch_psd(s1_11["seeg"], s1_11["t_s"], 30.0)
    _, p_unc = _epoch_psd(s1_11["seeg"], s1_11["t_s"], 320.0)
    _, p_rec = _epoch_psd(s1_11["seeg"], s1_11["t_s"], 480.0)

    receipts = {
        "schema_version": "jaxfne.liang2015_receipts.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "lineage_comparison_subj1": {
            "L0_smax11_he0": [float(s1_11["he_0"].min()), float(s1_11["he_0"].max())],
            "L0_smax11_pe_min": float(m_11["pe"].min()),
            "L0_smax10_he0": [float(s1_10["he_0"].min()), float(s1_10["he_0"].max())],
            "L0_smax10_pe_min": float(m_10["pe"].min()),
        },
        "cohort_pe_medians": {
            "reproduced_sEEG": {
                "conscious": float(np.median(pe_con)),
                "unconscious": float(np.median(pe_unc)),
                "recovery": float(np.median(pe_rec)),
            },
            "published_sEEG_ref": {"conscious": 0.93, "unconscious": 0.80, "recovery": 0.89},
        },
        "subjects": subj_results,
        "weight_sensitivity_max_lambda_spread": float(max(v["lam_max"] for v in wt_curves.values()) - min(v["lam_max"] for v in wt_curves.values())),
    }
    (out_dir / "liang2015_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")

    # Figures
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.4), sharex=True)
    axes[0].plot(s1_11["t_s"], s1_11["c_eff"], "b-", label="C_eff(t) (ug/mL)")
    ax0r = axes[0].twinx()
    ax0r.plot(s1_11["t_s"], s1_11["lambda_t"], "r--", label="lambda(t) = rC_eff(t)")
    axes[0].axvline(283.0, color="0.4", ls=":", label="LoC (syringe-drop)")
    axes[0].set_title("A. Subject #1 Schnider (1998) PK & Normalized GABA_A Scale lambda(t)")
    axes[0].set_ylabel("C_eff (ug/mL)")
    ax0r.set_ylabel("lambda(t)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot(s1_11["t_s"][::10], s1_11["he_0"][::10], "k-", label="h_e^0(t)")
    axes[1].plot(s1_11["t_s"][::10], s1_11["he"][::10], "g-", alpha=0.5, lw=0.7, label="h_e(t)")
    axes[1].set_title("B. Stationary Potential h_e^0(t) & Cortical NMM Trajectory h_e(t)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Membrane potential (mV)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_liang_pk_seeg.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(m_11["t_s"], m_11["pe"], "b-", label="sEEG PE (m=6, tau=1)")
    axes[0].axvline(283.0, color="0.4", ls=":", label="LoC (283 s)")
    axes[0].axvline(475.0, color="0.2", ls="--", label="RoC (475 s)")
    axes[0].set_title("A. Fig. 7: Subject #1 Permutation Entropy")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("PE")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].boxplot([pe_con, pe_unc, pe_rec], tick_labels=["Conscious", "Unconscious", "Recovery"])
    axes[1].set_title("B. Fig. 8: 9-Subject sEEG PE Distribution")
    axes[1].set_ylabel("Normalized PE")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_liang_pe_sfs.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    fmask = (f1 >= 0.5) & (f1 <= 45.0)
    axes[0].semilogy(f1[fmask], np.maximum(1e-12, p_con[fmask]), "b-", label="I. Conscious")
    axes[0].semilogy(f1[fmask], np.maximum(1e-12, p_unc[fmask]), "r-", label="II. Unconscious")
    axes[0].semilogy(f1[fmask], np.maximum(1e-12, p_rec[fmask]), "g--", label="III. Recovery")
    axes[0].set_title("A. Fig. 6: NMM sEEG PSD (No Sharp Alpha Peak)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (mV^2/Hz)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    for w_k, v in wt_curves.items():
        axes[1].plot(v["t_s"], v["lambda_t"], label=f"{w_k} kg (max={v['lam_max']:.2f})")
    axes[1].set_title("B. Fig. 9: Weight-Invariant rC_eff(t) Collapse")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("rC_eff(t)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_liang_norm_psd.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Completed Liang 2015 suite in {receipts['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
