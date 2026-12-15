"""Reproducible GPU/CPU replication suite for Soplata et al. (2017)."""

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

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.soplata2017.soplata2017_api import (  # noqa: E402
    SoplataConfig,
    compute_peak_alpha_metrics,
    compute_swo_drive_pac,
    compute_tort_pac,
    simulate_soplata_batch,
    simulate_soplata_network,
)


def _classify_regime(v_tr: np.ndarray, transient_ms: int = 1000) -> dict[str, float | str]:
    x = v_tr[transient_ms:]
    amp = float(np.max(x) - np.min(x))
    m = compute_peak_alpha_metrics(v_tr, transient_s=transient_ms * 1e-3)
    if amp < 5.0:
        label = "silent_hyp" if float(np.mean(x)) < -75.0 else "silent_dep"
    elif 8.0 <= m["peak_hz"] <= 13.5 and m["alpha_power"] > 20.0:
        label = "sustained_alpha"
    else:
        label = "sub_alpha_or_spindle"
    return {"label": label, "peak_hz": m["peak_hz"], "alpha_power": m["alpha_power"], "v_ptp": amp}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_l0 = SoplataConfig(n_tc=50, n_re=50, lineage="L0_literal")
    cfg_l1 = SoplataConfig(n_tc=50, n_re=50, lineage="L1_clean")

    # 1. Fig. 2 & Fig. 6: spm = 1..8 at gH=0.0032, Iapp=0.3 (6000 ms)
    spms = np.arange(1.0, 9.0, 1.0)
    b_fig6 = simulate_soplata_batch(
        cfg_l0,
        spm_vec=spms,
        g_h_vec=np.full(8, 0.0032),
        i_app_vec=np.full(8, 0.3),
        total_ms=6000.0,
    )
    b_fig6_l1 = simulate_soplata_batch(
        cfg_l1,
        spm_vec=spms,
        g_h_vec=np.full(8, 0.0032),
        i_app_vec=np.full(8, 0.3),
        total_ms=6000.0,
    )
    fig6_rows = []
    for k, spm in enumerate(spms):
        m0 = compute_peak_alpha_metrics(b_fig6["v_tc_0_batch"][k], transient_s=1.0)
        m1 = compute_peak_alpha_metrics(b_fig6_l1["v_tc_0_batch"][k], transient_s=1.0)
        fig6_rows.append(
            {
                "spm": float(spm),
                "L0_peak_hz": m0["peak_hz"],
                "L0_alpha_power": m0["alpha_power"],
                "L1_peak_hz": m1["peak_hz"],
                "L1_alpha_power": m1["alpha_power"],
            }
        )
    print("Fig. 6 spm=1..8 L0 peaks:", [r["L0_peak_hz"] for r in fig6_rows], flush=True)

    # 2. Fig. 3-4: (gH, Iapp) planes at spm = 1, 2, 3 (9 x 11 grid = 99 pts per plane)
    gh_grid = np.geomspace(0.0005, 0.1, 9)
    iapp_grid = np.linspace(-0.6, 0.8, 11)
    gh_mesh, iapp_mesh = np.meshgrid(gh_grid, iapp_grid, indexing="ij")
    gh_flat = gh_mesh.ravel()
    iapp_flat = iapp_mesh.ravel()
    planes: dict[str, Any] = {}
    for spm in (1.0, 2.0, 3.0):
        bp = simulate_soplata_batch(
            cfg_l0,
            spm_vec=np.full(len(gh_flat), spm),
            g_h_vec=gh_flat,
            i_app_vec=iapp_flat,
            total_ms=4000.0,
        )
        cls_list = [_classify_regime(bp["v_tc_0_batch"][idx]) for idx in range(len(gh_flat))]
        n_alpha = sum(1 for c in cls_list if c["label"] == "sustained_alpha")
        max_gh_alpha = max((float(gh_flat[idx]) for idx, c in enumerate(cls_list) if c["label"] == "sustained_alpha"), default=0.0)
        planes[f"spm_{int(spm)}"] = {
            "n_sustained_alpha": n_alpha,
            "frac_sustained_alpha": n_alpha / float(len(gh_flat)),
            "max_gh_with_alpha": max_gh_alpha,
            "alpha_power_grid": np.array([c["alpha_power"] for c in cls_list]).reshape(len(gh_grid), len(iapp_grid)).tolist(),
            "label_grid": np.array([c["label"] for c in cls_list]).reshape(len(gh_grid), len(iapp_grid)).tolist(),
        }
        print(f"Plane spm={spm:.0f}: sustained_alpha={n_alpha}/{len(gh_flat)}, max_gH={max_gh_alpha:.4f}", flush=True)

    # 3. Fig. 5: Spindle waning (spm=1) vs sustained alpha (spm=3) at gH=0.0032, Iapp=0.1 (8000 ms)
    b_fig5 = simulate_soplata_batch(
        cfg_l0,
        spm_vec=np.array([1.0, 3.0]),
        g_h_vec=np.array([0.0032, 0.0032]),
        i_app_vec=np.array([0.1, 0.1]),
        total_ms=8000.0,
    )
    m_f5_base_early = compute_peak_alpha_metrics(b_fig5["v_tc_0_batch"][0][:4000], transient_s=0.5)
    m_f5_base_late = compute_peak_alpha_metrics(b_fig5["v_tc_0_batch"][0][4000:], transient_s=0.0)
    m_f5_prop_late = compute_peak_alpha_metrics(b_fig5["v_tc_0_batch"][1][4000:], transient_s=0.0)

    # 4. Fig. 7-8: 11 s triple-switch PAC
    n_ms = 11000
    t_idx = np.arange(n_ms)
    spm_s = np.where(t_idx < 1000, 1.0, np.where(t_idx < 6000, 2.0, 3.0))
    gh_s = np.where(t_idx < 1000, 0.01, np.where(t_idx < 6000, 0.003, 0.0018))
    itc_s = np.where(t_idx < 1000, 0.7, np.where(t_idx < 6000, 0.0, -0.3))
    ire_s = np.where(t_idx < 1000, 0.7, np.where(t_idx < 6000, 0.2, -0.3))
    res_ts = simulate_soplata_network(
        cfg_l0,
        total_ms=11000.0,
        spm_schedule=spm_s,
        g_h_schedule=gh_s,
        i_app_tc_schedule=itc_s,
        i_app_re_schedule=ire_s,
        use_poisson=True,
        square_amp=0.5,
        square_freq_hz=0.6,
        poisson_square_mod=True,
    )
    pac_lfp_lo = compute_tort_pac(res_ts["v_tc_0"][1000:6000])
    pac_lfp_hi = compute_tort_pac(res_ts["v_tc_0"][6000:11000])
    pac_swo_lo = compute_swo_drive_pac(res_ts["v_tc_0"][1000:6000], res_ts["t_ms"][1000:6000])
    pac_swo_hi = compute_swo_drive_pac(res_ts["v_tc_0"][6000:11000], res_ts["t_ms"][6000:11000])
    phase_diff = abs(pac_swo_hi["preferred_phase_rad"] - pac_swo_lo["preferred_phase_rad"])
    phase_diff_wrapped = float(min(phase_diff, 2.0 * np.pi - phase_diff))
    print(
        f"SWO-drive PAC: trough-max ({pac_swo_lo['phase_label']}, pref={pac_swo_lo['preferred_phase_rad']:.2f} rad, "
        f"MI={pac_swo_lo['mi']:.4f}) -> peak-max ({pac_swo_hi['phase_label']}, pref={pac_swo_hi['preferred_phase_rad']:.2f} rad, "
        f"MI={pac_swo_hi['mi']:.4f}); flip={np.degrees(phase_diff_wrapped):.1f} deg",
        flush=True,
    )

    # Save receipts JSON
    receipts = {
        "schema_version": "jaxfne.soplata2017_receipts.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "fig6_spm_sweep": fig6_rows,
        "published_fig6_ref_hz": [7.0, 11.0, 12.0, 11.0, 9.0, 8.0, 7.5, 7.0],
        "fig3_4_planes": {
            "gh_grid": gh_grid.tolist(),
            "iapp_grid": iapp_grid.tolist(),
            "planes": planes,
        },
        "fig5_spindle_vs_alpha": {
            "base_early_alpha": m_f5_base_early["alpha_power"],
            "base_late_alpha": m_f5_base_late["alpha_power"],
            "prop_late_alpha": m_f5_prop_late["alpha_power"],
            "prop_late_peak_hz": m_f5_prop_late["peak_hz"],
        },
        "fig7_8_pac": {
            "lfp_trough_window": {"mi": pac_lfp_lo["mi"], "preferred_phase_rad": pac_lfp_lo["preferred_phase_rad"]},
            "lfp_peak_window": {"mi": pac_lfp_hi["mi"], "preferred_phase_rad": pac_lfp_hi["preferred_phase_rad"]},
            "swo_drive_trough_window": pac_swo_lo,
            "swo_drive_peak_window": pac_swo_hi,
            "swo_phase_flip_deg": float(np.degrees(phase_diff_wrapped)),
        },
    }
    (out_dir / "soplata2017_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    t_w = np.arange(1000, 2000)
    axes[0].plot(t_w, b_fig6["v_tc_0_batch"][0, 1000:2000], "0.5", ls="--", label="spm=1 (Baseline)")
    axes[0].plot(t_w, b_fig6["v_tc_0_batch"][2, 1000:2000], "b-", label="spm=3 (High-dose)")
    axes[0].set_title("A. Fig. 2: Baseline Depol. vs Sustained Alpha")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("V_TC (mV)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(spms[1:], [r["L0_peak_hz"] for r in fig6_rows[1:]], "bo-", label="JaxFNE L0_literal")
    axes[1].plot(spms[1:], [r["L1_peak_hz"] for r in fig6_rows[1:]], "cs--", label="JaxFNE L1_clean")
    axes[1].plot(spms[1:], [11.0, 12.0, 11.0, 9.0, 8.0, 7.5, 7.0], "k^:", label="Soplata (2017) Fig. 6")
    axes[1].set_title("B. Fig. 6: Alpha Peak Frequency vs Propofol spm")
    axes[1].set_xlabel("Propofol GABAA multiplier (spm)")
    axes[1].set_ylabel("Peak Frequency (Hz)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_soplata_fig2_6.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), sharey=True)
    for ax, spm in zip(axes, (1, 2, 3)):
        mat = np.log10(np.maximum(1e-3, np.asarray(planes[f"spm_{spm}"]["alpha_power_grid"])))
        im = ax.pcolormesh(iapp_grid, gh_grid, mat, shading="auto", cmap="viridis", vmin=-1.0, vmax=2.6)
        ax.set_yscale("log")
        ax.set_title(f"spm={spm} (alpha pts: {planes[f'spm_{spm}']['n_sustained_alpha']})")
        ax.set_xlabel("I_app (uA/cm^2)")
    axes[0].set_ylabel("g_H (mS/cm^2)")
    fig.colorbar(im, ax=axes, label="log10 Alpha Power (mV^2)")
    fig.savefig(out_dir / "fig_soplata_planes.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)
    t_s = res_ts["t_ms"][1000:] * 1e-3
    axes[0].plot(t_s, res_ts["v_tc_0"][1000:6000].tolist() + [np.nan] * 5000, "b-", lw=0.7, label="1-6 s: Trough-max (spm=2)")
    axes[0].plot(t_s, [np.nan] * 5000 + res_ts["v_tc_0"][6000:11000].tolist(), "r-", lw=0.7, label="6-11 s: Peak-max (spm=3)")
    axes[0].set_title("Fig. 7-8 Triple-Switch: Trough-Max to Peak-Max SWO-Alpha PAC")
    axes[0].set_ylabel("V_TC[0] (mV)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].plot(t_s, res_ts["tc_rate_hz"][1000:], "k-", lw=0.7)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("TC Pop. Rate (Hz)")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_soplata_pac_fig7_8.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Completed Soplata 2017 suite in {receipts['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
