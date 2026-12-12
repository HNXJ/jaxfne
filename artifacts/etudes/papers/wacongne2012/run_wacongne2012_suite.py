"""Reproducible GPU/CPU driver for Wacongne, Changeux & Dehaene (2012) replication."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.wacongne2012.wacongne2012_api import (
    WacongneConfig,
    build_network,
    make_tone_schedule,
    run_fig2_fig4_oddball_study,
    run_fig5_alternating_study,
    run_fig6_local_global_study,
    run_fig7_omission_study,
    run_fig8_duration_and_irregularity_study,
    simulate_protocol,
)


def _plot_fig3(cfg: WacongneConfig, out_dir: Path) -> dict[str, float]:
    net = build_network(cfg, seed=0)
    n_steps = 1100  # 550 ms
    sched = make_tone_schedule(n_steps, cfg.dt_ms, [(50.0, "A")], cfg.tone_amp, cfg.tone_dur_ms)
    res = simulate_protocol(cfg, net, sched, plasticity_on=False, seed=0, record_delay_line=True)
    spk_ma = res["spk_M_A_E"]  # (1100, 400)
    t_idx, n_idx = np.where(spk_ma > 0.0)
    times_ms = t_idx * cfg.dt_ms

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 4.4), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True)
    ax1.scatter(times_ms, n_idx, s=2.2, c="#1f77b4", alpha=0.85, linewidths=0)
    ax1.axvline(50.0, color="#d62728", linestyle="--", linewidth=1.0, label="Tone A (50 ms)")
    ax1.set_ylabel("M(A) E neuron index")
    ax1.set_title("Fig. 3: Delay-line traveling wave (100 groups x 4E+1I)")
    ax1.legend(loc="upper left", frameon=False, fontsize=8)

    t_axis = np.arange(n_steps) * cfg.dt_ms
    ax2.plot(t_axis, res["v_M_A_E_mean"], color="#2ca02c", linewidth=1.0, label="Mean Vm M(A)")
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Mean Vm (mV)")
    ax2.set_ylim(-76.0, -58.0)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_delay_line.pdf", dpi=200)
    plt.close(fig)

    def _stage_stats(lo: int, hi: int) -> tuple[float, float]:
        ti, _ = np.where(spk_ma[:, lo:hi] > 0.0)
        ts = ti * cfg.dt_ms
        return float(np.median(ts)), float(np.std(ts))

    t_e, sd_e = _stage_stats(20, 40)
    t_m, _ = _stage_stats(180, 200)
    t_l, sd_l = _stage_stats(340, 360)
    return {
        "t_early_ms": t_e,
        "sd_early_ms": sd_e,
        "t_mid_ms": t_m,
        "t_late_ms": t_l,
        "sd_late_ms": sd_l,
        "baseline_v_mean_mV": float(np.mean(res["v_M_A_E_mean"][:80])),
        "baseline_spk_mean": float(np.mean(spk_ma[:80, :])),
    }


def _plot_fig4(fig2_res: dict, out_dir: Path) -> None:
    w_pa = np.asarray(fig2_res["w_mp_10pct_MA_to_PA"])
    w_pb = np.asarray(fig2_res["w_mp_10pct_MA_to_PB"])
    stages = np.arange(400)

    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.plot(stages, w_pa, color="#1f77b4", linewidth=1.3, label="M(A) -> P(A) (standard A)")
    ax.plot(stages, w_pb, color="#d62728", linewidth=1.3, label="M(A) -> P(B) (deviant B)")
    ax.axvline(200, color="#555555", linestyle=":", linewidth=1.0, label="~200 ms SOA stage")
    ax.set_xlabel("Delay-line stage index (M_A_E)")
    ax.set_ylabel("Mean synaptic weight")
    ax.set_title("Fig. 4: Learned M(A) -> P weights (10% oddball, SOA=200 ms)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_learned_weights.pdf", dpi=200)
    plt.close(fig)


def _plot_fig7(fig7_res: dict, cfg: WacongneConfig, out_dir: Path) -> None:
    tr = fig7_res["mean_traces"]
    n_pts = len(tr["omit_PB_rate"])
    t_ms = -50.0 + np.arange(n_pts) * cfg.dt_ms

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    axes[0].plot(t_ms, tr["omit_PB_rate"], color="#1f77b4", label="AB omission (P(B))")
    axes[0].plot(t_ms, tr["aonly_PB_rate"], color="#7f7f7f", linestyle="--", label="A-only control (P(B))")
    axes[0].plot(t_ms, tr["omit_DB_rate"], color="#d62728", linestyle=":", label="AB omission (delta(B))")
    axes[0].axvline(0.0, color="k", linestyle="--", linewidth=0.8)
    axes[0].axvline(150.0, color="k", linestyle="--", linewidth=0.8)
    axes[0].set_title("Fig. 7A: Predictive P(B) vs delta(B)")
    axes[0].set_xlabel("Time post-A (ms)")
    axes[0].set_ylabel("Firing rate (Hz)")
    axes[0].set_ylim(0.0, 19.5)
    axes[0].legend(loc="upper right", frameon=False, fontsize=7)

    axes[1].plot(t_ms, tr["omit_PB_ampa"], color="#1f77b4", label="Omission P(B) AMPA")
    axes[1].plot(t_ms, tr["aonly_PB_ampa"], color="#7f7f7f", linestyle="--", label="A-only P(B) AMPA")
    axes[1].plot(t_ms, tr["omit_DB_gaba"], color="#2ca02c", label="Omission D(B) GABA")
    axes[1].axvline(150.0, color="k", linestyle="--", linewidth=0.8)
    axes[1].set_title("Fig. 7B: Synaptic currents")
    axes[1].set_xlabel("Time post-A (ms)")
    axes[1].set_ylabel("Mean |I_syn|")
    axes[1].legend(frameon=False, fontsize=7)

    labels = ["Ctrl\nomission", "Expr.\nNMDA blk", "Learn.\nNMDA blk"]
    vals = [
        float(np.mean(fig7_res["metrics"]["omit_PB_ampa"])),
        float(np.mean(fig7_res["metrics"]["expr_nmda_omit_PB_ampa"])),
        float(np.mean(fig7_res["metrics"]["learn_nmda_omit_PB_ampa"])),
    ]
    axes[2].bar(labels, vals, color=["#1f77b4", "#ff7f0e", "#d62728"], width=0.55)
    axes[2].set_title("NMDA blockade dissociation")
    axes[2].set_ylabel("P(B) AMPA [150-250 ms]")
    fig.tight_layout()
    fig.savefig(out_dir / "fig7_omission_and_nmda.pdf", dpi=200)
    plt.close(fig)


def _plot_fig2(fig2_res: dict, cfg: WacongneConfig, out_dir: Path) -> None:
    by_p = fig2_res["by_prob"]
    n_pts = len(by_p["10pct"]["dev_trace_PB_nmda"])
    t_ms = -20.0 + np.arange(n_pts) * cfg.dt_ms

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax1.plot(t_ms, by_p["10pct"]["dev_trace_PB_nmda"], color="#1f77b4", label="10% Deviant B (P_B NMDA)")
    ax1.plot(t_ms, by_p["10pct"]["std_trace_PA_nmda"], color="#d62728", linestyle="--", label="Standard A (P_A NMDA)")
    ax1.axvline(0.0, color="k", linestyle=":", linewidth=0.8)
    ax1.set_title("Fig. 2A: 10% Oddball P-layer NMDA")
    ax1.set_xlabel("Time from tone (ms)")
    ax1.set_ylabel("Mean |I_NMDA|")
    ax1.legend(frameon=False, fontsize=8)

    probs = ["10pct", "20pct", "30pct"]
    means = [by_p[p]["smmn_layer_nmda_mean"] for p in probs]
    sds = [by_p[p]["smmn_layer_nmda_sd"] for p in probs]
    ax2.bar(["10%", "20%", "30%"], means, yerr=sds, capsize=4, color=["#111111", "#2ca02c", "#98df8a"], width=0.5)
    ax2.set_title("Fig. 2B: sMMN (Dev - Std) vs Deviant Prob.")
    ax2.set_xlabel("Deviant probability")
    ax2.set_ylabel("Delta |I_NMDA| (P layer sum)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_oddball_prob.pdf", dpi=200)
    plt.close(fig)


def _plot_fig568(fig5: dict, fig6: dict, fig8: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
    axes[0].bar(
        ["Rare AAA", "Freq AB"],
        [fig5["stats_D_A_rate"]["mean_a"], fig5["stats_D_A_rate"]["mean_b"]],
        color=["#d62728", "#1f77b4"],
        width=0.5,
    )
    axes[0].set_title("Fig. 5: Alternating ABAB")
    axes[0].set_ylabel("delta(A) rate (Hz)")

    axes[1].bar(
        ["AAAAB t5 (B)", "AAAAB t2-4 (A)"],
        [fig6["stats_local_blindness_DB_t5_vs_DA_t24"]["mean_a"], fig6["stats_local_blindness_DB_t5_vs_DA_t24"]["mean_b"]],
        color=["#ff7f0e", "#7f7f7f"],
        width=0.5,
    )
    axes[1].set_title("Fig. 6: Local-global AAAAB")
    axes[1].set_ylabel("delta rate (Hz)")

    axes[2].bar(
        ["Reg 150ms", "Irreg ISI"],
        [fig8["stats_regular_vs_irregular_PB"]["mean_a"], fig8["stats_regular_vs_irregular_PB"]["mean_b"]],
        color=["#2ca02c", "#9467bd"],
        width=0.5,
    )
    axes[2].set_title("Fig. 8: Regular vs Irregular")
    axes[2].set_ylabel("P(B) predictive rate (Hz)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_fig6_fig8_paradigms.pdf", dpi=200)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    cfg = WacongneConfig(dt_ms=0.5)
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    w3_diag = _plot_fig3(cfg, out_dir)
    print(f"[W3] delay_line t_late={w3_diag['t_late_ms']:.1f} ms ({time.perf_counter()-t0:.1f}s)", flush=True)
    fig7 = run_fig7_omission_study(cfg, n_seeds=5)
    print(f"[W4] fig7 done ({time.perf_counter()-t0:.1f}s)", flush=True)
    # Mg2+ sensitivity check (A-W0-3: brunel_wang_mM=1.0 vs paper_literal=1e-3, n=2)
    cfg_mg1 = WacongneConfig(dt_ms=0.5, mg_conc=1.0)
    fig7_mg1 = run_fig7_omission_study(cfg_mg1, n_seeds=2)
    print(f"[W4] fig7 Mg=1mM done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig2_4 = run_fig2_fig4_oddball_study(cfg, n_seeds=3)
    print(f"[W5] fig2_4 oddball done ({time.perf_counter()-t0:.1f}s)", flush=True)
    fig5 = run_fig5_alternating_study(cfg, n_seeds=3)
    print(f"[W5] fig5 alternating done ({time.perf_counter()-t0:.1f}s)", flush=True)
    fig6 = run_fig6_local_global_study(cfg, n_seeds=3)
    print(f"[W5] fig6 local-global done ({time.perf_counter()-t0:.1f}s)", flush=True)
    fig8 = run_fig8_duration_and_irregularity_study(cfg, n_seeds=3)
    print(f"[W5] fig8 duration done ({time.perf_counter()-t0:.1f}s)", flush=True)

    _plot_fig4(fig2_4, out_dir)
    _plot_fig7(fig7, cfg, out_dir)
    _plot_fig2(fig2_4, cfg, out_dir)
    _plot_fig568(fig5, fig6, fig8, out_dir)

    receipts = {
        "baseline_sha": "cf317cc80b0a6e8f662e4f0ece9f7e853249d85d",
        "config": asdict(cfg),
        "elapsed_s": float(time.perf_counter() - t0),
        "w3_delay_line": w3_diag,
        "fig7_omission": fig7,
        "fig7_mg_1mM_sensitivity": {
            "stats_PB_rate": fig7_mg1["stats_PB_rate"],
            "stats_PB_ampa": fig7_mg1["stats_PB_ampa"],
            "expr_nmda_PB_ampa_retained_frac": fig7_mg1["expr_nmda_PB_ampa_retained_frac"],
            "learn_nmda_PB_ampa_reduction_frac": fig7_mg1["learn_nmda_PB_ampa_reduction_frac"],
        },
        "fig2_fig4_oddball": fig2_4,
        "fig5_alternating": fig5,
        "fig6_local_global": fig6,
        "fig8_duration_irregularity": fig8,
    }
    (out_dir / "wacongne2012_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    print(f"Completed Wacongne 2012 suite in {receipts['elapsed_s']:.1f}s")
    print("Fig7 P(B) rate d/p:", fig7["stats_PB_rate"]["cohens_d"], fig7["stats_PB_rate"]["p_value"])
    print("Fig7 P(B) AMPA d/p:", fig7["stats_PB_ampa"]["cohens_d"], fig7["stats_PB_ampa"]["p_value"])
    print("Fig7 Expr NMDA retained AMPA/rate:", fig7["expr_nmda_PB_ampa_retained_frac"], fig7["expr_nmda_PB_rate_retained_frac"])
    print("Fig7 Learn NMDA reduction AMPA/rate:", fig7["learn_nmda_PB_ampa_reduction_frac"], fig7["learn_nmda_PB_rate_reduction_frac"])
    print("Fig2 sMMN layer 10/20/30:", [fig2_4["by_prob"][k]["smmn_layer_nmda_mean"] for k in ("10pct", "20pct", "30pct")])
    print("Fig2 Expr NMDA oddball reduction:", fig2_4["expr_nmda_oddball_reduction_frac"])


if __name__ == "__main__":
    main()
