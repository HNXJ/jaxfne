"""Reproducible GPU/CPU suite & Original-vs-Reproduced Atlas for Wacongne et al. (2012)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from artifacts.etudes.papers.wacongne2012.wacongne2012_api import (
    WacongneConfig,
    run_ablations_study,
    run_c2_weber_delay_line_control,
    run_canonical_single_config_audit,
    run_diag1_scaling_identifiability,
    run_diag2_physiological_mg_qualification,
    run_diag3_delay_line_secondary_peak,
    run_diag4_fig9_reversal_dissection,
    run_diag5_generalization,
    run_fig2_fig4_oddball_study,
    run_fig3_oddball_snapshot,
    run_fig5_alternating_study,
    run_fig6_local_global_study,
    run_fig7_omission_study,
    run_fig8_duration_and_irregularity_study,
    run_fig9_prediction_vs_habituation_study,
    run_full_1to1_investigation,
    run_lineage_investigation,
)

# Shared Wacongne (2012) colors: red=A, blue=B, green/black=diff
COL_A = "#d62728"
COL_B = "#1f77b4"
COL_DIFF = "#2ca02c"


def post_hoc_name(name: str, standard_selection: str) -> str:
    """Output file name for a run made with a stated standard selection (never the recorded receipt name)."""
    stem, dot, ext = name.rpartition(".")
    return f"{stem}_post_hoc_{standard_selection}{dot}{ext}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--full-1to1", action="store_true")
    parser.add_argument("--lineages", action="store_true")
    parser.add_argument("--canonical", action="store_true")
    parser.add_argument(
        "--standard-selection",
        choices=("early", "time_matched"),
        default="time_matched",
        help="which standards the oddball and alternation contrasts use; outputs get post hoc file names",
    )
    return parser


def _add_ref_panel(ax: plt.Axes, ref_path: Path, title: str) -> None:
    img = mpimg.imread(ref_path)
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)


def _plot_3layer_traces(
    axes_col: list[plt.Axes],
    tr: dict[str, list[float]],
    t_cur_s: np.ndarray,
    t_rate_s: np.ndarray,
    vlines_s: list[float],
    title: str,
    y_cur_lim: tuple[float, float] = (0.0, 8.5),
    y_rate_lim: tuple[float, float] = (0.0, 48.0),
) -> None:
    """Plot P, D, I layers in Wacongne (2012) style (solid=AMPA, dashed=NMDA, dotted=GABA)."""
    ax_p_cur, ax_p_rt, ax_d_cur, ax_d_rt, ax_i_rt = axes_col
    # Prediction layer (AMPA + NMDA)
    ax_p_cur.plot(t_cur_s, tr["I_AMPA_P_A"], color=COL_A, lw=1.1, ls="-", label="A AMPA")
    ax_p_cur.plot(t_cur_s, tr["I_NMDA_P_A"], color=COL_A, lw=1.1, ls="--", label="A NMDA")
    ax_p_cur.plot(t_cur_s, tr["I_AMPA_P_B"], color=COL_B, lw=1.1, ls="-", label="B AMPA")
    ax_p_cur.plot(t_cur_s, tr["I_NMDA_P_B"], color=COL_B, lw=1.1, ls="--", label="B NMDA")
    ax_p_cur.set_ylim(*y_cur_lim)
    ax_p_cur.set_title(title, fontsize=9, fontweight="bold")

    ax_p_rt.bar(t_rate_s, tr["rate_P_A"], width=0.0085, color=COL_A, alpha=0.75, align="edge")
    ax_p_rt.bar(t_rate_s, tr["rate_P_B"], width=0.0085, color=COL_B, alpha=0.65, align="edge")
    ax_p_rt.set_ylim(*y_rate_lim)

    # Prediction Error layer (AMPA + NMDA + GABA)
    ax_d_cur.plot(t_cur_s, tr["I_AMPA_D_A"], color=COL_A, lw=1.0, ls="-")
    ax_d_cur.plot(t_cur_s, tr["I_NMDA_D_A"], color=COL_A, lw=1.0, ls="--")
    ax_d_cur.plot(t_cur_s, tr["I_GABA_D_A"], color=COL_A, lw=1.0, ls=":")
    ax_d_cur.plot(t_cur_s, tr["I_AMPA_D_B"], color=COL_B, lw=1.0, ls="-")
    ax_d_cur.plot(t_cur_s, tr["I_NMDA_D_B"], color=COL_B, lw=1.0, ls="--")
    ax_d_cur.plot(t_cur_s, tr["I_GABA_D_B"], color=COL_B, lw=1.0, ls=":")
    ax_d_cur.set_ylim(*y_cur_lim)

    ax_d_rt.bar(t_rate_s, tr["rate_D_A"], width=0.0085, color=COL_A, alpha=0.75, align="edge")
    ax_d_rt.bar(t_rate_s, tr["rate_D_B"], width=0.0085, color=COL_B, alpha=0.65, align="edge")
    ax_d_rt.set_ylim(*y_rate_lim)

    # Thalamic Input
    ax_i_rt.bar(t_rate_s, tr["rate_I_A"], width=0.0085, color=COL_A, alpha=0.75, align="edge")
    ax_i_rt.bar(t_rate_s, tr["rate_I_B"], width=0.0085, color=COL_B, alpha=0.65, align="edge")
    ax_i_rt.set_ylim(*y_rate_lim)
    ax_i_rt.set_xlabel("time (s)", fontsize=8)

    for ax in axes_col:
        for vl in vlines_s:
            ax.axvline(vl, color="k", ls="--", lw=0.7, alpha=0.7)
        ax.tick_params(labelsize=7)
        ax.set_xlim(t_cur_s[0], t_cur_s[-1] + 0.002)


def _plot_3layer_diff(
    axes_col: list[plt.Axes],
    tr_a: dict[str, list[float]],
    tr_b: dict[str, list[float]],
    t_cur_s: np.ndarray,
    t_rate_s: np.ndarray,
    vlines_s: list[float],
    title: str,
    y_cur_lim: tuple[float, float] = (-0.6, 2.2),
    y_rate_lim: tuple[float, float] = (-5.0, 15.0),
) -> None:
    """Plot layer-summed difference (tr_a - tr_b) in Wacongne (2012) style."""
    ax_p_cur, ax_p_rt, ax_d_cur, ax_d_rt = axes_col

    def _d(k_a: str, k_b: str) -> np.ndarray:
        return (np.asarray(tr_a[k_a]) + np.asarray(tr_a[k_b])) - (np.asarray(tr_b[k_a]) + np.asarray(tr_b[k_b]))

    ax_p_cur.plot(t_cur_s, _d("I_AMPA_P_A", "I_AMPA_P_B"), color=COL_DIFF, lw=1.1, ls="-", label="AMPA")
    ax_p_cur.plot(t_cur_s, _d("I_NMDA_P_A", "I_NMDA_P_B"), color=COL_DIFF, lw=1.1, ls="--", label="NMDA")
    ax_p_cur.axhline(0.0, color="k", lw=0.6)
    ax_p_cur.set_ylim(*y_cur_lim)
    ax_p_cur.set_title(title, fontsize=9, fontweight="bold")
    ax_p_cur.legend(frameon=False, fontsize=6.5, loc="upper right")

    d_pr = 0.5 * _d("rate_P_A", "rate_P_B")
    ax_p_rt.bar(t_rate_s, d_pr, width=0.0085, color=COL_DIFF, alpha=0.85, align="edge")
    ax_p_rt.axhline(0.0, color="k", lw=0.6)
    ax_p_rt.set_ylim(*y_rate_lim)

    ax_d_cur.plot(t_cur_s, _d("I_AMPA_D_A", "I_AMPA_D_B"), color=COL_DIFF, lw=1.0, ls="-", label="AMPA")
    ax_d_cur.plot(t_cur_s, _d("I_NMDA_D_A", "I_NMDA_D_B"), color=COL_DIFF, lw=1.0, ls="--", label="NMDA")
    ax_d_cur.plot(t_cur_s, _d("I_GABA_D_A", "I_GABA_D_B"), color=COL_DIFF, lw=1.0, ls=":", label="GABA")
    ax_d_cur.axhline(0.0, color="k", lw=0.6)
    ax_d_cur.set_ylim(*y_cur_lim)

    d_dr = 0.5 * _d("rate_D_A", "rate_D_B")
    ax_d_rt.bar(t_rate_s, d_dr, width=0.0085, color=COL_DIFF, alpha=0.85, align="edge")
    ax_d_rt.axhline(0.0, color="k", lw=0.6)
    ax_d_rt.set_ylim(*y_rate_lim)
    ax_d_rt.set_xlabel("time (s)", fontsize=8)

    for ax in axes_col:
        for vl in vlines_s:
            ax.axvline(vl, color="k", ls="--", lw=0.7, alpha=0.7)
        ax.tick_params(labelsize=7)
        ax.set_xlim(t_cur_s[0], t_cur_s[-1] + 0.002)


def _make_3col_atlas(
    ref_path: Path,
    out_path: Path,
    ref_title: str,
    tr_col1: dict[str, list[float]],
    tr_col2: dict[str, list[float]],
    col1_title: str,
    col2_title: str,
    col3_title: str,
    t_dur_s: float,
    vlines_s: list[float],
    diff_a_first: bool = True,
    y_diff_cur: tuple[float, float] = (-0.6, 2.2),
    y_diff_rate: tuple[float, float] = (-5.0, 15.0),
) -> None:
    """Create side-by-side Original (left) vs Reproduced 3-column (right) atlas PDF."""
    fig = plt.figure(figsize=(15.5, 6.4))
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.14)
    ax_ref = fig.add_subplot(gs_outer[0, 0])
    _add_ref_panel(ax_ref, ref_path, ref_title)

    gs_r = gs_outer[0, 1].subgridspec(5, 3, height_ratios=[1.3, 0.7, 1.3, 0.7, 0.7], hspace=0.32, wspace=0.26)
    t_cur_s = np.linspace(0.0, t_dur_s, len(tr_col1["I_AMPA_P_A"]), endpoint=False)
    t_rate_s = np.linspace(0.0, t_dur_s, len(tr_col1["rate_P_A"]), endpoint=False)

    c1_axes = [fig.add_subplot(gs_r[r, 0]) for r in range(5)]
    c2_axes = [fig.add_subplot(gs_r[r, 1]) for r in range(5)]
    c3_axes = [fig.add_subplot(gs_r[r, 2]) for r in range(4)]

    _plot_3layer_traces(c1_axes, tr_col1, t_cur_s, t_rate_s, vlines_s, col1_title)
    _plot_3layer_traces(c2_axes, tr_col2, t_cur_s, t_rate_s, vlines_s, col2_title)
    if diff_a_first:
        _plot_3layer_diff(c3_axes, tr_col1, tr_col2, t_cur_s, t_rate_s, vlines_s, col3_title, y_diff_cur, y_diff_rate)
    else:
        _plot_3layer_diff(c3_axes, tr_col2, tr_col1, t_cur_s, t_rate_s, vlines_s, col3_title, y_diff_cur, y_diff_rate)

    c1_axes[0].set_ylabel("P |I_syn|", fontsize=7.5)
    c1_axes[1].set_ylabel("P rate (Hz)", fontsize=7.5)
    c1_axes[2].set_ylabel("D |I_syn|", fontsize=7.5)
    c1_axes[3].set_ylabel("D rate (Hz)", fontsize=7.5)
    c1_axes[4].set_ylabel("I rate (Hz)", fontsize=7.5)
    c1_axes[0].legend(frameon=False, fontsize=5.8, loc="upper right", ncol=2)

    ax_leg = fig.add_subplot(gs_r[4, 2])
    ax_leg.axis("off")
    ax_leg.text(
        0.05, 0.5,
        "Red: Col A | Blue: Col B\nSolid: AMPA | Dash: NMDA\nDot: GABA | Green: Diff",
        fontsize=7.2, va="center",
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _plot_atlas_fig2(ref_dir: Path, atlas_dir: Path, fig2_res: dict[str, Any]) -> None:
    p10 = fig2_res["by_prob"]["10pct"]
    _make_3col_atlas(
        ref_dir / "zns9991115280002.jpg",
        atlas_dir / "atlas_fig2_oddball.pdf",
        "Original Fig. 2 (Wacongne et al. 2012)",
        p10["traces_std"],
        p10["traces_dev"],
        "Reproduced: Standard A",
        "Reproduced: Deviant B (10%)",
        "Deviant - Standard (10%)",
        t_dur_s=0.25,
        vlines_s=[0.10],
        diff_a_first=False,
        y_diff_cur=(-0.8, 2.4),
        y_diff_rate=(-3.0, 14.0),
    )


def _plot_atlas_fig3(ref_dir: Path, atlas_dir: Path, fig3_snap: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(14.5, 6.8))
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.14)
    _add_ref_panel(fig.add_subplot(gs_outer[0, 0]), ref_dir / "zns9991115280003.jpg", "Original Fig. 3 (Wacongne et al. 2012)")

    gs_r = gs_outer[0, 1].subgridspec(8, 2, height_ratios=[1.3, 0.7, 1.3, 0.7, 1.3, 0.7, 1.3, 0.7], hspace=0.28, wspace=0.16)
    t_rel = np.asarray(fig3_snap["t_rel_ms"])
    t_img = np.asarray(fig3_snap["t_img_ms"])
    pops = [("M", "Memory trace"), ("P", "Predictive Layer"), ("D", "Prediction Error"), ("I", "Thalamic Input")]
    for p_idx, (pk, label) in enumerate(pops):
        for c_idx, col_k in enumerate(("A", "B")):
            d = fig3_snap[col_k][pk]
            ax_im = fig.add_subplot(gs_r[2 * p_idx, c_idx])
            v_mat = np.asarray(d["v_img"])
            ax_im.imshow(
                v_mat, aspect="auto", origin="lower", cmap="gray_r",
                vmin=-80.0, vmax=-20.0, extent=[t_img[0], t_img[-1], 0, v_mat.shape[0]],
            )
            ax_im.axvline(0.0, color="k", ls="--", lw=0.7)
            ax_im.axvline(150.0, color="k", ls="--", lw=0.7)
            ax_im.set_xticks([])
            ax_im.tick_params(labelsize=6.5)
            if p_idx == 0:
                ax_im.set_title(f"Reproduced: Column {col_k}", fontsize=9, fontweight="bold")
            if c_idx == 0:
                ax_im.set_ylabel(f"{label}\nidx", fontsize=7)

            ax_vm = fig.add_subplot(gs_r[2 * p_idx + 1, c_idx])
            ax_vm.plot(t_rel, d["mean_v"], color="k", lw=0.9)
            ax_vm.axvline(0.0, color="k", ls="--", lw=0.7)
            ax_vm.axvline(150.0, color="k", ls="--", lw=0.7)
            ax_vm.set_ylim(-76.0, -45.0)
            ax_vm.set_xlim(t_rel[0], t_rel[-1])
            ax_vm.tick_params(labelsize=6.5)
            if c_idx == 0:
                ax_vm.set_ylabel("Mean Vm", fontsize=6.5)
            if p_idx < 3:
                ax_vm.set_xticks([])
            else:
                ax_vm.set_xlabel("Time (ms)", fontsize=7.5)
    fig.savefig(atlas_dir / "atlas_fig3_delay_line.pdf", bbox_inches="tight", dpi=160)
    plt.close(fig)


def _plot_atlas_fig4(ref_dir: Path, atlas_dir: Path, fig2_res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(14.5, 6.4))
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.14)
    _add_ref_panel(fig.add_subplot(gs_outer[0, 0]), ref_dir / "zns9991115280004.jpg", "Original Fig. 4 (Wacongne et al. 2012)")

    gs_r = gs_outer[0, 1].subgridspec(4, 2, hspace=0.35, wspace=0.22)
    probs = ["5pct", "10pct", "20pct", "30pct"]
    pairs = [("A_to_A", "P(A|A)"), ("A_to_B", "P(B|A)"), ("B_to_A", "P(A|B)"), ("B_to_B", "P(B|B)")]
    dt_axis = np.linspace(0.0, 400.0, 400)
    emp_axis = np.linspace(0.0, 440.0, 220)
    for r_i, (pk, plabel) in enumerate(pairs):
        emp_mat = np.stack([np.asarray(fig2_res["empirical_transitions_by_prob"][p][pk]) for p in probs], axis=0)
        w_mat = np.stack([np.asarray(fig2_res["w_mp_by_prob"][p][pk]) for p in probs], axis=0)

        ax_e = fig.add_subplot(gs_r[r_i, 0])
        ax_e.imshow(emp_mat, aspect="auto", cmap="gray_r", vmin=0.0, vmax=1.0, extent=[emp_axis[0], emp_axis[-1], 3.5, -0.5])
        ax_e.set_yticks(range(4))
        ax_e.set_yticklabels(["5%", "10%", "20%", "30%"], fontsize=7)
        ax_e.set_ylabel(plabel, fontsize=8, fontweight="bold")
        if r_i == 0:
            ax_e.set_title("Input statistics [0..1]", fontsize=8.5, fontweight="bold")
        if r_i == 3:
            ax_e.set_xlabel("dt (ms)", fontsize=8)

        ax_w = fig.add_subplot(gs_r[r_i, 1])
        ax_w.imshow(w_mat, aspect="auto", cmap="gray_r", vmin=0.0, vmax=0.30, extent=[dt_axis[0], dt_axis[-1], 3.5, -0.5])
        ax_w.set_yticks(range(4))
        ax_w.set_yticklabels(["5%", "10%", "20%", "30%"], fontsize=7)
        if r_i == 0:
            ax_w.set_title("Learned weights [0..0.3]", fontsize=8.5, fontweight="bold")
        if r_i == 3:
            ax_w.set_xlabel("Delay stage (~ms)", fontsize=8)
    fig.savefig(atlas_dir / "atlas_fig4_weights.pdf", bbox_inches="tight", dpi=160)
    plt.close(fig)


def _plot_atlas_fig5(ref_dir: Path, atlas_dir: Path, fig5_res: dict[str, Any]) -> None:
    _make_3col_atlas(
        ref_dir / "zns9991115280005.jpg",
        atlas_dir / "atlas_fig5_alternating.pdf",
        "Original Fig. 5 (Wacongne et al. 2012)",
        fig5_res["traces_freq"],
        fig5_res["traces_rare"],
        "Reproduced: Frequent AB",
        "Reproduced: Rare AAA",
        "Rare - Frequent",
        t_dur_s=0.50,
        vlines_s=[0.10, 0.10 + fig5_res["isi_ms"] / 1000.0],
        diff_a_first=False,
        y_diff_cur=(-0.8, 2.0),
        y_diff_rate=(-4.0, 12.0),
    )


def _plot_atlas_fig6(ref_dir: Path, atlas_dir: Path, fig6_res: dict[str, Any]) -> None:
    _make_3col_atlas(
        ref_dir / "zns9991115280006.jpg",
        atlas_dir / "atlas_fig6_local_global.pdf",
        "Original Fig. 6 (Wacongne et al. 2012)",
        fig6_res["traces_gstd"],
        fig6_res["traces_gdev"],
        "Global std (AAAAB)",
        "Global dev (AAAAA)",
        "Deviant - Standard",
        t_dur_s=1.00,
        vlines_s=[0.10, 0.25, 0.40, 0.55, 0.70],
        diff_a_first=False,
        y_diff_cur=(-2.0, 1.0),
        y_diff_rate=(-12.0, 6.0),
    )


def _plot_atlas_fig7(ref_dir: Path, atlas_dir: Path, fig7_res: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(16.5, 6.4))
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.14)
    _add_ref_panel(fig.add_subplot(gs_outer[0, 0]), ref_dir / "zns9991115280007.jpg", "Original Fig. 7 (Wacongne et al. 2012)")

    gs_r = gs_outer[0, 1].subgridspec(5, 4, height_ratios=[1.3, 0.7, 1.3, 0.7, 0.7], hspace=0.32, wspace=0.28)
    tr_ab = fig7_res["traces"]["ab_present"]
    tr_om = fig7_res["traces"]["ab_omit"]
    tr_ao = fig7_res["traces"]["aonly_ctrl"]
    t_cur_s = np.linspace(0.0, 0.50, len(tr_ab["I_AMPA_P_A"]), endpoint=False)
    t_rate_s = np.linspace(0.0, 0.50, len(tr_ab["rate_P_A"]), endpoint=False)

    for c_idx, (tr, ttl) in enumerate(((tr_ab, "In:AB Rule:AB"), (tr_om, "In:A Rule:AB"), (tr_ao, "In:A Rule:A"))):
        cols = [fig.add_subplot(gs_r[r, c_idx]) for r in range(5)]
        _plot_3layer_traces(cols, tr, t_cur_s, t_rate_s, [0.10, 0.25], ttl)
        if c_idx == 0:
            cols[0].set_ylabel("P |I_syn|", fontsize=7.5)
            cols[1].set_ylabel("P rate", fontsize=7.5)
            cols[2].set_ylabel("D |I_syn|", fontsize=7.5)
            cols[3].set_ylabel("D rate", fontsize=7.5)
            cols[4].set_ylabel("I rate", fontsize=7.5)

    c4_axes = [fig.add_subplot(gs_r[r, 3]) for r in range(4)]
    _plot_3layer_diff(c4_axes, tr_ao, tr_om, t_cur_s, t_rate_s, [0.10, 0.25], "RuleA - RuleAB", (-0.8, 1.5), (-5.0, 5.0))
    ax_leg = fig.add_subplot(gs_r[4, 3])
    ax_leg.axis("off")
    ax_leg.text(0.05, 0.5, "Red: A | Blue: B\nSolid: AMPA | Dash: NMDA\nDot: GABA | Green: Diff", fontsize=6.8, va="center")
    fig.savefig(atlas_dir / "atlas_fig7_omission.pdf", bbox_inches="tight", dpi=160)
    plt.close(fig)


def _plot_atlas_fig8(ref_dir: Path, atlas_dir: Path, fig8_res: dict[str, Any]) -> None:
    _make_3col_atlas(
        ref_dir / "zns9991115280008.jpg",
        atlas_dir / "atlas_fig8_duration.pdf",
        "Original Fig. 8 (Wacongne et al. 2012)",
        fig8_res["traces_rule150_std150"],
        fig8_res["traces_rule200_dev150"],
        "150ms sound (Rule 150ms)",
        "150ms sound (Rule 200ms)",
        "Rule 200ms - Rule 150ms",
        t_dur_s=0.50,
        vlines_s=[0.10, 0.25],
        diff_a_first=False,
        y_diff_cur=(-1.0, 2.0),
        y_diff_rate=(-5.0, 12.0),
    )


def _plot_supp_ablations(
    atlas_dir: Path,
    fig7: dict[str, Any],
    fig9: dict[str, Any],
    fig8: dict[str, Any],
    ab: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))

    # 1. NMDA double dissociation (Fig. 7, n=8)
    ax = axes[0, 0]
    vals1 = [
        float(np.mean(fig7["metrics"]["omit_PB_ampa"])),
        float(np.mean(fig7["metrics"]["expr_nmda_omit_PB_ampa"])),
        float(np.mean(fig7["metrics"]["learn_nmda_omit_PB_ampa"])),
    ]
    ax.bar(["Ctrl\nomission", "Expr.\nNMDA blk", "Learn.\nNMDA blk"], vals1, color=["#1f77b4", "#ff7f0e", "#d62728"], width=0.5)
    ax.set_ylabel("P(B) AMPA [150-250 ms]")
    ax.set_title("A. NMDA Double Dissociation (n=8)")

    # 2. 3-way [Mg2+] + L0 literal failure
    ax = axes[0, 1]
    labels2 = ["L0 lit.\n(1.9,ca=1)", "L0 sig.\n(5.0,ca=1)", "M1\nlit.m04", "M2\nm04 mM", "M3\nBW2001"]
    vals2 = [
        ab["A1_literal_L0"]["L0_literal_var_1p9"]["ctrl_w_ma_pb_mean"],
        ab["A1_literal_L0"]["L0_sigma_5p0_ca1"]["ctrl_w_ma_pb_mean"],
        ab["A2_mg_3way"]["wacongne_literal_m04"]["ctrl_w_ma_pb_mean"],
        ab["A2_mg_3way"]["wacongne_m04_mM"]["ctrl_w_ma_pb_mean"],
        ab["A2_mg_3way"]["brunel_wang_2001"]["ctrl_w_ma_pb_mean"],
    ]
    ax.bar(labels2, vals2, color=["#7f7f7f", "#7f7f7f", "#2ca02c", "#ff7f0e", "#d62728"], width=0.55)
    ax.set_ylabel("Learned mean W_M(A)->P(B)")
    ax.set_title("B. Literal L0 & 3-Way [Mg2+] Blockade (n=3)")

    # 3. 3-way m08 STDP ablation
    ax = axes[1, 0]
    labels3 = ["literal_sym\n(echo)", "anticausal_ltd\n(corrected)", "causal_only"]
    echo3 = [ab["A3_m08_3way"][k]["W_AA_echo55_max"] for k in ("literal_sym", "anticausal_ltd", "causal_only")]
    smmn3 = [ab["A3_m08_3way"][k]["smmn_layer_10pct"] for k in ("literal_sym", "anticausal_ltd", "causal_only")]
    x = np.arange(3)
    ax.bar(x - 0.18, echo3, width=0.35, color="#d62728", label="W_AA[0..55] self-echo")
    ax.bar(x + 0.18, smmn3, width=0.35, color="#1f77b4", label="10% sMMN_layer NMDA")
    ax.set_xticks(x)
    ax.set_xticklabels(labels3, fontsize=8)
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_title("C. m08 STDP Sign Ablation (n=3)")
    ax.legend(frameon=False, fontsize=8)

    # 4. Fig. 9 critical MEG test + Fig. 8 irregular ISI
    ax = axes[1, 1]
    labels4 = ["Fig9 AA\n(rare rep)", "Fig9 AB\n(freq pair)", "Fig9 BA\n(ctrl)", "Fig9 BB\n(ctrl)", "Fig8 Reg\nomit P(B)", "Fig8 Irreg\nomit P(B)"]
    vals4 = [
        fig9["stats_AA_vs_AB_D_rate"]["mean_a"],
        fig9["stats_AA_vs_AB_D_rate"]["mean_b"],
        fig9["stats_BA_vs_BB_D_rate"]["mean_a"],
        fig9["stats_BA_vs_BB_D_rate"]["mean_b"],
        fig8["stats_regular_vs_irregular_PB"]["mean_a"],
        fig8["stats_regular_vs_irregular_PB"]["mean_b"],
    ]
    ax.bar(labels4, vals4, color=["#d62728", "#1f77b4", "#7f7f7f", "#aec7e8", "#2ca02c", "#9467bd"], width=0.55)
    ax.set_ylabel("Firing rate (Hz)")
    ax.set_title("D. Fig. 9 Prediction vs Habituation & Irregular ISI (n=5)")
    ax.tick_params(axis="x", labelsize=7.5)

    fig.tight_layout()
    fig.savefig(atlas_dir / "atlas_supp_ablations.pdf", bbox_inches="tight", dpi=160)
    plt.close(fig)


def main(standard_selection: str = "time_matched") -> None:
    t0 = time.perf_counter()
    cfg = WacongneConfig(dt_ms=0.5)
    base_dir = Path(__file__).resolve().parents[1]
    ref_dir = base_dir / "reference_figures"
    out_dir = base_dir / "results"
    atlas_dir = out_dir / f"atlas_post_hoc_{standard_selection}"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    c2 = run_c2_weber_delay_line_control(cfg, n_trials=10)
    print(f"[C2] Weber delay line done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig3_snap = run_fig3_oddball_snapshot(cfg, seed=0)
    print(f"[V2] Fig. 3 snapshot done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig7 = run_fig7_omission_study(cfg, n_seeds=8)
    print(f"[V5] Fig. 7 (n=8) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig2_4 = run_fig2_fig4_oddball_study(cfg, n_seeds=5, standard_selection=standard_selection)
    print(f"[V1] Fig. 2 & 4 (n=5) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig5_200 = run_fig5_alternating_study(cfg, n_seeds=5, isi_ms=200.0, standard_selection=standard_selection)
    fig5_150 = run_fig5_alternating_study(cfg, n_seeds=3, isi_ms=150.0, standard_selection=standard_selection)
    print(f"[V3] Fig. 5 (200ms & 150ms) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig6 = run_fig6_local_global_study(cfg, n_seeds=5)
    print(f"[V4] Fig. 6 (n=5) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig8 = run_fig8_duration_and_irregularity_study(cfg, n_seeds=5)
    print(f"[V6] Fig. 8 (n=5) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    fig9 = run_fig9_prediction_vs_habituation_study(cfg, n_seeds=5)
    print(f"[V7] Fig. 9 (n=5) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    ab = run_ablations_study(cfg, n_seeds=3, standard_selection=standard_selection)
    print(f"[A1-A3] Ablations done ({time.perf_counter()-t0:.1f}s)", flush=True)

    _plot_atlas_fig2(ref_dir, atlas_dir, fig2_4)
    _plot_atlas_fig3(ref_dir, atlas_dir, fig3_snap)
    _plot_atlas_fig4(ref_dir, atlas_dir, fig2_4)
    _plot_atlas_fig5(ref_dir, atlas_dir, fig5_200)
    _plot_atlas_fig6(ref_dir, atlas_dir, fig6)
    _plot_atlas_fig7(ref_dir, atlas_dir, fig7)
    _plot_atlas_fig8(ref_dir, atlas_dir, fig8)
    _plot_supp_ablations(atlas_dir, fig7, fig9, fig8, ab)

    receipts = {
        "baseline_sha": "cf317cc80b0a6e8f662e4f0ece9f7e853249d85d",
        "config": asdict(cfg),
        "standard_selection": standard_selection,
        "status": "post hoc, unsigned",
        "elapsed_s": float(time.perf_counter() - t0),
        "c2_weber_delay_line": c2,
        "fig7_omission": fig7,
        "fig2_fig4_oddball": fig2_4,
        "fig5_alternating_200ms": fig5_200,
        "fig5_alternating_150ms": {
            "n_seeds": fig5_150["n_seeds"],
            "isi_ms": fig5_150["isi_ms"],
            "stats_D_A_rate": fig5_150["stats_D_A_rate"],
            "stats_P_A_nmda": fig5_150["stats_P_A_nmda"],
        },
        "fig6_local_global": fig6,
        "fig8_duration_irregularity": fig8,
        "fig9_prediction_vs_habituation": fig9,
        "ablations": ab,
    }
    rec_path = out_dir / post_hoc_name("wacongne2012_receipts.json", standard_selection)
    rec_path.write_text(json.dumps(receipts, separators=(",", ":")), encoding="utf-8")
    print(f"Completed full suite in {receipts['elapsed_s']:.1f}s; receipts={rec_path.stat().st_size} bytes", flush=True)


def _plot_supp_mechanistic_diagnostics(atlas_dir: Path, diag: dict[str, Any]) -> None:
    """Plot 6-panel mechanistic diagnostic figure (D1-D5)."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    fig.suptitle(
        "Wacongne et al. (2012) — Mechanistic Diagnostics D1–D5 (Frozen Baseline)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: D1 iso-product scaling identifiability
    ax = axes[0, 0]
    d1_rows = diag["d1_scaling_identifiability"]["iso_product_rows"]
    dps = [r["nmda_dp_scale"] for r in d1_rows]
    p_nmda = [r["P_NMDA_peak_10pct"] for r in d1_rows]
    w_pb = [r["ctrl_w_ma_pb_mean"] * 10.0 for r in d1_rows]
    ax.plot(dps, p_nmda, "o-", color=COL_A, lw=1.8, label="Dev. P_NMDA peak")
    ax.plot(dps, w_pb, "s--", color=COL_B, lw=1.8, label="10x W_MA->PB mean")
    ax.axhline(2.5, color="0.4", ls=":", lw=1.0, label="Th_Ca = 2.5")
    ax.set_xlabel("nmda_dp_scale (product dp*ca = 17.5)")
    ax.set_ylabel("Peak / scaled weight")
    ax.set_title("A. D1 Iso-product Ridge Breaks on P_NMDA")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.25)

    # Panel B: D2 physiological Mg2+ double dissociation
    ax = axes[0, 1]
    d2_modes = diag["d2_physiological_mg"]["modes"]
    m_keys = ["M1_literal_m04", "M2_m04_mM_compensated", "M3_brunel_wang_compensated"]
    m_lbls = ["M1\n(1e-3)", "M2+comp\n(1 mM)", "M3+comp\n(BW01)"]
    x = np.arange(len(m_keys))
    expr_ret = [d2_modes[k]["fig7_expr_retained_frac"] * 100.0 for k in m_keys]
    learn_ret = [(1.0 - d2_modes[k]["fig7_learn_reduction_frac"]) * 100.0 for k in m_keys]
    ax.bar(x - 0.17, expr_ret, width=0.34, color=COL_B, label="Expr. NMDA block")
    ax.bar(x + 0.17, learn_ret, width=0.34, color=COL_A, label="Learn. NMDA block")
    ax.axhline(100.0, color="0.5", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8)
    ax.set_ylabel("Retained omission P(B) AMPA (%)")
    ax.set_title("B. D2 Physiological Mg2+ Double Dissoc.")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: D3 540-neuron delay line secondary 400 ms peak
    ax = axes[0, 2]
    d3 = diag["d3_delay_line_secondary_peak"]
    w_aa = np.asarray(d3["w_mp_10pct"]["A_to_A"])
    w_ba = np.asarray(d3["w_mp_10pct"]["B_to_A"])
    stages = np.arange(len(w_aa))
    ax.plot(stages, w_aa, color=COL_A, lw=1.6, label="M_A -> P_A")
    ax.plot(stages, w_ba, color=COL_B, lw=1.6, label="M_B -> P_A")
    ax.axvspan(180, 260, color="0.85", alpha=0.5, label="200 ms win")
    ax.axvspan(390, 500, color="0.75", alpha=0.5, label="400 ms win")
    ax.set_xlabel("Delay-line E neuron index (0..539)")
    ax.set_ylabel("Mean learned W_MP")
    ax.set_title("C. D3 540-Neuron Delay Line (400 ms Peak)")
    ax.legend(fontsize=7.0, frameon=False)
    ax.grid(alpha=0.25)

    # Panel D: D4 Fig. 9 reversal dissection
    ax = axes[1, 0]
    d4_arms = diag["d4_fig9_reversal"]["arms"]
    arm_keys = [
        "arm0_no_plast_zero_W",
        "arm1_no_plast_init_W",
        "arm2_plast_120",
        "arm3_plast_300",
        "arm4_plast_600",
        "arm5_pretrain600_test120",
    ]
    arm_lbls = ["0-W\nnoPl", "Init\nnoPl", "Pl\n120", "Pl\n300", "Pl\n600", "Pre600\n+120"]
    diffs = [d4_arms[k]["stats_AA_vs_AB_D_rate"]["mean_diff"] for k in arm_keys]
    cols = [COL_A if v < 0 else COL_DIFF for v in diffs]
    ax.bar(np.arange(len(arm_keys)), diffs, color=cols, alpha=0.85)
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xticks(np.arange(len(arm_keys)))
    ax.set_xticklabels(arm_lbls, fontsize=7.5)
    ax.set_ylabel("AA - AB D rate (Hz)")
    ax.set_title("D. D4 Fig. 9 AA-AB Reversal Dissection")
    ax.grid(axis="y", alpha=0.25)

    # Panel E: D5 G1 untrained SOA scaling
    ax = axes[1, 1]
    g1 = diag["d5_generalization"]["G1_untrained_soas"]
    soas = [r["soa_ms"] for r in g1["rows"]]
    pks = [r["peak_stage"] for r in g1["rows"]]
    amps = [r["stats_PB_ampa"]["mean_diff"] for r in g1["rows"]]
    ax.plot(soas, pks, "o-", color=COL_B, lw=1.8, label="W_MA->PB peak stage")
    ax.set_xlabel("Untrained SOA (ms)")
    ax.set_ylabel("Peak delay-line neuron index", color=COL_B)
    ax.tick_params(axis="y", labelcolor=COL_B)
    ax2 = ax.twinx()
    ax2.plot(soas, amps, "s--", color=COL_A, lw=1.5, label="Omit P(B) AMPA diff")
    ax2.set_ylabel("Omission AMPA diff", color=COL_A)
    ax2.tick_params(axis="y", labelcolor=COL_A)
    ax.set_title(f"E. D5 G1 SOA Scaling (R2={g1['stage_vs_soa_r2']:.3f})")
    ax.grid(alpha=0.25)

    # Panel F: D5 G3 P(B|A) probability grading
    ax = axes[1, 2]
    g3 = diag["d5_generalization"]["G3_transition_prob_grading"]
    probs = [r["p_B_given_A"] for r in g3]
    w_pks = [r["W_MA_PB_peak_mean"] for r in g3]
    o_amp = [r["omit_PB_ampa_mean"] for r in g3]
    ax.plot(probs, w_pks, "o-", color=COL_B, lw=1.8, label="W_MA->PB peak")
    ax.plot(probs, o_amp, "s--", color=COL_A, lw=1.8, label="Omit P(B) AMPA")
    ax.set_xlabel("Transition probability P(B|A)")
    ax.set_ylabel("Weight / Omission AMPA")
    ax.set_title("F. D5 G3 P(B|A) Grading & G2 AAB")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(atlas_dir / "atlas_supp_mechanistic_diagnostics.pdf", bbox_inches="tight", dpi=160)
    plt.close(fig)


def run_diagnostics_only(standard_selection: str = "time_matched") -> None:
    t0 = time.perf_counter()
    cfg = WacongneConfig(dt_ms=0.5)
    base_dir = Path(__file__).resolve().parents[1]
    out_dir = base_dir / "results"
    atlas_dir = out_dir / f"atlas_post_hoc_{standard_selection}"
    atlas_dir.mkdir(parents=True, exist_ok=True)

    d1 = run_diag1_scaling_identifiability(cfg, n_seeds=3, standard_selection=standard_selection)
    print(f"[D1] Scaling identifiability done ({time.perf_counter()-t0:.1f}s)", flush=True)
    d2 = run_diag2_physiological_mg_qualification(cfg, n_seeds=3, standard_selection=standard_selection)
    print(f"[D2] Physiological Mg2+ qualification done ({time.perf_counter()-t0:.1f}s)", flush=True)
    d3 = run_diag3_delay_line_secondary_peak(cfg, n_seeds=5, standard_selection=standard_selection)
    print(f"[D3] 540-neuron delay line done ({time.perf_counter()-t0:.1f}s)", flush=True)
    d4 = run_diag4_fig9_reversal_dissection(cfg, n_seeds=5)
    print(f"[D4] Fig. 9 reversal dissection done ({time.perf_counter()-t0:.1f}s)", flush=True)
    d5 = run_diag5_generalization(cfg, n_seeds=3)
    print(f"[D5] Generalization G1-G3 done ({time.perf_counter()-t0:.1f}s)", flush=True)

    diag = {
        "baseline_sha": "cf317cc80b0a6e8f662e4f0ece9f7e853249d85d",
        "config": asdict(cfg),
        "standard_selection": standard_selection,
        "status": "post hoc, unsigned",
        "elapsed_s": float(time.perf_counter() - t0),
        "d1_scaling_identifiability": d1,
        "d2_physiological_mg": d2,
        "d3_delay_line_secondary_peak": d3,
        "d4_fig9_reversal": d4,
        "d5_generalization": d5,
    }
    _plot_supp_mechanistic_diagnostics(atlas_dir, diag)
    diag_path = out_dir / post_hoc_name("wacongne2012_mechanistic_diagnostics.json", standard_selection)
    diag_path.write_text(json.dumps(diag, separators=(",", ":")), encoding="utf-8")
    print(
        f"Completed diagnostics in {diag['elapsed_s']:.1f}s; receipts={diag_path.stat().st_size} bytes",
        flush=True,
    )


def run_full_1to1_only(standard_selection: str = "time_matched") -> None:
    t0 = time.perf_counter()
    cfg = WacongneConfig(dt_ms=0.5)
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_full_1to1_investigation(cfg, standard_selection=standard_selection)
    res["elapsed_s"] = float(time.perf_counter() - t0)
    res["baseline_sha"] = "cf317cc80b0a6e8f662e4f0ece9f7e853249d85d"
    res["standard_selection"] = standard_selection
    res["status"] = "post hoc, unsigned"
    out_path = out_dir / post_hoc_name("wacongne2012_full1to1_receipts.json", standard_selection)
    out_path.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(f"Completed full 1:1 investigation in {res['elapsed_s']:.1f}s; receipts={out_path.stat().st_size} bytes", flush=True)


def run_lineages_only(standard_selection: str = "time_matched") -> None:
    t0 = time.perf_counter()
    cfg = WacongneConfig(dt_ms=0.5)
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_lineage_investigation(cfg, standard_selection=standard_selection)
    res["elapsed_s"] = float(time.perf_counter() - t0)
    res["baseline_sha"] = "cd0de05464c33daff21185bcee10883ec3314625"
    res["standard_selection"] = standard_selection
    res["status"] = "post hoc, unsigned"
    out_path = out_dir / post_hoc_name("wacongne2012_lineage_investigation.json", standard_selection)
    out_path.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(f"Completed lineage investigation in {res['elapsed_s']:.1f}s; receipts={out_path.stat().st_size} bytes", flush=True)


def run_canonical_only(standard_selection: str = "time_matched") -> None:
    t0 = time.perf_counter()
    cfg = WacongneConfig(dt_ms=0.5)
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_canonical_single_config_audit(cfg, standard_selection=standard_selection)
    res["elapsed_s"] = float(time.perf_counter() - t0)
    res["standard_selection"] = standard_selection
    res["status"] = "post hoc, unsigned"
    try:
        res["baseline_sha"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        res["dirty_working_tree"] = bool(
            subprocess.check_output(
                ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
            ).strip()
        )
    except Exception:
        res["baseline_sha"] = "unknown"
        res["dirty_working_tree"] = True
    out_path = out_dir / post_hoc_name("wacongne2012_canonical_single_config.json", standard_selection)
    out_path.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print(f"Completed canonical single-config audit in {res['elapsed_s']:.1f}s; receipts={out_path.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.diagnostics_only:
        run_diagnostics_only(args.standard_selection)
    elif args.full_1to1:
        run_full_1to1_only(args.standard_selection)
    elif args.lineages:
        run_lineages_only(args.standard_selection)
    elif args.canonical:
        run_canonical_only(args.standard_selection)
    else:
        main(args.standard_selection)
