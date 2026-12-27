"""Build all 12 main figures (fig01.pdf .. fig12.pdf) in DynaSim researcher-first style."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from .fig_style import (
    BLUE,
    CYAN,
    DARK,
    GOLD,
    GRAY,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    SERIES_COLORS,
    TINT_BLUE,
    TINT_GOLD,
    TINT_ORANGE,
    TINT_PURPLE,
    panel_label,
    save_fig,
    style_ax,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORECARD_PATH = REPO_ROOT / "artifacts" / "runs" / "benchmark" / "foundational_replications" / "scorecard.json"
DATA_DIR = Path(
    os.environ.get("JAXFNE_PREPRINT_DATA", str(Path(__file__).resolve().parent / "data"))
)
TRACE_DIR = DATA_DIR / "foundational_traces"
BRUNEL_RASTER_PATH = DATA_DIR / "brunel_rasters.npz"
MULTISEED_PATH = DATA_DIR / "flagship_multiseed.json"
BENCH_BASE = DATA_DIR / "baseline_0b5a5556.json"
BENCH_P2 = DATA_DIR / "phase2_benchmarks.json"
PHASE_B_CPU_PATH = DATA_DIR / "phase_b_cpu.json"
PHASE_B_GPU_PATH = DATA_DIR / "phase_b_gpu.json"
PHASE_B_QUAL_PATH = DATA_DIR / "phase_b_closure_qual.json"


def _scorecard_check(paper_id: str, check_name: str) -> float:
    sc = json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))
    for p in sc["papers"]:
        if p["paper_id"] == paper_id:
            for cat in p["categories"].values():
                for chk in cat["checks"]:
                    if chk["name"] == check_name:
                        return float(chk["measured"])
    raise KeyError(f"Check {paper_id}.{check_name} not found in {SCORECARD_PATH}")


def _load_traces(pid: str) -> dict[str, np.ndarray]:
    with np.load(TRACE_DIR / f"{pid}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _box(ax: Any, x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str, fs_t: float = 7.3, fs_s: float = 6.2) -> None:
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=0.9,
    )
    ax.add_patch(rect)
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=DARK)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs_s, color=GRAY)
    else:
        ax.text(x + w / 2, y + h * 0.50, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=DARK)


def build_fig01(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 1: Researcher Workflow, Coupled Multiscale Loop, and Supported Model Families."""
    fig = plt.figure(figsize=(7.2, 4.9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.15])

    # A: Five-stage researcher workflow
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stages = [
        (0.02, "1. Configure", "configuration()\nfunctional API", TINT_BLUE, BLUE),
        (0.22, "2. Construct", "construct(cfg)\nsolver compose", TINT_BLUE, BLUE),
        (0.42, "3. Simulate", "model.simulate()\nsimulate_* (JAX)", TINT_ORANGE, ORANGE),
        (0.62, "4. Field Predict", "line_source_lfp\nexperimental_poisson_1d", TINT_PURPLE, PURPLE),
        (0.82, "5. Infer", "model.tune()\njax.grad / jacfwd", TINT_GOLD, GOLD),
    ]
    kw_arr = dict(arrowstyle="->", lw=1.2, color=DARK, mutation_scale=10)
    for idx, (x0, ttl, sub, fc, ec) in enumerate(stages):
        _box(ax, x0, 0.20, 0.142, 0.62, ttl, sub, fc, ec, fs_t=7.1, fs_s=5.8)
        if idx < len(stages) - 1:
            ax.annotate("", xy=(stages[idx + 1][0] - 0.017, 0.51), xytext=(x0 + 0.159, 0.51), arrowprops=kw_arr)
    ax.set_title("Researcher Modeling Workflow")
    panel_label(ax, "A", x=-0.01, y=1.02)

    # B: Coupled source-to-field & pairwise voltage ephaptic loop (no PDE phi feedback)
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _box(ax, 0.04, 0.56, 0.40, 0.34, "Cellular & Circuit", r"$M(z)\dot{z}=F(z,u,V;\theta)$", TINT_BLUE, BLUE)
    _box(ax, 0.56, 0.56, 0.40, 0.34, "Current Sources", r"$s=\mathcal{D}_{\mathcal{G}}\mathcal{C}_{\mathcal{M}}(z,\dot{z},u)$", TINT_ORANGE, ORANGE)
    _box(ax, 0.56, 0.10, 0.40, 0.34, "Extracellular Field", r"$\mathcal{L}_\sigma \phi = s$", TINT_PURPLE, PURPLE)
    _box(ax, 0.04, 0.10, 0.40, 0.34, "Observation & AD", r"$y=\mathcal{H}(z,\phi)+\epsilon$", TINT_GOLD, GOLD)
    ax.annotate("", xy=(0.545, 0.73), xytext=(0.455, 0.73), arrowprops=kw_arr)
    ax.annotate("", xy=(0.76, 0.455), xytext=(0.76, 0.545), arrowprops=kw_arr)
    ax.annotate("", xy=(0.455, 0.27), xytext=(0.545, 0.27), arrowprops=kw_arr)
    ax.annotate(
        "",
        xy=(0.14, 0.545),
        xytext=(0.34, 0.545),
        arrowprops=dict(arrowstyle="->", lw=1.2, ls="--", color=RED, mutation_scale=10, connectionstyle="arc3,rad=-0.55"),
    )
    ax.text(0.24, 0.39, "ephaptic\n(pairwise V)", fontsize=5.8, color=RED, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.text(0.76, 0.495, "feedforward\n(no PDE feedback)", fontsize=5.4, color=GRAY, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.set_title("Coupled Biophysical System")
    panel_label(ax, "B", x=-0.04, y=1.03)

    # C: Supported biophysical scales & model families
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    levels = [
        (0.76, "Cellular Biophysics", "HH, Hines Cable, AdEx, AdEx2Comp", TINT_BLUE, BLUE),
        (0.54, "Plastic Microcircuits", "LIF, Izhikevich, Inhibitory STDP", TINT_ORANGE, ORANGE),
        (0.32, "Population & Laminar", "Wilson-Cowan, Jansen-Rit, Laminar", TINT_PURPLE, PURPLE),
        (0.10, "Fields & Inference", "Line-Source, 1D Poisson, NWB, AD", TINT_GOLD, GOLD),
    ]
    for y0, ttl, sub, fc, ec in levels:
        _box(ax, 0.06, y0, 0.88, 0.17, ttl, sub, fc, ec)
    ax.set_title("Supported Model Families & Scales")
    panel_label(ax, "C", x=-0.04, y=1.03)

    return save_fig(fig, out_dir / "fig01.pdf")


def build_fig02(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 2: Cellular Electrophysiology (Worked Example 1)."""
    fig = plt.figure(figsize=(7.2, 4.75), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    d01 = _load_traces("R01")
    d03 = _load_traces("R03")
    d04 = _load_traces("R04")

    # A: Single-neuron stimulation & model schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _box(ax, 0.06, 0.66, 0.88, 0.25, "Step Current I(t)", r"HH / AdEx / Izhikevich", TINT_GOLD, GOLD, fs_t=7.0, fs_s=6.0)
    _box(ax, 0.06, 0.34, 0.88, 0.24, "Membrane ODEs", r"$C_m\dot{V} = -I_{\mathrm{ion}} + I(t)$", TINT_BLUE, BLUE, fs_t=7.0, fs_s=6.0)
    _box(ax, 0.06, 0.04, 0.88, 0.22, "Controls & Readouts", r"AP, $f$–$I$, ISI ratio, $g_{\mathrm{Na}}=0$", TINT_PURPLE, PURPLE, fs_t=7.0, fs_s=6.0)
    kw_arr = dict(arrowstyle="->", lw=1.0, color=DARK, mutation_scale=9)
    ax.annotate("", xy=(0.50, 0.59), xytext=(0.50, 0.65), arrowprops=kw_arr)
    ax.annotate("", xy=(0.50, 0.27), xytext=(0.50, 0.33), arrowprops=kw_arr)
    ax.set_title("Single-Neuron Protocol")
    panel_label(ax, "A", x=-0.06, y=1.03)

    # B: HH AP vs Na blockade (generated directly from Listing 1 step protocol)
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid=True)
    from jaxfne.emitters_hh import make_hh_params, simulate_hh
    p_hh = make_hh_params(["E"])
    i_ext_l1 = jnp.zeros((1600, 1)).at[200:1000, 0].set(10.0)
    res_hh = simulate_hh(p_hh, n_steps=1600, dt_ms=0.025, I_ext=i_ext_l1, record_v=True)
    p_blk = make_hh_params(["E"], overrides={"E": {"gNa_mS_cm2": 0.0}})
    res_blk = simulate_hh(p_blk, n_steps=1600, dt_ms=0.025, I_ext=i_ext_l1, record_v=True)
    t_l1 = np.arange(1600) * 0.025
    ax.plot(t_l1, np.asarray(res_hh["V_mV"][:, 0]), color=BLUE, label=r"$g_{\mathrm{Na}}=120$")
    ax.plot(t_l1, np.asarray(res_blk["V_mV"][:, 0]), "--", color=RED, label=r"$g_{\mathrm{Na}}=0$")
    ax.plot([5.0, 25.0], [-81.0, -81.0], color=DARK, lw=2.0)
    ax.text(15.0, -79.0, r"10 $\mu$A/cm$^2$ step", ha="center", va="bottom", fontsize=5.2, color=DARK)
    ax.set_xlim(0, 40)
    ax.set_ylim(-85, 52)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("V (mV)")
    ax.set_title("Hodgkin-Huxley AP (Listing 1)")
    ax.legend(loc="upper right", fontsize=6.0)
    panel_label(ax, "B")

    # C: HH f-I curve
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid=True)
    ax.plot(d01["drives"], d01["rates_hz"], "o-", color=CYAN)
    ax.set_xlabel(r"Drive ($\mu$A/cm$^2$)")
    ax.set_ylabel("Firing Rate (Hz)")
    ax.set_title("HH f-I Curve")
    panel_label(ax, "C")

    # D: AdEx Spike-Frequency Adaptation
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid=True)
    t3 = d03["t_ms"]
    ax.plot(t3, d03["v_adapting"], color=ORANGE, lw=1.1, label="Adapting")
    ax.plot(t3, d03["v_non_adapting"], "--", color=GRAY, lw=0.9, label="a=b=0")
    ax.set_xlim(0, 300)
    ax.set_ylim(-74, -33)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("V (mV)")
    ax.set_title("AdEx Adaptation (2.13x)")
    ax.legend(loc="upper left", ncol=2, fontsize=5.8)
    panel_label(ax, "D")

    # E: Izhikevich 5 Cortical Classes
    ax = fig.add_subplot(gs[1, 1:])
    style_ax(ax, grid=True)
    vc = d04["v_classes"]
    t4 = np.arange(vc.shape[0]) * 0.5
    names = ["RS", "IB", "CH", "FS", "LTS"]
    for k, nm in enumerate(names):
        ax.plot(t4, vc[:, k] - k * 110.0, color=SERIES_COLORS[k], lw=0.95, label=nm)
    ax.set_xlim(0, 300)
    ax.set_yticks([-k * 110.0 - 40.0 for k in range(5)])
    ax.set_yticklabels(names, fontsize=7.0)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Offset V (mV)")
    ax.set_title("Izhikevich Cortical Firing Classes")
    panel_label(ax, "E", x=-0.06)

    return save_fig(fig, out_dir / "fig02.pdf")


def build_fig03(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 3: Dendritic Integration & Strong Compartmental Coupling (Worked Example 2)."""
    fig = plt.figure(figsize=(7.2, 4.75), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    d02 = _load_traces("R02")

    # A: Branched tree, equivalent cylinder, and 2-comp circuit schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Branched Y-tree
    ax.plot([0.12, 0.28], [0.76, 0.76], color=BLUE, lw=3.0)
    ax.plot([0.28, 0.45], [0.76, 0.87], color=BLUE, lw=1.8)
    ax.plot([0.28, 0.45], [0.76, 0.65], color=BLUE, lw=1.8)
    ax.text(0.28, 0.93, r"$d_0^{3/2}=d_1^{3/2}+d_2^{3/2}$", ha="center", fontsize=6.2, color=DARK)
    # Equivalent cylinder
    ax.plot([0.58, 0.92], [0.76, 0.76], color=ORANGE, lw=3.0)
    ax.text(0.75, 0.84, "Eq. Cylinder", ha="center", fontsize=6.2, color=ORANGE)
    # 2-compartment circuit
    _box(ax, 0.08, 0.14, 0.30, 0.30, r"$V_s$", r"$C_s, g_{L,s}$", TINT_BLUE, BLUE, fs_t=7.2, fs_s=5.8)
    _box(ax, 0.62, 0.14, 0.30, 0.30, r"$V_d$", r"$C_d, g_{L,d}$", TINT_ORANGE, ORANGE, fs_t=7.2, fs_s=5.8)
    ax.plot([0.38, 0.62], [0.29, 0.29], color=DARK, lw=1.4)
    ax.text(0.50, 0.36, r"$g_c, I_{\mathrm{ax}}$", ha="center", fontsize=6.4, color=RED)
    ax.set_title("Cable, Tree & 2-Comp Circuit")
    panel_label(ax, "A", x=-0.14, y=1.03)

    # B: Hines C=20 vs Analytical cosh
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid=True)
    x = np.linspace(0, 1, len(d02["sim_20"]))
    ax.plot(x, d02["ana_20"], color=DARK, lw=1.5, label="Analytic cosh")
    ax.plot(x, d02["sim_20"], "o", color=BLUE, ms=3.2, label="Hines (C=20)")
    ax.set_xlabel("Normalized Distance x/L")
    ax.set_ylabel("V(x)/V(0)")
    ax.set_title("Passive Cable Attenuation")
    ax.legend(loc="upper right", fontsize=6.0)
    panel_label(ax, "B")

    # C: Spatial convergence across C
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid=True)
    cs = np.array([10, 20, 40])
    errs = d02["spatial_errs"]
    ax.loglog(cs, errs, "o-", color=CYAN, label="Hines error")
    ax.loglog(cs, errs[0] * (cs[0] / cs) ** 2, "--", color=GRAY, lw=1.0, label=r"$O(\Delta x^2)$")
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks([10, 20, 40])
    ax.set_xticklabels(["10", "20", "40"])
    ax.set_xlabel("Compartments C")
    ax.set_ylabel("Relative Error")
    ax.set_title("Spatial Refinement")
    ax.legend(loc="lower left", fontsize=6.0)
    panel_label(ax, "C")

    # D: Rall 3/2 Law Compartment Depolarization Agreement
    ax = fig.add_subplot(gs[1, 0:2])
    style_ax(ax, grid=True)
    dv_tree = d02["dv_tree"]
    dv_cyl = d02["dv_cyl"]
    idx_c = np.arange(len(dv_cyl))
    ax.plot(idx_c, dv_tree[: len(dv_cyl)], "o-", color=BLUE, ms=3.5, lw=1.4, label="Branched 3/2 Tree (trunk + branch)")
    ax.plot(idx_c, dv_cyl, "s--", color=ORANGE, ms=3.5, lw=1.3, label="Equivalent Cylinder (0.40% soma diff)")
    ax.set_xlabel("Electrotonic Compartment Index")
    ax.set_ylabel(r"Steady $\Delta V$ (mV)")
    ax.set_title("Rall 3/2-Power Equivalent Cylinder Law")
    ax.legend(loc="upper right", fontsize=6.2)
    panel_label(ax, "D", x=-0.08)

    # E: Stiff Coupling Axial Current Error Reduction (loaded from phase_b_closure_qual.json)
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, grid=True)
    pb_qual = json.loads(PHASE_B_QUAL_PATH.read_text(encoding="utf-8"))["ocma_cancellation"]
    by_reg = {row["regime"]: row for row in pb_qual if row["gc_nS"] == 1000000.0}
    regimes = ["Active", "Refractory", "Spike"]
    reg_keys = ["active_subthresh", "refractory", "spike"]
    reductions = [
        int(round(by_reg[k]["naive_f32_rel_err"] / by_reg[k]["cancelfree_f32_rel_err"]))
        for k in reg_keys
    ]
    bars = ax.bar(regimes, reductions, color=[BLUE, PURPLE, ORANGE], width=0.52)
    ax.set_yscale("log")
    ax.set_ylim(100, 45000)
    for b, val in zip(bars, reductions):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.22, f"{val:,}x", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_ylabel("float32 Error Reduction")
    ax.set_title("Strong-Coupling Accuracy")
    panel_label(ax, "E")

    return save_fig(fig, out_dir / "fig03.pdf")


def build_fig04(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 4: Synaptic Plasticity & Homeostatic Balance (Worked Example 3)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.45), constrained_layout=True)
    d05 = _load_traces("R05")

    # A: E/I circuit + inhibitory STDP schematic (replaces old memory buffer panel)
    ax = axes[0, 0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _box(ax, 0.06, 0.56, 0.36, 0.30, "E Population", "AdEx + drive", TINT_BLUE, BLUE, fs_t=7.0, fs_s=5.8)
    _box(ax, 0.58, 0.56, 0.36, 0.30, "I Population", "PV interneurons", TINT_ORANGE, ORANGE, fs_t=7.0, fs_s=5.8)
    _box(ax, 0.18, 0.08, 0.64, 0.28, "Inhibitory STDP", r"$\Delta w_{I\to E} \propto \eta\,(r_E - \rho_0)$", TINT_PURPLE, PURPLE, fs_t=7.0, fs_s=6.0)
    ax.annotate("", xy=(0.57, 0.75), xytext=(0.43, 0.75), arrowprops=dict(arrowstyle="->", lw=1.1, color=BLUE, mutation_scale=9))
    ax.annotate("", xy=(0.43, 0.65), xytext=(0.57, 0.65), arrowprops=dict(arrowstyle="-|>", lw=1.1, color=RED, mutation_scale=9))
    ax.annotate("", xy=(0.24, 0.55), xytext=(0.34, 0.37), arrowprops=dict(arrowstyle="->", lw=1.0, ls="--", color=PURPLE, mutation_scale=9))
    ax.set_title("E/I Circuit & Inhibitory STDP")
    panel_label(ax, "A", x=-0.04, y=1.03)

    # B: Weight Potentiation
    ax = axes[0, 1]
    style_ax(ax, grid=True)
    tw = np.linspace(0, 3.0, len(d05["w_plastic"]))
    ax.plot(tw, d05["w_plastic"], color=BLUE, label=r"Plastic ($\eta=0.08$)")
    ax.plot(tw, d05["w_frozen"], "--", color=RED, label=r"Frozen ($\eta=0$)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Mean $w_{I\to E}$ (nS)")
    ax.set_title("Inhibitory Weight Potentiation")
    ax.legend(loc="center right", fontsize=6.0)
    panel_label(ax, "B")

    # C: Multi-seed Homeostatic Rate Drop
    ax = axes[1, 0]
    style_ax(ax, grid=True)
    seeds = np.arange(1, 4)
    w = 0.32
    ax.bar(seeds - w / 2, d05["r_early"], width=w, color=ORANGE, label="Early (0-0.5s)")
    ax.bar(seeds + w / 2, d05["r_late"], width=w, color=GREEN, label="Late (2.5-3.0s)")
    ax.set_ylim(0, max(d05["r_early"]) * 1.25)
    ax.set_xticks(seeds)
    ax.set_xticklabels(["Seed 1", "Seed 2", "Seed 3"])
    ax.set_ylabel("Excitatory Rate (Hz)")
    ax.set_title("Homeostatic Suppression (3 Seeds)")
    ax.legend(loc="upper right", ncol=2, fontsize=5.8)
    panel_label(ax, "C")

    # D: Positive / Negative / Boundary Control Contrast
    ax = axes[1, 1]
    style_ax(ax, grid=True)
    cats = ["Plastic\n(3-seed mean)", "Frozen\n" + r"$(\eta=0)$", "Zero-Drive\n(control)"]
    zero_drive = _scorecard_check("R05", "bnd_zero_drive_zero_drift")
    vals = [float(np.mean(d05["r_late"])), float(np.mean(d05["r_frozen"])), zero_drive]
    bars = ax.bar(cats, vals, color=[GREEN, RED, GRAY], width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f} Hz", ha="center", va="bottom", fontsize=6.3)
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_ylabel("Late Excitatory Rate (Hz)")
    ax.set_title("Control Contrasts")
    panel_label(ax, "D")

    return save_fig(fig, out_dir / "fig04.pdf")


def build_fig05(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 5: Microcircuit Dynamical Regimes with E/I Spike Rasters (Worked Example 3)."""
    fig = plt.figure(figsize=(7.2, 4.75), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    br = np.load(BRUNEL_RASTER_PATH, allow_pickle=False)

    regimes = [
        ("SR", "SR (g=3.0, eta=2.0)", gs[0, 0], "A"),
        ("SI_fast", "SI-fast (g=6.0, eta=4.0)", gs[0, 1], "B"),
        ("AI", "AI (g=5.0, eta=2.0)", gs[0, 2], "C"),
        ("SI_slow", "SI-slow (g=4.5, eta=0.9)", gs[1, 0], "D"),
    ]
    for key, ttl, cell, lbl in regimes:
        ax = fig.add_subplot(cell)
        style_ax(ax, grid=False)
        ts = br[f"{key}_t_ms"]
        nids = br[f"{key}_nid"]
        e_mask = nids < 120
        ax.scatter(ts[e_mask], nids[e_mask], s=1.0, color=BLUE, alpha=0.75, rasterized=True, label="Excitatory (E)")
        ax.scatter(ts[~e_mask], nids[~e_mask], s=1.0, color=ORANGE, alpha=0.85, rasterized=True, label="Inhibitory (I)")
        ax.set_xlim(0, 200)
        ax.set_ylim(0, 150)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Neuron Index")
        ax.set_title(ttl, fontsize=7.6)
        panel_label(ax, lbl)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, markerscale=2.5, fontsize=6.5, bbox_to_anchor=(0.5, 1.035))

    # E: Brunel Control Summary (computed from brunel_rasters.npz + R06 scorecard)
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid=True)
    lbls = ["SR", "SI-f", "AI", "SI-s", "g=0", r"$\eta=.3$"]
    rates = [
        float(np.mean(br["SR_rate_hz"])),
        float(np.mean(br["SI_fast_rate_hz"])),
        float(np.mean(br["AI_rate_hz"])),
        float(np.mean(br["SI_slow_rate_hz"])),
        _scorecard_check("R06", "neg_g_zero_runaway"),
        _scorecard_check("R06", "bnd_subthreshold_silent"),
    ]
    cols = [BLUE, ORANGE, CYAN, PURPLE, RED, GRAY]
    ax.bar(lbls, rates, color=cols, width=0.6)
    ax.set_ylabel("Mean Rate (Hz)")
    ax.set_title("Brunel Regimes & Controls")
    ax.tick_params(axis="x", labelsize=6.2)
    panel_label(ax, "E")

    # F: 1000-cell Izhikevich E/I Raster (from worked_examples.py)
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, grid=False)
    t_1k = br["izh1k_t_ms"]
    n_1k = br["izh1k_nid"]
    e_1k = br["izh1k_is_exc"]
    ax.scatter(t_1k[e_1k], n_1k[e_1k], s=0.9, color=BLUE, alpha=0.65, rasterized=True, label="E")
    ax.scatter(t_1k[~e_1k], n_1k[~e_1k], s=0.9, color=ORANGE, alpha=0.75, rasterized=True, label="I")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 1000)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron Index")
    ax.set_title("Izhikevich 1k E/I Raster")
    panel_label(ax, "F")

    return save_fig(fig, out_dir / "fig05.pdf")


def build_fig06(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 6: Population & Laminar Models with Circuit Schematics."""
    fig = plt.figure(figsize=(7.2, 4.75), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    d07 = _load_traces("R07")
    d08 = _load_traces("R08")
    d09 = _load_traces("R09")

    # A: Circuit schematics for WC, JR, and Laminar models
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _box(ax, 0.05, 0.69, 0.90, 0.25, "Wilson-Cowan", r"$E \leftrightarrow I$ rate loop", TINT_BLUE, BLUE, fs_t=6.9, fs_s=5.8)
    _box(ax, 0.05, 0.37, 0.90, 0.25, "Jansen-Rit Column", r"Pyramidal $\leftrightarrow E_{\mathrm{ex}}, I_{\mathrm{in}}$", TINT_PURPLE, PURPLE, fs_t=6.9, fs_s=5.8)
    _box(ax, 0.05, 0.05, 0.90, 0.25, "Laminar Cortical Motif", r"L2/3 ($\gamma$) $\leftrightarrow$ L5/6 ($\alpha$)", TINT_ORANGE, ORANGE, fs_t=6.9, fs_s=5.8)
    ax.set_title("Population Circuit Motifs")
    panel_label(ax, "A", x=-0.06, y=1.03)

    # B: Wilson-Cowan Bistable Hysteresis
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid=True)
    ax.plot(d07["p_sweep"], d07["up_e"], "o-", color=BLUE, ms=2.6, label="Up sweep")
    ax.plot(d07["p_sweep"], d07["down_e"], "s--", color=ORANGE, ms=2.6, label="Down sweep")
    ax.set_xlabel(r"Input $P_E$")
    ax.set_ylabel("Steady Activity E")
    ax.set_title("Wilson-Cowan Hysteresis")
    ax.legend(loc="upper left", fontsize=6.0)
    panel_label(ax, "B")

    # C: Wilson-Cowan Hopf Limit Cycle
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid=True)
    r_lc = d07["r_lc"]
    r_no = d07["r_no_ei"]
    t7 = np.linspace(0, 1.0, len(r_lc))
    ax.plot(t7, r_lc[:, 0], color=CYAN, label=r"$w_{EI}>0$ (6 Hz)")
    ax.plot(t7, r_no[:, 0], "--", color=GRAY, label=r"$w_{EI}=0$ (flat)")
    ax.set_ylim(min(np.min(r_lc[:, 0]), np.min(r_no[:, 0])) - 0.15, np.max(r_lc[:, 0]) * 1.50)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("E Activity")
    ax.set_title("Hopf Oscillation")
    ax.legend(loc="upper center", ncol=2, fontsize=5.8)
    panel_label(ax, "C")

    # D: Jansen-Rit Bifurcation Sequence
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid=True)
    t8 = np.arange(3000) * 0.1
    ax.plot(t8, d08["eeg_68"][:3000] + 15.0, color=GRAY, lw=0.75, label="C=68")
    ax.plot(t8, d08["eeg_135"][:3000], color=BLUE, lw=0.75, label="C=135 (alpha)")
    ax.plot(t8, d08["eeg_675"][:3000] - 18.0, color=PURPLE, lw=0.75, label="C=675 (sw)")
    ax.set_ylim(top=float(np.max(d08["eeg_68"][:3000] + 15.0)) + 44.0)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Offset EEG (mV)")
    ax.set_title("Jansen-Rit Regimes")
    ax.legend(loc="upper center", ncol=3, fontsize=5.3, columnspacing=0.6, handlelength=1.1)
    panel_label(ax, "D")

    # E: Mejias Laminar Spectra (L2/3 gamma vs L5/6 alpha)
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid=True)
    rc = d09["r_coupled"]
    f = np.fft.rfftfreq(rc.shape[0], d=0.0001)
    p_sup = np.abs(np.fft.rfft(rc[:, 0] - np.mean(rc[:, 0]))) ** 2
    p_inf = np.abs(np.fft.rfft(rc[:, 2] - np.mean(rc[:, 2]))) ** 2
    m = (f >= 2) & (f <= 65)
    ax.semilogy(f[m], p_sup[m] / np.max(p_sup[m]), color=BLUE, label=r"L2/3 ($\gamma$)")
    ax.semilogy(f[m], p_inf[m] / np.max(p_inf[m]), color=ORANGE, label=r"L5/6 ($\alpha$)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Norm. PSD")
    ax.set_title("Laminar Spectra", pad=8)
    ax.legend(loc="upper right", fontsize=5.8)
    panel_label(ax, "E")

    # F: Interlaminar Alpha Injection
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, grid=True)
    seeds = np.arange(1, 4)
    w = 0.32
    ax.bar(seeds - w / 2, d09["alpha_coupled"], width=w, color=PURPLE, label="Coupled")
    ax.bar(seeds + w / 2, d09["alpha_iso"], width=w, color=GRAY, label="Isolated")
    ax.set_xticks(seeds)
    ax.set_xticklabels(["S1", "S2", "S3"])
    ax.set_ylabel(r"L2/3 $\alpha$-Band Power")
    ax.set_title("Interlaminar Alpha Injection")
    ax.legend(loc="upper right", fontsize=6.0)
    panel_label(ax, "F")

    return save_fig(fig, out_dir / "fig06.pdf")


def build_fig07(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 7: Extracellular Potentials & Volume Conduction (Worked Example 4)."""
    fig = plt.figure(figsize=(7.2, 4.65), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    d10 = _load_traces("R10")
    d11 = _load_traces("R11")
    d12 = _load_traces("R12")

    # A: Physical source, electrode, and layered conductivity geometry schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Layered conductivity background
    ax.add_patch(patches.Rectangle((0.05, 0.50), 0.90, 0.42, facecolor=TINT_BLUE, edgecolor="none"))
    ax.add_patch(patches.Rectangle((0.05, 0.08), 0.90, 0.42, facecolor=TINT_ORANGE, edgecolor="none"))
    ax.plot([0.05, 0.95], [0.50, 0.50], "--", color=DARK, lw=0.9)
    ax.text(0.92, 0.85, r"$\sigma_1$", ha="right", fontsize=7.0, color=BLUE, fontweight="bold")
    ax.text(0.92, 0.14, r"$\sigma_2$", ha="right", fontsize=7.0, color=ORANGE, fontweight="bold")
    # Dendritic/somatic dipole
    ax.plot([0.32, 0.32], [0.28, 0.72], color=DARK, lw=2.2)
    ax.scatter([0.32], [0.72], s=30, color=BLUE, zorder=5)
    ax.scatter([0.32], [0.28], s=45, color=RED, zorder=5)
    ax.text(0.18, 0.72, r"$-I$", fontsize=7.0, color=BLUE, va="center")
    ax.text(0.18, 0.28, r"$+I$", fontsize=7.0, color=RED, va="center")
    # Linear electrode shank
    ax.plot([0.65, 0.65], [0.16, 0.84], color=GRAY, lw=1.6)
    for y_c in np.linspace(0.20, 0.80, 6):
        ax.scatter([0.65], [y_c], s=14, color=GOLD, edgecolor=DARK, linewidth=0.5, zorder=6)
    ax.text(0.65, 0.88, "Probe", ha="center", fontsize=6.5, color=DARK)
    ax.set_title("Source-Electrode Geometry")
    panel_label(ax, "A", x=-0.14, y=1.03)

    # B: Holt-Koch Line-Source Dipole LFP
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid=True)
    ax.plot(d10["prof_pk"], d10["contacts"], "o-", color=BLUE, ms=3.0)
    ax.axvline(0.0, ls=":", color=GRAY, lw=0.9)
    ax.invert_yaxis()
    ax.margins(x=0.10, y=0.08)
    ax.set_xlabel(r"Peak LFP (mV, $s_{\mathrm{dipolar}}$, $I=1\,\mathrm{nA}$)")
    ax.set_ylabel(r"Depth ($\mu$m)")
    ax.set_title("Line-Source Dipole LFP")
    panel_label(ax, "B")

    # C: Segment Refinement Convergence
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid=True)
    segs = np.array([15, 30, 60])
    ax.loglog(segs, d10["seg_errs"], "s-", color=CYAN)
    ax.margins(x=0.10, y=0.10)
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks([15, 30, 60])
    ax.set_xticklabels(["15", "30", "60"])
    ax.set_xlabel("Line Segments")
    ax.set_ylabel("Relative Error")
    ax.set_title("Line-Source Refinement")
    panel_label(ax, "C")

    # D: Layered 1D Poisson Potential
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid=True)
    z_lay = np.linspace(0, 1, len(d11["phi_lay"]))
    ax.plot(z_lay, d11["phi_lay"], color=PURPLE, lw=1.6)
    ax.axvline(0.5, ls="--", color=GRAY, lw=0.9, label=r"$\sigma: 0.2 \to 0.6$")
    ax.set_xlabel("Normalized Depth z")
    ax.set_ylabel(r"Potential $\phi$ (proxy)")
    ax.set_title("Layered 1D Poisson Solve")
    ax.legend(loc="upper right", fontsize=6.0)
    panel_label(ax, "D")

    # E: Linden Spatial Reach
    ax = fig.add_subplot(gs[1, 1:])
    style_ax(ax, grid=True)
    r = d12["radii_pop"]
    ax.loglog(r, d12["pwr_corr"], "o-", color=BLUE, label="Correlated (Rc=1000 um)")
    ax.loglog(r, d12["pwr_uncorr"], "s--", color=ORANGE, label="Uncorrelated")
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks([100, 200, 400, 800, 1600])
    ax.set_xticklabels(["100", "200", "400", "800", "1600"])
    ax.set_xlabel(r"Population Radius ($\mu$m)")
    ax.set_ylabel(r"LFP Power (mV$^2$, $s_{\mathrm{physical}}$)")
    ax.set_title("Cable-Kernel LFP Spatial Reach")
    ax.legend(loc="lower right", fontsize=6.2)
    panel_label(ax, "E", x=-0.07)

    return save_fig(fig, out_dir / "fig07.pdf")


def build_fig08(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 8: Ephaptic Feedback (Worked Example 4)."""
    fig = plt.figure(figsize=(7.2, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    d13 = _load_traces("R13")

    # A: Spatial arrangement & field-mediated coupling schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    pts = [(0.22, 0.68), (0.50, 0.78), (0.76, 0.64), (0.35, 0.34), (0.66, 0.30)]
    for i, (x0, y0) in enumerate(pts):
        for j, (x1, y1) in enumerate(pts):
            if i < j:
                ax.plot([x0, x1], [y0, y1], ls="--", lw=0.8, color=PURPLE, alpha=0.55)
    for k, (x0, y0) in enumerate(pts):
        ax.scatter([x0], [y0], s=120, color=TINT_BLUE, edgecolor=BLUE, linewidth=1.2, zorder=5)
        ax.text(x0, y0, f"n{k+1}", ha="center", va="center", fontsize=6.2, fontweight="bold", color=DARK, zorder=6)
    ax.text(0.50, 0.10, r"$\Delta I_{\mathrm{eph},i} = \alpha\,C_m \sum_j W_{ij}(V_j - V_{\mathrm{rest}})$", ha="center", fontsize=6.8, color=DARK)
    ax.set_title("Spatial Ephaptic Coupling Kernel")
    panel_label(ax, "A", x=-0.04, y=1.03)

    # B: Uncoupled vs Coupled Subthreshold Traces
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid=True)
    vu = d13["v_uncoupled"]
    vc = d13["v_coupled"]
    t = np.arange(vu.shape[0]) * 0.1
    for k in range(min(4, vu.shape[1])):
        ax.plot(t, vu[:, k], color=GRAY, lw=0.75, alpha=0.65, label=r"$\alpha=0\ \mathrm{ms}^{-1}$" if k == 0 else None)
        ax.plot(t, vc[:, k], color=BLUE, lw=0.95, alpha=0.85, label=r"$\alpha=0.045\ \mathrm{ms}^{-1}$" if k == 0 else None)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Membrane V (mV)")
    ax.set_title("Ephaptic Synchronization")
    ax.legend(loc="lower right", fontsize=6.0)
    panel_label(ax, "B")

    # C: Pairwise Correlation vs Ephaptic Gain alpha
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid=True)
    alphas = d13["alphas"]
    corrs = d13["corrs_by_alpha"]
    ax.plot(alphas, corrs, "o-", color=BLUE, label="Coupled (3-seed mean)")
    ax.scatter([0.0], [corrs[0]], s=48, marker="x", color=RED, zorder=5, label=r"cutoff=$10^{-6}$ $\mu$m")
    ax.set_xlabel(r"Ephaptic Gain $\alpha$ (ms$^{-1}$)")
    ax.set_ylabel("Pairwise V Correlation")
    ax.set_title("Monotonic Coupling Gain")
    ax.legend(loc="upper left", fontsize=6.0)
    panel_label(ax, "C")

    # D: Membrane Potential Dispersion
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid=True)
    std_u = np.std(vu, axis=1)
    std_c = np.std(vc, axis=1)
    ax.plot(t, std_u, color=GRAY, lw=1.0, label=r"$\alpha=0\ \mathrm{ms}^{-1}$")
    ax.plot(t, std_c, color=PURPLE, lw=1.1, label=r"$\alpha=0.045\ \mathrm{ms}^{-1}$")
    ax.set_ylim(top=max(float(np.max(std_u)), float(np.max(std_c))) * 1.28)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Across-Cell Std(V) (mV)")
    ax.set_title("Subthreshold Dispersion")
    ax.legend(loc="upper right", fontsize=6.0)
    panel_label(ax, "D")

    return save_fig(fig, out_dir / "fig08.pdf")


def build_fig09(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 9: Numerical Methods & Accuracy (Poisson O(N), Hines Precision, x/(e^x-1), RK4)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), constrained_layout=True)

    # A: R11 O(dx^2) Poisson 1D grid convergence
    ax = axes[0, 0]
    style_ax(ax, grid=True)
    d11 = _load_traces("R11")
    n_grid = d11["n_grid"]
    errs = d11["errs"]
    ax.loglog(n_grid, errs, "o-", color=BLUE, label="Telescopic O(N) solve")
    ax.loglog(n_grid, errs[0] * (n_grid[0] / n_grid) ** 2, "--", color=GRAY, lw=1.0, label=r"$O(N^{-2})$ slope")
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks(n_grid)
    ax.set_xticklabels([str(int(v)) for v in n_grid])
    ax.set_xlabel("Grid Points N")
    ax.set_ylabel("Max Abs Error (mV)")
    ax.set_title("Poisson 1D Convergence")
    ax.legend(loc="upper right")
    panel_label(ax, "A")

    # B: Hines float32 vs float64 parity across C
    ax = axes[0, 1]
    style_ax(ax, grid=True)
    from jaxfne.emitters_hh import HHMorphology, make_hh_params, simulate_hh
    c_list = [4, 8, 16, 32]
    max_diffs_32 = []
    for c_cnt in c_list:
        parents = tuple([-1] + [(k - 1) // 2 for k in range(1, c_cnt)])
        morph = HHMorphology(parents=parents, length_um=(15.0,) * c_cnt, radius_um=(1.2,) * c_cnt, ra_ohmcm=3500.0)
        p32 = make_hh_params(["E", "Ig"])
        v32 = np.asarray(simulate_hh(p32, n_steps=40, dt_ms=0.05, morphology=morph, I_ext=jnp.asarray([10.0, 2.0], jnp.float32), record_v=True)["V_mV"])
        with jax.enable_x64():
            p64 = make_hh_params(["E", "Ig"])
            v64 = np.asarray(simulate_hh(p64, n_steps=40, dt_ms=0.05, morphology=morph, I_ext=jnp.asarray([10.0, 2.0], jnp.float64), record_v=True)["V_mV"])
        max_diffs_32.append(float(np.max(np.abs(v32 - v64))))
    ax.semilogy(c_list, max_diffs_32, "s-", color=ORANGE, label="float32 vs float64 Hines")
    ax.axhline(1e-3, ls="--", color=RED, lw=0.9, label="1e-3 mV bound")
    ax.set_ylim(2e-5, 2.5e-3)
    ax.set_xticks(c_list)
    ax.set_xticklabels([str(c) for c in c_list])
    ax.set_xlabel("Compartments C")
    ax.set_ylabel(r"Max $|V_{32} - V_{64}|$ (mV)")
    ax.set_title("Hines Tree Precision")
    ax.legend(loc="lower left")
    panel_label(ax, "B")

    # C: x / expm1(x) piecewise singularity stability
    ax = axes[1, 0]
    style_ax(ax, grid=True)
    from jaxfne.emitters_hh import _x_over_expm1
    xs = np.logspace(-10, 1, 200)
    vals_pos = np.array([float(_x_over_expm1(jnp.float32(x))) for x in xs])
    exact_pos = np.array([x / np.expm1(x) if abs(x) > 1e-12 else 1.0 - 0.5 * x for x in xs])
    rel_err = np.abs(vals_pos - exact_pos) / np.abs(exact_pos)
    ax.loglog(xs, np.maximum(rel_err, 1e-10), "-", color=CYAN, label="float32 (floor 1e-10)")
    ax.axvline(0.25, ls=":", color=GRAY, lw=1.0, label="Taylor cut (0.25)")
    ax.set_xlabel("x")
    ax.set_ylabel("Relative Error")
    ax.set_title(r"Piecewise $x/(e^x-1)$")
    ax.legend(loc="lower left", fontsize=5.8)
    panel_label(ax, "C")

    # D: R08 RK4 O(dt^4) convergence
    ax = axes[1, 1]
    style_ax(ax, grid=True)
    d08 = _load_traces("R08")
    dts = np.array([2.0, 1.0, 0.5])
    rk4_e = d08["rk4_errs"]
    ax.loglog(dts, rk4_e, "o-", color=PURPLE, label="Jansen-Rit RK4")
    ax.loglog(dts, rk4_e[0] * (dts / dts[0]) ** 4, "--", color=GRAY, lw=1.0, label=r"$O(\Delta t^4)$ slope")
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xticks([0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.5", "1.0", "2.0"])
    ax.set_xlabel(r"Step Size $\Delta t$ (ms)")
    ax.set_ylabel("Max Abs Error (mV)")
    ax.set_title("Fourth-Order RK4")
    ax.legend(loc="lower right")
    panel_label(ax, "D")

    return save_fig(fig, out_dir / "fig09.pdf")


def ad_relative_error(g_ad: np.ndarray, g_fd: np.ndarray) -> np.ndarray:
    """|AD - FD| / |FD|, NaN where both gradients are zero: |AD| below 1e-9 and |FD| below 1e-6 of the largest |FD|.

    A relative error has no meaning there; it only divides rounding noise by itself. FD keeps rounding noise near
    1e-8, so its limit is looser. A point where only one of the two is zero keeps its (large) error, and a value
    that is not finite raises."""
    g_ad, g_fd = np.asarray(g_ad), np.asarray(g_fd)
    if not (np.isfinite(g_ad).all() and np.isfinite(g_fd).all()):
        raise ValueError(f"gradient not finite: AD {g_ad}, FD {g_fd}")
    top = np.max(np.abs(g_fd))
    if top == 0.0:
        raise ValueError("every finite difference is zero: the loss does not depend on the parameter")
    zero = (np.abs(g_ad) < 1e-9 * top) & (np.abs(g_fd) < 1e-6 * top)
    return np.where(zero, np.nan, np.abs(g_ad - g_fd) / np.maximum(np.abs(g_fd), 1e-300))


def poisson_face_gradients() -> tuple[np.ndarray, np.ndarray]:
    """AD and central-FD gradients of the 1D Poisson loss with respect to the 40 face conductivities (Fig. 10A)."""
    from jaxfne.fields.solvers import experimental_poisson_1d
    with jax.enable_x64():
        n = 41
        dx = 0.05
        z = np.arange(n) * dx
        src = jnp.asarray(np.sin(2.0 * np.pi * z / (n * dx)), jnp.float64)
        src = src - jnp.mean(src)
        sig0 = jnp.asarray(np.where(np.arange(n - 1) < 20, 0.25, 0.55), jnp.float64)

        def loss_p(s_vec: jax.Array) -> jax.Array:
            phi, _, _ = experimental_poisson_1d(src, s_vec, dx, precision="float64")
            return jnp.sum(phi ** 2)

        g_ad = np.asarray(jax.grad(loss_p)(sig0))
        eps = 1e-6
        g_fd = np.zeros(n - 1)
        for i in range(n - 1):
            sp = sig0.at[i].add(eps)
            sm = sig0.at[i].add(-eps)
            g_fd[i] = (float(loss_p(sp)) - float(loss_p(sm))) / (2 * eps)
    return g_ad, g_fd


def hines_ad_errors() -> tuple[list[str], np.ndarray]:
    """Cell types and their AD-vs-FD relative errors on the C=16 Hines tree (Fig. 10B)."""
    from jaxfne.emitters_hh import HHMorphology, make_hh_params, simulate_hh
    with jax.enable_x64():
        c_cnt = 16
        parents = tuple([-1] + [(k - 1) // 2 for k in range(1, c_cnt)])
        morph = HHMorphology(parents=parents, length_um=(15.0,) * c_cnt, radius_um=(1.2,) * c_cnt, ra_ohmcm=3500.0)
        ctypes = ["E", "Ig", "Il"]
        p = make_hh_params(ctypes)
        i_ext0 = jnp.asarray([8.0, 3.0, 2.0], jnp.float64)

        def loss_hh(ie: jax.Array) -> jax.Array:
            v = simulate_hh(p, n_steps=30, dt_ms=0.05, morphology=morph, I_ext=ie, record_v=True)["V_mV"]
            return jnp.mean(v[-1] ** 2)

        g_hh_ad = np.asarray(jax.grad(loss_hh)(i_ext0))
        g_hh_fd = np.zeros(3)
        for j in range(3):
            ip = i_ext0.at[j].add(1e-6)
            im = i_ext0.at[j].add(-1e-6)
            g_hh_fd[j] = (float(loss_hh(ip)) - float(loss_hh(im))) / 2e-6
        hh_rel = ad_relative_error(g_hh_ad, g_hh_fd)
    return ctypes, hh_rel


def adex2comp_ad_error() -> float:
    """AD-vs-FD relative error of the two-compartment AdEx loss with respect to the coupling gc (Fig. 10D)."""
    from jaxfne.emitters_adex2comp import make_adex2comp_explicit_params, simulate_adex2comp
    with jax.enable_x64():
        p2_base = make_adex2comp_explicit_params(
            ["E"], Cs_pF=np.array([150.0]), Cd_pF=np.array([100.0]),
            gLs_nS=np.array([10.0]), gLd_nS=np.array([5.0]), gc_nS=np.array([25.0]),
            ELs_mV=np.array([-65.0]), ELd_mV=np.array([-65.0]),
        )
        i_d_ad = jnp.full((20, 1), 180.0, dtype=jnp.float64)

        def adex_loss(gc_val: jax.Array) -> jax.Array:
            p2_mod = p2_base._replace(gc_nS=jnp.full((1,), gc_val, dtype=jnp.float64))
            out_a = simulate_adex2comp(p2_mod, n_steps=20, dt_ms=0.1, decay="exp", I_ext_d_pA=i_d_ad, record_v=True)
            return jnp.sum(out_a["I_ax_solved_pA"] ** 2)

        gc0 = jnp.asarray(25.0, dtype=jnp.float64)
        g_ad_2c = float(jax.grad(adex_loss)(gc0))
        eps_2c = 1e-6
        g_fd_2c = (float(adex_loss(gc0 + eps_2c)) - float(adex_loss(gc0 - eps_2c))) / (2.0 * eps_2c)
    return float(ad_relative_error(np.array([g_ad_2c]), np.array([g_fd_2c]))[0])


def build_fig10(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 10: Automatic Differentiation Checks & a Short Tuning Run (Worked Example 5)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), constrained_layout=True)

    # A: Poisson 1D AD vs Central FD
    ax = axes[0, 0]
    style_ax(ax, grid=True)
    g_ad, g_fd = poisson_face_gradients()
    n = g_ad.size + 1
    ax.plot(np.arange(n - 1), g_ad, color=BLUE, lw=1.5, label="AD (jax.grad)")
    ax.plot(np.arange(n - 1)[::2], g_fd[::2], "o", color=ORANGE, ms=3.2, label="Central FD")
    ax.set_xlabel("Face Index")
    ax.set_ylabel(r"$\partial \mathcal{L} / \partial \sigma_{i+1/2}$")
    ax.set_title("Poisson 1D Adjoint Gradient")
    ax.legend(loc="lower right", fontsize=6.0)
    panel_label(ax, "A")

    # B: Hines C=16 AD vs FD across cell types
    ax = axes[0, 1]
    style_ax(ax, grid=True)
    ctypes, hh_rel = hines_ad_errors()
    ax.bar(ctypes, hh_rel, color=[BLUE, CYAN, ORANGE], width=0.48)
    ax.set_xticks(np.arange(len(ctypes)))
    ax.set_xticklabels([r"$E$", r"$I_g$", r"$I_l$"])
    ax.set_yscale("log")
    ax.set_ylim(1e-11, 1e-4)
    ax.set_ylabel("AD vs FD Rel. Error")
    ax.set_title("Hines Tree (C=16) AD Agreement")
    panel_label(ax, "B")

    # C: Live Model.tune() Optax Adam Trajectory (with rate_targets)
    ax = axes[1, 0]
    style_ax(ax, grid=True)
    import jaxfne as jf
    cfg_t = (
        jf.configuration()
        .network(n=32)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="lp", n_contacts=4)
    )
    m_t = jf.construct(cfg_t)
    obj_t = jf.rate_targets({"all": list(range(32))}, {"all": 15.0})
    opt_t = jf.optax_adam(learning_rate=0.05, differentiability_status="declared_surrogate")
    res_t = m_t.tune(
        objectives=obj_t,
        optimizer=opt_t,
        simulation=jf.simulation(duration_ms=50.0, dt_ms=0.1, seed=0),
        parameter="drive_gain",
        steps=12,
    )
    hist = res_t.summary.get("gradient_history", [])
    losses = [float(h["loss"]) for h in hist if "loss" in h and np.isfinite(h["loss"])]
    steps_t = np.arange(1, len(losses) + 1)
    ax.plot(steps_t, losses, "o-", color=PURPLE, ms=3.5)
    ax.set_ylim(0.0, 1.2 * max(losses))  # from zero: the change is about 2%
    ax.set_yticks([0.0, 0.1, 0.2])
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Objective Loss")
    ax.set_title("Model.tune() Optax Trajectory")
    ins = ax.inset_axes([0.24, 0.17, 0.70, 0.42])
    style_ax(ins, grid=True)
    ins.plot(steps_t, losses, "o-", color=PURPLE, ms=2.5, lw=1.0)
    ins.set_title("Enlarged loss axis", fontsize=6.5, fontweight="normal", pad=2)
    ins.tick_params(labelsize=6)
    panel_label(ax, "C")

    # D: AD Verification Summary across Operators (live computed)
    ax = axes[1, 1]
    style_ax(ax, grid=True)
    from jaxfne.emitters_hh import _x_over_expm1
    with jax.enable_x64():
        x_test = jnp.asarray(0.1, jnp.float64)
        g_expm1_ad = float(jax.grad(lambda z: _x_over_expm1(z))(x_test))
        ex = 0.1
        g_expm1_exact = (np.expm1(ex) - ex * np.exp(ex)) / (np.expm1(ex) ** 2)
        expm1_rel = abs(g_expm1_ad - g_expm1_exact) / abs(g_expm1_exact)
    p_rel = float(np.nanmax(ad_relative_error(g_ad, g_fd)))
    adex2c_rel = adex2comp_ad_error()
    ops = ["Poisson 1D", "Hines C=16", "AdEx2Comp", r"$x/(e^x-1)$"]
    errs_ad = [p_rel, float(np.max(hh_rel)), adex2c_rel, expm1_rel]
    ax.barh(ops, errs_ad, color=[BLUE, CYAN, ORANGE, GREEN], height=0.52)
    ax.set_xscale("log")
    ax.set_xlim(1e-16, 5e-5)
    ax.axvline(1e-5, ls="--", color=RED, lw=0.9, label=r"$10^{-5}$ bound")
    ax.set_xlabel("Max AD vs Reference Rel. Error")
    ax.set_title("Cross-Operator AD Accuracy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), fontsize=6.0)
    panel_label(ax, "D")

    return save_fig(fig, out_dir / "fig10.pdf")


def build_fig11(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 11: Computational Performance, Memory Scaling & Downsampled Recording."""
    fig = plt.figure(figsize=(7.2, 4.75), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    b0 = json.loads(BENCH_BASE.read_text())["benchmarks"]
    b2 = json.loads(BENCH_P2.read_text())["benchmarks"]

    # A: Absolute baseline vs optimized warm runtimes with speedup annotations
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid=True)
    names = ["Poisson\nN=1024", "Jansen-\nRit", "Poisson\nN=256", "Rate\n(CPU)"]
    keys = ["poisson_1d_N1024", "jansen_rit_1000", "poisson_1d_N256", "rate_N32_2000"]
    t_old = [b0[k]["warm_med_s"] * 1e3 for k in keys]
    t_new = [b2[k]["warm_med_s"] * 1e3 for k in keys]
    x = np.arange(len(keys))
    w = 0.34
    ax.bar(x - w / 2, t_old, width=w, color=GRAY, label="Baseline (dense/uncached)")
    bars = ax.bar(x + w / 2, t_new, width=w, color=BLUE, label="Optimized (v0.5.13)")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 2200.0)
    for idx, (b, v0, v1) in enumerate(zip(bars, t_old, t_new)):
        lbl_sp = f"{v0/v1:.2f}x" if v0 / v1 < 20 else f"{v0/v1:.1f}x"
        ax.text(idx, max(v0, v1) * 1.18, lbl_sp, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.2)
    ax.set_ylabel("Warm Runtime (ms)")
    ax.set_title("Runtime & Speedup", pad=8)
    ax.legend(loc="upper right", fontsize=5.8)
    panel_label(ax, "A")

    # B: Poisson 1D O(N) vs Dense Baseline
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid=True)
    ns = np.array([41, 256, 1024])
    t0_p = [b0[f"poisson_1d_N{n}"]["warm_med_s"] * 1e3 for n in ns]
    t2_p = [b2[f"poisson_1d_N{n}"]["warm_med_s"] * 1e3 for n in ns]
    ax.loglog(ns, t0_p, "o--", color=GRAY, label="Dense lstsq")
    ax.loglog(ns, t2_p, "s-", color=BLUE, label="Telescopic O(N)")
    ax.set_xlabel("Grid Size N")
    ax.set_ylabel("GPU Warm Time (ms)")
    ax.set_title("Poisson 1D Scaling")
    ax.legend(loc="upper left", fontsize=6.0)
    panel_label(ax, "B")

    # C: AdEx2Comp CPU/GPU 4000 neurons (loaded from phase_b_{cpu,gpu}.json)
    ax = fig.add_subplot(gs[0, 2])
    style_ax(ax, grid=True)
    pb_cpu = json.loads(PHASE_B_CPU_PATH.read_text(encoding="utf-8"))
    pb_gpu = json.loads(PHASE_B_GPU_PATH.read_text(encoding="utf-8"))
    pb_qual_mem = json.loads(PHASE_B_QUAL_PATH.read_text(encoding="utf-8"))["isolated_vmhwm"]
    modes = ["Spikes", "Voltage"]
    cpu_t = [pb_cpu["spikes_only"]["adex2comp"]["steady_median_s"], pb_cpu["record_v"]["adex2comp"]["steady_median_s"]]
    gpu_t = [pb_gpu["spikes_only"]["adex2comp"]["steady_median_s"], pb_gpu["record_v"]["adex2comp"]["steady_median_s"]]
    x2 = np.arange(2)
    ax.bar(x2 - w / 2, cpu_t, width=w, color=GRAY, label="CPU")
    ax.bar(x2 + w / 2, gpu_t, width=w, color=BLUE, label="GPU")
    ax.set_xticks(x2)
    ax.set_xticklabels(modes)
    ax.set_ylabel("Wall Time (s)")
    ax.set_title("AdEx2Comp 4k (3.9-7.8x)")
    ax.legend(loc="upper left", fontsize=6.0)
    panel_label(ax, "C")

    # D: VmHWM Peak Process Memory (loaded from phase_b_closure_qual.json)
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid=True)
    mem_modes = ["Spikes", "Stream", "Voltage"]
    cpu_m = [
        pb_qual_mem["cpu"]["adex2comp_spikes"]["vm_hwm_mib"],
        pb_qual_mem["cpu"]["adex2comp_streaming"]["vm_hwm_mib"],
        pb_qual_mem["cpu"]["adex2comp_record_v"]["vm_hwm_mib"],
    ]
    gpu_m = [
        pb_qual_mem["gpu"]["adex2comp_spikes"]["vm_hwm_mib"],
        pb_qual_mem["gpu"]["adex2comp_streaming"]["vm_hwm_mib"],
        pb_qual_mem["gpu"]["adex2comp_record_v"]["vm_hwm_mib"],
    ]
    xm = np.arange(3)
    ax.bar(xm - w / 2, cpu_m, width=w, color=ORANGE, label="CPU VmHWM")
    ax.bar(xm + w / 2, gpu_m, width=w, color=CYAN, label="GPU Host")
    ax.set_xticks(xm)
    ax.set_xticklabels(mem_modes, fontsize=6.5)
    ax.set_ylabel("Peak VmHWM (MiB)")
    ax.set_title("Process Peak Memory")
    ax.legend(loc="upper left", fontsize=5.8)
    panel_label(ax, "D")

    # E: Analytical 4k-cell float32 voltage trace-buffer scaling (160 MB / stride)
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid=True)
    strides = np.array([1, 2, 5, 10, 20, 50])
    buf_mb = (4000 * 10000 * 4 / 1e6) / strides
    ax.loglog(strides, buf_mb, "o-", color=PURPLE, label="160 MB / stride")
    ax.set_xlabel("Record Stride (steps)")
    ax.set_ylabel("Buffer Size (MB)")
    ax.set_title("Trace-Buffer Scaling", pad=8)
    ax.legend(loc="upper right", fontsize=5.8)
    panel_label(ax, "E")

    # F: Cold vs Warm JIT Latency
    ax = fig.add_subplot(gs[1, 2])
    style_ax(ax, grid=True)
    jkeys = ["poisson_1d_N1024", "jansen_rit_1000", "izhikevich_edge_N128_E1024_500"]
    jlbl = ["Poisson", "Jansen-Rit", "Izhikevich"]
    cold = [b2[k]["cold_s"] for k in jkeys]
    warm = [b2[k]["warm_med_s"] for k in jkeys]
    xj = np.arange(3)
    ax.bar(xj - w / 2, cold, width=w, color=GOLD, label="Initial (JIT)")
    ax.bar(xj + w / 2, warm, width=w, color=BLUE, label="Warm")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 4.0)
    ax.set_xticks(xj)
    ax.set_xticklabels(jlbl, fontsize=6.3)
    ax.set_ylabel("Latency (s)")
    ax.set_title("Compilation vs Execution")
    ax.legend(loc="upper right", fontsize=5.8)
    panel_label(ax, "F")

    return save_fig(fig, out_dir / "fig11.pdf")


def build_fig12(out_dir: Path) -> tuple[int, list[str]]:
    """Fig 12: Closed-Loop Experimental Design, Identifiability & 5-Seed Inverse Recovery."""
    fcl = json.loads((SCORECARD_PATH.parent / "flagship_closed_loop.json").read_text(encoding="utf-8"))
    ms = json.loads(MULTISEED_PATH.read_text(encoding="utf-8"))
    prof = fcl["profiles"]
    ident = fcl["identifiability"]

    fig, axes = plt.subplots(2, 3, figsize=(7.14, 4.9), constrained_layout=True)

    # A: Full Experimental Configuration Schematic (actual z_dend/z_soma, sigma boundary, contacts, stimuli)
    ax = axes[0, 0]
    ax.set_xlim(-0.1, 2.25)
    ax.set_ylim(2.25, -0.05)
    style_ax(ax, grid=False)
    ax.axhspan(0.0, 1.0, facecolor=TINT_BLUE, alpha=0.65)
    ax.axhspan(1.0, 2.25, facecolor=TINT_ORANGE, alpha=0.55)
    ax.axhline(1.0, ls="--", color=DARK, lw=0.8)
    ax.text(2.15, 0.14, r"$\sigma_0$", ha="right", fontsize=6.8, color=BLUE, fontweight="bold")
    ax.text(0.05, 1.88, r"$r_\sigma \sigma_0$", ha="left", fontsize=6.8, color=ORANGE, fontweight="bold")
    z_dend = np.array([3, 4, 5, 6, 3, 5, 4, 6, 4, 5, 6, 7, 3, 5, 6, 7]) * 0.1
    z_soma = np.array([12, 13, 14, 15, 13, 14, 15, 12, 13, 14, 15, 16, 12, 14, 15, 16]) * 0.1
    xs_n = np.linspace(0.05, 1.25, 16)
    for xk, zd, zs in zip(xs_n, z_dend, z_soma):
        ax.plot([xk, xk], [zd, zs], color=DARK, lw=0.8, alpha=0.8)
        ax.scatter([xk], [zs], s=10, color=RED, zorder=4)
    train_z = np.array([2, 4, 6, 9, 12, 15, 17, 19]) * 0.1
    held_z = np.array([3, 7, 13, 16]) * 0.1
    ax.scatter(np.full_like(train_z, 1.65), train_z, s=20, color=GREEN, edgecolor=DARK, linewidth=0.5, label="Train (8)")
    ax.scatter(np.full_like(held_z, 1.65), held_z, s=20, marker="^", color=PURPLE, edgecolor=DARK, linewidth=0.5, label="Held-out (4)")
    ax.set_xticks([])
    ax.set_ylabel("Cortical Depth z (mm)")
    ax.set_title("Experimental Geometry", pad=7)
    ax.legend(loc="lower right", ncol=2, fontsize=5.8, frameon=False)
    panel_label(ax, "A", x=-0.16, y=1.06)

    # B: Forward Closed-Loop LFP Depth Profile
    ax = axes[0, 1]
    style_ax(ax, grid=True)
    z_mm = np.asarray(prof["z_mm"], dtype=float)
    ax.plot(np.asarray(prof["phi_true_depth"], dtype=float) * 1e3, z_mm, "o-", color=BLUE, ms=2.4, lw=1.4, label=r"Ephaptic ($\alpha^*$)")
    ax.plot(np.asarray(prof["phi_noeph_depth"], dtype=float) * 1e3, z_mm, "--", color=ORANGE, lw=1.2, label=r"No eph. ($\alpha=0$)")
    ax.plot(np.asarray(prof["phi_isopot_depth"], dtype=float) * 1e3, z_mm, ":", color=PURPLE, lw=1.3, label=r"Isopot. ($10^4$ nS)")
    ax.plot(np.asarray(prof["phi_decoupled_depth"], dtype=float) * 1e3, z_mm, "-", color=GRAY, lw=1.0, label=r"Decoupled ($g_c=0$)")
    ax.invert_yaxis()
    ax.set_xlabel(r"Peak LFP $\phi$ ($\mu$V proxy)")
    ax.set_ylabel("Depth z (mm)")
    ax.set_title("Forward Depth Profile", pad=7)
    ax.legend(loc="lower right", fontsize=5.8)
    panel_label(ax, "B", x=-0.16, y=1.06)

    # C: Noise-Whitened Sensitivity & Fisher Information Conditioning
    ax = axes[0, 2]
    style_ax(ax, grid=True)
    sv1 = np.asarray(ident["sv_single_condition"], dtype=float)
    sv2 = np.asarray(ident["sv_multi_condition"], dtype=float)
    ks = np.arange(1, len(sv1) + 1)
    c1 = float(ident["cond_single"])
    c2 = float(ident["cond_multi"])
    e1 = int(np.floor(np.log10(c1)))
    e_f1 = int(np.floor(np.log10(c1 ** 2)))
    ax.semilogy(ks, sv1, "s--", color=RED, ms=3.8, label=rf"P1: $\kappa_2(J_w)={c1 / (10**e1):.2f}\times 10^{{{e1}}}$")
    ax.semilogy(ks, sv2, "o-", color=BLUE, ms=3.8, label=rf"P2: $\kappa_2(J_w)={c2:.2f}$")
    ax.text(0.96, 0.94, rf"$\kappa_2(\mathcal{{I}}): {(c1**2) / (10**e_f1):.2f}\times 10^{{{e_f1}}} \to {c2**2:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color=DARK)
    ax.set_xticks(ks)
    ax.set_xlabel("Singular Mode k")
    ax.set_ylabel(r"Singular Value $\sigma_k(J_w)$")
    ax.set_title("Sensitivity Spectrum", pad=7)
    ax.legend(loc="lower left", fontsize=5.8)
    panel_label(ax, "C", x=-0.16, y=1.06)

    # D: Coupled Temporal AD vs Central FD Parity
    ax = axes[1, 0]
    style_ax(ax, grid=True)
    plabels = [r"$I_{\mathrm{drive}}$", r"$\sigma_0$", r"$r_\sigma$", r"$g_c$", r"$\alpha$"]
    ad_err = np.asarray(fcl["ad_vs_fd_rel_err"], dtype=float)
    xp = np.arange(len(plabels))
    ax.bar(xp, ad_err, color=CYAN, width=0.55)
    ax.set_yscale("log")
    ax.axhline(1e-6, ls="--", color=RED, lw=0.9, label="1e-6 bound")
    ax.set_xticks(xp)
    ax.set_xticklabels(plabels, fontsize=7.0)
    ax.set_ylim(1e-12, 1e-5)
    ax.set_ylabel("AD vs FD Rel. Error")
    ax.set_title("AD vs FD Gradient Agreement", pad=7)
    ax.legend(loc="upper left", fontsize=5.8)
    panel_label(ax, "D", x=-0.16, y=1.06)

    # E: 5-Seed Parameter Recovery Error (median +/- min-max range; safe on log scale)
    ax = axes[1, 1]
    style_ax(ax, grid=True)
    p1_mat = np.array([r["p1_rel_err_pct"] for r in ms["per_seed"]], dtype=float)
    p2_mat = np.array([r["p2_rel_err_pct"] for r in ms["per_seed"]], dtype=float)
    p1_med = np.median(p1_mat, axis=0)
    p2_med = np.median(p2_mat, axis=0)
    p1_yerr = [np.maximum(p1_med - p1_mat.min(axis=0), 0.0), np.maximum(p1_mat.max(axis=0) - p1_med, 0.0)]
    p2_yerr = [np.maximum(p2_med - p2_mat.min(axis=0), 0.0), np.maximum(p2_mat.max(axis=0) - p2_med, 0.0)]
    w = 0.36
    ax.bar(xp - w / 2, p1_med, yerr=p1_yerr, width=w, color=RED, capsize=2, label="P1 (med, range)")
    ax.bar(xp + w / 2, p2_med, yerr=p2_yerr, width=w, color=GREEN, capsize=2, label="P2 (med, range)")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 450.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabels, fontsize=7.0)
    ax.set_ylabel("Recovery Error (%)")
    ax.set_title("5-Seed Parameter Recovery", pad=7)
    ax.legend(loc="upper right", fontsize=5.8)
    panel_label(ax, "E", x=-0.16, y=1.06)

    # F: Mechanistic Discrimination (5-seed median Denoised Train vs Held-Out NRMSE, symmetric refits)
    ax = axes[1, 2]
    style_ax(ax, grid=True)
    ms_models = ms["models"]
    m_keys = ["p2", "p1", "noeph_p2", "isopot_p2"]
    m_names = ["Ident.\n(P2)", "Pract. Unid.\n(P1)", r"No Eph." + "\n(refit)", "Isopot.\n(refit)"]
    tr_nrmse = [ms_models[k]["train_clean_nrmse"]["median"] for k in m_keys]
    ho_nrmse = [ms_models[k]["heldout_nrmse"]["median"] for k in m_keys]
    xm = np.arange(len(m_keys))
    ax.bar(xm - w / 2, tr_nrmse, width=w, color=BLUE, label="Denoised Train")
    ax.bar(xm + w / 2, ho_nrmse, width=w, color=PURPLE, label="Held-Out")
    ax.set_yscale("log")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_names, fontsize=5.8)
    ax.set_ylim(2e-4, 2.5)
    ax.set_ylabel("Median NRMSE")
    ax.set_title("Held-Out Discrimination", pad=7)
    ax.legend(loc="upper left", fontsize=5.8)
    panel_label(ax, "F", x=-0.16, y=1.06)

    return save_fig(fig, out_dir / "fig12.pdf")


def build_fig_workflows(out_dir: Path) -> tuple[int, list[str]]:
    """Build fig_standard_workflows.pdf: Reference JaxFNE Modeling Workflows & 9-Step Protocol."""
    fig, ax = plt.subplots(figsize=(7.15, 3.55))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.30)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, tc: str = DARK) -> None:
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=3,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top",
                fontsize=6.5, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                fontsize=5.9, color="#222222", linespacing=1.18, zorder=4)

    def diamond(cx: float, cy: float, rx: float, ry: float, text: str, fc: str, ec: str) -> None:
        pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
        poly = patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=3)
        ax.add_patch(poly)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=5.9, fontweight="bold", color=DARK, zorder=4)

    def arrow(x0: float, y0: float, x1: float, y1: float, col: str = GRAY, rad: float = 0.0) -> None:
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.05,
                            connectionstyle=f"arc3,rad={rad}"),
            zorder=2,
        )

    fc_in, ec_in = "#F4F6F9", "#607080"
    fc_j, ec_j = TINT_BLUE, BLUE
    fc_o, ec_o = TINT_ORANGE, ORANGE
    fc_h, ec_h = "#EAF7F1", GREEN
    tc_o, tc_h = "#A04000", "#1B5E20"

    # Top row (Steps 1 -> 2 -> 3 -> 4)
    box(0.10, 3.72, 1.50, 1.28, "1. Inputs", "Targets $P$\nPriors & units $M$\nLiterature $L$", fc_in, ec_in)
    diamond(2.45, 4.36, 0.58, 0.52, "2. Model\nready?", fc_j, ec_j)
    box(1.68, 2.58, 1.95, 0.82, "2b. JaxFNE Formalize",
        "configuration() / construct()\nChannelSpec · strict_units=True", fc_j, ec_j, BLUE)
    box(3.70, 3.72, 2.35, 1.28, "3. Inspect & Initialize",
        "Read $L, M$; inspect model\nForm controls $C$, hyp. $H$\n$S_0 = (P, M, L, C, H)$", fc_o, ec_o, tc_o)
    box(6.55, 3.72, 3.35, 1.28, "4. Simulate & Falsify (JaxFNE)",
        "Multiscale & field solvers · jax.grad\nConservation, unit & ablation checks\nStructured outputs $R_t = f(S_t)$", fc_j, ec_j, BLUE)

    arrow(1.64, 4.36, 1.85, 4.36)
    arrow(3.05, 4.36, 3.66, 4.36)
    ax.text(3.35, 4.46, "Yes", ha="center", va="bottom", fontsize=5.9, color=tc_h, fontweight="bold")
    arrow(2.45, 3.82, 2.45, 3.44, BLUE)
    ax.text(2.53, 3.63, "No", ha="left", va="center", fontsize=5.9, color=tc_o, fontweight="bold")
    arrow(3.67, 2.99, 4.25, 3.68, BLUE, rad=0.18)
    arrow(6.09, 4.36, 6.51, 4.36)

    # Bottom row (Steps 5 -> 6 -> 7 -> 8 -> 9)
    box(0.10, 0.96, 1.75, 1.15, "5. Compose Draft",
        "Dossier $\\mathcal{D}_t$:\nMain, supplement, code,\nfigures & reviewer letter", fc_o, ec_o, tc_o)
    box(2.12, 0.96, 1.85, 1.15, "6. Reviewer Agents",
        "$n$ read-only reviewers\n(e.g., $n=3$) inspect\n$\\mathcal{D}_t, R_t \\to E_t$", fc_o, ec_o, tc_o)
    box(4.24, 0.96, 1.75, 1.15, "7. Update State",
        "$S_{t+1} \\leftarrow$\nUpdate$(S_t, R_t, \\mathcal{D}_t, E_t)$", fc_o, ec_o, tc_o)
    diamond(6.92, 1.54, 0.68, 0.56, "8. All $e_i$\nACCEPT?", fc_o, ec_o)
    box(8.05, 0.96, 1.85, 1.15, "9. Human Gate",
        "Review digest &\ndecision letter.\nAccept $\\to$ release", fc_h, ec_h, tc_h)

    # Zero-crossing Step 4 -> Step 5 connector along corridor y=2.34 (strictly below 2b at y>=2.54 and above row 2 at y<=2.15)
    ax.plot([6.62, 6.62, 0.98, 0.98], [3.68, 2.34, 2.34, 2.18], color=GRAY, lw=1.05, zorder=2)
    ax.annotate("", xy=(0.98, 2.14), xytext=(0.98, 2.28),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.05), zorder=2)

    arrow(1.89, 1.54, 2.08, 1.54)
    arrow(4.01, 1.54, 4.20, 1.54)
    arrow(6.03, 1.54, 6.22, 1.54)
    arrow(7.62, 1.54, 8.01, 1.54, GREEN)
    ax.text(7.81, 1.64, "Yes", ha="center", va="bottom", fontsize=5.9, color=tc_h, fontweight="bold")

    # Zero-crossing feedback loop: Step 8 (No) -> Step 4 bottom-center (x=7.70)
    ax.plot([6.92, 6.92, 7.70, 7.70], [2.12, 2.70, 2.70, 3.64], color=ORANGE, lw=1.05, zorder=2)
    ax.annotate("", xy=(7.70, 3.68), xytext=(7.70, 3.55),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.05), zorder=2)
    ax.text(6.84, 2.48, "No (revise)", ha="right", va="center", fontsize=5.8, color=tc_o, fontweight="bold")

    # Zero-crossing feedback loop: Step 9 (Revise) -> Step 4 bottom-right (x=8.98)
    arrow(8.98, 2.15, 8.98, 3.68, GREEN, rad=0.0)
    ax.text(9.06, 2.90, "Revise\n(update $S$)", ha="left", va="center", fontsize=5.8, color=tc_h, fontweight="bold")

    # Bottom legend bar
    leg_bar = patches.FancyBboxPatch(
        (0.10, 0.12), 9.80, 0.56,
        boxstyle="round,pad=0.03,rounding_size=0.07",
        facecolor="#F8F9FA", edgecolor="#CCCCCC", linewidth=0.8, zorder=2,
    )
    ax.add_patch(leg_bar)
    ax.text(
        5.00, 0.40,
        "Slate: Inputs (Step 1)  ·  Blue: JaxFNE substrate (Steps 2, 2b, 4)  ·  Amber: External agent orchestration (Steps 3, 5–8)  ·  Green: Human authority (Step 9)",
        ha="center", va="center", fontsize=5.6, fontweight="bold", color=DARK, zorder=4,
    )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    return save_fig(fig, out_dir / "fig_standard_workflows.pdf")


def build_all_main(out_dir: Path) -> list[dict[str, Any]]:
    """Build fig01.pdf .. fig12.pdf and fig_standard_workflows.pdf and return manifest records."""
    builders = [
        ("fig01.pdf", lambda: build_fig01(out_dir)),
        ("fig02.pdf", lambda: build_fig02(out_dir)),
        ("fig03.pdf", lambda: build_fig03(out_dir)),
        ("fig04.pdf", lambda: build_fig04(out_dir)),
        ("fig05.pdf", lambda: build_fig05(out_dir)),
        ("fig06.pdf", lambda: build_fig06(out_dir)),
        ("fig07.pdf", lambda: build_fig07(out_dir)),
        ("fig08.pdf", lambda: build_fig08(out_dir)),
        ("fig09.pdf", lambda: build_fig09(out_dir)),
        ("fig10.pdf", lambda: build_fig10(out_dir)),
        ("fig11.pdf", lambda: build_fig11(out_dir)),
        ("fig12.pdf", lambda: build_fig12(out_dir)),
        ("fig_standard_workflows.pdf", lambda: build_fig_workflows(out_dir)),
    ]
    records = []
    for fname, fn in builders:
        sz, findings = fn()
        records.append({"file": fname, "bytes": sz, "findings": findings})
    return records
