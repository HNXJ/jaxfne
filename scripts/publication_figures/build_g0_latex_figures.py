#!/usr/bin/env python3
"""Build 7 explanatory main figures and 1 supplementary figure for the G-0 LaTeX manuscript.

All plotted quantities are parsed directly from repository-tracked receipts under artifacts/
and dashboard/ (zero external warehouse dependencies), rendered with deterministic PDF metadata
(`CreationDate: None`), and recorded in g0_figure_manifest.json.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from _pub_figure_common import atomic_write_bytes, load_json_strict  # noqa: E402

OUT_DIR = ROOT / "artifacts/programme/paper/publication/g0_latex/figures"
V0513_RECEIPTS = ROOT / "artifacts/publication/v0513_campaign"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#1565c0"
LIGHT_BLUE = "#e3f2fd"
TEAL = "#00838f"
LIGHT_TEAL = "#e0f2f1"
ORANGE = "#ef6c00"
LIGHT_ORANGE = "#fff3e0"
RED = "#c62828"
LIGHT_RED = "#ffebee"
GREEN = "#2e7d32"
LIGHT_GREEN = "#e8f5e9"
SLATE = "#455a64"
LIGHT_BG = "#f5f7fa"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _box(ax, x, y, w, h, title, body="", fc="#eef4fb", ec=BLUE, lw=1.1, title_size=8.1, body_size=6.8):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#102027")
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=body_size, color="#263238")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#102027")


def _draw_pyramidal(ax, cx, cy, scale=1.0, color="#54728c"):
    s = scale
    soma = Polygon(
        [(cx, cy + 0.11 * s), (cx - 0.055 * s, cy - 0.06 * s), (cx + 0.055 * s, cy - 0.06 * s)],
        closed=True, facecolor=color, edgecolor="#263238", lw=0.9, zorder=4,
    )
    ax.add_patch(soma)
    # Apical dendrite & tuft
    ax.plot([cx, cx], [cy + 0.11 * s, cy + 0.26 * s], color="#263238", lw=1.4, zorder=3)
    ax.plot([cx, cx - 0.06 * s], [cy + 0.26 * s, cy + 0.32 * s], color="#263238", lw=1.1, zorder=3)
    ax.plot([cx, cx + 0.06 * s], [cy + 0.26 * s, cy + 0.32 * s], color="#263238", lw=1.1, zorder=3)
    # Basal dendrites
    ax.plot([cx - 0.04 * s, cx - 0.09 * s], [cy - 0.05 * s, cy - 0.11 * s], color="#263238", lw=1.1, zorder=3)
    ax.plot([cx + 0.04 * s, cx + 0.09 * s], [cy - 0.05 * s, cy - 0.11 * s], color="#263238", lw=1.1, zorder=3)
    ax.plot([cx, cx], [cy - 0.06 * s, cy - 0.14 * s], color="#263238", lw=1.1, zorder=3)


def build_fig1() -> Path:
    """Figure 1: Neural-field system architecture (cortical layers, synaptic vs ephaptic, operator flow)."""
    fig = plt.figure(figsize=(11.8, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 0.72], width_ratios=[1.15, 1.0], hspace=0.30, wspace=0.22)

    # Panel A: Cortical laminar architecture & probe
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A. Laminar Column & Extracellular Probe", loc="left", pad=6)

    layers = [
        ("L1", 0.84, 0.96, "#f3e5f5"),
        ("L2/3", 0.64, 0.84, "#e3f2fd"),
        ("L4", 0.44, 0.64, "#e8f5e9"),
        ("L5", 0.22, 0.44, "#fff8e1"),
        ("L6", 0.04, 0.22, "#fbe9e7"),
    ]
    for lname, y0, y1, col in layers:
        ax.axhspan(y0, y1, xmin=0.02, xmax=0.76, facecolor=col, edgecolor="#cfd8dc", lw=0.7)
        ax.text(0.04, (y0 + y1) / 2, lname, va="center", ha="left", fontsize=8.0, fontweight="bold", color=SLATE)

    # Population nodes
    pops = [
        (0.26, 0.90, "VIP", ORANGE, 0.042),
        (0.24, 0.74, "E (L2/3)", BLUE, 0.048),
        (0.45, 0.74, "PV", RED, 0.040),
        (0.62, 0.74, "SOM", TEAL, 0.040),
        (0.24, 0.54, "E (L4)", BLUE, 0.048),
        (0.50, 0.54, "PV/SOM", RED, 0.048),
        (0.24, 0.33, "E (L5)", BLUE, 0.052),
        (0.52, 0.33, "PV/SOM", RED, 0.048),
        (0.24, 0.13, "E (L6)", BLUE, 0.048),
    ]
    for px, py, lbl, col, rad in pops:
        c = Circle((px, py), rad, facecolor="white", edgecolor=col, lw=1.6, zorder=4)
        ax.add_patch(c)
        ax.text(px, py, lbl, ha="center", va="center", fontsize=6.3 if "/" in lbl else 6.6, fontweight="bold", color="#102027", zorder=5)

    # Key synaptic & disinhibitory arrows (VIP -> PV and VIP -> SOM; L4 & L5 inhibition)
    ax.annotate("", xy=(0.42, 0.77), xytext=(0.29, 0.88), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2, ls="--"))
    ax.annotate("", xy=(0.59, 0.77), xytext=(0.30, 0.89), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.1, ls="--"))
    ax.annotate("", xy=(0.24, 0.69), xytext=(0.24, 0.59), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3))
    ax.annotate("", xy=(0.24, 0.38), xytext=(0.24, 0.69), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2, connectionstyle="arc3,rad=-0.28"))
    ax.annotate("", xy=(0.24, 0.18), xytext=(0.24, 0.28), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))
    ax.annotate("", xy=(0.29, 0.74), xytext=(0.41, 0.74), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2))
    ax.annotate("", xy=(0.29, 0.54), xytext=(0.45, 0.54), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2))
    ax.annotate("", xy=(0.29, 0.33), xytext=(0.47, 0.33), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2))

    # Laminar electrode shank on right
    ax.plot([0.84, 0.84], [0.06, 0.94], color="#263238", lw=3.0)
    for yk in np.linspace(0.10, 0.90, 12):
        ax.plot([0.825, 0.855], [yk, yk], color=ORANGE, lw=1.8)
    ax.text(0.84, 0.97, "Laminar\nProbe", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#263238")
    ax.text(0.89, 0.50, r"$Y(t) = R\,\mathcal{L}[q(t)]$" + "\n(LFP / CSD / EEG)", ha="left", va="center", fontsize=7.0, color=TEAL)

    # Panel B: Synaptic vs Physical Ephaptic Coupling
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.04, 1.0)
    ax.axis("off")
    ax.set_title("B. Synaptic vs. Physical Ephaptic Coupling", loc="left", pad=6)

    # Concentric extracellular potential contours around source neuron
    sx, sy = 0.24, 0.54
    for rad, alp in [(0.14, 0.65), (0.22, 0.40)]:
        ax.add_patch(Circle((sx, sy), rad, fill=False, edgecolor=ORANGE, lw=1.1, alpha=alp, zorder=1))
    _draw_pyramidal(ax, sx, sy, scale=0.85)
    _draw_pyramidal(ax, 0.76, 0.54, scale=0.85)
    ax.text(sx, 0.32, "Source neuron", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#263238")
    ax.text(0.76, 0.32, "Receiving neuron", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#263238")

    # Top dashed orange ephaptic arc
    arc = FancyArrowPatch(
        (sx + 0.08, sy + 0.11), (0.71, sy + 0.06),
        connectionstyle="arc3,rad=-0.26", arrowstyle="-|>", mutation_scale=12,
        lw=2.0, ls="--", color=ORANGE, zorder=5,
    )
    ax.add_patch(arc)
    ax.text(0.50, 0.84, r"Extracellular field / Ephaptic ($\mathbf{E} = -\nabla\phi_e$)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=ORANGE)

    # Bottom solid blue synaptic axon path
    ax.plot([sx, sx, 0.70, 0.70], [sy - 0.12, 0.20, 0.20, sy + 0.03], color=BLUE, lw=2.0, zorder=3)
    ax.annotate("", xy=(0.73, sy + 0.04), xytext=(0.70, sy + 0.03), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.0))
    ax.text(0.47, 0.13, r"Synaptic coupling: spikes $\cdot$ weight $g_{ij}$ $\cdot$ delay $\tau$ $\cdot$ receptor", ha="center", va="center", fontsize=7.2, fontweight="bold", color=BLUE)

    _box(
        ax, 0.02, -0.02, 0.96, 0.11,
        "",
        fc=LIGHT_ORANGE, ec=ORANGE, lw=0.9,
    )
    ax.text(0.50, 0.035, "Distinction: JaxFNE coupled feedback uses auxiliary state H\n(phenomenological), not physical ephaptic coupling E.", ha="center", va="center", fontsize=6.4, color="#263238")

    # Panel C: Physical-to-Operator Abstraction Flow (bottom row spanning both columns)
    ax = fig.add_subplot(gs[1, :])
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("C. From Physical Mechanisms to Generalized Admissible Operator Composition", loc="left", pad=4)

    stages = [
        (0.01, 0.16, r"External Drive $\mathcal{E}$", r"$I_i^{\mathrm{ext}}(t)$ + schedule", LIGHT_ORANGE, ORANGE),
        (0.21, 0.18, r"Spiking Network $\mathcal{S}$", r"$C_m\dot V_i = I^{\mathrm{int}}+I^{\mathrm{syn}}+I^{\mathrm{ext}}$", LIGHT_BLUE, BLUE),
        (0.43, 0.18, r"Coupling & Field $H$", r"Carry $(X_t, H_t, w_t, \mathrm{ring}_t)$", LIGHT_GREEN, GREEN),
        (0.65, 0.16, r"Forward Field $\mathcal{F}$", r"$q(t) \to \Phi_e$ / $\mathrm{LFP}$", LIGHT_TEAL, TEAL),
        (0.85, 0.14, r"Probe $\mathcal{P}$", r"$Y(t) = R\,\mathcal{L}[q]$", LIGHT_BG, SLATE),
    ]
    for sx0, sw, stitle, sbody, sfc, sec in stages:
        _box(ax, sx0, 0.28, sw, 0.56, stitle, sbody, fc=sfc, ec=sec, title_size=7.9, body_size=6.7)
    for x1, x2 in [(0.17, 0.21), (0.39, 0.43), (0.61, 0.65), (0.81, 0.85)]:
        ax.annotate("", xy=(x2, 0.56), xytext=(x1, 0.56), arrowprops=dict(arrowstyle="->", lw=1.4, color=SLATE))
    ax.text(0.50, 0.08, r"Global discrete-time map: $(h_{t+1}, y_t) = \mathcal{M}_\theta(h_t, x_t; \mathfrak{s}) \in \mathfrak{M}_{\mathrm{adm}}$ with causal observation isolation ($\mathcal{F},\mathcal{P}$ read frozen trajectories).", ha="center", va="center", fontsize=7.4, color="#263238")

    out = OUT_DIR / "fig1_neural_field_architecture.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig2() -> Path:
    """Figure 2: Field generation, recording geometry, and laminar observation (canonical_source.npz)."""
    with np.load(ROOT / "artifacts/etudes/experiment_a/canonical_source.npz", allow_pickle=False) as npz:
        t = npz["time_ms"]
        win = (t >= 400.0) & (t <= 900.0)
        tw = t[win]
        spikes = npz["X_spikes"][win]
        q = npz["Q"][win]
        seed = int(npz["seed"])
        z_pos = npz["positions"][:, 2]  # raw depth matching observe.py:44 -> proxy.py:270

    z_c = np.linspace(0.0, 1.0, 16)
    w_proj = np.exp(-((z_c[:, None] - z_pos[None, :]) ** 2) / (2.0 * (0.10 ** 2)))
    phi_e = q @ w_proj.T
    dz = z_c[1] - z_c[0]
    padded = np.pad(phi_e, ((0, 0), (1, 1)), mode="edge")
    csd = -(padded[:, 2:] - 2.0 * padded[:, 1:-1] + padded[:, :-2]) / (dz * dz)

    fig = plt.figure(figsize=(11.8, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[0.72, 1.15, 1.15])

    # A: Recording geometry & volume conduction
    ax = fig.add_subplot(gs[:, 0])
    ax.scatter(np.zeros_like(z_pos) + 0.32, z_pos, s=26, c=BLUE, alpha=0.85, label=f"Neurons (N={len(z_pos)})")
    ax.scatter(np.zeros_like(z_c) + 0.68, z_c, s=38, marker="s", c=ORANGE, label="16 Probe Contacts")
    ax.plot([0.68, 0.68], [0.0, 1.0], color="#263238", lw=1.5, zorder=1)
    for idx in (0, 20, 35):
        ax.plot([0.32, 0.68], [z_pos[idx], z_pos[idx]], color=TEAL, ls=":", lw=1.0, alpha=0.8)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(-0.24, 1.12)
    ax.set_xticks([0.32, 0.68], ["Sources\n(z_pos)", "Laminar\nShank"])
    ax.set_ylabel(r"Laminar Depth $z / H$ (Relative)")
    ax.set_title("A. Volume-Conductor\nRecording Geometry", loc="left")
    ax.text(0.50, 1.04, r"$\nabla\cdot(\sigma_e\nabla\phi_e) = -q$", ha="center", va="bottom", fontsize=7.6, color=TEAL, fontweight="bold")
    ax.legend(loc="lower center", frameon=True, facecolor="white", fontsize=6.7)

    # B: Canonical frozen spikes
    ax = fig.add_subplot(gs[0, 1])
    ti, ni = np.where(spikes > 0.5)
    ax.scatter(tw[ti], ni, s=4, color=BLUE, alpha=0.85)
    ax.set_xlim(400.0, 900.0)
    ax.set_title(rf"B. Frozen Spikes $X_{{\mathrm{{spikes}}}}$ (seed {seed})", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron index")

    # C: Relative source Q
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(tw, q[:, 0], color=BLUE, lw=1.05, label="Cell 0 (L2/3)")
    ax.plot(tw, q[:, 20], color=ORANGE, lw=1.05, label="Cell 20 (L4)")
    ax.plot(tw, q[:, 35], color=GREEN, lw=1.05, label="Cell 35 (L5)")
    q_max = float(np.max([q[:, 0].max(), q[:, 20].max(), q[:, 35].max()]))
    ax.set_xlim(400.0, 900.0)
    ax.set_ylim(-0.02 * q_max, q_max * 1.32)
    ax.set_title(r"C. Relative Source Proxy $Q_i(t)$", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"$Q_i(t)$ (Relative)")
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", fontsize=6.6)

    # D: Laminar LFP proxy (sequential colormap for strictly positive Phi_e)
    ax = fig.add_subplot(gs[1, 1])
    im1 = ax.imshow(phi_e.T, aspect="auto", origin="lower", extent=[tw[0], tw[-1], 0.0, 1.0], cmap="viridis")
    ax.set_title(r"D. Laminar LFP Proxy $\Phi_e$ (Relative)", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Depth $z / H$")
    cb1 = fig.colorbar(im1, ax=ax, shrink=0.88)
    cb1.set_label(r"$\Phi_e$ (Rel.)")

    # E: CSD proxy
    ax = fig.add_subplot(gs[1, 2])
    vmax = np.percentile(np.abs(csd), 99)
    im2 = ax.imshow(csd.T, aspect="auto", origin="lower", extent=[tw[0], tw[-1], 0.0, 1.0], cmap="PiYG_r", vmin=-vmax, vmax=vmax)
    ax.set_title(r"E. CSD Proxy $-\partial^2\Phi/\partial z^2$ ($q/\sigma_e$)", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Depth $z / H$")
    cb2 = fig.colorbar(im2, ax=ax, shrink=0.88)
    cb2.set_label("CSD (Rel.)")

    out = OUT_DIR / "fig2_field_generation_observation.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig3() -> Path:
    """Figure 3: Mathematical composition and reduction identities (concrete realization diagrams)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 5.8), constrained_layout=True)

    # A: Classical & Leakage Reduction
    ax = axes[0, 0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A. Neutral Coupling & Feedback-Disabled Reduction", loc="left")
    _box(ax, 0.04, 0.56, 0.38, 0.30, r"Coupled System $\mathcal{M}_\theta$", r"State $(X_t, H_t, w_t)$", fc=LIGHT_BLUE, ec=BLUE)
    _box(ax, 0.58, 0.56, 0.38, 0.30, r"Classical Trajectory", r"$X^{\mathrm{classical}}$ (CPU bit-exact)", fc=LIGHT_GREEN, ec=GREEN)
    ax.annotate("", xy=(0.57, 0.71), xytext=(0.43, 0.71), arrowprops=dict(arrowstyle="->", lw=1.6, color=GREEN))
    _box(ax, 0.04, 0.10, 0.92, 0.34, "Two Distinct Neutral Regimes (Prop. 1)",
         r"1. Neutral state: $H_K = 1$ (owned feedback unconditional; HDP within state bounds)" + "\n" +
         r"2. Feedback disabled: $\Gamma_H = I$ isolates $X_t$ even when $H_K \neq 1$ (leakage null)",
         fc=LIGHT_BG, ec=SLATE, title_size=7.8, body_size=6.6)

    # B: Delay Ring Collapse & Segmented Continuation
    ax = axes[0, 1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(r"B. Delay Ring Collapse ($\tau=0$) & Continuation", loc="left")
    _box(ax, 0.04, 0.56, 0.28, 0.30, r"Segment 1", r"$t \in [0, T]$", fc=LIGHT_BLUE, ec=BLUE)
    _box(ax, 0.38, 0.56, 0.24, 0.30, r"Full Carry $h_T$", r"$(X_T, H_T, w_T, \mathrm{ring}_T)$", fc=LIGHT_ORANGE, ec=ORANGE, title_size=7.6, body_size=6.3)
    _box(ax, 0.68, 0.56, 0.28, 0.30, r"Segment 2", r"$t > T$ (exact)", fc=LIGHT_GREEN, ec=GREEN)
    ax.annotate("", xy=(0.37, 0.71), xytext=(0.33, 0.71), arrowprops=dict(arrowstyle="->", lw=1.4, color=SLATE))
    ax.annotate("", xy=(0.67, 0.71), xytext=(0.63, 0.71), arrowprops=dict(arrowstyle="->", lw=1.4, color=SLATE))
    _box(ax, 0.04, 0.10, 0.92, 0.34, "Markovian & Delay Invariance (Prop. 2)",
         r"$\tau = 0 \Rightarrow \mathcal{D}_\tau \equiv \mathcal{D}_0$ (instantaneous read); full carry $h_T$ preserves trajectories",
         fc=LIGHT_BG, ec=SLATE, title_size=7.8, body_size=6.8)

    # C: Observation Purity
    ax = axes[1, 0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("C. Observation Purity & Parallel Probes", loc="left")
    _box(ax, 0.04, 0.36, 0.36, 0.44, r"Upstream $\mathcal{M}_\theta$", r"Frozen $(X, H, Q)$", fc=LIGHT_BLUE, ec=BLUE)
    _box(ax, 0.58, 0.58, 0.38, 0.26, r"Probe $\mathcal{P}_1$ (Shallow)", r"$Y_1 = \mathcal{P}_1(\mathcal{F}(X,H,Q))$", fc=LIGHT_TEAL, ec=TEAL, title_size=7.6, body_size=6.5)
    _box(ax, 0.58, 0.24, 0.38, 0.26, r"Probe $\mathcal{P}_2$ (Deep/CSD)", r"$Y_2 = \mathcal{P}_2(\mathcal{F}(X,H,Q))$", fc=LIGHT_TEAL, ec=TEAL, title_size=7.6, body_size=6.5)
    ax.annotate("", xy=(0.57, 0.71), xytext=(0.41, 0.62), arrowprops=dict(arrowstyle="->", lw=1.4, color=TEAL))
    ax.annotate("", xy=(0.57, 0.37), xytext=(0.41, 0.52), arrowprops=dict(arrowstyle="->", lw=1.4, color=TEAL))
    ax.text(0.50, 0.10, r"Prop. 3: Zero back-action ($X_{\mathcal{P}_1}\equiv X_{\mathcal{P}_2}$, $H_{\mathcal{P}_1}\equiv H_{\mathcal{P}_2}$); $Q=0 \Rightarrow Y=0$.", ha="center", va="center", fontsize=7.1, color="#263238")

    # D: Conservation Split & Barrier vs Clamp
    ax = axes[1, 1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("D. Conservation Split & Barrier vs. Euler Clamp", loc="left")
    _box(ax, 0.04, 0.54, 0.92, 0.34, "Prop. 4: Electromagnetic Conservation Split",
         r"Compartmental cable kernel: $\mathbf{1}^\top i_m = 0$ exact" + "\n" +
         r"Point-neuron CSD proxy ($-\partial^2\Phi/\partial z^2$): no return-current conservation",
         fc=LIGHT_GREEN, ec=GREEN, title_size=7.8, body_size=6.8)
    _box(ax, 0.04, 0.10, 0.92, 0.34, "Prop. 5: Continuous Barrier vs. Discrete Euler Clamp",
         r"Pure-barrier ODE on $[0.1,10]$ ($d/c=1$): interior fixed point $H^* = 5.05$" + "\n" +
         r"Fixed-step Euler: hard projection $\mathrm{clip}(H_{t+1}, H_{\min}, H_{\max})$ can saturate",
         fc=LIGHT_ORANGE, ec=ORANGE, title_size=7.8, body_size=6.8)

    out = OUT_DIR / "fig3_composition_and_reductions.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig4() -> Path:
    """Figure 4: Causal field-network interaction (two-area schematic + separated observable axes from e5 receipt)."""
    e5 = load_json_strict(ROOT / "artifacts/protocol_e_integration/e5_interpretation_receipt.json")
    dr = e5["per_seed"][0]["Delta_R"]
    vm_vals = [
        float(dr["Delta_X_owner"]["mean_abs_V_m_deviation"]),
        float(dr["Delta_X_A2_nonowner"]["mean_abs_V_m_deviation"]),
        float(dr["Delta_X_A1"]["mean_abs_V_m_deviation"]),
        0.0,
    ]
    sp_vals = [
        float(dr["Delta_X_owner"]["spike_count_difference"]),
        float(dr["Delta_X_A2_nonowner"]["spike_count_difference"]),
        float(dr["Delta_X_A1"]["spike_count_difference"]),
        0.0,
    ]
    q_l2 = float(dr["Delta_Q"]["L2_norm_difference"])
    q_int = float(dr["Delta_Q"]["time_integral_absolute_difference"])
    y_l2 = float(dr["Delta_Y"]["L2_norm_difference"])
    y_int = float(dr["Delta_Y"]["time_integral_absolute_difference"])

    fig = plt.figure(figsize=(11.8, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.0])

    # A: Two-area causal perturbation architecture
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A. Two-Area Causal Perturbation Architecture", loc="left")
    _box(ax, 0.03, 0.42, 0.38, 0.46, "Area A2 (Perturbed)", "Owner pop. (H_K written)\nNon-owner pop. (same area)", fc=LIGHT_ORANGE, ec=ORANGE, title_size=7.8, body_size=6.7)
    _box(ax, 0.56, 0.42, 0.40, 0.46, "Area A1 (Downstream)", "Feedback target pop.\nReceives delayed A2->A1", fc=LIGHT_BLUE, ec=BLUE, title_size=7.8, body_size=6.7)
    ax.annotate("", xy=(0.55, 0.65), xytext=(0.42, 0.65), arrowprops=dict(arrowstyle="-|>", lw=1.8, color=BLUE))
    ax.text(0.485, 0.72, "FB\nA2->A1", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=BLUE)
    _box(ax, 0.03, 0.06, 0.44, 0.24, r"Leakage Control ($\Gamma_H = I$)", r"$\mathrm{N0} \equiv \mathrm{N1}$ bit-exact (0 contrast)", fc=LIGHT_GREEN, ec=GREEN, title_size=7.4, body_size=6.5)
    _box(ax, 0.53, 0.06, 0.43, 0.24, r"Downstream Chain $Q \to Y$", r"Propagates $\Delta V_m, \Delta\mathrm{spikes}$ to field", fc=LIGHT_TEAL, ec=TEAL, title_size=7.4, body_size=6.5)

    arms = ["A2 Owner", "A2 Non-\nowner", "A1 Target", "Leakage\n(Gamma_H=I)"]
    x = np.arange(len(arms))

    # B: Dedicated Voltage Axis
    ax = fig.add_subplot(gs[0, 1])
    b = ax.bar(x, vm_vals, width=0.55, color=[ORANGE, BLUE, TEAL, SLATE])
    ax.set_xticks(x, arms)
    ax.set_ylim(0, 11.2)
    ax.set_ylabel(r"Mean $|\Delta V_m|$ (Rel. mV)")
    ax.set_title("B. Membrane Voltage Contrast (Perturbed - Baseline)", loc="left")
    for bar, v in zip(b, vm_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    # C: Dedicated Spike-Count Axis
    ax = fig.add_subplot(gs[1, 0])
    b = ax.bar(x, sp_vals, width=0.55, color=[ORANGE, BLUE, TEAL, SLATE])
    ax.set_xticks(x, arms)
    ax.set_ylim(0, 11.2)
    ax.set_ylabel(r"$\Delta$spikes (count)")
    ax.set_title("C. Spike-Count Contrast (Perturbed - Baseline)", loc="left")
    for bar, v in zip(b, sp_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{int(v)}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    # D: Downstream Field Contrasts (Q and Y)
    ax = fig.add_subplot(gs[1, 1])
    labels_f = [r"$\Delta Q$" + "\n" + r"($L_2$)", r"$\Delta Q$" + "\n" + r"($\int|\cdot|dt$)", r"$\Delta Y$" + "\n" + r"($L_2$)", r"$\Delta Y$" + "\n" + r"($\int|\cdot|dt$)"]
    vals_f = [q_l2, q_int, y_l2, y_int]
    b = ax.bar(range(4), vals_f, width=0.52, color=[TEAL, TEAL, BLUE, BLUE])
    ax.set_yscale("log")
    ax.set_ylim(50, 350000)
    ax.set_xticks(range(4), labels_f)
    ax.set_ylabel("Contrast Magnitude (log scale)")
    ax.set_title(r"D. Downstream Source ($\Delta Q$) & Field ($\Delta Y$)", loc="left")
    for bar, v in zip(b, vals_f):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.25, f"{v:,.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    out = OUT_DIR / "fig4_causal_field_network.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig5() -> Path:
    """Figure 5: Laminar cortical column (4-class+L1 anatomy, laminar profiles, 5-arm ratios, shuffle null)."""
    p056_raw = load_json_strict(V0513_RECEIPTS / "p056_s08_column_receipt.json")
    summary = p056_raw["summary"]
    contrasts = p056_raw["paired_contrasts_vs_S08"]
    per_seed = p056_raw["per_seed"]

    fig = plt.figure(figsize=(11.8, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    # A: 4-class + L1 Column Architecture (Hagen 2016 bounds um)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A. 4-Class+L1 Column & Apical Dipole Placement", loc="left")
    l_specs = [
        ("L1 (0–81.6 um): VIP (i1H)", 0.84, 0.94, "#f3e5f5"),
        ("L2/3 (81.6–587.1 um): E, PV, SOM, VIP", 0.64, 0.84, "#e3f2fd"),
        ("L4 (587.1–922.2 um): E, PV, SOM, VIP", 0.44, 0.64, "#e8f5e9"),
        ("L5 (922.2–1170.0 um): E, PV, SOM, VIP", 0.24, 0.44, "#fff8e1"),
        ("L6 (1170.0–1491.7 um): E, PV, SOM, VIP", 0.06, 0.24, "#fbe9e7"),
    ]
    for txt, y0, y1, col in l_specs:
        ax.axhspan(y0, y1, xmin=0.02, xmax=0.98, facecolor=col, edgecolor="#cfd8dc", lw=0.7)
        ax.text(0.04, (y0 + y1) / 2, txt, va="center", ha="left", fontsize=7.1, color="#263238", fontweight="bold")
    ax.annotate("", xy=(0.93, 0.08), xytext=(0.93, 0.82), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.3))
    ax.text(0.91, 0.45, "Apical dipoles\n[0, soma-20] um\n(L2/3–L6) + iSTDP", ha="right", va="center", fontsize=6.8, color=BLUE, fontweight="bold")

    # B: Laminar Firing Rates & 8-25 Hz Power Profile (S08_4class_full, n=5)
    ax = fig.add_subplot(gs[0, 1])
    layers = ["L1", "L23", "L4", "L5", "L6"]
    s08_seeds = per_seed["S08_4class_full"]
    rate_m = [float(np.mean([s["rates_hz"][ly] for s in s08_seeds])) for ly in layers]
    rate_sd = [float(np.std([s["rates_hz"][ly] for s in s08_seeds], ddof=1)) for ly in layers]
    def _norm_power(p_map: dict[str, float], layer: str) -> float:
        peak = float(np.max([float(v) for v in p_map.values()]))
        if not np.isfinite(peak) or peak <= 0.0:
            raise ValueError(f"non-finite or non-positive peak P_8_25_hz: {peak!r}")
        return float(p_map[layer]) / peak

    pow_norm = [
        float(np.mean([_norm_power(s["P_8_25_hz"], ly) for s in s08_seeds]))
        for ly in layers
    ]
    x = np.arange(len(layers))
    w = 0.36
    ax.bar(x - w / 2, rate_m, yerr=rate_sd, width=w, capsize=3, color=BLUE, label="Mean rate (Hz)")
    ax2 = ax.twinx()
    ax2.plot(x + w / 2, pow_norm, "o-", color=ORANGE, lw=1.8, label=r"Norm. $8$–$25\,\mathrm{Hz}$ power")
    ax.set_xticks(x, ["L1", "L2/3", "L4", "L5", "L6"])
    ax.set_ylim(0, 6.4)
    ax.set_ylabel("Firing Rate (Hz)", color=BLUE)
    ax2.set_ylabel(r"Normalized $8$–$25\,\mathrm{Hz}$ Power", color=ORANGE)
    ax2.set_ylim(0, 1.15)
    ax.set_title("B. Laminar Rates & Deep-Layer Power (n=5)", loc="left")
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    # C: Five-Arm Apical Ratios with Individual Seed Markers & Holm Stats
    ax = fig.add_subplot(gs[1, 0])
    arm_keys = [
        ("S08_4class_full", "Full Model\n(4-class+L1)"),
        ("C_cellular_3class", "VIP->SOM\n(3-class)"),
        ("C_anatomical_merged_L1", "Merged L1\n(anatomical)"),
        ("C_connectivity_istdp_off", "iSTDP Off"),
        ("C_connectivity_fixed_grown", "Fixed Grown"),
    ]
    x = np.arange(len(arm_keys)) * 1.15
    w = 0.36
    l5_m = [summary[k]["R_L5_mean"] for k, _ in arm_keys]
    l5_sd = [summary[k]["R_L5_sd"] for k, _ in arm_keys]
    l6_m = [summary[k]["R_L6_mean"] for k, _ in arm_keys]
    l6_sd = [summary[k]["R_L6_sd"] for k, _ in arm_keys]
    ax.bar(x - w / 2 - 0.02, l5_m, yerr=l5_sd, width=w, color=BLUE, alpha=0.85, capsize=3, label=r"$R_{L5}$ (mean $\pm$ sd)")
    ax.bar(x + w / 2 + 0.02, l6_m, yerr=l6_sd, width=w, color=TEAL, alpha=0.85, capsize=3, label=r"$R_{L6}$ (mean $\pm$ sd)")
    for idx, (k, _) in enumerate(arm_keys):
        r5s = [s["R_L5"] for s in per_seed[k]]
        r6s = [s["R_L6"] for s in per_seed[k]]
        ax.scatter(np.full(len(r5s), x[idx] - w / 2 - 0.02), r5s, s=12, color="#0d47a1", zorder=5)
        ax.scatter(np.full(len(r6s), x[idx] + w / 2 + 0.02), r6s, s=12, color="#004d40", zorder=5)
    p_3c_l6 = contrasts["R_L6"]["C_cellular_3class"]["p_holm"]
    # Significance bracket above max(R_L5, R_L6) on VIP->SOM arm so it never touches the bar
    y_br = float(np.max([l5_m[1] + l5_sd[1], l6_m[1] + l6_sd[1]])) + 0.35
    ax.plot([x[0] + w / 2 + 0.02, x[0] + w / 2 + 0.02, x[1] + w / 2 + 0.02, x[1] + w / 2 + 0.02],
            [y_br - 0.15, y_br, y_br, y_br - 0.15], color=RED, lw=1.1)
    ax.text((x[0] + x[1]) / 2 + w / 2 + 0.02, y_br + 0.08, f"* $p_{{\\mathrm{{Holm}}}}={p_3c_l6:.3f}$", ha="center", va="bottom", fontsize=7.0, color=RED, fontweight="bold")
    ax.set_xticks(x, [lbl for _, lbl in arm_keys], ha="right", rotation=18, rotation_mode="anchor")
    ax.set_ylim(0, 8.6)
    ax.set_ylabel("Apical Power Ratio")
    ax.set_title("C. Matched-Control Ablations (Holm-adjusted)", loc="left")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white")

    # D: Deep-Layer Prominence vs 99th-Percentile Shuffle Null
    ax = fig.add_subplot(gs[1, 1])
    prom_l5 = [s["prominence"]["L5"] for s in s08_seeds]
    shuf_l5 = [s["shuffle_99_L5"] for s in s08_seeds]
    prom_l6 = [s["prominence"]["L6"] for s in s08_seeds]
    shuf_l6 = [s["shuffle_99_L6"] for s in s08_seeds]
    cats_p = ["L5 Obs.\nProm.", "L5 99%ile\nShuffle Null", "L6 Obs.\nProm.", "L6 99%ile\nShuffle Null"]
    means_p = [np.mean(prom_l5), np.mean(shuf_l5), np.mean(prom_l6), np.mean(shuf_l6)]
    sds_p = [np.std(prom_l5, ddof=1), np.std(shuf_l5, ddof=1), np.std(prom_l6, ddof=1), np.std(shuf_l6, ddof=1)]
    bars_p = ax.bar(range(4), means_p, yerr=sds_p, capsize=3, width=0.52, color=[BLUE, SLATE, TEAL, SLATE])
    for idx, vals in enumerate([prom_l5, shuf_l5, prom_l6, shuf_l6]):
        ax.scatter(np.full(len(vals), idx), vals, s=14, color="#263238", zorder=5)
    ax.set_xticks(range(4), cats_p)
    ax.set_ylim(0, 4.0)
    ax.set_ylabel(r"$8$–$25\,\mathrm{Hz}$ Spectral Prominence")
    ax.set_title("D. Deep-Layer Prominence vs. Shuffle Null (0/5 Exceed)", loc="left")
    for b, m in zip(bars_p, means_p):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.35, f"{m:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    out = OUT_DIR / "fig5_laminar_cortical_column.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig6() -> Path:
    """Figure 6: Dynamical regimes, parameter-space maps, negative outcomes, and unresolved domains."""
    a1b = load_json_strict(ROOT / "artifacts/protocol_c/p2v_a1b_dynamic_search/p2v_a1b_receipt.json")
    w3b = load_json_strict(ROOT / "artifacts/protocol_w/w3b_parameter_domain/w3b_domain_receipt.json")
    d3 = load_json_strict(ROOT / "artifacts/protocol_d_biological_rbs/d3_interpretation_receipt.json")
    h4 = load_json_strict(ROOT / "artifacts/protocol_h_rbd/h4_matrix/h4_interpretation_receipt.json")
    v2 = load_json_strict(ROOT / "artifacts/e2/preregistration/E2b_confirmatory/v2_ssa_confirmatory_receipt.json")

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.0), constrained_layout=True)

    # A: A-1b 2D parameter-space map (velocity vs k_neighbors -> mean phase_fit_r2)
    ax = axes[0, 0]
    pts = a1b["points"].values() if isinstance(a1b["points"], dict) else a1b["points"]
    vels = sorted({float(p["velocity_mm_per_ms"]) for p in pts})
    ks = sorted({int(p["k_neighbors"]) for p in pts})
    grid_r2 = np.zeros((len(ks), len(vels)))
    for p in pts:
        iv = vels.index(float(p["velocity_mm_per_ms"]))
        ik = ks.index(int(p["k_neighbors"]))
        grid_r2[ik, iv] = float(np.mean([c["estimator"]["phase_fit_r2"] for c in p["cells"]]))
    im = ax.imshow(
        grid_r2,
        aspect="auto",
        origin="lower",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=float(np.max([0.5, float(grid_r2.max())])),
    )
    ax.set_xticks(range(len(vels)), [f"{v:.3f}" for v in vels])
    ax.set_yticks(range(len(ks)), [str(k) for k in ks])
    for ik in range(len(ks)):
        for iv in range(len(vels)):
            ax.text(iv, ik, f"{grid_r2[ik, iv]:.2f}", ha="center", va="center", fontsize=7.0, color="#102027")
    ax.set_xlabel(r"Conduction Velocity $v_c$ (mm/ms)")
    ax.set_ylabel(r"Neighbor Coupling $k$")
    ax.set_title(r"A. Traveling-Wave Ring Scan (0/45 Waves; Mean $R^2$)", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.86, label=r"Phase-fit $R^2$")

    # B: W3b 2D parameter-space map (I_tonic vs kappa_W -> mean L_HDP)
    ax = axes[0, 1]
    scans = w3b["scan_results"]
    itonics = sorted({float(r["I_tonic"]) for r in scans})
    kappas = sorted({float(r["kappa_W"]) for r in scans})
    grid_l = np.zeros((len(kappas), len(itonics)))
    grouped = defaultdict(list)
    for r in scans:
        grouped[(float(r["kappa_W"]), float(r["I_tonic"]))].append(float(r["L_HDP"]))
    for ik, kw in enumerate(kappas):
        for ii, it in enumerate(itonics):
            grid_l[ik, ii] = float(np.mean(grouped[(kw, it)]))
    im2 = ax.imshow(grid_l, aspect="auto", origin="lower", cmap="Oranges")
    ax.axvline(0.5, color=SLATE, ls="--", lw=1.6)
    ax.set_xticks(range(len(itonics)), [f"{int(i)}" for i in itonics])
    ax.set_yticks(range(len(kappas)), [f"{k:.1f}" for k in kappas])
    ax.set_xlabel(r"Tonic Drive $I_{\mathrm{tonic}}$ (Dormant at 0; Unresolved $\geq 5$)")
    ax.set_ylabel(r"Plasticity Gain $\kappa_W$")
    ax.set_title(r"B. Homeostatic Loop Gain $L_{\mathrm{HDP}}$ (243 D, 1,944 X Unresolved)", loc="left")
    ax.text(0.0, 1.0, "Dormant\n(243)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#263238")
    ax.text(4.5, 1.0, "Active Unresolved (1,944; not negative)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#263238")
    fig.colorbar(im2, ax=ax, shrink=0.86, label=r"Mean $L_{\mathrm{HDP}}$")

    # C: Mechanistic Negative Contrasts (D3 & H4)
    ax = axes[1, 0]
    pw = d3["primary_contrast_D_minus_N2"]["pairwise"]
    d_adapt = float(np.mean([r["D_A_adapt"] for r in pw]))
    n2_adapt = float(np.mean([r["N2_A_adapt"] for r in pw]))
    pe = h4["primary_endpoint_results"]
    mx_sh = float(pe["M_X_short_heterogeneous"])
    mx_su = float(pe["M_X_short_uniform"])
    labels_c = ["Adapt.\nNull", "Adapt.\nCoupled (0/9)", "Memory:\nUniform", "Memory:\nHetero"]
    vals_c = [n2_adapt, d_adapt, mx_su, mx_sh]
    b = ax.bar(range(4), vals_c, width=0.52, color=[SLATE, RED, SLATE, ORANGE])
    ax.axhline(0.15, xmin=0.0, xmax=0.48, color=RED, ls=":", lw=1.2, label=r"Adapt. $\theta_A=0.15$")
    ax.axhline(0.08, xmin=0.52, xmax=1.0, color=ORANGE, ls="--", lw=1.2, label=r"Memory margin $0.08$")
    ax.set_xticks(range(4), labels_c)
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("Index Magnitude")
    ax.set_title("C. Adaptation Without Mechanism & Short-Memory Limits", loc="left")
    for bar, v in zip(b, vals_c):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3)
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    # D: Confirmatory SSA Run Scatter (SI vs swap_asym, n=20)
    ax = axes[1, 1]
    sis = [float(r["SI"]) for r in v2["runs"]]
    swaps = [float(r["swap_asym"]) for r in v2["runs"]]
    ax.scatter(sis, swaps, s=28, color=ORANGE, edgecolor="#263238", lw=0.6, alpha=0.85, label="Confirmatory runs (n=20)")
    ax.axvline(0.0, color=RED, ls="--", lw=1.2, label="SI > 0 threshold")
    ax.axhline(0.10, color=BLUE, ls=":", lw=1.2, label="Swap asym <= 0.10")
    pooled_si = float(v2["pooled"]["SI"])
    ax.errorbar([pooled_si], [float(np.mean(swaps))], xerr=[[pooled_si - float(v2["pooled"]["BCa_lower"])], [float(v2["pooled"]["BCa_upper"]) - pooled_si]], fmt="D", color=RED, capsize=4, label=f"Pooled SI={pooled_si:.3f} (BCa CI)")
    ax.set_xlabel("Stimulus-Specific Adaptation Index (SI)")
    ax.set_ylabel("Role-Swap Asymmetry")
    ax.set_title("D. Confirmatory SSA Replicates (Deviant < Standard)", loc="left")
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=6.6)

    out = OUT_DIR / "fig6_dynamical_regimes_limitations.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig7() -> Path:
    """Figure 7: Compact computational scaling & memory boundaries (pre- vs post-optimization)."""
    feas = load_json_strict(V0513_RECEIPTS / "large_n_herrera_feasibility_a03e2e8b.json")["runs"]
    c02 = load_json_strict(V0513_RECEIPTS / "gdss_c01_c02_large_n_receipt.json")["runs"]

    adex_cuda = [r for r in feas if r.get("family") == "adex_edge_list" and r.get("backend") == "cuda" and r.get("status") == "OK"]
    adex_cpu = [r for r in feas if r.get("family") == "adex_edge_list" and r.get("backend") == "cpu" and r.get("status") == "OK"]
    c02_driven = {r["n"]: r for r in c02 if r.get("family") == "adex_edge_list_driven" and r.get("backend") == "cuda" and r.get("status") == "OK"}
    r20k, r66k = c02_driven[20000], c02_driven[66552]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)

    ax = axes[0]
    ax.plot([r["n"] for r in adex_cpu], [r["construct_s"] for r in adex_cpu], "o-", color=SLATE, label="Host construct (CPU)")
    ax.plot([r["n"] for r in adex_cpu], [r["warm_exec_s"] for r in adex_cpu], "s--", color=ORANGE, label="Warm exec (CPU, 50 ms)")
    ax.plot([r["n"] for r in adex_cuda], [r["warm_exec_s"] for r in adex_cuda], "^-", color=BLUE, label="Warm exec (CUDA baseline)")
    ax.scatter([r20k["n"], r66k["n"]], [r20k["warm_exec_s"], r66k["warm_exec_s"]], marker="*", s=95, color=GREEN, zorder=5, label="Driven CUDA (optimized)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Network Size N (neurons)")
    ax.set_ylabel("Wall Time (s)")
    ax.set_title("A. Sparse Edge-List Wall-Time Scaling", loc="left")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    ax = axes[1]
    gpu_vals = [float(r20k["gpu_mem_used_mb"]), float(r66k["gpu_mem_used_mb"])]
    rss_vals = [float(r20k["peak_rss_mb"]), float(r66k["peak_rss_mb"])]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, gpu_vals, width=w, color=BLUE, label="GPU VRAM (MiB)")
    b2 = ax.bar(x + w / 2, rss_vals, width=w, color=TEAL, label="Peak Host RSS (MiB)")
    ax.set_xticks(x, [
        f"N = {r20k['n']:,}\n({r20k['n_edges']/1e6:.2f}M edges, {r20k['mean_rate_hz']:.1f} Hz)",
        f"N = {r66k['n']:,}\n({r66k['n_edges']/1e6:.1f}M edges, {r66k['mean_rate_hz']:.1f} Hz)",
    ])
    ax.set_ylabel("Memory Footprint (MiB)")
    ax.set_ylim(0, 4950)
    ax.set_title("B. Optimized Driven CUDA Memory Footprint", loc="left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    out = OUT_DIR / "fig7_computational_scaling.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_figS1() -> Path:
    """Supplementary Figure S1: Verification ledger, dashboard replications, and C3/PING summaries."""
    ledger = load_json_strict(ROOT / "artifacts/publication/publication_claim_ledger.json")["ledger"]
    papers = load_json_strict(ROOT / "dashboard/data/replications.json")["papers"]
    c3 = load_json_strict(ROOT / "artifacts/protocol_c/c3_condition_summary.json")
    v1 = load_json_strict(ROOT / "artifacts/e2/preregistration/E2b_confirmatory/v1_ping_receipt.json")

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8), constrained_layout=True)

    # A: Claim ledger status
    ax = axes[0]
    counts = Counter(r["status"] for r in ledger)
    statuses = ["SUPPORTED", "NEGATIVE", "UNRESOLVED", "METHOD_ONLY"]
    s_vals = [counts.get(s, 0) for s in statuses]
    bars = ax.bar(statuses, s_vals, color=[BLUE, RED, ORANGE, SLATE])
    ax.set_ylabel(f"Claims (Total = {len(ledger)})")
    ax.set_title("A. Claim Ledger Distribution", loc="left")
    ax.set_ylim(0, 18)
    ax.tick_params(axis="x", rotation=18)
    for b, v in zip(bars, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, str(v), ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # B: Dashboard replications
    ax = axes[1]
    lit_studies = [p for p in papers if p.get("stage") is not None]
    lit_counts = Counter(p["class"] for p in lit_studies)
    core_count = sum(1 for p in papers if p.get("class") == "core method")
    rep_labels = ["Reproduced\n(cond.)", "Mixed\n(partial)", "Pending", "In progress", "Core-method\nsuites"]
    rep_vals = [
        lit_counts.get("reproduced (conditional)", 0),
        lit_counts.get("mixed", 0),
        lit_counts.get("pending", 0),
        lit_counts.get("in progress", 0),
        core_count,
    ]
    ax.barh(rep_labels, rep_vals, color=[GREEN, TEAL, RED, ORANGE, SLATE])
    ax.invert_yaxis()
    ax.set_xlabel(f"Entries ({len(lit_studies)} Studies + {core_count} Core = {len(papers)})")
    ax.set_xlim(0, 10.0)
    ax.set_title("B. Dashboard Replications", loc="left")
    for idx, val in enumerate(rep_vals):
        ax.text(val + 0.18, idx, str(val), va="center", fontweight="bold")

    # C: C3 Ring + E2-PING Null Summary
    ax = axes[2]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("C. C3 Ring & E2-PING Confirmatory Nulls", loc="left")
    c3_nw = sum(int(c["N_NW"]) for c in c3["per_condition"])
    c3_tot = sum(int(c["N_total"]) for c in c3["per_condition"])
    n_v1_seeds = len(v1["seeds_plan"])
    n_v1_ping = int(v1["aggregation"]["intact_PING_LIKE"])
    _box(ax, 0.03, 0.54, 0.94, 0.36, f"C3 Ring Network: {c3_nw}/{c3_tot} NO_WAVE", "6/6 conditions show 0 traveling-wave cells", fc=LIGHT_BLUE, ec=BLUE, title_size=7.9, body_size=6.9)
    _box(ax, 0.03, 0.08, 0.94, 0.36, f"E2-PING (V1): {n_v1_ping}/{n_v1_seeds} PING_LIKE", f"{v1['verdict']['subclass']}; C0 adequate {v1['aggregation']['C0_G_adequate']}/{n_v1_seeds}\nNegative phase lag (I leads E)", fc=LIGHT_RED, ec=RED, title_size=7.9, body_size=6.8)

    out = OUT_DIR / "figS1_verification_and_provenance.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        build_fig1(),
        build_fig2(),
        build_fig3(),
        build_fig4(),
        build_fig5(),
        build_fig6(),
        build_fig7(),
        build_figS1(),
    ]
    built_names = {p.name for p in outputs}
    for stale in OUT_DIR.glob("*.pdf"):
        if stale.name not in built_names:
            stale.unlink()
    inputs = [
        ROOT / "artifacts/etudes/experiment_a/canonical_source.npz",
        ROOT / "artifacts/protocol_e_integration/e5_interpretation_receipt.json",
        ROOT / "artifacts/protocol_w/w3b_parameter_domain/w3b_domain_receipt.json",
        ROOT / "artifacts/protocol_d_biological_rbs/d3_interpretation_receipt.json",
        ROOT / "artifacts/protocol_h_rbd/h4_matrix/h4_interpretation_receipt.json",
        ROOT / "artifacts/protocol_c/c3_condition_summary.json",
        ROOT / "artifacts/protocol_c/p2v_a1b_dynamic_search/p2v_a1b_receipt.json",
        ROOT / "artifacts/e2/preregistration/E2b_confirmatory/v1_ping_receipt.json",
        ROOT / "artifacts/e2/preregistration/E2b_confirmatory/v2_ssa_confirmatory_receipt.json",
        ROOT / "artifacts/publication/publication_claim_ledger.json",
        ROOT / "dashboard/data/replications.json",
        V0513_RECEIPTS / "p056_s08_column_receipt.json",
        V0513_RECEIPTS / "large_n_herrera_feasibility_a03e2e8b.json",
        V0513_RECEIPTS / "gdss_c01_c02_large_n_receipt.json",
    ]
    manifest = {
        "schema": "jaxfne.g0_latex_figures.v2",
        "generator": "scripts/publication_figures/build_g0_latex_figures.py",
        "inputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs},
        "figures": {p.name: {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in outputs},
    }
    mpath = OUT_DIR / "g0_figure_manifest.json"
    atomic_write_bytes(
        mpath,
        (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
    )
    print(f"Built {len(outputs)} G-0 LaTeX figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
