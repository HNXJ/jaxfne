#!/usr/bin/env python3
"""Build publication-grade, overlap-free vector PDF figures for the integrated G-0 LaTeX manuscript.

Reads only pinned frozen data/receipts and warehouse v0.5.13 receipts (never mutates frozen figures),
renders 6 vector PDFs into artifacts/programme/paper/publication/g0_latex/figures/, and writes
g0_figure_manifest.json with exact input and output SHA-256 checksums.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "artifacts/programme/paper/publication/g0_latex/figures"
V0513_RECEIPTS = ROOT / "artifacts/publication/v0513_campaign"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#1565c0"
TEAL = "#00838f"
ORANGE = "#ef6c00"
RED = "#c62828"
GREEN = "#2e7d32"
SLATE = "#455a64"
LIGHT_BG = "#f5f7fa"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _box(ax, x, y, w, h, title, body="", fc="#eef4fb", ec=BLUE, lw=1.1, title_size=8.3, body_size=7.1):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#102027")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_size, color="#263238")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#102027")


def build_fig1() -> Path:
    fig = plt.figure(figsize=(11.8, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18], hspace=0.36, wspace=0.48)

    # Panel A: Stateful Operator & Global Composition (collision-free WP1 types)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A. Stateful Operator & Global System", loc="left", pad=6)
    _box(
        ax, 0.02, 0.54, 0.44, 0.36,
        r"Stateful Operator $\mathcal{O}_\theta$",
        r"$(h_{t+1}, y_t) = \mathcal{O}_\theta(h_t, x_t; \mathfrak{s})$" + "\n" + r"$\mathcal{H} \times \mathcal{U}_{\mathrm{in}} \to \mathcal{H} \times \mathcal{Y}$ ($X_t \in h_t$)",
        title_size=8.0, body_size=6.8,
    )
    _box(
        ax, 0.54, 0.54, 0.44, 0.36,
        r"Global Admissible System",
        r"$(h_{t+1}, y_t) = \mathcal{M}_\theta(h_t, x_t; \mathfrak{s})$" + "\n" + r"$\mathcal{M}_\theta \in \mathfrak{M}_{\mathrm{adm}}$",
        fc="#e8f5e9", ec=GREEN, title_size=8.0, body_size=6.8,
    )
    ax.annotate("", xy=(0.53, 0.72), xytext=(0.47, 0.72), arrowprops=dict(arrowstyle="->", lw=1.4, color=SLATE))
    _box(
        ax, 0.02, 0.08, 0.96, 0.34,
        "Four Interconnection Modes",
        r"Sequential ($\mathcal{E}\to\mathcal{S}\to\mathcal{Q}\to\mathcal{F}\to\mathcal{P}$)  |  Parallel probes" + "\n" + r"Recurrent carry $(\mathrm{syn}, V, H, r, \mathrm{ring})$  |  Delayed $\mathcal{D}_\tau$ (step ring)",
        fc=LIGHT_BG, ec=SLATE, title_size=8.0, body_size=6.8,
    )

    # Panel B: Admissibility Matrix (Code-Verified v0.5.13, incl. HH delay refusal)
    ax = fig.add_subplot(gs[0, 1])
    routes = ["Izhikevich", "AdEx (4-class+L1)", "HH (construct_hh)", "kernel_lfp (cable)", "Standalone D1/D2a/D2b", "Owned E3/E5 & HDP"]
    caps = ["Field / Probe", "Delays > 0", "Downstream Q"]
    mat = np.array([
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.5, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ])
    labels = [
        ["Yes", "Yes", "Yes"],
        ["Refused", "Yes", "No"],
        ["Unrecorded", "Refused", "No"],
        ["LFP only", "Spikes", "Bypass Q"],
        ["Yes", "Refused", "Yes"],
        ["Yes", "Yes", "Yes"],
    ]
    cmap = matplotlib.colors.ListedColormap(["#ffcdd2", "#fff9c4", "#c8e6c9"])
    ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(caps)), caps)
    ax.set_yticks(range(len(routes)), routes)
    ax.set_title("B. Admissibility Matrix (v0.5.13 Code)", loc="left", pad=6)
    for i in range(len(routes)):
        for j in range(len(caps)):
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=7.5, fontweight="bold", color="#212121")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)

    # Panel C: Dimensional & Temporal Layers (emitters.py:4275-4395)
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("C. Domain, Unit & Temporal Ordering", loc="left", pad=6)
    _box(ax, 0.03, 0.68, 0.28, 0.24, "TFNE Spec", "Fractions [0,1]\nStatic s, order[A]", fc="#fff8e1", ec=ORANGE, title_size=7.9, body_size=6.8)
    _box(ax, 0.36, 0.68, 0.28, 0.24, "Realized Grid", "x,y,z in mm\ndt-rounded delays", fc="#eef4fb", ec=BLUE, title_size=7.9, body_size=6.8)
    _box(ax, 0.69, 0.68, 0.28, 0.24, "Field / Head", "proxy z/H; kernel um\nhead sphere m", fc="#e0f2f1", ec=TEAL, title_size=7.9, body_size=6.8)
    ax.annotate("", xy=(0.355, 0.80), xytext=(0.315, 0.80), arrowprops=dict(arrowstyle="->", lw=1.2, color=SLATE))
    ax.annotate("", xy=(0.685, 0.80), xytext=(0.645, 0.80), arrowprops=dict(arrowstyle="->", lw=1.2, color=SLATE))
    _box(
        ax, 0.02, 0.06, 0.96, 0.52,
        "Explicit Discrete-Map Temporal Discipline",
        r"1. $\mathrm{syn}_t = \Sigma\, w_t s_t^{\mathrm{syn}}$; $I_t = (\mathrm{drive}+\mathrm{sched})\odot\mathrm{boost}(h_t) + \mathrm{syn}_t + \xi_t$" + "\n"
        + r"2. HDP updates $H_{t+1}$ (clipped) & $|w|_{t+1}$ before $X_{t+1}$; E3/E5 $H$ decouples" + "\n"
        + r"3. $\mathcal{S}$ updates $(v,u,r_t,s^{\mathrm{syn}})$; $C_{\mathrm{spike}}$ drain follows; $\mathcal{F},\mathcal{P}$ post-hoc",
        fc=LIGHT_BG, ec=SLATE, title_size=7.9, body_size=6.3,
    )

    # Panel D: Five Reduction & Equivalence Propositions
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("D. Propositions 1-5 (Reduction & Equivalence)", loc="left", pad=6)
    props = [
        ("Prop. 1 (Hidden-State Neutrality):", r"$H_K=1$ (E3$\to$E2) vs $\Gamma_H=I$ (E5); CPU bit-exact"),
        ("Prop. 2 (Delay & Continuation):", r"$\tau = 0 \Rightarrow \mathcal{D}_0$; full carry preserves segmented runs"),
        ("Prop. 3 (Observation Purity):", r"$Q = 0 \Rightarrow Y = 0$ (linear/0-offset); $X_{\mathcal{P}_1} \equiv X_{\mathcal{P}_2}$"),
        ("Prop. 4 (Conservation Split):", r"$\mathbf{1}^\top i_m = 0$ (kernel LFP) vs $-\partial^2\Phi/\partial z^2$ (CSD proxy)"),
        ("Prop. 5 (Barrier vs Clamp):", r"Pure barrier $H^*=5.05$ ($[0.1,10]$, $d/c=1$) vs Euler clip"),
    ]
    y_pos = 0.86
    for title_p, desc_p in props:
        ax.text(0.03, y_pos, title_p, fontsize=7.8, fontweight="bold", color=BLUE, va="top")
        ax.text(0.05, y_pos - 0.072, desc_p, fontsize=7.2, color="#263238", va="top")
        y_pos -= 0.18

    out = OUT_DIR / "fig1_admissible_formalism.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig2() -> Path:
    npz = np.load(ROOT / "artifacts/etudes/experiment_a/canonical_source.npz")
    t = npz["time_ms"]
    win = (t >= 400.0) & (t <= 900.0)
    tw = t[win]
    spikes = npz["X_spikes"][win]
    q = npz["Q"][win]
    seed = int(npz["seed"])
    z_pos = npz["positions"][:, 2]
    z_norm = z_pos  # matches observe.py:44 -> proxy.py:270 (column_height_mm=None)

    # Laminar Gaussian projection matching 16 contacts, width 0.10
    z_c = np.linspace(0.0, 1.0, 16)
    w_proj = np.exp(-((z_c[:, None] - z_norm[None, :]) ** 2) / (2.0 * (0.10 ** 2)))
    phi_e = q @ w_proj.T
    dz = z_c[1] - z_c[0]
    padded = np.pad(phi_e, ((0, 0), (1, 1)), mode="edge")
    csd = -(padded[:, 2:] - 2.0 * padded[:, 1:-1] + padded[:, :-2]) / (dz * dz)

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.2), constrained_layout=True)

    # A: Spike raster (aligned xlim [400, 900])
    ax = axes[0, 0]
    ti, ni = np.where(spikes > 0.5)
    ax.scatter(tw[ti], ni, s=4, color=BLUE, alpha=0.8)
    ax.set_xlim(400.0, 900.0)
    ax.set_title(rf"A. Canonical Frozen Spikes $X_{{\mathrm{{spikes}}}}$ (seed {seed}, N={spikes.shape[1]})", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron index")

    # B: Relative canonical source Q (legend clear of Cell 35 peak)
    ax = axes[0, 1]
    ax.plot(tw, q[:, 0], color=BLUE, lw=1.1, label="Cell 0 (L2/3)")
    ax.plot(tw, q[:, 20], color=ORANGE, lw=1.1, label="Cell 20 (L4)")
    ax.plot(tw, q[:, 35], color=GREEN, lw=1.1, label="Cell 35 (L5)")
    q_max = float(np.max([q[:, 0].max(), q[:, 20].max(), q[:, 35].max()]))
    ax.set_xlim(400.0, 900.0)
    ax.set_ylim(-0.02 * q_max, q_max * 1.32)
    ax.set_title(r"B. Canonical Relative Source $Q$ (Uncalibrated)", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"$Q_i(t)$ (Relative units)")
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.95)

    # C: Laminar LFP proxy
    ax = axes[1, 0]
    im1 = ax.imshow(phi_e.T, aspect="auto", origin="lower", extent=[tw[0], tw[-1], 0.0, 1.0], cmap="RdBu_r")
    ax.set_title(r"C. Laminar LFP Proxy $\Phi_e$ (16 Contacts, Relative)", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Relative depth $z / H$")
    cb1 = fig.colorbar(im1, ax=ax, shrink=0.88)
    cb1.set_label(r"$\Phi_e$ (Relative)")

    # D: CSD proxy (-d^2 Phi / dz^2)
    ax = axes[1, 1]
    vmax = np.percentile(np.abs(csd), 99)
    im2 = ax.imshow(csd.T, aspect="auto", origin="lower", extent=[tw[0], tw[-1], 0.0, 1.0], cmap="PiYG_r", vmin=-vmax, vmax=vmax)
    ax.set_title(r"D. CSD Proxy $-\partial^2 \Phi / \partial z^2$ (Estimates $q / \sigma_e$)", loc="left")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Relative depth $z / H$")
    cb2 = fig.colorbar(im2, ax=ax, shrink=0.88)
    cb2.set_label("CSD proxy (Relative)")

    out = OUT_DIR / "fig2_canonical_source_observation.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig3() -> Path:
    e5 = json.loads((ROOT / "artifacts/protocol_e_integration/e5_interpretation_receipt.json").read_text(encoding="utf-8"))
    w3b = json.loads((ROOT / "artifacts/protocol_w/w3b_parameter_domain/w3b_domain_receipt.json").read_text(encoding="utf-8"))

    dr = e5["per_seed"][0]["Delta_R"]
    vm_owner = float(dr["Delta_X_owner"]["mean_abs_V_m_deviation"])
    sp_owner = float(dr["Delta_X_owner"]["spike_count_difference"])
    vm_nonowner = float(dr["Delta_X_A2_nonowner"]["mean_abs_V_m_deviation"])
    sp_nonowner = float(dr["Delta_X_A2_nonowner"]["spike_count_difference"])
    vm_a1 = float(dr["Delta_X_A1"]["mean_abs_V_m_deviation"])
    sp_a1 = float(dr["Delta_X_A1"]["spike_count_difference"])

    rc = w3b["regime_counts"]
    labels_w = ["D (Dormant)", "X (Active Unresolved)", "S (Robust Stable)", "C (Near-Critical)", "U (Unstable)"]
    vals_w = [int(rc["D"]), int(rc["X"]), int(rc["S"]), int(rc["C"]), int(rc["U"])]
    total_w = sum(vals_w)

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), constrained_layout=True)

    # A: E5 contrast (shortened title to prevent collision with Panel B)
    ax = axes[0]
    groups = ["A2 Owner\n($H_K$ written)", "A2 Non-owner\n(same area)", "A1 Target\n(FB A2$\\to$A1)"]
    x = np.arange(len(groups))
    w = 0.36
    b1 = ax.bar(x - w / 2, [vm_owner, vm_nonowner, vm_a1], width=w, color=BLUE, label=r"Mean $|\Delta V_m|$ (Rel. mV)")
    b2 = ax.bar(x + w / 2, [sp_owner, sp_nonowner, sp_a1], width=w, color=ORANGE, label=r"$\Delta$spikes")
    ax.set_xticks(x, groups)
    ax.set_ylabel("Contrast Magnitude ($D - \\mathrm{N1}$)")
    ax.set_title("A. E5 Contrast (noise=0)", loc="left")
    ax.set_ylim(0, 12.2)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}" if h % 1 else f"{int(h)}", ha="center", va="bottom", fontsize=7.4)
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    # B: E1-E5 containment & leakage summary
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("B. Reduction & Leakage Identities", loc="left")
    _box(ax, 0.04, 0.72, 0.92, 0.22, r"$\mathrm{E2} \to \mathrm{E1}$ ($\tau = 0$) & $\mathrm{E3} \to \mathrm{E2}$", r"Zero delay $\mathcal{D}_0$; neutral $H_K = 1$ exact", fc="#eef4fb", ec=BLUE, title_size=7.8, body_size=7.0)
    _box(ax, 0.04, 0.40, 0.92, 0.22, r"$\mathrm{E4} \to \mathrm{E3}$: Probe Independence", r"$X, H, Q$ bit-identical across probes", fc="#e8f5e9", ec=GREEN, title_size=7.8, body_size=7.0)
    _box(ax, 0.04, 0.08, 0.92, 0.22, r"E5 Leakage (CL-17): $\Gamma_H = I$", r"$\mathrm{N0} \equiv \mathrm{N1}$ bit-exact (nominal seeds 11--13)", fc="#fff8e1", ec=ORANGE, title_size=7.8, body_size=7.0)

    # C: W3b 2187-point domain partition
    ax = axes[2]
    colors_w = [SLATE, ORANGE, GREEN, TEAL, RED]
    bars = ax.barh(range(len(labels_w)), vals_w, color=colors_w)
    ax.set_yticks(range(len(labels_w)), labels_w)
    ax.invert_yaxis()
    ax.set_xlabel(f"Lattice Points (Total = {total_w:,})")
    ax.set_xlim(0, 2400)
    ax.set_title("C. W3b Domain (Unresolved, Not Negative)", loc="left")
    for bar, val in zip(bars, vals_w):
        ax.text(val + 35, bar.get_y() + bar.get_height() / 2, str(val), va="center", ha="left", fontsize=7.8, fontweight="bold")

    out = OUT_DIR / "fig3_reduction_and_causal_propagation.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig4() -> Path:
    ledger = json.loads((ROOT / "artifacts/publication/publication_claim_ledger.json").read_text(encoding="utf-8"))["ledger"]
    papers = json.loads((ROOT / "dashboard/data/replications.json").read_text(encoding="utf-8"))["papers"]
    p056 = json.loads((V0513_RECEIPTS / "p056_s08_column_receipt.json").read_text(encoding="utf-8"))["summary"]

    counts = Counter(r["status"] for r in ledger)
    statuses = ["SUPPORTED", "NEGATIVE", "UNRESOLVED", "METHOD_ONLY"]
    s_vals = [counts.get(s, 0) for s in statuses]

    lit_studies = [p for p in papers if p.get("stage") is not None]
    lit_counts = Counter(p["class"] for p in lit_studies)
    core_count = sum(1 for p in papers if p.get("class") == "core method")

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.0), constrained_layout=True)

    # A: Claim ledger status distribution
    ax = axes[0]
    bars = ax.bar(statuses, s_vals, color=[BLUE, RED, ORANGE, SLATE])
    ax.set_ylabel(f"Number of Claims (Total = {len(ledger)})")
    ax.set_title("A. Claim Ledger Distribution", loc="left")
    ax.set_ylim(0, 18)
    ax.tick_params(axis="x", rotation=18)
    for b, v in zip(bars, s_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, str(v), ha="center", va="bottom", fontsize=8, fontweight="bold")

    # B: Dashboard replications.json (14 literature studies + 8 core-method suites = 22)
    ax = axes[1]
    rep_labels = [
        "Reproduced\n(conditional)",
        "Mixed\n(partial)",
        "Pending\n(scored/no pass)",
        "In progress\n(pilot)",
        "Core-method\nsuites",
    ]
    rep_vals = [
        lit_counts.get("reproduced (conditional)", 0),
        lit_counts.get("mixed", 0),
        lit_counts.get("pending", 0),
        lit_counts.get("in progress", 0),
        core_count,
    ]
    rep_colors = [GREEN, TEAL, RED, ORANGE, SLATE]
    ax.barh(rep_labels, rep_vals, color=rep_colors)
    ax.invert_yaxis()
    ax.set_xlabel(f"Dashboard Entries (14 Studies + 8 Core = {len(papers)})")
    ax.set_xlim(0, 10.0)
    ax.set_title("B. Dashboard Replications (v0.5.13)", loc="left")
    for idx, val in enumerate(rep_vals):
        ax.text(val + 0.18, idx, str(val), va="center", fontweight="bold")

    # C: P-056 v0.5.13 4-class AdEx + L1 column (all 5 arms, legend clear of error bars)
    ax = axes[2]
    arm_keys = [
        ("S08_4class_full", "S08 Full\n(4-class+L1)"),
        ("C_cellular_3class", "C_cellular\n(3-class)"),
        ("C_anatomical_merged_L1", "C_anatomical\n(merged L1)"),
        ("C_connectivity_istdp_off", "C_istdp_off"),
        ("C_connectivity_fixed_grown", "C_fixed_grown"),
    ]
    l5_m = [p056[k]["R_L5_mean"] for k, _ in arm_keys]
    l5_sd = [p056[k]["R_L5_sd"] for k, _ in arm_keys]
    l6_m = [p056[k]["R_L6_mean"] for k, _ in arm_keys]
    l6_sd = [p056[k]["R_L6_sd"] for k, _ in arm_keys]
    x = np.arange(len(arm_keys))
    w = 0.35
    ax.bar(x - w / 2, l5_m, yerr=l5_sd, width=w, color=BLUE, capsize=3, label=r"Apical $R_{L5}$ (mean $\pm$ sd)")
    ax.bar(x + w / 2, l6_m, yerr=l6_sd, width=w, color=TEAL, capsize=3, label=r"Apical $R_{L6}$ (mean $\pm$ sd)")
    ax.set_xticks(x, [lbl for _, lbl in arm_keys], ha="right", rotation=22, rotation_mode="anchor")
    ax.set_ylim(0, 8.2)
    ax.set_ylabel("Relative Apical Power Ratio")
    ax.set_title("C. P-056 Column (5 Arms, N=4,000, n=5)", loc="left")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white")

    out = OUT_DIR / "fig4_replications_and_p056_column.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_fig5() -> Path:
    feas = json.loads((V0513_RECEIPTS / "large_n_herrera_feasibility_a03e2e8b.json").read_text(encoding="utf-8"))["runs"]
    c02 = json.loads((V0513_RECEIPTS / "gdss_c01_c02_large_n_receipt.json").read_text(encoding="utf-8"))["runs"]

    adex_cuda = [r for r in feas if r.get("family") == "adex_edge_list" and r.get("backend") == "cuda" and r.get("status") == "OK"]
    adex_cpu = [r for r in feas if r.get("family") == "adex_edge_list" and r.get("backend") == "cpu" and r.get("status") == "OK"]

    c02_driven = {
        r["n"]: r for r in c02
        if r.get("family") == "adex_edge_list_driven" and r.get("backend") == "cuda" and r.get("status") == "OK"
    }
    r20k = c02_driven[20000]
    r66k = c02_driven[66552]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)

    # A: Construction & warm exec time vs N (a03e2e8b curves + e6d24bff markers)
    ax = axes[0]
    ns_cpu = [r["n"] for r in adex_cpu]
    cs_cpu = [r["construct_s"] for r in adex_cpu]
    ws_cpu = [r["warm_exec_s"] for r in adex_cpu]
    ns_gpu = [r["n"] for r in adex_cuda]
    ws_gpu = [r["warm_exec_s"] for r in adex_cuda]
    ax.plot(ns_cpu, cs_cpu, "o-", color=SLATE, label="Host construct_s (CPU, a03e2e8b)")
    ax.plot(ns_cpu, ws_cpu, "s--", color=ORANGE, label="Warm exec_s (CPU, a03e2e8b)")
    ax.plot(ns_gpu, ws_gpu, "^-", color=BLUE, label="Warm exec_s (CUDA, a03e2e8b)")
    ax.scatter(
        [r20k["n"], r66k["n"]],
        [r20k["warm_exec_s"], r66k["warm_exec_s"]],
        marker="*", s=85, color=GREEN, zorder=5,
        label="Post-C02 driven (CUDA, e6d24bff)",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Network Size N (neurons)")
    ax.set_ylabel("Wall Time (s)")
    ax.set_title("A. AdEx Sparse Scaling (a03e2e8b & e6d24bff)", loc="left")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    # B: Consistent post-C02 (e6d24bff) driven CUDA memory footprint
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
    ax.set_title("B. Post-C02 Driven CUDA Memory (e6d24bff)", loc="left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 80, f"{h:.0f}", ha="center", va="bottom", fontsize=8)
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    out = OUT_DIR / "fig5_scaling_and_boundaries.pdf"
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return out


def build_figS1() -> Path:
    c3 = json.loads((ROOT / "artifacts/protocol_c/c3_condition_summary.json").read_text(encoding="utf-8"))
    a1b = json.loads((ROOT / "artifacts/protocol_c/p2v_a1b_dynamic_search/p2v_a1b_receipt.json").read_text(encoding="utf-8"))
    d3 = json.loads((ROOT / "artifacts/protocol_d_biological_rbs/d3_interpretation_receipt.json").read_text(encoding="utf-8"))
    h4 = json.loads((ROOT / "artifacts/protocol_h_rbd/h4_matrix/h4_interpretation_receipt.json").read_text(encoding="utf-8"))
    v1 = json.loads((ROOT / "artifacts/e2/preregistration/E2b_confirmatory/v1_ping_receipt.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "artifacts/e2/preregistration/E2b_confirmatory/v2_ssa_confirmatory_receipt.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.0), constrained_layout=True)

    # A: C3 + A-1b NO_WAVE totals parsed directly from receipts
    ax = axes[0, 0]
    c3_tw = sum(int(c["N_TW"]) for c in c3["per_condition"])
    c3_nw = sum(int(c["N_NW"]) for c in c3["per_condition"])
    c3_u = sum(int(c["N_U"]) for c in c3["per_condition"])
    a1b_pts = a1b["point_outcomes"].values()
    a1b_tw = sum(int(p["n_traveling_wave_cells"]) for p in a1b_pts)
    a1b_inv = sum(int(p["n_invalid_cells"]) for p in a1b_pts)
    a1b_nw = int(a1b["n_cells"]) - a1b_tw - a1b_inv

    cats = ["Traveling Wave\n(TW)", "Non-Wave\n(Valid Null)", "Unresolved /\nInvalid"]
    c3_v = [c3_tw, c3_nw, c3_u]
    a1b_v = [a1b_tw, a1b_nw, a1b_inv]
    x = np.arange(len(cats))
    w = 0.35
    b_c3 = ax.bar(x - w / 2, c3_v, width=w, color=BLUE, label=f"C3 Ring ({c3_nw}/{c3_tw + c3_nw + c3_u} NO_WAVE)")
    b_a1b = ax.bar(x + w / 2, a1b_v, width=w, color=ORANGE, label=f"A-1b Search ({a1b_nw}/{a1b['n_cells']} NEGATIVE)")
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Cell Count")
    ax.set_title("A. C3 & A-1b Traveling-Wave Nulls", loc="left")
    for b in list(b_c3) + list(b_a1b):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.0, str(int(h)), ha="center", va="bottom", fontsize=7.5)
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    # B: D3 Attenuation vs Mechanism Gate parsed directly from receipt
    ax = axes[0, 1]
    pw = d3["primary_contrast_D_minus_N2"]["pairwise"]
    d_adapt = float(np.mean([row["D_A_adapt"] for row in pw]))
    n2_adapt = float(np.mean([row["N2_A_adapt"] for row in pw]))
    n_m2 = int(d3["questions"]["Q1_mechanism"]["n_M2_pass"])
    n_cells = int(d3["questions"]["Q1_mechanism"]["n_D_cells"])
    n_noadapt = int(d3["questions"]["Q2_adaptation"]["counts"]["NO_ADAPTATION"])

    arms = ["N2\n(kappa=0)", "D\n(Full D2b)"]
    ax.bar(arms, [n2_adapt, d_adapt], width=0.45, color=[SLATE, RED])
    ax.axhline(0.15, color=ORANGE, ls="--", lw=1.2, label=r"Threshold $\theta_A = 0.15$")
    ax.set_ylim(0, 0.43)
    ax.set_ylabel(r"Attenuation Index $A_{\mathrm{adapt}}$")
    ax.set_title(f"B. D3: Attenuation Without Mechanism (M2 = {n_m2}/{n_cells})", loc="left")
    ax.text(1, d_adapt + 0.015, f"NO_ADAPTATION ({n_noadapt}/{n_cells})\nD == N2 ({d_adapt:.4f})", ha="center", va="bottom", fontsize=7.5, color=RED, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    # C: H4 Factorial M_X_area
    ax = axes[1, 0]
    pe = h4["primary_endpoint_results"]
    cells_h4 = ["Short\nUniform", "Short\nHetero", "Long\nUniform", "Long\nHetero"]
    mx_vals = [
        float(pe["M_X_short_uniform"]),
        float(pe["M_X_short_heterogeneous"]),
        float(pe["M_X_long_uniform"]),
        float(pe["M_X_long_heterogeneous"]),
    ]
    ax.bar(cells_h4, mx_vals, color=[SLATE, ORANGE, SLATE, SLATE])
    ax.axhline(0.08, color=RED, ls="--", lw=1.2, label="ABOVE_CHANCE margin (0.08)")
    ax.set_ylim(0, 0.10)
    ax.set_ylabel(r"Excess Decodability $M_{X,\mathrm{area}}$")
    ax.set_title("C. H4 Factorial Memory Assay (NEGATIVE P3)", loc="left")
    ax.text(1, mx_vals[1] + 0.004, f"{mx_vals[1]:.4f}\n(exploratory)", ha="center", va="bottom", fontsize=7.5)
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    # D: E2-PING & E2-SSA Confirmatory Negatives parsed from v1/v2 receipts
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(r"D. E2 Confirmatory Negatives (V1 / V2 at $\theta^*$)", loc="left")
    n_v1_seeds = len(v1["seeds_plan"])
    n_v1_ping = int(v1["aggregation"]["intact_PING_LIKE"])
    v1_sub = v1["verdict"]["subclass"]
    v2_n = len(v2["runs"])
    v2_si = float(v2["pooled"]["SI"])
    v2_lo = float(v2["pooled"]["BCa_lower"])
    v2_hi = float(v2["pooled"]["BCa_upper"])
    v2_swap = float(v2["pooled"]["swap_max_observed"])
    v2_drec = float(v2["S3"]["delta_rec"])
    v2_rho = float(v2["S3"]["rho"])
    _box(
        ax, 0.03, 0.54, 0.94, 0.38,
        f"E2-PING (V1): {n_v1_ping}/{n_v1_seeds} PING_LIKE ({v1_sub})",
        f"C0 adequate: {v1['aggregation']['C0_G_adequate']}/{n_v1_seeds}; negative dphi (I leads E)\nFails G_phase, G_cycle (<10), and harmonic comb",
        fc="#ffebee", ec=RED, title_size=7.8, body_size=6.9,
    )
    _box(
        ax, 0.03, 0.08, 0.94, 0.38,
        f"E2-SSA (V2): {v2_n}/{v2_n} Adequate -> {v2['verdict']['V2_polarity']}",
        f"Pooled SI = {v2_si:.3f}, BCa [{v2_lo:.3f}, {v2_hi:.3f}] (deviant < standard)\nSwap asym max = {v2_swap:.3f} >> 0.10; S3 delta_rec +{v2_drec:.2f} Hz, rho = {v2_rho:.2f}",
        fc="#fff8e1", ec=ORANGE, title_size=7.8, body_size=6.9,
    )

    out = OUT_DIR / "figS1_registered_negatives.pdf"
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
        build_figS1(),
    ]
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
        "schema": "jaxfne.g0_latex_figures.v1",
        "generator": "scripts/publication_figures/build_g0_latex_figures.py",
        "inputs": {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): sha256_file(p) for p in inputs},
        "figures": {p.name: {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in outputs},
    }
    mpath = OUT_DIR / "g0_figure_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Built {len(outputs)} G-0 LaTeX figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
