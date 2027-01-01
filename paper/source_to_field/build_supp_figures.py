"""Build all 20 supplementary figures (figS01.pdf .. figS20.pdf) from verified data."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from .build_main_figures import ad_relative_error
from .fig_style import (
    BLUE,
    CYAN,
    DARK,
    GRAY,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    SERIES_COLORS,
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
BENCH_HH_BASE = DATA_DIR / "baseline_hh_multi.json"
BENCH_HH_P2 = DATA_DIR / "phase2_hh_multi.json"
PHASE_B_QUAL_PATH = DATA_DIR / "phase_b_closure_qual.json"
MULTISEED_PATH = DATA_DIR / "flagship_multiseed.json"


def _load_traces(pid: str) -> dict[str, np.ndarray]:
    with np.load(TRACE_DIR / f"{pid}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _plot_paper_sheet(paper_row: dict[str, Any], out_dir: Path, idx: int) -> tuple[int, list[str]]:
    """Render standardized 4-panel verification sheet for foundational paper R01..R13."""
    pid = paper_row["paper_id"]
    tr = _load_traces(pid)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)

    # A: Primary target trace / curve
    ax = axes[0]
    style_ax(ax, grid=True)
    if pid == "R01":
        ax.plot(tr["t_ms"], tr["v_supra"], color=BLUE, label="Supra")
        ax.plot(tr["t_ms"], tr["v_no_na"], "--", color=RED, label="gNa=0")
        ax.set_xlim(0, 35)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("V (mV)")
    elif pid == "R02":
        x = np.linspace(0, 1, len(tr["sim_20"]))
        ax.plot(x, tr["ana_20"], color=DARK, label="Analytic cosh")
        ax.plot(x, tr["sim_20"], "o", color=BLUE, ms=3.0, label="Hines C=20")
        ax.set_xlabel("x/L")
        ax.set_ylabel("V(x)/V(0)")
    elif pid == "R03":
        ax.plot(np.arange(1, len(tr["isis_adapting"]) + 1), tr["isis_adapting"], "o-", color=ORANGE, label="Adapting")
        ax.plot(np.arange(1, len(tr["isis_non_adapting"]) + 1), tr["isis_non_adapting"], "s--", color=GRAY, label="Non-adapt")
        ax.set_xlabel("Interval")
        ax.set_ylabel("ISI (ms)")
    elif pid == "R04":
        vc = tr["v_classes"]
        t = np.arange(vc.shape[0]) * 0.5
        for k, nm in enumerate(["RS", "IB", "CH", "FS", "LTS"]):
            ax.plot(t, vc[:, k] - k * 110.0, color=SERIES_COLORS[k], lw=0.8, label=nm)
        ax.set_ylim(-540.0, 145.0)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Offset V (mV)")
    elif pid == "R05":
        tw = np.linspace(0, 3.0, len(tr["w_plastic"]))
        ax.plot(tw, tr["w_plastic"], color=BLUE, label="Plastic")
        ax.plot(tw, tr["w_frozen"], "--", color=RED, label="Frozen")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mean w (nS)")
    elif pid == "R06":
        t = np.arange(800) * 0.1
        ax.plot(t, tr["ai_rate"][:800], color=CYAN, lw=0.8, label="AI")
        ax.plot(t, tr["si_slow_rate"][:800], color=PURPLE, lw=0.8, label="SI-slow")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Rate (Hz)")
    elif pid == "R07":
        ax.plot(tr["p_sweep"], tr["up_e"], "o-", color=BLUE, ms=3.0, label="Up")
        ax.plot(tr["p_sweep"], tr["down_e"], "s--", color=ORANGE, ms=3.0, label="Down")
        ax.set_xlabel(r"Input $P_E$")
        ax.set_ylabel("Steady E")
    elif pid == "R08":
        t = np.arange(3000) * 0.1
        ax.plot(t, tr["eeg_135"][:3000], color=BLUE, lw=0.8, label="C=135 (alpha)")
        ax.plot(t, tr["eeg_675"][:3000], color=PURPLE, lw=0.8, alpha=0.8, label="C=675 (sw)")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("EEG (mV)")
    elif pid == "R09":
        rc = tr["r_coupled"]
        f = np.fft.rfftfreq(rc.shape[0], d=0.0001)
        ps = np.abs(np.fft.rfft(rc[:, 0] - np.mean(rc[:, 0]))) ** 2
        pi = np.abs(np.fft.rfft(rc[:, 2] - np.mean(rc[:, 2]))) ** 2
        m = (f >= 2) & (f <= 60)
        ax.semilogy(f[m], ps[m] / np.max(ps[m]), color=BLUE, label="L2/3")
        ax.semilogy(f[m], pi[m] / np.max(pi[m]), color=ORANGE, label="L5/6")
        ax.set_xlabel("Freq (Hz)")
        ax.set_ylabel("Norm PSD")
    elif pid == "R10":
        ax.plot(tr["prof_pk"], tr["contacts"], "o-", color=BLUE, ms=3.0, label="LFP")
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=6.0)
        ax.set_xlabel("LFP (mV proxy)")
        ax.set_ylabel(r"Depth ($\mu$m)")
    elif pid == "R11":
        z = np.linspace(0, 1, len(tr["phi_lay"]))
        ax.plot(z, tr["phi_lay"], color=PURPLE, label="Layered phi")
        ax.set_xlabel("Normalized z")
        ax.set_ylabel("Potential (mV)")
    elif pid == "R12":
        ax.loglog(tr["radii_pop"], tr["pwr_corr"], "o-", color=BLUE, label="Corr")
        ax.loglog(tr["radii_pop"], tr["pwr_uncorr"], "s--", color=ORANGE, label="Uncorr")
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xticks([100, 200, 400, 800, 1600])
        ax.set_xticklabels(["100", "200", "400", "800", "1600"])
        ax.set_xlabel(r"Radius ($\mu$m)")
        ax.set_ylabel("LFP Power")
    elif pid == "R13":
        ax.plot(tr["alphas"], tr["corrs_by_alpha"], "o-", color=BLUE, label="3-seed mean")
        ax.set_xlabel(r"Ephaptic Gain $\alpha$ (ms$^{-1}$)")
        ax.set_ylabel("Pairwise Corr")
    ax.set_title(f"{pid}: Target Signature")
    if pid == "R04":
        ax.legend(loc="upper center", ncol=5, fontsize=5.0, columnspacing=0.8, handlelength=1.2)
    else:
        ax.legend(loc="best", fontsize=6.0)
    panel_label(ax, "A")

    # B: Convergence / Multi-seed stability / Quantitative controls
    ax = axes[1]
    style_ax(ax, grid=True)
    if "dt_errs" in tr:
        steps_x = np.arange(len(tr["dt_errs"]))
        ax.semilogy(steps_x, tr["dt_errs"], "o-", color=CYAN)
        ax.set_xticks(steps_x)
        ax.set_xlabel("Refinement Step")
        ax.set_ylabel("Error (mV)")
    elif "spatial_errs" in tr:
        ax.loglog([10, 20, 40], tr["spatial_errs"], "o-", color=CYAN)
        ax.set_xlabel("Compartments")
        ax.set_ylabel("Rel Error")
    elif "rk4_errs" in tr:
        ax.loglog([2.0, 1.0, 0.5], tr["rk4_errs"], "o-", color=PURPLE)
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xticks([0.5, 1.0, 2.0])
        ax.set_xticklabels(["0.5", "1.0", "2.0"])
        ax.set_xlabel(r"$\Delta t$ (ms)")
        ax.set_ylabel("Error (mV)")
    elif "seg_errs" in tr:
        ax.loglog([15, 30, 60], tr["seg_errs"], "o-", color=CYAN)
        ax.set_xlabel("Segments")
        ax.set_ylabel("Rel Error")
    elif "errs" in tr:
        ax.loglog(tr["n_grid"], tr["errs"], "o-", color=BLUE)
        ax.set_xlabel("N Grid")
        ax.set_ylabel("Max Error (mV)")
    elif "e_rates" in tr:
        ax.bar(["S1", "S2", "S3"], tr["e_rates"], color=BLUE, width=0.5)
        ax.set_ylabel("E Rate (Hz)")
    elif "r_late" in tr:
        ax.bar(["S1", "S2", "S3"], tr["r_late"], color=BLUE, width=0.5)
        ax.set_ylabel("Late Rate (Hz)")
    elif "f_sups" in tr:
        ax.plot([1, 2, 3], tr["f_sups"], "o-", color=BLUE, label="Supra")
        ax.plot([1, 2, 3], tr["f_infs"], "s-", color=ORANGE, label="Infra")
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Random Seed")
        ax.set_ylabel("Peak Freq (Hz)")
        ax.legend(loc="best", fontsize=6.0)
    elif "ai_rate" in tr:
        t_b = np.arange(min(800, len(tr["ai_rate"]))) * 0.1
        ax.plot(t_b, tr["sr_rate"][: len(t_b)], color=BLUE, lw=0.8, label="SR")
        ax.plot(t_b, tr["si_fast_rate"][: len(t_b)], color=ORANGE, lw=0.8, label="SI-fast")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Rate (Hz)")
        ax.legend(loc="best", fontsize=6.0)
    elif "sat_uncorr" in tr:
        ax.bar(["Uncorr", "Corr", "Null"], [float(np.mean(tr["sat_uncorr"])), float(np.mean(tr["sat_corr"])), float(np.mean(tr["null_ratio"]))], color=[ORANGE, BLUE, GRAY], width=0.5)
        ax.set_ylabel("P(200) / P(800)")
    else:
        ax.plot(np.arange(len(tr["v_uncoupled"])) * 0.1, np.std(tr["v_coupled"], axis=1), color=BLUE, label="Coupled")
        ax.plot(np.arange(len(tr["v_uncoupled"])) * 0.1, np.std(tr["v_uncoupled"], axis=1), "--", color=GRAY, label="Uncoupled")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Std(V) (mV)")
        ax.legend(loc="best", fontsize=6.0)
    if "ai_rate" in tr:
        ax.set_title("SR & SI-fast Rates")
    else:
        ax.set_title("Convergence & Multi-Seed Stability")
    panel_label(ax, "B")

    return save_fig(fig, out_dir / f"figS{idx:02d}.pdf")


def build_s14_stiff_coupling(out_dir: Path) -> tuple[int, list[str]]:
    """S14: AdEx2Comp stiff-coupling axial-current conditioning & source contract."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)
    ax = axes[0]
    style_ax(ax, grid=True)
    pb_qual = json.loads(PHASE_B_QUAL_PATH.read_text(encoding="utf-8"))["ocma_cancellation"]
    by_reg = {row["regime"]: row for row in pb_qual if row["gc_nS"] == 1000000.0}
    regs = ["Active", "Refractory", "Spike"]
    vals = [
        round(by_reg[k]["naive_f32_rel_err"] / by_reg[k]["cancelfree_f32_rel_err"])
        for k in ("active_subthresh", "refractory", "spike")
    ]
    bars = ax.bar(regs, vals, color=[BLUE, CYAN, ORANGE], width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(100, 40000)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{int(v):,}x", ha="center", va="bottom", fontsize=7.0)
    ax.set_ylabel("Error Reduction Factor")
    ax.set_title("Cancellation-Free Axial Conditioning")
    panel_label(ax, "A")

    ax = axes[1]
    style_ax(ax, grid=True)
    from jaxfne.emitters_adex import make_adex_params
    from jaxfne.emitters_adex2comp import make_adex2comp_matched_params, simulate_adex2comp
    p2 = make_adex2comp_matched_params(make_adex_params(["E"]), alpha_soma=0.5, g_c_nS=50.0)
    out = simulate_adex2comp(p2, n_steps=200, dt_ms=0.1, I_ext_s_pA=jnp.asarray([450.0]), decay="exp", record_v=True)
    t = np.arange(200) * 0.1
    ax.plot(t, np.asarray(out["I_ax_solved_pA"][:, 0]), color=BLUE, label="I_ax_solved")
    ax.plot(t, np.asarray(out["I_ax_active_pA"][:, 0]), "--", color=ORANGE, label="I_ax_active")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Axial Current (pA)")
    ax.set_title("Solved vs Active Axial Current")
    ax.legend(loc="best")
    panel_label(ax, "B")
    return save_fig(fig, out_dir / "figS14.pdf")


def build_s15_expm1_boundaries(out_dir: Path) -> tuple[int, list[str]]:
    """S15: x/expm1(x) value and gradient continuity across Taylor/asymptotic cuts."""
    from jaxfne.emitters_hh import _x_over_expm1
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)
    xs = np.linspace(-45.0, 45.0, 400)
    vals = np.array([float(_x_over_expm1(jnp.float32(x))) for x in xs])
    g_fn = jax.grad(lambda z: _x_over_expm1(z))
    grads = np.array([float(g_fn(jnp.float32(x))) for x in xs])

    ax = axes[0]
    style_ax(ax, grid=True)
    ax.plot(xs, vals, color=BLUE)
    ax.axvline(-0.25, ls=":", color=GRAY, lw=0.8)
    ax.axvline(0.25, ls=":", color=GRAY, lw=0.8, label=r"$|x|=0.25$")
    ax.axvline(38.0, ls="--", color=RED, lw=0.9, label=r"$x=38.0$")
    ax.set_xlabel("x")
    ax.set_ylabel("x / (exp(x) - 1)")
    ax.set_title("Smooth Value Across Zero & Large Cuts")
    ax.legend(loc="upper right", bbox_to_anchor=(0.78, 0.98), fontsize=6.0)
    panel_label(ax, "A")

    ax = axes[1]
    style_ax(ax, grid=True)
    ax.plot(xs, grads, color=ORANGE)
    ax.axvline(-0.25, ls=":", color=GRAY, lw=0.8)
    ax.axvline(0.25, ls=":", color=GRAY, lw=0.8)
    ax.axvline(38.0, ls="--", color=RED, lw=0.9)
    ax.set_xlabel("x")
    ax.set_ylabel("d/dx [x / (exp(x) - 1)]")
    ax.set_title("Exact Autodiff Gradient Continuity")
    panel_label(ax, "B")
    return save_fig(fig, out_dir / "figS15.pdf")


def build_s16_hines_scaling(out_dir: Path) -> tuple[int, list[str]]:
    """S16: Hines O(N*C) tree parity & GPU C=8,32 runtime comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)
    hh0 = json.loads(BENCH_HH_BASE.read_text())
    hh2 = json.loads(BENCH_HH_P2.read_text())

    ax = axes[0]
    style_ax(ax, grid=True)
    cs = [r["C"] for r in hh0]
    w0 = [r["warm_s"] for r in hh0]
    w2 = [r["warm_s"] for r in hh2]
    x = np.arange(len(cs))
    w = 0.32
    ax.bar(x - w / 2, w0, width=w, color=GRAY, label="Dense linalg.solve")
    ax.bar(x + w / 2, w2, width=w, color=BLUE, label="Hines Tree")
    ax.set_xticks(x)
    ax.set_xticklabels([f"C={c}" for c in cs])
    ax.set_ylabel("GPU Warm Time (s)")
    ax.set_title("HH Multi-Comp GPU Timing (N=16)")
    ax.legend(loc="upper left")
    panel_label(ax, "A")

    ax = axes[1]
    style_ax(ax, grid=True)
    from jaxfne.emitters_hh import HHMorphology, make_hh_params, simulate_hh
    c_vals = [4, 8, 16, 32]
    errs = []
    for c_cnt in c_vals:
        parents = tuple([-1] + [(k - 1) // 2 for k in range(1, c_cnt)])
        morph = HHMorphology(parents=parents, length_um=(15.0,) * c_cnt, radius_um=(1.2,) * c_cnt, ra_ohmcm=3500.0)
        v32 = np.asarray(simulate_hh(make_hh_params(["E"]), n_steps=30, dt_ms=0.05, morphology=morph, I_ext=jnp.asarray([10.0], jnp.float32), record_v=True)["V_mV"])
        with jax.enable_x64():
            v64 = np.asarray(simulate_hh(make_hh_params(["E"]), n_steps=30, dt_ms=0.05, morphology=morph, I_ext=jnp.asarray([10.0], jnp.float64), record_v=True)["V_mV"])
        errs.append(float(np.max(np.abs(v32 - v64))))
    ax.semilogy(c_vals, errs, "o-", color=CYAN)
    ax.set_xlabel("Compartments C")
    ax.set_ylabel("Max |V32 - V64| (mV)")
    ax.set_title("Hines Tree Precision Agreement")
    panel_label(ax, "B")
    return save_fig(fig, out_dir / "figS16.pdf")


def build_s17_cpu_gpu_parity(out_dir: Path) -> tuple[int, list[str]]:
    """S17: CPU vs GPU parity of the laminar CSD proxy and the 1D Poisson solver, at the default precision."""
    from jaxfne import project_laminar_sources
    from jaxfne.fields.solvers import experimental_poisson_1d
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)

    cpu_dev = jax.devices("cpu")[0]
    gpu_devs = jax.devices("gpu")
    assert gpu_devs, "figS17 requires GPU"
    gpu_dev = gpu_devs[0]
    k_src, k_pos = jax.random.split(jax.random.PRNGKey(42))
    src = jax.random.normal(k_src, (32, 16), dtype=jnp.float32)
    pos = jax.random.uniform(k_pos, (16, 3), minval=0.0, maxval=1000.0, dtype=jnp.float32)

    with jax.default_device(cpu_dev):
        csd_c = np.asarray(
            project_laminar_sources(src, pos, n_contacts=8, column_height_mm=1000.0).csd_proxy
        ).ravel()
    with jax.default_device(gpu_dev):
        csd_g = np.asarray(
            project_laminar_sources(src, pos, n_contacts=8, column_height_mm=1000.0).csd_proxy
        ).ravel()
    assert float(np.max(np.abs(csd_c))) > 1.0, "figS17 CSD must be non-zero"

    ax = axes[0]
    style_ax(ax, grid=True)
    ax.scatter(csd_c, csd_g, s=10, c=BLUE, alpha=0.7, rasterized=True)
    lim = max(np.max(np.abs(csd_c)), 1e-6)
    ax.plot([-lim, lim], [-lim, lim], "--", color=GRAY, lw=1.0)
    ax.set_xlabel("CPU CSD (proxy)")
    ax.set_ylabel("GPU CSD (proxy)")
    ax.set_title("Laminar CSD CPU vs GPU")
    panel_label(ax, "A")

    src_p = np.sin(np.linspace(0.0, np.pi, 41, dtype=np.float32))
    src_p -= np.mean(src_p)
    with jax.default_device(cpu_dev):
        phi_c, _, _ = experimental_poisson_1d(src_p, 1.0, 0.05, precision="float32")
    with jax.default_device(gpu_dev):
        phi_g, _, _ = experimental_poisson_1d(src_p, 1.0, 0.05, precision="float32")
    ax = axes[1]
    style_ax(ax, grid=True)
    ax.semilogy(np.maximum(np.abs(np.asarray(phi_g) - np.asarray(phi_c)), 1e-10), color=ORANGE)
    ax.set_ylim(5e-11, 1e-7)
    ax.set_xlabel("Grid Index")
    ax.set_ylabel(r"$|\phi_{\mathrm{GPU}} - \phi_{\mathrm{CPU}}|$ (mV)")
    ax.set_title("Poisson 1D CPU vs GPU Difference")
    panel_label(ax, "B")
    return save_fig(fig, out_dir / "figS17.pdf")


def build_s18_memory_decimation(out_dir: Path) -> tuple[int, list[str]]:
    """S18: Isolated-process VmHWM memory & HDP in-scan decimation savings."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)
    ax = axes[0]
    style_ax(ax, grid=True)
    pb_qual_mem = json.loads(PHASE_B_QUAL_PATH.read_text(encoding="utf-8"))["isolated_vmhwm"]
    modes = ["Spikes", "Streaming", "Full V"]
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
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, cpu_m, width=w, color=ORANGE, label="CPU VmHWM")
    ax.bar(x + w / 2, gpu_m, width=w, color=CYAN, label="GPU Host VmHWM")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylabel("Peak Memory (MiB)")
    ax.set_title("4,000-Neuron Peak Memory")
    ax.legend(loc="upper left")
    panel_label(ax, "A")

    ax = axes[1]
    style_ax(ax, grid=True)
    strides = np.array([1, 2, 5, 10, 25, 50])
    ax.plot(strides, 100.0 / strides, "o-", color=BLUE)
    ax.set_xlabel("Record Stride")
    ax.set_ylabel("Analytical float32 Buffer (% Full)")
    ax.set_title("Analytical Trace-Buffer Scaling")
    panel_label(ax, "B")
    return save_fig(fig, out_dir / "figS18.pdf")


def poisson_source_gradients() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every second grid index with the AD and central-FD gradients of the 1D Poisson loss there (Fig. S19)."""
    from jaxfne.fields.solvers import experimental_poisson_1d
    with jax.enable_x64():
        n = 41
        dx = 1.0 / n
        z = (np.arange(n) + 0.5) * dx
        s0 = jnp.asarray(np.sin(2 * np.pi * z) - np.mean(np.sin(2 * np.pi * z)), jnp.float64)

        def loss(s):
            ph, _, _ = experimental_poisson_1d(s, 0.3, dx, precision="float64")
            return jnp.sum(ph ** 2)

        g_ad = np.asarray(jax.grad(loss)(s0))
        idxs = np.arange(0, n, 2)
        g_fd = np.array([
            float(loss(s0 + np.eye(1, n, i).ravel() * 1e-7) - loss(s0 - np.eye(1, n, i).ravel() * 1e-7)) / 2e-7
            for i in idxs
        ])
    return idxs, g_ad[idxs], g_fd


def build_s19_ad_summary(out_dir: Path) -> tuple[int, list[str]]:
    """S19: End-to-end AD vs Finite-Difference parity on Poisson 1D."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)
    idxs, g_ad, g_fd = poisson_source_gradients()
    ax = axes[0]
    style_ax(ax, grid=True)
    ax.plot(idxs, g_ad, "o", color=BLUE, ms=3.5, label="AD")
    ax.plot(idxs, g_fd, "x", color=RED, ms=4.0, label="FD")
    ax.set_xlabel("Grid Index")
    ax.set_ylabel(r"$\partial\mathcal{L}/\partial s$")
    ax.set_title("Poisson 1D AD vs FD Profile")
    ax.legend(loc="best")
    panel_label(ax, "A")

    ax = axes[1]
    style_ax(ax, grid=True)
    rel = ad_relative_error(g_ad, g_fd)  # NaN, so a gap, at the zero derivative
    ax.semilogy(idxs, np.maximum(rel, 1e-14), "s-", color=PURPLE, ms=3.0)
    ax.margins(y=0.12)
    ax.set_xlabel("Grid Index")
    ax.set_ylabel("Relative Error")
    ax.set_title("Pointwise AD Relative Error")
    panel_label(ax, "B")
    return save_fig(fig, out_dir / "figS19.pdf")


def build_s20_flagship_multiseed(out_dir: Path) -> tuple[int, list[str]]:
    """S20: Multi-seed flagship recovery distribution and feedforward near-null mode."""
    ms = json.loads(MULTISEED_PATH.read_text(encoding="utf-8"))
    fcl = json.loads((SCORECARD_PATH.parent / "flagship_closed_loop.json").read_text(encoding="utf-8"))
    ident = fcl["identifiability"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)

    # A: Per-seed parameter recovery error across 5 noise realizations
    ax = axes[0]
    style_ax(ax, grid=True)
    plabels = [r"$I_{\mathrm{drive}}$", r"$\sigma_0$", r"$r_\sigma$", r"$g_c$", r"$\alpha$"]
    xp = np.arange(len(plabels))
    p1_mat = np.array([r["p1_rel_err_pct"] for r in ms["per_seed"]], dtype=float)
    p2_mat = np.array([r["p2_rel_err_pct"] for r in ms["per_seed"]], dtype=float)
    for k in range(5):
        ax.scatter(np.full(5, xp[k] - 0.14), p1_mat[:, k], s=14, color=RED, alpha=0.8, label="Protocol 1 (5 seeds)" if k == 0 else None)
        ax.scatter(np.full(5, xp[k] + 0.14), p2_mat[:, k], s=14, color=GREEN, alpha=0.85, label="Protocol 2 (5 seeds)" if k == 0 else None)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 400.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(plabels)
    ax.set_ylabel("Recovery Error (%)")
    ax.set_title("5-Seed Parameter Recovery")
    ax.legend(loc="upper right", bbox_to_anchor=(0.78, 0.98), fontsize=6.0)
    panel_label(ax, "A")

    # B: Feedforward (alpha=0) vs Closed-loop singular spectra
    ax = axes[1]
    style_ax(ax, grid=True)
    sv_ff = np.asarray(ident["sv_feedforward_single"], dtype=float)
    sv_cl = np.asarray(ident["sv_single_condition"], dtype=float)
    sv_p2 = np.asarray(ident["sv_multi_condition"], dtype=float)
    ax.semilogy(np.arange(1, len(sv_ff) + 1), sv_ff, "^:", color=GRAY, ms=4.0, label=r"Feedforward ($\alpha=0$)")
    ax.semilogy(np.arange(1, len(sv_cl) + 1), sv_cl, "s--", color=RED, ms=3.8, label="Ephaptic P1")
    ax.semilogy(np.arange(1, len(sv_p2) + 1), sv_p2, "o-", color=BLUE, ms=3.8, label="Ephaptic P2")
    ax.set_xticks(np.arange(1, 6))
    ax.set_xlabel("Singular Mode k")
    ax.set_ylabel(r"Singular Value $\sigma_k(J_w)$")
    ax.set_title(rf"Nullspace Alignment $|\langle v_{{\min}}, e_{{\mathrm{{scale}}}}\rangle|={ident['null_align_ff_scale']:.4f}$", fontsize=7.5)
    ax.legend(loc="lower left", fontsize=5.6)
    panel_label(ax, "B")
    return save_fig(fig, out_dir / "figS20.pdf")


def build_all_supp(out_dir: Path) -> list[dict[str, Any]]:
    """Build figS01.pdf .. figS20.pdf and return manifest records."""
    scorecard = json.loads(SCORECARD_PATH.read_text(encoding="utf-8"))
    records = []
    for idx, prow in enumerate(scorecard["papers"], start=1):
        sz, findings = _plot_paper_sheet(prow, out_dir, idx)
        records.append({"file": f"figS{idx:02d}.pdf", "bytes": sz, "findings": findings})

    extra = [
        ("figS14.pdf", lambda: build_s14_stiff_coupling(out_dir)),
        ("figS15.pdf", lambda: build_s15_expm1_boundaries(out_dir)),
        ("figS16.pdf", lambda: build_s16_hines_scaling(out_dir)),
        ("figS17.pdf", lambda: build_s17_cpu_gpu_parity(out_dir)),
        ("figS18.pdf", lambda: build_s18_memory_decimation(out_dir)),
        ("figS19.pdf", lambda: build_s19_ad_summary(out_dir)),
        ("figS20.pdf", lambda: build_s20_flagship_multiseed(out_dir)),
    ]
    for fname, fn in extra:
        sz, findings = fn()
        records.append({"file": fname, "bytes": sz, "findings": findings})
    return records
