"""Visual suites for laminar column tutorials (Etude No. 1).

Docs: ``docs/tutorials/`` + ``docs/guides/interop/plotly_visualization.md``
(https://jaxfne.readthedocs.io/en/latest/tutorials/): update when these suites change.
"""
from __future__ import annotations

import matplotlib.figure
import numpy as np
from pathlib import Path
from typing import Any, Tuple, Sequence


def _apply_dark_theme(fig, ax=None):
    """Apply dark theme to matplotlib figure."""
    fig.patch.set_facecolor('#0d0d10')
    for text in fig.texts:
        text.set_color('#f5f5f5')
    if hasattr(fig, "_suptitle") and fig._suptitle is not None:
        try:
            fig._suptitle.set_color('#f5f5f5')
        except Exception:
            pass
    if ax is not None:
        # Handle different ax inputs
        if isinstance(ax, np.ndarray):
            axes = ax.flatten().tolist()
        elif isinstance(ax, (list, tuple)):
            axes = list(ax) if not isinstance(ax, list) else ax
        else:
            axes = [ax]

        for a in axes:
            if a is None or not hasattr(a, 'set_facecolor'):
                continue
            a.set_facecolor('#121217')
            a.tick_params(colors='#f5f5f5')
            for spine in a.spines.values():
                spine.set_color('#2a2a35')
            a.xaxis.label.set_color('#f5f5f5')
            a.yaxis.label.set_color('#f5f5f5')
            a.title.set_color('#f5f5f5')
    return fig


def visualize_laminar_column_3d(
    model: dict,
    cfg: object,
    title: str = "Laminar Column",
    output_png: str | Path | None = None,
    output_html: str | Path | None = None,
    show_edges: bool = False,
    return_node_table: bool = False,
    theme: str = "dark",
) -> matplotlib.figure.Figure | Tuple[matplotlib.figure.Figure, Any]:
    """Create 3D visualization of laminar column network.

    Parameters
    ----------
    model : dict
        Model from build_laminar_column()
    cfg : LaminarColumnConfig
        Configuration
    title : str
        Figure title
    output_png : str/Path or None
        Path to save PNG
    output_html : str/Path or None
        Path to save Plotly HTML
    show_edges : bool
        Whether to show synaptic edges
    return_node_table : bool
        Whether to return neuron table
    theme : str
        Visual theme ("dark", "light")

    Returns
    -------
    tuple of (fig, node_table) if return_node_table else fig
        fig: matplotlib Figure or Plotly Figure
        node_table: DataFrame with neuron positions
    """
    from .core import require_matplotlib
    require_matplotlib()
    import matplotlib.pyplot as plt

    neurons_df = model['neurons']
    positions_m = model['positions_m']

    # Prepare node table for return
    node_table = neurons_df.copy()

    # Create matplotlib 3D figure
    fig = plt.figure(figsize=(10, 8), dpi=150)
    ax = fig.add_subplot(111, projection='3d')

    # Plot neurons by cell type
    cell_colors = {
        'E': '#1f77b4',
        'PV': '#d62728',
        'SST': '#2ca02c',
        'VIP': '#9467bd',
    }

    for cell_type in neurons_df['cell_type'].unique():
        mask = (neurons_df['cell_type'] == cell_type).to_numpy()
        positions_subset = positions_m[mask]
        color = cell_colors.get(cell_type, '#808080')
        ax.scatter(positions_subset[:, 0], positions_subset[:, 1], positions_subset[:, 2],
                  s=20, c=color, label=cell_type, alpha=0.7)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    ax.legend(loc='upper left', fontsize=8)

    # Apply dark theme
    if theme == "dark":
        _apply_dark_theme(fig, ax)

    # Save PNG
    if output_png is not None:
        output_png = Path(output_png)
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Saved: {output_png}")

    # Attempt Plotly HTML (optional)
    if output_html is not None:
        try:
            import plotly.graph_objects as go

            fig_plotly = go.Figure(data=[
                go.Scatter3d(
                    x=neurons_df.loc[neurons_df['cell_type'] == ct, 'x_m'],
                    y=neurons_df.loc[neurons_df['cell_type'] == ct, 'y_m'],
                    z=neurons_df.loc[neurons_df['cell_type'] == ct, 'z_m'],
                    mode='markers',
                    marker=dict(size=4, color=cell_colors.get(ct, '#808080')),
                    name=ct,
                )
                for ct in neurons_df['cell_type'].unique()
            ])

            fig_plotly.update_layout(
                title=title,
                scene=dict(xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)'),
                template='plotly_dark',
                paper_bgcolor='#0d0d10',
                plot_bgcolor='#121217',
                font=dict(color='#f5f5f5'),
            )

            output_html = Path(output_html)
            output_html.parent.mkdir(parents=True, exist_ok=True)
            fig_plotly.write_html(str(output_html), include_plotlyjs='cdn', full_html=True)
            print(f"Saved: {output_html}")
        except ImportError:
            print("Plotly not available; skipping HTML export")

    if return_node_table:
        return fig, node_table
    else:
        return fig


def activity_trace_suite(
    trials: dict,
    cfg: object,
    stage: str = "initial",
    duration_window_ms: Tuple[float, float] | None = None,
    psd_freq_range_hz: Tuple[float, float] = (1.0, 150.0),
    psd_log_x: bool = True,
    psd_smooth_sigma: float = 1.5,
    lfp_gain: float = 5.0,
    min_trace_spacing: float = 500.0,
    output_png: str | Path | None = None,
    theme: str = "dark",
    area_index: int = 0,
) -> matplotlib.figure.Figure:
    """Create activity trace suite (raster, LFP, CSD, PSD).

    Parameters
    ----------
    trials : dict
        Trials dict from simulate_laminar_trials()
    cfg : LaminarColumnConfig or object
        Configuration specification.
    stage : str
        Stage label for title.
    duration_window_ms : tuple or None
        Time window (tmin, tmax) to display.
    psd_freq_range_hz : tuple
        Frequency range for PSD.
    psd_log_x : bool
        Log frequency axis for PSD.
    psd_smooth_sigma : float
        Gaussian smoothing for PSD.
    lfp_gain : float
        Gain for LFP visibility.
    min_trace_spacing : float
        Minimum spacing for traces.
    output_png : str/Path or None
        Path to save PNG.
    theme : str
        Visual theme ("dark" or "light").
    area_index : int
        Index of target cortical area to plot.

    Returns
    -------
    matplotlib.figure.Figure
        Calculated and rendered activity trace suite figure.
    """
    from .core import require_matplotlib
    require_matplotlib()
    import matplotlib.pyplot as plt
    from .core import welch_psd

    spikes = trials['spikes']  # (trials, T, N)
    time_ms = trials['time_ms']  # (T,)
    lfp = trials['lfp_contacts']
    csd = trials['csd_contacts']

    # Per-area 4-D contract (trials, areas, T, contacts): select one area.
    # Legacy 3-D form (trials, T, contacts) passes through unchanged.
    if lfp.ndim == 4:
        lfp = lfp[:, area_index]
    if csd.ndim == 4:
        csd = csd[:, area_index]

    # Average over trials
    spikes_mean = spikes.mean(axis=0)  # (T, N)
    lfp_mean = lfp.mean(axis=0)  # (T, contacts)
    csd_mean = csd.mean(axis=0)  # (T, contacts)

    # Set window
    if duration_window_ms is None:
        duration_window_ms = (time_ms[0], time_ms[-1])

    mask = (time_ms >= duration_window_ms[0]) & (time_ms <= duration_window_ms[1])
    t_window = time_ms[mask]

    # Create 2×2 subplot grid
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.suptitle(f"{stage.capitalize()} Activity Suite", fontsize=12)

    # Panel 1: Raster
    spike_times, neuron_ids = np.where(spikes_mean[mask])
    spike_times = t_window[spike_times]
    axes[0, 0].scatter(spike_times, neuron_ids, s=0.5, c='#f5f5f5', alpha=0.4)
    axes[0, 0].set_xlabel('Time (ms)')
    axes[0, 0].set_ylabel('Neuron index')
    axes[0, 0].set_title('Spike Raster')

    # Panel 2: LFP traces: stacked per-channel waterfall (one row per contact,
    # non-overlapping), superficial contact at top, deep at bottom.
    lfp_win = lfp_mean[mask]                      # (T_win, n_contacts)
    n_ch = lfp_win.shape[1]
    # Per-channel z-score so every contact has comparable amplitude.
    ch_mean = lfp_win.mean(axis=0, keepdims=True)
    ch_std = lfp_win.std(axis=0, keepdims=True) + 1e-9
    lfp_z = (lfp_win - ch_mean) / ch_std
    row_spacing = 4.0                            # in z-score units (non-overlap)
    cmap = plt.get_cmap('viridis')
    for ci in range(n_ch):
        offset = ci * row_spacing
        axes[0, 1].plot(
            t_window, lfp_z[:, ci] * lfp_gain * 0.2 + offset,
            lw=0.6, color=cmap(ci / max(n_ch - 1, 1)),
        )
    axes[0, 1].set_xlabel('Time (ms)')
    axes[0, 1].set_ylabel('Contact (depth)')
    axes[0, 1].set_title(f'LFP Traces ({n_ch} channels)')
    tick_idx = np.linspace(0, n_ch - 1, min(n_ch, 8)).astype(int)
    axes[0, 1].set_yticks([i * row_spacing for i in tick_idx])
    axes[0, 1].set_yticklabels([str(int(i)) for i in tick_idx])
    axes[0, 1].set_ylim(-row_spacing, (n_ch) * row_spacing)
    axes[0, 1].invert_yaxis()                    # contact 0 (superficial) at top

    # Panel 3: CSD heatmap
    if csd_mean.shape[1] > 1:
        im = axes[1, 0].imshow(
            csd_mean[mask].T, aspect='auto', origin='upper',
            extent=[duration_window_ms[0], duration_window_ms[1], csd_mean.shape[1], 0],
            cmap='RdBu_r',
        )
        axes[1, 0].set_xlabel('Time (ms)')
        axes[1, 0].set_ylabel('Contact')
        axes[1, 0].set_title('CSD-like Heatmap')
        fig.colorbar(im, ax=axes[1, 0], fraction=0.046)

    # Panel 4: Compute real PSD instead of mock random noise
    try:
        if hasattr(cfg, "dt_ms"):
            dt_ms = float(cfg.dt_ms)
        elif isinstance(cfg, dict) and "dt_ms" in cfg:
            dt_ms = float(cfg["dt_ms"])
        elif len(time_ms) > 1:
            dt_ms = float(np.median(np.diff(time_ms)))
        else:
            dt_ms = 0.1
        if not np.isfinite(dt_ms) or dt_ms <= 0.0:
            raise ValueError(f"dt_ms must be positive and finite; got {dt_ms!r}")

        fs = 1000.0 / dt_ms
        freq_hz, psd = welch_psd(lfp_mean[mask], fs, nperseg=256)
        # mask within frequency range
        mask_psd = (freq_hz >= psd_freq_range_hz[0]) & (freq_hz <= psd_freq_range_hz[1])
        freq_hz = freq_hz[mask_psd]
        psd = psd[mask_psd, :]
    except Exception as e:
        raise RuntimeError(f"PSD computation failed in activity_trace_suite: {e}") from e

    for ci in range(min(3, psd.shape[1])):
        if psd_log_x:
            axes[1, 1].loglog(freq_hz, psd[:, ci], lw=1.5, label=f'Contact {ci}')
        else:
            axes[1, 1].semilogy(freq_hz, psd[:, ci], lw=1.5, label=f'Contact {ci}')

    axes[1, 1].set_xlabel('Frequency (Hz)')
    axes[1, 1].set_ylabel('Power (a.u.)')
    axes[1, 1].set_title('PSD')
    axes[1, 1].legend(fontsize=8)

    # Apply dark theme
    if theme == "dark":
        _apply_dark_theme(fig, axes.flatten())

    fig.tight_layout()

    # Save PNG
    if output_png is not None:
        output_png = Path(output_png)
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Saved: {output_png}")

    return fig


def _spectrolaminar_inputs_from_model(
    model, *, n_trials, duration_ms, dt_ms, seed, signal, freq_min_hz, freq_max_hz,
    freq_count, recurrent_backend, enable_homeostasis, homeostasis_params,
    alpha_beta_range_hz, gamma_range_hz, column_height_m,
):
    """Build (specs, model_dict, cfg, trials) for spectrolaminar_suite_3panel from a
    constructed (Configuration-path) Model by running ``n_trials`` simulations.

    Collects the laminar proxy field contacts (CSD/LFP-proxy) and spikes per trial,
    computes the depth x frequency relative-power profile via the shared
    ``spectrolaminar_from_trials`` spectral routine, and assembles a neurons table
    (depth-from-L4 per neuron) for the firing-rate-by-depth panel. Proxy readout.
    """
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    import jaxfne as jtfne
    from jaxfne.tutorial_utils import spectrolaminar_from_trials

    field_key = {"csd": "csd_proxy", "lfp": "lfp_proxy", "phi": "phi_e_proxy"}[signal]
    sig_key = {"csd": "csd_contacts", "lfp": "lfp_contacts", "phi": "phi_contacts"}[signal]

    rt_kwargs = dict(recurrent_backend=recurrent_backend, enable_homeostasis=enable_homeostasis)
    if homeostasis_params is not None:
        rt_kwargs["homeostasis_params"] = homeostasis_params

    contacts, spikes = [], []
    for i in range(int(n_trials)):
        sig = jtfne.simulate(model, sim=jtfne.Simulation(
            duration_ms=duration_ms, dt_ms=dt_ms, seed=int(seed) + i,
            runtime=jtfne.RuntimeConfig(**rt_kwargs)))
        contacts.append(np.asarray(getattr(sig.field, field_key)))   # (T, n_contacts)
        spikes.append(np.asarray(sig.spikes))                        # (T, N)
    contacts = np.stack(contacts)                                    # (n_trials, T, n_contacts)
    spikes = np.stack(spikes)                                        # (n_trials, T, N)
    n_contacts = contacts.shape[-1]

    l4_ref_rel = 0.5
    cfg = SimpleNamespace(
        dt_ms=dt_ms, duration_ms=duration_ms, freq_min_hz=freq_min_hz,
        freq_max_hz=freq_max_hz, freq_count=freq_count, l4_ref_rel=l4_ref_rel,
        cz_m=column_height_m, output_dir=None, n_trials=int(n_trials),
    )
    trials = {sig_key: contacts, "spikes": spikes,
              "contact_depths_m": np.linspace(0.0, column_height_m, n_contacts)}

    nt = model.neuron_table()
    areas = sorted({r["area"] for r in nt})
    cfg.areas = areas
    specs = {}
    for ai, area in enumerate(areas):
        _, prof = spectrolaminar_from_trials(
            trials, cfg, signal_key=sig_key, area_name=area,
            alpha_beta_range_hz=alpha_beta_range_hz, gamma_range_hz=gamma_range_hz)
        prof["n_trials"] = int(n_trials)
        prof["similarity_percent"] = float("nan")
        specs[area] = prof

    z = np.array([float(r["z"]) for r in nt])
    zn = (z - z.min()) / (float(np.ptp(z)) + 1e-9)
    pos_from_l4 = zn * column_height_m - l4_ref_rel * column_height_m
    neurons = pd.DataFrame({
        "area": [r["area"] for r in nt],
        "cell_type": [r["cell_type"] for r in nt],
        "layer": [r["layer"] for r in nt],
        "pos_from_l4": pos_from_l4,
    })
    return specs, {"neurons": neurons}, cfg, trials


def spectrolaminar_suite_3panel(
    specs,
    model: dict | None = None,
    cfg: object | None = None,
    stage: str = "initial",
    areas: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    theme: str = "dark",
    density_bins: int = 33,
    density_smooth_sigma: float = 1.2,
    power_vmin: float = 0.48,
    power_vmax: float = 0.94,
    profile_smooth_sigma: float = 1.0,
    power_smooth_sigmas: Sequence[float] | None = None,
    freq_bin_factor: int = 3,
    trials: dict | None = None,
    *,
    n_trials: int = 8,
    duration_ms: float = 2000.0,
    dt_ms: float = 0.5,
    seed: int = 0,
    signal: str = "csd",
    freq_min_hz: float = 1.0,
    freq_max_hz: float = 150.0,
    freq_count: int = 96,
    recurrent_backend: str = "edge_list",
    enable_homeostasis: bool = False,
    homeostasis_params: dict | None = None,
    alpha_beta_range_hz: tuple = (10.0, 25.0),
    gamma_range_hz: tuple = (40.0, 150.0),
    column_height_m: float = 0.0016,
) -> dict[str, matplotlib.figure.Figure]:
    """Create the spectrolaminar suite per area (the standard laminar readout).

    Two calling conventions:

    * **Standard (Configuration path):** ``spectrolaminar_suite_3panel(model, ...)``
      where ``model`` is a constructed :class:`~jaxfne.Model` (e.g. from
      ``build_laminar_column(...).set_emitter(...).field(...)`` + ``construct``).
      Runs ``n_trials`` simulations internally (keyword args ``n_trials``,
      ``duration_ms``, ``dt_ms``, ``seed``, ``signal`` in {"csd","lfp","phi"},
      ``freq_*``, ``recurrent_backend``, ``enable_homeostasis``,
      ``homeostasis_params``), then builds the depth x frequency relative-power
      specs, the per-neuron depth table, and the trials, and renders below.
    * **Legacy (tutorial pipeline):** ``spectrolaminar_suite_3panel(specs, model_dict, cfg)``
      with ``specs`` from ``spectrolaminar_from_trials`` / ``summarize_spectrolaminar_similarity``.

    Proxy readout only (``*_proxy`` field); truth gates unchanged.

    Parameters
    ----------
    specs : dict | Model
        A constructed Model (standard path) OR a specs dict (legacy path).
    model : dict, optional
        Legacy: model dict from the tutorial ``build_laminar_column`` (with
        ``model['neurons']``). Ignored / auto-built in the standard path.
    cfg : LaminarColumnConfig, optional
        Legacy configuration. Auto-built in the standard path.
    stage : str
        Stage label
    areas : sequence or None
        Areas to plot (default: all)
    output_dir : str/Path or None
        Output directory for PNGs
    theme : str
        Visual theme
    density_bins, density_smooth_sigma : int, float
        Cell density histogram parameters
    power_vmin, power_vmax : float
        Color limits for power heatmap
    profile_smooth_sigma : float
        Gaussian smoothing for alpha-beta/gamma profiles (panel C)
    power_smooth_sigmas : sequence of 2 floats or None
        Smoothing sigmas for panel B (mean relative power spectrum):
        [sigma_freq, sigma_depth]. Default [1.0, 1.0] applies minimal smoothing.
        [5.0, 1.0] applies 5x smoothing along frequency axis (rows).
    freq_bin_factor : int
        Panel B only: average groups of this many adjacent frequency bins to
        widen the frequency resolution of the depth x frequency heatmap
        (default 3 -> 3x wider bins). 1 disables binning.

    Returns
    -------
    dict mapping area -> Figure
    """
    from .core import require_matplotlib
    require_matplotlib()
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d as gauss1d

    # Standard (Configuration-path) entry: called with a constructed Model as the
    # first argument. Run n_trials simulations, build the depth x frequency specs,
    # neurons table, and trials internally, then render below. Legacy callers pass
    # (specs, model_dict, cfg) from the tutorial trial pipeline and skip this.
    if hasattr(specs, "neuron_table") and hasattr(specs, "params"):
        specs, model, cfg, trials = _spectrolaminar_inputs_from_model(
            specs, n_trials=n_trials, duration_ms=duration_ms, dt_ms=dt_ms,
            seed=seed, signal=signal, freq_min_hz=freq_min_hz,
            freq_max_hz=freq_max_hz, freq_count=freq_count,
            recurrent_backend=recurrent_backend, enable_homeostasis=enable_homeostasis,
            homeostasis_params=homeostasis_params, alpha_beta_range_hz=alpha_beta_range_hz,
            gamma_range_hz=gamma_range_hz, column_height_m=column_height_m,
        )

    if areas is None:
        areas = cfg.areas

    if output_dir is None:
        output_dir = getattr(cfg, "output_dir", None)
    # output_dir may be None (in-memory only: return figures without writing PNGs).
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    line_color = '#f5f5f5' if theme == "dark" else '#202020'
    figs = {}

    # Spectrolaminar bands (Hz) from caller args.
    ab_lo, ab_hi = float(alpha_beta_range_hz[0]), float(alpha_beta_range_hz[1])
    gm_lo, gm_hi = float(gamma_range_hz[0]), float(gamma_range_hz[1])

    for area in areas:
        # Genuine per-area spec (specs is keyed by area name).
        spec = specs[area] if area in specs else specs

        # Canonical 3-panel layout (matches the empirical spectrolaminar motif):
        #   A  superficial-vs-deep relative-power spectra (own y = relative power)
        #   B  depth x frequency relative-power heatmap   (y = laminar depth)
        #   C  alpha-beta / gamma band power vs depth      (shares depth with B)
        have_firing = trials is not None and 'spikes' in trials
        if have_firing:
            fig = plt.figure(figsize=(18, 5), dpi=150, layout='constrained')
            grid = fig.add_gridspec(1, 4, width_ratios=[0.85, 1.5, 0.7, 0.7])
            axA = fig.add_subplot(grid[0, 0])
            axB = fig.add_subplot(grid[0, 1])
            axC = fig.add_subplot(grid[0, 2], sharey=axB)
            axD = fig.add_subplot(grid[0, 3], sharey=axB)
            axes = [axA, axB, axC, axD]
        else:
            fig = plt.figure(figsize=(15, 5), dpi=150, layout='constrained')
            grid = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.7, 0.85])
            axA = fig.add_subplot(grid[0, 0])
            axB = fig.add_subplot(grid[0, 1])
            axC = fig.add_subplot(grid[0, 2], sharey=axB)
            axD = None
            axes = [axA, axB, axC]

        n_trials = int(spec.get('n_trials', getattr(cfg, 'n_trials', 0)))
        sim_pct = float(spec.get('similarity_percent', float('nan')))
        fig.suptitle(
            f"{stage}: TFNE-Izhikevich spectrolaminar suite "
            f"({n_trials} trials, area {area}, similarity {sim_pct:.1f}%)",
            fontsize=12,
        )

        # Depth axis from the spec's contact positions (mm).
        pos_from_l4 = np.asarray(spec['pos_from_l4'], dtype=float) * 1.0e3  # m -> mm
        pos_lo, pos_hi = float(pos_from_l4.min()), float(pos_from_l4.max())
        freq_hz = np.asarray(spec['freq_hz'], dtype=float)
        gm_hi_eff = min(gm_hi, float(freq_hz[-1]))

        # spec['relative_power'] is (n_freqs, n_contacts): per-frequency relative
        # power across depth. Optionally smooth.
        relative_power = np.asarray(spec['relative_power'], dtype=float)
        if power_smooth_sigmas is not None:
            sigma_freq, sigma_depth = power_smooth_sigmas[0], power_smooth_sigmas[1]
            if sigma_freq > 0 or sigma_depth > 0:
                relative_power = gauss1d(relative_power, sigma=sigma_freq, axis=0)
                relative_power = gauss1d(relative_power, sigma=sigma_depth, axis=1)

        # ── Panel A: Superficial vs Deep relative-power spectra ───────────────
        # Superficial = contacts above L4 (pos_from_l4 < 0); deep = below (> 0).
        sup_mask = pos_from_l4 <= np.percentile(pos_from_l4, 33.0)
        deep_mask = pos_from_l4 >= np.percentile(pos_from_l4, 67.0)

        def _curve(mask):
            if not np.any(mask):
                return np.zeros_like(freq_hz)
            s = relative_power[:, mask].mean(axis=1)
            sigma = float(profile_smooth_sigma)
            if sigma > 0:
                s = gauss1d(s, sigma)
            peak = float(s.max())
            return s / peak if peak > 0 else s

        axA.plot(freq_hz, _curve(sup_mask), color='#e8820e', lw=2.0, label='Superficial')
        axA.plot(freq_hz, _curve(deep_mask), color='#7b2fbf', lw=2.0, label='Deep')
        axA.axvspan(ab_lo, ab_hi, color='#1f4fe0', alpha=0.12)
        axA.axvspan(gm_lo, gm_hi_eff, color='#e01f1f', alpha=0.10)
        axA.set_title('Relative power spectra (superficial vs deep)', fontsize=10)
        axA.set_xlabel('Frequency (Hz)')
        axA.set_ylabel('Relative power')
        axA.set_xlim(float(freq_hz[0]), float(freq_hz[-1]))
        axA.legend(fontsize=8, loc='lower right')

        # ── Panel B: Depth x Frequency relative-power heatmap ─────────────────
        # Coarsen the frequency axis (wider bins) by averaging groups of
        # `freq_bin_factor` adjacent frequency rows; reduces over-resolution.
        heat = relative_power
        heat_freq = freq_hz
        k = max(1, int(freq_bin_factor))
        if k > 1 and heat.shape[0] >= k:
            n_keep = heat.shape[0] - (heat.shape[0] % k)
            heat = heat[:n_keep].reshape(n_keep // k, k, heat.shape[1]).mean(axis=1)
            heat_freq = heat_freq[:n_keep].reshape(n_keep // k, k).mean(axis=1)

        is_depth_normalized = np.allclose(heat.sum(axis=1), 1.0, atol=1e-2)
        if is_depth_normalized:
            vmin_to_use = 0.0
            vmax_to_use = float(heat.max()) or 1.0
        else:
            vmin_to_use = power_vmin
            vmax_to_use = power_vmax

        im = axB.imshow(
            heat.T, aspect='auto', origin='lower',
            extent=[float(heat_freq[0]), float(heat_freq[-1]), pos_lo, pos_hi],
            cmap='viridis', vmin=vmin_to_use, vmax=vmax_to_use,
        )
        axB.axhline(0, color=line_color, lw=1.0, alpha=0.7)
        axB.set_title('Depth x frequency relative power', fontsize=10)
        axB.set_xlabel('Frequency (Hz)')
        axB.set_ylabel('Laminar depth from L4 (mm)')
        fig.colorbar(im, ax=axB, label='Relative power')

        # ── Panel C: Alpha-beta / Gamma crossover vs depth ────────────────────
        ab_profile = np.asarray(spec['alpha_beta'], dtype=float)
        gm_profile = np.asarray(spec['gamma'], dtype=float)
        if profile_smooth_sigma and profile_smooth_sigma > 0 and ab_profile.size >= 3:
            ab_profile = gauss1d(ab_profile, profile_smooth_sigma)
            gm_profile = gauss1d(gm_profile, profile_smooth_sigma)
        axC.plot(ab_profile, pos_from_l4, color='#1f4fe0', lw=2.5, label='Alpha-beta')
        axC.plot(gm_profile, pos_from_l4, color='#e01f1f', lw=2.5, label='Gamma')
        axC.axhline(0, color=line_color, lw=1.0, alpha=0.7)
        axC.set_title('Alpha-beta / gamma crossover', fontsize=10)
        axC.set_xlabel('Relative power')
        axC.legend(fontsize=8, loc='lower left')

        # ── Panel D: Firing rate by depth (E / I / total) ─────────────────────
        if have_firing and axD is not None:
            neurons_df = model['neurons']
            area_mask = (neurons_df['area'] == area).to_numpy()
            gidx = np.flatnonzero(area_mask)
            area_df = neurons_df.iloc[gidx]
            spk = np.asarray(trials['spikes'])           # (n_trials, n_steps, N)
            n_tr = spk.shape[0]
            n_total = len(neurons_df)
            if spk.shape[-1] == n_total:               # (trials, steps, N)
                n_steps = spk.shape[1]
                sum_axes = (0, 1)
            else:                                       # (trials, N, steps)
                n_steps = spk.shape[2]
                sum_axes = (0, 2)
            dur_s = float(getattr(cfg, 'duration_ms', n_steps * getattr(cfg, 'dt_ms', 1.0))) / 1000.0
            rate_pn = spk.sum(axis=sum_axes) / (n_tr * dur_s)
            depth_mm = area_df['pos_from_l4'].to_numpy() * 1.0e3
            ct = area_df['cell_type'].to_numpy()
            r_area = rate_pn[gidx]
            is_e = (ct == 'E')
            n_bins = 20
            edges = np.linspace(float(depth_mm.min()), float(depth_mm.max()), n_bins + 1)
            ctrs = 0.5 * (edges[:-1] + edges[1:])

            def _binned(sel_mask):
                out = np.full(n_bins, np.nan)
                for b in range(n_bins):
                    if b == n_bins - 1:
                        sel = sel_mask & (depth_mm >= edges[b]) & (depth_mm <= edges[b + 1])
                    else:
                        sel = sel_mask & (depth_mm >= edges[b]) & (depth_mm < edges[b + 1])
                    if np.any(sel):
                        out[b] = float(r_area[sel].mean())
                return out

            all_mask = np.ones_like(is_e, dtype=bool)
            axD.plot(_binned(is_e), ctrs, color='#d62728', lw=2.0, label='E')
            axD.plot(_binned(~is_e), ctrs, color='#1f77b4', lw=2.0, label='I')
            axD.plot(_binned(all_mask), ctrs, color='#999999', lw=1.8, ls='--', label='Total')
            axD.axhline(0, color=line_color, lw=1.0, alpha=0.7)
            axD.set_title('Firing rate by depth (E / I / total)', fontsize=10)
            axD.set_xlabel('Rate (Hz)')
            axD.legend(fontsize=8, loc='lower right')

        # Superficial (pos < 0) at top, deep (pos > 0) at bottom; shared B/C(/D).
        axB.set_ylim(pos_hi, pos_lo)

        if theme == "dark":
            _apply_dark_theme(fig, axes)

        if output_dir is not None:
            png_path = output_dir / f"spectrolaminar_{stage}_{area}.png"
            fig.savefig(png_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
            print(f"Saved: {png_path}")

        figs[area] = fig

    return figs
