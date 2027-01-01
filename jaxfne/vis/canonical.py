"""Canonical, backend-dispatching visualization entry points.

One function per logical plot category (network geometry, raster, population
rate, membrane potentials, LFP/CSD proxy, PSD, spectrogram, band power,
laminar depth profile, connectivity, objective history). Each accepts
``backend="plotly"`` (default) or ``backend="matplotlib"`` and dispatches to
the corresponding implementation already present in :mod:`jaxfne.vis.plotly`
or the legacy matplotlib submodules (:mod:`jaxfne.vis.network3d`,
:mod:`jaxfne.vis.rasters`, :mod:`jaxfne.vis.traces`, :mod:`jaxfne.vis.spectra`,
:mod:`jaxfne.vis.fields`).

These are additive: the pre-existing matplotlib-only names (``vis.lfp``,
``vis.csd``, ``vis.raster``, ...) are untouched and keep returning matplotlib
figures unconditionally. Use the names here when you want one call site that
can produce either backend's figure.

Canonical Q/Phi consumption contract (0.5.2 item 8): the field entry points
below (``plot_lfp``, ``plot_csd``, ``plot_psd``, ``plot_spectrogram``,
``plot_band_power``, ``plot_depth_profile``) draw only from declared
canonical holders: ``signals.field`` (Phi: ``lfp_proxy``/``csd_proxy`` plus
``contact_depths``) and ``signals.sources`` (Q, visualization-only route).
No entry point synthesizes field contacts, depths, or field data: the Plotly
renderers raise through :func:`jaxfne.vis.plotly._common.field_proxy` when
probes were not requested, and the matplotlib renderers raise through the
``jaxfne.vis.fields`` declared-holder helpers. The generic duck-typed
array fallbacks in ``jaxfne.vis.traces`` (plot a caller-supplied array
as-is) are a separate legacy display API, not field access.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

_BACKENDS = ("plotly", "matplotlib")


def _check_backend(backend: str) -> None:
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")


def _is_secondary_or_colorbar_ax(ax: Any) -> bool:
    """Return True for colorbar or twinx/twiny secondary axes."""
    if getattr(ax, "get_label", lambda: "")() == "<colorbar>":
        return True
    if getattr(ax, "_colorbar", None) is not None:
        return True
    if hasattr(ax, "yaxis") and getattr(ax.yaxis, "get_label_position", lambda: "left")() == "right":
        return True
    if hasattr(ax, "xaxis") and getattr(ax.xaxis, "get_label_position", lambda: "bottom")() == "top":
        return True
    return False


def _normalize_colors(colors: Optional[Sequence[str]]) -> Optional[list[str]]:
    if colors is None:
        return None
    if isinstance(colors, str):
        return [colors]
    if isinstance(colors, (bytes, bytearray)):
        raise ValueError(f"colors must be a sequence of color strings, got {colors!r}")
    return list(colors)


def _apply_layout(
    fig: Any,
    backend: str,
    *,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Any:
    """Apply universal, defaulted layout overrides on top of a backend figure.

    Every override defaults to "leave the underlying implementation's choice
    alone" (``None``/``True``) so this never changes a figure unless the
    caller explicitly asks for it. Anti-overlap layout itself is handled by
    :func:`relative_layout`; this only sets labels/legend/colors/size.
    """
    if fig is None:
        return fig
    color_list = _normalize_colors(colors)
    if backend == "plotly":
        layout_kwargs: dict = {"showlegend": legend}
        if title is not None:
            layout_kwargs["title"] = title
        if width is not None:
            layout_kwargs["width"] = width
        if height is not None:
            layout_kwargs["height"] = height
        fig.update_layout(**layout_kwargs)
        if xlabel is not None:
            fig.update_xaxes(title_text=xlabel)
        if ylabel is not None:
            fig.update_yaxes(title_text=ylabel)
        if color_list:
            try:
                fig.update_traces(
                    marker=dict(color=color_list[0]) if len(color_list) == 1 else None
                )
                for i, trace in enumerate(fig.data):
                    c = color_list[i % len(color_list)]
                    trace.update(marker_color=c, line_color=c)
            except Exception:
                pass
        return fig
    # matplotlib
    axes = list(getattr(fig, "axes", []) or [])
    if title is not None and axes:
        fig.suptitle(title)
    for ax in axes:
        if _is_secondary_or_colorbar_ax(ax):
            continue
        if xlabel is not None:
            ax.set_xlabel(xlabel)
        if ylabel is not None:
            ax.set_ylabel(ylabel)
        if color_list:
            for i, line in enumerate(ax.get_lines()):
                line.set_color(color_list[i % len(color_list)])
        if legend and ax.get_legend_handles_labels()[0]:
            ax.legend()
        elif not legend and ax.get_legend() is not None:
            ax.get_legend().remove()
    if width is not None or height is not None:
        w, h = fig.get_size_inches()
        fig.set_size_inches(
            width / 100.0 if width is not None else w,
            height / 100.0 if height is not None else h,
        )
    return fig


def plot_network_3d(
    model,
    signals=None,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Network/column geometry, optionally with recurrent edges.

    ``backend="matplotlib"`` requires ``signals.metadata['neuron_metadata']``
    (passes ``signals`` to :func:`jaxfne.vis.network3d.geometry3d`); the
    ``model`` argument is only used by the plotly backend. ``title``/``xlabel``/
    ``ylabel``/``legend``/``colors``/``width``/``height`` are optional cosmetic
    overrides applied uniformly across both backends; leave at default (``None``/
    ``True``) to keep the underlying implementation's own choices.
    """
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.network import plot_network_3d as _impl

        fig = _impl(model, signals, **kwargs)
    else:
        from .network3d import geometry3d

        fig = geometry3d(signals if signals is not None else model, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_raster(
    signals,
    model=None,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Spike raster (time vs neuron id). See :func:`plot_network_3d` for the
    shared meaning of the cosmetic override kwargs.

    NAME COLLISION NOTE: ``jaxfne.tutorial_utils.plot_raster`` is a DIFFERENT
    function with a different signature (raw ``spike_times_list``/
    ``spike_neuron_ids_list``/``t`` arrays, not ``Signals``/``Model``) -- it's
    a thin forwarding wrapper to ``vis.plot_population_raster``, not this
    function. This is the root-exported ``jtfne.plot_raster``.
    """
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.raster import plot_raster as _impl

        fig = _impl(signals, model, **kwargs)
    else:
        from .rasters import raster

        fig = raster(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_population_rate(
    signals,
    model=None,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Binned population firing rate, optionally split by group.

    Canonical numeric contract (P5): ungrouped (``model=None``) both backends
    draw population mean Hz from
    :func:`jaxfne.vis.core.binned_population_rate_hz` (``bin_ms=10.0``
    default); test numbers, not pixels. Grouped splitting
    (``group_by``) is a Plotly presentation option only.
    """
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.raster import plot_population_rates as _impl

        fig = _impl(signals, model, **kwargs)
    else:
        from .traces import rate

        fig = rate(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_membrane_potentials(
    signals,
    model=None,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Membrane potential (V_m, proxy) traces for a subset of neurons."""
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.raster import plot_membrane_potentials as _impl

        fig = _impl(signals, model, **kwargs)
    else:
        from .traces import vm

        fig = vm(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_lfp(
    signals,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """LFP proxy traces, stacked by depth."""
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.lfp import plot_lfp as _impl

        fig = _impl(signals, **kwargs)
    else:
        from .traces import lfp

        fig = lfp(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_csd(
    signals,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """CSD proxy heatmap (depth x time)."""
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.csd import plot_csd as _impl

        fig = _impl(signals, **kwargs)
    else:
        from .traces import csd

        fig = csd(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_psd(
    signals,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Power spectral density of a laminar proxy signal."""
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.spectra import plot_psd as _impl

        fig = _impl(signals, **kwargs)
    else:
        from .spectra import psd

        fig = psd(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_spectrogram(
    signals,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Time x frequency spectrogram of a laminar proxy signal."""
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.spectra import plot_spectrogram as _impl

        fig = _impl(signals, **kwargs)
    else:
        from .spectra import spectrogram

        fig = spectrogram(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_band_power(
    signals,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Absolute mean in-band power vs depth (P5 canonical contract).

    Both backends draw the same numbers: Welch PSD (``nperseg=256``) averaged
    over in-band freqs, absolute proxy units per contact. Not normalized
    across depths.
    """
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.spectra import plot_band_power as _impl

        fig = _impl(signals, **kwargs)
    else:
        from .fields import bandpower

        fig = bandpower(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_depth_profile(
    signals,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Single-band power vs laminar depth: BACKENDS DIFFER (declared, P8).

    STOP: no unifying authority exists. ``backend="plotly"`` draws the
    peak-normalized spectral readout
    (:func:`jaxfne.vis.plotly.spectra.plot_depth_profile`); ``"matplotlib"``
    draws the neuron-count histogram (:func:`jaxfne.vis.fields.laminar_profile`).
    Different physical quantities under one name; do not compare across
    backends until a semantic choice is authorized.

    0.5.2 item 8 decision: KEEP the declared divergence. Unifying under one
    name requires choosing which quantity "depth profile" denotes
    (Phi-derived relative in-band power vs neuron counts from declared
    geometry) and changing the other backend's drawn quantity; a
    semantic/API choice outside this lane, and a 0.5.x Delta-semantics
    violation without its own authority. Both routes stay individually
    honest: the Plotly renderer consumes declared Phi (raises without
    declared probes) and the matplotlib renderer consumes declared neuron
    metadata (labeled synthetic-geometry fallback per Rc P4). Resolution
    (choosing the canonical quantity, splitting/renaming the entry point)
    is deferred to future work with API authority.
    """
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.spectra import plot_depth_profile as _impl

        fig = _impl(signals, **kwargs)
    else:
        from .fields import laminar_profile

        fig = laminar_profile(signals, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_connectivity(
    model,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Recurrent connectivity (weight matrix) heatmap."""
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.connectivity import plot_connectivity as _impl

        fig = _impl(model, **kwargs)
    else:
        from .fields import connectivity_matrix

        fig = connectivity_matrix(model, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


def plot_objective_history(
    tune_result,
    *,
    backend: str = "plotly",
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    legend: bool = True,
    colors: Optional[Sequence[str]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    **kwargs,
) -> Any:
    """Optimizer/objective-value history trajectory."""
    _check_backend(backend)
    if backend == "plotly":
        from .plotly.metrics import plot_objective_history as _impl

        fig = _impl(tune_result, **kwargs)
    else:
        from .fields import objective_report

        fig = objective_report(tune_result, **kwargs)
    return _apply_layout(
        fig,
        backend,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=legend,
        colors=colors,
        width=width,
        height=height,
    )


__all__ = [
    "plot_network_3d",
    "plot_raster",
    "plot_population_rate",
    "plot_membrane_potentials",
    "plot_lfp",
    "plot_csd",
    "plot_psd",
    "plot_spectrogram",
    "plot_band_power",
    "plot_depth_profile",
    "plot_connectivity",
    "plot_objective_history",
]
