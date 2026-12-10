"""Shared publication figure style, palette, and layout verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

BLUE = "#1565c0"
ORANGE = "#ff9800"
CYAN = "#00acc1"
RED = "#e53935"
GOLD = "#cfb87c"
GREEN = "#4caf50"
PURPLE = "#8e24aa"
DARK = "#212121"
GRAY = "#616161"
LGRAY = "#e0e0e0"
TINT_BLUE = "#e9f5fc"
TINT_ORANGE = "#fdf2e9"
TINT_PURPLE = "#f6eef9"
TINT_GOLD = "#fcf9e3"

SERIES_COLORS = [BLUE, ORANGE, CYAN, RED, GREEN, PURPLE]


def apply_rc() -> None:
    """Apply uniform publication rcParams."""
    mpl.use("Agg")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.4,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
        "axes.unicode_minus": True,
    })


def style_ax(ax: Any, *, grid: bool = False) -> None:
    """Remove top/right spines and apply clean axis styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, color=LGRAY, linewidth=0.4, alpha=0.7)
        ax.set_axisbelow(True)


def panel_label(ax: Any, letter: str, x: float = -0.13, y: float = 1.07) -> None:
    """Add bold uppercase panel label at consistent top-left offset."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        color=DARK,
        va="bottom",
        ha="left",
    )


def check_fig_text_overlaps(fig: Any) -> list[str]:
    """Return list of clipped or overlapping text bounding-box findings."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = Bbox.from_bounds(0, 0, fig.bbox.width, fig.bbox.height)
    items: list[tuple[str, Bbox]] = []

    for ax_idx, ax in enumerate(fig.axes):
        for role, txt in [
            ("title", ax.title),
            ("xlabel", ax.xaxis.label),
            ("ylabel", ax.yaxis.label),
        ]:
            s = txt.get_text().strip()
            if s and txt.get_visible():
                bb = txt.get_window_extent(renderer)
                if bb.width > 0 and bb.height > 0:
                    items.append((f"ax{ax_idx}.{role}:{s[:18]}", bb))
        for t_idx, txt in enumerate(ax.texts):
            s = txt.get_text().strip()
            if s and txt.get_visible():
                bb = txt.get_window_extent(renderer)
                if bb.width > 0 and bb.height > 0:
                    items.append((f"ax{ax_idx}.text{t_idx}:{s[:18]}", bb))
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            bb = leg.get_window_extent(renderer)
            if bb.width > 0 and bb.height > 0:
                items.append((f"ax{ax_idx}.legend", bb))

    findings: list[str] = []
    for name, bb in items:
        if (
            bb.x0 < fig_bbox.x0 - 2.0
            or bb.x1 > fig_bbox.x1 + 2.0
            or bb.y0 < fig_bbox.y0 - 2.0
            or bb.y1 > fig_bbox.y1 + 2.0
        ):
            findings.append(f"CLIP {name}")

    for i in range(len(items)):
        n1, b1 = items[i]
        for j in range(i + 1, len(items)):
            n2, b2 = items[j]
            if b1.overlaps(b2):
                # Compute intersection area ratio to avoid flagging 0.5px touch
                inter = Bbox.intersection(b1, b2)
                if inter is not None and inter.width > 2.0 and inter.height > 2.0:
                    findings.append(f"OVERLAP {n1} <-> {n2}")
    return findings


def save_fig(fig: Any, path: Path) -> tuple[int, list[str]]:
    """Verify overlaps, save compressed PDF (< 500 KB), and close figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    findings = check_fig_text_overlaps(fig)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    size_bytes = path.stat().st_size
    if size_bytes >= 500_000:
        raise RuntimeError(f"Figure {path.name} exceeded 500 KB cap: {size_bytes} bytes")
    return size_bytes, findings
