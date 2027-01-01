"""Canonical figure export: replaces save_figure/save_figures/save_png.

Single entry point for writing any jaxfne figure (matplotlib OR plotly) to
disk. Detects the figure type; no caller-side backend branching needed.
"""
from __future__ import annotations

from pathlib import Path


def _is_plotly_figure(fig) -> bool:
    return type(fig).__module__.startswith("plotly.")


# Kaleido's headless browser can fail to shut down under parallel load (P-011);
# only that teardown error is retried, once. Any other error propagates.
_KALEIDO_TEARDOWN = "Couldn't close or kill browser subprocess"


def _write_image(fig, out: str) -> None:
    try:
        fig.write_image(out)
    except RuntimeError as exc:
        if _KALEIDO_TEARDOWN not in str(exc):
            raise
        fig.write_image(out)


_ALLOWED_FORMATS = frozenset({"png", "svg", "pdf", "html"})


def _validate_format(fmt: str) -> str:
    if not isinstance(fmt, str) or fmt not in _ALLOWED_FORMATS:
        raise ValueError(f"unsupported export format: {fmt!r}")
    return fmt


def _validate_figure_name(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name == "."
        or "/" in name
        or "\\" in name
        or ".." in name
        or "\x00" in name
        or Path(name).is_absolute()
    ):
        raise ValueError(f"invalid figure name: {name!r}")
    return name


def export_figure(fig, path, *, formats: tuple = ("html",), dpi: int = 150) -> dict[str, str]:
    """Export one figure (matplotlib or plotly) to one or more formats.

    Matplotlib figures: ``formats`` should be image formats (``png``, ``svg``,
    ``pdf``); ``html`` is rejected. Plotly figures: ``html`` writes a
    standalone interactive page; ``png``/``svg``/``pdf`` rasterize via kaleido.

    Returns ``{format: path}``.
    """
    validated_formats = tuple(_validate_format(fmt) for fmt in formats)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = {}

    if _is_plotly_figure(fig):
        for fmt in validated_formats:
            out = path.with_suffix(f".{fmt}")
            if fmt == "html":
                fig.write_html(str(out), include_plotlyjs="cdn")
            elif fmt in ("png", "svg", "pdf"):
                _write_image(fig, str(out))
            else:
                raise ValueError(f"unsupported plotly export format: {fmt!r}")
            written[fmt] = str(out)
    else:
        for fmt in validated_formats:
            if fmt == "html":
                raise ValueError("matplotlib figures cannot export to html")
            out = path.with_suffix(f".{fmt}")
            fig.savefig(str(out), dpi=dpi, bbox_inches="tight")
            written[fmt] = str(out)

    return written


def export_figures(figures: dict, output_dir, *, formats: tuple = ("html", "png", "svg"), dpi: int = 150) -> dict:
    """Export a ``{name: figure}`` dict (mixed matplotlib/plotly OK).

    Writes to ``output_dir/<format>/<name>.<format>``; skips a format for a
    given figure if that figure's backend doesn't support it (e.g. ``html``
    for matplotlib).
    """
    validated_formats = tuple(_validate_format(fmt) for fmt in formats)
    for name in figures:
        _validate_figure_name(name)
    output_dir = Path(output_dir)
    resolved_root = output_dir.resolve()
    manifest = {}
    for name, fig in figures.items():
        is_plotly = _is_plotly_figure(fig)
        applicable = validated_formats if is_plotly else tuple(f for f in validated_formats if f != "html")
        manifest[name] = {}
        for fmt in applicable:
            fmt_dir = output_dir / fmt
            out = fmt_dir / f"{name}.{fmt}"
            resolved_out = out.resolve()
            if not resolved_out.is_relative_to(resolved_root / fmt):
                raise ValueError(f"invalid figure name: {name!r}")
            fmt_dir.mkdir(parents=True, exist_ok=True)
            if is_plotly:
                if fmt == "html":
                    fig.write_html(str(out), include_plotlyjs="cdn")
                else:
                    _write_image(fig, str(out))
            else:
                fig.savefig(str(out), dpi=dpi, bbox_inches="tight")
            manifest[name][fmt] = str(out)
    return manifest


def close_matplotlib_figure(fig) -> None:
    """Close a matplotlib figure (used by deprecated export shims)."""
    import matplotlib.pyplot as plt
    plt.close(fig)


class FigureBundle:
    """A named collection of figures (matplotlib and/or plotly) with ``.export(...)``."""

    def __init__(self, figures: dict):
        self.figures = figures

    def __getitem__(self, key):
        return self.figures[key]

    def __iter__(self):
        return iter(self.figures.items())

    def keys(self):
        return self.figures.keys()

    def export(self, output_dir, *, formats: tuple = ("html", "png", "svg"), dpi: int = 150) -> dict:
        return export_figures(self.figures, output_dir, formats=formats, dpi=dpi)
