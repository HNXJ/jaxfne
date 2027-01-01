#!/usr/bin/env python3
"""Render each dashboard chart to a static PNG from dashboard/data/replications.json.

The PNGs are the static copies of the page's Plotly charts and carry the same values. Each
chart is written twice, as dashboard/figures/<paper id>-<chart id>.png and
dashboard/figures/<paper id>-<chart id>.dark.png; the page shows the one matching the colour
scheme. dashboard/figures/manifest.json records the SHA-256 of the chart data each PNG pair
was drawn from, receipt digests excluded. This script does not import jaxfne, so the repo-root guard (P-025) is not needed.

  python scripts/build_dashboard_figures.py           render every chart (needs matplotlib)
  python scripts/build_dashboard_figures.py --check   exit 1 if a PNG is missing or drawn from other data

--check compares hashes only, so it runs without matplotlib and does not depend on its version.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts._eol import write_bytes  # noqa: E402
DATA = ROOT / "dashboard" / "data" / "replications.json"
FIGURES = ROOT / "dashboard" / "figures"
MANIFEST = FIGURES / "manifest.json"
PALETTE = ["#1565c0", "#ff9800", "#00acc1", "#e53935", "#4caf50", "#8e24aa"]
DASHES = ["-", "--", ":", "-."]
GOLD = "#cfb87c"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _reject_json_constant(token):
    raise ValueError(f"invalid JSON constant {token!r}")


def _reject_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _load_strict_json(path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _validate_id(value, label):
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _is_valid_png(path):
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            header = fh.read(len(_PNG_SIGNATURE))
        return header == _PNG_SIGNATURE and path.stat().st_size > len(_PNG_SIGNATURE)
    except OSError:
        return False


def drawn(node):
    """The chart without receipt digests ("sha256" keys): a digest is never drawn."""
    if isinstance(node, dict):
        return {k: drawn(v) for k, v in node.items() if k != "sha256"}
    if isinstance(node, list):
        return [drawn(v) for v in node]
    return node


def chart_hash(chart):
    encoded = json.dumps(drawn(chart), sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def charts(doc):
    if not isinstance(doc, dict):
        raise ValueError("dashboard data root must be a JSON object")
    papers = doc.get("papers")
    if not isinstance(papers, list):
        raise ValueError("dashboard data must contain a 'papers' list")
    seen_stems = set()
    for paper in papers:
        if not isinstance(paper, dict):
            raise ValueError(f"paper entry must be a JSON object, got {type(paper).__name__}")
        paper_id = _validate_id(paper.get("id"), "paper id")
        chart_list = paper.get("charts", [])
        if not isinstance(chart_list, list):
            raise ValueError(f"charts for paper {paper_id!r} must be a list")
        for chart in chart_list:
            if not isinstance(chart, dict):
                raise ValueError(f"chart entry in paper {paper_id!r} must be a JSON object")
            chart_id = _validate_id(chart.get("id"), "chart id")
            stem = f"{paper_id}-{chart_id}"
            if stem in seen_stems:
                raise ValueError(f"duplicate chart output stem: {stem!r}")
            seen_stems.add(stem)
            yield f"{stem}.png", chart, False
            yield f"{stem}.dark.png", chart, True


def axis_title(axis):
    axis = axis or {}
    label, unit = axis.get("label", ""), axis.get("unit", "")
    return f"{label} ({unit})" if unit else label


def draw(chart, path, dark=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Styles are global in pyplot: reset each draw so a dark figure never restyles the next light one.
    plt.style.use("dark_background" if dark else "default")

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    traces = chart.get("traces", [])
    groups = []
    for t in traces:
        g = t.get("group", t.get("name"))
        if g not in groups:
            groups.append(g)
    kind = chart.get("kind")
    if kind == "bars":
        cats = chart.get("categories", [])
        width = 0.8 / max(len(traces), 1)
        for i, t in enumerate(traces):
            xs = [j + (i - (len(traces) - 1) / 2) * width for j in range(len(cats))]
            ys = [float("nan") if y is None else y for y in t.get("y", [])]
            ax.bar(xs, ys, width, label=t["name"], color=PALETTE[groups.index(t.get("group", t["name"])) % len(PALETTE)])
        ax.set_xticks(range(len(cats)), cats, rotation=20, ha="right")
    elif kind == "lines":
        seen = {}
        for t in traces:
            g = t.get("group", t["name"])
            n = seen[g] = seen.get(g, -1) + 1
            ys = [float("nan") if y is None else y for y in t.get("y", [])]
            ax.plot(t.get("x", []), ys, marker="o", ms=4, label=t["name"],
                    linestyle="none" if t.get("markers_only") else DASHES[n % len(DASHES)],
                    color=PALETTE[groups.index(g) % len(PALETTE)])
    else:
        raise ValueError(f"unsupported chart kind: {kind!r}")
    if (chart.get("y") or {}).get("log"):
        ax.set_yscale("log")
    for ref in chart.get("refs", []):
        ref_kind = ref.get("kind")
        if ref_kind == "hline":
            ax.axhline(ref["y"], color=GOLD, linestyle="--", linewidth=2, label=ref.get("label"))
        elif ref_kind == "band":
            ax.axhspan(ref["y0"], ref["y1"], color=GOLD, alpha=0.3, label=ref.get("label"))
        else:
            raise ValueError(f"unsupported ref kind: {ref_kind!r}")
    ax.set_title(chart.get("title", ""))
    ax.set_xlabel(axis_title(chart.get("x")))
    ax.set_ylabel(axis_title(chart.get("y")))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor(), metadata={"Software": None})
    plt.close(fig)


def check(doc):
    try:
        recorded = _load_strict_json(MANIFEST)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"stale: cannot read {MANIFEST} ({exc}); run scripts/build_dashboard_figures.py", file=sys.stderr)
        return 1
    if not isinstance(recorded, dict):
        print(f"stale: {MANIFEST} root must be a JSON object; run scripts/build_dashboard_figures.py", file=sys.stderr)
        return 1
    try:
        want = {name: chart_hash(chart) for name, chart, _ in charts(doc)}
    except ValueError as exc:
        print(f"stale: invalid chart data ({exc}); fix {DATA}", file=sys.stderr)
        return 1
    if not want:
        print(f"stale: no charts found in {DATA}; check dashboard data", file=sys.stderr)
        return 1
    if not FIGURES.is_dir() or FIGURES.is_symlink():
        print(f"stale: figures directory {FIGURES} missing or invalid; run scripts/build_dashboard_figures.py", file=sys.stderr)
        return 1
    extra = {
        p.name
        for p in FIGURES.iterdir()
        if p.name.endswith(".png") and (p.name not in want or p.is_symlink() or not p.is_file())
    }
    bad = sorted(
        {
            n
            for n in set(want) | set(recorded)
            if (
                n not in want
                or n not in recorded
                or not isinstance(recorded[n], str)
                or want[n] != recorded[n]
                or not _is_valid_png(FIGURES / n)
            )
        }
        | extra
    )
    if bad:
        print(f"stale: {', '.join(bad)}; run scripts/build_dashboard_figures.py", file=sys.stderr)
        return 1
    print(f"fresh: {len(want)} figures match the chart data")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the dashboard charts to static PNGs.")
    parser.add_argument("--check", action="store_true", help="exit 1 if a PNG is missing or stale")
    args = parser.parse_args(argv)
    try:
        doc = _load_strict_json(DATA)
        if not isinstance(doc, dict) or not isinstance(doc.get("papers"), list):
            raise ValueError("dashboard data must be a JSON object with a 'papers' list")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"stale: cannot read {DATA} ({exc})", file=sys.stderr)
        return 1
    if args.check:
        return check(doc)
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, chart, dark in charts(doc):
        draw(chart, FIGURES / name, dark=dark)
        manifest[name] = chart_hash(chart)
    for old in FIGURES.glob("*.png"):
        if old.name not in manifest and (old.is_file() or old.is_symlink()):
            old.unlink()
    write_bytes(
        MANIFEST,
        (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
    )
    print(f"wrote {len(manifest)} figures to {FIGURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
