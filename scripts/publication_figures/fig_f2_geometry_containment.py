#!/usr/bin/env python3
"""Generate F2: geometry and containment of N_20 from one neuron to 20 areas (AT-10-N20).

Builds the AT-10-N20 Model (no simulation) and counts, per check, the
mismatches between expectations derived from the NeuronalTensor declaration
and the realized Model: identity, positions, signs, topology.

Usage:
  python scripts/publication_figures/fig_f2_geometry_containment.py \
      --receipt <atlas_run.json> --out <png> --receipt-out <json>
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
from collections import Counter
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Rectangle

from _pub_figure_common import load_json_strict, repo_root, repo_sha, sha256_file, utc_now_iso

AT_ID = "AT-10-N20"

# Realization conventions the expectations are built from (read from the
# library source, not from the realized Model):
# P-022: x/y fractions span the column width [-R, R] mm, R = column_radius_mm default.
COLUMN_RADIUS_MM = 0.25  # jaxfne/_construct_population.py: metadata.get("column_radius_mm", 0.25)
# P-066: z fractions span the column height in mm.
COLUMN_HEIGHT_MM = 1.60  # jaxfne/_construct_population.py: metadata.get("column_height_mm", 1.60)
# Area k with a default Pose3D sits at x = k * AREA_X_SPACING_MM.
AREA_X_SPACING_MM = 2.0  # jaxfne/_construct_population.py: AREA_X_SPACING_MM
POSITION_EPS_MM = 1e-5  # float32 positions; ulp at 38 mm is ~4e-6 mm
MECHANISM_SIGN = {"AMPA": 1, "GABA_A": -1}  # excitatory / inhibitory receptor

PANEL_B_AREA = "H01"
PANEL_B_EDGES_DRAWN = 120
PANEL_B_SEED = 0
SHORT = 8

SIGN_COLOR = {1: "#1565c0", -1: "#e53935"}
TYPE_STYLE = {
    "E": {"marker": "^", "color": "#424242", "label": "E"},
    "PV": {"marker": "o", "color": "#ff9800", "label": "PV"},
}
HIGHLIGHT = "#cfb87c"
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}
FIG_W_IN, FIG_H_IN = 7.0, 6.6
DPI = 300


# --------------------------------------------------------------------- checks


def _area_origin(k: int, pose: Any) -> tuple[float, float, float]:
    from jaxfne import neuronal_tensor as nt

    if pose == nt.Pose3D():
        return (k * AREA_X_SPACING_MM, 0.0, 0.0)
    if float(pose.rotation_deg) != 0.0 or pose.plane != "xy":
        raise ValueError(f"area {k}: rotated pose {pose} has no expectation rule here")
    return tuple(float(v) for v in pose.translation)


def _whole(n: int, fraction: float, where: str) -> int:
    count = n * fraction
    if abs(count - round(count)) > 1e-9:
        raise ValueError(f"{where}: {n} x {fraction} is not whole; rounding rule not declared")
    return int(round(count))


def _require_exact_count(connection: Any, where: str) -> None:
    """Refuse sampling rules whose edge count is not fixed by the declaration."""
    local = ("spatial_sigma", "spatial_radius", "max_in_degree", "in_degree", "footprint")
    if any(getattr(connection, name, None) is not None for name in local):
        raise ValueError(f"{where}: localized sampling has no exact edge count")
    if getattr(connection, "sampling", None) not in (None, "density"):
        raise ValueError(f"{where}: sampling {connection.sampling!r} has no exact edge count")


def expected_from_tensor(tensor: Any) -> dict[str, Any]:
    """Expectations from the NeuronalTensor declaration alone (no Model)."""
    counts: dict[tuple[str, str, str], int] = {}
    boxes: dict[tuple[str, str], np.ndarray] = {}
    sizes: dict[tuple[str, str], int] = {}
    sign_by_type: dict[str, int] = {}
    classes: dict[tuple[str, str, str, str], int] = {}

    def declare_sign(source_type: str, mechanism: str) -> None:
        sign = MECHANISM_SIGN[mechanism]
        if sign_by_type.setdefault(source_type, sign) != sign:
            raise ValueError(f"cell type {source_type} declared with both signs")

    def add_class(key: tuple[str, str, str, str], value: int) -> None:
        if key in classes:
            raise ValueError(f"connection class {key} declared twice")
        classes[key] = value

    for k, area in enumerate(tensor.areas):
        if len(area.layers) != 1:
            raise ValueError(f"{area.name}: expectation rule covers single-layer areas only")
        ox, oy, oz = _area_origin(k, area.pose)
        layer = area.layers[0]
        g = layer.geometry
        r = COLUMN_RADIUS_MM
        boxes[(area.name, layer.name)] = np.array([
            [ox - r + 2 * r * g.x_range[0], ox - r + 2 * r * g.x_range[1]],
            [oy - r + 2 * r * g.y_range[0], oy - r + 2 * r * g.y_range[1]],
            [oz + COLUMN_HEIGHT_MM * g.z_range[0], oz + COLUMN_HEIGHT_MM * g.z_range[1]],
        ])
        for neuron_type in layer.neuron_types:
            n = _whole(layer.n_neurons, neuron_type.fraction, f"{area.name}/{layer.name}")
            counts[(area.name, layer.name, neuron_type.name)] = n
            sizes[(area.name, neuron_type.name)] = n
        if sum(counts[(area.name, layer.name, t.name)] for t in layer.neuron_types) != layer.n_neurons:
            raise ValueError(f"{area.name}/{layer.name}: type counts do not sum to n_neurons")
        for c in area.inter_connections:
            _require_exact_count(c, f"{area.name} within-area")
            declare_sign(c.source_neuron_type, c.mechanism)
            n_pre, n_post = sizes[(area.name, c.source_neuron_type)], sizes[(area.name, c.target_neuron_type)]
            same = c.source_neuron_type == c.target_neuron_type and c.allow_self is not True
            add_class((area.name, c.source_neuron_type, area.name, c.target_neuron_type),
                      n_pre * n_post - (n_pre if same else 0))
    for c in tensor.area_connections:
        _require_exact_count(c, f"{c.source_area}->{c.target_area}")
        declare_sign(c.source_neuron_type, c.mechanism)
        pairs = sizes[(c.source_area, c.source_neuron_type)] * sizes[(c.target_area, c.target_neuron_type)]
        p = 1.0 if c.probability is None else float(c.probability)
        # Density rule: exactly round(p * n_pre * n_post) edges (jaxfne/connectivity.py).
        add_class((c.source_area, c.source_neuron_type, c.target_area, c.target_neuron_type),
                  min(int(round(p * pairs)), pairs))
    return {"areas": [a.name for a in tensor.areas], "counts": counts, "boxes": boxes,
            "sign_by_type": sign_by_type, "classes": classes}


def caption_claims_broken(expected: dict[str, Any]) -> list[str]:
    """Fixed caption text in panels C and D that the declaration no longer supports (empty: all hold)."""
    broken = []
    if expected["areas"] != [f"H{i:02d}" for i in range(1, 21)]:
        broken.append("C: areas H01 to H20 in hierarchy order")
    cross = {(s, t) for (sa, s, ta, t) in expected["classes"] if sa != ta}
    if cross != {("E", "E"), ("E", "PV")}:
        broken.append(f"C: cross-area edges are E to E and E to PV (declared {sorted(cross)})")
    if expected["counts"] != {(a, "L", t): n for a in expected["areas"] for t, n in (("E", 40), ("PV", 10))}:
        broken.append("D: 40 E + 10 PV per area, layer L")
    if expected["sign_by_type"] != {"E": 1, "PV": -1}:
        broken.append(f"D: E > 0, PV < 0 (declared {expected['sign_by_type']})")
    return broken


def realized_from_model(model: Any) -> dict[str, Any]:
    """Flattened arrays of the realized Model: rows, positions, edges, signed weights."""
    from jaxfne.emitters import resolve_edge_weight

    edges = model.params["edge_list"]
    weight = resolve_edge_weight(edges, edges.weight.dtype, presynaptic_sign=model.params["emitter"].sign)
    return {
        "rows": list(model.neuron_table()),
        "positions": np.asarray(model.params["positions"], dtype=float),
        "pre": np.asarray(edges.pre),
        "post": np.asarray(edges.post),
        "weight": np.asarray(weight, dtype=float),
        "column_height_mm": float(model.params["column_height_mm"]),
    }


def containment_checks(expected: dict[str, Any], realized: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Mismatch count per check; ``examined`` names how many items each check read."""
    rows = realized["rows"]
    area = np.asarray([row["area"] for row in rows])
    layer = np.asarray([row["layer"] for row in rows])
    cell_type = np.asarray([row["cell_type"] for row in rows])
    pre, post, weight = realized["pre"], realized["post"], realized["weight"]

    # identity: undeclared labels, plus max(excess, deficit) over declared (area, layer, type)
    got = Counter(zip(area.tolist(), layer.tolist(), cell_type.tolist()))
    undeclared = sum(n for key, n in got.items() if key not in expected["counts"])
    excess = sum(max(0, got.get(key, 0) - n) for key, n in expected["counts"].items())
    deficit = sum(max(0, n - got.get(key, 0)) for key, n in expected["counts"].items())
    identity = undeclared + max(excess, deficit)

    # positions: inside the declared (area, layer) box, all three axes
    outside = 0
    for i, key in enumerate(zip(area.tolist(), layer.tolist())):
        box = expected["boxes"].get(key)
        p = realized["positions"][i]
        if (
            box is None
            or not np.all(np.isfinite(p))
            or np.any(p < box[:, 0] - POSITION_EPS_MM)
            or np.any(p > box[:, 1] + POSITION_EPS_MM)
        ):
            outside += 1
    if realized["column_height_mm"] != COLUMN_HEIGHT_MM:
        outside += len(rows)

    # signs: sign(w) of each edge equals the declared sign of its presynaptic type
    want = np.asarray([expected["sign_by_type"].get(t, 0) for t in cell_type.tolist()])[pre]
    signs = int(np.count_nonzero(np.sign(weight) != want))

    # topology: |realized - declared| edge count per class, plus edges in undeclared classes
    realized_classes = Counter(zip(area[pre].tolist(), cell_type[pre].tolist(),
                                   area[post].tolist(), cell_type[post].tolist()))
    topology = sum(n for key, n in realized_classes.items() if key not in expected["classes"])
    topology += sum(abs(realized_classes.get(key, 0) - n) for key, n in expected["classes"].items())
    return {
        "identity": {"examined": len(rows), "unit": "neurons", "mismatches": int(identity)},
        "positions": {"examined": len(rows), "unit": "neurons", "mismatches": int(outside)},
        "signs": {"examined": int(len(pre)), "unit": "edges", "mismatches": signs},
        "topology": {"examined": len(set(expected["classes"]) | set(realized_classes)),
                     "unit": "classes", "mismatches": int(topology)},
    }


# ------------------------------------------------------------------- receipts


def _refuse(message: str) -> None:
    raise SystemExit(f"refused: {message}")


def validate_receipt(path: Path) -> dict[str, Any]:
    """Load the atlas receipt; refuse unless it is AT-10-N20 at the live spec_digest."""
    from artifacts.atlas.at_manifest import manifest

    receipt = load_json_strict(path)
    if receipt.get("at_id") != AT_ID:
        _refuse(f"receipt at_id {receipt.get('at_id')!r} is not {AT_ID}")
    live = manifest(AT_ID)["spec_digest"]
    if receipt.get("spec_digest") != live:
        _refuse(f"receipt spec_digest {receipt.get('spec_digest')!r} != live {live}")
    return receipt


# --------------------------------------------------------------------- panels


TITLE_Y = 1.02  # panel titles sit just above the axes, in axes fraction


def _panel_title(ax: Any, title: str) -> None:
    ax.text(0.0, TITLE_Y, title, transform=ax.transAxes, fontsize=7, va="bottom", ha="left")


def _place_letters(fig: Any, letters: dict[str, Any]) -> None:
    """Letter at each panel's outer left edge (tick labels included), on the title baseline."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for letter, ax in letters.items():
        box = ax.get_position()
        x0 = to_fig.transform(ax.get_tightbbox(renderer).p0)[0] if ax.axison else box.x0
        fig.text(x0 - 0.035, box.y0 + TITLE_Y * box.height, letter, fontsize=9,
                 fontweight="bold", va="bottom", ha="left")


def draw_panel_a(ax: Any, expected: dict, realized: dict, neuron_id: int) -> None:
    rows = realized["rows"]
    row = rows[neuron_id]
    area = np.asarray([r["area"] for r in rows])
    local = int(np.count_nonzero(area[:neuron_id] == row["area"]))
    out = realized["pre"] == neuron_id
    targets = area[realized["post"][out]]
    n_within = int(np.count_nonzero(targets == row["area"]))
    n_cross = int(np.count_nonzero(targets != row["area"]))
    w = realized["weight"][out]
    box = expected["boxes"][(row["area"], row["layer"])]
    x, y, z = realized["positions"][neuron_id]
    lines = [
        ("neuron", f"{neuron_id} (index {local} in {row['area']})"),
        ("area / layer", f"{row['area']} / {row['layer']}"),
        ("cell type", row["cell_type"]),
        ("position (mm)", f"x {x:.3f}, y {y:.3f}, z {z:.3f}"),
        ("declared box (mm)", f"x [{box[0, 0]:.2f}, {box[0, 1]:.2f}]"),
        ("", f"y [{box[1, 0]:.2f}, {box[1, 1]:.2f}], z [{box[2, 0]:.2f}, {box[2, 1]:.2f}]"),
        ("outgoing edges", f"{n_within} within {row['area']}, {n_cross} to other areas"),
        ("outgoing sign", f"{int(np.count_nonzero(w > 0))} positive, {int(np.count_nonzero(w < 0))} negative"),
    ]
    ax.set_axis_off()
    _panel_title(ax, "One neuron")
    for i, (key, value) in enumerate(lines):
        yy = 0.92 - i * 0.12
        ax.text(0.02, yy, key, transform=ax.transAxes, fontsize=6.5, color="#555555", va="top")
        ax.text(0.30, yy, value, transform=ax.transAxes, fontsize=6.5, va="top")


def draw_panel_b(ax: Any, expected: dict, realized: dict, neuron_id: int) -> dict[str, Any]:
    rows = realized["rows"]
    area = np.asarray([r["area"] for r in rows])
    cell_type = np.asarray([r["cell_type"] for r in rows])
    pos = realized["positions"]
    pre, post, weight = realized["pre"], realized["post"], realized["weight"]
    within = np.nonzero((area[pre] == PANEL_B_AREA) & (area[post] == PANEL_B_AREA))[0]
    rng = np.random.default_rng(PANEL_B_SEED)
    drawn = np.sort(rng.choice(within, size=min(PANEL_B_EDGES_DRAWN, len(within)), replace=False))
    for e in drawn:
        a, b = pre[e], post[e]
        ax.plot([pos[a, 0], pos[b, 0]], [pos[a, 2], pos[b, 2]], lw=0.4, alpha=0.55,
                color=SIGN_COLOR[int(np.sign(weight[e]))], zorder=1)
    box = expected["boxes"][(PANEL_B_AREA, "L")]
    ax.add_patch(Rectangle((box[0, 0], box[2, 0]), box[0, 1] - box[0, 0], box[2, 1] - box[2, 0],
                           fill=False, ls=(0, (3, 2)), lw=0.6, ec="#888888", zorder=0))
    for t, style in TYPE_STYLE.items():
        m = (area == PANEL_B_AREA) & (cell_type == t)
        ax.scatter(pos[m, 0], pos[m, 2], s=9, marker=style["marker"], c=style["color"],
                   lw=0, zorder=3, label=f"{style['label']} ({int(m.sum())})")
    ax.scatter(pos[neuron_id, 0], pos[neuron_id, 2], s=40, facecolors="none", edgecolors=HIGHLIGHT,
               lw=1.2, zorder=4)
    ax.plot([], [], color=SIGN_COLOR[1], lw=1.0, label="w > 0")
    ax.plot([], [], color=SIGN_COLOR[-1], lw=1.0, label="w < 0")
    ax.set_aspect("equal")
    ax.set_xlim(box[0, 0] - 0.05, box[0, 1] + 0.05)
    ax.set_ylim(box[2, 1] + 0.05, box[2, 0] - 0.05)  # depth increases downward
    ax.set_xticks([-0.25, 0.0, 0.25])
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("depth z (mm)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, handlelength=1.2,
              borderaxespad=0.0)
    _panel_title(ax, f"One area ({PANEL_B_AREA}), x-z")
    ax.text(1.04, 0.0, f"{len(drawn)} of {len(within)}\nwithin-area\nedges drawn\n(uniform sample,\nseed {PANEL_B_SEED})",
            transform=ax.transAxes, fontsize=6, va="bottom", ha="left", color="#555555")
    return {"area": PANEL_B_AREA, "projection": "x-z", "edges_total": int(len(within)),
            "edges_drawn": int(len(drawn)), "sampling": "uniform without replacement",
            "rng": "numpy.random.default_rng", "seed": PANEL_B_SEED}


def draw_panel_c(ax: Any, expected: dict, realized: dict) -> dict[str, Any]:
    rows = realized["rows"]
    area = np.asarray([r["area"] for r in rows])
    pos = realized["positions"]
    names = expected["areas"]
    centre = {a: float(pos[area == a, 0].mean()) for a in names}
    pre, post = realized["pre"], realized["post"]
    pairs = Counter((a, b) for a, b in zip(area[pre].tolist(), area[post].tolist()) if a != b)
    top = max(pairs.values())
    for (a, b), n in sorted(pairs.items(), key=lambda item: item[1]):
        xa, xb = centre[a], centre[b]
        forward = names.index(b) > names.index(a)
        width = abs(xb - xa)
        ax.add_patch(Arc(((xa + xb) / 2, 0.0), width, width * 0.5,
                         theta1=0 if forward else 180, theta2=180 if forward else 360,
                         lw=0.15 + 1.6 * n / top, color="#1565c0" if forward else "#00acc1",
                         alpha=0.8, zorder=1))
    xs = [centre[a] for a in names]
    for i, a in enumerate(names):
        ax.text(xs[i], 0.0, a, rotation=90, fontsize=6, ha="center", va="center",
                color="#222222", zorder=4,
                bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"})
    reach = float(np.max([abs(centre[b] - centre[a]) for a, b in pairs])) * 0.25
    ax.set_ylim(-reach - 1.0, reach + 1.0)
    ax.set_xlim(xs[0] - 1.2, xs[-1] + 1.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("area centroid x (mm); areas in hierarchy order H01 (h = 0) to H20 (h = 1)")
    ax.text(0.995, 0.98, "feedforward (to higher h)", transform=ax.transAxes, ha="right", va="top",
            fontsize=6, color="#1565c0")
    ax.text(0.995, 0.02, "feedback (to lower h)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6, color="#00acc1")
    ax.text(0.005, 0.02, f"line width proportional to edge count (max {top})",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color="#555555")
    _panel_title(ax, f"20 areas: {len(pairs)} directed area pairs, E to E and E to PV edges summed")
    return {"area_pairs": len(pairs), "max_pair_edges": int(top), "drawn": "all"}


def draw_panel_d(ax: Any, checks: dict[str, dict[str, Any]]) -> None:
    rule = {
        "identity": "40 E + 10 PV per area, layer L",
        "positions": "inside declared per-area box",
        "signs": "E edges > 0 (AMPA), PV < 0 (GABA_A)",
        "topology": "edges per class: all pairs within an area, round(p·n·n′) between areas",
    }
    ax.set_axis_off()
    _panel_title(ax, "Flattening checks: tensor declaration vs realized Model")
    cols = ((0.0, "left"), (0.10, "left"), (0.72, "right"), (0.86, "right"))
    header = ("check", "expectation from the declaration", "examined", "mismatches")
    for (x, ha), text in zip(cols, header):
        ax.text(x, 0.90, text, transform=ax.transAxes, fontsize=6.5, fontweight="bold", ha=ha, va="top")
    ax.plot([0.0, 0.86], [0.76, 0.76], transform=ax.transAxes, lw=0.5, color="#888888")
    for i, name in enumerate(("identity", "positions", "signs", "topology")):
        y = 0.70 - i * 0.17
        c = checks[name]
        cells = (name, rule[name], f"{c['examined']} {c['unit']}", str(c["mismatches"]))
        for (x, ha), text in zip(cols, cells):
            ax.text(x, y, text, transform=ax.transAxes, fontsize=6.5, va="top", ha=ha)


# ----------------------------------------------------------------------- main


def build_figure(expected: dict, realized: dict, checks: dict, footer: str) -> tuple[Any, dict[str, Any]]:
    """The F2 figure at its print size (FIG_W_IN x FIG_H_IN) and the panel sampling record."""
    e_ids = [i for i, r in enumerate(realized["rows"]) if r["area"] == PANEL_B_AREA and r["cell_type"] == "E"]
    neuron_id = e_ids[0]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN))
        # Reading order follows containment: A neuron, B area (top row), C 20 areas, D checks.
        gs = fig.add_gridspec(3, 2, width_ratios=(1.55, 1.0), height_ratios=(1.45, 1.2, 0.62),
                              left=0.04, right=0.98, top=0.96, bottom=0.05, hspace=0.32, wspace=0.12)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])
        ax_d = fig.add_subplot(gs[2, :])
        draw_panel_a(ax_a, expected, realized, neuron_id)
        sampling_b = draw_panel_b(ax_b, expected, realized, neuron_id)
        sampling_c = draw_panel_c(ax_c, expected, realized)
        draw_panel_d(ax_d, checks)
        fig.text(0.04, 0.008, footer, fontsize=6, color="#555555", ha="left", va="bottom")
        _place_letters(fig, {"A": ax_a, "B": ax_b, "C": ax_c, "D": ax_d})
    sampling = {"panel_a": {"neuron_id": neuron_id, "choice": f"first E neuron of {PANEL_B_AREA}"},
                "panel_b": sampling_b, "panel_c": sampling_c}
    return fig, sampling


def render(expected: dict, realized: dict, checks: dict, footer: str, out: Path) -> dict[str, Any]:
    """Save the figure write-once (exclusive create) and return the panel sampling."""
    fig, sampling = build_figure(expected, realized, checks, footer)
    with out.open("xb") as handle:
        fig.savefig(handle, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    return sampling


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root()).as_posix()
    except ValueError:
        return str(path.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--receipt", type=Path, required=True, help="AT-10-N20 atlas_run.json")
    parser.add_argument("--out", type=Path, required=True, help="figure PNG (write-once)")
    parser.add_argument("--receipt-out", type=Path, required=True, help="generation receipt JSON (write-once)")
    args = parser.parse_args(argv)
    for path in (args.out, args.receipt_out):
        if path.exists():
            _refuse(f"{path} exists (write-once)")
    receipt = validate_receipt(args.receipt)

    from artifacts.atlas import at10_n20_055 as runner
    from artifacts.atlas import g20_genome as genome

    expected = expected_from_tensor(genome.develop_n20())
    broken = caption_claims_broken(expected)
    if broken:
        _refuse("caption text no longer matches the declaration: " + "; ".join(broken))
    realized = realized_from_model(runner.build_model())
    checks = containment_checks(expected, realized)
    receipt_sha = sha256_file(args.receipt)
    git_sha = receipt["environment"]["git_sha"]
    footer = (f"Source: {AT_ID} atlas receipt; run git {git_sha[:SHORT]}, "
              f"spec_digest {receipt['spec_digest'][:SHORT]}, receipt sha256 {receipt_sha[:SHORT]}. "
              "Positions in mm of the relative scaffold; no simulation.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sampling = render(expected, realized, checks, footer, args.out)
    record = {
        "figure": "F2 geometry and containment",
        "figure_path": _rel(args.out),
        "figure_sha256": sha256_file(args.out),
        "atlas_receipt": {"path": _rel(args.receipt), "sha256": receipt_sha},
        "at_id": AT_ID,
        "spec_digest": receipt["spec_digest"],
        "receipt_git_sha": git_sha,
        "generator_git_head": repo_sha(),
        "generator_sha256": sha256_file(Path(__file__)),  # HEAD alone misses uncommitted edits
        "mismatches": checks,
        "panel_sampling": sampling,
        "generated_utc": utc_now_iso(),
    }
    args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt_out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v["mismatches"] for k, v in checks.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
