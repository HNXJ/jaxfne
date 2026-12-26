"""Figures of the teaching deck, drawn from the recorded data of the learning_scale study."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, CYAN, RED, GRAY, INK = "#1565c0", "#ff9800", "#00acc1", "#e53935", "#8a8a8a", "#222222"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "DejaVu Sans"], "font.size": 8.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.5, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "pdf.fonttype": 42, "axes.unicode_minus": True})
load = lambda n: json.loads(gzip.open(DATA / f"{n}.json.gz").read())
FOLLOW = load("follow_ups")
facts = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def limit(ax, y, text, x=0.99, below=False):
    ax.axhline(y, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, -3 if below else 3), textcoords="offset points",
                ha="right", va="top" if below else "bottom", fontsize=8)


def recall(p):
    """B after an A cue and D after a C cue, each minus the answer without a cue."""
    a, c, s = (np.array(p[k]) for k in ("A", "C", "sham"))
    return a[:, 1].mean() - s[:, 1].mean(), c[:, 3].mean() - s[:, 3].mean()


def tree():
    """Six doublings are too many to draw: three are shown."""
    fig, ax = plt.subplots(figsize=(3.05, 2.2))
    fig.subplots_adjust(0, 0, 1, 1)
    xs = np.arange(8.0)
    for x in xs:
        ax.add_patch(FancyBboxPatch((x - 0.32, 0), 0.64, 0.55, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#e9f5fc", ec=BLUE, lw=1))
        ax.add_patch(Circle((x - 0.12, 0.28), 0.13, fc=BLUE, ec="none"))
        ax.add_patch(Circle((x + 0.17, 0.28), 0.08, fc=RED, ec="none"))
    level, y = xs, 0.62
    for k in range(3):
        mid = level.reshape(-1, 2).mean(1)
        for a, b in level.reshape(-1, 2):
            ax.plot([a, a, b, b], [y, y + 0.5, y + 0.5, y], color=ORANGE, lw=1.6, solid_joinstyle="round")
        ax.text(7.75, y + 0.5, f"level {k + 1}", fontsize=8, va="center")
        level, y = mid, y + 0.5 + 0.12
    ax.text(3.5, -0.32, "each block: 72 excitatory + 9 inhibitory cells", ha="center", va="center", fontsize=8)
    ax.text(3.5, -0.68, "blue: excitatory, red: inhibitory", ha="center", va="center", fontsize=8)
    ax.set(xlim=(-0.6, 9.4), ylim=(-0.9, 2.75))
    ax.axis("off")
    save(fig, "tree")


def task():
    fig, axes = plt.subplots(1, 3, figsize=(5.7, 1.55))
    fig.subplots_adjust(0, 0, 1, 1, wspace=0.04)
    pos = {"A": (0.55, 1.2), "B": (1.75, 1.2), "C": (0.55, 0.3), "D": (1.75, 0.3)}
    phases = [("1. Train", {"A": BLUE, "B": BLUE, "C": GRAY, "D": GRAY}, "A with B; C and D each alone"),
              ("2. Wait", {}, "no cues, learning stays on"),
              ("3. Test", {"A": BLUE, "B": "?", "C": GRAY, "D": "0"}, "cue A alone, then C alone")]
    for ax, (title, lit, note) in zip(axes, phases):
        for k, (x, y) in pos.items():
            c = lit.get(k)
            solid = c in (BLUE, GRAY)
            ax.add_patch(Circle((x, y), 0.3, fc=c if solid else "white", ec=BLUE if k in "AB" else GRAY, lw=1.5, ls="-" if solid or not c else (0, (2, 1.5))))
            ax.text(x, y, k, ha="center", va="center", fontsize=10, color="white" if solid else INK, fontweight="bold")
        if title[0] != "1":
            ax.plot([0.87, 1.43], [1.2, 1.2], color=ORANGE, lw=3)
        if title[0] == "3":
            ax.text(2.15, 1.2, "should\nanswer", fontsize=8, va="center")
            ax.text(2.15, 0.3, "should\nnot", fontsize=8, va="center")
        ax.text(0.1, 1.85, title, fontsize=9.5, fontweight="bold", va="center")
        ax.text(0.1, -0.25, note, fontsize=8, va="center")
        ax.set(xlim=(0, 3.1), ylim=(-0.45, 2.05))
        ax.axis("off")
    save(fig, "task")


def problem():
    net = next(r for r in load("stage1_networks")["rows"] if r["genome"] == "G274" and r["depth"] == 4 and r["seed"] == 1)["free"]
    big = next(r for r in load("stage1_copies")["rows"] if r["seed"] == 1)["copies"]["untouched"]
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 1.75), sharey=True)
    fig.subplots_adjust(0.085, 0.235, 0.985, 0.87, wspace=0.08)
    for ax, f, name in ((axes[0], net, "1,296 cells"), (axes[1], big, "331,776 cells")):
        e = np.array(f["E_5ms"])[:, 0].reshape(-1, 10).mean(1)
        ax.plot((np.arange(len(e)) + 0.5) * 0.05, e, color=BLUE)
        ax.set_title(f"{name}: sd {f['sd_hz']:.1f} Hz", fontsize=8.5, loc="left", pad=3)
        ax.set(xlabel="time without cues (s)", xlim=(0, 3), ylim=(0, 15.5), xticks=[0, 1, 2, 3])
        facts[f"problem {name}"] = (f["sd_hz"], f["peak_hz"], e.min(), e.max())
    axes[0].set_ylabel("rate of group A (Hz)")
    save(fig, "problem")


def levels():
    rows = load("stage1_copies")["rows"]
    keep = {"untouched": 11, "m9": 9, "m7": 7, "m5": 5, "m3": 3}
    fig, ax = plt.subplots(figsize=(3.2, 2.25))
    fig.subplots_adjust(0.15, 0.19, 0.99, 0.97)
    for r in rows:
        ax.plot(list(keep.values()), [r["copies"][k]["sd_hz"] for k in keep], "o-", color=BLUE, ms=5, mec="white", mew=0.7)
    ax.set(xlabel="learned levels kept inside a group", ylabel="sd of the group rate (Hz)", xticks=[3, 5, 7, 9, 11], ylim=(0, 5.5), xlim=(2.5, 11.6))
    ax.text(10.6, 4.95, "as trained", ha="right", va="center", fontsize=8)
    save(fig, "levels")


def link_means(b):
    return sum(b[i]["all_mean"] for i in range(11)) / 11, b[11]["AB_mean"], b[11]["CD_mean"]


NAMES = (("inside a group", BLUE), ("A–B, paired", ORANGE), ("C–D, never paired", CYAN))


def drift():
    rows = FOLLOW["section_20"]["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.7, 2.0))
    fig.subplots_adjust(0.075, 0.205, 0.995, 0.95, wspace=0.2)
    for r in rows:
        y = np.array([link_means(r["bytes"]["E"])] + [link_means(x["bytes"]) for x in r["drift"]])
        for k, (_, c) in enumerate(NAMES):
            a.plot([0, 2, 4, 6, 8], y[:, k], "o-", color=c, ms=3.5, lw=1.2)
    for (n, c), yy in zip(NAMES, (6.95, 5.2, 2.05)):
        pass
    a.text(0.25, 5.75, "inside a group", fontsize=8); a.plot([-0.1, 0.15], [5.87] * 2, color=BLUE, clip_on=False)
    a.text(4.6, 4.45, "A–B, paired", fontsize=8); a.plot([4.2, 4.5], [4.57] * 2, color=ORANGE)
    a.text(3.2, 1.15, "C–D, never paired", fontsize=8); a.plot([2.8, 3.1], [1.27] * 2, color=CYAN)
    a.set(xlabel="time after training, no cues (s)", ylabel="mean weight (byte)", ylim=(0, 7), xlim=(-0.2, 8.2))
    e = np.array(rows[0]["E_rate_during_drift_hz"])[:, 0]
    b.plot((np.arange(len(e)) + 0.5) * 0.05, e, color=BLUE, lw=1.1)
    b.set(xlabel="time after training, no cues (s)", ylabel="rate of group A (Hz)", xlim=(0, 8), ylim=(0, None))
    facts["drift"] = [link_means(r["bytes"]["E"]) + link_means(r["bytes"]["L"]) for r in rows]
    save(fig, "drift")


def rule():
    """The expected step against the weight. The new rule is exact; the old one is a constant whose size is schematic."""
    fig, ax = plt.subplots(figsize=(2.75, 2.25))
    fig.subplots_adjust(0.2, 0.19, 0.98, 0.97)
    w = np.linspace(0, 6, 50)
    ax.axhline(0, color=INK, lw=0.7)
    ax.plot(w, 0 * w + 0.12, color=GRAY)
    ax.text(5.95, 0.135, "old rule (schematic)", ha="right", va="bottom", fontsize=8)
    for star, c, name, xy in ((3.3, ORANGE, "new, paired", (3.5, 0.03)), (0.05, CYAN, "new, unpaired", (0.15, -0.30))):
        ax.plot(w[w <= 5], 0.1 * (star - w[w <= 5]), color=c)
        ax.plot([star], [0], "o", color=c, ms=6, mec="white", mew=0.8, zorder=5, clip_on=False)
        ax.text(*xy, name, fontsize=8)
    ax.set(xlabel="weight W (byte)", ylabel="mean step per event (byte)", xlim=(0, 6), ylim=(-0.55, 0.4), xticks=range(0, 7))
    save(fig, "rule")


def rules_small():
    runs = FOLLOW["section_21"]["runs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.7, 2.0))
    fig.subplots_adjust(0.075, 0.205, 0.995, 0.95, wspace=0.22)
    for arm, c in (("additive", GRAY), ("paired", ORANGE)):
        for r in (r for r in runs if r["arm"] == arm):
            t = [x["s"] for x in r["after"]]
            a.plot(t, [x["in_group"] for x in r["after"]], "o-", color=c, ms=3.5, lw=1.1)
            b.plot(t, [x["sd"] for x in r["after"]], "o-", color=c, ms=3.5, lw=1.1)
        facts[f"small {arm}"] = [(min(x["after"][i][k] for x in runs if x["arm"] == arm), max(x["after"][i][k] for x in runs if x["arm"] == arm)) for i in (0, -1) for k in ("in_group", "sd")]
    a.set(xlabel="time after training, no cues (s)", ylabel="mean weight in a group (byte)", ylim=(0, 16.5), xlim=(0, 33), xticks=[1, 8, 16, 32])
    b.set(xlabel="time after training, no cues (s)", ylabel="sd of the group rate (Hz)", yscale="log", xlim=(0, 33), ylim=(0.25, 50), xticks=[1, 8, 16, 32], yticks=[1, 10], yticklabels=["1", "10"])
    a.text(16, 11.9, "old rule", fontsize=8); a.text(16, 4.2, "new rule", fontsize=8)
    b.text(16, 11, "old rule", fontsize=8); b.text(16, 0.33, "new rule", fontsize=8, va="center")
    limit(b, 1, "limit 1 Hz")
    save(fig, "rules_small")


def small():
    runs = FOLLOW["section_22"]["runs"]
    fig, ax = plt.subplots(figsize=(3.2, 2.25))
    fig.subplots_adjust(0.13, 0.12, 0.99, 0.97)
    rng = np.random.default_rng(0)
    for i, (arm, c) in enumerate((("paired", ORANGE), ("unpaired", CYAN), ("untrained", GRAY))):
        y = [np.mean([x["B"] for x in r["after"]]) for r in runs if r["arm"] == arm]
        ax.plot(i + rng.uniform(-0.14, 0.14, len(y)), y, "o", color=c, ms=5.5, mec="white", mew=0.7)
        facts[f"small B {arm}"] = (len(y), np.mean(y), min(y), max(y))
    limit(ax, 2, "limit for paired, 2 Hz")
    ax.set(xticks=[0, 1, 2], xticklabels=["A, B paired", "A, B apart", "untrained"], ylabel="answer of B to cue A (Hz)", xlim=(-0.5, 2.5), ylim=(-0.7, 4.2))
    save(fig, "small")


def large():
    runs = FOLLOW["section_23"]["runs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.7, 2.0), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(0.065, 0.205, 0.995, 0.95, wspace=0.2)
    for i, r in enumerate(runs):
        B, D = np.mean([recall(x["probe"]) for x in r["after"]], axis=0)
        assert np.allclose((B, D), FOLLOW["section_23"]["B_D"][f"{r['arm']} {r['seed']}"], atol=0.005), (B, D)
        x = i + (0.4 if r["arm"] == "unpaired" else 0)
        a.plot(x - 0.1, B, "o", color=ORANGE, ms=7, mec="white", mew=0.8)
        a.plot(x + 0.1, D, "D", color=CYAN, ms=5.5, mec="white", mew=0.8)
        by = [x_["bytes"] for x_ in r["after"]]
        if r["arm"] == "paired":
            for k, c in zip(("in_group", "A_B", "C_D"), (BLUE, ORANGE, CYAN)):
                b.plot([1, 8, 32], [q[k] for q in by], "o-", color=c, ms=4, lw=1.2)
    limit(a, 2, "limit for B when paired, 2 Hz", x=0.99)
    a.text(0.08, 2.78, "B", fontsize=8.5, va="center"); a.text(0.25, 0.1, "D", fontsize=8.5, va="center")
    a.set(xticks=[0, 1, 2, 3.4, 4.4], xticklabels=["1", "2", "3", "1", "2"], ylabel="answer (Hz)", ylim=(-0.3, 3.4), xlim=(-0.5, 4.9))
    a.text(1, -0.2, "A, B paired", transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=8.5)
    a.text(3.9, -0.2, "A, B apart", transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=8.5)
    b.text(16, 3.5, "inside a group and A–B", fontsize=8, ha="center"); b.text(16, 0.25, "C–D, never paired", fontsize=8, ha="center")
    b.set(xlabel="time after training, no cues (s)", ylabel="mean weight (byte)", ylim=(-0.1, 4), xlim=(0, 33), xticks=[1, 8, 32])
    save(fig, "large")


def price():
    runs = [r for r in FOLLOW["section_23"]["runs"] if r["arm"] == "paired"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 2.25))
    fig.subplots_adjust(0.12, 0.13, 0.985, 0.88, wspace=0.42)
    for r in runs:
        p, q = r["after"][-1], r["live"]
        for k, c in (("A_B", ORANGE), ("C_D", CYAN)):
            a.plot([0, 1], [p["bytes"][k], q["bytes"][k]], "o-", color=c, ms=4.5, lw=1.2)
        for i, c in ((0, ORANGE), (1, CYAN)):
            b.plot([0, 1], [recall(p["probe"])[i], recall(q["probe"])[i]], "o-", color=c, ms=4.5, lw=1.2)
        facts[f"price {r['seed']}"] = (p["bytes"]["A_B"], q["bytes"]["A_B"], q["bytes"]["C_D"], recall(p["probe"]), recall(q["probe"]), q["free"]["sd_hz"])
    a.set_title("mean weight (byte)", fontsize=8.5, loc="left", pad=4); b.set_title("answer (Hz)", fontsize=8.5, loc="left", pad=4)
    a.text(0.42, 2.45, "A–B", fontsize=8); a.text(0.35, 0.5, "C–D", fontsize=8, ha="right")
    b.text(0.45, 2.2, "B", fontsize=8); b.text(0.35, 0.42, "D", fontsize=8, ha="right")
    for ax in (a, b):
        ax.set(xticks=[0, 1], xticklabels=["before", "after"], xlim=(-0.25, 1.25), ylim=(-0.15, 3.6))
    save(fig, "price")


def sizes():
    rows = [(1.0708992e9, "1.07 billion: another genome, runs, learning not shown", GRAY, "o"),
            (42e6, "42 million: recalls, but B cannot pass it on", CYAN, "D"),
            (6193152, "6.2 million: recalls and holds, new rule", ORANGE, "o"),]
    fig, ax = plt.subplots(figsize=(5.7, 1.35))
    fig.subplots_adjust(0.05, 0.33, 0.98, 0.98)
    for i, (n, text, c, m) in enumerate(rows):
        ax.plot([n], [i], m, color=c, ms=8, mec="white", mew=0.8, zorder=3)
        ax.annotate(text, (n, i), xytext=(-8, 0) if n > 1e8 else (8, 0), textcoords="offset points", ha="right" if n > 1e8 else "left", va="center", fontsize=8.5)
    ax.set(xscale="log", xlim=(1e6, 2e9), ylim=(-0.6, 2.6), yticks=[], xlabel="synapses in the simulated network", xticks=[1e6, 1e7, 1e8, 1e9], xticklabels=["1 million", "10 million", "100 million", "1 billion"])
    ax.spines["left"].set_visible(False)
    save(fig, "sizes")


for f in (tree, task, problem, levels, drift, rule, rules_small, small, large, price, sizes):
    f()
for k, v in facts.items():
    print(k, v)
