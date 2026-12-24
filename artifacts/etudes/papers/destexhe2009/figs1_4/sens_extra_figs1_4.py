"""Post-result sensitivity runs for gaps that prereg/FIGS1_4_v1.md left "not varied".

Not scored against new criteria: the v1 criteria are applied unchanged. Gaps covered:
Delta and VT (G7), initial state, synaptic delay (F1), autapses (G10), TC/RE
composition (G11), CC bin width and pairing seed. Run: ``<this file> --out DIR
[--workers 4]``; finished runs are cached in ``DIR/sens_extra_runs.jsonl``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
from pathlib import Path

# P-025 repo-root guard: pull jaxfne from this checkout, never site-packages.
_ROOT = str(Path(__file__).resolve().parents[5])
if sys.path[:1] != [_ROOT]:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location("run_figs1_4", HERE / "run_figs1_4.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    return r


def cell_change(field, value):
    return {c: {field: value} for c in ("E", "PV")}


# label -> (kind, value)
VARIANTS = {
    "Delta=2": ("cells", ("Delta_mV", 2.0)), "Delta=5": ("cells", ("Delta_mV", 5.0)),
    "VT=-52": ("cells", ("VT_mV", -52.0)), "VT=-48": ("cells", ("VT_mV", -48.0)),
    "V0 uniform -70..-50": ("v0", None),
    "delay 1 ms": ("delay", 1.0), "delay 2 ms": ("delay", 2.0),
    "autapses": ("autapse", None),
    "TC fraction 0.33": ("tcfrac", 0.33), "TC fraction 0.67": ("tcfrac", 0.67),
}


def patch(kind, value, seed):
    """Patch the core entry points for one run (worker processes are reused)."""
    import jaxfne as jtfne
    import jaxfne.emitters_adex as ea

    if not hasattr(patch, "orig"):
        patch.orig = (ea.simulate_adex, jtfne.Configuration.network)
    sim0, net0 = patch.orig
    ea.simulate_adex, jtfne.Configuration.network = sim0, net0

    if kind == "tcfrac":
        def network(self, *a, **kw):
            kw["cell_types"] = {"E": value, "PV": 1.0 - value}
            return net0(self, *a, **kw)
        jtfne.Configuration.network = network
    if kind not in ("v0", "delay", "autapse"):
        return

    def simulate(**kw):
        n = len(kw["params"].labels)
        if kind == "v0":
            kw["V0_mV"] = np.random.default_rng(seed).uniform(-70.0, -50.0, n).astype(np.float32)
        elif kind == "delay":
            steps = int(round(value / kw["dt_ms"]))
            kw["edge_delay_steps"] = np.full(np.shape(kw["edge_delay_steps"]), steps, np.int32)
        else:  # a self-edge on each RE cell with the RE->RE probability of that net
            pre, post = np.asarray(kw["edge_pre"]), np.asarray(kw["edge_post"])
            labels = np.array(kw["params"].labels)
            re_cells = np.flatnonzero(labels == "PV")
            rr = np.flatnonzero((labels[pre] == "PV") & (labels[post] == "PV"))
            p = rr.size / max(1, re_cells.size * (re_cells.size - 1))
            add = re_cells[np.random.default_rng(seed).random(re_cells.size) < p]
            if add.size and rr.size:
                e = rr[0]
                for key, col in (("edge_pre", add), ("edge_post", add)):
                    kw[key] = np.concatenate([np.asarray(kw[key]), col.astype(pre.dtype)])
                for key in ("edge_weight_nS", "edge_receptor", "edge_delay_steps"):
                    arr = np.asarray(kw[key])
                    kw[key] = np.concatenate([arr, np.repeat(arr[e:e + 1], add.size)])
        return sim0(**kw)

    ea.simulate_adex = simulate


def jobs():
    r = load()
    out = []
    for label in VARIANTS:
        kind = VARIANTS[label][0]
        if kind != "tcfrac":  # the 2 TC + 2 RE circuit fixes the composition
            out += [("fig2|%s|%d" % (label, s), label, None, None, s) for s in r.NET_SEEDS]
        out += [("fig34|%s|%s|%d|%d" % (label, rd, n, s), label, n, rd, s)
                for n in r.PRINTED for rd in ("caption", "rescaled", "counts")
                for s in r.NET_SEEDS]
    return out


def one(job):
    key, label, n, reading, seed = job
    r = load()
    kind, value = VARIANTS[label]
    patch(kind, value, seed)
    cells = cell_change(*value) if kind == "cells" else None
    if n is None:
        row = r.score_fig2(seed, cells=cells)
    else:
        row = r.score_thalamus(n, seed, reading=reading, cells=cells)
    return key, row


def fig1_extra():
    r = load()
    paper = json.loads(r.FIG1_JSON.read_text())["fig1"]
    out = {}
    for name, fig_rest in (("TEXT", False), ("FIG", True)):
        for label, (kind, value) in VARIANTS.items():
            if kind != "cells":
                continue
            rows = r.base_rows(fig_rest)
            for p in rows:
                rows[p][value[0]] = value[1]
            out["%s, %s" % (name, label)] = r._short(r.score_fig1(rows, paper))
    return out


def survivors(fig34_json):
    """CC under 2 ms bins and other pairing seeds, for scored-baseline runs still alive."""
    r = load()
    from jaxfne.analysis import pairwise_cc_binned_disjoint

    res = json.loads(fig34_json.read_text())
    groups = {**{"caption N=%s" % k: v for k, v in res["scored"].items()}, **res["readings"]}
    out = {}
    for name, group in groups.items():
        reading, n = name.split(" N=")
        for row in group["rows"]:
            if not row["alive"]:
                continue
            kept = {}
            run_net = r.run_net

            def keep(*a, **kw):
                kept["sp"] = run_net(*a, **kw)
                return kept["sp"]

            r.run_net = keep
            again = r.score_thalamus(int(n), row["seed"], reading=reading)
            r.run_net = run_net
            win = kept["sp"][-100000:]
            out["%s seed %d" % (name, row["seed"])] = {
                "replay_cc": again["cc"], "cached_cc": row["cc"],
                "cc_2ms": float(pairwise_cc_binned_disjoint(win, 0.1, bin_ms=2.0)),
                "cc_pair_seeds_1_to_4": [float(pairwise_cc_binned_disjoint(win, 0.1, seed=s))
                                         for s in (1, 2, 3, 4)]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    cache = out / "sens_extra_runs.jsonl"
    done = {}
    if cache.exists():
        done = dict(json.loads(x) for x in cache.read_text().splitlines() if x)
    todo = [j for j in jobs() if j[0] not in done]
    print("todo", len(todo), flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for key, row in pool.imap_unordered(one, todo):
            done[key] = row
            with cache.open("a") as f:
                f.write(json.dumps([key, row]) + "\n")
    res = {"fig1": fig1_extra(), "runs": done}
    if (out / "fig34.json").exists():
        res["survivor_cc"] = survivors(out / "fig34.json")
    (out / "sens_extra.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("wrote", out / "sens_extra.json", len(done))


if __name__ == "__main__":
    main()
