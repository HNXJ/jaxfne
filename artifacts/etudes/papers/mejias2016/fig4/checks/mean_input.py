"""How much of the Fig. 4 effects is mean input, and how much is synchrony between the areas?

The paper isolates the driven-to area and gives it a constant input equal to the mean it receives from the other area
under stimulation (Fig. 4B and 4E). It reports that the constant input accounts for a major part of the gamma rise, that
synchrony adds a substantial part, and that for the alpha rise the constant input matters much more than synchrony.

Unsigned. Criteria, committed before this script was first run; a reviewer's trial on the NumPy loop had already shown
that a constant input raises V4 gamma (x2.36), lowers V1 gamma (x0.57) and raises V1 alpha (x1.21, p 0.001).
With REST and STIM the stored connected trials, CONST the isolated area, and share = (CONST - REST) / (STIM - REST):
  GAMMA-MEAN   V4 L2/3 gamma: CONST above REST, paired t, p < 0.001, and share > 0.5
  GAMMA-SYNC   V4 L2/3 gamma: STIM above CONST, paired t, p < 0.001
  ALPHA-MEAN   V1 L5/6 alpha: CONST above REST, paired t, p < 0.001, and share > 0.5
Reported, not gated: V1 L2/3 gamma under feedback. A failure is a result and is recorded.

    python checks/mean_input.py --route authors|jaxfne --workers 4
    python checks/mean_input.py --post-hoc     # after the scored run: share intervals; authors' loop with a floor at 0
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
FIG4 = HERE.parent
sys.path.insert(0, str(HERE.parents[5]))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

import authors_port as AP  # noqa: E402
import run_fig4 as F  # noqa: E402

N, T_S = 30, 40.0


def mean_input(trials, protocol):
    """Mean interareal input per (area, unit) under stimulation, from the stored connected trials."""
    rows = trials[f"{protocol}/stim/coupled"]
    v1_sup, v4_deep = (float(np.mean([r[k][2] for r in rows])) for k in ("00", "11"))
    return np.stack([AP.FB * v4_deep, AP.FF * v1_sup])


def constant_spec(protocol, extra):
    """Both areas isolated, with ``extra`` added to the drive of L2/3 E, L2/3 PV, L5/6 E and L5/6 PV."""
    spec = F.fig4_spec(F.currents(protocol, "stim"), False)
    for a, area in enumerate(spec.areas):
        for lay, layer in enumerate(area.layers):
            for t in layer.neuron_types:
                t.drive = float(t.drive or 0.0) + float(extra[a, 2 * lay + {"E": 0, "PV": 1}[t.name]])
    return spec


def jaxfne_trials(protocol, extra, ks):
    original = F.fig4_spec
    spec = constant_spec(protocol, extra)
    F.fig4_spec = lambda cur, coupled: spec
    try:
        return F.jaxfne_trials(protocol, "stim", False, ks, T_S)
    finally:
        F.fig4_spec = original


def authors_trials(protocol, extra, floor=None):
    cur = np.array(extra)
    cur[:, [0, 2]] += F.currents(protocol, "stim")
    e = AP.simulate(cur, N, T_S, [F.SEED0["stim"], list(F.PROTOCOLS).index(protocol), 1], gw=0.0, floor=floor)
    return [F.features(e[:, k]) for k in range(N)]


def score(trials, const):
    out = {}
    for name in F.GATED:
        proto, a, lay, _, _ = F.CONTRASTS[name]
        rest, stim, con = (np.array([r[f"{a}{lay}"][0] for r in rows]) for rows in
                           (trials[f"{proto}/rest/coupled"], trials[f"{proto}/stim/coupled"], const[proto]))
        up, sync = stats.ttest_rel(con, rest), stats.ttest_rel(stim, con)
        out[name] = {"rest": rest.mean(), "const": con.mean(), "stim": stim.mean(),
                     "const_over_rest": con.mean() / rest.mean(), "stim_over_rest": stim.mean() / rest.mean(),
                     "share_of_constant_input": (con.mean() - rest.mean()) / (stim.mean() - rest.mean()),
                     "t_const_rest": up.statistic, "p_const_rest": up.pvalue,
                     "t_stim_const": sync.statistic, "p_stim_const": sync.pvalue}
        out[name] = {k: float(v) for k, v in out[name].items()}
    g, al = out["FF-GAMMA"], out["FB-ALPHA"]
    crit = {"GAMMA-MEAN": g["p_const_rest"] < 1e-3 and g["t_const_rest"] > 0 and g["share_of_constant_input"] > 0.5,
            "GAMMA-SYNC": g["p_stim_const"] < 1e-3 and g["t_stim_const"] > 0,
            "ALPHA-MEAN": al["p_const_rest"] < 1e-3 and al["t_const_rest"] > 0 and al["share_of_constant_input"] > 0.5}
    return {"criteria": crit, "contrasts": out}


def share_interval(trials, const, name):
    """95 % bootstrap interval, over trials, of the share due to constant input."""
    proto, a, lay, _, _ = F.CONTRASTS[name]
    rest, stim, con = (np.array([r[f"{a}{lay}"][0] for r in rows]) for rows in
                       (trials[f"{proto}/rest/coupled"], trials[f"{proto}/stim/coupled"], const[proto]))
    ix = np.random.default_rng(0).integers(0, N, (4000, N))
    r, s, c = (x[ix].mean(axis=1) for x in (rest, stim, con))
    return [float(q) for q in np.quantile((c - r) / (s - r), (0.025, 0.975))]


def post_hoc():
    out = {"status": "post hoc, not gated"}
    for route in ("authors", "jaxfne"):
        trials = json.loads((FIG4 / "run" / f"trials_{route}.json").read_text())
        const = json.loads((FIG4 / "run" / f"mean_input_{route}.json").read_text())["const_trials"]
        out[route] = {k: share_interval(trials, const, k) for k in F.GATED}
    trials = {}
    for proto in F.PROTOCOLS:
        for cond in ("rest", "stim"):
            cur = np.zeros((2, 4))
            cur[:, [0, 2]] = F.currents(proto, cond)
            e = AP.simulate(cur, N, T_S, [F.SEED0[cond], list(F.PROTOCOLS).index(proto), 1], floor=0.0)
            trials[f"{proto}/{cond}/coupled"] = [F.features(e[:, k]) for k in range(N)]
    const = {p: authors_trials(p, mean_input(trials, p), floor=0.0) for p in F.PROTOCOLS}
    out["authors_floor_0"] = {**score(trials, const), "share_ci95": {k: share_interval(trials, const, k) for k in F.GATED}}
    (FIG4 / "run" / "mean_input_post_hoc.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=("jaxfne", "authors"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--post-hoc", action="store_true")
    a = ap.parse_args()
    if a.post_hoc:
        return post_hoc()
    if a.route is None:
        ap.error("--route or --post-hoc is required")
    trials = json.loads((FIG4 / "run" / f"trials_{a.route}.json").read_text())
    extra = {p: mean_input(trials, p) for p in F.PROTOCOLS}
    # The stored jaxfne trials are in worker order (0, 4, 8, ..., 1, 5, ...); keep the same order so trials pair by seed.
    parts = [list(range(N))[w::4] for w in range(4)]
    with ProcessPoolExecutor(a.workers) as ex:
        if a.route == "authors":
            fut = {p: [ex.submit(authors_trials, p, x)] for p, x in extra.items()}
        else:
            fut = {p: [ex.submit(jaxfne_trials, p, x, ks) for ks in parts] for p, x in extra.items()}
        const = {p: [r for f in fs for r in f.result()] for p, fs in fut.items()}
    res = {"paper": "mejias2016", "figure": "4B, 4E constant input", "route": a.route, "status": "unsigned",
           "code_sha": F.lane_kit.git_sha(F.ROOT), "mean_input": {p: x.tolist() for p, x in extra.items()},
           **score(trials, const), "const_trials": const}
    (FIG4 / "run" / f"mean_input_{a.route}.json").write_text(json.dumps(res) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("criteria", "contrasts")}, indent=1))


if __name__ == "__main__":
    main()
