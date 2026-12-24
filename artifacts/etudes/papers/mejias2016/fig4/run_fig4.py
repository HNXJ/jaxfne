"""Mejias et al. (2016), Fig. 4: two-area stimulation, scored by CRITERIA_FIG4.md.

    python run_fig4.py --route jaxfne --out DIR            # 30 trials per condition, coupled and uncoupled
    python run_fig4.py --route authors --out DIR           # the NumPy transcription, same scoring
    python run_fig4.py --route jaxfne --trials 2 --t-s 8 --out DIR   # smoke; never scored
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for p in (str(ROOT), str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import authors_port as AP  # noqa: E402

DT_MS, BURN_S = 0.2, 5.0
# E current (V1 L2/3, V1 L5/6, V4 L2/3, V4 L5/6) at rest, and the area that gets +15.
PROTOCOLS = {"FF": ((2.0, 4.0, 2.0, 4.0), 0), "FB": ((1.0, 1.0, 1.0, 1.0), 1)}
STIM = 15.0
SEED0 = {"rest": 1000, "stim": 2000}
# contrast: protocol, area read, layer read, lowest frequency, expected sign
CONTRASTS = {"FF-GAMMA": ("FF", 1, 0, 30.0, 1), "FB-GAMMA": ("FB", 0, 0, 30.0, -1), "FB-ALPHA": ("FB", 0, 1, 3.0, 1),
             "FF-ALPHA (reported only)": ("FF", 1, 1, 3.0, 0)}
GATED = ("FF-GAMMA", "FB-GAMMA", "FB-ALPHA")
P_MAX = 1e-3


def currents(protocol, condition):
    rest, area = PROTOCOLS[protocol]
    c = np.array(rest).reshape(2, 2)
    if condition == "stim":
        c[area] += STIM
    return c


def peak_power(rate, fmin):
    """Height and frequency of the highest local peak of the periodogram above ``fmin`` (the authors' analysis.m)."""
    f, p = signal.periodogram(np.asarray(rate, dtype=np.float64), fs=1000.0 / DT_MS, detrend=False)
    k = f > fmin
    f, p = f[k], p[k]
    loc, _ = signal.find_peaks(p)
    if loc.size == 0:
        return 0.0, 0.0
    j = loc[np.argmax(p[loc])]
    return float(p[j]), float(f[j])


def fig4_spec(cur, coupled):
    """The lane's two-area spec with the Fig. 4 feedback weights and one E current per layer."""
    import math

    import mejias2016_api as L

    spec = L.build_mejias_original_rate_spec(two_area=True, s=0.1, gw=1.0, i_e=0.0)
    unit = 2.0 * math.sqrt(2.0)
    fb = {("L23", "E"): 0.1, ("L56", "E"): 0.9, ("L23", "PV"): 0.5, ("L56", "PV"): 0.5}
    rules = []
    for r in spec.area_connections:
        if r.source_area != r.target_area:
            if not coupled:
                continue
            if r.source_area == "V4":
                w = fb[(r.target_layer, r.target_neuron_type)]
                r = dataclasses.replace(r, plastic=dataclasses.replace(r.plastic, w_mech=unit * w))
        rules.append(r)
    spec.area_connections = rules
    for a, area in enumerate(spec.areas):
        for l, layer in enumerate(area.layers):
            for t in layer.neuron_types:
                if t.name == "E":
                    t.drive = float(cur[a, l])
    return spec


def jaxfne_trials(protocol, condition, coupled, trials, t_s):
    import jaxfne as J
    from jaxfne import neuronal_tensor as nt

    assert "site-packages" not in J.__file__, J.__file__
    rows = []
    for k in trials:
        seed = SEED0[condition] + k
        ms = t_s * 1000.0
        model = J.construct(fig4_spec(currents(protocol, condition), coupled),
                            nt.RuntimeConfiguration(seed=seed, duration_ms=ms, dt_ms=DT_MS, emitter="rate"))
        sig = model.simulate(J.Simulation(duration_ms=ms, dt_ms=DT_MS, seed=seed,
                                          runtime=J.RuntimeConfig(recurrent_backend="edge_list")))
        x = np.asarray(sig.V_m)
        tab = model.neuron_table()
        e = np.stack([np.stack([x[:, [i for i, r in enumerate(tab) if (r["area"], r["layer"], r["cell_type"]) ==
                                      (a, l, "E")]].mean(axis=1) for l in ("L23", "L56")], axis=-1)
                      for a in ("V1", "V4")], axis=1)
        rows.append(features(e))
    return rows


def features(e):
    """Peak power and frequency, and mean rate, per (area, layer) of one trial of shape (steps, 2, 2)."""
    e = e[int(round(BURN_S * 1000.0 / DT_MS)):]
    assert np.isfinite(e).all()
    out = {}
    for a in (0, 1):
        for l, fmin in ((0, 30.0), (1, 3.0)):
            p, f = peak_power(e[:, a, l], fmin)
            out[f"{a}{l}"] = [p, f, float(e[:, a, l].mean())]
    return out


def authors_trials(protocol, condition, coupled, n, t_s):
    cur = np.zeros((2, 4))
    cur[:, [0, 2]] = currents(protocol, condition)
    seed = [SEED0[condition], list(PROTOCOLS).index(protocol), int(coupled)]
    e = AP.simulate(cur, n, t_s, seed, gw=1.0 if coupled else 0.0)
    return [features(e[:, k]) for k in range(n)]


def contrast(data, name, coupled):
    proto, a, l, _, sign = CONTRASTS[name]
    rest, stim = (np.array([r[f"{a}{l}"] for r in data[f"{proto}/{c}/{'coupled' if coupled else 'uncoupled'}"]])
                  for c in ("rest", "stim"))
    t, p = stats.ttest_rel(stim[:, 0], rest[:, 0])
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(rest), (4000, len(rest)))
    boot = stim[ix, 0].mean(axis=1) / rest[ix, 0].mean(axis=1)
    return {"rest_mean_power": float(rest[:, 0].mean()), "stim_mean_power": float(stim[:, 0].mean()),
            "ratio": float(stim[:, 0].mean() / rest[:, 0].mean()),
            "ratio_ci95": [float(q) for q in np.quantile(boot, (0.025, 0.975))],
            "t": float(t), "p": float(p), "n": len(rest), "expected_sign": sign,
            "median_peak_hz": [float(np.median(rest[:, 1])), float(np.median(stim[:, 1]))],
            "mean_rate": [float(rest[:, 2].mean()), float(stim[:, 2].mean())]}


def score(data):
    out = {"coupled": {k: contrast(data, k, True) for k in CONTRASTS},
           "uncoupled": {k: contrast(data, k, False) for k in CONTRASTS}}
    crit = {k: bool(out["coupled"][k]["p"] < P_MAX and np.sign(out["coupled"][k]["t"]) == CONTRASTS[k][4])
            for k in GATED}
    crit["NULL"] = all(out["uncoupled"][k]["p"] >= P_MAX for k in GATED)
    return {"criteria": crit, "lesson_test_holds": all(crit.values()), "contrasts": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=("jaxfne", "authors"), required=True)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--t-s", type=float, default=40.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    jobs = [(p, c, k) for p in PROTOCOLS for c in ("rest", "stim") for k in (True, False)]
    data = {}
    with ProcessPoolExecutor(a.workers) as ex:
        if a.route == "authors":
            futs = {j: [ex.submit(authors_trials, *j, a.trials, a.t_s)] for j in jobs}
        else:
            parts = [list(range(a.trials))[w::a.workers] for w in range(a.workers)]
            futs = {j: [ex.submit(jaxfne_trials, *j, part, a.t_s) for part in parts if part] for j in jobs}
        for (p, c, k), fs in futs.items():
            data[f"{p}/{c}/{'coupled' if k else 'uncoupled'}"] = [r for f in fs for r in f.result()]
            print(p, c, k, round(time.perf_counter() - t0), "s", flush=True)
    full = a.trials == 30 and a.t_s == 40.0
    res = {"paper": "mejias2016", "figure": "4", "route": a.route, "criteria_file": "CRITERIA_FIG4.md",
           "status": "draft criteria, unsigned" if full else "smoke run, not scored",
           "code_sha": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                      check=True).stdout.strip(),
           "code_dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "-uno"],
                                             capture_output=True, text=True, check=True).stdout.strip()),
           "trials": a.trials, "t_s": a.t_s, "burn_s": BURN_S, "dt_ms": DT_MS, "seeds": SEED0,
           "elapsed_s": round(time.perf_counter() - t0, 1), **score(data)}
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.route}{'' if full else '_smoke'}"
    (a.out / f"score_{name}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    (a.out / f"trials_{name}.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": res["criteria"], "status": res["status"]}))


if __name__ == "__main__":
    main()
