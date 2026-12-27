"""Mejias et al. (2016), Fig. 3: deep drive and alpha-gamma coupling in one area.

Scored by CRITERIA_FIG3.md; ``--design followup`` is scored by CRITERIA_FIG3_FOLLOWUP.md.

    python run_fig3.py --route jaxfne|authors --out DIR
    python run_fig3.py --route authors --trials 3 --t-s 12 --out DIR   # smoke; never scored
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal, stats

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "fig4"))

import authors_port as AP  # noqa: E402
import run_fig4 as F  # noqa: E402

L23_INPUT = 6.0
DEEP = {"low": 6.0, "high": 10.0, "pac": 8.0}
SEED0 = {"low": 3000, "high": 4000, "pac": 5000}
DESIGNS = {
    "registered": {"criteria": "CRITERIA_FIG3.md", "t_s": 40.0, "deep": DEEP, "seeds": SEED0},
    "followup": {"criteria": "CRITERIA_FIG3_FOLLOWUP.md", "t_s": 160.0, "deep": {**DEEP, "low": 4.0},
                 "seeds": {"low": 13000, "high": 14000, "pac": 15000}},
}
P_MAX = 1e-3
FS = 1000.0 / F.DT_MS


def coupling(sup, deep, seed, bins=18, shifts=20):
    """Coupling index of L2/3 gamma amplitude on L5/6 alpha phase, its shifted null, and the preferred phase (rad)."""
    def band(x, lo, hi):
        sos = signal.butter(3, (lo, hi), btype="bandpass", fs=FS, output="sos")
        return signal.hilbert(signal.sosfiltfilt(sos, x - x.mean()))

    phase, amp = np.angle(band(deep, 7.0, 12.0)), np.abs(band(sup, 30.0, 60.0))
    k = np.minimum(((phase + np.pi) / (2 * np.pi) * bins).astype(int), bins - 1)

    def index(kk):
        m = np.bincount(kk, amp, bins) / np.bincount(kk, minlength=bins)
        q = m / m.sum()
        return 1.0 + float((q * np.log(q)).sum()) / np.log(bins), m

    mi, m = index(k)
    edge = int(2 * FS)
    rng = np.random.default_rng([77, seed])
    null = np.mean([index(np.roll(k, int(s)))[0] for s in rng.integers(edge, k.size - edge, shifts)])
    centre = -np.pi + (np.arange(bins) + 0.5) * 2 * np.pi / bins
    return [mi, float(null), float(np.angle((m * np.exp(1j * centre)).sum()))]


def features(e, seed):
    """One trial of shape (steps, layer): gamma and alpha peak [power, Hz], mean rates, coupling."""
    e = np.asarray(e, dtype=np.float64)[int(round(F.BURN_S * FS)):]
    assert np.isfinite(e).all()
    return {"seed": seed, "gamma": F.peak_power(e[:, 0], 30.0), "alpha": F.peak_power(e[:, 1], 3.0),
            "rate": [float(e[:, 0].mean()), float(e[:, 1].mean())], "pac": coupling(e[:, 0], e[:, 1], seed)}


def area_spec(deep, coupled):
    import mejias2016_api as L

    spec = L.build_mejias_original_rate_spec(two_area=False, i_e=0.0, coupled_interlaminar=coupled)
    for layer, drive in zip(spec.areas[0].layers, (L23_INPUT, deep)):
        for t in layer.neuron_types:
            if t.name == "E":
                t.drive = drive
    return spec


def jaxfne_trials(deep, seed0, coupled, ks, t_s):
    import jaxfne as J
    from jaxfne import neuronal_tensor as nt

    assert "site-packages" not in J.__file__, J.__file__
    rows, ms = [], t_s * 1000.0
    for k in ks:
        seed = seed0 + k
        model = J.construct(area_spec(deep, coupled),
                            nt.RuntimeConfiguration(seed=seed, duration_ms=ms, dt_ms=F.DT_MS, emitter="rate"))
        sig = model.simulate(J.Simulation(duration_ms=ms, dt_ms=F.DT_MS, seed=seed,
                                          runtime=J.RuntimeConfig(recurrent_backend="edge_list")))
        x, tab = np.asarray(sig.V_m), model.neuron_table()
        e = np.stack([x[:, [i for i, r in enumerate(tab) if (r["layer"], r["cell_type"]) == (lay, "E")]].mean(axis=1)
                      for lay in ("L23", "L56")], axis=-1)
        rows.append(features(e, seed))
    return rows


def authors_trials(deep, seed0, coupled, ks, t_s):
    cur = np.zeros((2, 4))
    cur[:, 0], cur[:, 2] = L23_INPUT, deep
    j = AP.J.copy()
    if not coupled:
        j[2, 0] = j[1, 2] = 0.0
    e = AP.simulate(cur, len(ks), t_s, [seed0, int(coupled), ks[0]], gw=0.0, j=j)
    return [features(e[:, i, 0], seed0 + k) for i, k in enumerate(ks)]


def paired(a, b):
    """b against a: ratio of means with a bootstrap interval, and the paired t test."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    t, p = stats.ttest_rel(b, a)
    ix = np.random.default_rng(0).integers(0, a.size, (4000, a.size))
    ci = np.quantile(b[ix].mean(axis=1) / a[ix].mean(axis=1), (0.025, 0.975))
    return {"first": float(a.mean()), "second": float(b.mean()), "ratio": float(b.mean() / a.mean()),
            "ratio_ci95": [float(q) for q in ci], "t": float(t), "p": float(p), "n": int(a.size)}


def score(data):
    out = {}
    for arm in ("coupled", "uncoupled"):
        low, high, pac = (data[f"{c}/{arm}"] for c in ("low", "high", "pac"))
        out[arm] = {"gamma": paired([r["gamma"][0] for r in low], [r["gamma"][0] for r in high]),
                    "rate": paired([r["rate"][0] for r in low], [r["rate"][0] for r in high]),
                    "alpha": paired([r["alpha"][0] for r in low], [r["alpha"][0] for r in high]),
                    "pac": paired([r["pac"][1] for r in pac], [r["pac"][0] for r in pac])}
        phase = np.exp(1j * np.array([r["pac"][2] for r in pac])).mean()
        out[arm]["pac"].update(preferred_phase_rad=float(np.angle(phase)), phase_locking=float(np.abs(phase)))
    c, u = out["coupled"], out["uncoupled"]
    crit = {name: bool(c[k]["p"] < P_MAX and np.sign(c[k]["t"]) == sign) for name, k, sign in
            (("DEEP-GAMMA", "gamma", -1), ("DEEP-RATE", "rate", -1), ("DEEP-ALPHA", "alpha", 1), ("PAC", "pac", 1))}
    crit["NULL"] = all(u[k]["p"] >= P_MAX for k in ("gamma", "rate", "pac"))
    return {"criteria": crit, "lesson_test_holds": all(crit.values()), "contrasts": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=("jaxfne", "authors"), required=True)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--design", choices=tuple(DESIGNS), default="registered")
    ap.add_argument("--t-s", type=float, help="trial length; any value but the design's own is a smoke run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    design = DESIGNS[a.design]
    a.t_s = a.t_s or design["t_s"]
    full = a.trials == 30 and a.t_s == design["t_s"]
    ks = [k + (0 if full else 500) for k in range(a.trials)]  # a smoke run never touches the scored seeds
    run, parts = authors_trials, [ks]
    if a.route == "jaxfne":
        run, parts = jaxfne_trials, [ks[w::a.workers] for w in range(a.workers)]
    data = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {(c, k): [ex.submit(run, design["deep"][c], design["seeds"][c], k, p, a.t_s) for p in parts if p]
                for c in design["deep"] for k in (True, False)}
        for (c, k), fs in futs.items():
            rows = [r for f in fs for r in f.result()]
            data[f"{c}/{'coupled' if k else 'uncoupled'}"] = sorted(rows, key=lambda r: r["seed"])
            print(c, k, round(time.perf_counter() - t0), "s", flush=True)
    res = {"paper": "mejias2016", "figure": "3B, 3C", "route": a.route, "criteria_file": design["criteria"],
           "status": "draft criteria, unsigned" if full else "smoke run, not scored",
           "code_sha": F.lane_kit.git_sha(ROOT), "trials": a.trials, "t_s": a.t_s, "burn_s": F.BURN_S, "dt_ms": F.DT_MS,
           "l23_input": L23_INPUT, "deep_input": design["deep"], "seeds": design["seeds"],
           "elapsed_s": round(time.perf_counter() - t0, 1), **score(data)}
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.route}{'' if full else '_smoke'}"
    (a.out / f"score_{name}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    (a.out / f"trials_{name}.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": res["criteria"], "status": res["status"]}))


if __name__ == "__main__":
    main()
