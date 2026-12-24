"""Mean-field runs for PLoS CB Figs. 4B, 5B and the post hoc Fig. 5A check (CRITERIA_MF45.md).

Usage: python mf45/run_mf45.py [--workers 4]   writes scores/mf45/{score_4b,score_5,sensitivity_5b}.json
The Fig. 5A check reads the sweep receipts committed in scores/mf45/.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

import caminos_meanfield as M  # noqa: E402

_OUT = _HERE.parent / "scores" / "mf45"
RUNAWAY_HZ = 50.0
A_GRID = [round(0.1 * k, 1) for k in range(1, 41)]
G_GRID = [round(0.1 * k, 1) for k in range(51)]


def integrate(params_at, n_steps, dt, nu0, w0, delay_s, history=None):
    """Euler on M._rhs with a per-step parameter set; delay_s 0 feeds nu(t). Returns (nu, w, history)."""
    nu, w = np.array(nu0, float), np.array(w0, float)
    nd = int(round(delay_s / dt))
    line = history
    if nd and line is None:
        line = M.DelayLine(nd, nu)
    out = np.empty((n_steps + 1, 3))
    out[0] = nu
    for k in range(n_steps):
        if nd:
            delayed = line.read()
            line.write(nu)
        else:
            delayed = nu
        dnu, dw = M._rhs(nu, w, delayed, params_at(k))
        nu, w = nu + dt * dnu, w + dt * dw
        out[k + 1] = nu
    return out, w, line


# --------------------------------------------------------------------------- Fig. 4B
def pulse_params(base, amp):
    p = dict(base)
    p["Q"] = dict(base["Q"])
    p["Q"][("E", "E")] = base["Q"][("E", "E")] * (1.0 + amp)
    return p


def settle(ratio, tv, dt, t0):
    base = M.params_with_ratio(ratio, {**M.PARAMS, "tv_form": tv})
    nu, w, line = integrate(lambda k: base, int(round(t0 / dt)), dt, M.DEFAULT_START[:3], np.zeros(3), M.TAU_D)
    return base, nu[-1], w, line


def pulse_run(state, amp, dur, dt):
    base, nu0, w0, line0 = state
    line = M.DelayLine(line0.n, nu0)
    line.buf, line.k = line0.buf.copy(), line0.k
    on = int(round(dur / dt))
    hot = pulse_params(base, amp)
    nu, _, _ = integrate(lambda k: hot if k < on else base, on + int(round(4.0 / dt)), dt, nu0, w0, M.TAU_D, line)
    e = nu[:, 0]
    return {"A": amp, "peak_E_hz": float(e.max()), "last1s_mean_E_hz": float(e[-int(round(1.0 / dt)):].mean())}


def scan(job):
    """Scan A upward for one ratio until the peak passes 100 Hz (covers thresholds 30, 50, 100)."""
    name, ratio, v = job
    state = settle(ratio, v["tv"], v["dt"], v["t0"])
    controls = [pulse_run(state, a, v["D"], v["dt"]) for a in (0.0, -0.5)]
    rows = []
    for a in A_GRID:
        rows.append(pulse_run(state, a, v["D"], v["dt"]))
        if rows[-1]["peak_E_hz"] > 100.0:
            break
    return name, ratio, v, {"controls": controls, "scan": rows}


def a_star(rows, thr):
    return next((r["A"] for r in rows if r["peak_E_hz"] > thr), None)


def judge_4b(r1, r4, thr, dur, dt, tv, t0):
    a4, a1 = a_star(r4["scan"], thr), a_star(r1["scan"], thr)
    b1 = a4 is not None
    at = None
    if b1:
        at = next((r for r in r1["scan"] if r["A"] == a4), None)
        if at is None:  # ratio 1 passed 100 Hz below A*(4)
            at = pulse_run(settle(1, tv, dt, t0), a4, dur, dt)
    b2 = bool(b1 and at["peak_E_hz"] <= thr)
    row4 = next((r for r in r4["scan"] if r["A"] == a4), None)
    return {"A_star_ratio4": a4, "A_star_ratio1": a1, "B1": b1, "B2": b2,
            "ratio4_at_A_star": row4, "ratio1_at_A_star4": at,
            "persists_ratio4": bool(row4 and row4["last1s_mean_E_hz"] > RUNAWAY_HZ)}


# --------------------------------------------------------------------------- Fig. 5B
def reduced_params(tv="printed", drive=1.0, el_som=-75e-3, keep_a=False):
    p = dict(M.PARAMS)
    p["tv_form"] = tv
    p["b"] = {t: 0.0 for t in M.TYPES}
    if not keep_a:
        p["a"] = {t: 0.0 for t in M.TYPES}
    p["E_L"] = {**M.PARAMS["E_L"], "SOM": el_som}
    p["Q"] = {**M.PARAMS["Q"], ("ext", "PV"): 0.0}
    p["nu_ext"] = drive
    return p


def reduced_point(p, dt=1e-4, delay=0.0, start=None):
    n = int(round(8.0 / dt))
    nu0 = M.DEFAULT_START[:3] if start is None else start
    nu, _, _ = integrate(lambda k: p, n, dt, nu0, np.zeros(3), delay)
    q3, q4, half = nu[n // 2:3 * n // 4, 0], nu[3 * n // 4:, 0], nu[n // 2:]
    osc = bool(np.ptp(q4) > M.FIG5A_PTP_FLOOR_HZ and np.ptp(q4) >= M.FIG5A_SUSTAIN * np.ptp(q3))
    out = {"oscillating": osc, "amplitude_hz": float(np.ptp(half[:, 0]) / 2.0),
           "freq_hz": M._spectrum_peak(half[:, 0], dt) if osc else 0.0,
           "mean_hz": [float(x) for x in half.mean(axis=0)], "lag_ms": None, "period_ms": None}
    if osc:
        period = 1.0 / out["freq_hz"]
        pv, som = half[:, 1] - half[:, 1].mean(), half[:, 2] - half[:, 2].mean()
        span = int(period / dt / 2)
        lags = range(-span, span + 1)
        c = [float(np.dot(pv[span:-span], som[span + k:som.size - span + k])) for k in lags]
        out["lag_ms"] = float(lags[int(np.argmax(c))] * dt * 1000.0)
        out["period_ms"] = float(period * 1000.0)
    return out


def top_criteria(r):
    return {"T1": r["oscillating"],
            "T2": bool(29.75 <= r["freq_hz"] <= 40.25),
            "T3": bool(r["oscillating"] and 0.0 < r["lag_ms"] < r["period_ms"] / 2.0)}


def point_job(job):
    coupling, g = job
    return coupling, g, reduced_point(M.params_with_coupling(coupling, g, reduced_params()))


def variant_job(job):
    """Top metrics plus the first non-oscillating g (bisection to 0.1 nS) per coupling."""
    name, kw = job
    kw = dict(kw)
    run = {k: kw.pop(k) for k in ("dt", "delay", "start") if k in kw}
    p = reduced_params(**kw)
    top = reduced_point(p, **run)
    ends = {}
    for c in ("PVSOM", "SOMSOM"):
        lo, hi = 0, 50
        if not top["oscillating"] or reduced_point(M.params_with_coupling(c, 5.0, p), **run)["oscillating"]:
            ends[c] = None
            continue
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if reduced_point(M.params_with_coupling(c, mid / 10.0, p), **run)["oscillating"]:
                lo = mid
            else:
                hi = mid
        ends[c] = hi / 10.0
    return name, {"top": top, "criteria": top_criteria(top), "first_stable_ns": ends}


def judge_sweep(rows):
    """A1-A3 form: rows are dicts with g, oscillating, amplitude_hz."""
    a0 = rows[0]["amplitude_hz"]
    rises = [b["amplitude_hz"] - a["amplitude_hz"] for a, b in zip(rows, rows[1:])
             if a["oscillating"] and b["oscillating"]]
    first = next((r["g"] for r in rows if not r["oscillating"]), None)
    return {"oscillating_at_0": rows[0]["oscillating"],
            "A1_amplitude_not_rising": bool(max(rises, default=0.0) <= 0.01 * a0),
            "A2_transition": bool(first is not None and not any(r["oscillating"] for r in rows if r["g"] >= first)),
            "first_stable_ns": first, "max_rise_hz": float(max(rises, default=0.0))}


# --------------------------------------------------------------------------- Fig. 5A, post hoc
def fig5a_posthoc():
    out = {}
    for tv, name in (("printed", "fig5a_sweep_8516c721.json"), ("code", "fig5a_sweep_tvcode_8a6ccfc4.json")):
        data = json.loads((_OUT / name).read_text())
        res = {}
        for c in ("PVSOM", "SOMSOM"):
            rows = [{"g": x["g_ns"], "oscillating": not x["stable"] and x["freq_hz"] > 0,
                     "amplitude_hz": x["amplitude_hz"]} for x in data[c]["results"]]
            res[c] = judge_sweep(rows)
        res["A3"] = bool(res["PVSOM"]["first_stable_ns"] < res["SOMSOM"]["first_stable_ns"])
        out[tv] = {"receipt": name, **res}
    ratio = json.loads((_OUT / "fig4a_sweep_b0ea3f66.json").read_text())
    key = "printed" if "printed" in ratio else next(k for k in ratio if not k.startswith("_"))
    node = ratio[key]
    while "results" not in node:
        node = node[next(iter(node))]
    rows = [{"g": x["ratio"], "oscillating": x["freq_hz"] > 0, "amplitude_hz": x["amplitude_hz"]}
            for x in node["results"]]
    out["must_fail_A1_on_fig4a_ratio_sweep"] = judge_sweep(rows)
    return out


def main(workers):
    sha = subprocess.run(["git", "-C", str(_HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    _OUT.mkdir(parents=True, exist_ok=True)
    meta = {"git_sha": sha, "criteria": "CRITERIA_MF45.md", "owner_signed": False}

    # harness check: at A = 0 the pulse integrator equals simulate_meanfield
    ref = M.simulate_meanfield(0.3)[1]
    mine = integrate(lambda k: M.PARAMS, 3000, 1e-4, M.DEFAULT_START[:3], np.zeros(3), M.TAU_D)[0]
    harness = float(np.abs(ref - mine).max())

    base = {"tv": "printed", "dt": 1e-4, "D": 0.2, "t0": 2.0}
    variants = {"primary": {}, "D100": {"D": 0.1}, "D500": {"D": 0.5}, "D1000": {"D": 1.0},
                "onset7": {"t0": 2.007}, "onset14": {"t0": 2.014}, "onset21": {"t0": 2.021},
                "tvcode": {"tv": "code"}, "dt005": {"dt": 5e-5}}
    jobs4 = [(n, r, {**base, **d}) for n, d in variants.items() for r in (1, 4)]
    jobs5 = [(c, g) for c in ("PVSOM", "SOMSOM") for g in G_GRID]
    jobsv = [("tvcode", {"tv": "code"}), ("delay2ms", {"delay": 2e-3}), ("dt005", {"dt": 5e-5}),
             ("keep_a", {"keep_a": True}), ("start111", {"start": [1.0, 1.0, 1.0]}),
             ("drive075", {"drive": 0.75}), ("drive15", {"drive": 1.5}),
             ("elsom70", {"el_som": -70e-3}), ("elsom80", {"el_som": -80e-3})]
    with mp.get_context("spawn").Pool(workers) as pool:
        top = reduced_point(reduced_params())
        null = reduced_point(reduced_params(drive=0.0))
        points = pool.map(point_job, jobs5, chunksize=1)
        sweeps = {c: [{"g": g, **r} for cc, g, r in points if cc == c] for c in ("PVSOM", "SOMSOM")}
        score5b = {"top": top, "top_criteria": top_criteria(top), "must_fail_drive0_T1": null,
                   "sweeps": {c: judge_sweep(rows) for c, rows in sweeps.items()}, "points": sweeps}
        (_OUT / "score_5.json").write_text(json.dumps(
            {**meta, "fig5a_posthoc": fig5a_posthoc(), "fig5b": score5b}, indent=1) + "\n")
        print("5B done", flush=True)
        done = {(n, r): (v, res) for n, r, v, res in pool.map(scan, jobs4, chunksize=1)}
        judged = {}
        for name in variants:
            v, r1 = done[(name, 1)]
            r4 = done[(name, 4)][1]
            judged[name] = {"settings": v, **judge_4b(r1, r4, RUNAWAY_HZ, v["D"], v["dt"], v["tv"], v["t0"])}
            if name == "primary":
                for thr in (30.0, 100.0):
                    judged["thr%d" % thr] = judge_4b(r1, r4, thr, v["D"], v["dt"], v["tv"], v["t0"])
        must_fail = {"ratio%d" % r: done[("primary", r)][1]["controls"] for r in (1, 4)}
        (_OUT / "score_4b.json").write_text(json.dumps(
            {**meta, "harness_max_abs_diff_hz": harness, "judged": judged, "must_fail_controls": must_fail,
             "scans": {"%s_ratio%d" % k: res for k, (_, res) in done.items()}}, indent=1) + "\n")
        print("4B done", flush=True)
        sens = dict(pool.map(variant_job, jobsv, chunksize=1))
        (_OUT / "sensitivity_5b.json").write_text(json.dumps({**meta, "variants": sens}, indent=1) + "\n")
        print("5B sensitivity done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args().workers)
