"""Destexhe 2009, Figs. 1-4: digitize, run and score (prereg/FIGS1_4_v1.md).

``digitize`` reads the vector traces of Figs. 1 and 2 from the SVG pages of
the arXiv preprint (``pdftocairo -svg -f P -l P``; no paper file is tracked).
``fig1`` / ``fig2`` / ``fig34`` run the core AdEx kernel and apply the
criteria of the prereg; ``--out`` receives one JSON per command.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

# P-025 repo-root guard: pull jaxfne from this checkout, never site-packages.
_ROOT = str(Path(__file__).resolve().parents[5])
if sys.path[:1] != [_ROOT]:
    sys.path.insert(0, _ROOT)

import jax  # noqa: E402
import numpy as np  # noqa: E402

import jaxfne as jtfne  # noqa: E402

assert "site-packages" not in jtfne.__file__, "run_figs1_4 must run the checkout's jaxfne"

from scripts import lane_kit  # noqa: E402
from jaxfne.adex_destexhe import (  # noqa: E402
    DESTEXHE_CELL_DEFAULTS,
    apply_destexhe_params,
    subset_drive_kwargs,
)
from jaxfne.analysis import cv_isi, pairwise_cc_binned_disjoint  # noqa: E402

_HERE = Path(__file__).resolve().parent
FIG1_JSON = _HERE / "fig1_digitized.json"
FIELDS = ("C_pF", "gL_nS", "EL_mV", "VT_mV", "Delta_mV", "Vreset_mV",
          "tauw_ms", "a_nS", "b_pA", "Tref_ms", "Vpeak_mV")
PANEL_TYPE = {"1A": "RS", "1B": "RSweak", "1C": "FS", "1D": "LTS", "1E": "TC", "1F": "RE"}
REBOUND = ("1D", "1E", "1F")
ONSET_MS, PULSE_MS, TOTAL_MS, AMP_PA = 200.0, 400.0, 1000.0, 250.0
NET_SEEDS = (101, 102, 103, 104, 105)
# Printed values: Fig. 3 (N = 20) and Fig. 4 (N = 40, 60, 100), (CV_ISI, CC).
PRINTED = {20: (1.36, 0.025), 40: (1.45, 0.027), 60: (1.35, 0.02), 100: (1.47, 0.016)}


# ------------------------------------------------------------------ digitize
def svg_paths(svg_file):
    """Stroked M/L/C paths of a pdftocairo SVG page, in page points."""
    out = []
    for p in re.findall(r'<path fill="none"[^>]*?/>', Path(svg_file).read_text()):
        a, b, c, d, e, f = [float(v) for v in
                            re.search(r'matrix\(([^)]*)\)', p).group(1).split(",")]
        toks = re.search(r' d="([^"]*)"', p).group(1).split()
        pts, i = [], 0
        while i < len(toks):
            n = {"M": 1, "L": 1, "C": 3, "Z": 0}[toks[i]]
            if n:
                x, y = float(toks[i + 2 * n - 1]), float(toks[i + 2 * n])
                pts.append((a * x + c * y + e, b * x + d * y + f))
            i += 1 + 2 * n
        out.append(pts)
    return out


def _cluster(times, gap_ms=1.5):
    out = []
    for t in sorted(times):
        if not out or t - out[-1] > gap_ms:
            out.append(t)
    return out


def digitize_fig1(svg_p2):
    """Fig. 1 traces: spike times (ms from pulse onset) and mV from rest."""
    paths = svg_paths(svg_p2)
    pt_per_ms = 12.24 / 200.0  # the 200 ms bar
    mv_per_pt = 40.0 / 15.11  # the 40 mV bar
    columns = ((330.52, 342.79), (405.83, 418.10), (480.79, 493.06))  # (start, onset) x
    current_y = (239.04, 241.08, 241.09, 314.75, 316.80, 365.46, 367.51)
    traces = {}
    for pts in paths:
        x0, y0 = pts[0]
        ys = [q[1] for q in pts]
        if len(pts) == 2 and any(abs(y0 - c) < 0.02 for c in current_y):
            continue
        if not (180 < min(ys) and max(ys) < 370 and 330 <= x0 < 543):
            continue
        if max(q[0] for q in pts) - min(q[0] for q in pts) > 7.0:
            continue  # scale bar
        if len(pts) == 2 and abs(pts[0][0] - pts[1][0]) < 0.01:
            continue  # scale bar
        col = max(i for i, c in enumerate(columns) if x0 >= c[0] - 0.5)
        row = 0 if y0 < 245 else (1 if y0 < 314 else 2)
        traces.setdefault((row, col), []).extend(pts)
    names = {(0, 0): ("1A", "depol"), (0, 1): ("1B", "depol"), (0, 2): ("1C", "depol"),
             (1, 0): ("1D", "depol"), (1, 1): ("1E", "depol"), (1, 2): ("1F", "depol"),
             (2, 0): ("1D", "hyper"), (2, 1): ("1E", "hyper"), (2, 2): ("1F", "hyper")}
    out = {}
    for key, (panel, protocol) in names.items():
        pts = sorted(traces[key], key=lambda q: q[0])
        onset = columns[key[1]][1]
        t = np.array([(q[0] - onset) / pt_per_ms for q in pts])
        v = np.array([(pts[0][1] - q[1]) * mv_per_pt for q in pts])
        spikes = _cluster(t[v > 60.0].tolist())
        # reset level: the lowest sample in the 1.5 ms after each spike top
        resets = [float(v[(t > s + 0.2) & (t < s + 2.5)].min()) for s in spikes
                  if np.any((t > s + 0.2) & (t < s + 2.5))]
        out.setdefault(panel, {})[protocol] = {
            "spike_ms": [round(float(s), 1) for s in spikes],
            "reset_minus_rest_mV": round(float(np.median(resets)), 2) if resets else None,
            "v_min_mV": round(float(v.min()), 2),
            "t_start_ms": round(float(t[0]), 1), "t_end_ms": round(float(t[-1]), 1),
        }
    return out


def digitize_fig2(svg_p5):
    """Fig. 2 traces (RE, RE, TC, TC): spike times in ms from the trace start."""
    paths = svg_paths(svg_p5)
    bars = [p for p in paths if len(p) == 2 and abs(p[0][1] - p[1][1]) < 0.01
            and 15.0 < abs(p[0][0] - p[1][0]) < 30.0 and p[0][0] > 440]
    pt_per_ms = abs(bars[0][0][0] - bars[0][1][0]) / 200.0
    traces = [p for p in paths if len(p) > 2 and 360 < p[0][0] < 510 and 150 < p[0][1] < 330]
    start = min(q[0] for p in traces for q in p)
    rows = {}
    for name, lo, hi in (("RE1", 0, 200), ("RE2", 200, 224), ("TC1", 224, 248), ("TC2", 248, 400)):
        pts = [q for p in traces if lo <= max(r[1] for r in p) < hi for q in p]
        base = max(q[1] for q in pts)
        t = [(q[0] - start) / pt_per_ms for q in pts if q[1] < base - 14.0]
        rows[name] = [round(float(s), 1) for s in _cluster(t, 8.0)]
    return {"pt_per_ms": pt_per_ms, "rows": rows}


# ------------------------------------------------------------------- Fig. 1
def single_run(row, current_pA, *, dt_ms=0.1, pulse_ms=PULSE_MS):
    """One cell, one current step, through the core kernel; (spikes, V)."""
    import jax.numpy as jnp

    from jaxfne.emitters_adex import AdExParams, simulate_adex

    cols = {k: jnp.asarray([row[k]], dtype=jnp.float32) for k in FIELDS}
    steps = int(round(TOTAL_MS / dt_ms))
    lo, hi = int(round(ONSET_MS / dt_ms)), int(round((ONSET_MS + pulse_ms) / dt_ms))
    stim = np.zeros((steps, 1), dtype=np.float32)
    stim[lo:hi, 0] = current_pA
    out = simulate_adex(AdExParams(labels=("x",), **cols), n_steps=steps, dt_ms=dt_ms,
                        receptor_reversal_mV=(), receptor_tau_ms=(), decay="exp",
                        I_ext_pA=stim, record_v=True)
    return np.asarray(out["spikes"])[:, 0], np.asarray(out["V_mV"])[:, 0]


def trace_metrics(row, protocol, *, dt_ms=0.1, pulse_ms=PULSE_MS, amp_pA=AMP_PA):
    """Model counterpart of one digitized trace."""
    sp, v = single_run(row, amp_pA if protocol == "depol" else -amp_pA,
                       dt_ms=dt_ms, pulse_ms=pulse_ms)
    t = np.flatnonzero(sp) * dt_ms - ONSET_MS
    rest = float(v[int(round(ONSET_MS / dt_ms)) - 1])
    return {"spike_ms": [round(float(s), 1) for s in t],
            "reset_minus_rest_mV": round(float(row["Vreset_mV"]) - rest, 2),
            "v_min_mV": round(float(v.min()) - rest, 2),
            "rest_mV": round(rest, 2), "finite": bool(np.isfinite(v).all())}


def _isi(spikes, pulse_ms):
    return np.diff([s for s in spikes if s <= pulse_ms + 5.0])


def _ratio(spikes, pulse_ms):
    isi = _isi(spikes, pulse_ms)
    return float(isi[-1] / isi[0]) if isi.size >= 2 else None


def _quant(panel, model, paper, pulse_ms):
    """Quantitative checks of one panel: list of (id, model, paper, ok)."""
    rows = []

    def add(cid, z, y, ok):
        rows.append({"id": cid, "model": z, "paper": y, "pass": bool(ok)})

    md, pd = model["depol"], paper["depol"]
    ms, ps = md["spike_ms"], pd["spike_ms"]
    n, y = len(ms), len(ps)
    add("D1 spikes", n, y, abs(n - y) <= max(1, round(0.1 * y)))
    first = ms[0] if ms else None
    add("D2 first spike ms", first, ps[0],
        first is not None and abs(first - ps[0]) <= max(5.0, 0.15 * ps[0]))
    zi, yi = _isi(ms, pulse_ms), _isi(ps, PULSE_MS)
    zm = round(float(zi.mean()), 2) if zi.size else None
    ym = round(float(yi.mean()), 2)
    add("D3 mean ISI ms", zm, ym, zm is not None and abs(zm - ym) <= 0.15 * ym)
    add("D4 reset - rest mV", md["reset_minus_rest_mV"], pd["reset_minus_rest_mV"],
        abs(md["reset_minus_rest_mV"] - pd["reset_minus_rest_mV"]) <= 2.0)
    if panel in REBOUND:
        mh, ph = model["hyper"], paper["hyper"]
        zr = [s - pulse_ms for s in mh["spike_ms"] if s > pulse_ms]
        yr = [s - PULSE_MS for s in ph["spike_ms"] if s > PULSE_MS - 10.0]
        add("H1 rebound spikes", len(zr), len(yr), abs(len(zr) - len(yr)) <= 1)
        add("H2 rebound latency ms", round(zr[0], 1) if zr else None, round(yr[0], 1),
            bool(zr) and abs(zr[0] - yr[0]) <= max(10.0, 0.25 * abs(yr[0])))
        add("H3 min V - rest mV", mh["v_min_mV"], ph["v_min_mV"],
            abs(mh["v_min_mV"] - ph["v_min_mV"]) <= 0.15 * abs(ph["v_min_mV"]))
    return rows


def _qual(panel, models, pulse_ms):
    """The paper's printed qualitative claim for one panel (needs Fig. 1 A-C)."""
    m = models[panel]
    n = len(m["depol"]["spike_ms"])
    r = _ratio(m["depol"]["spike_ms"], pulse_ms)
    n_of = {p: len(models[p]["depol"]["spike_ms"]) for p in ("1A", "1B")}
    r_a = _ratio(models["1A"]["depol"]["spike_ms"], pulse_ms)
    reb = (sum(1 for s in m["hyper"]["spike_ms"] if s > pulse_ms)
           if panel in REBOUND else 0)
    if panel == "1A":
        return n >= 2 and r is not None and r >= 2.0 and n < n_of["1B"]
    if panel == "1B":
        return n > n_of["1A"] and r is not None and r_a is not None and r < r_a
    if panel == "1C":
        return r is not None and r <= 1.25 and n >= n_of["1B"]
    if panel == "1D":
        return r is not None and r >= 1.2 and reb >= 1
    if panel == "1E":
        return r is not None and r > 1.0 and reb >= 2
    sp = m["depol"]["spike_ms"]
    return len(sp) >= 2 and sp[-1] < pulse_ms / 2 and reb >= 2


def score_fig1(rows, paper, *, dt_ms=0.1, pulse_ms=PULSE_MS, amp_pA=AMP_PA):
    """Run and score panels 1A-1F for a ``{panel: parameter row}`` table."""
    models = {}
    for panel, row in rows.items():
        protocols = ("depol", "hyper") if panel in REBOUND else ("depol",)
        models[panel] = {p: trace_metrics(row, p, dt_ms=dt_ms, pulse_ms=pulse_ms,
                                          amp_pA=amp_pA) for p in protocols}
    out = {}
    for panel in rows:
        quant = _quant(panel, models[panel], paper[panel], pulse_ms)
        qual = bool(_qual(panel, models, pulse_ms))
        verdict = "FAIL" if not qual else ("PASS" if all(c["pass"] for c in quant) else "PARTIAL")
        out[panel] = {"verdict": verdict, "claim": qual, "checks": quant, "model": models[panel]}
    return out


def base_rows(fig_rest=False):
    """Parameter rows per panel; ``fig_rest`` = EL -70 mV for 1A-1C (reading R-FIG)."""
    rows = {p: dict(DESTEXHE_CELL_DEFAULTS[t]) for p, t in PANEL_TYPE.items()}
    if fig_rest:
        for p in ("1A", "1B", "1C"):
            rows[p]["EL_mV"] = -70.0
    return rows


def _short(scored):
    return {p: {"verdict": s["verdict"], "claim": s["claim"],
                "failed": [c["id"] for c in s["checks"] if not c["pass"]],
                "n": len(s["model"]["depol"]["spike_ms"])} for p, s in scored.items()}


def cmd_fig1(paper):
    res = {"conditions": {}, "controls": {}, "sensitivity": {}}
    for name, fig_rest in (("TEXT", False), ("FIG", True)):
        res["conditions"][name] = score_fig1(base_rows(fig_rest), paper)
        controls = {"K1 zero current": score_fig1(base_rows(fig_rest), paper, amp_pA=0.0)}
        swapped = base_rows(fig_rest)
        for panel, donor in {"1A": "FS", "1B": "RS", "1C": "RS",
                             "1D": "FS", "1E": "FS", "1F": "FS"}.items():
            el = swapped[panel]["EL_mV"]
            swapped[panel] = dict(DESTEXHE_CELL_DEFAULTS[donor], EL_mV=el)
        controls["K2 swapped type"] = score_fig1(swapped, paper)
        no_a = base_rows(fig_rest)
        for panel in REBOUND:
            no_a[panel]["a_nS"] = 0.0
        controls["K3 a = 0 (D-F)"] = score_fig1(no_a, paper)
        res["controls"][name] = {k: _short(v) for k, v in controls.items()}

        sens = {}

        def one(label, panels=None, kwargs=None, **change):
            rows = base_rows(fig_rest)
            for p in (panels or rows):
                rows[p].update(change)
            sens[label] = _short(score_fig1(rows, paper, **(kwargs or {})))

        for dt in (0.01, 0.025):
            one("dt=%g" % dt, kwargs={"dt_ms": dt})
        for vpk in (-45.0, -37.5):
            one("Vpeak=%g" % vpk, Vpeak_mV=vpk)
        for dur in (390.0, 395.0):
            one("pulse=%g" % dur, kwargs={"pulse_ms": dur})
        one("Tref=2.6", Tref_ms=2.6)
        for a in (0.0, 2.0, 5.0):
            one("FS a=%g" % a, panels=("1C",), a_nS=a)
        for a in (0.0, 2.0):
            one("RSweak a=%g" % a, panels=("1B",), a_nS=a)
        one("RE as printed (a=30, b=80)", panels=("1F",), a_nS=30.0, b_pA=80.0)
        for el in (-65.0, -70.0, -75.0):
            one("EL(A-C)=%g" % el, panels=("1A", "1B", "1C"), EL_mV=el)
        res["sensitivity"][name] = sens
    return res


# --------------------------------------------------------------- Figs. 2-4
def build_thalamus(n, p_tc_re, p_re, weights, seed, sampling="bernoulli", cells=None):
    """TC (carrier E) / RE (carrier PV) net: TC->RE, RE->TC, RE->RE."""
    ge, gi = weights
    cfg = (
        jtfne.Configuration()
        .network(name="destexhe-thalamus", n=n, cell_types={"E": 0.5, "PV": 0.5})
        .emitter(family="adex", adex_decay="exp", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 10.0, "reversal_mV": -80.0})
    )
    for name, pre, post, weight, mech, p in (
            ("tc_re", "E", "PV", ge, "ampa", p_tc_re),
            ("re_tc", "PV", "E", gi, "gaba", p_re),
            ("re_re", "PV", "PV", gi, "gaba", p_re)):
        kw = {"sampling": sampling} if p < 1.0 else {}
        cfg = cfg.connections(name=name, source={"cell_type": pre}, target={"cell_type": post},
                              probability=float(p), weight=weight, mechanism=mech,
                              delay_ms=0.1, **kw)
    model = apply_destexhe_params(jtfne.construct(cfg.connectivity(edge_seed=int(seed))),
                                  {"E": "TC", "PV": "RE"})
    if cells:
        import dataclasses

        import jax.numpy as jnp

        em = model.params["emitter"]
        labels = np.array(em.labels)
        change = {}
        for carrier, fields in cells.items():
            for k, v in fields.items():
                arr = np.array(change.get(k, getattr(em, k)))
                arr[labels == carrier] = v
                change[k] = jnp.asarray(arr)
        params = dict(model.params)
        params["emitter"] = em._replace(**change)
        model = dataclasses.replace(model, params=params)
    st = model.static["adex"]
    assert not np.any(np.asarray(st["pre"]) == np.asarray(st["post"])), "autapse"
    return model


def run_net(model, *, dur_ms, seed, targets, fraction, weight_nS, rate_hz, dt_ms=0.1):
    """Kick for 50 ms, then free; returns the boolean raster."""
    from jaxfne._construct_adex import adex_kernel_args
    from jaxfne.emitters_adex import simulate_adex

    drive = {"n_sources": 1, "rate_hz": float(rate_hz), "weight_nS": float(weight_nS),
             "mechanism": "ampa", "target_cell_types": list(targets), "delay_ms": 0.1,
             "seed": int(seed), "t_start_ms": 0.0, "t_stop_ms": 50.0}
    sim = jtfne.Simulation(duration_ms=dur_ms, dt_ms=dt_ms, poisson_drive=drive)
    kwargs = adex_kernel_args(model, dt_ms, dtype=sim.resolved_runtime.actual_dtype)
    out = simulate_adex(**kwargs, **subset_drive_kwargs(model, sim, fraction),
                        n_steps=sim.n_steps, dt_ms=dt_ms, record_v=False)
    return np.asarray(out["spikes"])


def score_fig2(seed, *, g=(30.0, 30.0), dt_ms=0.1, rate_hz=300.0, kick_nS=None,
               fraction=0.5, targets=("E",), cells=None, dur_ms=5000.0):
    model = build_thalamus(4, 1.0, 1.0, g, seed, cells=cells)
    sp = run_net(model, dur_ms=dur_ms, seed=seed, targets=targets, fraction=fraction,
                 weight_nS=g[0] if kick_nS is None else kick_nS, rate_hz=rate_hz, dt_ms=dt_ms)
    labels = np.array(model.params["emitter"].labels)
    win = sp[int(round((dur_ms - 3000.0) / dt_ms)):]
    rates = win.sum(axis=0) / 3.0
    re_rate = float(rates[labels == "PV"].mean())
    tc_rate = float(rates[labels == "E"].mean())
    cvs = []
    for i in np.flatnonzero(labels == "PV"):
        isi = np.diff(np.flatnonzero(win[:, i]))
        cvs.append(float(isi.std() / isi.mean()) if isi.size >= 2 else math.inf)
    ratio = tc_rate / re_rate if re_rate > 0 else None
    checks = {"F2a alive": bool(sp[-int(round(500.0 / dt_ms)):].any()),
              "F2b RE rate 9.0-13.2 Hz": 9.0 <= re_rate <= 13.2,
              "F2c TC/RE 0.45-0.55": ratio is not None and 0.45 <= ratio <= 0.55,
              "F2d RE ISI CV < 0.05": max(cvs) < 0.05}
    return {"seed": seed, "re_hz": re_rate, "tc_hz": tc_rate, "ratio": ratio,
            "re_isi_cv": None if not np.isfinite(max(cvs)) else max(cvs),
            "checks": checks, "pass": all(checks.values())}


def thalamus_p(n, reading):
    """(p TC->RE, p RE->*) under the three readings of the prereg."""
    if reading == "caption":
        return 0.02, 0.08
    if reading == "rescaled":
        return min(1.0, 0.02 * 100 / n), min(1.0, 0.08 * 100 / n)
    if reading == "counts":  # Table 1 afferents: 2 (TC->RE), 8 (RE->*)
        return min(1.0, 2 / (n / 2)), min(1.0, 8 / (n / 2))
    raise ValueError(reading)


def score_thalamus(n, seed, *, reading="caption", g=(6.0, 67.0), dt_ms=0.1, rate_hz=300.0,
                   fraction=0.1, kick_nS=6.0, sampling="bernoulli", cells=None,
                   dur_ms=60000.0):
    p_tc_re, p_re = thalamus_p(n, reading)
    model = build_thalamus(n, p_tc_re, p_re, g, seed, sampling=sampling, cells=cells)
    sp = run_net(model, dur_ms=dur_ms, seed=seed, targets=("E", "PV"), fraction=fraction,
                 weight_nS=kick_nS, rate_hz=rate_hz, dt_ms=dt_ms)
    labels = np.array(model.params["emitter"].labels)
    win = sp[int(round((dur_ms - 10000.0) / dt_ms)):]
    alive = bool(win[-int(round(1000.0 / dt_ms)):].any())
    cv = float(cv_isi(win, dt_ms))
    cc = float(pairwise_cc_binned_disjoint(win, dt_ms))
    y_cv, y_cc = PRINTED[n]
    ok_cv = alive and math.isfinite(cv) and cv > 1 and abs(cv - y_cv) <= 0.15 * y_cv
    ok_cc = alive and math.isfinite(cc) and cc < 0.1 and abs(cc - y_cc) <= 0.015
    rates = win.sum(axis=0) / 10.0
    return {"seed": seed, "n": n, "n_edges": int(model.static["adex"]["pre"].shape[0]),
            "last_spike_s": float(np.flatnonzero(sp.any(axis=1))[-1] * dt_ms / 1000.0)
            if sp.any() else 0.0,
            "alive": alive, "cv": cv if math.isfinite(cv) else None,
            "cc": cc if math.isfinite(cc) else None,
            "tc_hz": float(rates[labels == "E"].mean()),
            "re_hz": float(rates[labels == "PV"].mean()),
            "pass_cv": bool(ok_cv), "pass_cc": bool(ok_cc),
            "pass": bool(alive and ok_cv and ok_cc)}


def net_verdict(rows):
    if sum(r["pass"] for r in rows) >= 4:
        return "PASS"
    alive = sum(r.get("alive", r.get("checks", {}).get("F2a alive", False)) for r in rows)
    return "PARTIAL" if alive >= 4 else "FAIL"


def cmd_fig2():
    res = {"scored": [score_fig2(s) for s in NET_SEEDS]}
    res["verdict"] = net_verdict(res["scored"])
    res["controls"] = {
        "K4 TC a = 0": [score_fig2(s, cells={"E": {"a_nS": 0.0}}) for s in NET_SEEDS],
        "K5 gi = 0": [score_fig2(s, g=(30.0, 0.0), kick_nS=30.0) for s in NET_SEEDS],
    }
    variants = {
        "dt=0.025": {"dt_ms": 0.025}, "kick 200 Hz": {"rate_hz": 200.0},
        "kick 400 Hz": {"rate_hz": 400.0}, "kick 6 nS": {"kick_nS": 6.0},
        "kick both TC": {"fraction": 1.0}, "kick one RE": {"targets": ("PV",)},
        "g=25": {"g": (25.0, 25.0)}, "g=35": {"g": (35.0, 35.0)},
        "g=60": {"g": (60.0, 60.0)},
        "Vpeak=-37.5": {"cells": {c: {"Vpeak_mV": -37.5} for c in ("E", "PV")}},
        "RE as printed": {"cells": {"PV": {"a_nS": 30.0, "b_pA": 80.0}}},
        "duration 20 s": {"dur_ms": 20000.0},
    }
    res["sensitivity"] = {k: [score_fig2(s, **v) for s in NET_SEEDS]
                          for k, v in variants.items()}
    return res


def cmd_fig34(cache):
    """All Fig. 3/4 runs; each finished run is appended to ``cache`` (restartable)."""
    res = {"scored": {}, "readings": {}, "controls": {}, "sensitivity": {}}
    done = {}
    if cache.exists():
        done = dict(json.loads(line) for line in cache.read_text().splitlines() if line)

    def five(tag, n, **kw):
        rows = []
        for s in NET_SEEDS:
            key = "%s|%d|%d" % (tag, n, s)
            if key not in done:
                done[key] = score_thalamus(n, s, **kw)
                with cache.open("a") as f:
                    f.write(json.dumps([key, done[key]]) + "\n")
                print(key, done[key]["last_spike_s"], done[key]["pass"], flush=True)
            rows.append(done[key])
        return rows

    for n in PRINTED:
        for reading in ("caption", "rescaled", "counts"):
            rows = five("scored " + reading, n, reading=reading)
            key = "scored" if reading == "caption" else "readings"
            name = str(n) if reading == "caption" else "%s N=%d" % (reading, n)
            res[key][name] = {"verdict": net_verdict(rows), "rows": rows}
    for n in PRINTED:
        for reading in ("caption", "rescaled", "counts"):
            tag = "%s N=%d" % (reading, n)
            for label, g in (("K6 gi = 0, ", (6.0, 0.0)), ("K7 ge = 0, ", (0.0, 67.0))):
                res["controls"][label + tag] = five(label + reading, n, reading=reading, g=g)
    print("controls done", flush=True)
    variants = {
        "dt=0.025": {"dt_ms": 0.025}, "kick 200 Hz": {"rate_hz": 200.0},
        "kick 400 Hz": {"rate_hz": 400.0}, "kick 2%": {"fraction": 0.02},
        "kick 50%": {"fraction": 0.5}, "kick 100%": {"fraction": 1.0},
        "kick 30 nS": {"kick_nS": 30.0}, "density sampling": {"sampling": "density"},
        "Vpeak=-37.5": {"cells": {c: {"Vpeak_mV": -37.5} for c in ("E", "PV")}},
        "RE as printed": {"cells": {"PV": {"a_nS": 30.0, "b_pA": 80.0}}},
    }
    for label, kw in variants.items():
        for n in PRINTED:
            for reading in ("caption", "rescaled", "counts"):
                res["sensitivity"]["%s, %s N=%d" % (label, reading, n)] = five(
                    "%s %s" % (label, reading), n, reading=reading, **kw)
        print(label, "done", flush=True)
    return res


# --------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("digitize", "fig1", "fig2", "fig34"))
    ap.add_argument("--svg-p2", help="digitize: SVG of preprint page 2")
    ap.add_argument("--svg-p5", help="digitize: SVG of preprint page 5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    lane_kit.refuse_scored_dir(args.out)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "digitize":
        data = {"source": "arXiv:0809.0654v4, vector traces of Figs. 1 and 2",
                "fig1": digitize_fig1(args.svg_p2), "fig2": digitize_fig2(args.svg_p5)}
        FIG1_JSON.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print(json.dumps(data, sort_keys=True))
        return
    if args.command == "fig1":
        res = cmd_fig1(json.loads(FIG1_JSON.read_text())["fig1"])
    else:
        res = cmd_fig2() if args.command == "fig2" else cmd_fig34(out / "fig34_runs.jsonl")
    res["git_sha"] = lane_kit.git_sha(_ROOT)
    res["jax"] = jax.__version__
    path = out / (args.command + ".json")
    path.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
