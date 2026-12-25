"""Scoring run of CRITERIA_MF45_v2.md (post hoc, draft): PLoS CB Figs. 4B, 5A, 5B.

Usage: python mf45/run_mf45_v2.py [--workers 4] [--parts 4b 5]   writes scores/mf45/v2_v3/score_v2_{4b,5}.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess

import numpy as np

import run_mf45 as V1

M = V1.M
FORMS = ("printed", "code")
AMP, WIDTH_S, WINDOW_S, TAIL_S, AFTER_S = 0.4, 0.040, 0.460, 0.100, 4.0
SEIZURE_HZ = 200.0  # 1 / T_ref
PHASE = {1: (0.51, 0.11), 4: (0.82, 0.04)}  # read onset phase and its reading error
F4_READING = {"E": (0.4, 1.6), "PV": (0.3, 1.35), "SOM": (2.7, 9.4)}  # min, max (Hz)


def base_params(ratio, tv):
    return M.params_with_ratio(ratio, {**M.PARAMS, "tv_form": tv})


def onset_time(base, phase, dt):
    """First E peak at or after 2.0 s of the unperturbed run, plus phase x period (s)."""
    nu = V1.integrate(lambda k: base, int(round(3.0 / dt)), dt, M.DEFAULT_START[:3], np.zeros(3), M.TAU_D)[0]
    e = nu[:, 0]
    seg = e[int(round(1.0 / dt)):]
    mid = 0.5 * (seg.min() + seg.max())
    peaks = np.flatnonzero((e[1:-1] > e[:-2]) & (e[1:-1] >= e[2:]) & (e[1:-1] > mid)) + 1
    used = peaks[(peaks * dt >= 1.0) & (peaks * dt <= 2.2)]
    if used.size < 2:
        raise ValueError("no oscillation before the pulse")
    period = float(np.mean(np.diff(used))) * dt
    first = float(peaks[peaks * dt >= 2.0][0]) * dt
    return first + phase * period, period


def pulse_run(job):
    ratio, tv, amp, phase, width, dt = job
    base = base_params(ratio, tv)
    onset, period = onset_time(base, phase, dt)
    k_on = int(round(onset / dt))
    k_off = k_on + int(round(width / dt))
    hot = V1.pulse_params(base, amp)
    nu = V1.integrate(lambda k: hot if k_on <= k < k_off else base, k_off + int(round(AFTER_S / dt)), dt,
                      M.DEFAULT_START[:3], np.zeros(3), M.TAU_D)[0]
    end = k_off + int(round(WINDOW_S / dt))
    window, tail = nu[k_on:end + 1], nu[end - int(round(TAIL_S / dt)):end + 1]
    names = ("E", "PV", "SOM")
    return {"ratio": ratio, "tv": tv, "A": amp, "phase": phase, "width_s": width, "dt_s": dt,
            "onset_s": onset, "period_ms": period * 1000.0,
            "peak_hz": {n: float(window[:, i].max()) for i, n in enumerate(names)},
            "window_end_hz": {n: float(nu[end, i]) for i, n in enumerate(names)},
            "tail_min_E_hz": float(tail[:, 0].min()),
            "seizure_like": bool(tail[:, 0].min() >= SEIZURE_HZ),
            "reaches_200": bool(window[:, 0].max() >= SEIZURE_HZ),
            "reaches_200_whole_run": bool(nu[:, 0].max() >= SEIZURE_HZ),
            "last1s_mean_E_hz": float(nu[-int(round(1.0 / dt)):, 0].mean())}


def jobs_4b():
    jobs = {}
    for tv in FORMS:
        for ratio, (ph, err) in PHASE.items():
            key = "%s_ratio%d" % (tv, ratio)
            read = (ratio, tv, AMP, ph, WIDTH_S, 1e-4)
            jobs[key + "/read"] = read
            jobs[key + "/phase_lo"] = (ratio, tv, AMP, round(ph - err, 2), WIDTH_S, 1e-4)
            jobs[key + "/phase_hi"] = (ratio, tv, AMP, round(ph + err, 2), WIDTH_S, 1e-4)
            jobs[key + "/A0"] = (ratio, tv, 0.0, ph, WIDTH_S, 1e-4)
            jobs[key + "/Aneg"] = (ratio, tv, -AMP, ph, WIDTH_S, 1e-4)
            for k in range(20):
                jobs[key + "/scan%02d" % k] = (ratio, tv, AMP, round(0.05 * k, 2), WIDTH_S, 1e-4)
            jobs[key + "/width35"] = (ratio, tv, AMP, ph, 0.035, 1e-4)
            jobs[key + "/width45"] = (ratio, tv, AMP, ph, 0.045, 1e-4)
            jobs[key + "/A0.39"] = (ratio, tv, 0.39, ph, WIDTH_S, 1e-4)
            jobs[key + "/A0.41"] = (ratio, tv, 0.41, ph, WIDTH_S, 1e-4)
            jobs[key + "/dt0.05"] = (ratio, tv, AMP, ph, WIDTH_S, 5e-5)
    return jobs


def harness_check():
    """At A = 0 the switching integrator equals simulate_meanfield (largest absolute difference, Hz)."""
    worst = 0.0
    for tv in FORMS:
        for ratio in PHASE:
            base = base_params(ratio, tv)
            hot = V1.pulse_params(base, 0.0)
            mine = V1.integrate(lambda k: hot if 100 <= k < 500 else base, 5000, 1e-4, M.DEFAULT_START[:3],
                                np.zeros(3), M.TAU_D)[0]
            worst = max(worst, float(np.abs(M.simulate_meanfield(0.5, params=base)[1] - mine).max()))
    return worst


def judge_4b(runs, tv):
    at = {r: [runs["%s_ratio%d/%s" % (tv, r, p)] for p in ("read", "phase_lo", "phase_hi")] for r in PHASE}
    p1 = [x["seizure_like"] for x in at[4]]
    p2 = [not x["reaches_200"] for x in at[1]]
    bottom = "pass" if all(p1) else ("partial" if p1[0] else "fail")
    middle = "fail" if not all(p2) else ("pass" if bottom == "pass" else "partial")
    controls = [runs["%s_ratio%d/%s" % (tv, r, c)] for r in PHASE for c in ("A0", "Aneg")]
    scan = {"ratio%d" % r: [runs["%s_ratio%d/scan%02d" % (tv, r, k)] for k in range(20)] for r in PHASE}
    return {"P1_read_lo_hi": p1, "P2_read_lo_hi": p2, "bottom_4B": bottom, "middle_4B": middle,
            "controls_stay_below_200": not any(c["reaches_200_whole_run"] for c in controls),
            "scan_phases_seizure_like": {k: sum(x["seizure_like"] for x in v) for k, v in scan.items()},
            "scan_phases_still_above_200_after_4s": {
                k: sum(x["last1s_mean_E_hz"] >= SEIZURE_HZ for x in v) for k, v in scan.items()}}


def point_job(job):
    tv, coupling, g = job
    p = V1.reduced_params(tv=tv)
    return tv, coupling, g, V1.reduced_point(M.params_with_coupling(coupling, g, p))


def extrema(tv, dt=1e-4):
    """Min and max of E, PV, SOM over the last 4 s of the 0 nS reduced system."""
    p = V1.reduced_params(tv=tv)
    nu = V1.integrate(lambda k: p, int(round(8.0 / dt)), dt, M.DEFAULT_START[:3], np.zeros(3), 0.0)[0]
    tail = nu[nu.shape[0] // 2:]
    return {n: (float(tail[:, i].min()), float(tail[:, i].max())) for i, n in enumerate(("E", "PV", "SOM"))}


def judge_5b(tv, points):
    top = V1.reduced_point(V1.reduced_params(tv=tv))
    null = V1.reduced_point(V1.reduced_params(tv=tv, drive=0.0))
    sweeps = {c: [{"g": g, **r} for t, cc, g, r in points if t == tv and cc == c] for c in ("PVSOM", "SOMSOM")}
    judged = {c: V1.judge_sweep(rows) for c, rows in sweeps.items()}
    ext = extrema(tv)
    pv, som = judged["PVSOM"]["first_stable_ns"], judged["SOMSOM"]["first_stable_ns"]
    criteria = dict(V1.top_criteria(top))
    for tag, c in (("L", "PVSOM"), ("R", "SOMSOM")):
        criteria[tag + "1"] = judged[c]["oscillating_at_0"]
        criteria[tag + "2"] = bool(judged[c]["oscillating_at_0"] and judged[c]["A1_amplitude_not_rising"])
        criteria[tag + "3"] = judged[c]["A2_transition"] and judged[c]["oscillating_at_0"]
    criteria["F1"] = bool(abs(top["freq_hz"] - 33.5) <= 1.0)
    criteria["F2"] = pv is not None and abs(pv - 3.0) <= 0.1 + 1e-9
    criteria["F3"] = som is not None and abs(som - 0.3) <= 0.1 + 1e-9
    criteria["F4"] = bool(all(abs(ext[n][i] - F4_READING[n][i]) <= 0.3 for n in F4_READING for i in (0, 1)))
    return {"criteria": criteria, "reproduces_printed_figure": all(criteria["F%d" % i] for i in range(1, 5)),
            "must_fail_drive0_oscillates": null["oscillating"], "top": top, "extrema_hz": ext,
            "sweeps": judged, "points": sweeps}


def judge_5a():
    stored = V1.fig5a_posthoc()
    out = {}
    for tv in FORMS:
        pv, som = stored[tv]["PVSOM"]["first_stable_ns"], stored[tv]["SOMSOM"]["first_stable_ns"]
        out[tv] = {"receipt": stored[tv]["receipt"], "first_stable_ns": {"PVSOM": pv, "SOMSOM": som},
                   "G1": abs(pv - 0.75) <= 0.1 + 1e-9, "G2": abs(som - 1.72) <= 0.1 + 1e-9}
    return out


def main(workers, parts):
    sha = subprocess.run(["git", "-C", str(V1._HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    meta = {"git_sha": sha, "criteria": "CRITERIA_MF45_v2.md", "owner_signed": False, "post_hoc": True}
    with mp.get_context("spawn").Pool(workers) as pool:
        if "4b" in parts:
            harness = harness_check()
            assert harness < 1e-9, "harness check failed: %g Hz" % harness
            jobs = jobs_4b()
            runs = dict(zip(jobs, pool.map(pulse_run, list(jobs.values()), chunksize=1)))
            judged = {tv: judge_4b(runs, tv) for tv in FORMS}
            (V1._OUT / "v2_v3" / "score_v2_4b.json").write_text(json.dumps(
                {**meta, "harness_max_abs_diff_hz": harness, "judged": judged, "runs": runs}, indent=1) + "\n")
            print("4B done", flush=True)
        if "5" in parts:
            points = pool.map(point_job, [(tv, c, g) for tv in FORMS for c in ("PVSOM", "SOMSOM")
                                          for g in V1.G_GRID], chunksize=1)
            (V1._OUT / "v2_v3" / "score_v2_5.json").write_text(json.dumps(
                {**meta, "fig5a": judge_5a(), "fig5b": {tv: judge_5b(tv, points) for tv in FORMS}},
                indent=1) + "\n")
            print("5 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--parts", nargs="+", choices=("4b", "5"), default=("4b", "5"))
    a = ap.parse_args()
    main(a.workers, a.parts)
