"""Scoring run of CRITERIA_MF45_v3.md (post hoc, draft): PLoS CB Fig. 5A from the committed sweep receipts.

Usage: python mf45/run_mf45_v3.py   writes scores/mf45/v2_v3/score_v3_5a.json (no simulation)
"""
from __future__ import annotations

import hashlib
import json
import subprocess

import run_mf45 as V1

FORMS = ("printed", "code")
PANEL = {"PVSOM": "5A_left", "SOMSOM": "5A_right"}
G_END = {"PVSOM": 0.75, "SOMSOM": 1.72}  # version 2 reading (nS)
FIXED_G = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
FIXED = {"PVSOM": (1.04, 1.19, 1.36, 1.48, 1.50, 1.50), "SOMSOM": (1.04, 1.10, 1.15, 1.18, 1.21, 1.24)}
CYCLE = {  # g (nS): max r_E, min r_E, frequency (Hz)
    "PVSOM": {0.0: (1.82, 0.80, 35.1), 0.3: (1.67, 0.88, 37.3), 0.5: (1.54, 0.96, 38.9)},
    "SOMSOM": {0.0: (1.82, 0.80, 35.1), 0.5: (1.62, 0.90, 40.5), 1.0: (1.46, 0.98, 45.1), 1.5: (1.30, 1.07, 49.1)},
}
TOL_END_NS, TOL_RATE_HZ, TOL_FREQ_HZ, RESIDUAL_MAX = 0.1, 0.05, 1.0, 1e-6
EPS = 1e-9


def curves(rows, reading):
    """H, E, F of one sweep (rows by g) against one panel's readings."""
    at = {round(x["g_ns"], 1): x for x in rows}
    fixed = [{"g": g, "port": at[g]["fixed_E_hz"], "figure": v, "residual": at[g]["fixed_point_residual_max"]}
             for g, v in zip(FIXED_G, FIXED[reading])]
    cycle = [{"g": g, "oscillating": not at[g]["stable"] and at[g]["freq_hz"] > 0,
              "port": [at[g]["max_E_hz"], at[g]["min_E_hz"], at[g]["freq_hz"]], "figure": list(v)}
             for g, v in CYCLE[reading].items()]
    h = max(abs(p["port"] - p["figure"]) for p in fixed)
    on = [p for p in cycle if p["oscillating"]]  # a deviation is defined at oscillating points only
    e = max(abs(p["port"][i] - p["figure"][i]) for p in on for i in (0, 1))
    f = max(abs(p["port"][2] - p["figure"][2]) for p in on)
    osc = len(on) == len(cycle)
    return {"H": bool(h <= TOL_RATE_HZ + EPS and all(p["residual"] < RESIDUAL_MAX for p in fixed)),
            "E": bool(osc and e <= TOL_RATE_HZ + EPS), "F": bool(osc and f <= TOL_FREQ_HZ + EPS),
            "max_dev": {"H_hz": h, "E_hz": e, "F_hz": f}, "fixed": fixed, "cycle": cycle}


def judge(stored, data):
    """Verdict per panel for one T_v form; stored is V1.fig5a_posthoc()[tv], data its sweep receipt."""
    out = {}
    for c, panel in PANEL.items():
        other = next(o for o in PANEL if o != c)
        text = {"A1": stored[c]["A1_amplitude_not_rising"], "A2": stored[c]["A2_transition"], "A3": stored["A3"]}
        end = stored[c]["first_stable_ns"]
        g_ok = end is not None and abs(end - G_END[c]) <= TOL_END_NS + EPS
        got = curves(data[c]["results"], c)
        if not (all(text.values()) and g_ok):
            verdict = "fail"
        else:
            verdict = "pass" if got["H"] and got["E"] and got["F"] else "partial"
        out[panel] = {"verdict": verdict, **text, "G": bool(g_ok), "first_stable_ns": end, **got,
                      "must_fail_other_panel_H": curves(data[c]["results"], other)["H"]}
    return out


def main():
    sha = subprocess.run(["git", "-C", str(V1._HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    stored = V1.fig5a_posthoc()
    out = {"git_sha": sha, "criteria": "CRITERIA_MF45_v3.md", "owner_signed": False, "post_hoc": True}
    for tv in FORMS:
        raw = (V1._OUT / stored[tv]["receipt"]).read_bytes()
        out[tv] = {"receipt": stored[tv]["receipt"], "receipt_sha256": hashlib.sha256(raw).hexdigest(),
                   "panels": judge(stored[tv], json.loads(raw))}
        for panel, p in out[tv]["panels"].items():
            assert not p["must_fail_other_panel_H"], "control passed: %s %s" % (tv, panel)
            print(tv, panel, p["verdict"], " ".join("%s=%d" % (k, p[k]) for k in ("A1", "A2", "A3", "G", "H", "E", "F")),
                  "max_dev", {k: round(v, 4) for k, v in p["max_dev"].items()})
    (V1._OUT / "v2_v3" / "score_v3_5a.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
