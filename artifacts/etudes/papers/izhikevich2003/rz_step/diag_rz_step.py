"""Unscored diagnostic, written after the verdict: a float64 NumPy check of the RZ receipt.

    python diag_rz_step.py --out <new diag.json>

Own forward-Euler loop (the kernel's update order), at dt 0.1 and 0.01 ms. It changes no verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # repo root, before any jaxfne import
import run_rz_step as rz  # noqa: E402

RECEIPT = rz.HERE / "rz_step_receipt.json"


def simulate(schedules, dt):
    """float64 twin of ``rz.simulate``: (spike rows per cell, v of shape (steps, cells))."""
    s = np.stack(schedules, axis=1)
    n, m = s.shape
    v = np.full(m, rz.rest_state(0.0)[0])
    u = rz.B * v
    volts, fired = np.empty((n, m)), np.zeros((n, m), dtype=bool)
    for t in range(n):
        v_next = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u + s[t])
        u_next = u + dt * rz.A * (rz.B * v - u)
        fired[t] = v_next >= 30.0
        v = np.where(fired[t], rz.C, v_next)
        u = np.where(fired[t], u_next + rz.D, u_next)
        volts[t] = v
    return [np.flatnonzero(fired[:, i]).tolist() for i in range(m)], volts


def compare(a, b):
    return sum(x != y for x, y in zip(a, b))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args(argv).out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))
    kernel = receipt["runs"]["0.1"]
    rz.simulate = simulate  # first_pulse_runs and second_pulse_runs then use the float64 loop

    result = {"status": "unscored diagnostic", "receipt_code_sha": receipt["code_sha"], "runs": {}}
    for dt in (0.1, 0.01):
        first = rz.first_pulse_runs(dt)
        anchors, lost = {}, {}
        for f, e in kernel["second_pulse"].items():
            g, k = e["first_pulse"]["g"], e["first_pulse"]["k"]
            code = first["step_pulse"][f][str(g)][k]
            if code == "S":
                anchors[float(f)] = (g, k)
            else:
                lost[f] = {"g": g, "k": k, "class_here": code}
        second = rz.second_pulse_runs(first, anchors, dt)
        cells = [(f, g) for f in first["step_pulse"] for g in first["step_pulse"][f]]
        result["runs"][str(dt)] = {
            "anchor_cells_not_switched_here": lost,
            "differing_cells": [f"f={f} g={g} k={k}: {first['step_pulse'][f][g][k]} "
                                f"(receipt {kernel['step_pulse'][f][g][k]})"
                                for f, g in cells for k in range(rz.PHASES)
                                if first["step_pulse"][f][g][k] != kernel["step_pulse"][f][g][k]],
            "first_pulse_cells_differing_from_receipt_dt_0.1": sum(
                compare(first["step_pulse"][f][g], kernel["step_pulse"][f][g]) for f, g in cells),
            "first_pulse_cells": 16 * len(cells),
            "switched_cells_by_f": {f: "".join(by_g.values()).count("S")
                                    for f, by_g in first["step_pulse"].items()},
            "no_step_switched": "".join(first["no_step"].values()).count("S"),
            "second_pulse_cells_differing_from_receipt_dt_0.1": sum(
                compare(codes, kernel["second_pulse"][f]["cells"][key])
                for f, e in second.items() for key, codes in e["cells"].items()),
            "second_pulse_off": sum(codes.count("O") for e in second.values()
                                    for codes in e["cells"].values()),
            "no_pulse": {f: {key: c[key] for key in
                             ("n_spikes", "n_maxima", "first_two_maxima_mv", "damped")}
                         for f, c in first["no_pulse"].items()},
        }
        n = rz.row(rz.TOTAL_MS, dt)
        _, v = simulate([rz.schedule(n, dt, f * rz.I_HOPF, []) for f in rz.F_STEP], dt)
        late = np.ptp(v[n - rz.row(200.0, dt):], axis=0)
        result["runs"][str(dt)]["late_peak_to_peak_mv"] = {
            str(f): float(x) for f, x in zip(rz.F_STEP, late)}
    result["c8_maxima_on_a_two_sample_crest"] = rz.izh.c8_maxima([0.0, 1.0, 1.0, 0.0], 0)
    result["c8_maxima_on_a_one_sample_crest"] = rz.izh.c8_maxima([0.0, 1.0, 0.0], 0)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
