"""Unscored, post hoc probes of RESULT_RZ_step.md, written after an outside review. No verdict changes.

    python probe_rz_step.py --out <new probe.json>

float64 NumPy, forward Euler, sharing no code with the runner: own schedule and classes. Two update
orders: ``simultaneous`` (the kernel's: u reads the old v) and ``u_after_v`` (the paper's listings:
u reads the new v). Positive control: ``simultaneous`` at dt 0.1 against the receipt's classes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RECEIPT = Path(__file__).resolve().parents[1] / "rz_step_receipt.json"
A, B, C, D = 0.1, 0.26, -65.0, 2.0
I_HOPF = 0.2625
F_STEP = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
G_PULSE = (0.25, 0.5, 1, 2, 4, 8, 16, 32)
LEAD, ON, WIDTH, TOTAL = 18.7, 111.0, 5.1, 1200.0
DRAWN_RATIO = 0.5  # pulse height over step height in the drawn I(t), 600 ppi: 25 px and 51.5 px


def rest_v(i0):
    return (-(5.0 - B) - np.sqrt((5.0 - B) ** 2 - 0.16 * (140.0 + i0))) / 0.08


def period(i0):
    jac = [[0.08 * rest_v(i0) + 5.0, -1.0], [A * B, -A]]
    return 2.0 * np.pi / abs(np.linalg.eigvals(jac)[0].imag)


def rows_of(ms, dt):
    return np.rint(np.asarray(ms) / dt).astype(int)


def run(cells, dt, order, n):
    """Spike rows of each cell; a cell is (I0, [(pulse onset row, amplitude), ...])."""
    m = len(cells)
    i0 = np.array([c[0] for c in cells], dtype=float)
    k = max(1, max(len(c[1]) for c in cells))
    on, amp = np.full((k, m), n), np.zeros((k, m))
    for j, (_, pulses) in enumerate(cells):
        for i, (onset, a) in enumerate(pulses):
            on[i, j], amp[i, j] = onset, a
    off, lead = on + int(rows_of(WIDTH, dt)), int(rows_of(LEAD, dt))
    v = np.full(m, rest_v(0.0))
    u = B * v
    spikes = [[] for _ in cells]
    for t in range(n):
        current = (i0 if t >= lead else 0.0) + (amp * ((t >= on) & (t < off))).sum(axis=0)
        v_next = v + dt * (0.04 * v * v + 5.0 * v + 140.0 - u + current)
        u = u + dt * A * (B * (v_next if order == "u_after_v" else v) - u)
        fired = v_next >= 30.0
        v = np.where(fired, C, v_next)
        u = np.where(fired, u + D, u)
        for j in np.flatnonzero(fired):
            spikes[j].append(t)
    return spikes


def cls(rows, onset, n, dt):
    if not rows:
        return "N"
    if rows[0] < onset:
        return "P"
    return "S" if len(rows) >= 3 and rows[-1] >= n - rows_of(200.0, dt) else "T"


def onsets(f, dt):
    return rows_of(LEAD + ON + np.arange(16) * period(f * I_HOPF) / 16, dt)


def first_pulse(pairs, dt, order):
    """{(f, pulse over I_HOPF): 16 classes} for the given (f, g) pairs."""
    n = int(rows_of(TOTAL, dt))
    cells = [(f * I_HOPF, [(int(o), g * I_HOPF)]) for f, g in pairs for o in onsets(f, dt)]
    spikes = run(cells, dt, order, n)
    codes = [cls(rows, c[1][0][0], n, dt) for rows, c in zip(spikes, cells)]
    return {p: "".join(codes[16 * i:16 * i + 16]) for i, p in enumerate(pairs)}


def step_alone(fs, dt, order):
    spikes = run([(f * I_HOPF, []) for f in fs], dt, order, int(rows_of(TOTAL, dt)))
    return {f: len(rows) for f, rows in zip(fs, spikes)}


def second_pulse(f, g, k, dt, order):
    """Off cells of the 256 second pulses (8 sizes, 2 signs, 16 phases) after first pulse (f, g, k)."""
    n = int(rows_of(TOTAL, dt))
    onset = int(onsets(f, dt)[k])
    first = (f * I_HOPF, [(onset, g * I_HOPF)])
    rows = run([first], dt, order, n)[0]
    if cls(rows, onset, n, dt) != "S":
        return {"first_pulse_class": cls(rows, onset, n, dt), "off": None, "cells": 0}
    anchor = next(r for r in rows if r >= onset + rows_of(500.0, dt))
    isi = float(np.median(np.diff([r for r in rows if r >= onset + rows_of(300.0, dt)])))
    cells = [(first[0], first[1] + [(anchor + int(round(k2 * isi / 16)), s * g2 * I_HOPF)])
             for s in (1, -1) for g2 in G_PULSE for k2 in range(16)]
    length = int(np.ceil(anchor + isi)) + int(rows_of(WIDTH + 1000.0, dt))
    off = sum(all(r <= c[1][1][0] + rows_of(200.0, dt) for r in spikes)
              for spikes, c in zip(run(cells, dt, order, length), cells))
    return {"first_pulse_class": "S", "off": int(off), "cells": len(cells)}


def grid(dt, order):
    pairs = [(f, g) for f in F_STEP for g in G_PULSE]
    codes = first_pulse(pairs, dt, order)
    quiet = step_alone(F_STEP, dt, order)
    s_pairs = [p for p in pairs if "S" in codes[p] and quiet[p[0]] == 0]
    return codes, {
        "switched_rows": {f"f={f} g={g}": codes[(f, g)].count("S") for f, g in s_pairs},
        "rows_with_both_S_and_N": [f"f={f} g={g}" for f, g in pairs
                                   if {"S", "N"} <= set(codes[(f, g)])],
        "smallest_pulse_over_step_that_switches": min((g / f for f, g in s_pairs), default=None),
        "row_f0.7_g1": codes[(0.7, 1)],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args(argv).out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))["runs"]["0.1"]["step_pulse"]
    result = {"status": "unscored post hoc probe", "drawn_pulse_over_step": DRAWN_RATIO}

    for dt, order in ((0.1, "simultaneous"), (0.05, "simultaneous"), (0.01, "simultaneous"),
                      (0.005, "simultaneous"), (0.1, "u_after_v"), (0.05, "u_after_v")):
        codes, summary = grid(dt, order)
        if (dt, order) == (0.1, "simultaneous"):
            summary["cells_differing_from_receipt"] = sum(
                a != b for (f, g), text in codes.items() for a, b in zip(text, receipt[str(f)][str(g)]))
        result[f"grid dt={dt} {order}"] = summary

    fine_f = tuple(round(0.50 + 0.01 * i, 2) for i in range(31))
    for dt in (0.1, 0.05, 0.01):
        codes = first_pulse([(f, DRAWN_RATIO * f) for f in fine_f], dt, "simultaneous")
        firing = [f for f, n in step_alone(fine_f, dt, "simultaneous").items() if n]
        result[f"drawn ratio dt={dt}"] = {
            "f": [fine_f[0], fine_f[-1]], "step_alone_fires_from_f": min(firing, default=None),
            "switched_onsets_by_f_where_step_alone_is_quiet": {
                str(f): [k for k, c in enumerate(text) if c == "S"]
                for (f, _), text in codes.items() if "S" in text and f not in firing}}

    result["switch_off_f0.7"] = {
        f"g={g} k={k} dt={dt}": second_pulse(0.7, g, k, dt, "simultaneous")
        for g, k in ((2, 0), (1, 12)) for dt in (0.01, 0.005)}
    result["switch_off_u_after_v_dt0.1"] = {
        f"f={f} g=2 k=0": second_pulse(f, 2, 0, 0.1, "u_after_v") for f in (0.6, 0.7)}

    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
