"""Fig. 2 RZ under the drawn step-plus-pulse input (PREREG_RZ_step.md, draft, not owner-signed).

    python run_rz_step.py --out <new receipt.json>

Refuses to overwrite a receipt, or to run on a tree that differs from HEAD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
CRITERIA = HERE / "PREREG_RZ_step.md"
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # repo root, before any jaxfne import
sys.path.insert(0, str(HERE.parent))
import izh_analysis as izh  # noqa: E402

A, B, C, D = 0.1, 0.26, -65.0, 2.0
V_HOPF = (A - 5.0) / 0.08
I_HOPF = -(0.04 * V_HOPF * V_HOPF + (5.0 - B) * V_HOPF + 140.0)
F_STEP = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)  # I0 = f * I_HOPF
G_PULSE = (0.25, 0.5, 1, 2, 4, 8, 16, 32)                      # dI = g * I_HOPF
PHASES = 16
LEAD_MS, PULSE_ON_MS, PULSE_MS, DRAWN_MS = 18.7, 111.0, 5.1, 98.7  # read from the drawn I(t)
TOTAL_MS = 1200.0
LITERAL_I = 10.0
DTS = (0.1, 0.05)
BATCH = 256


def row(ms, dt):
    return int(round(ms / dt))


def rest_state(i0):
    """(v*, damped period in ms) of the stable rest state at constant current ``i0``."""
    v = (-(5.0 - B) - math.sqrt((5.0 - B) ** 2 - 0.16 * (140.0 + i0))) / 0.08
    tr = 0.08 * v + 5.0 - A
    det = A * (B - 0.08 * v - 5.0)
    return v, 2.0 * math.pi / math.sqrt(det - tr * tr / 4.0)


def schedule(n_steps, dt, i0, pulses):
    """Zero, then the step ``i0`` from the lead-in end, plus each (onset row, amplitude) pulse."""
    s = np.zeros(n_steps)
    s[row(LEAD_MS, dt):] = i0
    for onset, amplitude in pulses:
        s[onset:onset + row(PULSE_MS, dt)] += amplitude
    return s


def simulate(schedules, dt):
    """Unconnected RZ cells, one per schedule: (spike rows per cell, v of shape (steps, cells))."""
    import jax
    import jax.numpy as jnp

    from jaxfne.emitters import IzhikevichParams, simulate_eig_izhikevich

    n_steps = len(schedules[0])
    vstar = rest_state(0.0)[0]

    def full(x):
        return jnp.full((BATCH,), x, dtype=jnp.float32)

    params = IzhikevichParams(
        a=full(A), b=full(B), c=full(C), d=full(D), drive=full(0.0), sign=full(1.0),
        W=jnp.zeros((BATCH, BATCH), dtype=jnp.float32), v0=full(vstar), u0=full(B * vstar),
        source_scale=full(1.0), labels=("RZ",) * BATCH)
    spikes, volts = [], []
    for start in range(0, len(schedules), BATCH):
        chunk = schedules[start:start + BATCH]
        drive = np.zeros((n_steps, BATCH), dtype=np.float32)
        drive[:, :len(chunk)] = np.stack(chunk, axis=1)
        v, s, _ = simulate_eig_izhikevich(
            params, n_steps, dt, jax.random.PRNGKey(0), dtype="float32",
            drive_schedule=jnp.asarray(drive), noise_scale=0.0)
        s = np.asarray(s)
        spikes += [np.flatnonzero(s[:, i]).tolist() for i in range(len(chunk))]
        volts.append(np.asarray(v[:, :len(chunk)]))
    return spikes, np.concatenate(volts, axis=1)


def classify(rows, onset, n_steps, dt):
    """P spike before the pulse, N none, S switched and still firing, T transient."""
    if not rows:
        return "N"
    if rows[0] < onset:
        return "P"
    return "S" if len(rows) >= 3 and rows[-1] >= n_steps - row(200.0, dt) else "T"


def is_off(rows, second_onset, dt):
    return all(r <= second_onset + row(200.0, dt) for r in rows)


def on_verdicts(coarse, fine, quiet_coarse, quiet_fine):
    """(Z2, Z3) from {f: {g: 16 classes}}; a cell counts when both steps agree."""
    z2 = z3 = False
    for f, by_g in coarse.items():
        for g, classes in by_g.items():
            agreed = {a for a, b in zip(classes, fine[f][g]) if a == b}
            z2 |= "S" in agreed and quiet_coarse[f] and quiet_fine[f]
            z3 |= {"S", "N"} <= agreed
    return bool(z2), bool(z3)


def _pulse_grid(i0, dt):
    """(g, onset row) for every pulse size and phase at step current ``i0``."""
    period = rest_state(i0)[1]
    return [(g, row(LEAD_MS + PULSE_ON_MS + k * period / PHASES, dt))
            for g in G_PULSE for k in range(PHASES)]


def _by_g(codes):
    return {str(g): "".join(codes[i * PHASES:(i + 1) * PHASES]) for i, g in enumerate(G_PULSE)}


def first_pulse_runs(dt):
    """No-pulse, step-plus-pulse, no-step and literal-caption runs at one time step."""
    n = row(TOTAL_MS, dt)
    keys, schedules = [], []
    for f in F_STEP:
        keys.append(("quiet", f, None, None))
        schedules.append(schedule(n, dt, f * I_HOPF, []))
    for f in (0.0,) + F_STEP:  # f = 0 is the no-step control
        for g, onset in _pulse_grid(f * I_HOPF, dt):
            keys.append(("pulse", f, g, onset))
            schedules.append(schedule(n, dt, f * I_HOPF, [(onset, g * I_HOPF)]))
    keys.append(("literal", None, None, None))
    schedules.append(schedule(n, dt, LITERAL_I, []))
    spikes, v = simulate(schedules, dt)

    no_pulse, codes, rows_by_cell, literal = {}, {}, {}, {}
    for col, (kind, f, g, onset) in enumerate(keys):
        rows = spikes[col]
        if kind == "quiet":
            trace = np.asarray(v[:, col], dtype=float)
            peaks = izh.c8_maxima(trace, row(LEAD_MS, dt))
            late = izh.c8_maxima(trace, n - row(200.0, dt))
            v_star, period = rest_state(f * I_HOPF)
            no_pulse[str(f)] = {
                "I0": f * I_HOPF, "v_rest": v_star, "period_ms": period, "n_spikes": len(rows),
                "n_maxima": len(peaks), "first_two_maxima_mv": [float(trace[i]) for i in peaks[:2]],
                "damped": bool(not rows and len(peaks) >= 2 and trace[peaks[1]] < trace[peaks[0]]),
                "sustained": bool(not rows and len(late) >= 2)}
        elif kind == "pulse":
            codes.setdefault(str(f), []).append(classify(rows, onset, n, dt))
            rows_by_cell.setdefault((f, g), []).append((onset, rows))
        else:
            literal = {"I": LITERAL_I, "n_spikes": len(rows),
                       "first_spike_ms_after_step": rows[0] * dt - LEAD_MS if rows else None}
    cells = {f: _by_g(c) for f, c in codes.items()}
    no_step = cells.pop("0.0")
    return {"no_pulse": no_pulse, "step_pulse": cells, "no_step": no_step, "literal": literal,
            "_rows": rows_by_cell}


def anchor_cells(coarse, fine):
    """First (g, k) per f, g then k ascending, that is S at both steps."""
    out = {}
    for f in F_STEP:
        for g in G_PULSE:
            a, b = coarse["step_pulse"][str(f)][str(g)], fine["step_pulse"][str(f)][str(g)]
            hits = [k for k in range(PHASES) if a[k] == b[k] == "S"]
            if hits:
                out[f] = (g, hits[0])
                break
    return out


def second_pulse_runs(first, anchors, dt):
    """The second pulse at 16 phases of the interspike interval, both signs."""
    plans = {}
    for f, (g, k) in anchors.items():
        onset, rows = first["_rows"][(f, g)][k]
        anchor = next(r for r in rows if r >= onset + row(500.0, dt))
        isi = float(np.median(np.diff([r for r in rows if r >= onset + row(300.0, dt)])))
        plans[f] = (g, k, onset, anchor, isi)
    if not plans:
        return {}
    n = max(int(math.ceil(a + i)) for _, _, _, a, i in plans.values()) + row(PULSE_MS + 1000.0, dt)
    keys, schedules = [], []
    for f, (g, _k, onset, anchor, isi) in plans.items():
        for sign in (1, -1):
            for g2 in G_PULSE:
                for k2 in range(PHASES):
                    second = anchor + int(round(k2 * isi / PHASES))
                    keys.append((f, sign * g2, second))
                    schedules.append(schedule(n, dt, f * I_HOPF, [(onset, g * I_HOPF),
                                                                  (second, sign * g2 * I_HOPF)]))
    spikes, _ = simulate(schedules, dt)
    out = {}
    for (f, sg, second), rows in zip(keys, spikes):
        g, k, _onset, _anchor, isi = plans[f]
        entry = out.setdefault(str(f), {"first_pulse": {"g": g, "k": k}, "isi_ms": isi * dt,
                                        "n_steps": n, "cells": {}})
        entry["cells"].setdefault(f"{sg:+g}", []).append("O" if is_off(rows, second, dt) else ".")
    for entry in out.values():
        entry["cells"] = {key: "".join(v) for key, v in entry["cells"].items()}
    return out


def _drawn_window_counts(first, dt):
    """Histogram of spikes within DRAWN_MS of the pulse onset, over the S cells with a step."""
    hist = {}
    for (f, g), cells in first["_rows"].items():
        if f == 0.0:
            continue
        for (onset, rows), code in zip(cells, first["step_pulse"][str(f)][str(g)]):
            if code == "S":
                count = sum(onset <= r <= onset + row(DRAWN_MS, dt) for r in rows)
                hist[str(count)] = hist.get(str(count), 0) + 1
    return hist


def tree_is_dirty(status):
    """A tracked change anywhere, or an untracked file under rz_step/ or jaxfne/."""
    return any(not line.startswith("??") or "rz_step/" in line or "jaxfne/" in line
               for line in status.splitlines())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args(argv).out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    status = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain",
                             "--untracked-files=all"],
                            capture_output=True, text=True, check=True).stdout
    if tree_is_dirty(status):
        raise SystemExit("refusing to run: the tree differs from HEAD")
    code_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()

    import jax

    runs = {dt: first_pulse_runs(dt) for dt in DTS}
    coarse, fine = runs[DTS[0]], runs[DTS[1]]
    anchors = anchor_cells(coarse, fine)
    for dt in DTS:
        runs[dt]["second_pulse"] = second_pulse_runs(runs[dt], anchors, dt)
        runs[dt]["drawn_window_spike_counts"] = _drawn_window_counts(runs[dt], dt)

    quiet = [{f: c["n_spikes"] == 0 for f, c in r["no_pulse"].items()} for r in (coarse, fine)]
    z1 = any(coarse["no_pulse"][str(f)]["damped"] and fine["no_pulse"][str(f)]["damped"]
             for f in F_STEP)
    z2, z3 = on_verdicts(coarse["step_pulse"], fine["step_pulse"], *quiet)
    z4 = any(a == b == "O"
             for f, entry in coarse["second_pulse"].items()
             for key, codes in entry["cells"].items()
             for a, b in zip(codes, fine["second_pulse"][f]["cells"][key]))
    for r in runs.values():
        del r["_rows"]
    receipt = {
        "schema": "izhikevich2003.rz_step.v1",
        "criteria": "PREREG_RZ_step.md (draft, not owner-signed)",
        "criteria_sha256": hashlib.sha256(CRITERIA.read_bytes()).hexdigest(),
        "code_sha": code_sha,
        "kernel": "jaxfne.emitters.simulate_eig_izhikevich", "dtype": "float32",
        "backend": jax.devices()[0].platform, "jax": jax.__version__,
        "params": {"a": A, "b": B, "c": C, "d": D}, "I_hopf": I_HOPF, "v_hopf": V_HOPF,
        "times_ms": {"lead": LEAD_MS, "pulse_on_after_step": PULSE_ON_MS, "pulse": PULSE_MS,
                     "total": TOTAL_MS, "drawn_window": DRAWN_MS},
        "grid": {"f": F_STEP, "g": G_PULSE, "phases": PHASES},
        "runs": {str(dt): runs[dt] for dt in DTS},
        "verdicts": {"Z1_damped_subthreshold": z1, "Z2_switch_on_bistability": z2,
                     "Z3_timing_matters": z3, "Z4_switch_off": z4,
                     "figure_behaviour_Z1_and_Z2": z1 and z2},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt["verdicts"]))


if __name__ == "__main__":
    main()
