"""Contest score and strict score (SPEC.md, section 6) of one genome at one depth.

usage: strict.py GENOME --depth D --seeds 1 2 3 --out OUT.json     GENOME is a name in genomes/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import trained as tr  # noqa: E402
from stage1 import say, watch  # noqa: E402

Z = 1.645  # one-sided 95 %
D_PRIME = 1.0  # SPEC.md, section 15


def recall(p: dict) -> dict:
    """B and D minus the mean of the sham trials, the sd of their difference per cue and the variance of its mean (sham trials included)."""
    b, d, s = np.array(p["A"])[:, 1], np.array(p["C"])[:, 3], np.array(p["sham"])
    vb, vd = b.var(ddof=1), d.var(ddof=1)
    B, D = float(b.mean() - s[:, 1].mean()), float(d.mean() - s[:, 3].mean())
    return {"B": B, "D": D, "difference": B - D, "sd_per_cue": float(np.sqrt(vb + vd)),
            "variance_of_mean": float(vb / len(b) + vd / len(d) + (s[:, 1] - s[:, 3]).var(ddof=1) / len(s))}


def strict(before: dict, after: dict, sd: float, contest: dict) -> dict:
    """The six limits of SPEC.md, sections 6 and 15."""
    x, y = recall(before), recall(after)
    gain = y["difference"] - x["difference"]
    low = gain - Z * np.sqrt(x["variance_of_mean"] + y["variance_of_mean"])
    d_prime = y["difference"] / max(y["sd_per_cue"], 1e-9)
    ok = {"recall": y["B"] >= 2 and y["B"] >= 3 * x["B"], "specific": abs(y["D"]) <= y["B"] / 3, "learned": bool(low > 0), "d_prime": bool(d_prime >= D_PRIME),
          "quiet": sd <= y["B"] / 3, "alive_and_calm": contest["ok"]["alive"] and contest["ok"]["calm"]}
    return {"before": x, "after": y, "gain": gain, "gain_lower_bound": float(low), "d_prime": float(d_prime), "sd_hz": sd, "ok": {k: bool(v) for k, v in ok.items()}, "passed": all(map(bool, ok.values()))}


def score(bench, g, seed: int, schedule: int) -> dict:
    lab, naive, st = tr.train(bench, g, seed)
    contest = tr.contest_score(bench, lab, naive, st)
    before, after = (tr.probe(lab, s, schedule + seed, extra=0) for s in (naive, st))
    del naive
    free = watch(tr.frozen_lab(bench, lab), tr.copy(st))
    r = {"seed": seed, "depth": g.d, "cells": lab.sim.net.n_cells, "synapses": lab.sim.net.n_synapses, "bytes": tr.byte_table(lab, st), "contest": contest, "contest_passed": all(contest["ok"].values()),
         "probe_before": before, "probe_after": after, "strict": strict(before, after, free["sd_hz"], contest), "free": free, "lost": lab.lost, "finite": bool(lab.finite)}
    s = r["strict"]
    say(f"{'PASS' if s['passed'] else 'fail'} d {g.d} seed {seed}: B {s['after']['B']:.2f} (before {s['before']['B']:.2f}), D {s['after']['D']:.2f}, d' {s['d_prime']:.2f}, sd {s['sd_hz']:.2f} Hz, "
        f"gain at least {s['gain_lower_bound']:.2f}, failed {[k for k, v in s['ok'].items() if not v]}; contest {'PASS' if r['contest_passed'] else 'fail'} "
        f"B {contest['B_after']:.2f}, D {contest['D_after']:.2f}, t {contest['t']:.1f}; peak {free['peak_hz']:.2f}/{free['peak_hz_section_13']:.2f} Hz, E {free['rate_E']:.2f}, PV {free['rate_I']:.2f}; lost {r['lost'] + free['lost']}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("genome")
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--schedule", type=int, default=3000, help="the schedule of the cues has the seed SCHEDULE + network seed")
    ap.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tr.SHARE = a.share
    bench, g = tr.load_bench(), tr.genome(a.genome).with_depth(a.depth)
    git = lambda *x: subprocess.run(["git", "-C", str(tr.HERE), *x], capture_output=True, text=True, check=True).stdout.strip()
    text = bench.canonical(tr.genome(a.genome))
    head = {"genome": a.genome, "canonical": text, "genome_bytes": len(text.encode()), "depth": a.depth, "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
            "share": a.share, "schedule": a.schedule, "sha256": {f: hashlib.sha256((tr.HERE / f).read_bytes()).hexdigest() for f in ("trained.py", "stage1.py", "strict.py")}}
    say(a.genome, head["genome_bytes"], "bytes")
    rows = []
    for seed in a.seeds:
        rows.append(score(bench, g, seed, a.schedule))
        a.out.write_text(json.dumps({**head, "rows": rows}) + "\n")
    assert all(r["finite"] and r["free"]["finite"] and not r["lost"] + r["free"]["lost"] for r in rows), "lost spikes or a voltage that is not finite: repeat with a larger --share"


if __name__ == "__main__":
    main()
