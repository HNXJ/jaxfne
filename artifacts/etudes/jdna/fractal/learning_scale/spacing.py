"""Test 5 (SPEC.md, section 19): the same frozen network probed with long and with short gaps between the cues, and an unpaired control.

usage: spacing.py --out OUT.json [--genome H] [--depth 12] [--seeds 1 2 3] [--unpaired 1 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import strict as sc
import trained as tr
from stage1 import say, watch

import jax.numpy as jnp

PAIRED, UNPAIRED = ("AB", "", "C", "", "D", ""), ("A", "", "B", "", "C", "", "D", "")
GAPS = {"long": (150, 170), "short": (10, 30)}  # units of 10 ms, end of a cue to the next onset, both ends included
BLOCKS, SETTLE, RING = 5, 40, 50  # settle and ring in windows of 50 ms


def plan(seed: int) -> dict:
    """Kinds and gaps of the 60 trials of both arms: one order, gaps of their own."""
    rng = np.random.default_rng(15000 + seed)
    order = [str(k) for _ in range(BLOCKS) for k in rng.permutation(["A", "C", ""] * 4)]
    draw = {"long": rng, "short": np.random.default_rng(16000 + seed)}
    return {arm: list(zip(order, draw[arm].integers(lo, hi + 1, len(order)).tolist())) for arm, (lo, hi) in GAPS.items()}


def probe(lab, st, trials, end=None) -> dict:
    """One continuous run. An answer is the E rate of a group in the 50 ms of the cue minus that in the 50 ms before. The last state is appended to ``end``."""
    got, st, weights = {"A": [], "C": [], "": []}, tr.copy(st), tr.digest(st)
    times, now = {k: [] for k in got}, 0

    def go(ticks, cue=""):
        nonlocal st, now
        st = {**st, "i_ext": jnp.asarray(lab.current(cue))}
        c0 = np.asarray(st["mod_counts"])
        for _ in range(ticks):
            st, out = lab.sim.run(st, tr.TICK)
            lab.lost += int(np.asarray(out["overflow_spikes"]).sum() + np.asarray(out["overflow_range"]).sum())
        now += ticks
        return np.asarray(st["mod_counts"]) - c0

    for kind, gap in trials:
        go(gap - 5)
        before = go(5)
        times[kind].append(10 * now)
        during = go(5, kind)
        got[kind].append([lab.rate(during, k) - lab.rate(before, k) for k in "ABCD"])
    lab.finite &= bool(np.isfinite(np.asarray(st["V"])).all())
    assert tr.digest(st) == weights, "the frozen weights moved"
    if end is not None:
        end.append(st)
    return {"A": got["A"], "C": got["C"], "sham": got[""], "onset_ms": {"A": times["A"], "C": times["C"], "sham": times[""]}}


def ring(lab, st) -> dict:
    """With minus without one cue from the same state, two moments per cue: E rates of A, B, C, D in windows of 50 ms after the cue."""
    out = {}
    for cue in "AC":
        moments = []
        s = tr.copy(st)
        for _ in range(2):
            for _ in range(3):
                s, _ = lab.run(s)
            twins = []
            for first in (cue, ""):
                x, rows = tr.copy(s), []
                for w in range(RING + 1):
                    x, c = lab.run(x, first if w == 0 else "")
                    rows.append([lab.rate(c, k) for k in "ABCD"])
                twins.append(np.array(rows[1:]))
            moments.append(twins[0] - twins[1])
            s, _ = lab.sim.run({**s, "i_ext": jnp.asarray(lab.base)}, 13 * tr.TICK)
        out[cue] = np.round(moments, 3).tolist()  # moment, window, group
    return out


def passes(s: dict) -> bool:
    """The limits of section 18."""
    return bool(s["sd_hz"] <= 1 and all(s["ok"][k] for k in ("recall", "learned", "d_prime", "alive_and_calm")))


def network(bench, g, seed: int, cues, baseline=None) -> dict:
    """Train, freeze, settle for 2 s, probe both arms. ``baseline``: short arm of the untrained network, measured here if None."""
    lab, naive, st = tr.train(bench, g, seed, cues)
    contest = tr.contest_score(bench, lab, naive, st)
    fz, trials = tr.frozen_lab(bench, lab), plan(seed)
    base = tr.digest(st)

    def settle(s):
        for _ in range(SETTLE):
            s, _ = fz.run(s)
        return s

    row = {"seed": seed, "paired": cues == PAIRED, "cells": lab.sim.net.n_cells, "synapses": lab.sim.net.n_synapses, "contest": contest, "bytes": tr.byte_table(lab, st)}
    if baseline is None:
        row["before"] = baseline = probe(fz, settle(naive), trials["short"])
    del naive
    st = settle(tr.copy(st))
    free = watch(fz, tr.copy(st))
    row["free"] = {k: v for k, v in free.items() if k not in ("E_5ms", "I_5ms")}
    for arm in GAPS:
        p = probe(fz, st, trials[arm])
        row[arm] = {"probe": p, **sc.strict(baseline, p, free["sd_hz"], contest)}
        row[arm].update(passed_section_18=passes(row[arm]), D_over_B=row[arm]["after"]["D"] / row[arm]["after"]["B"])
    if row["paired"]:
        row["ring_difference_hz"] = ring(fz, st)
    assert tr.digest(st) == base, "the frozen weights moved"
    row["lost"], row["finite"] = lab.lost + fz.lost, bool(lab.finite and fz.finite)
    for arm in GAPS:
        s = row[arm]
        say(f"{'paired' if row['paired'] else 'UNPAIRED'} d {g.d} seed {seed} {arm:5s}: {'PASS' if s['passed_section_18'] else 'fail'} B {s['after']['B']:.2f} (before {s['before']['B']:.2f}), D {s['after']['D']:.2f}, D/B {s['D_over_B']:.2f}, d' {s['d_prime']:.2f}, "
            f"sd {s['sd_hz']:.2f} Hz, gain at least {s['gain_lower_bound']:.2f}, failed {[k for k, v in s['ok'].items() if not v]}, lost {row['lost']}")
    return row


def verdict(rows) -> dict:
    """The decision of section 19, for three paired and two unpaired networks."""
    h, u = [r for r in rows if r["paired"]], [r for r in rows if not r["paired"]]
    n = sum(r["long"]["passed_section_18"] for r in h)
    score_ok = all(r["long"]["d_prime"] < 1 for r in u)
    reproduced = sum(r["short"]["d_prime"] < 1 for r in h) >= 2
    rises = all(r["long"]["d_prime"] > r["short"]["d_prime"] for r in h)
    if len(h) != 3 or len(u) != 2 or any(r["lost"] or not r["finite"] for r in rows):
        text = "no verdict: networks are missing or a run is invalid"
    elif not score_ok:
        text = "no verdict: the score passes an unpaired network"
    elif n <= 1:
        text = "refuted: not reliably readable even with 1.5 s of rest"
    elif n == 2:
        text = "undetermined"
    elif reproduced and rises:
        text = "supported: stored, and masked by earlier cues at short gaps"
    else:
        text = "recall with long gaps supported, cause of the failure open"
    return {"passes_long": n, "unpaired_fail_d_prime": score_ok, "short_failure_reproduced": reproduced, "d_prime_rises_in_all": rises, "verdict": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", default="H")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--unpaired", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert set(a.unpaired) <= set(a.seeds), "an unpaired network takes its baseline from the paired one with the same seed"
    tr.SHARE = a.share
    bench, g = tr.load_bench(), tr.genome(a.genome).with_depth(a.depth)
    git = lambda *x: subprocess.run(["git", "-C", str(tr.HERE), *x], capture_output=True, text=True, check=True).stdout.strip()
    head = {"genome": json.loads(tr.genome(a.genome).to_json()), "depth": a.depth, "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")), "share": a.share,
            "sha256": {f: hashlib.sha256((tr.HERE / f).read_bytes()).hexdigest() for f in ("trained.py", "stage1.py", "strict.py", "spacing.py")}}
    rows = []
    for seed, cues in [(s, PAIRED) for s in a.seeds] + [(s, UNPAIRED) for s in a.unpaired]:
        rows.append(network(bench, g, seed, cues, None if cues == PAIRED else next(r["before"] for r in rows if r["seed"] == seed)))
        a.out.write_text(json.dumps({**head, "rows": rows, "verdict": verdict(rows)}) + "\n")
    say(verdict(rows))
    assert all(r["finite"] and not r["lost"] for r in rows), "lost spikes or a voltage that is not finite: repeat with a larger --share"


if __name__ == "__main__":
    main()
