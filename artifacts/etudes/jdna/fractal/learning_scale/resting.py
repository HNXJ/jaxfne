"""Test 9 (SPEC.md, section 23): genome H with the gated rule of the kernel at 331,776 cells.

usage: resting.py run ARM SEED --out OUT.json [--depth 12]      ARM: paired | unpaired | untrained (0 rounds)
       resting.py verdict OUT.json ... --out OUT.json
       resting.py secondary OUT.json ... --out OUT.json      paired and untrained runs, the reading of the note in section 23
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import drift as dr
import spacing as sp
import stage1 as s1
import strict as sc
import trained as tr

ROUNDS, TIMES = 60, (1, 8, 32)  # rounds of cues; s of plasticity without cues after them
LIVE = 25  # cues to each of A, B, C, D alone, one every 600 ms with plasticity on: 60 s
CUES = {"paired": sp.PAIRED, "unpaired": sp.UNPAIRED, "untrained": ()}
NETWORKS = {"paired": (62, 63, 64), "unpaired": (62, 63)}
QUIET_HZ, UNPAIRED_BYTE, UNPAIRED_B_HZ = 1.0, 0.8, 1.0
HELD = 0.05  # largest change of a mean byte after the first readout, as a share of the A-B byte


def byte_means(lab, st) -> dict:
    """Mean bytes: levels inside a group, the A-B and C-D links (both directions), A to B alone, and the cross level."""
    table, d = tr.byte_table(lab, st), lab.g.d
    link = next(r for r in tr.plastic_rules(lab) if r.level == d - 1)
    b = int(np.flatnonzero(lab.members[1])[0]) // (lab.n // 4)  # targets lie in the order of the modules, so B is one quarter
    into_b = st["W"][link.rid][b * link.total // 4 : (b + 1) * link.total // 4]
    inside = [r for r in table if r["level"] < d - 1]
    top = {r["level"]: r for r in table}
    return {"in_group": sum(r["all_mean"] * r["synapses"] for r in inside) / sum(r["synapses"] for r in inside), "A_B": top[d - 1]["AB_mean"], "C_D": top[d - 1]["CD_mean"],
            "into_B": float(into_b.astype(np.float32).mean()), "cross": top[d]["all_mean"], "largest": max(int(w.max()) for w in st["W"].values()), "levels": table}


def network(bench, g, arm: str, seed: int, keep) -> dict:
    lab = bench.Lab(g, seed)
    fz = bench.Lab(dataclasses.replace(lab.g, a_plus=0.0, a_minus=0.0, instar_rate=0.0), seed)
    trials = dr.trials_of(seed)
    row = {"arm": arm, "seed": seed, "cells": lab.sim.net.n_cells, "synapses": lab.sim.net.n_synapses, "after": []}

    def read(st) -> dict:
        x = dr.settle(fz, tr.copy(st))
        free = dr.short(s1.watch(fz, tr.copy(x)))
        return {"bytes": byte_means(lab, st), "free": free, "probe": sp.probe(fz, x, trials)}

    def say(name, r):
        q = sc.recall(r["probe"])
        s1.say(f"d {g.d} {arm} {seed} {name}: sd {r['free']['sd_hz']:.2f} Hz, E {r['free']['rate_E']:.2f}, PV {r['free']['rate_I']:.2f}, B {q['B']:.2f}, D {q['D']:.2f}, bytes "
               + ", ".join(f"{k} {v:.3f}" for k, v in r["bytes"].items() if k != "levels") + f", lost {lab.lost + fz.lost}")
        keep(row)

    st = lab.sim.init()
    for _ in range(bench.WARM):
        st, _ = lab.run(st)
    row["before"] = read(st)
    say("before", row["before"])
    for _ in range(ROUNDS):
        for cue in CUES[arm]:
            st, _ = lab.run(st, cue)
    last = 0
    for t in TIMES:
        for _ in range(20 * (t - last)):
            st, _ = lab.run(st)
        last = t
        row["after"].append({"s": t, **read(st)})
        say(f"{t} s", row["after"][-1])
    if arm == "paired":
        for cue in np.random.default_rng(23000 + seed).permutation(list("ABCD") * LIVE):
            for k in range(12):
                st, _ = lab.run(st, str(cue) if k == 11 else "")
        for _ in range(20):
            st, _ = lab.run(st)
        row["live"] = read(st)
        say("after 60 s of single cues", row["live"])
    row.update(lost=int(lab.lost + fz.lost), finite=bool(lab.finite and fz.finite))
    keep(row)
    return row


def answers(r: dict) -> tuple[float, float]:
    """B and D, averaged over the readouts."""
    q = [sc.recall(p["probe"]) for p in r["after"]]
    return tuple(float(np.mean([x[k] for x in q])) for k in "BD")


def failed(r: dict, untrained: dict | None = None) -> list:
    """Limits of section 23 that one finished paired network misses. ``untrained``: take B before from the three readouts of this run (secondary reading)."""
    q, (B, D) = r["after"], answers(r)
    first, before, later = q[0]["bytes"], sc.recall(r["before"]["probe"]), [*q, r["live"]]
    if untrained:
        reads = [sc.recall(p["probe"]) for p in untrained["after"]]
        before = {"B": float(np.mean([x["B"] for x in reads]))}
    e0 = r["before"]["free"]["rate_E"]
    end = sc.strict(r["before"]["probe"], q[-1]["probe"], q[-1]["free"]["sd_hz"], {"ok": {"alive": True, "calm": True}})
    limits = {
        "quiet": all(p["free"]["sd_hz"] <= QUIET_HZ for p in q),
        "quiet_after_single_cues": r["live"]["free"]["sd_hz"] <= QUIET_HZ,
        "rates": all(0.5 <= p["free"][k] <= 30 for p in later for k in ("rate_E", "rate_I")) and all(e0 / 1.5 <= p["free"]["rate_E"] <= 1.5 * e0 for p in later),
        "held": all(abs(p["bytes"][k] - first[k]) <= HELD * first["A_B"] for p in q for k in ("in_group", "A_B", "C_D")),
        "recall": B >= 2 and B >= 3 * before["B"],
        "learned": gain_bound(q[-1]["probe"], reads) > 0 if untrained else end["ok"]["learned"],
        "D_at_most_half_B": abs(D) <= B / 2,
    }
    return [k for k, ok in limits.items() if not ok]


def gain_bound(after: dict, reads: list) -> float:
    """Lower bound of the gain of section 6 against the mean of several readouts before learning."""
    y, n = sc.recall(after), len(reads)
    return float(y["difference"] - np.mean([x["difference"] for x in reads]) - sc.Z * np.sqrt(y["variance_of_mean"] + sum(x["variance_of_mean"] for x in reads) / n**2))


def secondary(runs: list) -> dict:
    """The note in section 23: the paired networks with B before from their untrained runs. It does not replace the verdict."""
    by = {(r["arm"], r["seed"]): r for r in runs if "lost" in r and not r["lost"] and r["finite"] and r["depth"] == 12 and not r["uncommitted_changes"]}
    assert set(by) == {(a, s) for a in ("paired", "untrained") for s in NETWORKS["paired"]}, "three finished paired and three finished untrained runs are needed"
    return {s: {"missed": failed(by["paired", s], by["untrained", s]), "B": answers(by["paired", s])[0], "B_before": answers(by["untrained", s])[0]} for s in NETWORKS["paired"]}


def bursts(r: dict) -> bool:
    """A saved readout after training is not quiet; the run need not be finished."""
    return any(not p["free"]["sd_hz"] <= QUIET_HZ for p in (*r["after"], *([r["live"]] if "live" in r else [])))


def control(r: dict) -> bool:
    """The unpaired network learned no A-B link and does not recall."""
    return all(p["bytes"][k] <= UNPAIRED_BYTE for p in r["after"] for k in ("A_B", "into_B")) and answers(r)[0] <= UNPAIRED_B_HZ


def verdict(runs: list) -> dict:
    """The decision of section 23."""
    by, wanted = {(r["arm"], r["seed"]): r for r in runs}, {(a, s) for a, seeds in NETWORKS.items() for s in seeds}
    assert len(by) == len(runs) and set(by) <= wanted, "a network is given twice or is not part of the test"
    if any(r["depth"] != 12 or r["uncommitted_changes"] for r in runs) or len({(r["commit"], json.dumps(r["sha256"], sort_keys=True), json.dumps(r["genome"], sort_keys=True)) for r in runs}) != 1:
        return {"verdict": "no verdict: wrong depth, uncommitted code, or runs that differ in code or genome"}
    done = {k: r for k, r in by.items() if "lost" in r and not r["lost"] and r["finite"]}
    misses = {k: failed(done[k]) if k[0] == "paired" and k in done else ["quiet"] if bursts(r) else [] for k, r in sorted(by.items())}
    failures = sum(map(bool, misses.values()))
    controls = {k: control(r) for k, r in done.items() if k[0] == "unpaired"}
    if failures >= 2:
        text = "refuted"
    elif set(done) != wanted:
        text = "no verdict: networks are missing or not finished"
    elif not all(controls.values()):
        text = "no verdict: an unpaired network learned the pair"
    else:
        text = ("supported", "undetermined")[failures]
    name = "{0[0]} {0[1]}".format
    return {"verdict": text, "failures": failures, "missed": {name(k): m for k, m in misses.items()}, "control": {name(k): c for k, c in controls.items()}, "B_D": {name(k): answers(r) for k, r in done.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("run", "verdict", "secondary"))
    ap.add_argument("what", nargs="+")
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.mode != "run":
        runs = [json.loads(Path(f).read_text()) for f in a.what]
        v = verdict(runs) if a.mode == "verdict" else {"secondary": secondary(runs)}
        a.out.write_text(json.dumps({**v, "runs": runs}) + "\n")
        return print(json.dumps(v, indent=1))
    arm, seed = a.what[0], int(a.what[1])
    tr.SHARE = a.share
    bench, g = tr.load_bench(), tr.genome("HG").with_depth(a.depth)
    assert g.instar_rate > 0, "the genome has no gated rule"

    def git(*x):
        return subprocess.run(["git", "-C", str(tr.HERE), *x], capture_output=True, text=True, check=True).stdout.strip()

    head = {"genome": json.loads(tr.genome("HG").to_json()), "depth": a.depth, "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", ".", str(tr.HERE.parents[4] / "jaxfne"))), "share": a.share,
            "sha256": {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (__file__, dr.__file__, sp.__file__, sc.__file__, s1.__file__, tr.__file__, tr.fj.__file__)}}
    assert a.depth < 12 or (seed in NETWORKS["paired" if arm == "untrained" else arm] and not head["uncommitted_changes"]), "not a network of the test, or uncommitted code"
    assert not a.out.exists(), f"{a.out} exists; move it aside, never overwrite a run"
    row = network(bench, g, arm, seed, lambda r: a.out.write_text(json.dumps({**head, **r}) + "\n"))
    assert row["finite"] and not row["lost"], "lost spikes or a voltage that is not finite: repeat with a larger --share"


if __name__ == "__main__":
    main()
