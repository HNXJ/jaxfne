"""Test 6 (SPEC.md, section 20): one network soon after training (E) and after 8 s more of plasticity (L), frozen, at several fixed E->PV weights.

usage: drift.py --out OUT.json [--depth 12] [--seeds 21 22 23] [--bytes FOLDER]
       drift.py --merge OLD.json NEW.json --out OUT.json      networks of NEW replace those of OLD with the same seed; no simulation
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import spacing as sp
import stage1 as s1
import strict as sc
import trained as tr

LADDER = (0.3, 0.6, 0.9)  # nS, E->PV
BETWEEN = {(0.3, 0.6): 0.42, (0.6, 0.9): 0.73}
MORE = 160  # windows of 50 ms with plasticity on after training: 8 s
QUIET_HZ, BYTE_TOLERANCE = 1.0, 0.01


def trials_of(seed: int) -> list:
    rng = np.random.default_rng(17000 + seed)
    order = [str(k) for _ in range(2) for k in rng.permutation(["A", "C", ""] * 4)]
    return list(zip(order, rng.integers(150, 171, len(order)).tolist()))


def settle(lab, st):
    for _ in range(sp.SETTLE):
        st, _ = lab.run(st)
    return st


def short(free: dict) -> dict:
    return {k: v for k, v in free.items() if k not in ("E_5ms", "I_5ms")}


class Weight:
    """The network of ``lab`` without plasticity at one E->PV weight; ``rest`` is its untrained state, settled, with the PV rate matched to ``target``."""

    def __init__(self, bench, lab, naive, w: float, target=None):
        c = lab.g.conns
        assert c[2].src == "E" and c[2].dst == "PV" and not c[2].plastic
        g = dataclasses.replace(lab.g, conns=(*c[:2], dataclasses.replace(c[2], weight_nS=w)), a_plus=0.0, a_minus=0.0)
        self.lab = bench.Lab(g, lab.g.seed)
        assert [(r.rid, r.key) for r in self.lab.sim.net.rules] == [(r.rid, r.key) for r in lab.sim.net.rules], "the wiring changed"
        self.fit = None
        if target is not None:
            self.fit = s1.match(self.lab, naive, self.lab.base.copy(), s1.cells_of(self.lab, False), target, False, 0.02, 0.3, 0)
        self.rest = settle(self.lab, tr.copy(naive))

    def copy_with(self, learned: dict, trials, baseline, untrained) -> dict:
        st = settle(self.lab, tr.with_bytes(self.rest, lambda rid, _: tr.jnp.asarray(learned[rid])))
        first = s1.watch(self.lab, tr.copy(st))
        out = {"first": short(first), "quiet": False, "steady": False, "lost_pair": False, "passed": False}
        if first["sd_hz"] > QUIET_HZ:
            return out
        end = []
        p = sp.probe(self.lab, st, trials, end)
        last = s1.watch(self.lab, end[0])
        rates = [f[k] for f in (first, last) for k in ("rate_E", "rate_I")]
        calm = all(untrained["rate_E"] / 1.5 <= f["rate_E"] <= 1.5 * untrained["rate_E"] for f in (first, last))
        s = sc.strict(baseline, p, max(first["sd_hz"], last["sd_hz"]), {"ok": {"alive": all(0.5 <= x <= 30 for x in rates) and self.lab.finite, "calm": calm}})
        B, D = s["after"]["B"], s["after"]["D"]
        quiet = bool(last["sd_hz"] <= QUIET_HZ)
        steady = quiet and s["ok"]["alive_and_calm"]
        limits = {**{k: s["ok"][k] for k in ("recall", "learned", "d_prime", "alive_and_calm")}, "D_at_most_half_B": bool(D <= B / 2), "quiet": quiet}
        return {**out, "last": short(last), "probe": p, **s, "limits": limits, "D_over_B": D / B if B else None, "quiet": quiet, "steady": steady,
                "lost_pair": bool(steady and D > B / 2), "passed": all(limits.values())}


def label(copies: dict) -> dict:
    """Label of one network from ``{weight: {"E": copy, "L": copy}}``; every weight has to be there and matched."""
    both = [w for w in sorted(copies) if copies[w]["E"]["passed"] and copies[w]["L"]["passed"]]
    if both:
        k = "A" if LADDER[0] in both else "B"
    elif any(c["L"]["passed"] for c in copies.values()):
        k = "C"
    elif any(c["E"]["passed"] and c["L"]["lost_pair"] for c in copies.values()):
        k = "D"
    else:
        k = "W" if any(c["L"]["steady"] for c in copies.values()) else "N"
    return {"label": k, "passes_both": both}


def between(copies: dict):
    """The one extra weight, or None."""
    e, l = ([w for w in LADDER if copies[w][k]["passed"]] for k in "EL")
    return BETWEEN.get((max(e), min(l))) if e and l and not set(e) & set(l) else None


def network(bench, g, seed: int, save, keep) -> dict:
    lab, naive, st = tr.train(bench, g, seed)
    row = {"seed": seed, "cells": lab.sim.net.n_cells, "synapses": lab.sim.net.n_synapses, "bytes": {"E": tr.byte_table(lab, st)}, "drift": [], "copies": {}}
    keep(row)
    learned = {"E": {rid: np.asarray(w) for rid, w in st["W"].items()}}
    rates = []
    for k in range(MORE):
        st, c = lab.run(st)
        rates.append([lab.rate(c, x) for x in "ABCD"])
        if (k + 1) % 40 == 0:
            row["drift"].append({"s": (k + 1) / 20, "bytes": tr.byte_table(lab, st)})
    row["bytes"]["L"], row["E_rate_during_drift_hz"] = tr.byte_table(lab, st), np.round(rates, 2).tolist()
    learned["L"] = {rid: np.asarray(w) for rid, w in st["W"].items()}
    del st
    if save:
        save.mkdir(parents=True, exist_ok=True)
        for k, w in learned.items():
            np.savez_compressed(save / f"H_d{g.d}_s{seed}_{k}.npz", **{str(rid): x for rid, x in w.items()})
    trials, lost, finite = trials_of(seed), [lab.lost], [lab.finite]

    def at(w, target=None):
        x = Weight(bench, lab, naive, w, target)
        if target is None:
            row["untrained"] = short(s1.watch(x.lab, tr.copy(x.rest)))
            row["before"] = sp.probe(x.lab, x.rest, trials)
        row["copies"][w] = {"fit": x.fit}
        for k in "EL":
            c = row["copies"][w][k] = x.copy_with(learned[k], trials, row["before"], row["untrained"])
            s1.say(f"d {g.d} seed {seed} E->PV {w:.2f} nS {k}: {'pass' if c['passed'] else 'fail'}, quiet {c['quiet']}, sd {c['first']['sd_hz']:.2f}/{c.get('last', {}).get('sd_hz', float('nan')):.2f} Hz, E {c['first']['rate_E']:.2f}, PV {c['first']['rate_I']:.2f}"
                   + (f", B {c['after']['B']:.2f} (before {c['before']['B']:.2f}), D {c['after']['D']:.2f}, d' {c['d_prime']:.2f}, failed {[n for n, v in c['limits'].items() if not v]}" if "after" in c else "") + (f", PV current {x.fit['current_pA']:.1f} pA matched {x.fit['matched']}" if x.fit else ""))
            keep(row)
        lost.append(x.lab.lost)
        finite.append(x.lab.finite)

    at(LADDER[0])
    for w in LADDER[1:]:
        at(w, row["untrained"]["rate_I"])
    extra = between(row["copies"])
    if extra:
        at(extra, row["untrained"]["rate_I"])
    matched = all(c["fit"] is None or c["fit"]["matched"] for c in row["copies"].values())
    row.update(lost=int(sum(lost)), finite=bool(all(finite)), matched=bool(matched), **(label(row["copies"]) if matched else {"label": None}))
    s1.say(f"d {g.d} seed {seed}: label {row['label']} {row.get('passes_both', '')}, lost {row['lost']}")
    keep(row)
    return row


def reproduced(row) -> bool:
    """Bytes of E per level against those of test 4."""
    old = json.loads(gzip.open(tr.HERE / "data/follow_ups.json.gz").read())["section_18"]["H"]["rows"]
    old = next((r["bytes"] for r in old if r["seed"] == row["seed"]), None)
    return bool(old and all(abs(a[k] - b[k]) <= BYTE_TOLERANCE for a, b in zip(old, row["bytes"]["E"], strict=True) for k in a if k.endswith("_mean")))


def verdict(rows) -> dict:
    """The decision of section 20."""
    done = [r for r in rows if "label" in r]
    common = sorted(set.intersection(*(set(r.get("passes_both", [])) for r in done))) if done else []
    v = {"labels": [[r["seed"], r["label"], r.get("passes_both")] for r in done], "weights_passing_everywhere": common, "E_passes": [r["copies"][LADDER[0]]["E"]["passed"] for r in done], "training_reproduced": [reproduced(r) for r in done]}
    if len(done) != 3 or any(r["lost"] or not r["finite"] or r["label"] is None for r in done):
        text = "no verdict: networks are missing or a run is invalid"
    elif not all(v["training_reproduced"]):
        text = "no verdict: training was not reproduced"
    elif not all(v["E_passes"]):
        text = "no verdict: E at 0.3 nS does not pass in all networks"
    elif common:
        text = "label A" if LADDER[0] in common else f"label B, {common[0]} nS"
    elif len({r["label"] for r in done}) == 1 and done[0]["label"] not in "AB":
        text = f"label {done[0]['label']}"
    else:
        text = "undetermined"
    return {**v, "verdict": text}


def load(path: Path) -> dict:
    """A result file with the weights as numbers again."""
    x = json.loads(path.read_text())
    for r in x["rows"]:
        r["copies"] = {float(w): c for w, c in r["copies"].items()}
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[21, 22, 23])
    ap.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
    ap.add_argument("--bytes", type=Path, help="folder for the learned bytes of E and L")
    ap.add_argument("--merge", type=Path, nargs=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.merge:
        old, new = map(load, a.merge)
        rows = sorted({r["seed"]: r for r in (*old["rows"], *new["rows"])}.values(), key=lambda r: r["seed"])
        a.out.write_text(json.dumps({**old, "merged_from": [{k: x[k] for k in ("commit", "uncommitted_changes", "share", "sha256")} for x in (old, new)], "rows": rows, "verdict": verdict(rows)}) + "\n")
        return s1.say(verdict(rows))
    tr.SHARE = a.share
    bench, g = tr.load_bench(), tr.genome("H").with_depth(a.depth)
    git = lambda *x: subprocess.run(["git", "-C", str(tr.HERE), *x], capture_output=True, text=True, check=True).stdout.strip()
    head = {"genome": json.loads(tr.genome("H").to_json()), "depth": a.depth, "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")), "share": a.share,
            "sha256": {f: hashlib.sha256((tr.HERE / f).read_bytes()).hexdigest() for f in ("trained.py", "stage1.py", "strict.py", "spacing.py", "drift.py")}}
    rows = []

    def keep(row):
        a.out.write_text(json.dumps({**head, "rows": [*(r for r in rows if r is not row), row]}) + "\n")

    for seed in a.seeds:
        rows.append(network(bench, g, seed, a.bytes, keep))
    v = verdict(rows)
    a.out.write_text(json.dumps({**head, "rows": rows, "verdict": v}) + "\n")
    s1.say(v)
    assert all(r["finite"] and not r["lost"] for r in rows), "lost spikes or a voltage that is not finite: repeat with a larger --share"


if __name__ == "__main__":
    main()
