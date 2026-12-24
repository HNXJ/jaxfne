"""Balanced learning: a linear tree model, and trained networks with local inhibition added afterwards (SPEC.md, section 17).

usage: balance.py model                              static gains of six kinds of balance, no GPU
       balance.py frozen --out OUT.json [--seeds 1 2] [--depth 12]

``frozen`` trains G274P (G274 with an E->PV synapse far too weak to matter), freezes it and raises only that weight. The PV
current is lowered until PV cells fire as before, so the arms differ in how strongly inhibition follows a module's own E cells.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
from pathlib import Path

import numpy as np

W = 0.097  # static gain of one learned level, from the slope of the sd in SPEC.md, section 4
U = W * 0.8 / 4.9  # the same for a level that was never paired: ratio of the learned bytes
WEIGHTS = (0.1, 0.3, 0.6)  # nS, E->PV


def tree(d, inside, link, unpaired, local):
    """Gains between the modules of a binary tree: levels 0 to d-2 inside a group, d-1 between A and B, d between the halves."""
    n = 2**d
    x = np.arange(n)[:, None] ^ np.arange(n)[None, :]
    level = np.where(x == 0, 0, np.floor(np.log2(np.maximum(x, 1))).astype(int) + 1)
    M = -local * np.eye(n)
    for l in range(d + 1):
        g = np.full((n, n), inside if l <= d - 2 else unpaired)
        if l == d - 1:
            g[: n // 2, : n // 2] = link
        M += np.where(level == l, g / (1 if l == 0 else 2 ** (l - 1)), 0)
    return M


def model():
    kinds = {
        "no balance (G274)": lambda d: (W, W, U, 0),
        "fixed local inhibition": lambda d: (W, W, U, 3 * W),
        "unselective inhibition on every level": lambda d: (0.3 * W, 0.3 * W, U - 0.7 * W, 0),
        "learned input per cell held constant": lambda d: (W * 4 / d, W * 4 / d, U * 4 / d, 0),
        "three in-group levels learn": lambda d: (3 * W / (d - 1), W, U, 0),
        "local inhibition follows the learned input": lambda d: (W, W, U, (d - 1) * W),
        "local inhibition follows 0.7 of it": lambda d: (W, W, U, 0.7 * (d - 1) * W),
    }
    for name, rule in kinds.items():
        line = []
        for d in (4, 7, 10, 14, 20):
            i, link, un, local = rule(d)
            G = (d - 1) * i - local
            if d <= 7:  # the closed form leaves out the weak coupling of the halves
                assert abs(np.linalg.eigvals(tree(d, i, link, un, local)).real.max() - (G + link)) < 0.05
            line.append(f"d {d}: {G + link:.2f}, " + (f"{link / (1 - G):.3f}" if G + link < 1 else "unstable"))
        print(f"{name:45s} loop gain, B/A   " + "   ".join(line))


def frozen(seeds, depth, out):
    import jax.numpy as jnp
    import stage1 as s1
    import strict as sc
    import trained as tr

    bench, g = tr.load_bench(), tr.genome("G274P").with_depth(depth)
    git = lambda *x: subprocess.run(["git", "-C", str(tr.HERE), *x], capture_output=True, text=True, check=True).stdout.strip()
    head = {"genome": json.loads(tr.genome("G274P").to_json()), "depth": depth, "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no"))}
    rows = []
    for seed in seeds:
        lab, _, st = tr.train(bench, g, seed)
        row = {"seed": seed, "lost_training": lab.lost, "arms": {}}
        rows.append(row)
        target = None
        for w in (g.conns[2].weight_nS, *WEIGHTS):
            conns = (*g.conns[:2], dataclasses.replace(g.conns[2], weight_nS=w))
            fz = bench.Lab(dataclasses.replace(g, conns=conns, a_plus=0.0, a_minus=0.0), seed)
            assert [(r.rid, r.key) for r in fz.sim.net.rules] == [(r.rid, r.key) for r in lab.sim.net.rules], "the wiring changed"
            fit = None
            if target is not None:
                fit = s1.match(fz, st, fz.base.copy(), s1.cells_of(fz, False), target, False, 0.02, 0.3, 0)
            free = s1.watch(fz, tr.copy(st))
            target = target or free["rate_I"]
            p = tr.probe(fz, st, 3000 + seed, extra=0)
            r = sc.recall(p)
            arm = row["arms"][str(w)] = {"fit": fit, "free": free, "probe": p, "recall": r, "d_prime": r["difference"] / r["sd_per_cue"], "lost": fz.lost, "finite": bool(fz.finite)}
            out.write_text(json.dumps({**head, "rows": rows}) + "\n")
            s1.say(f"seed {seed} E->PV {w:5.3f} nS: sd {free['sd_hz']:.2f} Hz, peak {free['peak_hz']:.2f}/{free['peak_hz_section_13']:.2f} Hz, E {free['rate_E']:.2f}, PV {free['rate_I']:.2f} Hz, "
                   f"B {r['B']:.2f}, D {r['D']:.2f}, d' {arm['d_prime']:.2f}, PV current {fit and round(fit['current_pA'], 1)} pA matched {fit and fit['matched']}, lost {fz.lost}")
    assert not any(a["lost"] or not a["finite"] for r in rows for a in r["arms"].values()) and not any(r["lost_training"] for r in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("model", "frozen"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.what == "model":
        model()
    elif a.out is None:
        ap.error("frozen needs --out")
    else:
        frozen(a.seeds, a.depth, a.out)
