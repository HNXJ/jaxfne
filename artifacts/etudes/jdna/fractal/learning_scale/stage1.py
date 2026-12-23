"""Stage 1 of SPEC.md: why does recall fail with size? Copies of one trained network (1a), separate networks (1b), phase of the test (1c).

``controls`` was added after stage 1 (SPEC.md, section 15).

usage: stage1.py check|copies|networks|phase|controls --out OUT.json [--seeds ...] [--depth ...] [--share 0.25]
Without options every mode runs the seeds and depths of SPEC.md. The output is written after every arm.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import trained as tr  # noqa: E402

SETTLE, WATCH = 200, 600  # bins of 5 ms: 1 s, 3 s
PLAN = {"check": ([1, 2], 4), "copies": ([1, 2], 12), "networks": ([1, 2, 3], None), "phase": ([1], 14), "controls": ([1, 2], 12)}
NETWORKS = (("G274", 4, True), ("K1_2", 4, True), ("K1_3", 4, True), ("G274", 8, True), ("K2_d12", 12, True), ("G274", 12, False))


def say(*x):
    print(*x, flush=True)


def cells_of(lab, excitatory: bool) -> np.ndarray:
    per = np.concatenate([np.full(c, e) for c, e in zip(lab.size, lab.exc)])
    return np.tile(per == excitatory, lab.n)


def watch(lab, st):
    """1 s to settle, 3 s to watch (the state is used up); the weights must not move."""
    before, lost = tr.digest(st), lab.lost
    st, _, _ = tr.run_bins(lab, st, SETTLE)
    st, e, i = tr.run_bins(lab, st, WATCH)
    assert tr.digest(st) == before, "the frozen weights moved"
    return {**tr.describe(e, i), "lost": lab.lost - lost, "finite": bool(lab.finite), "E_5ms": np.round(e, 3).tolist(), "I_5ms": np.round(i, 3).tolist()}


def match(lab, st, base, cells, target, excitatory, tolerance, slope, least):
    """Uniform current on ``cells`` that brings the rate of the E or inhibitory cells to ``target``: secant, ``least`` to four steps."""
    lost = lab.lost

    def rate(pa):
        lab.base = (base + pa * cells).astype(np.float32)
        _, e, i = tr.run_bins(lab, tr.run_bins(lab, tr.copy(st), SETTLE)[0], WATCH)
        return float((e if excitatory else i).mean())

    x0, y0 = 0.0, rate(0.0)
    tried = [(abs(y0 - target), x0, y0)]
    for n in range(4):
        if n >= least and min(tried)[0] <= tolerance * target:
            break
        x1 = x0 + float(np.clip((target - y0) / slope, -40, 40))
        if x1 == x0:
            break
        y1 = rate(x1)
        tried.append((abs(y1 - target), x1, y1))
        if (y1 - y0) / (x1 - x0) > 1e-3:
            slope = (y1 - y0) / (x1 - x0)
        x0, y0 = x1, y1
    best = min((tried[1:] if least else tried) or tried)
    lab.base = (base + best[1] * cells).astype(np.float32)
    out = {"current_pA": best[1], "reached_hz": best[2], "target_hz": target, "tolerance": tolerance, "matched": best[0] <= tolerance * target,
           "tried": [t[1:] for t in tried], "lost_while_searching": lab.lost - lost}
    lab.lost = lost  # the trials are thrown away
    return out


def copies(bench, seed, depth, save):
    lab, naive, st = tr.train(bench, tr.genome("G274").with_depth(depth), seed)
    d, half = lab.g.d, lambda w, bit: ((w.astype(jnp.int32) + bit) // 2).astype(jnp.uint8)
    rules = {r.rid: r for r in tr.plastic_rules(lab)}
    out = {"genome": "G274", "seed": seed, "depth": d, "bytes": tr.byte_table(lab, st), "contest": tr.contest_score(bench, lab, naive, st), "lost_training": lab.lost, "copies": {}}
    del naive
    say("trained", seed, {k: round(out["contest"][k], 2) for k in ("B_after", "D_after", "t")}, "bytes AB", [round(r.get("AB_mean", r["all_mean"]), 2) for r in out["bytes"]])
    fz = tr.frozen_lab(bench, lab)
    base, exc = fz.base.copy(), cells_of(fz, True)
    key = jax.random.PRNGKey(1000 + seed)

    def arm(name, state, **extra):
        t0, table = time.time(), [{k: r[k] for k in ("level", "all_mean", "AB_mean", "CD_mean") if k in r} for r in tr.byte_table(lab, state)]
        r = out["copies"][name] = {**extra, "bytes": table, **watch(fz, state)}
        fz.base = base.copy()
        if "fit" in extra and name.endswith("rate_restored"):
            r["valid"] = abs(r["rate_E"] / extra["fit"]["target_hz"] - 1) <= 0.05
        if name == "PV_shifted":
            r["valid"] = extra["fit"]["matched"] and r["rate_I"] != out["copies"]["untouched"]["rate_I"]
        save(out)
        say(f"  {name:22s} sd {r['sd_hz']:.2f} Hz {np.round(r['sd_each'], 2)}, peak {r['peak_hz']:.2f} Hz, share 3-6 Hz {r['share_of_power']['3_6']:.2f}, E {r['rate_E']:.2f}, "
            f"PV {r['rate_I']:.2f} Hz, valid {r.get('valid')}, fit {extra.get('fit', {}).get('current_pA')}, lost {r['lost']}, {time.time() - t0:.0f} s")
        return r

    def keep(m):
        return tr.with_bytes(st, lambda rid, w: w if rules[rid].level >= d - 1 - m else jnp.zeros_like(w))

    def shuffle(rid, w):
        r = rules[rid]
        return jax.random.permutation(jax.random.fold_in(key, rid), w.reshape(r.n_inst, r.M), axis=1, independent=True).reshape(-1)

    full = arm("untouched", tr.copy(st))["rate_E"]
    kept = [m for m in (9, 7, 5, 3) if m < d - 1]
    for m in kept:
        arm(f"m{m}", keep(m))
    for m in [m for m in (5, 3) if m in kept]:
        fit = match(fz, keep(m), base, exc, full, True, 0.05, 0.05, 0)
        arm(f"m{m}_rate_restored", keep(m), fit=fit)
    arm("halved", tr.with_bytes(st, lambda rid, w: half(w, jax.random.bernoulli(jax.random.fold_in(key, 100 + rid), 0.5, w.shape).astype(jnp.int32))))
    arm("shuffled_in_block", tr.with_bytes(st, shuffle))
    a, b = (out["copies"][k]["bytes"] for k in ("untouched", "shuffled_in_block"))
    assert all(abs(x[k] - y[k]) < 1e-3 for x, y in zip(a, b) for k in x), "the shuffle changed a mean"
    arm("AB_level_zeroed", tr.with_bytes(st, lambda rid, w: jnp.zeros_like(w) if rules[rid].level == d - 1 else w))
    u = np.random.default_rng(2000 + seed).uniform(-0.1, 0.1, base.size)
    fz.base = (base * (1 + u * ~exc)).astype(np.float32)
    spread = arm("PV_spread_10_percent", tr.copy(st))
    fit = match(fz, st, base, ~exc, spread["rate_I"], False, 0.002, 0.3, 1)
    arm("PV_shifted", tr.copy(st), fit=fit)
    return out


def controls(bench, seed, depth, save):
    """Two frozen copies that stage 1 lacked: PV cells out of step at equal currents, and every byte at the mean of its block."""
    lab, _, st = tr.train(bench, tr.genome("G274").with_depth(depth), seed)
    fz, rng = tr.frozen_lab(bench, lab), np.random.default_rng(4000 + seed)
    pv, rules = cells_of(fz, False), {r.rid: r for r in tr.plastic_rules(lab)}
    out = {"genome": "G274", "seed": seed, "depth": depth, "copies": {}}

    def out_of_step(s):
        s, snaps = {**tr.copy(s), "i_ext": jnp.asarray(fz.base)}, []
        for _ in range(50):  # 1 ms apart, one period of the PV cells
            snaps.append({k: np.asarray(s[k]) for k in ("V", "w", "ref")})
            s, _ = fz.sim.run(s, 10)
        pick, at = rng.integers(0, 50, pv.size), np.arange(pv.size)
        return {**s, **{k: jnp.asarray(np.where(pv, np.stack([x[k] for x in snaps])[pick, at], np.asarray(s[k]))) for k in ("V", "w", "ref")}}

    def level(rid, w):
        r = rules[rid]
        x = np.asarray(w).reshape(r.n_inst, r.M)
        return jnp.asarray(np.floor(x.mean(1, keepdims=True) + rng.random(x.shape)).astype(np.uint8).reshape(-1))

    for name, make in (("untouched", tr.copy), ("PV_out_of_step", out_of_step), ("bytes_at_block_mean", lambda s: tr.with_bytes(s, level))):
        s = make(st)
        r = out["copies"][name] = {"bytes": tr.byte_table(lab, s), **watch(fz, s)}
        save(out)
        say(f"seed {seed} {name:20s} sd {r['sd_hz']:.2f} Hz, peak {r['peak_hz']:.2f} Hz, share 3-6 Hz {r['share_of_power']['3_6']:.2f}, E {r['rate_E']:.2f}, PV {r['rate_I']:.2f} Hz, sd of the PV rate in 5 ms {r['sd_rate_I_5ms']:.2f} Hz, lost {r['lost']}")
    return out


def network(bench, name, depth, seed, learn=True):
    g = tr.genome(name).with_depth(depth)
    if not learn:
        g = dataclasses.replace(g, a_plus=0.0, a_minus=0.0)
    lab, naive, st = tr.train(bench, g, seed)
    out = {"genome": name, "depth": depth, "seed": seed, "learning": learn, "bytes": tr.byte_table(lab, st), "contest": tr.contest_score(bench, lab, naive, st), "lost_training": lab.lost}
    del naive
    out["free"] = f = watch(tr.frozen_lab(bench, lab), st)
    c = out["contest"]
    say(f"{name} d {depth} seed {seed} learning {learn}: sd {f['sd_hz']:.2f} Hz, peak {f['peak_hz']:.2f} Hz, share 3-6 Hz {f['share_of_power']['3_6']:.2f}, E {f['rate_E']:.2f}; "
        f"B {c['B_after']:.2f}, D {c['D_after']:.2f}, t {c['t']:.1f}; bytes AB {[round(r.get('AB_mean', r['all_mean']), 2) for r in out['bytes']]}; lost {out['lost_training'] + f['lost']}")
    return out


def check(bench, seed):
    """Known positive: the published numbers of the contest genome with local inhibition."""
    old = json.loads((Path(os.environ["JDNA_CONTEST_CODE"]).parent / "data/grown.json").read_text())["winner_with_local_inhibition"]["rows"]
    old = next(r for r in old if (r["depth"], r["seed"]) == (4, seed))
    new = network(bench, "G274", 4, seed)
    diff = {k: new["contest"][k] - old[k] for k in ("B_before", "B_after", "D_after")}
    new.update(published={k: old[k] for k in (*diff, "t")}, difference=diff, reproduced=max(map(abs, diff.values())) <= 0.5 and new["contest"]["t"] >= 4)
    say("  difference from the published numbers", diff, "reproduced", new["reproduced"])
    return new


def phase(bench, seed, depth, save):
    lab, naive, st = tr.train(bench, tr.genome("G274").with_depth(depth), seed)
    first, trained = lab.test(naive), tr.copy(st)
    del naive
    out = {"genome": "G274", "seed": seed, "depth": depth, "bytes": tr.byte_table(lab, st), "tests": []}
    for extra in (0, 2, 4):  # the contest rests 20 units
        for _ in range(2 if extra else 0):
            st, _ = lab.run(st)
        after = lab.test(st)
        r = {"rest_units": bench.REST + extra, **bench.judge({"seed": seed, "before": first, "after": after, "lost": lab.lost, "finite": lab.finite}), "D_each": after["D_to_C"], "B_each": after["B_to_A"]}
        out["tests"].append(r)
        save(out)
        say(f"rest {r['rest_units']}: B {r['B_after']:.2f}, D {r['D_after']:.2f}, t {r['t']:.1f}")
    del st
    out["D_contest_order"] = {name: tr.contest_order(lab, trained, cue) for name, cue in (("with_C", "C"), ("without_C", ""))}
    assert np.allclose(out["D_contest_order"]["with_C"], out["tests"][0]["D_each"]), "not the contest test"
    say("D in the contest order", {k: (round(float(np.mean(v)), 2), round(float(np.std(v, ddof=1) / 8**0.5), 2)) for k, v in out["D_contest_order"].items()}, "(mean, standard error)")
    save(out)
    p = out["random_schedule"] = tr.probe(lab, trained, 3000 + seed)
    say("B minus sham", p["B_minus_sham"], "D minus sham", p["D_minus_sham"])
    m, (lo, hi) = p["D_minus_sham"]["mean"], p["D_minus_sham"]["ci95"]
    out["verdict"] = "depends on the schedule" if -2 < lo and hi < 2 else "suppression" if m <= -2 and hi < 0 else "undetermined"
    save(out)
    out["free"] = f = watch(tr.frozen_lab(bench, lab), trained)
    say(f"without cues: sd {f['sd_hz']:.2f} Hz, peak {f['peak_hz']:.2f} Hz, share 3-6 Hz {f['share_of_power']['3_6']:.2f}, E {f['rate_E']:.2f}")
    out.update(lost=lab.lost, finite=bool(lab.finite))
    say("verdict", out["verdict"], "lost", lab.lost)
    return out


def numbers(x, key):
    """every value stored under ``key`` anywhere in ``x``"""
    if isinstance(x, dict):
        return [v for k, v in x.items() if k == key] + [n for v in x.values() for n in numbers(v, key)]
    return [n for v in x for n in numbers(v, key)] if isinstance(x, list) and x and isinstance(x[0], dict) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=tuple(PLAN))
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--depth", type=int)
    ap.add_argument("--share", type=float, default=0.25, help="share of the cells of a type that may spike in one step")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seeds, depth = a.seeds or PLAN[a.what][0], a.depth or PLAN[a.what][1]
    if a.depth and a.what in ("check", "networks"):
        ap.error(f"{a.what} has fixed depths")
    tr.SHARE = a.share
    bench = tr.load_bench()
    git = lambda *x: subprocess.run(["git", "-C", str(tr.HERE), *x], capture_output=True, text=True, check=True).stdout.strip()
    head = {"what": a.what, "commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")), "device": jax.local_devices()[0].platform,
            "share": a.share, "block": 64, "bin_ms": 5, "sha256": {f: hashlib.sha256((tr.HERE / f).read_bytes()).hexdigest() for f in ("trained.py", "stage1.py")},
            "genomes": {n: json.loads((tr.HERE / "genomes" / f"{n}.json").read_text()) for n in ("G274", "K1_2", "K1_3", "K2_d12")}}
    rows = []

    def write(partial=None):
        mem = jax.local_devices()[0].memory_stats() or {}
        a.out.write_text(json.dumps({**head, "peak_GB": round(mem.get("peak_bytes_in_use", 0) / 1e9, 3), "rows": rows + ([partial] if partial else [])}) + "\n")

    for seed in seeds:
        if a.what == "check":
            rows.append(check(bench, seed))
        elif a.what == "copies":
            rows.append(copies(bench, seed, depth, write))
        elif a.what == "controls":
            rows.append(controls(bench, seed, depth, write))
        elif a.what == "phase":
            rows.append(phase(bench, seed, depth, write))
        else:
            for name, d, learn in NETWORKS:
                rows.append(network(bench, name, d, seed, learn))
                write()
        write()
    assert not any(numbers(rows, "lost") + numbers(rows, "lost_training")) and all(numbers(rows, "finite")), "lost spikes or a voltage that is not finite: repeat with a larger --share"
    assert all(r.get("reproduced", True) for r in rows), "the published numbers are not reproduced"


if __name__ == "__main__":
    main()
