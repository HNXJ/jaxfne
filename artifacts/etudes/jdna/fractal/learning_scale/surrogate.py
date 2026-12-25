"""Tests 7 and 8 (SPEC.md, sections 21 and 22): an E->E rule with a resting weight, on the CPU.

The network is genome H at depth 6 (5,184 cells) with the learned in-group inputs, the link and the cross level of depth 12:
in-group levels 0..4 are the kernel's own, levels 5..10 are extra inputs from random cells of the same group with the delays of
those levels, and the link and the cross level get the delays of levels 11 and 12. Cells, bytes, hashes and the additive rule are the kernel's.

usage: surrogate.py run ARM SEED --out OUT.json      ARM: paired | unpaired | additive | stronger | together | untrained
       surrogate.py verdict OUT.json ... --out OUT.json [--test 7 | 8]
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4]))
from jaxfne.experimental_hpc import fractal_jdna as fj  # noqa: E402

TREE, DEPTH = 6, 12  # levels built, levels whose learned input is carried
CUE = {"A": 1, "C": 4, "": 0}  # bit k drives group k of A, B, C, D
PAIRED, ALONE, ALL = (3, 0, 4, 0, 8, 0), (1, 0, 2, 0, 4, 0, 8, 0), (15, 0)
GATED = dict(ap=0.1 * 5 / 255, am=0.0, h=0.1, gate=0.2)  # a byte is drawn to 5 * min(x_pre, 1)
ADDITIVE = dict(ap=0.002, am=0.0021, h=0.0, gate=0.2)
# arm: rule, cues of a round, rounds, (E->PV nS, PV pA) with the PV rate of the untrained network kept
ARMS = {
    "paired": (GATED, PAIRED, 60, (0.3, 173.0)),
    "unpaired": (GATED, ALONE, 60, (0.3, 173.0)),
    "additive": (ADDITIVE, PAIRED, 60, (0.3, 173.0)),
    "stronger": (ADDITIVE, PAIRED, 20, (0.6, 161.0)),
    "together": (GATED, ALL, 60, (0.3, 173.0)),
    "untrained": (GATED, PAIRED, 0, (0.3, 173.0)),
}
SEEDS = {7: tuple(range(31, 37)), 8: tuple(range(41, 53))}
DECIDING = {7: ("paired", "unpaired", "additive"), 8: ("paired", "unpaired", "untrained")}
TIMES = (1, 8, 16, 32)  # s of plasticity without cues after training
TICK = 200  # windows of 5 ms per second


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def library(folder: str):
    so = Path(folder) / "surrogate.so"
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(HERE / "surrogate.c"), "-lm"], check=True)
    return ctypes.CDLL(str(so))


def genome(seed: int, e_pv: float, pv_pA: float):
    raw = json.loads((HERE / "genomes" / "H.json").read_text())
    raw["module"][1]["i_ext_pA"], raw["conns"][2]["weight_nS"] = pv_pA, e_pv
    raw["conns"].append(dict(raw["conns"][0], k0=DEPTH - TREE, rho=0))  # placeholder edges for levels 5..10
    return fj.FractalGenome.from_dict({**raw, "d": TREE, "seed": seed})


class Net:
    def __init__(self, lib, seed: int, rule: dict, e_pv: float, pv_pA: float):
        g = genome(seed, e_pv, pv_pA)
        sim = fj.FractalSim(g, fj.SimConfig(plasticity="byte", v_init="spread", max_spikes=256, block=64))
        net = sim.net
        self.lib, self.rule, self.N = lib, rule, net.n_cells
        ed, rules, modules = fj.enumerate_edges(g), {r.rid: r for r in net.rules}, net.n_modules
        level = np.array([rules[k].level for k in ed["rule"]])
        conn = np.array([rules[k].conn for k in ed["rule"]])
        rng, group = np.random.default_rng(99 + seed), np.arange(self.N) // net.n_mod // (modules // 4)
        extra = np.flatnonzero(conn == 3)
        by_post = extra[np.argsort(ed["post"][extra], kind="stable")]
        for c in range(DEPTH - TREE):
            o = by_post[c :: DEPTH - TREE]  # one input per cell; sources are the cells of the group, permuted
            for k in range(4):
                z = o[group[ed["post"][o]] == k]
                ed["pre"][z] = rng.permutation(ed["post"][z])
            level[o] = TREE - 1 + c
        level = np.where((conn == 0) & (level >= TREE - 1), level + DEPTH - TREE, level)
        delay = np.where(np.isin(conn, (0, 3)), 5 + 5 * level, ed["delay_steps"])
        o = np.argsort(ed["pre"], kind="stable")
        ed, level, conn, delay = {k: v[o] for k, v in ed.items()}, level[o], conn[o], delay[o]

        def ints(a):
            return np.ascontiguousarray(a).astype(np.int32)

        plastic = np.isin(conn, (0, 3))
        scale = np.array([rules[k].byte_scale for k in ed["rule"]])
        self.L = int(delay.max()) + 1
        rows = np.flatnonzero(plastic)
        into = rows[np.argsort(ed["post"][rows], kind="stable")]
        self.edges = [
            ints(np.r_[0, np.cumsum(np.bincount(ed["pre"], minlength=self.N))]), ints(ed["post"]), ints(ed["receptor"]), ints(delay),
            ints(np.where(plastic, scale, ed["weight_units"])), ints(np.where(plastic, np.cumsum(plastic) - 1, -1)),
            ed["synapse"].astype(np.uint32), np.array([rules[k].wkey for k in ed["rule"]], np.uint32),
            ints(np.r_[0, np.cumsum(np.bincount(ed["post"][into], minlength=self.N))]), ints(into), ints(ed["pre"][into]),
        ]
        self.W0 = (ed["weight_units"][plastic] // scale[plastic]).astype(np.uint8)
        col = sim._param_cols
        self.par = np.concatenate([np.asarray(col[k], np.float32) for k in ("Delta_mV", "a_nS", "b_pA")])
        self.base, self.V0 = np.asarray(sim.i_ext, np.float32), np.asarray(sim.init()["V"], np.float32)
        pair = (0, 1, 2, 3) if seed % 2 == 0 else (2, 3, 0, 1)
        label = np.array([pair.index(k) for k in range(4)])[group]
        exc = np.array([c.excitatory for c in g.module])[np.asarray(sim.type_index)]
        self.grp, self.bin = ints(np.where(exc, label, -1)), ints(label + 4 * ~exc)
        self.sizes = np.bincount(self.bin, minlength=8)
        self.level, self.to = level[plastic], label[ed["post"][plastic]]
        self.trace = float(np.exp(-0.1 / g.tau_trace_ms))

    def init(self) -> dict:
        def zero(t=np.float32):
            return np.zeros(self.N, t)

        return dict(V=self.V0.copy(), w=zero(), ref=zero(np.int32), ge=zero(), gi=zero(), x=zero(),
                    ring=np.zeros(self.L * 2 * self.N, np.int32), t=np.zeros(1, np.int32), W=self.W0.copy())

    def go(self, st: dict, codes, plastic: bool, gated=None):
        """codes: one cue code per 5 ms. Returns the new state and the rate (Hz) of A, B, C, D (E cells) and of their PV cells."""
        st, codes = {k: v.copy() for k, v in st.items()}, np.array(codes, np.int32)
        count, gated, f, r = np.zeros((len(codes), 8), np.int32), np.zeros(2) if gated is None else gated, ctypes.c_float, self.rule
        self.lib.run(self.N, self.L, len(codes), ptr(codes), int(plastic), ptr(self.par), ptr(self.base), ptr(self.grp), ptr(self.bin),
                     *map(ptr, self.edges), f(np.exp(-0.1 / 5.0)), f(self.trace), f(r["ap"]), f(r["am"]), f(r["h"]), f(r["gate"]),
                     *(ptr(st[k]) for k in ("V", "w", "ref", "ge", "gi", "x", "ring", "t", "W")), ptr(count), ptr(gated))
        assert np.isfinite(st["V"]).all()
        return st, count / (self.sizes * 0.005)

    def bytes(self, st: dict) -> dict:
        W, link, first = st["W"], self.level == DEPTH - 1, self.to < 2
        into_b = link & (self.to == 1)
        return dict(in_group=float(W[self.level < DEPTH - 1].mean()), A_B=float(W[link & first].mean()), C_D=float(W[link & ~first].mean()),
                    into_B=float(W[into_b].mean()), cross=float(W[self.level == DEPTH].mean()), largest=int(W.max()))


def probe(net: Net, st: dict, key: int) -> dict:
    """Frozen copy: 2 s to settle, sd of the 50 ms rates over 3 s, then 24 cues each to A, C and nothing, 1.5 s apart."""
    st, _ = net.go(st, [0] * 2 * TICK, False)
    gated = np.zeros(2)
    st, y = net.go(st, [0] * 3 * TICK, False, gated)
    order = [str(q) for _ in range(6) for q in np.random.default_rng(key).permutation(["A", "C", ""] * 4)]
    _, z = net.go(st, [c for q in order for c in [0] * 300 + [CUE[q]] * 10], False)
    gain = z.reshape(len(order), 310, 8)
    gain = gain[:, 300:].mean(1) - gain[:, 290:300].mean(1)
    pick = {q: gain[np.array(order) == q] for q in CUE}

    def answer(q, col):
        a, b = pick[q][:, col], pick[""][:, col]
        return float(a.mean() - b.mean()), float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))

    (B, se_B), (D, se_D) = answer("A", 1), answer("C", 3)
    return dict(sd=float(y[:, :4].reshape(-1, 10, 4).mean(1).std(0).mean()), E=float(y[:, :4].mean()), PV=float(y[:, 4:].mean()),
                B=B, se_B=se_B, D=D, se_D=se_D, gate_open=float(gated[1] / max(gated[0], 1)))


def simulate(lib, arm: str, seed: int) -> dict:
    rule, cues, rounds, drive = ARMS[arm]
    net = Net(lib, seed, rule, *drive)
    st, _ = net.go(net.init(), [0] * 120, True)
    out = dict(arm=arm, seed=seed, rule=rule, rounds=rounds, e_pv=drive[0], before=dict(net.bytes(st), **probe(net, st, 21000 + seed)), after=[])
    st, _ = net.go(st, [c for q in cues for c in [q] * 10] * rounds, True)
    last = 0
    for t in TIMES:
        st, _ = net.go(st, [0] * TICK * (t - last), True)
        last = t
        out["after"].append(dict(s=t, **net.bytes(st), **probe(net, st, 21000 + seed)))
        print(arm, seed, {k: round(v, 3) for k, v in out["after"][-1].items()}, flush=True)
    if arm == "paired":  # reported only: cues to one group, plasticity on
        for name, code, k in (("A alone", 1, 60), ("B alone", 2, 20)):
            s, _ = net.go(st, ([0] * 120 + [code] * 10) * k, True)
            s, _ = net.go(s, [0] * TICK, True)
            out[f"{k} cues to {name}"] = dict(net.bytes(s), **probe(net, s, 21000 + seed))
    return out


def quiet(r: dict) -> bool:
    return all(q["sd"] <= 1.0 for q in r["after"])


def failed(r: dict, B_before: float) -> list:
    """Limits of section 21 that one paired network misses."""
    q = r["after"]
    B, D = (float(np.mean([p[k] for p in q])) for k in "BD")
    link = q[0]["A_B"]
    limits = {
        "sd": quiet(r),
        "byte": all(3.3 / 1.3 <= p["in_group"] <= 3.3 * 1.3 for p in q),
        "held": all(abs(p[k] - q[0][k]) <= 0.05 * link for p in q for k in ("in_group", "A_B", "C_D")),
        "B": B >= 2.0 and B >= 3 * B_before,
        "last B": q[-1]["B"] > 1.65 * q[-1]["se_B"],
        "D": D <= B / 2,
    }
    return [k for k, ok in limits.items() if not ok]


def unlearned(r: dict, paired: dict) -> bool:
    """The unpaired network is quiet, has no A-B link and does not recall."""
    first = paired["after"][0]["A_B"]
    B, B_paired = (float(np.mean([p["B"] for p in q["after"]])) for q in (r, paired))
    return quiet(r) and all(p["A_B"] <= first / 4 and p["into_B"] <= first / 4 for p in r["after"]) and B <= B_paired / 2


def verdict(runs: list, test: int) -> dict:
    """Sections 21 and 22: paired networks that pass, and the validity points."""
    seeds = SEEDS[test]
    assert len({(r["arm"], r["seed"]) for r in runs}) == len(runs), "a network is given twice"
    by = {a: {r["seed"]: r for r in runs if r["arm"] == a} for a in ARMS}
    if any(set(by[a]) != set(seeds) for a in DECIDING[test]):
        return dict(verdict="no verdict", reason="a deciding arm lacks a seed or has another one")
    before = {s: by["paired"][s]["before"]["B"] if test == 7 else float(np.mean([q["B"] for q in by["untrained"][s]["after"]])) for s in seeds}
    misses = {s: failed(by["paired"][s], before[s]) for s in seeds}
    unpaired = {s: unlearned(by["unpaired"][s], by["paired"][s]) for s in seeds}
    additive = {s: not quiet(r) or r["after"][-1]["in_group"] > 1.3 * r["after"][0]["in_group"] for s, r in by["additive"].items()}
    n, valid = sum(not m for m in misses.values()), all(unpaired.values()) and (test == 8 or sum(additive.values()) >= 5)
    burst = any("sd" in m for m in misses.values())
    enough = n == 6 or (n == 5 and not burst) if test == 7 else n >= 10 and not burst
    label = "no verdict" if not valid else "supported" if enough else "refuted" if n <= len(seeds) // 2 else "undetermined"
    return dict(test=test, verdict=label, passed=n, of=len(seeds), missed=misses, B_before=before, unpaired_valid=unpaired, additive_fails=additive)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "verdict"))
    p.add_argument("what", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--test", type=int, choices=(7, 8), default=8)
    a = p.parse_args()
    if a.mode == "run":
        with tempfile.TemporaryDirectory() as folder:
            out = simulate(library(folder), a.what[0], int(a.what[1]))
    else:
        runs = [json.loads(Path(f).read_text()) for f in a.what]
        out = dict(**verdict(runs, a.test), runs=runs)
        print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
    Path(a.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
