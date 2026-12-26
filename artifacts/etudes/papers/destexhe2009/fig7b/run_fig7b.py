"""Destexhe (2009), Fig. 7B: do rebound-bursting cells keep a small cortical network active?

Scored by CRITERIA_FIG7B.md; ``--design followup`` is scored by CRITERIA_FIG7B_FOLLOWUP.md.

    python run_fig7b.py --out DIR                          # the registered design
    python run_fig7b.py --out DIR --design followup
    python run_fig7b.py --out DIR --seeds 901 --t-ms 300   # smoke; never scored
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))

import destexhe_api as D  # noqa: E402

N_E, N_I = 400, 100
PROBABILITY = 0.08
P_LTS = 0.05
N_KICKED = 100
KICK_SOURCES = 20
KICK_INTERVAL_MS = 70.0
T_MS = 5000.0
ALIVE_MS = 200.0
LATE_MS = 2000.0
SEEDS = tuple(range(201, 211))
FOLLOWUP_SEEDS = tuple(range(301, 341))
ARMS = {"none": (1.0, 5.0), "lts": (20.0, 0.0), "b0": (1.0, 0.0)}  # marked cells' (a nS, b pA)
RUNS = (("none", 0.1), ("lts", 0.1), ("b0", 0.1), ("none", 0.05), ("lts", 0.05))
PAPER_CV = 2.07


def marked_cells(seed):
    """Indices of the excitatory cells that the arms change, each with probability P_LTS."""
    return np.flatnonzero(np.random.default_rng([7, int(seed)]).uniform(size=N_E) < P_LTS)


def with_arm(model, arm, seed):
    """Copy of the model with the marked cells' a and b set to the arm's values."""
    import dataclasses

    emitter = model.params["emitter"]
    if tuple(emitter.labels) != ("E",) * N_E + ("PV",) * N_I:
        raise ValueError("expected the excitatory cells first")
    idx = marked_cells(seed)
    a, b = ARMS[arm]
    emitter = emitter._replace(a_nS=emitter.a_nS.at[idx].set(a), b_pA=emitter.b_pA.at[idx].set(b))
    return dataclasses.replace(model, params={**model.params, "emitter": emitter})


def simulate(model, seed, dt_ms, t_ms):
    """Spikes (steps, cells) of one run: kick for 50 ms, then no input."""
    import jaxfne as jtfne
    from jaxfne._construct_adex import adex_external_drive_kwargs, adex_kernel_args
    from jaxfne.emitters_adex import simulate_adex

    drive = {"n_sources": KICK_SOURCES, "rate_hz": 1000.0 / KICK_INTERVAL_MS, "weight_nS": D.GE_NS,
             "mechanism": "ampa", "target_cell_types": ["E"], "delay_ms": D.DELAY_MS, "seed": int(seed),
             "t_start_ms": 0.0, "t_stop_ms": D.KICK_MS}
    sim = jtfne.Simulation(duration_ms=t_ms, dt_ms=dt_ms, poisson_drive=drive)
    kwargs = adex_kernel_args(model, dt_ms, dtype=sim.resolved_runtime.actual_dtype)
    kick = {**adex_external_drive_kwargs(model, sim), "ext_targets": np.arange(N_KICKED)}
    out = simulate_adex(**kwargs, **kick, n_steps=sim.n_steps, dt_ms=dt_ms, record_v=False)
    return np.asarray(out["spikes"], dtype=bool)


def measure(spikes, dt_ms, seed):
    """Survival time, state at the end and the paper's two statistics for one run."""
    active = np.flatnonzero(spikes.any(axis=1))
    free = spikes[int(round(D.KICK_MS / dt_ms)):]
    seconds = free.shape[0] * dt_ms / 1000.0
    late = spikes[-int(round(LATE_MS / dt_ms)):]
    row = {
        "survival_ms": float((active[-1] + 1) * dt_ms) if active.size else 0.0,
        "alive": bool(spikes[-int(round(ALIVE_MS / dt_ms)):].any()),
        "cv": float(D.cv_isi(free, dt_ms)),
        "cc": float(D.pairwise_cc(free, dt_ms, seed=int(seed))),
        "late_cv": float(D.cv_isi(late, dt_ms)),
        "late_cc": float(D.pairwise_cc(late, dt_ms, seed=int(seed))),
        "rate_e_hz": float(free[:, :N_E].sum() / N_E / seconds),
        "rate_i_hz": float(free[:, N_E:].sum() / N_I / seconds),
        "spikes_sha256": hashlib.sha256(np.packbits(spikes).tobytes()).hexdigest(),
    }
    return {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in row.items()}


def score(rows):
    """Apply CRITERIA_FIG7B.md to the stored rows."""
    def table(arm, dt_ms):
        return {r["seed"]: r for r in rows if r["arm"] == arm and r["dt_ms"] == dt_ms}

    def longer(other, dt_ms):
        lts, ref = table("lts", dt_ms), table(other, dt_ms)
        if set(lts) != set(SEEDS) or set(ref) != set(SEEDS):
            raise ValueError("the score needs every registered seed in both arms")
        return sum(lts[s]["survival_ms"] > ref[s]["survival_ms"] for s in SEEDS)

    alive = {arm: sum(r["alive"] for r in table(arm, 0.1).values()) for arm in ARMS}
    kept = [r for r in table("lts", 0.1).values() if r["alive"]]
    enough = len(kept) >= 3
    cv = float(np.median([r["cv"] for r in kept])) if enough else None
    cc = float(np.median([r["cc"] for r in kept])) if enough else None
    s1, s2 = longer("none", 0.1), longer("b0", 0.1)
    rules = {
        "S1": s1 >= 9,
        "S2": s2 >= 9,
        "S3": alive["lts"] >= 8 and alive["none"] <= 2,
        "S4": enough and abs(cv - PAPER_CV) <= 0.1 * PAPER_CV and 0.0 <= cc <= 0.1,
    }
    if not rules["S1"]:
        lesson = "fails"
    elif not rules["S2"]:
        lesson = "partly"
    else:
        lesson = "holds" if rules["S3"] and rules["S4"] else "holds with a condition"
    return {"rules": rules, "lesson": lesson, "longer_than_none": s1, "longer_than_b0": s2, "alive": alive,
            "median_cv": cv, "median_cc": cc, "longer_than_none_half_step": longer("none", 0.05)}


def sustained(row):
    """Asynchronous irregular activity at the end of the run, by the paper's own limits (CV above 1, correlation below 0.1)."""
    return bool(row["alive"] and row["late_cv"] is not None and row["late_cv"] > 1.0
                and row["late_cc"] is not None and row["late_cc"] < 0.1)


def score_followup(rows):
    """Apply CRITERIA_FIG7B_FOLLOWUP.md to the stored rows."""
    from scipy.stats import binomtest

    def states(arm, dt_ms):
        kept = {r["seed"]: sustained(r) for r in rows if r["arm"] == arm and r["dt_ms"] == dt_ms}
        if set(kept) != set(FOLLOWUP_SEEDS):
            raise ValueError("the score needs every registered seed in every arm")
        return kept

    def paired(other, dt_ms):
        lts, ref = states("lts", dt_ms), states(other, dt_ms)
        gained = sum(lts[s] and not ref[s] for s in FOLLOWUP_SEEDS)
        lost = sum(ref[s] and not lts[s] for s in FOLLOWUP_SEEDS)
        p = float(binomtest(gained, gained + lost, 0.5, alternative="greater").pvalue) if gained + lost else 1.0
        return {"gained": gained, "lost": lost, "p": p}

    tests = {"none": paired("none", 0.1), "b0": paired("b0", 0.1), "none_half_step": paired("none", 0.05)}
    count = {f"{arm}@{dt_ms}": sum(states(arm, dt_ms).values()) for arm, dt_ms in RUNS}
    kept = [r for r in rows if r["arm"] == "lts" and r["dt_ms"] == 0.1 and sustained(r)]
    cv = float(np.median([r["cv"] for r in kept])) if kept else None
    cc = float(np.median([r["cc"] for r in kept])) if kept else None
    n = len(FOLLOWUP_SEEDS)
    rules = {
        "F1": tests["none"]["p"] <= 0.01,
        "F2": tests["b0"]["p"] <= 0.01,
        "F3": tests["none_half_step"]["p"] <= 0.01,
        "F4": count["lts@0.1"] > n / 2 and count["none@0.1"] < n / 2,
        "F5": bool(kept) and abs(cv - PAPER_CV) <= 0.1 * PAPER_CV and 0.0 <= cc <= 0.1,
    }
    if not rules["F1"]:
        lesson = "fails"
    elif not (rules["F2"] and rules["F3"]):
        lesson = "partly"
    else:
        lesson = "holds" if rules["F4"] and rules["F5"] else "holds with a condition"
    return {"rules": rules, "lesson": lesson, "tests": tests, "sustained": count, "median_cv": cv, "median_cc": cc}


DESIGNS = {
    "registered": {"criteria": "CRITERIA_FIG7B.md", "seeds": SEEDS, "file": "fig7b.json", "score": score},
    "followup": {"criteria": "CRITERIA_FIG7B_FOLLOWUP.md", "seeds": FOLLOWUP_SEEDS, "file": "fig7b_followup.json",
                 "score": score_followup},
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--design", choices=sorted(DESIGNS), default="registered")
    ap.add_argument("--seeds", type=int, nargs="+", help="smoke runs only")
    ap.add_argument("--t-ms", type=float, default=T_MS)
    args = ap.parse_args(argv)
    design = DESIGNS[args.design]
    scored = args.seeds is None and args.t_ms == T_MS
    seeds = design["seeds"] if args.seeds is None else args.seeds
    if not scored and set(seeds) & {*SEEDS, *FOLLOWUP_SEEDS}:
        ap.error("scored seeds run only in their full design")
    target = args.out / (design["file"] if scored else "smoke.json")
    if target.exists():
        ap.error(f"{target} exists")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        base = D.build_spec(n_rs=N_E, n_fs=N_I, seed=seed, probability=PROBABILITY)
        for arm, dt_ms in RUNS:
            start = time.time()
            spikes = simulate(with_arm(base, arm, seed), seed, dt_ms, args.t_ms)
            row = {"seed": seed, "arm": arm, "dt_ms": dt_ms, "n_marked": int(marked_cells(seed).size),
                   **measure(spikes, dt_ms, seed)}
            rows.append(row)
            with target.with_suffix(".jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({**row, "wall_s": round(time.time() - start, 1)}), flush=True)
    result = {"criteria": design["criteria"] if scored else None, "git_sha": D.lane_kit.git_sha(ROOT),
              "t_ms": args.t_ms, "rows": rows}
    if scored:
        result["score"] = design["score"](rows)
        print(json.dumps(result["score"], indent=2))
    target.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
