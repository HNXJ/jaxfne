"""Criteria S1 to S6 of README.md on the outputs of ``level_response.py``.

Every prediction is made twice: with the slopes the cells have in their network (``insitu_slope.py``) and with those of unconnected cells.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import ladder

S2_LIMIT, S2_MEDIAN, S3_LIMIT, S6_LIMIT = 1.12, 1.05, 1.25, 0.03


def prediction(design: dict, cells: dict, rates, case, gain: float, k=(1.0, 1.0)):
    """Relative E response of every level, and the change of the inhibitory over that of the E rate (both in Hz)."""
    at = ladder.at_point(design, cells, rates, k)
    c = np.array([ladder.level_lambda(at, case[0], lev, 0.0, case[1])[0, 1, 0].real for lev in range(design["args"]["d"] + 1)])
    return gain * k[0] * cells["E"]["external"] * ladder.amplification(at, *case), c / (1 + at["D"])


def load(design: dict, cells: dict, runs: list[Path], in_network: dict, rates_of: dict | None = None) -> dict:
    """Case ``(ratio, shuffled)`` to one row per seed; ``in_network``: genome name to the two slope ratios of ``insitu_slope.py``.

    The prediction takes the mean rates from the run itself, or from ``rates_of`` (genome name to rates).
    """
    out: dict = {}
    for path in sorted(runs):
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        g, rates = meta["genome"], meta["rates_hz"]
        case = (float(g["name"].split("_")[1][1:]), "shuffled" in g["name"])
        x = np.array([z["response"][z["level"] == lev] for lev in range(g["d"] + 1)])  # level, repeat, cell type
        m = x.mean(1)
        row = {"seed": g["seed"], "rates": rates, "response": m[:, 0], "se": x[:, :, 0].std(1, ddof=1) / np.sqrt(x.shape[1]),
               "i_over_e": m[:, 1] * rates[1] / (m[:, 0] * rates[0])}
        for label, k in (("network", in_network[g["name"]]), ("unconnected", (1.0, 1.0))):
            row[label], row[label + "_i_over_e"] = prediction(design, cells, rates_of[g["name"]] if rates_of else rates, case, meta["gain"], k)
        out.setdefault(case, []).append(row)
    return out


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def evaluate(data: dict, seeds, cases, fano: dict | None = None) -> dict:
    """``seeds``, ``cases``: the runs that must be there. ``fano``: case to the seed mean of ``F_l`` from spontaneous runs."""
    out: dict = {"cases": {}}
    err: dict = {"network": [], "unconnected": [], "flat": []}
    inhibition, link = [], []
    for case, rows in sorted(data.items()):
        R = np.array([r["response"] for r in rows])
        mean, top = R.mean(0), R[:, -1] / R[:, 0]
        if (mean <= 0).any():
            raise ValueError(f"case {case}: a mean response is not positive: {mean}")
        v = {"seeds": [r["seed"] for r in rows], "rates_hz": [r["rates"] for r in rows], "response": R.tolist(),
             "se_within": [r["se"].tolist() for r in rows], "mean": mean.tolist(), "top_over_bottom": top.tolist()}
        for label in ("network", "unconnected"):
            pred = np.mean([r[label] for r in rows], 0)
            err[label].append(np.log(mean / pred))
            v[label], v["factor_" + label] = pred.tolist(), (mean / pred).tolist()
        err["flat"].append(np.log(mean) - np.log(mean).mean())
        got, want = (np.mean([r[k] for r in rows], 0) for k in ("i_over_e", "network_i_over_e"))
        v["i_over_e"], v["i_over_e_predicted"] = got.tolist(), want.tolist()
        inhibition.append(got - want)
        if case[1]:
            v["direction"] = bool(mean[:-1].max() / mean[:-1].min() <= S3_LIMIT)
        elif case[0] == 1.0:
            v["direction"] = bool(1 / S3_LIMIT < top.mean() < S3_LIMIT)
        else:
            v["direction"] = bool((top > 2).all() if case[0] < 1 else (top < 0.5).all())
        if fano and case in fano:
            link.append(np.log([mean**2, fano[case]]))
        out["cases"][f"{case[0]:g}{' shuffled' if case[1] else ''}"] = v
    full = out["complete"] = set(data) == set(cases) and all(v["seeds"] == list(seeds) for v in out["cases"].values())
    e = {k: np.concatenate(x) for k, x in err.items()}
    size, off = np.abs(e["network"]), np.abs(np.concatenate(inhibition))
    out["S1"] = {"pass": bool(full and all(v["direction"] for k, v in out["cases"].items() if "shuffled" not in k))}
    out["S2"] = {"levels": int(size.size), "largest_factor": float(np.exp(size.max())), "median_factor": float(np.exp(np.median(size))),
                 "pass": bool(full and size.max() <= np.log(S2_LIMIT) and np.median(size) <= np.log(S2_MEDIAN))}
    shuffled = [v["direction"] for k, v in out["cases"].items() if "shuffled" in k]
    out["S3"] = {"pass": bool(full and all(shuffled)) if shuffled else None}
    r = {k: rms(x) for k, x in e.items()}
    out["S4"] = {f"rms_{k}": x for k, x in r.items()} | {"pass": bool(full and 2 * r["network"] < r["unconnected"] and 4 * r["network"] < r["flat"])}
    if link:
        square, var = np.concatenate(link, axis=1)  # ln of response^2 and of F, all levels and cases
        spread, alone = np.std(square - var), np.std(var)
        out["S5"] = {"levels": int(var.size), "sd_ln_ratio": float(spread), "sd_ln_F": float(alone),
                     "pass": bool(full and spread <= np.log(1.5) and 3 * spread < alone)}
    out["S6"] = {"largest_difference": float(off.max()), "pass": bool(full and off.max() <= S6_LIMIT)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("design", type=Path)
    ap.add_argument("cells", type=Path)
    ap.add_argument("runs", type=Path, help="folder")
    ap.add_argument("--in-network", type=Path, required=True, help="folder with the outputs of insitu_slope.py for this design")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--cases", nargs="+", required=True, help="0.5, 1, 2 or 0.5s (shuffled)")
    ap.add_argument("--fano", type=Path, help="output of evaluate.py for the same design")
    ap.add_argument("--seed-1-rates", action="store_true", help="predict with the mean rates of the slope runs instead of those of the scored runs")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    design, cells = json.loads(a.design.read_text()), json.loads(a.cells.read_text())
    slopes = [json.loads(p.read_text()) for p in a.in_network.glob("*.json")]
    k = {s["genome"]: s["ratio"] for s in slopes}
    fano = None
    if a.fano:
        fano = {(float(c.split()[0]), "shuffled" in c): np.array(v["F_mean"]) for c, v in json.loads(a.fano.read_text())["cases"].items()}
    cases = [(float(c.rstrip("s")), c.endswith("s")) for c in a.cases]
    res = evaluate(load(design, cells, list(a.runs.glob("*.npz")), k, {s["genome"]: s["rates_hz"] for s in slopes} if a.seed_1_rates else None), a.seeds, cases, fano)
    print("complete:", res["complete"])
    for name, v in res["cases"].items():
        print(f"{name}: seeds {v['seeds']}, top over bottom {np.round(v['top_over_bottom'], 2)}, direction as predicted: {v['direction']}")
        for label in ("mean", "network", "factor_network", "factor_unconnected", "i_over_e", "i_over_e_predicted"):
            print(f"   {label:20s}" + " ".join(f"{x:7.3f}" for x in v[label]))
    for c in ("S1", "S2", "S3", "S4", "S5", "S6"):
        if c in res:
            print(c, json.dumps(res[c]))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
