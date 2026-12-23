"""Criteria R1 to R4 of README.md on a folder of runs named ``<genome>_s<seed>.npz``."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

import ladder

WINDOW_MS = 500.0
CASES = ((0.5, False), (1.0, False), (2.0, False), (0.5, True))


def ln_rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def evaluate(design: dict, cells: dict, runs: list[Path]) -> dict:
    target = np.array([design["args"]["re"], design["args"]["ri"]], float)
    data: dict = {c: [] for c in CASES}
    for path in sorted(runs):
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        g = meta["genome"]
        F, dof = ladder.measured(z["counts"][:, 0, :], g["b"], g["d"], meta["bin_ms"], WINDOW_MS)
        case = (float(g["name"].split("_")[1][1:]), "shuffled" in g["name"])
        data[case].append({"seed": g["seed"], "F": F, "dof": dof, "rates": np.array(meta["rates_hz"])})
    out: dict = {"cases": {}}
    logs, flat, one, sized = [], [], [], []
    for case, rows in data.items():
        F = np.array([r["F"] for r in rows])
        rates = np.array([r["rates"] for r in rows])
        P = np.mean([ladder.predicted(ladder.at_point(design, cells, r), *case, WINDOW_MS) for r in rates], 0)
        det = ladder.dets(ladder.at_point(design, cells), *case)
        mean = F.mean(0)
        ratio = np.log(mean / P)
        logs.append(ratio)
        flat.append(np.log(mean) - np.log(mean).mean())
        one.append(np.log(mean))
        sized.append(ratio[det >= 3])
        out["cases"][f"{case[0]:g}{' shuffled' if case[1] else ''}"] = {
            "seeds": [r["seed"] for r in rows], "rates_hz": rates.tolist(), "rates_ok": bool((abs(rates / target - 1) <= 0.15).all()),
            "F": F.tolist(), "F_mean": mean.tolist(), "F_se": (F.std(0, ddof=1) / np.sqrt(len(rows))).tolist(),
            "F_predicted": P.tolist(), "determinant": det.tolist(), "factor": np.exp(ratio).tolist()}
    c = {k: np.array(v["F"]) for k, v in out["cases"].items()}
    up, down = c["0.5"][:, -1] / c["0.5"][:, 0], c["2"][:, 0] / c["2"][:, -1]
    mid = float(np.mean(c["1"][:, -1] / c["1"][:, 0]))
    sized = np.concatenate(sized)
    sh = c["0.5 shuffled"].mean(0)[:-1]
    rms = [ln_rms(np.concatenate(x)) for x in (logs, flat, one)]
    out["R1"] = {"up": up.tolist(), "down": down.tolist(), "at_r_star": mid,
                 "pass": bool((up > 3).all() and (down > 3).all() and 1 / 1.6 < mid < 1.6)}
    out["R2"] = {"levels": int(sized.size), "largest_factor": float(np.exp(abs(sized).max())), "median_factor": float(np.exp(np.median(abs(sized)))),
                 "pass": bool(abs(sized).max() <= np.log(1.5) and np.median(abs(sized)) <= np.log(1.25))}
    out["R3"] = {"spread": float(sh.max() / sh.min()), "pass": bool(sh.max() / sh.min() <= 1.5)}
    out["R4"] = {"rms_theory": rms[0], "rms_flat": rms[1], "rms_one": rms[2], "pass": bool(2 * rms[0] < min(rms[1:]))}
    out["rates_ok"] = all(v["rates_ok"] for v in out["cases"].values())
    out["runs"] = sum(len(v["seeds"]) for v in out["cases"].values())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("design", type=Path)
    ap.add_argument("cells", type=Path)
    ap.add_argument("runs", type=Path, help="folder")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    files = [p for p in a.runs.glob("*.npz") if re.search(r"_s\d+$", p.stem)]
    res = evaluate(json.loads(a.design.read_text()), json.loads(a.cells.read_text()), files)
    for name, v in res["cases"].items():
        print(f"{name}: seeds {v['seeds']}, mean rates {np.round(np.mean(v['rates_hz'], 0), 2)}, within 15 %: {v['rates_ok']}")
        for label in ("F_mean", "F_se", "F_predicted", "factor", "determinant"):
            print(f"   {label:12s}" + " ".join(f"{x:7.2f}" for x in v[label]))
    for k in ("R1", "R2", "R3", "R4"):
        print(k, json.dumps({q: np.round(x, 3).tolist() if not isinstance(x, bool) else x for q, x in res[k].items()}))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
