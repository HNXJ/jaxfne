"""Precise slopes and Fano factors of unconnected cells at the working point of a design; input of ``ladder.py``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import transfer as tr  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("design", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--we", type=float, default=0.2)
    ap.add_argument("--wi", type=float, default=0.8)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()
    d = json.loads(a.design.read_text())
    g, out = d["args"], {}
    share = next(r for r in d["rows"] if r["ratio_over_r_star"] == 1.0)
    for name, cell, ge, gi in (("E", g["e_cell"], d["Ge_E"], g["gi_e"]), ("I", "PV", d["Ge_I"], g["gi_i"])):
        s = tr.slopes(cell, ge, gi, share[f"recurrent_share_{name}"], a.we, a.wi, g["w_rec"], a.n, a.seconds, 11)
        f0, f0_se, _ = tr.fano(cell, ge, gi, a.we, a.wi, a.n // 2, 0.5, int(2 * a.seconds), 12)
        out[name] = {**{k: round(float(v), 4) for k, v in s.items()}, "f0": round(f0, 4), "f0_se": round(f0_se, 4)}
        print(name, out[name], flush=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
