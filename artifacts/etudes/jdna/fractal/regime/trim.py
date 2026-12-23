"""Trim the external drive of designed genomes so that a pilot's rates move to the target rates.

One linear step per call: with ``Lambda`` the total coupling of the design, a wanted rate change ``dr`` needs the
input change ``(1 - Lambda) dr``, which the slopes of the transfer functions turn into external events per second.
Wiring and weights stay as they are.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from jaxfne.experimental_hpc.fractal_jdna import FractalGenome  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)

TAU_S = 5e-3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("design", type=Path, help="json written by design.py")
    ap.add_argument("genomes", type=Path)
    ap.add_argument("pilot", type=Path, help="folder with one npz of network_run.py per genome")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    des = json.loads(a.design.read_text())
    re, ri, w = float(des["args"]["re"]), float(des["args"]["ri"]), 0.2
    B, D = des["B"], des["D"]
    a.out.mkdir(parents=True, exist_ok=True)
    A = float(des["args"]["a0"]) + float(des["args"]["al"])
    for path in sorted(a.genomes.glob("*.json")):
        g = FractalGenome.load(path)
        q = float(g.name.split("_")[1][1:])
        C = q * des["r_star"] * float(des["args"]["al"])
        rates = np.array(json.loads(str(np.load(a.pilot / f"{g.name}.npz")["meta"]))["rates_hz"])
        lam = np.array([[A, -B], [C, -D]])
        need = (np.eye(2) - lam) @ (np.array([re, ri]) - rates)  # input change, in Hz of open-loop rate
        rel = need / np.array([re * des["slopes_E"][0], ri * des["slopes_I"][0]])  # relative change of excitation
        add = rel * np.array([des["Ge_E"], des["Ge_I"]]) / (w * TAU_S)
        module = tuple(
            dataclasses.replace(c, ext_rate_hz=round(c.ext_rate_hz + float(x), 1)) for c, x in zip(g.module, add)
        )
        dataclasses.replace(g, module=module).save(a.out / path.name)
        print(f"{g.name}: rates {np.round(rates, 2)} -> drive change {np.round(100 * rel, 2)} % of the excitation")


if __name__ == "__main__":
    main()
