"""How much of the gap between the measured E rate and the covariance fixed point is weight drift.

Written after the results (post hoc), without a fitted number. Over a window of ``T`` s the rule is an exact account of the weight
change: ``dw = eta T [2 tau r_pre r_post - alpha r_pre + Cov]`` for each synapse. Summed over all I-to-E synapses,

    <r_post> = rho0 - sum Cov / (2 tau sum r_pre) + sum dw / (2 tau eta T sum r_pre) ,

with ``<r_post>`` the mean over synapses weighted by ``r_pre``. The first two terms are the fixed point of ``net_analyze.py`` (pooled
form); the last vanishes only when the weights stand still. ``dw`` is the recorded change of the mean weight (segment records of
``net_run.py``) and shares nothing with the covariance but the run. The rest must be zero if rule, code and analysis agree.
The usual mean over cells differs from ``<r_post>``: cells with fewer inhibitory inputs fire more and count less here.

Usage: drift_account.py RAW_DIR   (folders LABEL/run.npz written by net_run.py); output drift_account.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TAU_S, RHO0 = 0.020, 3.0
LABELS = ("n500", "n1000", "n2000", "n10000", "A1000", "B1000", "C1000", "D1000", "E2000", "F2000")


def account(run: dict, an: dict, z) -> dict:
    spikes, mask = z["spikes"], z["mask"]
    T = spikes.shape[0] * run["dt_ms"] * 1e-3
    rate = spikes.sum(0) / T
    pre, post = rate[z["pre"][mask]], rate[z["post"][mask]]
    n = int(round(run["window"] / run["segment"]))
    w = run["w_ie_mean_per_seg"]
    fixed = RHO0 + an["excess_from_connected_pairs_hz"]
    drift = (w[-1] - w[-1 - n]) * mask.sum() / (2 * TAU_S * run["eta"] * T * pre.sum())
    measured = (pre * post).sum() / pre.sum()
    return {"rate_cell_mean_hz": float(rate[z["is_e"]].mean()), "rate_synapse_mean_hz": float(measured), "fixed_point_hz": float(fixed),
            "weight_drift_hz": float(drift), "rest_hz": float(measured - fixed - drift)}


def main(raw: str) -> None:
    out = {}
    for lab in LABELS:
        run, an = (json.loads((HERE / f"{lab}_{x}.json").read_text()) for x in ("run", "an"))
        with np.load(Path(raw) / lab / "run.npz") as z:
            out[lab] = account(run, an, z)
        print(lab, {k: round(v, 3) for k, v in out[lab].items()}, flush=True)
    (HERE / "drift_account.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
