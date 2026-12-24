"""How far one float32 rounding step in the conductances moves the serial GSDR loss.

CALIBRATION.md §6.14. The batched and serial paths differ only in rounding, so
their disagreement cannot be smaller than the serial path's own response to
rounding. For one candidate of ``fit/test_fit_gsdr_batch.py`` (stub labels,
t_max 600 ms, amps 0.0 and 0.6, seed 1), this script scales the conductances,
moves a random half of the nonzero ones up by one float32 step, and reruns the
serial ``candidate_loss``. It prints one JSON line per scale: the unperturbed
loss, the perturbed losses, the batched loss, and for the amp 0.0 trial the
first time any cell's V differs by more than 1 mV (null: never).

    python artifacts/etudes/papers/gsdr2026/diag/rounding_sensitivity.py \
        --candidate 1 --morphology single --scales 1 0.1 0.02 --draws 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_repo_root = Path(__file__).resolve().parents[5]
for _p in (_HERE.parent / "run", _HERE.parent / "fit", _repo_root):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_gsdr as rg  # noqa: E402
from fit_gsdr import candidate_loss, candidate_losses_batch  # noqa: E402
from test_fit_gsdr_batch import FIT_SEEDS, T_MAX_MS, _candidates, _stub_y  # noqa: E402


def one_step_up(g, draw):
    """``g`` with a random half of its nonzero values one float32 step higher."""
    g = np.asarray(g, dtype=np.float32)
    pick = (np.random.default_rng(draw).random(g.shape) < 0.5) & (g > 0)
    return np.where(pick, np.nextafter(g, np.float32(np.inf)), g)


def first_split_ms(va, vb, threshold_mv=1.0):
    over = np.abs(np.asarray(va) - np.asarray(vb)).max(axis=1) > threshold_mv
    return round(float(np.argmax(over)) * rg.DT_MS, 1) if over.any() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", type=int, default=1, choices=(0, 1, 2))
    ap.add_argument("--morphology", default="single", choices=("single", "reference"))
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.1, 0.02])
    ap.add_argument("--draws", type=int, default=4)
    args = ap.parse_args(argv)
    y, kw = _stub_y(), {"fit_seeds": FIT_SEEDS, "morphology": args.morphology,
                        "t_max_ms": T_MAX_MS}

    def trace(g):
        return rg.run_trial(0.0, g_seed=1, ou_seed=1, g_override=g,
                            morphology=args.morphology, t_max_ms=T_MAX_MS)[1]["v"]

    for scale in args.scales:
        g = np.asarray(_candidates()[args.candidate] * scale, dtype=np.float32)
        moved = [one_step_up(g, d) for d in range(args.draws)]
        v = trace(g)
        print(json.dumps({
            "candidate": args.candidate, "morphology": args.morphology, "scale": scale,
            "loss_serial": candidate_loss(g, rg, y, **kw)[0],
            "loss_batch": candidate_losses_batch([g], rg, y, **kw)[0][0],
            "loss_serial_one_step": [candidate_loss(m, rg, y, **kw)[0] for m in moved],
            "split_1mV_ms": [first_split_ms(v, trace(m)) for m in moved],
        }), flush=True)


if __name__ == "__main__":
    main()
