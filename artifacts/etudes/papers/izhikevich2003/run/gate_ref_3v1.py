"""Gate: the reference arm (``net_reference.py``) of the 3 v1(t) receipt reproduces."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import net_reference as ref  # noqa: E402
import score_3v1 as scored  # noqa: E402


def reference_seed(seed):
    rng = np.random.default_rng(seed)
    net = ref.build_network(rng)
    s = ref.simulate(net, 1000, rng)["spikes"]
    lo, hi = scored.BAND
    counts = s[:, :scored.core.N_E].sum(axis=0)
    return {"n_spikes_cell1": int(counts[0]),
            "share_E_cells_in_band": float(np.mean((counts >= lo) & (counts <= hi)))}


def main():
    receipt = Path(__file__).resolve().parents[1] / "panel_3v1" / "scores" / "3v1_score.json"
    stored = json.loads(receipt.read_text())["reference_arm"]
    got = {str(s): reference_seed(s) for s in scored.SEEDS}
    print(got)
    print("reference arm equals receipt:", got == stored)
    return 0 if got == stored else 1


if __name__ == "__main__":
    sys.exit(main())
