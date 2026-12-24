"""Post hoc: does the zero floor on rates explain the gap between the two routes of Fig. 4?

The scored runs give V1 L2/3 gamma under FB stimulation as 0.35 of rest (jaxfne) and 0.58 (the authors' loop).
Prediction (git cannot show that it came before the run): with a floor at 0 the authors' loop moves to the jaxfne value.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import authors_port as AP  # noqa: E402
import run_fig4 as F  # noqa: E402

out = {}
for floor in (None, 0.0):
    data = {}
    for proto in F.PROTOCOLS:
        for cond in ("rest", "stim"):
            cur = np.zeros((2, 4))
            cur[:, [0, 2]] = F.currents(proto, cond)
            e = AP.simulate(cur, 30, 40.0, [F.SEED0[cond], list(F.PROTOCOLS).index(proto), 1], floor=floor)
            data[f"{proto}/{cond}/coupled"] = [F.features(e[:, k]) for k in range(30)]
    out[f"floor={floor}"] = {k: {q: c[q] for q in ("ratio", "ratio_ci95", "p", "mean_rate")}
                             for k, c in ((k, F.contrast(data, k, True)) for k in F.CONTRASTS)}
(HERE.parent / "run" / "check_floor.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1))
