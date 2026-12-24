"""Is the feedforward-gamma / feedback-alpha asymmetry index zero when the two areas are not connected?

The scored P3 v2 run reports the index only for the connected pair. This repeats its per-seed function on seeds
30-39, connected and with the interareal weights removed. Unsigned; criteria (git cannot show that they came before the run):
  CONNECTED  mDAI > 0.05 on at least 9 of 10 seeds
  NULL       mean mDAI without connections is compatible with 0 (one-sample t, p >= 0.01)
  CONTRAST   connected exceeds unconnected, Welch t, p < 0.001
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[5]))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "p3_v2"))

import run_p3_v2 as R  # noqa: E402

SEEDS = range(30, 40)
_build = R.build_mejias_original_rate_spec


def _unconnected(**kw):
    spec = _build(**kw)
    spec.area_connections = [r for r in spec.area_connections if r.source_area == r.target_area]
    return spec


def main():
    keys = ("mdai", "dai_gamma", "dai_alpha")
    out = {}
    for name, build in (("connected", _build), ("unconnected", _unconnected)):
        R.build_mejias_original_rate_spec = build
        out[name] = [{"seed": s, **{k: r[k] for k in keys}} for s in SEEDS for r in (R._run_seed(s),)]
    c, u = (np.array([r["mdai"] for r in out[n]], dtype=float) for n in ("connected", "unconnected"))
    crit = {"CONNECTED": bool((c > 0.05).sum() >= 9), "NULL": bool(stats.ttest_1samp(u, 0.0).pvalue >= 0.01),
            "CONTRAST": bool(stats.ttest_ind(c, u, equal_var=False).pvalue < 1e-3 and c.mean() > u.mean())}
    res = {"status": "unsigned", "criteria": crit, "code_sha": R._git_sha(),
           "mean_sd": {"connected": [c.mean(), c.std(ddof=1)], "unconnected": [u.mean(), u.std(ddof=1)]},
           "p_null": float(stats.ttest_1samp(u, 0.0).pvalue),
           "p_contrast": float(stats.ttest_ind(c, u, equal_var=False).pvalue), "seeds": out}
    (HERE.parent / "run" / "granger_null.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("criteria", "mean_sd", "p_null", "p_contrast")}, indent=1))


if __name__ == "__main__":
    main()
