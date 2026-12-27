"""P6 public-API qualification for Brunel (2000) Fig. 8 (points A-D).

Reproduces Brunel (2000) points A (SR), B (SI fast), C (AI), D (SI slow) at
full N=12500 via ``jaxfne.construct`` + ``jaxfne.simulate`` on fresh seeds.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PAPER_DIR = _HERE.parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(_PAPER_DIR))

import jax
import jax.numpy as jnp
import jaxfne as J
import numpy as np

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside the repo", J.__file__)

from brunel2000_api import build_sim, build_spec, score  # noqa: E402
from jaxfne import neuronal_tensor as nt  # noqa: E402

#: dt of the preserved ``score_p6.json`` receipt, which a no-argument run writes.
RECEIPT_DT_MS = 0.5


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_p6(
    *,
    seeds: tuple[int, ...] = (100,),
    n: int = 12500,
    t_s: float = 2.5,
    dt_ms: float = RECEIPT_DT_MS,
    out_suffix: str = "",
) -> dict:
    """Execute points A-D via jaxfne.construct + jaxfne.simulate and score against PREREG_P3_v4.

    ``out_suffix`` names a separate receipt pair (``score_p6<suffix>.json``, ``manifest<suffix>.json``)
    so a run at another ``dt_ms`` never overwrites the preserved 0.5 ms receipt.
    """
    t0 = time.perf_counter()
    points = ("A", "B", "C", "D")
    per_point: dict[str, list[dict]] = {pt: [] for pt in points}
    realized_dtype = "float32"

    for seed in seeds:
        for pt in points:
            spec = build_spec(point=pt, n=n, seed=seed)
            rt = nt.RuntimeConfiguration(
                seed=int(seed),
                duration_ms=float(t_s) * 1000.0,
                dt_ms=float(dt_ms),
                emitter="lif",
                dtype="float32",
            )
            model = J.construct(spec, rt)
            sim = build_sim(point=pt, n=n, T_s=t_s, dt_ms=float(dt_ms), seed=seed, dtype="float32")
            signals = model.simulate(sim)
            spikes = np.asarray(signals.spikes, dtype=bool)
            # Finite check and dtype on the device array: no second host copy of V_m at dt=0.1 ms.
            assert bool(jnp.isfinite(signals.V_m).all()), f"non-finite V_m at point {pt} seed {seed}"
            realized_dtype = str(signals.V_m.dtype)
            del signals, model
            reg = score(spikes, float(dt_ms), burn_in_ms=500.0, freq_res_hz=1.0)
            per_point[pt].append(
                {
                    "seed": int(seed),
                    "rate_hz": float(reg["rate_hz"]),
                    "global_freq_hz": float(reg["spectral_peak_hz"]),
                    "cv_isi": float(reg["cv_isi"]),
                    "kappa": float(reg["kappa"]),
                    "spectral_excess": float(reg["spectral_peak_excess"]),
                    "label": str(reg["label"]),
                }
            )

    def _mean(pt: str, key: str) -> float:
        return float(np.mean([r[key] for r in per_point[pt]]))

    e1_val = _mean("B", "rate_hz")
    e2_val = _mean("B", "global_freq_hz")
    e3_val = _mean("C", "rate_hz")
    e4_val = _mean("D", "rate_hz")
    e5_val = _mean("D", "global_freq_hz")

    criteria = {
        "BRU-E1": {"value": e1_val, "target": 60.7, "rel_err": abs(e1_val - 60.7) / 60.7, "band": 0.08, "pass": abs(e1_val - 60.7) / 60.7 <= 0.08},
        "BRU-E2": {"value": e2_val, "target": 180.0, "rel_err": abs(e2_val - 180.0) / 180.0, "band": 0.06, "pass": abs(e2_val - 180.0) / 180.0 <= 0.06},
        "BRU-E3": {"value": e3_val, "target": 37.7, "rel_err": abs(e3_val - 37.7) / 37.7, "band": 0.01, "pass": abs(e3_val - 37.7) / 37.7 <= 0.01},
        "BRU-E4": {"value": e4_val, "target": 5.5, "rel_err": abs(e4_val - 5.5) / 5.5, "band": 0.18, "pass": abs(e4_val - 5.5) / 5.5 <= 0.18},
        "BRU-E5": {"value": e5_val, "target": 22.0, "rel_err": abs(e5_val - 22.0) / 22.0, "band": 0.32, "pass": abs(e5_val - 22.0) / 22.0 <= 0.32},
        "BRU-Q1": {"pass": all(r["label"] in ("saturated", "oscillatory") and r["kappa"] >= 0.5 and r["cv_isi"] <= 0.1 for r in per_point["A"])},
        "BRU-Q2B": {"pass": all(r["label"] == "oscillatory" and r["cv_isi"] > 0.1 for r in per_point["B"])},
        "BRU-Q2D": {"pass": all(r["label"] == "oscillatory" and r["cv_isi"] > 0.1 for r in per_point["D"])},
        "BRU-Q3": {"pass": all(r["spectral_excess"] < 5.0 and r["cv_isi"] > 0.1 for r in per_point["C"])},
    }
    all_pass = all(c["pass"] for c in criteria.values())
    sha = _git_sha()
    backend = jax.default_backend()

    score_payload = {
        "paper": "brunel2000",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "n_neurons": n,
        "duration_s": t_s,
        "dt_ms": float(dt_ms),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "criteria": criteria,
        "per_point": per_point,
        "verdict": "reproduced (conditional)" if all_pass else "partial",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "regime": "brunel2000_p6_public_api_fresh_seeds",
    }
    (_HERE / f"score_p6{out_suffix}.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / f"manifest{out_suffix}.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dt-ms", type=float, default=RECEIPT_DT_MS)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100])
    args = ap.parse_args()
    res = run_p6(seeds=tuple(args.seeds), dt_ms=args.dt_ms, out_suffix=args.suffix)
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "pass": {k: v["pass"] for k, v in res["criteria"].items()}}, indent=2))
