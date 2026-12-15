"""P6 public-API qualification for Potjans & Diesmann (2014) cortical microcircuit.

Runs compact public-API qualification (``n=800``, ``T_s=1.0 s``, fresh seeds
``100, 101``) via ``jaxfne.construct`` + ``model.simulate`` and computes
``p3v2_estimands``, while preserving the ``0.1-scale`` ``P3 v2`` ``off`` verdict
(``7,717`` cells vs ~77k full model; ``R-L23E``, ``R-L5E``, ``O-IE`` layer 5,
``CV`` L6E/L6PV off in ``RESULT_P3.md``).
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
import jaxfne as J
import numpy as np

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside the repo", J.__file__)

from jaxfne import neuronal_tensor as nt  # noqa: E402
from potjans2014_api import DT_MS, _pop_index, build_sim, build_spec, p3v2_estimands  # noqa: E402


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_p6(*, seeds: tuple[int, ...] = (100, 101), n: int = 800, t_s: float = 1.0) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()
    seed_rows = []
    realized_dtype = "float32"

    for seed in seeds:
        model = J.construct(
            build_spec(n=n, seed=seed),
            nt.RuntimeConfiguration(seed=int(seed), duration_ms=float(t_s) * 1000.0, dt_ms=DT_MS, emitter="lif"),
        )
        sim = build_sim(T_s=t_s, seed=seed)
        signals = model.simulate(sim)
        spikes = np.asarray(signals.spikes, dtype=bool)
        v_m = np.asarray(signals.V_m)
        assert bool(np.isfinite(v_m).all()), f"non-finite V_m at seed {seed}"
        realized_dtype = str(v_m.dtype)
        est = p3v2_estimands(spikes, _pop_index(model), dt_ms=DT_MS, t_s=t_s)
        seed_rows.append(
            {
                "seed": int(seed),
                "finite": True,
                "rates_hz": est["rates_hz"],
                "o_ord": est["O-ORD"],
                "o_ie": est["O-IE"],
            }
        )

    criteria = {
        "POT-P6-API": {"pass": all(r["finite"] for r in seed_rows)},
        "POT-P3-PRESERVED": {
            "pass": False,
            "note": "Compact n=800 1s P6 API check; 0.1-scale P3 v2 (7717 cells, 10s) remains off on R-L23E, R-L5E, O-IE L5, CV L6E/L6PV",
        },
    }
    score_payload = {
        "paper": "potjans2014",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "n_neurons": n,
        "duration_s": t_s,
        "dt_ms": DT_MS,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "criteria": criteria,
        "seed_rows": seed_rows,
        "verdict": "off",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "regime": "potjans2014_p6_public_api_fresh_seeds",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "criteria": res["criteria"]}, indent=2))
