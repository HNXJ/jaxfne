"""P6 public-API qualification for Destexhe (2009) Fig. 6B cortical AdEx network.

Runs compact public-API qualification (``single_cell`` RS/FS + compact
``build_spec(n_rs=160, n_fs=40)`` via ``jaxfne.construct`` -> ``model.simulate``
on fresh seeds ``100, 101``, CPU float32), while preserving the full-scale
``P3 v3`` ``FAIL`` verdict (``0/5`` scoring seeds close ``E1-E3``; ``Fig. 6A``
control holds in ``RESULT_P3.md``).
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

from destexhe_api import DT_MS, build_spec, kick_drive, single_cell  # noqa: E402


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_p6(*, seeds: tuple[int, ...] = (100, 101), n_rs: int = 160, n_fs: int = 40, t_ms: float = 200.0) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()

    rs_depol = np.asarray(single_cell("RS", "depol"), dtype=bool)
    fs_depol = np.asarray(single_cell("FS", "depol"), dtype=bool)
    single_ok = int(rs_depol.sum()) > 0 and int(fs_depol.sum()) > 0

    seed_rows = []
    realized_dtype = "float32"
    for seed in seeds:
        model = build_spec(n_rs=n_rs, n_fs=n_fs, seed=int(seed))
        sim = J.Simulation(
            duration_ms=float(t_ms),
            dt_ms=DT_MS,
            poisson_drive=kick_drive(int(seed)),
        )
        sig = model.simulate(sim)
        v_m = np.asarray(sig.V_m)
        spikes = np.asarray(sig.spikes, dtype=bool)
        assert bool(np.isfinite(v_m).all()), f"non-finite V_m at seed {seed}"
        realized_dtype = str(v_m.dtype)
        seed_rows.append(
            {
                "seed": int(seed),
                "n_spikes": int(spikes.sum()),
                "mean_rate_hz": float(spikes.sum() / ((n_rs + n_fs) * (t_ms / 1000.0))),
                "finite": True,
            }
        )

    criteria = {
        "DES-P6-API": {"pass": bool(single_ok and all(r["finite"] for r in seed_rows))},
        "DES-P3-PRESERVED": {
            "pass": False,
            "note": "Full-scale P3 v3 (N=2000, 10s continuous) remains FAIL (0/5 seeds close E1-E3; Fig. 6A control holds)",
        },
    }
    score_payload = {
        "paper": "destexhe2009",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "n_neurons": n_rs + n_fs,
        "duration_ms": t_ms,
        "dt_ms": DT_MS,
        "rs_depol_spikes": int(rs_depol.sum()),
        "fs_depol_spikes": int(fs_depol.sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "criteria": criteria,
        "seed_rows": seed_rows,
        "verdict": "FAIL",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "regime": "destexhe2009_p6_public_api_fresh_seeds",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "criteria": res["criteria"]}, indent=2))
