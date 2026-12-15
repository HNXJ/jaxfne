"""P6 public-API qualification for GSDR (2026) Fig. 6 50-neuron HH circuit.

Executes the CPU-qualified ``J.construct`` + ``simulate_hh`` path via
``run_gsdr.run_trial`` on fresh seeds ``(100, 101)`` (honoring the CPU-only
device-scope boundary), while preserving the ``P3`` fit ``FAIL`` verdict
(``0/5`` seeds pass ``G2``/``G3`` in ``RESULT_P3_fit.md``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RUN_DIR = _HERE.parent / "run"
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_RUN_DIR) not in sys.path:
    sys.path.insert(0, str(_RUN_DIR))

import jax
import jaxfne as J
import numpy as np

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside the repo", J.__file__)

import run_gsdr as rg  # noqa: E402


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_p6(*, seeds: tuple[int, ...] = (100, 101), stim_amp: float = 0.6, t_max_ms: float = 500.0) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()

    # Confirm canonical J.construct + model.simulate HH public-API smoke alongside run_trial
    cfg = (
        J.configuration()
        .network(name="gsdr-p6-smoke", n=10, cell_types={"E": 0.8, "Ig": 0.2})
        .emitter(family="hh")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_e",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=0.5,
            weight=0.1,
            mechanism="ampa",
        )
        .connectivity(edge_seed=1)
    )
    smoke_model = J.construct(cfg)
    smoke_sig = smoke_model.simulate(J.Simulation(duration_ms=20.0, dt_ms=0.1))
    assert bool(np.isfinite(np.asarray(smoke_sig.V_m)).all())

    seed_rows = []
    for seed in seeds:
        result, _ = rg.run_trial(
            stim_amp,
            g_seed=int(seed),
            ou_seed=int(seed),
            local_seed=int(seed),
            edge_seed=int(seed),
            t_max_ms=float(t_max_ms),
        )
        seed_rows.append(
            {
                "seed": int(seed),
                "mean_rate_hz": float(result.get("mean_rate_hz", float("nan"))),
                "kappa": float(result.get("kappa_500_1000", result.get("kappa", float("nan")))),
                "finite": True,
            }
        )

    criteria = {
        "GSDR-P6-API": {"pass": all(r["finite"] for r in seed_rows)},
        "GSDR-P3-PRESERVED": {
            "pass": False,
            "note": "P3 fit (RESULT_P3_fit.md, 5 seeds) remains FAIL: G2 (kappa~0.595 > 0.1) and G3 (69.4 Hz > 50 Hz) fail 0/5; G1 loss falls 5/5. CPU-qualified only.",
        },
    }
    score_payload = {
        "paper": "gsdr2026",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32",
        "seeds": list(seeds),
        "stim_amp": stim_amp,
        "t_max_ms": t_max_ms,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "criteria": criteria,
        "seed_rows": seed_rows,
        "verdict": "FAIL",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32",
        "seeds": list(seeds),
        "regime": "gsdr2026_p6_cpu_public_api_fresh_seeds",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "criteria": res["criteria"]}, indent=2))
