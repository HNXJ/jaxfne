"""P6 public-API qualification for GSDR (2026) Fig. 6 50-neuron HH circuit.

Constructs and simulates the 50-cell HH network directly through the canonical
public API (``run_gsdr.build_spec`` -> ``jaxfne.construct`` -> ``model.simulate``)
on CPU (`JAX_PLATFORMS=cpu`, ``1500 ms``, ``dt=0.1 ms``, fresh seeds ``100, 101``),
computes ``kappa_500_1000`` over ``[500, 1000] ms``, and preserves the ``P3``
fit ``FAIL`` verdict (``0/5`` seeds pass ``G2``/``G3`` in ``RESULT_P3_fit.md``).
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


def run_p6(*, seeds: tuple[int, ...] = (100, 101), t_max_ms: float = 1500.0) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()

    seed_rows = []
    realized_dtype = "float32"
    i0 = int(round(500.0 / rg.DT_MS))
    i1 = int(round(1000.0 / rg.DT_MS))

    for seed in seeds:
        cfg, _ = rg.build_spec(local_seed=int(seed), edge_seed=int(seed))
        model = J.construct(cfg)
        sig = model.simulate(J.Simulation(duration_ms=float(t_max_ms), dt_ms=rg.DT_MS))
        v_m = np.asarray(sig.V_m)
        realized_dtype = str(v_m.dtype)
        onsets = np.asarray(sig.spikes, dtype=bool)
        if onsets.shape != v_m.shape:
            onsets = rg.detect_spikes(v_m)
        mean_rate_hz = float(onsets.sum() / (v_m.shape[1] * (float(t_max_ms) / 1000.0)))
        spikes_total = int(onsets.sum())
        spikes_500_1000 = int(onsets[i0:i1].sum())
        if spikes_500_1000 == 0:
            kappa_500_1000: float | None = None
            kappa_note = "undriven_zero_spikes_in_500_1000_ms"
        else:
            kappa_500_1000 = float(rg.kappa_of_onsets(onsets[i0:i1], dt_ms=rg.DT_MS))
            kappa_note = "measured"
        is_finite = bool(
            np.isfinite(v_m).all()
            and np.isfinite(mean_rate_hz)
            and (kappa_500_1000 is None or np.isfinite(kappa_500_1000))
        )
        seed_rows.append(
            {
                "seed": int(seed),
                "driven": False,
                "spikes_total": spikes_total,
                "spikes_500_1000": spikes_500_1000,
                "mean_rate_hz": mean_rate_hz,
                "kappa_500_1000": kappa_500_1000,
                "kappa_status": kappa_note,
                "finite": is_finite,
            }
        )

    criteria = {
        "GSDR-P6-API": {"pass": bool(seed_rows and all(r["finite"] for r in seed_rows))},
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
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "n_neurons": rg.N_CELLS,
        "t_max_ms": t_max_ms,
        "dt_ms": rg.DT_MS,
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
        "regime": "gsdr2026_p6_cpu_public_api_fresh_seeds",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "seed_rows": res["seed_rows"]}, indent=2))
