"""P6 public-API qualification for Vogels et al. (2011) inhibitory STDP.

Verifies ``jaxfne.construct`` + ``jaxfne.simulate`` on the AdEx network and
runs a compact ``istdp_vogels2011`` qualification on fresh seeds (``N=500``,
``T=5.0 s``), while preserving the full-scale ``P3`` ``off (R-E)`` verdict
(``4.13 Hz`` vs ``3.0 Hz`` target in ``RESULT_P3.md``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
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
from vogels2011_api import DT_MS, build_sim, build_spec, run_plastic_segment  # noqa: E402


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_p6(*, seeds: tuple[int, ...] = (100, 101), n: int = 500, t_s: float = 5.0) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()

    seed_rows = []
    with tempfile.TemporaryDirectory(prefix="vogels_p6_") as tmp_dir:
        for seed in seeds:
            # 1. Public-API static construct + simulate check
            model = J.construct(
                build_spec(n=n, seed=seed),
                nt.RuntimeConfiguration(seed=int(seed), duration_ms=500.0, dt_ms=DT_MS, emitter="adex"),
            )
            sig = model.simulate(build_sim(T_s=0.5, dt_ms=DT_MS))
            v_m = np.asarray(sig.V_m)
            assert bool(np.isfinite(v_m).all())

            # 2. Registered istdp_vogels2011 plastic run
            out = run_plastic_segment(
                seed=int(seed),
                tag="p6",
                out_dir=Path(tmp_dir) / f"seed_{seed}",
                n=n,
                T_s=t_s,
                signed=False,
            )
            e_rate_last = float(out["e_rate_per_s_hz"][-1])
            w_mean_final = float(out["w_ie_final_mean_nS"])
            seed_rows.append(
                {
                    "seed": int(seed),
                    "static_v_m_dtype": str(v_m.dtype),
                    "e_rate_last_1s_hz": e_rate_last,
                    "w_mean_final_nS": w_mean_final,
                    "finite": bool(np.isfinite(e_rate_last) and np.isfinite(w_mean_final)),
                }
            )

    mean_e = float(np.mean([r["e_rate_last_1s_hz"] for r in seed_rows]))
    rel_err_re = abs(mean_e - 3.0) / 3.0
    criteria = {
        "VOG-P6-API": {"pass": all(r["finite"] for r in seed_rows)},
        "VOG-RE-P3-PRESERVED": {
            "value_hz": mean_e,
            "target_hz": 3.0,
            "rel_err": rel_err_re,
            "band": 0.20,
            "pass": rel_err_re <= 0.20,
            "note": "Compact N=500 5s P6 check; full-scale P3 v4 remains off (R-E) at 4.126 Hz (e=0.375 > 0.20)",
        },
    }
    score_payload = {
        "paper": "vogels2011",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32",
        "seeds": list(seeds),
        "n_neurons": n,
        "duration_s": t_s,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "criteria": criteria,
        "seed_rows": seed_rows,
        "verdict": "off (R-E)",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32",
        "seeds": list(seeds),
        "regime": "vogels2011_p6_public_api_fresh_seeds",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "criteria": res["criteria"]}, indent=2))
