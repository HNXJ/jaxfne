"""P6 qualification for Jansen & Rit (1995) Fig. 3.

Runs the full 6-value C sweep on fresh seeds via ``jaxfne.emitters_jansen_rit``
and honestly checks whether ``jaxfne.Configuration`` / ``construct`` /
``simulate`` exposes ``jansen_rit`` on the canonical public root surface.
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

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside the repo", J.__file__)

from run_jr_fig3 import FIG3_C, run_c  # noqa: E402
from score_p3_v1 import score_seed  # noqa: E402


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _check_public_configuration_support() -> dict:
    """Check whether canonical Configuration/construct/simulate exposes jansen_rit."""
    try:
        cfg = J.configuration().network(name="JR", kind="population", n=1).emitter(family="jansen_rit")
        _ = J.construct(cfg)
        return {"supported": True, "reason": "Configuration.emitter(family='jansen_rit') supported"}
    except Exception as exc:
        return {"supported": False, "reason": f"{type(exc).__name__}: {exc}"}


def run_p6(*, seeds: tuple[int, ...] = (100, 101)) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()
    api_probe = _check_public_configuration_support()

    seed_results = []
    for seed in seeds:
        rows = [run_c(c, seed=seed, t_s=20.0, dt_s=0.0001, hold_s=0.002, discard_s=2.0) for c in FIG3_C]
        scored = score_seed({"seed": int(seed), "git_sha": sha, "rows": rows})
        seed_results.append({"rows": rows, **scored})

    criteria = {
        "JR-E1": {"pass": all(r["criteria"]["E1"] for r in seed_results)},
        "JR-E2": {"pass": all(r["criteria"]["E2"] for r in seed_results)},
        "JR-E3": {"pass": all(r["criteria"]["E3"] for r in seed_results)},
        "JR-E4": {"pass": all(r["criteria"]["E4"] for r in seed_results)},
        "JR-P6-API-CONFIG": {"pass": bool(api_probe["supported"]), "detail": api_probe["reason"]},
    }
    sci_pass = all(criteria[k]["pass"] for k in ("JR-E1", "JR-E2", "JR-E3", "JR-E4"))

    score_payload = {
        "paper": "jansenrit1995",
        "stage": "P6-partial",
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32",
        "seeds": list(seeds),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "criteria": criteria,
        "seed_results": seed_results,
        "science_verdict": "PASS" if sci_pass else "FAIL",
        "p6_api_verdict": "PASS" if api_probe["supported"] else "GAP (not registered in Configuration)",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32",
        "seeds": list(seeds),
        "regime": "jansenrit1995_p6_fresh_seeds_and_api_probe",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"science_verdict": res["science_verdict"], "p6_api_verdict": res["p6_api_verdict"], "elapsed_s": res["elapsed_s"]}, indent=2))
