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

import numpy as np  # noqa: E402
from run_jr_fig3 import FIG3_C, P_HIGH, P_LOW, run_c, spectrum_metrics  # noqa: E402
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


def run_c_route(c: float, seed: int, t_s: float, dt_s: float, hold_s: float, discard_s: float) -> dict:
    """``run_c`` through ``Configuration.emitter(family="jansen_rit")`` -> ``construct`` -> ``simulate``.

    Same p(t) declaration (uniform ``P_LOW``-``P_HIGH``, one draw held ``hold_s``), same metrics as
    ``run_jr_fig3.run_c``; the EEG-like trace is ``Signals.V_m`` stored at the run's kernel dtype.
    """
    cfg = (
        J.configuration()
        .network(name="JR", kind="population", n=1)
        .emitter(
            family="jansen_rit",
            jansen_rit_params={"C": c},
            jansen_rit_drive={"kind": "uniform", "low": P_LOW, "high": P_HIGH, "hold_ms": hold_s * 1000.0},
        )
    )
    dtype = "float64" if jax.config.jax_enable_x64 else "float32"
    sim = J.Simulation(
        duration_ms=t_s * 1000.0, dt_ms=dt_s * 1000.0, seed=seed, runtime=J.RuntimeConfig(dtype=dtype)
    )
    n = int(round(t_s / dt_s))
    assert sim.n_steps == n, (sim.n_steps, n)
    eeg_all = np.asarray(J.construct(cfg).simulate(sim).V_m, dtype=np.float64)[:, 0]
    eeg = eeg_all[int(round(discard_s / dt_s)):]
    if not np.all(np.isfinite(eeg)):
        return {"C": c, "finite": False}
    m = spectrum_metrics(eeg, dt_s)
    return {"C": c, "finite": True, "eeg_mean_mv": float(eeg.mean()), "eeg_std_mv": float(eeg.std()),
            "eeg_min_mv": float(eeg.min()), "eeg_max_mv": float(eeg.max()), **m}


def run_p6(*, seeds: tuple[int, ...] = (100, 101), via_route: bool = False, out_suffix: str = "") -> dict:
    """P6 run. ``via_route=True`` scores the rows produced through the Configuration route and adds
    ``JR-P6-API-EQUIV`` (route rows equal the function-level rows exactly); ``out_suffix`` keeps the
    earlier receipt files (``score_p6.json``/``manifest.json``) untouched."""
    t0 = time.perf_counter()
    if via_route and not out_suffix:
        out_suffix = "_route"  # never overwrite the earlier score_p6.json / manifest.json receipts
    if via_route:
        # Float64 end to end (the P3 dtype): the route stores V_m in the runtime dtype, so only a
        # float64 store can equal the function-level float64 EEG exactly; float32 stores round it.
        J.enable_x64()
    sha = _git_sha()
    backend = jax.default_backend()
    api_probe = _check_public_configuration_support()

    seed_results = []
    equiv = []
    for seed in seeds:
        fn_rows = [run_c(c, seed=seed, t_s=20.0, dt_s=0.0001, hold_s=0.002, discard_s=2.0) for c in FIG3_C]
        if via_route:
            rows = [run_c_route(c, seed, t_s=20.0, dt_s=0.0001, hold_s=0.002, discard_s=2.0) for c in FIG3_C]
            equiv.append(rows == fn_rows)
        else:
            rows = fn_rows
        scored = score_seed({"seed": int(seed), "git_sha": sha, "rows": rows})
        seed_results.append({"rows": rows, **scored})

    criteria = {
        "JR-E1": {"pass": all(r["criteria"]["E1"] for r in seed_results)},
        "JR-E2": {"pass": all(r["criteria"]["E2"] for r in seed_results)},
        "JR-E3": {"pass": all(r["criteria"]["E3"] for r in seed_results)},
        "JR-E4": {"pass": all(r["criteria"]["E4"] for r in seed_results)},
        "JR-P6-API-CONFIG": {"pass": bool(api_probe["supported"]), "detail": api_probe["reason"]},
    }
    if via_route:
        criteria["JR-P6-API-EQUIV"] = {
            "pass": bool(all(equiv)),
            "detail": (
                "route metric rows == function-level metric rows (6 scalar metrics per C, every C, every seed), "
                "exact float equality; V_m array bit equality is tested in tests/test_jansen_rit_route.py"
            ),
        }
    sci_pass = all(criteria[k]["pass"] for k in ("JR-E1", "JR-E2", "JR-E3", "JR-E4"))
    dtype = "float64" if jax.config.jax_enable_x64 else "float32"

    score_payload = {
        "paper": "jansenrit1995",
        "stage": "P6-route" if via_route else "P6-partial",
        "git_sha": sha,
        "backend": backend,
        "dtype": dtype,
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
        "dtype": dtype,
        "seeds": list(seeds),
        "regime": "jansenrit1995_p6_fresh_seeds_and_api_probe",
    }
    if via_route:
        score_payload["p6_api_verdict"] = (
            "PASS" if api_probe["supported"] and criteria["JR-P6-API-EQUIV"]["pass"] else "FAIL"
        )
        manifest_payload["regime"] = "jansenrit1995_p6_fresh_seeds_through_configuration_route"
    (_HERE / f"score_p6{out_suffix}.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / f"manifest{out_suffix}.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser()
    _ap.add_argument("--route", action="store_true", help="score rows produced through the Configuration route")
    _ap.add_argument("--suffix", default="", help="receipt file suffix, e.g. _route")
    _ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101])
    _args = _ap.parse_args()
    res = run_p6(seeds=tuple(_args.seeds), via_route=_args.route, out_suffix=_args.suffix)
    print(json.dumps({"science_verdict": res["science_verdict"], "p6_api_verdict": res["p6_api_verdict"], "elapsed_s": res["elapsed_s"]}, indent=2))
