"""P6 public-API run on fresh seeds 101-104 (CRITERIA_P6_FRESH.md).

Usage: python run_p6_fresh.py --raster-dir DIR [--workers 4]   writes runs_fresh/score.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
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

import numpy as np

import jaxfne as J

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside the repo", J.__file__)

SEEDS = (101, 102, 103, 104)
POINTS = ("A", "B", "C", "D")
E_ROWS = {"E1": ("B", "rate_hz", 60.7, 0.08), "E2": ("B", "global_freq_hz", 180.0, 0.06),
          "E3": ("C", "rate_hz", 37.7, 0.01), "E4": ("D", "rate_hz", 5.5, 0.18),
          "E5": ("D", "global_freq_hz", 22.0, 0.32)}


def q1(r):
    return r["label"] in ("saturated", "oscillatory") and r["kappa"] >= 0.5 and r["cv_isi"] <= 0.1


def q2(r):
    return r["label"] == "oscillatory" and r["cv_isi"] > 0.1


def q3(r):
    return r["spectral_excess"] < 5.0 and r["cv_isi"] > 0.1


def criteria(per_point):
    """E1-E5 on the seed mean, Q on every seed (PREREG_P3_v4), with the declined alternatives."""
    out = {}
    for key, (pt, field, y, band) in E_ROWS.items():
        z = float(np.mean([r[field] for r in per_point[pt]]))
        e = abs(z - y) / y
        out["BRU-" + key] = {"value": z, "rel_err": e, "band": band, "pass": e <= band,
                             "pass_at_0p05": e <= 0.05}
    out["BRU-Q1"] = {"pass": all(q1(r) for r in per_point["A"])}
    out["BRU-Q2B"] = {"pass": all(q2(r) for r in per_point["B"])}
    out["BRU-Q2D"] = {"pass": all(q2(r) for r in per_point["D"])}
    out["BRU-Q3"] = {"pass": all(q3(r) for r in per_point["C"]),
                     "pass_as_label_asynchronous": all(r["label"] == "asynchronous" for r in per_point["C"])}
    return out


def must_fail(per_point):
    """Controls of CRITERIA_P6_FRESH: each entry is True when the control failed, as it must."""
    rb = float(np.mean([r["rate_hz"] for r in per_point["B"]]))
    return {"Q1_on_B": not all(q1(r) for r in per_point["B"]),
            "Q2_on_C": not all(q2(r) for r in per_point["C"]),
            "Q3_on_B": not all(q3(r) for r in per_point["B"]),
            "E3_on_B_rate": abs(rb - 37.7) / 37.7 > 0.01}


def harness_check():
    old = json.loads((_HERE / "score_p6_dt0p1.json").read_text())
    new = criteria(old["per_point"])
    return all(new[k]["pass"] == v["pass"] and
               ("value" not in v or abs(new[k]["value"] - v["value"]) < 1e-9)
               for k, v in old["criteria"].items())


def row(reg, seed):
    return {"seed": seed, "rate_hz": reg["rate_hz"], "global_freq_hz": reg["spectral_peak_hz"],
            "cv_isi": reg["cv_isi"], "kappa": reg["kappa"],
            "spectral_excess": reg["spectral_peak_excess"], "label": reg["label"]}


def stored_row(path):
    """A saved per-point row, its raster named by basename (under the raster directory)."""
    r = json.loads(path.read_text())
    r["raster"] = Path(r["raster"]).name
    return r


def one(job):
    seed, point, dt_ms, raster_dir = job
    import jax
    import jax.numpy as jnp

    from brunel2000_api import build_sim, build_spec, score
    from jaxfne import neuronal_tensor as nt

    path = Path(raster_dir) / ("spikes_seed%d_%s_dt%g.npz" % (seed, point, dt_ms))
    if path.with_suffix(".json").exists():  # finished by an earlier or parallel run
        return stored_row(path.with_suffix(".json"))
    t0 = time.perf_counter()
    model = J.construct(build_spec(point=point, n=12500, seed=seed),
                        nt.RuntimeConfiguration(seed=seed, duration_ms=2500.0, dt_ms=dt_ms,
                                                emitter="lif", dtype="float32"))
    signals = model.simulate(build_sim(point=point, n=12500, T_s=2.5, dt_ms=dt_ms, seed=seed,
                                       dtype="float32"))
    spikes = np.asarray(signals.spikes, dtype=bool)
    assert bool(jnp.isfinite(signals.V_m).all()), "non-finite V_m at %s seed %d" % (point, seed)
    dtype = str(signals.V_m.dtype)
    del signals, model
    tmp = path.with_name("%d_%s" % (os.getpid(), path.name))
    np.savez_compressed(tmp, spikes=spikes)
    os.replace(tmp, path)
    r = row(score(spikes, dt_ms, burn_in_ms=500.0, freq_res_hz=1.0), seed)
    r.update(point=point, dt_ms=dt_ms, dtype=dtype, backend=jax.default_backend(),
             wall_s=round(time.perf_counter() - t0, 1), raster=path.name)
    path.with_suffix(".json").write_text(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)
    return r


def rescore(job):
    """Re-read one saved raster under other analysis choices."""
    r, raster_dir = job
    import brunel2000_api as api

    spikes = np.load(Path(raster_dir) / r["raster"])["spikes"]
    out = {}
    for name, burn, res, window in (("burn250", 250.0, 1.0, 128.0), ("burn1000", 1000.0, 1.0, 128.0),
                                    ("grid0p5", 500.0, 0.5, 128.0), ("grid2", 500.0, 2.0, 128.0),
                                    ("window64", 500.0, 1.0, 64.0), ("window256", 500.0, 1.0, 256.0)):
        api.LABEL_WINDOW_MS = window
        out[name] = row(api.score(spikes, r["dt_ms"], burn_in_ms=burn, freq_res_hz=res), r["seed"])
    api.LABEL_WINDOW_MS = 128.0
    return r["seed"], r["point"], out


def main(raster_dir, workers):
    assert harness_check(), "scoring function does not reproduce the stored P6 criteria"
    sha = subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                         text=True, check=True).stdout.strip()
    Path(raster_dir).mkdir(parents=True, exist_ok=True)
    out_dir = _HERE / "runs_fresh"
    out_dir.mkdir(exist_ok=True)

    def cached(job):
        p = Path(raster_dir) / ("spikes_seed%d_%s_dt%g.json" % job[:3])
        return stored_row(p) if p.exists() else None

    meta = {"git_sha": sha, "criteria_file": "CRITERIA_P6_FRESH.md", "owner_signed": False}
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        jobs = [(s, p, 0.1, raster_dir) for s in SEEDS for p in POINTS]
        rows = [c for c in map(cached, jobs) if c] + pool.map(one, [j for j in jobs if not cached(j)], chunksize=1)
        per_point = {pt: sorted((r for r in rows if r["point"] == pt), key=lambda r: r["seed"]) for pt in POINTS}
        payload = {**meta, "seeds": list(SEEDS), "dt_ms": 0.1, "criteria": criteria(per_point),
                   "per_seed": {s: criteria({pt: [r for r in per_point[pt] if r["seed"] == s] for pt in POINTS})
                                for s in SEEDS},
                   "must_fail": must_fail(per_point), "per_point": per_point}
        (out_dir / "score.json").write_text(json.dumps(payload, indent=2) + "\n")
        print("score written", flush=True)

        res = pool.map(rescore, [(r, raster_dir) for r in rows], chunksize=1)
        sens = {}
        for name in res[0][2]:
            pp = {pt: [o[name] for s, p, o in res if p == pt] for pt in POINTS}
            sens[name] = {"criteria": criteria(pp), "per_point": pp}
        djobs = [(101, p, 0.05, raster_dir) for p in POINTS]
        drows = [c for c in map(cached, djobs) if c] + pool.map(one, [j for j in djobs if not cached(j)], chunksize=1)
        sens["dt0p05_seed101"] = {"criteria": criteria({pt: [r for r in drows if r["point"] == pt] for pt in POINTS}),
                                  "per_point": drows}
    (out_dir / "sensitivity.json").write_text(json.dumps({**meta, "variants": sens}, indent=2) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raster-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="+", default=None, metavar="SEED:POINT:DT",
                    help="simulate these points into the raster directory and stop (no score)")
    a = ap.parse_args()
    if a.only:
        Path(a.raster_dir).mkdir(parents=True, exist_ok=True)
        todo = [(int(s), p, float(d), a.raster_dir) for s, p, d in (x.split(":") for x in a.only)]
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            pool.map(one, todo, chunksize=1)
    else:
        main(a.raster_dir, a.workers)
