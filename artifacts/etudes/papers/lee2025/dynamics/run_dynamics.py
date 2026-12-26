"""Lee et al. (2025), Figs. 4 to 6 at full size, scored by CRITERIA_DYNAMICS.md.

    python run_dynamics.py --route jaxfne|authors --data DIR --out DIR
    python run_dynamics.py --route authors --data DIR --images 2 --out DIR   # smoke on pilot images; never scored

DIR of ``--data`` holds the authors' ``weights.pkl`` and ``dataset.pkl`` (``cocopc_port.DATA_URL``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import cocopc_port as port  # noqa: E402
from scripts import lane_kit  # noqa: E402

PILOT = 4
N_IMAGES = 10
PLACES = (2, 4, 6)
EARLY, LATE = slice(250, 500), slice(1750, 2000)
CELLS = ("rep", "ppe", "npe")
PE = ("ppe", "npe")


def pick_images(labels, rng_seed=2025):
    """One test image per class, none from the pilot."""
    rng = np.random.default_rng(rng_seed)
    idx = np.arange(PILOT, len(labels))
    return [int(rng.choice(idx[labels[PILOT:] == c])) for c in np.unique(labels)]


def shuffled(W, rng_seed=2025):
    """Each representation unit keeps its weights but not their pixels."""
    return np.random.default_rng(rng_seed).permuted(W, axis=1)


def side_peak(x):
    """Frequency (Hz) and height of the first side peak of the autocorrelation; zeros when there is none."""
    x = np.asarray(x) - np.mean(x)
    if not x.any():
        return [0.0, 0.0]
    ac = signal.correlate(x, x, mode="full")[x.size - 1:]
    peaks, _ = signal.find_peaks(ac / ac[0])
    return [1000.0 / float(peaks[0]), float(ac[peaks[0]] / ac[0])] if peaks.size else [0.0, 0.0]


def features(out, image):
    """Numbers for one presentation of one image; ``out`` holds the 2 s after onset."""
    row = {"mse": float(np.mean((out["pred"] - image) ** 2))}
    for c in CELLS:
        x = out[c]
        row[c] = {"side_peak": side_peak(x), "swing": [float(np.ptp(x[w])) for w in (EARLY, LATE)],
                  "late_mean": float(x[LATE].mean()), "before_late_mean": float(x[1500:1750].mean()),
                  "late_sd_detrended": float(signal.detrend(x[1000:]).std()), "peak": float(x.max())}
    return row


def one_image(route, data, standard, deviant):
    """Every run with one standard image: first presentation, silencing, held prediction, shuffled weights, oddball."""
    sim = port.simulate
    if route == "jaxfne":
        import jaxfne_route

        sim = jaxfne_route.simulate
    W, X, _ = port.load_authors_data(data)

    def present(k, W=W, **kw):
        out = sim(W, [X[k:k + 1]], **kw)
        cut = {c: out[c][port.ISI_STEPS:, 0] for c in CELLS}
        return features({**cut, "pred": out["pred"][0]}, X[k]), out["state"], cut, out["pred"][0]

    row = {"standard_image": standard, "deviant_image": deviant}
    row["control"], state, traces, final = present(standard)
    for name, kw in (("pv", {"silence": "pv"}), ("sst", {"silence": "sst"}), ("vip", {"silence": "vip"}),
                     ("held", {"held": final[None]}), ("shuffled", {"W": shuffled(W)})):
        row[name], _, tr, _ = present(standard, **kw)
        traces.update({f"{name}/{c}": x for c, x in tr.items()})
    row["standard"], row["deviant"] = {"1": {c: row["control"][c]["peak"] for c in CELLS}}, {}
    for place in range(2, max(PLACES) + 1):
        if place in PLACES:
            row["deviant"][str(place)] = {c: present(deviant, state=state)[0][c]["peak"] for c in CELLS}
        if place < max(PLACES):
            got, state, _, _ = present(standard, state=state)
            row["standard"][str(place)] = {c: got[c]["peak"] for c in CELLS}
    return row, {k: np.asarray(v[::10], dtype=np.float32) for k, v in traces.items()}


def score(rows):
    by_image = {r["standard_image"]: r for r in rows}

    def osc(r, cells, lo=0.0, hi=np.inf):
        return all(lo <= r[c]["side_peak"][0] <= hi and r[c]["side_peak"][1] > 0.3 for c in cells)

    def swing(r, c):
        return r[c]["swing"][1] / r[c]["swing"][0]

    tests = {
        "RECON": lambda r: r["control"]["mse"] < r["shuffled"]["mse"],
        "OSC": lambda r: osc(r["control"], CELLS, 5.0, 7.5) and all(swing(r["control"], c) < 0.8 for c in CELLS),
        "LOOP": lambda r: not any(r["held"][c]["side_peak"][1] > 0.3 for c in PE)
        and 0.1 < sum(r["held"][c]["late_mean"] for c in PE) / sum(r["control"][c]["late_mean"] for c in PE) < 10,
        "PV-RAMP": lambda r: all(r["pv"][c]["late_mean"] > 10 * r["control"][c]["late_mean"]
                                 and r["pv"][c]["late_mean"] > r["pv"][c]["before_late_mean"] for c in PE),
        "PV-RHYTHM": lambda r: all(r["pv"][c]["late_sd_detrended"] < r["control"][c]["late_sd_detrended"] for c in PE),
        "SST-PERSIST": lambda r: osc(r["sst"], PE) and all(swing(r["sst"], c) >= 0.9 for c in PE),
        "VIP-SHUT": lambda r: all(r["vip"][c]["late_mean"] < 0.01 * r["control"][c]["late_mean"] for c in PE),
        "ORDER": lambda r: max(r["control"]["mse"], r["pv"]["mse"]) < r["sst"]["mse"] < r["vip"]["mse"],
        "PV-COST": lambda r: r["pv"]["mse"] > r["control"]["mse"],
        # The same image as deviant (after another standard) and as fourth standard.
        "ODDBALL": lambda r: all(r["deviant"]["4"][c] > by_image[r["deviant_image"]]["standard"]["4"][c] for c in PE),
        "EARLY": lambda r: all(r["deviant"]["2"][c] > r["deviant"]["6"][c] for c in PE),
    }
    n = {k: sum(bool(t(r)) for r in rows) for k, t in tests.items()}
    need = int(np.ceil(0.9 * len(rows)))
    crit = {k: v >= need for k, v in n.items()}
    return {
        "criteria": crit, "images_passing": n, "n_images": len(rows),
        "lesson_tests": {"oscillation": crit["OSC"] and crit["LOOP"],
                         "silence": all(crit[k] for k in ("PV-RAMP", "PV-RHYTHM", "SST-PERSIST", "VIP-SHUT", "ORDER")),
                         "oddball": crit["ODDBALL"] and crit["EARLY"]},
        "median_mse": {k: float(np.median([r[k]["mse"] for r in rows])) for k in ("control", "pv", "sst", "vip", "shuffled")},
        "median_hz": {k: {c: float(np.median([r[k][c]["side_peak"][0] for r in rows])) for c in CELLS}
                      for k in ("control", "sst")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=("jaxfne", "authors"), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=int, default=N_IMAGES, help="fewer than 10 is a smoke run on pilot images")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    t0 = time.perf_counter()
    full = a.images == N_IMAGES
    images = pick_images(port.load_authors_data(a.data)[2]) if full else list(range(a.images))
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one_image, a.route, a.data, k, images[(i + 1) % len(images)]) for i, k in enumerate(images)]
        got = []
        for f in futs:
            got.append(f.result())
            print(len(got), "of", len(images), round(time.perf_counter() - t0), "s", flush=True)
    rows = [g[0] for g in got]
    res = {"paper": "lee2025", "figure": "4, 5, 6", "route": a.route, "criteria_file": "CRITERIA_DYNAMICS.md",
           "status": "draft criteria, unsigned" if full else "smoke run, not scored",
           "code_sha": lane_kit.git_sha(ROOT), "data_sha256": port.DATA_SHA256, "images": images,
           "elapsed_s": round(time.perf_counter() - t0, 1), **score(rows), "rows": rows}
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.route}{'' if full else '_smoke'}"
    (a.out / f"score_{name}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(a.out / f"traces_{name}.npz", **{k: np.stack([g[1][k] for g in got]) for k in got[0][1]})
    print(json.dumps({"status": res["status"], "images_passing": res["images_passing"]}))


if __name__ == "__main__":
    main()
