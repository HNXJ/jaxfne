"""Post hoc, unsigned rescore of the SYN row of the signed P3 v2 rasters.

The signed run reported the per-neuron mean Fano factor under SYN; the
preregistration (``prereg/P3_v2_signed.md`` line 46) asks for the Fano factor of
the summed count of 100 cells. This reads the saved scored rasters (seeds 4-8),
checks each population's rate against the signed manifest, and writes the
prereg estimand to a new file. It never touches the signed manifests or
``run/p3_v2_score.json``, and its output is not a verdict.

    python rescore_syn_post_hoc.py RUN_DIR OUT_JSON

RUN_DIR holds ``seed4`` ... ``seed8``, each with ``manifest.json`` and
``spikes_seed<k>_scored.npz`` (the saved scored run).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[4]))
sys.path.insert(0, str(_HERE.parent))

import potjans2014_api as L  # noqa: E402

SEEDS = (4, 5, 6, 7, 8)
DROP_S = 0.5


def _pop_ids(entry):
    """Per-neuron (layer, type) ids in raster order, from the manifest's population sizes."""
    ids = []
    for name, row in entry["pops"].items():
        layer, cell = (name[:-1], "E") if name.endswith("E") else (name[:-2], "PV")
        ids += [(layer, cell)] * int(row["n"])
    return ids


def rescore_seed(run_dir, seed):
    """SYN_popfano_3ms for one seed, after checking the rates against the manifest."""
    base = Path(run_dir) / ("seed%d" % seed)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["runs"][0]
    spikes = np.load(base / entry["file"])["spikes"]
    pop_ids = _pop_ids(entry)
    if spikes.shape[1] != len(pop_ids):
        raise SystemExit("seed %d: raster has %d cells, manifest %d"
                         % (seed, spikes.shape[1], len(pop_ids)))
    dt_ms = float(entry["dt_ms"])
    kept = spikes[int(round(DROP_S * 1000.0 / dt_ms)):]
    dur_s = kept.shape[0] * dt_ms / 1000.0
    want = entry["estimands_p3v2"]["rates_hz"]
    syn = {}
    for pop in sorted(set(pop_ids)):
        name = "%s%s" % pop
        cols = [i for i, q in enumerate(pop_ids) if q == pop]
        rate = float(kept[:, cols].sum()) / (len(cols) * dur_s)
        if abs(rate - want[name]) > 1e-9 * max(1.0, abs(rate)):
            raise SystemExit("seed %d %s: raster rate %r differs from manifest %r"
                             % (seed, name, rate, want[name]))
        steps = int(round(L.SYN_WINDOW_S * 1000.0 / dt_ms))
        syn[name] = L.population_fano_factor(
            kept[:steps, cols[:L.SYN_N_CELLS]], bin_size_ms=3.0, dt_ms=dt_ms)
    return syn, manifest.get("git_sha")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rescore_syn_post_hoc.py")
    parser.add_argument("run_dir")
    parser.add_argument("out_json")
    args = parser.parse_args(argv)
    per_seed, shas = {}, set()
    for seed in SEEDS:
        per_seed[str(seed)], sha = rescore_seed(args.run_dir, seed)
        shas.add(sha)
    pops = sorted(per_seed[str(SEEDS[0])])
    mean = {p: float(np.mean([per_seed[str(s)][p] for s in SEEDS])) for p in pops}
    order = sorted(mean, key=mean.get)
    doc = {"status": "post hoc, unsigned",
           "note": "Rescore of the SYN row only, with the estimand the signed "
                   "preregistration names (Fano factor of the summed count of "
                   "100 cells, 3 ms bins, first 5 s after the 0.5 s drop). Not "
                   "a verdict; the signed run/p3_v2_score.json stands.",
           "signed_run_git_sha": sorted(str(s) for s in shas),
           "seeds": list(SEEDS),
           "SYN_popfano_3ms_by_seed": per_seed,
           "SYN_popfano_3ms_mean": mean,
           "mean_order_low_to_high": order}
    Path(args.out_json).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8")
    print("wrote %s" % args.out_json)
    for p in order:
        print("%-5s %.3f" % (p, mean[p]))


if __name__ == "__main__":
    main()
