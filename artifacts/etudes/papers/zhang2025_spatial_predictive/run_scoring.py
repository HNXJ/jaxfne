"""Runner for the zhang2025 lane: smoke, calibrate, score (PREREG_P3_v2).

  python run_scoring.py smoke
  python run_scoring.py calibrate      # seeds 0-2, rate-range targets only
  python run_scoring.py score          # seeds 100-107, scoring per PREREG_P3_v2 §3

Outputs: artifacts/runs/replications/zhang2025_spatial_predictive/{calibration,score}.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_zhang2025 as m  # noqa: E402

OUT = m.REPO / "artifacts" / "runs" / "replications" / "zhang2025_spatial_predictive"
MS = m.MICRO_BLOCKS
N_TRAIN = int(os.environ.get("ZH_NTRAIN", 40))
N_TEST = int(os.environ.get("ZH_NTEST", 6))
CAL_SEEDS = [0, 1, 2]
SCORE_SEEDS = list(range(100, 108))

VR_NAMES = ["a", "b", "c", "d", "n", "x"]
VR_TRAIN = "aabbccdd"
VR_CONDS = {
    "std": "aabbccdd",  # C3
    "nov": "aabbnndd",  # N3
    "ctl": "aabbdddd",  # D3 in C slot
    "gray": "aabbxxdd",  # G3
    "c3": "aabbcxdd",  # shortened c3
    "ccc3": "aabbcccdd",
    "8xc3": "aabbcccccccccdd",  # 8 copies of c: 8 micro slots
}
ST_NAMES = ["a", "b", "c", "n", "x"]
ST_TRAIN_SETS = {
    "ABCG": [("a", 200), ("b", 100), ("c", 300), ("x", 100)],
    "ABACG": [("a", 100), ("b", 200), ("a", 100), ("c", 200), ("x", 300)],
}
ST_CONDS = {
    "ABCG": [("a", 200), ("b", 100), ("c", 300), ("x", 100)],
    "ANCG": [("a", 200), ("n", 100), ("c", 300), ("x", 100)],
    "AGCG": [("a", 200), ("x", 100), ("c", 300), ("x", 100)],
    "ABACG": [("a", 100), ("b", 200), ("a", 100), ("c", 200), ("x", 300)],
    "ABANG": [("a", 100), ("b", 200), ("a", 100), ("n", 200), ("x", 300)],
    "ABABG": [("a", 100), ("b", 200), ("a", 100), ("b", 200), ("x", 300)],
}


def vr_slots(seq: str):
    return [(ch, MS) for ch in seq]


def trial_len(slots):
    return sum(nb for _, nb in slots)


def window_bounds_vr(seq: str):
    """Micro-slot index -> block range. Returns dict name->(start,end)."""
    return {i: (i * MS, (i + 1) * MS) for i in range(len(seq))}


def class_masks(counts_train: np.ndarray, windows: dict[str, tuple[int, int]], n_e: int):
    """Assign each neuron to the window with the highest mean rate in training trials."""
    rates = {}
    for k, (s, e) in windows.items():
        rates[k] = counts_train[s:e].mean(axis=0)
    keys = list(windows.keys())
    stacked = np.stack([rates[k] for k in keys], axis=0)
    cls = np.array(keys)[np.argmax(stacked, axis=0)]
    return cls


def run_paradigm(seed: int, p: m.Params, mech_key: str, paradigm: str, rng_key_seed: int = 0):
    import jax

    mech = m.MECH[mech_key]
    net = m.build_network(p, seed)
    names = VR_NAMES if paradigm == "VR" else ST_NAMES
    bank = m.make_pattern_bank(net, p, names, seed)
    sim = m._make_sim(mech)
    key = jax.random.PRNGKey(seed * 1000 + rng_key_seed)
    state = m.init_state(net, p)
    res = {}
    if paradigm == "VR":
        train_trials = [vr_slots(VR_TRAIN)] * N_TRAIN
        conds = {k: [vr_slots(v)] * N_TEST for k, v in VR_CONDS.items()}
        train_seq = VR_TRAIN
    else:
        train_trials = [ST_TRAIN_SETS["ABCG"]] * N_TRAIN
        conds = {k: [v] * N_TEST for k, v in ST_CONDS.items()}
        train_seq = None
    state, c_train, key = m.run_session(sim, state, net, p, mech, bank, names, train_trials, key)
    res["train_counts_sum"] = None
    trained = state
    out_counts = {}
    for cname, trials in conds.items():
        if paradigm == "VR" and cname == "8xc3":
            pass
        st0 = trained
        _, cc, key = m.run_session(sim, st0, net, p, mech, bank, names, trials, key)
        out_counts[cname] = cc
    # naive (untrained) controls for Q-type panels
    naive = {}
    if paradigm == "VR":
        for cname in ["std", "gray", "8xc3"]:
            st0 = m.init_state(net, p)
            _, cc, key = m.run_session(sim, st0, net, p, mech, bank, names, conds[cname], key)
            naive[cname] = cc
    return dict(train=c_train, conds=out_counts, naive=naive, net_n_e=net["n_e"])


def baseline_rate(counts, start, end, pre=50):
    s = max(0, start - pre)
    return counts[s:start].mean(axis=0) / (m.BLOCK_MS / 1000.0)


def calibrate_rates(seed: int, p: m.Params, mech_key: str):
    """Outcome-blind rate summary: spontaneous (gray slot) and evoked (own slot) population rates."""
    r = run_paradigm(seed, p, mech_key, "VR")
    tr = r["train"]
    cc = r["conds"]["std"]
    per_rep = MS * 8
    # gray: from gray condition
    gray = r["conds"]["gray"]
    spont = float(gray[: per_rep].mean() / (m.BLOCK_MS / 1000.0))
    evoked = float(cc[4 * MS: 6 * MS].mean() / (m.BLOCK_MS / 1000.0))
    return dict(spont_hz=spont, evoked_c_hz=evoked)


def score_panels(data_by_mouse: dict, n_by_panel: dict):
    """Compute per-panel verdicts from per-mouse summaries. Returns list of rows."""
    raise NotImplementedError


def main(argv):
    mode = argv[1] if len(argv) > 1 else "smoke"
    p = m.Params()
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        t0 = time.perf_counter()
        r = run_paradigm(0, replace(p, alpha=0.05), "M3", "VR")
        dt = time.perf_counter() - t0
        std = r["conds"]["std"]
        print(f"smoke M3 seed0 wall={dt:.1f}s blocks_std={std.shape}")
        print(f"spont(gray)={std.shape} evoked_c={cal_c(std):.2f}Hz")
        return 0
    raise SystemExit("mode not yet implemented: " + mode)


def cal_c(std):
    return float(std[4 * MS: 6 * MS].mean() / (m.BLOCK_MS / 1000.0))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
