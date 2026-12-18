"""Runner for the zhang2025 lane: smoke, calibrate, score (PREREG_P3_v2).

  python run_scoring.py smoke
  python run_scoring.py calibrate      # seeds 0-2, outcome-blind rate targets only
  python run_scoring.py score          # seeds 100-107, panel rules of PREREG_P3_v2 §3

Writes JSON under artifacts/runs/replications/zhang2025_spatial_predictive/.
Env: ZH_NTRAIN (default 40), ZH_NTEST (default 6) for quick runs only.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import jax
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_zhang2025 as m  # noqa: E402

OUT = m.REPO / "artifacts" / "runs" / "replications" / "zhang2025_spatial_predictive"
MS = m.MICRO_BLOCKS  # 840 ms micro-slot
BMS = 0.01  # s per block
N_TRAIN = int(os.environ.get("ZH_NTRAIN", 40))
N_TEST = int(os.environ.get("ZH_NTEST", 6))
CAL_SEEDS = [0, 1, 2]
SCORE_SEEDS = list(range(100, 108))

# ---- VR paradigm: one letter per micro-slot (a=A landmark half, etc.; x = gray)
VR_TRAIN = "aabbccdd"
VR_CONDS = {
    "std": "aabbccdd",  # C3
    "nov": "aabbnndd",  # N3
    "ctl": "aabbdddd",  # D3 in C slot
    "gray": "aabbxxdd",  # G3
    "c3": "aabbcxdd",  # shortened c3 (one c + gray)
    "ccc3": "aabbcccdd",
    "8xc3": "aabb" + "c" * 8 + "dd",
    "anes": "aabbccdd",  # anesthesia: low gain, trained network
}
VR_NAIVE = ["std", "gray", "8xc3"]
VR_NAMES = ["a", "b", "c", "d", "n", "x"]
VR_WIN = {
    "A": (0, 2 * MS), "B": (2 * MS, 4 * MS), "C": (4 * MS, 6 * MS), "D": (6 * MS, 8 * MS),
    "m4": (4 * MS, 5 * MS), "m5": (5 * MS, 6 * MS), "m6": (6 * MS, 7 * MS), "m11": (11 * MS, 12 * MS),
}

# ---- static paradigms: explicit slot durations (blocks); letters per slot
ST_NAMES = ["a", "b", "c", "n", "x"]
ST_SPEC = {
    "ABCG": ("abcx", [200, 100, 300, 100]),
    "ANCG": ("ancx", [200, 100, 300, 100]),
    "AGCG": ("axcx", [200, 100, 300, 100]),
    "ABACG": ("abacx", [100, 200, 100, 200, 300]),
    "ABANG": ("abanx", [100, 200, 100, 200, 300]),
    "ABABG": ("ababx", [100, 200, 100, 200, 300]),
}
ST_TRAIN = {"S1": "ABCG", "S2": "ABACG"}
ST_CONDS = {"S1": ["ABCG", "ANCG", "AGCG"], "S2": ["ABACG", "ABANG", "ABABG"]}

_SIM_CACHE: dict = {}


def _sim(mech_key: str):
    if mech_key not in _SIM_CACHE:
        _SIM_CACHE[mech_key] = m._make_sim(m.MECH[mech_key])
    return _SIM_CACHE[mech_key]


def vr_slots(seq: str):
    return [(ch, MS) for ch in seq]


def st_slots(name: str):
    letters, durs = ST_SPEC[name]
    return list(zip(letters, durs))


def trial_L(slots):
    return sum(nb for _, nb in slots)


def run_kind(seed: int, p: m.Params, mech_key: str, kind: str, only=None):
    """kind in {VR, S1, S2}. Returns dict: train counts, cond counts (n_rep, L, N), layouts."""
    net_seed = {"VR": seed, "S1": seed + 10000, "S2": seed + 20000}[kind]
    net = m.build_network(p, net_seed)
    names = VR_NAMES if kind == "VR" else ST_NAMES
    bank = m.make_pattern_bank(net, p, names, net_seed)
    bank_low = {k: v * 0.5 for k, v in bank.items()}
    sim = _sim(mech_key)
    key = jax.random.PRNGKey(net_seed)
    if kind == "VR":
        train_trials = [vr_slots(VR_TRAIN)] * N_TRAIN
        cond_slots = {k: vr_slots(v) for k, v in VR_CONDS.items()}
    else:
        tname = ST_TRAIN[kind]
        train_trials = [st_slots(tname)] * N_TRAIN
        cond_slots = {k: st_slots(k) for k in ST_CONDS[kind]}
    state0 = m.init_state(net, p)
    state, c_train, key = m.run_session(sim, state0, net, p, mech_key, bank, names, train_trials, key)
    res = {"train": c_train.reshape(N_TRAIN, trial_L(train_trials[0]), -1), "cond": {}, "naive": {}, "layout": {}}
    for cname, slots in cond_slots.items():
        if only is not None and cname not in only:
            continue
        bk = bank_low if cname == "anes" else bank
        _, cc, key = m.run_session(sim, state, net, p, mech_key, bk, names, [slots] * N_TEST, key)
        res["cond"][cname] = cc.reshape(N_TEST, trial_L(slots), -1)
        res["layout"][cname] = slots
    if kind == "VR" and (only is None or any(c in VR_NAIVE for c in (only or []))):
        for cname in VR_NAIVE:
            if only is not None and cname not in only:
                continue
            _, cc, key = m.run_session(sim, m.init_state(net, p), net, p, mech_key, bank, names,
                                       [cond_slots[cname]] * N_TEST, key)
            res["naive"][cname] = cc.reshape(N_TEST, trial_L(cond_slots[cname]), -1)
    return res


def rate_window(arr, start, end, pre=50):
    """arr: (n_rep, L, N) counts. Mean rate in [start,end) minus the 500 ms before start."""
    w = arr[:, start:end, :].mean(axis=(0, 1)) / BMS
    s0 = max(0, start - pre)
    base = arr[:, s0:start, :].mean(axis=(0, 1)) / BMS if start > s0 else np.zeros_like(w)
    return w - base


def static_windows(slots):
    out, t = {}, 0
    for i, (ch, nb) in enumerate(slots):
        out[f"S{i + 1}"] = (t, t + nb)
        t += nb
    return out


def classify(train, windows: dict[str, tuple[int, int]], letter_of: dict[str, str]):
    """Cell class = letter of the window with the highest mean training rate (first occurrence per letter)."""
    per = {}
    for wname, (s, e) in windows.items():
        if wname in letter_of:
            per[wname] = train[:, s:e, :].mean(axis=(0, 1)) / BMS
    keys = list(per.keys())
    stacked = np.stack([per[k] for k in keys])
    cls_idx = np.argmax(stacked, axis=0)
    return np.array([letter_of[keys[i]] for i in cls_idx])


def class_values(arr, windows_by_name: dict, classes, pre=50):
    """Mean over neurons in each class of rate_window, for each named window."""
    out = {}
    for wname, (s, e) in windows_by_name.items():
        r = rate_window(arr, s, e, pre)
        for c in np.unique(classes):
            out[(wname, c)] = float(r[classes == c].mean())
    return out


def tile_fraction(arr, windows_by_name, classes, letters):
    """Fraction of neurons whose peak window (test trials) is their class window."""
    keys = [w for w in windows_by_name if w in letters]
    rates = np.stack([rate_window(arr, *windows_by_name[w]) for w in keys])
    peak = np.array(keys)[np.argmax(rates, axis=0)]
    lab = np.array([letters[k] for k in peak])
    return float(np.mean(lab == classes))


def mouse_summary(seed: int, p: m.Params, mech_key: str):
    """Per mouse: class-level window values for every condition, plus tile fractions."""
    vr = run_kind(seed, p, mech_key, "VR")
    s1 = run_kind(seed, p, mech_key, "S1")
    s2 = run_kind(seed, p, mech_key, "S2")
    V = {}
    # VR classes from training: windows A,B,C,D
    vr_letters = {"A": "A", "B": "B", "C": "C", "D": "D"}
    vr_train_w = {k: VR_WIN[k] for k in ["A", "B", "C", "D"]}
    vr_cls = classify(vr["train"], vr_train_w, vr_letters)
    for cname, arr in vr["cond"].items():
        V.update({("VR", cname) + k: v for k, v in class_values(arr, VR_WIN, vr_cls).items()})
    for cname, arr in vr["naive"].items():
        V.update({("VRnaive", cname) + k: v for k, v in class_values(arr, VR_WIN, vr_cls).items()})
    tiles = {"VR_std": tile_fraction(vr["cond"]["std"], vr_train_w, vr_cls, vr_letters)}
    for kind, res in (("S1", s1), ("S2", s2)):
        for cname, arr in res["cond"].items():
            lay = res["layout"][cname]
            wins = static_windows(lay)
            letters = {f"S{i + 1}": ch for i, (ch, _) in enumerate(lay)}
            if cname == ST_TRAIN[kind]:
                tr_w = static_windows(res["layout"][cname])
                tr_letters = {k: v for k, v in letters.items() if v in "abcx"}
                first = {}
                for k, v in tr_letters.items():
                    first.setdefault(v, k)
                first_map = {k: v for v, k in first.items()}
                cls = classify(res["train"], tr_w, first_map)
                tiles[f"{kind}_std"] = tile_fraction(arr, tr_w, cls, first_map)
                cls_ref = cls
                wins_ref = tr_w
            V.update({(kind, cname) + k: v for k, v in class_values(arr, wins, cls_ref).items()})
    # static class map (fixed per kind from its training trials)
    return V, tiles


# ---------------------------- scoring ----------------------------

def panel_specs():
    """PREREG_P3_v2 §3 panel rules. Each comparison: (mode, cond1, win1, cond2, win2, cls, claim, paper_p, modeled)."""
    VR = "VR"
    P = {}
    def vr(c1, w1, c2, w2, cls, claim, pp=None, mod=True):
        return ("S" if pp is not None else ("Q" if c2 != "_" else "Q"), (VR, c1), w1, ((VR, c2) if c2 != "_" else None), w2, cls, claim, pp, mod)
    def st(kind, c1, w1, c2, w2, cls, claim, pp=None, mod=True, mode=None):
        md = mode or ("S" if pp is not None else "Q")
        return (md, (kind, c1), w1, ((kind, c2) if c2 else None), w2, cls, claim, pp, mod)
    # Figure 1
    P["1C"] = dict(n=7, metric="T", comps=[])
    P["1D"] = dict(n=7, metric="Q", comps=[vr("nov", "C", "std", "C", "B", +1), vr("nov", "C", "std", "C", "D", +1)])
    P["1E"] = dict(n=7, metric="S", comps=[vr("nov", "C", "std", "C", "B", +1, 2.68e-4), vr("nov", "C", "std", "C", "B", +1, 1.41e-3, False),
                                           vr("nov", "C", "std", "C", "B", +1, 9.17e-3, False), vr("nov", "C", "std", "C", "B", +1, 1.76e-3, False),
                                           vr("nov", "C", "std", "C", "D", +1, 4.83e-4), vr("nov", "C", "std", "C", "D", +1, 4.96e-3, False),
                                           vr("nov", "C", "std", "C", "D", +1, 5.90e-3, False), vr("nov", "C", "std", "C", "D", +1, 0.0731, False)])
    P["1G"] = dict(n=5, metric="Q", comps=[vr("ctl", "C", "std", "C", "B", -1), vr("ctl", "C", "std", "C", "D", -1)])
    P["1H"] = dict(n=5, metric="S", comps=[vr("ctl", "C", "ctl", "D", "B", 0, 0.370, False)])  # placeholder, see below
    P["1J"] = dict(n=3, metric="Q", comps=[vr("nov", "C", "std", "C", "B", +1), vr("nov", "C", "std", "C", "D", +1)])
    P["1K"] = dict(n=3, metric="S", comps=[vr("nov", "C", "std", "C", "B", +1, 2.54e-3), vr("nov", "C", "std", "C", "B", +1, 0.0990, False),
                                           vr("nov", "C", "std", "C", "B", +1, 0.107, False), vr("nov", "C", "std", "C", "B", +1, 0.116, False),
                                           vr("nov", "C", "std", "C", "D", +1, 0.0419), vr("nov", "C", "std", "C", "D", +1, 0.0440, False),
                                           vr("nov", "C", "std", "C", "D", +1, 0.499, False), vr("nov", "C", "std", "C", "D", +1, 0.0723, False)])
    # Figure 2
    P["2A"] = dict(n=6, metric="Q", comps=[vr("c3", "C", "std", "C", "C", -1)])
    P["2B"] = dict(n=6, metric="S", comps=[vr("c3", "m5", "std", "m5", "C", 0, 0.133, False)])
    P["2D"] = dict(n=6, metric="Q", comps=[vr("gray", "C", None, None, "B", +1), vr("gray", "C", None, None, "D", +1)])
    P["2E"] = dict(n=6, metric="S", comps=[vr("gray", "C", "std", "C", "B", +1, 0.685)])
    P["2G"] = dict(n=6, metric="Q", comps=[])
    P["2H"] = dict(n=6, metric="S", comps=[])
    # Figure 3
    P["3B"] = dict(n=4, metric="T", comps=[])
    P["3C"] = dict(n=4, metric="Q", comps=[st("S1", "ANCG", "S2", "ABCG", "S2", "A", +1), st("S1", "ANCG", "S2", "ABCG", "S2", "C", +1)])
    P["3D"] = dict(n=4, metric="S", comps=[st("S1", "ANCG", "S2", "ABCG", "S2", "A", +1, 0.0250), st("S1", "ANCG", "S2", "ABCG", "S2", "C", +1, 8.88e-3)])
    P["3F"] = dict(n=5, metric="Q", comps=[st("S1", "AGCG", "S2", None, None, "A", +1), st("S1", "AGCG", "S2", None, None, "C", +1)])
    P["3G"] = dict(n=5, metric="S", comps=[st("S1", "AGCG", "S2", "ABCG", "S2", "A", +1, 7.79e-3), st("S1", "AGCG", "S2", "ABCG", "S2", "C", +1, 4.94e-3)])
    # Figure 4
    P["4B"] = dict(n=6, metric="Q", comps=[st("S2", "ABANG", "S4", "ABACG", "S4", "A", +1), st("S2", "ABANG", "S4", "ABACG", "S4", "B", +1)])
    P["4C"] = dict(n=6, metric="S", comps=[st("S2", "ABANG", "S4", "ABACG", "S4", "A", +1, 1.23e-3), st("S2", "ABANG", "S4", "ABACG", "S4", "B", +1, 5.42e-5)])
    P["4E"] = dict(n=6, metric="Q", comps=[st("S2", "ABABG", "S4", "ABABG", "S2", "B", -1)])
    P["4F"] = dict(n=6, metric="S", comps=[st("S2", "ABABG", "S4", "ABABG", "S2", "A", 0, 0.174, False), st("S2", "ABABG", "S4", "ABABG", "S2", "B", 0, 0.214, False),
                                           st("S2", "ABABG", "S5", "ABACG", "S5", "A", +1, 0.0245), st("S2", "ABABG", "S5", "ABACG", "S5", "B", +1, 3.42e-3)])
    # Figure 5
    P["5A"] = dict(n=7, metric="Q", comps=[vr("ccc3", "m6", "ccc3", "m5", "C", +1)])
    P["5B"] = dict(n=7, metric="S", comps=[vr("ccc3", "C", "std", "C", "C", +1, 3.40e-3), vr("ccc3", "C", "std", "C", "C", +1, 8.26e-3, False),
                                           vr("ccc3", "C", "std", "C", "C", +1, 0.623, False), vr("ccc3", "C", "std", "C", "C", +1, 0.0948, False),
                                           vr("ccc3", "C", "std", "C", "D", +1, 0.0489), vr("ccc3", "C", "std", "C", "D", +1, 0.0986, False),
                                           vr("ccc3", "C", "std", "C", "D", +1, 0.618, False), vr("ccc3", "C", "std", "C", "D", +1, 0.0335, False)])
    P["5D"] = dict(n=7, metric="Q", comps=[vr("8xc3", "m11", "8xc3", "m5", "C", +1)])
    P["5E"] = dict(n=7, metric="S", comps=[vr("8xc3", "C", "std", "C", "C", +1, 5.80e-4), vr("8xc3", "C", "std", "C", "C", +1, 0.0126, False),
                                           vr("8xc3", "C", "std", "C", "C", +1, 0.838, False), vr("8xc3", "C", "std", "C", "C", +1, 3.00e-3, False),
                                           vr("8xc3", "C", "std", "C", "D", +1, 1.82e-4), vr("8xc3", "C", "std", "C", "D", +1, 0.0437, False),
                                           vr("8xc3", "C", "std", "C", "D", +1, 0.934, False), vr("8xc3", "C", "std", "C", "D", +1, 0.548, False)])
    P["5G"] = dict(n=6, metric="Q", comps=[])
    P["5H"] = dict(n=6, metric="S", comps=[])
    # Supplement S2 (anesthesia): S2A/S2B rules; S2C blocked (listed order unresolved) -> 0
    P["S2A"] = dict(n=4, metric="Q", comps=[("N", ("VR", "anes"), "nov_anes", None, None, "B", 0, None, True)])
    P["S2B"] = dict(n=4, metric="Q", comps=[])
    P["S2C"] = dict(n=4, metric="blocked", comps=[])
    return P


def score_mice(summaries, tiles_list, n_mice):
    """Compute per-panel verdicts from per-mouse summaries (first n_mice of the list)."""
    raise NotImplementedError("scorer assembled in score_all")


def main(argv):
    mode = argv[1] if len(argv) > 1 else "smoke"
    p = m.Params()
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        t0 = time.perf_counter()
        r = run_kind(0, replace_alpha(p, 0.05), "M3", "VR", only=["std", "gray"])
        dt = time.perf_counter() - t0
        c_std = r["cond"]["std"]
        print(f"smoke M3 seed0 VR(std,gray) wall={dt:.1f}s")
        print(f"evoked C={rate_window(c_std, *VR_WIN['C']).mean():.2f} Hz  spont(gray C-window)={rate_window(r['cond']['gray'], *VR_WIN['C']).mean():.2f} Hz")
        return 0
    if mode == "calibrate":
        return calibrate()
    raise SystemExit(f"mode not implemented: {mode}")


def replace_alpha(p, a):
    from dataclasses import replace
    return replace(p, alpha=a)


GRID = {"M1": ("u_dep", [0.2, 0.4]), "M2": ("g_h", [2.0, 5.0]), "M3": ("alpha", [0.02, 0.05])}


def calibrate():
    """Outcome-blind: pick each mechanism strength by rate targets only (spont <= 3 Hz, evoked C 3-15 Hz, closest to 8 Hz)."""
    from dataclasses import replace
    base = m.Params()
    chosen, log = {}, []
    t0 = time.perf_counter()
    for mk, (field, vals) in GRID.items():
        best = None
        for v in vals:
            p = replace(base, **{field: v})
            spont, evoked = [], []
            for sd in CAL_SEEDS:
                r = run_kind(sd, p, mk, "VR", only=["std", "gray"])
                spont.append(float(rate_window(r["cond"]["gray"], *VR_WIN["C"]).mean()))
                evoked.append(float(rate_window(r["cond"]["std"], *VR_WIN["C"]).mean()))
            s_m, e_m = float(np.mean(spont)), float(np.mean(evoked))
            ok = s_m <= 3.0 and 3.0 <= e_m <= 15.0
            log.append(dict(mech=mk, field=field, value=v, spont_hz=s_m, evoked_c_hz=e_m, in_target=ok))
            score = abs(e_m - 8.0) if ok else 1e9
            if best is None or score < best[0]:
                best = (score, v)
        chosen[mk] = best[1]
    # M0 uses base; M4 uses the chosen M2 g_h and M3 alpha jointly (outcome-blind rule)
    chosen["M4"] = {"g_h": chosen["M2"], "alpha": chosen["M3"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(dict(chosen=chosen, log=log, seeds=CAL_SEEDS,
                                                          n_train=N_TRAIN, n_test=2, wall_s=round(time.perf_counter() - t0, 1)), indent=2))
    print(json.dumps(chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
