"""Panel "3 v1(t)": voltage trace of cell 1 of the Fig. 3 network (criteria: ../PREREG_3v1.md, draft).

Repeats the P6 library run (``core/run_izh_core.py``), which stored scores only, and scores cell 1.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


core = _load("izh_core_for_3v1", LANE / "core" / "run_izh_core.py")
ref = _load("izh_ref_for_3v1", LANE / "net_reference.py")

SEEDS = (2, 3, 4, 5, 6)
T_S = 10.2
STEPS_PER_S = int(round(1000.0 / core.DT_MS))
BAND = (4, 16)


def run_seed(seed):
    """One library run; returns (V_m, spikes) as (n_steps, 1000) arrays."""
    model = core.build_core_model(seed)
    assert str(model.params["emitter"].labels[0]) == "E", "V1: cell 1 is not excitatory"
    res = model.simulate(core.core_simulation(seed, T_S))
    v, s = np.asarray(res.V_m), np.asarray(res.spikes) > 0
    n_steps = int(round(T_S * STEPS_PER_S))
    assert v.shape == s.shape == (n_steps, core.N), (v.shape, s.shape)
    return v, s


def summarize(v, s):
    win = s[:STEPS_PER_S]
    rows = np.flatnonzero(win[:, 0])
    isi = np.diff(rows) * core.DT_MS
    sub = v[:STEPS_PER_S, 0][~win[:, 0]]
    e_counts = win[:, :core.N_E].sum(axis=0)
    k = int(core.DISCARD_MS / core.DT_MS)
    return {
        "n_spikes_cell1": int(rows.size),
        "spike_times_ms": [float((r + 1) * core.DT_MS) for r in rows],
        "isi_cv": float(isi.std() / isi.mean()) if isi.size >= 2 else None,
        "subthreshold_v_min_max_mV": [float(sub.min()), float(sub.max())],
        "share_E_cells_in_band": float(np.mean((e_counts >= BAND[0]) & (e_counts <= BAND[1]))),
        "cell1_count_per_1s_window": [int(s[i * STEPS_PER_S:(i + 1) * STEPS_PER_S, 0].sum())
                                      for i in range(10)],
        "mean_rate_hz_after_200ms": float(s[k:].sum() / (core.N * (s.shape[0] - k) * core.DT_MS / 1000.0)),
        "v2": "pass" if BAND[0] <= rows.size <= BAND[1] else "fail",
    }


def reference_seed(seed):
    rng = np.random.default_rng(seed)
    net = ref.build_network(rng)
    s = ref.simulate(net, 1000, rng)["spikes"]
    counts = s[:, :core.N_E].sum(axis=0)
    return {"n_spikes_cell1": int(counts[0]),
            "share_E_cells_in_band": float(np.mean((counts >= BAND[0]) & (counts <= BAND[1])))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", required=True, help="directory for the cell-1 trace files")
    ap.add_argument("--out", default=str(LANE / "scores" / "3v1_score.json"))
    a = ap.parse_args()
    traces = Path(a.traces)
    traces.mkdir(parents=True, exist_ok=True)
    stored = json.loads((LANE / "core" / "p6_v2_score.json").read_text())["scores"]
    sha = subprocess.run(["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    import jax

    out = {"criteria": "PREREG_3v1.md (draft, not owner-signed)", "code_sha": sha,
           "jax": jax.__version__, "backend": jax.devices()[0].platform,
           "V1": "pass",  # run_seed stops the run when cell 1 is not excitatory
           "seeds": {}, "controls": {}, "reference_arm": {}}
    for seed in SEEDS:
        v, s = run_seed(seed)
        rec = summarize(v, s)
        stored_n1 = stored[str(seed)]["N1"]["numbers"]["mean_rate_hz"]
        rec["stored_P6_mean_rate_hz"] = stored_n1
        rec["g0"] = "pass" if abs(rec["mean_rate_hz_after_200ms"] - stored_n1) <= 0.29 else "fail"
        out["seeds"][str(seed)] = rec
        trace = v[:STEPS_PER_S, 0].astype(np.float32).copy()
        trace[s[:STEPS_PER_S, 0]] = 30.0
        np.savez_compressed(traces / f"v1_seed{seed}.npz", v_mV=trace, dt_ms=core.DT_MS)
        print(seed, rec["n_spikes_cell1"], rec["v2"], rec["mean_rate_hz_after_200ms"], stored_n1, flush=True)

    noise, w_i = dict(core.NOISE_STD), core.W_RANGE["I"]
    for name in ("K1_no_noise", "K2_no_inhibition"):
        if name == "K1_no_noise":
            core.NOISE_STD.update({"E": 0.0, "I": 0.0})
        else:
            core.W_RANGE["I"] = (0.0, 1e-9)  # the builder refuses lo == hi; numerically zero
        out["controls"][name] = {}
        for seed in SEEDS:
            rec = summarize(*run_seed(seed))
            out["controls"][name][str(seed)] = {k: rec[k] for k in ("n_spikes_cell1", "v2", "mean_rate_hz_after_200ms")}
            print(name, seed, rec["n_spikes_cell1"], rec["v2"], flush=True)
        core.NOISE_STD.update(noise)
        core.W_RANGE["I"] = w_i

    out["reference_arm"] = {str(s): reference_seed(s) for s in SEEDS}
    n_pass = sum(r["v2"] == "pass" for r in out["seeds"].values())
    gates = all(r["g0"] == "pass" for r in out["seeds"].values())
    out["n_seeds_v2_pass"] = n_pass
    out["verdict"] = ("not scored (G0)" if not gates else
                      "pass" if n_pass == 5 else "partial" if n_pass >= 3 else "fail")
    out["controls_failed_as_required"] = all(r["v2"] == "fail" for c in out["controls"].values() for r in c.values())
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(out["verdict"], n_pass, out["controls_failed_as_required"], out["reference_arm"])


if __name__ == "__main__":
    main()
