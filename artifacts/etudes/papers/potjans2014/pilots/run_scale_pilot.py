"""Unscored potjans2014 scale pilot: one (seed, scale) run, summary statistics to JSON.

Usage: POT_SEG=0.5 run_scale_pilot.py SEED SCALE T_S OUT_JSON   (POT_SEG: segment length in s; 0.5 up to scale 0.2, 0.125 at 0.3)
Prediction: artifacts/etudes/papers/potjans2014/pilots/SCALE_PREDICTION.md
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve()
REPO = _here.parents[5]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(_here.parents[1]))
import potjans2014_api as a  # noqa: E402
import scipy.sparse as sp  # noqa: E402

DT = a.DT_MS
DROP_S = 0.5
N_SAMPLE = 200
N_CV = 1000


def mean_offdiag_corr(counts):
    """Mean pairwise Pearson correlation over columns with nonzero variance."""
    v = counts.std(axis=0) > 0
    x = counts[:, v].astype(np.float64)
    k = x.shape[1]
    if k < 2:
        return None, int(k)
    c = np.corrcoef(x, rowvar=False)
    return float((c.sum() - k) / (k * (k - 1))), int(k)


def main():
    seed, scale, t_s, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    import os
    seg_s = float(os.environ.get("POT_SEG", "0.25"))
    t0 = time.perf_counter()
    model = a.J.construct(
        a.build_spec(scale=scale, seed=seed),
        a.nt.RuntimeConfiguration(seed=seed, duration_ms=t_s * 1000.0, dt_ms=DT, emitter="lif"),
    )
    t_construct = time.perf_counter() - t0
    el = model.params["edge_list"]
    n_edges = int(np.asarray(el.pre).shape[0])
    dev = a.jax.devices()[0]

    def _mem():
        try:
            m = dev.memory_stats() or {}
        except Exception:
            m = {}
        return {k: int(m[k]) for k in ("bytes_in_use", "peak_bytes_in_use") if k in m}

    edge_bytes = {nm: int(getattr(el, nm).nbytes) for nm in ("pre", "post", "weight", "receptor_index", "tau_ms", "delay_steps")
                  if getattr(el, nm, None) is not None}
    gpu = {"after_construct": _mem(), "edge_array_bytes": edge_bytes, "segments": []}
    sim = a.build_sim(T_s=t_s, seed=seed)
    seg_steps = int(round(seg_s * 1000.0 / DT))
    parts, state, remaining = [], None, sim.n_steps
    t1 = time.perf_counter()
    while remaining > 0:
        k = min(seg_steps, remaining)
        seg = a.J.Simulation(duration_ms=float(k) * DT, dt_ms=DT, seed=seed,
                             poisson_drive=a.build_drive(seed),
                             runtime=a.J.RuntimeConfig(recurrent_backend="edge_list"))
        if state is None:
            sig, state = model.simulate(seg, return_state=True)
        else:
            sig, state = model.simulate(seg, continuation=state, return_state=True)
        gpu["segments"].append(dict(_mem(), steps=int(k), v_m_bytes=int(np.prod(sig.V_m.shape)) * 4))
        assert bool(np.isfinite(np.asarray(sig.V_m)).all())
        parts.append(np.asarray(sig.spikes, dtype=bool))
        remaining -= k
        del sig
    t_sim = time.perf_counter() - t1
    spikes = np.concatenate(parts, axis=0)
    del parts
    pops = a._pop_index(model)
    n = spikes.shape[1]
    drop = int(round(DROP_S * 1000.0 / DT))
    kept = spikes[drop:]
    dur_s = kept.shape[0] * DT / 1000.0
    cell_counts = kept.sum(axis=0)
    rng = np.random.default_rng(1000 + seed)
    pop_cols = {}
    for i, p in enumerate(pops):
        pop_cols.setdefault("%s%s" % p, []).append(i)
    pop_cols = {k: np.array(v) for k, v in pop_cols.items()}
    samples = {k: np.sort(rng.choice(v, size=min(N_SAMPLE, len(v)), replace=False)) for k, v in pop_cols.items()}

    b3, b100 = int(round(3.0 / DT)), int(round(100.0 / DT))
    nb3, nb100 = kept.shape[0] // b3, kept.shape[0] // b100
    counts_all3 = kept[: nb3 * b3].reshape(nb3, b3, n).sum(axis=1, dtype=np.float32)

    pre = np.asarray(el.pre)
    post = np.asarray(el.post)
    w = np.asarray(el.weight, dtype=np.float32)
    result = {"seed": seed, "scale": scale, "T_s": t_s, "dropped_s": DROP_S, "kept_s": dur_s,
              "n_cells": int(n), "n_edges": n_edges, "wall_s": {"construct": t_construct, "simulate": t_sim},
              "backend": a.jax.default_backend(), "pops": {}}
    for key, cols in pop_cols.items():
        rates = cell_counts[cols] / dur_s
        s = samples[key]
        c3 = kept[: nb3 * b3][:, s].reshape(nb3, b3, len(s)).sum(axis=1)
        c100 = kept[: nb100 * b100][:, s].reshape(nb100, b100, len(s)).sum(axis=1)
        r3, k3 = mean_offdiag_corr(c3)
        r100, k100 = mean_offdiag_corr(c100)
        cvs = a.score(kept[:, rng.choice(cols, size=min(N_CV, len(cols)), replace=False)], DT)["cv_isi"]
        m = np.isin(post, s)
        loc = np.searchsorted(s, post[m])
        W = sp.csr_matrix((w[m], (loc, pre[m])), shape=(len(s), n), dtype=np.float32)
        inp = (W @ counts_all3.T).T
        result["pops"][key] = {
            "n_cells": int(len(cols)), "rate_hz": float(rates.mean()),
            "rate_se_cells": float(rates.std(ddof=1) / np.sqrt(len(cols))),
            "corr_3ms": r3, "corr_3ms_ncells": k3, "corr_100ms": r100, "corr_100ms_ncells": k100,
            "cv_isi": float(cvs),
            "input_mean_3ms": float(inp.mean()), "input_var_3ms": float(inp.var(axis=0).mean()),
            "n_in_edges_sampled": int(m.sum()),
        }
    import hashlib
    result["gpu"] = gpu
    result["seg_s"] = seg_s
    result["spike_sha256_kept"] = hashlib.sha256(np.packbits(kept, axis=None).tobytes()).hexdigest()
    result["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    Path(out).write_text(json.dumps(result, indent=1))
    print("seed %d scale %s cells %d edges %d construct %.0fs simulate %.0fs peak_rss %.0f MB"
          % (seed, scale, n, n_edges, t_construct, t_sim, result["peak_rss_MB"]))
    for key in sorted(result["pops"]):
        p = result["pops"][key]
        print("  %-5s rate %.3f +- %.3f  r3 %s r100 %s cv %.3f invar %.4g"
              % (key, p["rate_hz"], p["rate_se_cells"], p["corr_3ms"], p["corr_100ms"], p["cv_isi"], p["input_var_3ms"]))


if __name__ == "__main__":
    main()
