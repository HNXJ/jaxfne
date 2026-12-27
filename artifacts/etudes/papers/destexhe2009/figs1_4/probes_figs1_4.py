"""Post-result probes and checks for RESULT_FIGS1_4.md. None of this is scored.

``<this file> COMMAND --out DIR`` writes ``DIR/<name>.json``:

- ``probes``: numpy reimplementation of the Fig. 2 circuit against the core
  kernel; one TC cell hit by GABA events; long kicks; ``gi`` / RE ``b`` grid;
  conductances against starting states; ``b`` scan of Figs. 1B and 1D
  (``probes.json``).
- ``init5``: Figs. 3-4 with the kick on 5 % of cells (the port choice of
  SOURCE_P1.md G5; prereg v1 took 10 %), v1 criteria applied unchanged
  (``init5.json``).
- ``replay``: reruns every run behind ``fig34.json`` with ``run_figs1_4.py``
  and compares row by row (``replay.json``).

``init5`` and ``replay`` run in ``--workers`` processes and keep finished runs
in ``--cache`` (restartable).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path

# P-025 repo-root guard: pull jaxfne from this checkout, never site-packages.
_ROOT = str(Path(__file__).resolve().parents[5])
if sys.path[:1] != [_ROOT]:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DT = 0.1


def load():
    spec = importlib.util.spec_from_file_location("run_figs1_4", HERE / "run_figs1_4.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    return r


# ----------------------------------------------- Fig. 2 circuit in plain numpy
TC = np.array([1, 1, 0, 0], bool)  # cells: TC0, TC1, RE0, RE1


def numpy_run(V0, w0, ge_syn, gi_syn, *, dur_ms, dt=DT):
    """The printed equations for 2 TC + 2 RE, all-to-all, no autapse, no drive.

    ``V0``, ``w0``: arrays [batch, 4]. Returns spikes [steps, batch, 4].
    """
    a = np.where(TC, 40.0, 80.0)
    b = np.where(TC, 0.0, 30.0)
    V, w = np.array(V0, float), np.array(w0, float)
    ge, gi = np.zeros_like(V), np.zeros_like(V)
    ref = np.zeros(V.shape, int)
    prev = np.zeros(V.shape, bool)
    out = np.zeros((int(round(dur_ms / dt)),) + V.shape, bool)
    n_ref = int(round(2.5 / dt))
    de, di = np.exp(-dt / 5.0), np.exp(-dt / 10.0)
    for k in range(out.shape[0]):
        n_tc = prev[:, TC].sum(1, keepdims=True)
        n_re = prev[:, ~TC].sum(1, keepdims=True)
        ge = ge * de + np.where(TC, 0.0, ge_syn * n_tc)
        gi = gi * di + np.where(TC, gi_syn * n_re, gi_syn * (n_re - prev))
        current = ge * (0.0 - V) + gi * (-80.0 - V)
        free = ref == 0
        dV = (-10.0 * (V + 60.0) + 25.0 * np.exp((V + 50.0) / 2.5) - w + current) / 200.0
        dw = (a * (V + 60.0) - w) / 600.0
        V = np.where(free, V + dt * dV, -60.0)
        w = w + dt * dw
        sp = free & (V >= -50.0)
        V[sp] = -60.0
        w = w + b * sp
        ref = np.where(sp, n_ref, np.maximum(ref - 1, 0))
        prev = sp
        out[k] = sp
    return out


def summary(sp, dt=DT):
    """Last spike and the rates of the last 3 s for one [steps, 4] raster."""
    any_ = np.flatnonzero(sp.any(axis=1))
    rates = sp[-int(round(3000.0 / dt)):].sum(axis=0) / 3.0
    return {"last_spike_ms": round(float(any_[-1] * dt), 1) if any_.size else None,
            "alive": bool(sp[-int(round(500.0 / dt)):].any()),
            "tc_hz": round(float(rates[:2].mean()), 2), "re_hz": round(float(rates[2:].mean()), 2)}


def times(sp, dt=DT):
    return [np.round(np.flatnonzero(sp[:, i]) * dt, 1).tolist() for i in range(sp.shape[1])]


def kernel_run(r, g, *, dur_ms, V0=None, I_ext=None, dt=DT):
    from jaxfne._construct_adex import adex_kernel_args
    from jaxfne.emitters_adex import simulate_adex

    model = r.build_thalamus(4, 1.0, 1.0, g, 101)
    assert list(model.params["emitter"].labels) == ["E", "E", "PV", "PV"]
    out = simulate_adex(**adex_kernel_args(model, dt), n_steps=int(round(dur_ms / dt)),
                        dt_ms=dt, V0_mV=V0, I_ext_pA=I_ext)
    return np.asarray(out["spikes"]).astype(bool)


def probe_numpy_vs_kernel(r):
    v0 = [-45.0, -60.0, -60.0, -60.0]
    mine = numpy_run([v0], [[0.0] * 4], 30.0, 30.0, dur_ms=1000.0)[:, 0]
    core = kernel_run(r, (30.0, 30.0), dur_ms=1000.0, V0=np.asarray(v0, np.float32))
    return {"V0_mV": v0, "numpy_spike_ms": times(mine), "kernel_spike_ms": times(core),
            "equal": times(mine) == times(core)}


def probe_one_tc():
    """One TC cell at rest given n simultaneous 30 nS GABA events (5 s)."""
    res = {}
    for n in (1, 2):
        V, w, g, w_lo, v_hi = -60.0, 0.0, 30.0 * n, 0.0, -60.0
        for _ in range(50000):
            current = g * (-80.0 - V)
            V, w = (V + DT * (-10 * (V + 60) + 25 * np.exp((V + 50) / 2.5) - w + current) / 200.0,
                    w + DT * (40.0 * (V + 60) - w) / 600.0)
            g *= np.exp(-DT / 10.0)
            w_lo, v_hi = min(w_lo, w), max(v_hi, V)
        res["%d events" % n] = {"min_w_pA": round(float(w_lo), 2),
                                "max_V_mV": round(float(v_hi), 3),
                                "spiked": bool(v_hi >= -50.0)}
    v = -50.0
    res["static_w_for_minus50_pA"] = float(-10 * (v + 60) + 25 * np.exp((v + 50) / 2.5))
    return res


def probe_long_kicks(r):
    import jaxfne as jtfne
    from jaxfne._construct_adex import adex_kernel_args
    from jaxfne.adex_destexhe import subset_drive_kwargs
    from jaxfne.emitters_adex import simulate_adex

    rows = []
    for kick_ms in (200.0, 500.0, 1000.0):
        for weight in (30.0, 6.0):
            for fraction in (0.5, 1.0):
                model = r.build_thalamus(4, 1.0, 1.0, (30.0, 30.0), 101)
                drive = {"n_sources": 1, "rate_hz": 300.0, "weight_nS": weight,
                         "mechanism": "ampa", "target_cell_types": ["E"], "delay_ms": 0.1,
                         "seed": 101, "t_start_ms": 0.0, "t_stop_ms": kick_ms}
                sim = jtfne.Simulation(duration_ms=5000.0, dt_ms=DT, poisson_drive=drive)
                kwargs = adex_kernel_args(model, DT, dtype=sim.resolved_runtime.actual_dtype)
                sp = np.asarray(simulate_adex(
                    **kwargs, **subset_drive_kwargs(model, sim, fraction),
                    n_steps=sim.n_steps, dt_ms=DT)["spikes"]).astype(bool)
                rows.append(dict(summary(sp), kick_ms=kick_ms, weight_nS=weight,
                                 fraction_of_TC=fraction))
    return rows


def probe_gi_b(r):
    rows = []
    for gi in (30.0, 60.0, 100.0, 200.0):
        for re_b in (0.0, 30.0):
            model = r.build_thalamus(4, 1.0, 1.0, (30.0, gi), 101,
                                     cells={"PV": {"b_pA": re_b}})
            sp = r.run_net(model, dur_ms=5000.0, seed=101, targets=("E",), fraction=0.5,
                           weight_nS=30.0, rate_hz=300.0)
            rows.append(dict(summary(sp), ge_nS=30.0, gi_nS=gi, re_b_pA=re_b))
    return rows


def probe_starting_states(r):
    """No kick: conductances against the state the circuit starts in."""
    res = {"tc0_hyperpolarized_numpy": [], "tc0_current_pulse_kernel": [], "random_states": {}}
    grid = ((30.0, 30.0), (30.0, 100.0), (30.0, 200.0), (60.0, 60.0), (25.0, 25.0), (35.0, 35.0))
    V0, w0 = np.full((1, 4), -60.0), np.array([[-400.0, 0.0, 0.0, 0.0]])
    cases = [(ge, gi, 5000.0, DT) for ge, gi in grid]
    cases += [(60.0, 60.0, 20000.0, DT), (60.0, 60.0, 5000.0, 0.01)]
    for ge, gi, dur, dt in cases:
        sp = numpy_run(V0, w0, ge, gi, dur_ms=dur, dt=dt)[:, 0]
        res["tc0_hyperpolarized_numpy"].append(
            dict(summary(sp, dt), ge_nS=ge, gi_nS=gi, dur_ms=dur, dt_ms=dt))
    # The kernel takes no initial w: reach the state with -250 pA on TC0 for 3 s.
    for ge, gi in grid:
        current = np.zeros((int(round(8000.0 / DT)), 4), np.float32)
        current[:int(round(3000.0 / DT)), 0] = -250.0
        sp = kernel_run(r, (ge, gi), dur_ms=8000.0, I_ext=current)
        res["tc0_current_pulse_kernel"].append(
            dict(summary(sp), ge_nS=ge, gi_nS=gi, pulse_pA=-250.0, pulse_ms=3000.0))
    rng = np.random.default_rng(0)
    V0 = rng.uniform(-70.0, -50.0, (150, 4))
    w0 = rng.uniform(-400.0, 200.0, (150, 4))
    for ge, gi in grid:
        sp = numpy_run(V0, w0, ge, gi, dur_ms=5000.0)
        rows = [summary(sp[:, i]) for i in range(sp.shape[1])]
        alive = [x for x in rows if x["alive"]]
        res["random_states"]["ge=%g gi=%g" % (ge, gi)] = {
            "n": len(rows), "alive": len(alive),
            "alive_tc_hz": sorted({x["tc_hz"] for x in alive}),
            "alive_re_hz": sorted({x["re_hz"] for x in alive})}
    res["random_states"]["ranges"] = "V uniform -70..-50 mV, w uniform -400..200 pA, seed 0"
    return res


def probe_b_scan(r):
    """Which ``b`` draws Fig. 1B / 1D as printed (1B in the R-FIG setting)."""
    paper = json.loads(r.FIG1_JSON.read_text())["fig1"]
    res = {}
    for panel, el, bs in (("1B", -70.0, (5, 8, 10, 12)), ("1D", -60.0, (0, 10, 20, 30, 40))):
        rows = []
        for b in bs:
            row = r.base_rows()[panel]
            row.update(EL_mV=el, b_pA=float(b))
            out = {"b_pA": b, "EL_mV": el}
            for protocol in paper[panel]:
                spikes = r.trace_metrics(row, protocol)["spike_ms"]
                if protocol == "depol":
                    out["depol_spikes"] = len(spikes)
                else:
                    out["rebound_spikes"] = sum(1 for s in spikes if s > r.PULSE_MS)
            rows.append(out)
        res[panel] = rows
    return res


def cmd_probes():
    r = load()
    return {"numpy_vs_kernel": probe_numpy_vs_kernel(r), "one_tc_gaba": probe_one_tc(),
            "long_kicks": probe_long_kicks(r), "gi_re_b": probe_gi_b(r),
            "starting_states": probe_starting_states(r), "b_scan": probe_b_scan(r)}


# ------------------------------------------------------- Figs. 3-4 run pools
def one(job):
    key, n, seed, kwargs = job
    return key, load().score_thalamus(n, seed, **kwargs)


def pool_runs(jobs, cache, workers):
    """``{key: row}`` for ``jobs``; finished runs are appended to ``cache``."""
    done = {}
    if cache.exists():
        done = dict(json.loads(x) for x in cache.read_text().splitlines() if x)
    todo = [j for j in jobs if j[0] not in done]
    print("todo", len(todo), "of", len(jobs), flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (key, row) in enumerate(pool.imap_unordered(one, todo), 1):
            done[key] = row
            with cache.open("a") as f:
                f.write(json.dumps([key, row]) + "\n")
            if i % 50 == 0:
                print(i, "of", len(todo), flush=True)
    return done


def cmd_init5(cache, workers):
    r = load()
    jobs = [("kick 5%%|%s|%d|%d" % (rd, n, s), n, s, {"reading": rd, "fraction": 0.05})
            for n in r.PRINTED for rd in ("caption", "rescaled", "counts") for s in r.NET_SEEDS]
    done = pool_runs(jobs, cache, workers)
    res = {}
    for n in r.PRINTED:
        for rd in ("caption", "rescaled", "counts"):
            rows = [done["kick 5%%|%s|%d|%d" % (rd, n, s)] for s in r.NET_SEEDS]
            res["%s N=%d" % (rd, n)] = {
                "verdict": r.net_verdict(rows), "alive": sum(x["alive"] for x in rows),
                "pass": sum(x["pass"] for x in rows), "rows": rows}
    return res


def cmd_replay(recorded, cache, workers):
    """List the runs of ``cmd_fig34`` with a stub scorer, rerun them, compare."""
    r = load()
    jobs = []

    def stub(n, seed, **kwargs):
        key = "run %d" % len(jobs)
        jobs.append((key, n, seed, kwargs))
        return {"key": key, "last_spike_s": 0.0, "pass": False, "alive": False}

    r.score_thalamus = stub
    with tempfile.TemporaryDirectory() as tmp:
        skeleton = r.cmd_fig34(Path(tmp) / "stub.jsonl")
    done = pool_runs(jobs, cache, workers)
    old = json.loads(recorded.read_text())
    differing, seen = [], set()

    def rows_of(node):
        return node["rows"] if isinstance(node, dict) else node

    for section, groups in skeleton.items():
        assert set(groups) == set(old[section]), section
        for name, group in groups.items():
            for stubbed, kept in zip(rows_of(group), rows_of(old[section][name]), strict=True):
                seen.add(stubbed["key"])
                if done[stubbed["key"]] != kept:
                    differing.append({"section": section, "name": name, "recorded": kept,
                                      "replay": done[stubbed["key"]]})
    return {"recorded": recorded.name, "runs": len(jobs), "compared": len(seen),
            "differing": differing}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("probes", "init5", "replay"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", help="init5 / replay: JSONL of finished runs")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    r = load()
    r.lane_kit.refuse_scored_dir(out)
    if args.command == "probes":
        res = cmd_probes()
    elif args.command == "init5":
        res = cmd_init5(Path(args.cache), args.workers)
    else:
        res = cmd_replay(out / "fig34.json", Path(args.cache), args.workers)
    res["git_sha"] = r.lane_kit.git_sha(r._ROOT)
    import jax

    res["jax"] = jax.__version__
    path = out / (args.command + ".json")
    path.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
