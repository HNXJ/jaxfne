"""P2/P3 network runs: the paper network at a chosen size, keeping the in-degree.

Same cells, synapses, rule and kernel as ``vogels2011_api`` (adex route, I-to-E
plastic under ``istdp_vogels2011``). Differences, all declared per run: the
in-degrees (``--ke`` E inputs per cell, ``--ki`` I inputs per cell, from
``probability = k / n_source``; the paper's 8000/2000 cells at 0.02 give 160 and 40),
the I-to-E in-degree ``--kie`` (defaults to ``--ki``), the initial I-to-E weight
``--w0`` (paper 1e-10; a larger value only shortens the transient), ``--eta`` and
``--dt``. Unscored pilot; seeds >= 20.

Usage: net_run.py --out DIR --n N --T 100 --window 20 --seed 20 [...]
Writes ``DIR/run.npz`` (last ``--window`` s of the raster, edges, w) and ``DIR/run.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import jax  # noqa: E402
import numpy as np  # noqa: E402

import jaxfne as J  # noqa: E402
from jaxfne import neuronal_tensor as nt  # noqa: E402
from jaxfne._construct_adex import adex_kernel_args  # noqa: E402
from jaxfne.emitters_adex import simulate_adex_hdp_registered  # noqa: E402
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME, istdp_plasticity_mask  # noqa: E402

assert "site-packages" not in sys.modules["jaxfne"].__file__, ("P-025: jaxfne resolved outside the repo", sys.modules["jaxfne"].__file__)

LIF = dict(EL_mV=-60.0, VT_mV=-50.0, Vreset_mV=-60.0, Delta_mV=0.0, a_nS=0.0, b_pA=0.0)


def build_spec(n, ke, ki, kie, w0, delay_ms):
    ne = int(round(0.8 * n))
    ni = n - ne

    def conn(src, tgt, p, w):
        return nt.AreaConnection(
            source_area="net", source_layer="L0", source_neuron_type=src,
            target_area="net", target_layer="L0", target_neuron_type=tgt,
            mechanism=("ampa" if src == "E" else "gaba"),
            static=nt.StaticParams(
                dT_ms=(5.0 if src == "E" else 10.0),
                reversal_potentials_mV={("ampa" if src == "E" else "gaba"): (0.0 if src == "E" else -80.0)}),
            plastic=nt.PlasticParams(w_mech=float(w) * math.sqrt(n)),
            delay_ms=delay_ms, probability=float(p))

    return nt.NeuronalTensor(
        name="vogels2011",
        areas=[nt.Area(name="net", layers=[nt.Layer(
            name="L0", n_neurons=n,
            neuron_types=[
                nt.NeuronType.make("E", fraction=0.8, emitter="adex", emitter_params=dict(LIF), drive=200.0),
                nt.NeuronType.make("PV", fraction=0.2, emitter="adex", emitter_params=dict(LIF), drive=200.0)])])],
        area_connections=[
            conn("E", "E", ke / ne, 0.3), conn("E", "PV", ke / ne, 0.3),
            conn("PV", "E", kie / ni, w0), conn("PV", "PV", ki / ni, 3.0)])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--ke", type=float, default=160.0)
    p.add_argument("--ki", type=float, default=40.0)
    p.add_argument("--kie", type=float, default=None)
    p.add_argument("--w0", type=float, default=1e-10)
    p.add_argument("--eta", type=float, default=1e-2)
    p.add_argument("--rho0", type=float, default=3.0)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--T", type=float, default=100.0)
    p.add_argument("--window", type=float, default=20.0)
    p.add_argument("--segment", type=float, default=5.0)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args(argv)
    if a.seed < 20:
        raise SystemExit("pilot seeds are >= 20")
    kie = a.ki if a.kie is None else a.kie
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = J.construct(
        build_spec(a.n, a.ke, a.ki, kie, a.w0, a.dt),
        nt.RuntimeConfiguration(seed=a.seed, duration_ms=a.T * 1000.0, dt_ms=a.dt, emitter="adex"))
    kw = adex_kernel_args(model, a.dt)
    lab = np.array([r["cell_type"] for r in model.neuron_table()])
    pre = np.asarray(kw["edge_pre"])
    post = np.asarray(kw["edge_post"])
    mask = np.asarray(istdp_plasticity_mask(lab[pre] == "PV", lab[post] == "E"))
    is_e = lab == "E"
    spp = int(round(1000.0 / a.dt))
    n_steps = int(round(a.T * spp))
    seg_steps = int(round(a.segment * spp))
    keep_steps = int(round(a.window * spp))
    state = None
    keep, kept = deque(), 0
    e_rate, i_rate, w_mean, w_zero = [], [], [], []
    for start in range(0, n_steps, seg_steps):
        ln = min(seg_steps, n_steps - start)
        r = simulate_adex_hdp_registered(
            **kw, n_steps=ln, dt_ms=a.dt, state=state, return_state=True,
            hdp_rule=ISTDP_RULE_NAME,
            hdp_rule_params={"eta": a.eta, "rho0_hz": a.rho0, "tau_stdp_ms": 20.0},
            plasticity_mask=mask, seed=a.seed, record_w_trace=False)
        sp = np.asarray(r["spikes"], dtype=bool)
        state = r["state"]
        for k in range(0, ln // spp):
            blk = sp[k * spp:(k + 1) * spp]
            e_rate.append(float(blk[:, is_e].sum()) / is_e.sum())
            i_rate.append(float(blk[:, ~is_e].sum()) / (~is_e).sum())
        w = np.asarray(r["w_final_nS"], dtype=float)
        w_mean.append(float(w[mask].mean()))
        w_zero.append(float((w[mask] <= 1e-9).mean()))
        keep.append(sp)
        kept += ln
        while kept - keep[0].shape[0] >= keep_steps:
            kept -= keep.popleft().shape[0]
        print("t=%.0fs E %.3f Hz  I %.2f Hz  w_ie %.3f nS  wall %.0fs" % (
            (start + ln) / spp, e_rate[-1] if e_rate else float("nan"), i_rate[-1] if i_rate else float("nan"),
            w_mean[-1], time.perf_counter() - t0), flush=True)
    tail = np.concatenate(list(keep), axis=0)[-keep_steps:]
    np.savez_compressed(out / "run.npz", spikes=tail, is_e=is_e, pre=pre, post=post, mask=mask,
                        w_final=w, w0=np.abs(np.asarray(kw["edge_weight_nS"], float)))
    meta = vars(a) | {"kie": kie, "n_steps": n_steps, "dt_ms": a.dt, "e_rate_per_s_hz": e_rate,
                      "i_rate_per_s_hz": i_rate, "w_ie_mean_per_seg": w_mean, "w_ie_frac_zero_per_seg": w_zero,
                      "n_plastic": int(mask.sum()), "wall_s": time.perf_counter() - t0,
                      "backend": jax.default_backend(),
                      "git_sha": subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                                capture_output=True, text=True).stdout.strip()}
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    print("done", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
