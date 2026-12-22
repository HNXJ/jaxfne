"""Grow one circuit through JDNA, from a single cell to a three-area hierarchy.

Each rung is a larger genome than the one before it:

1. ``cell``       one E cell with a constant drive
2. ``pair``       + one PV cell, coupled both ways
3. ``local``      100 cells of E/PV/SOM with sparse recurrent rules, Poisson input
4. ``column``     + L2/3 and L5, L4 -> L2/3 -> L5
5. ``hierarchy``  + a relay area and three copies of the column at declared distances

The genome alone carries the structure, emitter, kinetics and synapses; only the
Poisson input is a simulation argument. The single cell is compared with a direct
kernel call; every later rung is run beside a control with the same edges and one
pathway's gain muted. The script exits non-zero if a check fails. Synaptic strengths were chosen so that activity propagates: the ladder shows
that declarations reach the circuit and matter there, not that the rates match any
recording.
"""

from __future__ import annotations

import copy
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jaxfne as J
import numpy as np
from jaxfne.jdna import develop, pseudogenome_from_dict

# Every rung is a new network size, so one compile per rung is expected.
warnings.filterwarnings("ignore", message="Re-compilation guard alert")

DT_MS = 0.1
BURN_MS = 100.0
E_DRIVE_PA = 400.0
MUTE = 1e-6
MAX_E_HZ = 30.0  # above this an E population counts as runaway


def rule(source: tuple[str, str], target: tuple[str, str], probability: float, nS: float) -> dict:
    """One within-area rule; the mechanism follows the source type."""
    return {"source_layer": source[0], "source_neuron_type": source[1],
            "target_layer": target[0], "target_neuron_type": target[1],
            "mechanism": "AMPA" if source[1] == "E" else "GABA_A",
            "probability": probability, "delay_ms": 1.0, "w_mech": nS}


def layer(name: str, n: int, band: tuple[float, float], fractions: dict, **extra) -> dict:
    return {"name": name, "n_neurons": n, "depth_band": list(band),
            "cell_type_fractions": fractions, **extra}


def genome(name: str, areas: list[dict], **extra) -> dict:
    return {"name": name, "emitter": "adex", "areas": areas,
            "mechanism_tau_ms": {"AMPA": 5.0, "GABA_A": 5.0},
            "mechanism_reversal_mV": {"AMPA": 0.0, "GABA_A": -80.0}, **extra}


def local_rules(name: str) -> list[dict]:
    e, pv, som = (name, "E"), (name, "PV"), (name, "SOM")
    return [rule(e, e, 0.1, 1.0), rule(e, pv, 0.4, 4.0), rule(e, som, 0.3, 2.0),
            rule(pv, e, 0.5, 10.0), rule(pv, pv, 0.4, 5.0),
            rule(som, e, 0.4, 5.0), rule(som, pv, 0.3, 2.0)]


MIX = {"E": 0.8, "PV": 0.12, "SOM": 0.08}


def cell() -> dict:
    return genome("cell", [{"name": "V1", "layers": [
        layer("L4", 1, (0.4, 0.6), {"E": 1.0}, drive={"E": E_DRIVE_PA})]}])


def pair() -> dict:
    e, pv = ("L4", "E"), ("L4", "PV")
    return genome("pair", [{"name": "V1", "layers": [
        layer("L4", 2, (0.4, 0.6), {"E": 0.5, "PV": 0.5}, drive={"E": E_DRIVE_PA, "PV": 200.0})],
        "inter_connections": [rule(e, pv, 1.0, 20.0), rule(pv, e, 1.0, 20.0)]}])


def local() -> dict:
    return genome("local", [{"name": "V1", "layers": [layer("L4", 100, (0.4, 0.6), MIX)],
                             "inter_connections": local_rules("L4")}])


def column_area(name: str) -> dict:
    l4, l23, l5 = "L4", "L2/3", "L5"
    feedforward = [rule((a, "E"), (b, t), 0.3, nS)
                   for a, b in ((l4, l23), (l23, l5)) for t, nS in (("E", 4.0), ("PV", 2.0))]
    return {"name": name,
            "layers": [layer(l23, 100, (0.1, 0.4), MIX), layer(l4, 100, (0.4, 0.6), MIX),
                       layer(l5, 100, (0.6, 0.8), MIX)],
            "inter_connections": [r for n in (l23, l4, l5) for r in local_rules(n)] + feedforward}


def column() -> dict:
    return genome("column", [column_area("V1")])


def hierarchy() -> dict:
    relay = {"name": "TH", "layers": [layer("relay", 100, (0.0, 1.0), {"E": 1.0})]}
    return genome(
        "hierarchy", [relay, *(column_area(a) for a in ("V1", "V2", "V3"))],
        area_connections=[
            {"source_area": "TH", "source_layer": "relay", "source_neuron_type": "E",
             "target_area": "V1", "target_layer": "L4", "target_neuron_type": t,
             "mechanism": "AMPA", "probability": 0.3, "delay_ms": 3.0, "w_mech": nS}
            for t, nS in (("E", 4.0), ("PV", 2.0))],
        area_connection_rules=[{
            "kind": "exponential_distance", "positions": {"V1": 0.0, "V2": 0.5, "V3": 1.0},
            "p_max": 1.0, "decay": 0.5, "traversal_ms": 20.0, "p_min": 0.2,
            "source": {"layer": "L2/3", "neuron_type": "E"},
            "targets": [{"layer": "L4", "neuron_type": "E"}, {"layer": "L4", "neuron_type": "PV"}],
            "mechanism": "AMPA", "w_mech": 4.0}])


def scaled(raw: dict) -> dict:
    """Turn the per-synapse nS above into ``w_mech``.

    A constructed edge weighs ``w_mech / sqrt(N)`` with N the whole network, so an
    unscaled genome would weaken every existing synapse each time it grew.
    """
    out = copy.deepcopy(raw)
    root_n = math.sqrt(sum(la["n_neurons"] for a in out["areas"] for la in a["layers"]))
    entries = [r for a in out["areas"] for r in a.get("inter_connections", [])]
    for entry in [*entries, *out.get("area_connections", []), *out.get("area_connection_rules", [])]:
        entry["w_mech"] *= root_n
    return out


def expected_edges(tensor) -> tuple[float, float]:
    """Mean and standard deviation of the edge count the tensor declares."""
    n = {(a.name, la.name, nt.name): round(la.n_neurons * nt.fraction)
         for a in tensor.areas for la in a.layers for nt in la.neuron_types}
    ends = [((a.name, c.source_layer, c.source_neuron_type),
             (a.name, c.target_layer, c.target_neuron_type), c.probability)
            for a in tensor.areas for c in a.inter_connections]
    ends += [((c.source_area, c.source_layer, c.source_neuron_type),
              (c.target_area, c.target_layer, c.target_neuron_type), c.probability)
             for c in tensor.area_connections]
    pairs = [(n[s] * (n[t] - (s == t)), p) for s, t, p in ends]
    return sum(m * p for m, p in pairs), math.sqrt(sum(m * p * (1 - p) for m, p in pairs))


def run(raw: dict, *, input_layer: str | None = None, duration_ms: float = 1200.0,
        seed: int = 1, dt_ms: float = DT_MS) -> dict:
    """Develop, construct and simulate one genome; rates in Hz per (area, layer, type)."""
    tensor = develop(pseudogenome_from_dict(scaled(raw)), seed=0)
    model = J.construct(tensor, J.RuntimeConfiguration(
        seed=seed, duration_ms=duration_ms, dt_ms=dt_ms, emitter="adex"))
    static = model.static["adex"]
    drive = None
    if input_layer is not None:
        ampa = next(r for r in static["receptor_names"] if r.startswith("AMPA"))
        drive = {"target_cell_types": ["E"], "target_layers": [input_layer], "n_sources": 100,
                 "rate_hz": 20.0, "weight_nS": 0.8, "mechanism": ampa, "delay_ms": 1.0, "seed": seed}
    # The Poisson input carries its own seed; the adex run takes none.
    spikes = np.asarray(J.simulate(model, seed=0, poisson_drive=drive).spikes)
    keys = [(r["area"], r["layer"], r["cell_type"]) for r in model.neuron_table()]
    kept = spikes[round(BURN_MS / dt_ms):]
    hz = kept.sum(axis=0) / (kept.shape[0] * dt_ms / 1000.0)
    rates = {k: float(np.mean([h for h, kk in zip(hz, keys) if kk == k])) for k in dict.fromkeys(keys)}
    first = {}
    for k in rates:
        steps = np.nonzero(spikes[:, [kk == k for kk in keys]].any(axis=1))[0]
        first[k] = float(steps[0] * dt_ms) if steps.size else math.inf
    mean, sd = expected_edges(tensor)
    return {"n": len(keys), "edges": len(static["pre"]), "expected": mean, "sd": sd,
            "rates": rates, "first_ms": first, "spikes": spikes, "model": model}


def muted(raw: dict, *, within=None, between: bool = False) -> dict:
    """The same genome with one pathway's gain at ``MUTE``: every edge is kept."""
    out = copy.deepcopy(raw)
    hit = [r for a in out["areas"] for r in a.get("inter_connections", []) if within and within(r)]
    for entry in hit + (out["area_connection_rules"] if between else []):
        entry["w_mech"] *= MUTE
    return out


def is_inhibitory(r: dict) -> bool:
    return r["mechanism"] == "GABA_A"


def l4_to_l23(r: dict) -> bool:
    return (r["source_layer"], r["target_layer"]) == ("L4", "L2/3")


def main() -> int:
    failures: list[str] = []

    def check(rung: str, claim: str, ok: bool) -> None:
        print(f"    [{'ok' if ok else 'FAIL'}] {claim}")
        if not ok:
            failures.append(f"{rung}: {claim}")

    def show(name: str, result: dict) -> None:
        print(f"{name}: N={result['n']}, edges={result['edges']} (declared {result['expected']:.0f} "
              f"+- {result['sd']:.0f})")
        for area in dict.fromkeys(k[0] for k in result["rates"]):
            print("    " + area + "  " + "  ".join(
                f"{la}.{ct} {hz:.1f}" for (a, la, ct), hz in result["rates"].items() if a == area)
                + "  Hz")
        check(name, "the edge count matches the declared probabilities",
              abs(result["edges"] - result["expected"]) <= max(5 * result["sd"], 0.5))
        top_hz = max(hz for k, hz in result["rates"].items() if k[2] == "E")
        check(name, f"no E population runs away: {top_hz:.1f} Hz at most", top_hz < MAX_E_HZ)

    v1e = ("V1", "L4", "E")

    one = run(cell())
    show("cell", one)
    direct = J.emitters_adex.simulate_adex(
        J.emitters_adex.make_adex_params(["E"]), n_steps=one["spikes"].shape[0], dt_ms=DT_MS,
        decay="exp", I_ext_pA=np.array([E_DRIVE_PA]))
    check("cell", "its spike train equals a direct kernel call",
          np.array_equal(one["spikes"], np.asarray(direct["spikes"])) and one["rates"][v1e] > 0)

    def beside(name: str, raw: dict, control: dict, input_layer: str | None) -> tuple:
        full, ctrl = run(raw, input_layer=input_layer), run(control, input_layer=input_layer)
        show(name, full)
        check(name, "the control has the same edges", all(
            np.array_equal(*(r["model"].static["adex"][k] for r in (full, ctrl)))
            for k in ("pre", "post")))
        return full["rates"], ctrl["rates"], full

    hz, ctrl, _ = beside("pair", pair(), muted(pair(), within=is_inhibitory), None)
    check("pair", f"PV slows E: {hz[v1e]:.1f} Hz against {ctrl[v1e]:.1f} Hz with PV->E muted",
          0 < hz[v1e] < ctrl[v1e])

    hz, ctrl, _ = beside("local", local(), muted(local(), within=is_inhibitory), "L4")
    check("local", f"inhibition holds E down: {hz[v1e]:.1f} Hz against {ctrl[v1e]:.1f} Hz muted",
          0 < 1.2 * hz[v1e] < ctrl[v1e])

    hz, ctrl, _ = beside("column", column(), muted(column(), within=l4_to_l23), "L4")
    check("column", "L4 input reaches L2/3 and L5, and only through L4->L2/3",
          min(hz["V1", la, "E"] for la in ("L2/3", "L5")) > 0
          and max(ctrl["V1", la, "E"] for la in ("L2/3", "L5")) == 0)

    hz, ctrl, top = beside("hierarchy", hierarchy(), muted(hierarchy(), between=True), "relay")
    check("hierarchy", "V2 and V3 fire, and only through the distance rule",
          min(hz[a, "L4", "E"] for a in ("V2", "V3")) > 0
          and max(ctrl[a, "L4", "E"] for a in ("V2", "V3")) == 0)
    onset = [top["first_ms"][a, "L4", "E"] for a in ("V1", "V2", "V3")]
    # Neighbours sit half the hierarchy apart: half of the declared 20 ms traversal.
    check("hierarchy", "first L4 spikes at " + ", ".join(f"{t:.1f}" for t in onset)
          + " ms: each step takes at least the declared 10 ms",
          math.isfinite(onset[-1]) and min(np.diff(onset)) >= 10.0)

    print(f"{len(failures)} failed" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
