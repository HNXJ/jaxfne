"""Agent tool surface: six scientific operations over typed objects (agent-native step 5).

EXPERIMENTAL, not exported at the package root. An agent builds a standard
experiment from these six operations instead of the classified root symbols;
each composes existing canonical functions and adds no new mathematics::

    realize(TFNE text) -> Realization                  (parse -> resolve -> realize)
    simulate(Realization | Configuration | Model, duration_ms, dt_ms, seed) -> Run
    inspect(Run | Model) -> dict                       (counts, edges, recorded outputs)
    compare(Run) -> dict                               (realized vs executed, per class)
    observe(Run, quantity) -> Observation              (recorded readout or refusal)
    verify(Run, property) -> dict                      (named property -> PASS/FAIL + evidence)

Refusal rule: an operation that cannot establish its answer from the objects
raises (``ValueError``/``KeyError``) or reports ``NOT_APPLICABLE``; it never
substitutes a default, a proxy, or a synthesized readout.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import numbers
from typing import Any, Callable, Optional

import numpy as np

__all__ = [
    "Observation",
    "PROPERTIES",
    "Run",
    "compare",
    "inspect",
    "observe",
    "realize",
    "simulate",
    "verify",
]

# Epistemic level per observable quantity. Membrane state and spikes are the
# emitter's native (uncalibrated) dynamics; sources and every laminar field
# readout are relative proxies (no calibration transform exists).
_LEVELS: dict[str, str] = {
    "V_m": "NATIVE_UNCALIBRATED",
    "V_d": "NATIVE_UNCALIBRATED",
    "spikes": "NATIVE_UNCALIBRATED",
    "I_ax_solved": "NATIVE_UNCALIBRATED",
    "I_ax_raw": "NATIVE_UNCALIBRATED",
    "I_ax_active": "NATIVE_UNCALIBRATED",
    "I_reset": "NATIVE_UNCALIBRATED",
    "h_trace": "NATIVE_UNCALIBRATED",
    "w_trace": "NATIVE_UNCALIBRATED",
    "sources": "RELATIVE_PROXY",
    "q": "RELATIVE_PROXY",
    "lfp_proxy": "RELATIVE_PROXY",
    "csd_proxy": "RELATIVE_PROXY",
    "phi_e_proxy": "RELATIVE_PROXY",
    "source_proxy": "RELATIVE_PROXY",
    "line_source_lfp": "RELATIVE_PROXY",
}


_UNITS: dict[str, Optional[str]] = {
    "V_m": "mV",
    "V_d": "mV",
    "spikes": "boolean",
    "I_ax_solved": "pA",
    "I_ax_raw": "pA",
    "I_ax_active": "pA",
    "I_reset": "pA",
    "h_trace": None,
    "w_trace": None,
    "sources": "relative",
    "q": "dimensionless",
    "lfp_proxy": "relative",
    "csd_proxy": "relative",
    "phi_e_proxy": "relative",
    "source_proxy": "relative",
    "line_source_lfp": "relative",
}


@dataclass(frozen=True)
class Run:
    """One executed simulation with the objects it came from.

    ``realization`` is present only when the run started from TFNE; without it
    the configured side of ``compare`` is unavailable (reported, not guessed).
    """

    model: Any
    signals: Any
    duration_ms: float
    dt_ms: float
    seed: int
    realization: Any = None
    configuration: Any = None


@dataclass(frozen=True)
class Observation:
    """A recorded readout with its epistemic level, units, and calibration provenance (never synthesized)."""

    quantity: str
    values: np.ndarray
    level: str
    shape: tuple[int, ...] = field(default=())
    units: Optional[str] = None
    calibration: Any = None


def realize(spec: str, *, seed: Optional[int] = None) -> Any:
    """TFNE text -> ``Realization`` (``s``, ``h0``, ``I``) via parse -> resolve -> realize."""
    from .tfne import parse, resolve
    from .tfne import realize as _realize

    program = parse(spec)
    return _realize(resolve(program), program, seed=seed)


def _checked_time(duration_ms: Any, dt_ms: Any) -> None:
    """Refuse a time grid the kernel would silently round (n_steps = round(duration / dt))."""
    from ._runtime_config import is_finite_real_scalar, is_real_scalar

    for name, v in (("duration_ms", duration_ms), ("dt_ms", dt_ms)):
        if not is_real_scalar(v):
            raise TypeError(f"{name} must be a real number in ms, not {type(v).__name__}")
        if not is_finite_real_scalar(v) or float(v) <= 0.0:
            raise ValueError(f"{name} must be positive and finite; got {v!r}")
    ratio = float(duration_ms) / float(dt_ms)
    if not math.isfinite(ratio):
        raise ValueError(
            f"duration_ms={duration_ms!r} / dt_ms={dt_ms!r} must be finite; got {ratio!r}"
        )
    nearest = round(ratio)
    if abs(ratio - nearest) > 1e-9 * max(1.0, ratio):
        raise ValueError(
            f"duration_ms={duration_ms} is not a whole number of dt_ms={dt_ms} steps; "
            f"the kernel would run {nearest} steps ({nearest * float(dt_ms)} ms)"
        )


def simulate(
    obj: Any, *, duration_ms: float, dt_ms: float, seed: int, runtime: Any = None
) -> Run:
    """Construct when needed, then simulate; return the ``Run`` with its sources.

    ``obj`` is a ``Realization`` (compiled at ``dt_ms``), a ``Configuration``,
    a ``NeuronalTensor``, or a constructed ``Model``. Anything else is refused.
    ``seed`` has no default, and a duration that is not a whole number of steps
    is refused.
    """
    import jaxfne as J

    from .neuronal_tensor import NeuronalTensor
    from .tfne import Realization, to_configuration

    _checked_time(duration_ms, dt_ms)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral):
        raise TypeError(f"seed must be an integer, not {type(seed).__name__}")
    seed = int(seed)

    realization = configuration = None
    if isinstance(obj, Realization):
        realization = obj
        configuration = to_configuration(obj, duration_ms=duration_ms, dt_ms=dt_ms)
        model = J.construct(configuration)
    elif isinstance(obj, J.Configuration):
        configuration = obj
        model = J.construct(obj)
    elif isinstance(obj, NeuronalTensor):
        model = J.construct(obj) if runtime is None else J.construct(obj, runtime)
        configuration = getattr(model, "cfg", None)
    elif isinstance(obj, J.Model):
        model = obj
    else:
        raise TypeError(
            f"simulate takes a Realization, Configuration or Model (or NeuronalTensor), not {type(obj).__name__}"
        )
    signals = J.simulate(model, duration_ms=duration_ms, dt_ms=dt_ms, seed=seed)
    return Run(
        model=model,
        signals=signals,
        duration_ms=float(duration_ms),
        dt_ms=float(dt_ms),
        seed=int(seed),
        realization=realization,
        configuration=configuration,
    )


def _recorded(signals: Any) -> list[str]:
    out = [
        k for k in ("V_m", "V_d", "spikes", "I_ax_solved", "I_ax_raw", "I_ax_active", "I_reset", "q")
        if getattr(signals, k, None) is not None
    ]
    if getattr(signals, "sources", None) is not None:
        out.append("sources")
    hdp_diag = getattr(signals, "hdp_diagnostics", None)
    if isinstance(hdp_diag, dict):
        for k in ("h_trace", "w_trace"):
            if hdp_diag.get(k) is not None:
                out.append(k)
    fld = getattr(signals, "field", None)
    if fld is not None:
        out += [k for k in ("lfp_proxy", "csd_proxy", "phi_e_proxy", "source_proxy", "line_source_lfp")
                if getattr(fld, k, None) is not None]
    return out


def inspect(obj: Any) -> dict[str, Any]:
    """Counts and recorded outputs of a ``Run`` (or a bare ``Model``), read from the objects."""
    run = obj if isinstance(obj, Run) else None
    model = run.model if run is not None else obj
    edges = model.params.get("edge_list")
    n_neurons = len(model.neuron_table())
    out: dict[str, Any] = {
        "n_neurons": n_neurons,
        "n_edges": None if edges is None else int(edges.n_edges),
        "edge_storage": None if edges is None else {
            "weight": edges.weight_storage,
            "delay": edges.delay_storage,
            "tau": edges.tau_storage,
        },
        "emitter": type(model.params.get("emitter")).__name__,
        "tfne": run is not None and run.realization is not None,
    }
    if run is not None:
        sig = run.signals
        out.update(
            duration_ms=run.duration_ms,
            dt_ms=run.dt_ms,
            seed=run.seed,
            n_steps=int(np.asarray(sig.time_ms).shape[0]),
            recorded=_recorded(sig),
        )
    return out


def _counter_from_triples(pre: np.ndarray, post: np.ndarray, vals: np.ndarray) -> Counter:
    if pre.size == 0:
        return Counter()
    pairs = np.empty(pre.size, dtype=[("pre", np.int64), ("post", np.int64), ("val", vals.dtype)])
    pairs["pre"] = pre
    pairs["post"] = post
    pairs["val"] = vals
    uniq, counts = np.unique(pairs, return_counts=True)
    return Counter({(int(u["pre"]), int(u["post"]), u["val"].item()): int(c) for u, c in zip(uniq, counts)})


def _executed_edges(model: Any) -> tuple[Counter, Counter, Counter]:
    """Kernel-resolved (pre, post, weight), (pre, post, mechanism), (pre, post, delay_steps)."""
    from .emitters import _resolved_edge_weight, resolve_edge_delay_steps

    edges = model.params["edge_list"]
    pre = np.asarray(edges.pre, dtype=np.int64)
    post = np.asarray(edges.post, dtype=np.int64)
    w = np.round(np.asarray(_resolved_edge_weight(edges, edges.weight.dtype, model.params["emitter"]), dtype=np.float64), 6)
    steps = np.asarray(resolve_edge_delay_steps(edges), dtype=np.int64)
    weights = _counter_from_triples(pre, post, w)
    delays = _counter_from_triples(pre, post, steps)
    mechs = Counter(
        (int(e["pre"]), int(e["post"]), str(e["receptor_type"]).split("__")[0])
        for e in model.edge_table()
    )
    return weights, mechs, delays


def _realized_edges(r: Any, dt_ms: float) -> tuple[Counter, Counter, Counter]:
    from .connectivity import delay_steps_from_ms

    s = r.s
    pre = np.asarray(s["edge_pre"], dtype=np.int64)
    post = np.asarray(s["edge_post"], dtype=np.int64)
    w = np.round(np.asarray(s["edge_weight"], dtype=np.float64), 6)
    names = np.asarray([m["name"] for m in s["mechanism_table"]], dtype=object)
    mech_idx = np.asarray(s["edge_mechanism"], dtype=np.int64)
    d_ms = np.asarray(s["edge_delay_ms"], dtype=np.float64)
    weights = _counter_from_triples(pre, post, w)
    mechs = Counter((int(a), int(b), str(m)) for a, b, m in zip(pre, post, names[mech_idx]))
    unique_d, inv_d = np.unique(d_ms, return_inverse=True)
    steps_unique = np.asarray([delay_steps_from_ms(float(d), dt_ms) for d in unique_d], dtype=np.int64)
    delays = _counter_from_triples(pre, post, steps_unique[inv_d])
    return weights, mechs, delays


def _class_verdict(realized: Counter, executed: Counter) -> dict[str, Any]:
    missing = realized - executed
    extra = executed - realized
    return {
        "verdict": "EQUAL" if not missing and not extra else "DIFFERENT",
        "n_realized": sum(realized.values()),
        "n_executed": sum(executed.values()),
        "missing_in_executed": [list(k) for k in list(missing)[:5]],
        "extra_in_executed": [list(k) for k in list(extra)[:5]],
    }


def compare(run: Run) -> dict[str, Any]:
    """Realized (TFNE) vs executed (kernel) per semantic class, plus the time grid.

    Edge classes compare multisets of (pre, post, value): weight through the
    kernel's own resolver, mechanism through ``edge_table()``, delay as
    ``round(delay_ms / dt_ms)`` against the kernel's delay steps. Without a
    realization the edge classes are ``NOT_APPLICABLE``.
    """
    sig = run.signals
    t = np.asarray(sig.time_ms)
    n_expected = int(round(run.duration_ms / run.dt_ms))
    dt_exec = float(t[1] - t[0]) if t.shape[0] > 1 else None
    time_ok = t.shape[0] == n_expected and dt_exec is not None and np.isclose(dt_exec, run.dt_ms)
    out: dict[str, Any] = {
        "time": {
            "verdict": "EQUAL" if time_ok else "DIFFERENT",
            "configured": {"duration_ms": run.duration_ms, "dt_ms": run.dt_ms, "n_steps": n_expected},
            "executed": {"dt_ms": dt_exec, "n_steps": int(t.shape[0])},
        }
    }
    if run.realization is None:
        for k in ("weight", "mechanism", "delay"):
            out[k] = {"verdict": "NOT_APPLICABLE", "reason": "run did not start from TFNE"}
        return out
    rw, rm, rd = _realized_edges(run.realization, run.dt_ms)
    ew, em, ed = _executed_edges(run.model)
    out["weight"] = _class_verdict(rw, ew)
    out["mechanism"] = _class_verdict(rm, em)
    out["delay"] = _class_verdict(rd, ed)
    return out


def observe(run: Run, quantity: str) -> Observation:
    """Return a recorded readout (aliases as ``Signals.get``); refuse what was not recorded."""
    from ._signals import _SIGNALS_GET_KEY_ALIASES
    from .fields.probes import EPISTEMIC_RELATIVE_PROXY

    direct = {"h_trace": "h_trace", "w_trace": "w_trace", "line_source_lfp": "line_source_lfp"}
    key = direct.get(quantity) or _SIGNALS_GET_KEY_ALIASES.get(quantity)
    if key is None or key not in _LEVELS:
        raise KeyError(f"unknown observable {quantity!r}; want one of {sorted(_LEVELS)}")
    if key not in _recorded(run.signals):
        raise ValueError(f"{key} was not recorded in this run (recorded: {_recorded(run.signals)})")
    if key in ("h_trace", "w_trace"):
        values = np.asarray(run.signals.hdp_diagnostics[key])
    elif key == "line_source_lfp":
        values = np.asarray(run.signals.field.line_source_lfp)
    else:
        values = np.asarray(run.signals.get(key))

    level = _LEVELS[key]
    units = _UNITS.get(key)
    calibration: Any = None
    if key in ("lfp_proxy", "csd_proxy", "phi_e_proxy", "source_proxy", "line_source_lfp"):
        fld = getattr(run.signals, "field", None)
        fld_level = str(getattr(fld, "epistemic_level", EPISTEMIC_RELATIVE_PROXY))
        fld_cal = getattr(fld, "calibration", None)
        if fld_cal is not None:
            tx = getattr(fld_cal, "transform", None)
            q_units = dict(getattr(tx, "quantity_units", None) or ())
            tx_units = getattr(tx, "units", None)
            if key in q_units:
                level = fld_level
                units = q_units[key]
                calibration = fld_cal
            elif key in ("lfp_proxy", "phi_e_proxy", "line_source_lfp") and isinstance(tx_units, str) and tx_units.strip():
                level = fld_level
                units = tx_units
                calibration = fld_cal
            elif key == "csd_proxy" and isinstance(tx_units, str) and "/" in tx_units:
                level = fld_level
                units = tx_units
                calibration = fld_cal
            else:
                level = EPISTEMIC_RELATIVE_PROXY
                units = "relative"
                calibration = None
    else:
        meta = getattr(run.signals, "metadata", None)
        if isinstance(meta, Mapping):
            meta_unit = meta.get(f"{key}_unit")
            if isinstance(meta_unit, str) and meta_unit.strip():
                units = meta_unit
    return Observation(
        quantity=key,
        values=values,
        level=level,
        shape=tuple(values.shape),
        units=units,
        calibration=calibration,
    )


def _prop_finite(run: Run) -> tuple[bool, dict[str, Any]]:
    bad = {k: int(np.sum(~np.isfinite(np.asarray(observe(run, k).values))))
           for k in _recorded(run.signals)}
    return not any(bad.values()), {"non_finite_counts": bad}


def _prop_class(name: str) -> Callable[[Run], tuple[bool, dict[str, Any]]]:
    def check(run: Run) -> tuple[bool, dict[str, Any]]:
        c = compare(run)[name]
        if c["verdict"] == "NOT_APPLICABLE":
            raise ValueError(f"{name}_identity needs a TFNE run: {c['reason']}")
        return c["verdict"] == "EQUAL", c

    return check


PROPERTIES: dict[str, Callable[[Run], tuple[bool, dict[str, Any]]]] = {
    "finite": _prop_finite,
    "time_identity": _prop_class("time"),
    "weight_identity": _prop_class("weight"),
    "mechanism_identity": _prop_class("mechanism"),
    "delay_identity": _prop_class("delay"),
}


def verify(run: Run, prop: str) -> dict[str, Any]:
    """Check one named property; unknown properties are refused, never approximated."""
    if prop not in PROPERTIES:
        raise KeyError(f"unknown property {prop!r}; want one of {sorted(PROPERTIES)}")
    ok, evidence = PROPERTIES[prop](run)
    return {"property": prop, "verdict": "PASS" if ok else "FAIL", "evidence": evidence}


# Convenience re-exports so agent callers find discovery alongside agent ops.
from .public_surface import (  # noqa: E402,F401
    capability_catalog,
    discover_capabilities,
    list_bundled_skills,
    read_bundled_skill,
)
