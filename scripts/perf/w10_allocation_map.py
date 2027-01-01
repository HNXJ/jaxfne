#!/usr/bin/env python3
"""W10: tensor-allocation and usage map for a JaxFNE configuration.

For every significant array A_k reachable from a constructed model, report

    A_k = (name, shape, dtype, bytes, |unique|, lifetime, owner, U_k, R_k)

where

    R_k = materialized elements / independent values      (redundancy ratio)
    U_k = 1[array is actually consumed by canonical execution]

U_k is measured, not inferred from call sites: the array is perturbed (floats to
NaN, integer arrays rolled by one) and ``simulate`` is re-run. If the output is
unchanged, canonical execution does not consume the array. A static reader count
cannot establish this -- a value can be read on a branch that never executes, and
33 textual references to ``emitter.W`` say nothing about whether the edge_list
backend touches it.

Memory is reported in four separate figures, because a representation change can
remove persistent bytes while creating an equally large temporary inside a JIT
step:

    M_persistent  arrays reachable from the constructed model
    M_recording   arrays returned by simulate
    M_peak        maximum resident set size observed during construct + simulate
    M_temporary   M_peak - (M_persistent + M_recording), derived

Usage:
    python scripts/perf/w10_allocation_map.py --n 1000 --p-connect 0.0 --max-in-degree 100
    python scripts/perf/w10_allocation_map.py --n 1000 --json out.json --no-usage
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import contextlib
import json
import os
import tempfile
import threading
import time
from dataclasses import fields, is_dataclass, replace
from typing import Any

import numpy as np

MIN_BYTES_DEFAULT = 4096
_NAN_SENTINEL = -9.87654321e30


# -- array discovery ---------------------------------------------------------
def _is_array(obj: Any) -> bool:
    return hasattr(obj, "shape") and hasattr(obj, "dtype") and not isinstance(obj, type)


def walk_arrays(obj: Any, path: str = "model", depth: int = 0, seen: set[int] | None = None):
    """Yield (path, array) for every array reachable from obj."""
    if seen is None:
        seen = set()
    if id(obj) in seen or depth > 12:
        return
    seen.add(id(obj))
    if _is_array(obj):
        yield path, obj
        return
    if is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            yield from walk_arrays(getattr(obj, f.name, None), f"{path}.{f.name}", depth + 1, seen)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_arrays(v, f"{path}[{k!r}]", depth + 1, seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:64]):
            yield from walk_arrays(v, f"{path}[{i}]", depth + 1, seen)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            yield from walk_arrays(v, f"{path}.{k}", depth + 1, seen)


def describe(path: str, array: Any) -> dict[str, Any]:
    a = np.asarray(array)
    n_unique = int(np.unique(a).size) if a.size else 0
    return {
        "name": path,
        "owner": path.split(".")[0] if "." in path else path,
        "shape": tuple(int(d) for d in a.shape),
        "dtype": str(a.dtype),
        "bytes": int(a.nbytes),
        "n_unique": n_unique,
        "R_k": (float(a.size) / n_unique) if n_unique else None,
    }


# -- U_k: perturb and observe ------------------------------------------------
def perturb(array: Any) -> Any:
    """Return a same-shape, same-dtype array that must change any consumer's output."""
    import jax.numpy as jnp

    a = np.asarray(array)
    if a.size == 0:
        return None
    if np.issubdtype(a.dtype, np.floating):
        return jnp.full(a.shape, jnp.nan, dtype=array.dtype)
    if np.issubdtype(a.dtype, np.bool_):
        return jnp.logical_not(jnp.asarray(array, dtype=jnp.bool_))
    distinct = np.unique(a)
    if distinct.size < 2:
        # Rolling a constant array is a no-op. Offset it instead -- these constant
        # integer arrays (delay_steps, receptor_index) are precisely the
        # class-shared candidates, so leaving their U_k undecided would hide the
        # answer the map exists to produce.
        return jnp.asarray(a + 1, dtype=array.dtype)
    if distinct.size <= 16:
        # Low-cardinality label arrays are usually laid out in blocks, so rolling by
        # one changes only a couple of elements and a real consumer can easily show
        # no output difference. Cyclically remap the distinct values instead, which
        # changes (almost) every element while staying inside the valid label set.
        remapped = np.roll(distinct, 1)
        lookup = dict(zip(distinct.tolist(), remapped.tolist()))
        return jnp.asarray(
            np.vectorize(lookup.__getitem__, otypes=[a.dtype])(a), dtype=array.dtype
        )
    return jnp.asarray(np.roll(a, 1, axis=0), dtype=array.dtype)


def set_param_array(model, path: str, value):
    """Replace model.params[key] or model.params[key].field; None if unsupported."""
    prefix = "model.params["
    if not path.startswith(prefix):
        return None
    key, _, tail = path[len(prefix):].partition("]")
    key = key.strip("'\"")
    container = model.params.get(key)
    if container is None:
        return None
    if not tail:
        return replace(model, params={**model.params, key: value})
    field_name = tail.lstrip(".")
    if "." in field_name or not is_dataclass(container):
        return None
    return replace(model, params={**model.params, key: replace(container, **{field_name: value})})


INSPECT_ROW_CAP = 2000

# Consumer classes this tool actually probes. Anything not listed stays an explicit
# unknown rather than being silently folded into U_total -- an array can be
# irrelevant to simulate() and still required by a supported operation.
PROBED_CONSUMERS = ("dynamics", "inspect", "checkpoint", "restore", "optimize", "manifest")

# Consumer classes that cannot be probed by perturbing a model array, because their
# public entry points do not accept a Model at all. Recorded with the reason rather
# than left as a bare unknown.
NOT_APPLICABLE_CONSUMERS = {
    "streaming": ("jaxfne.run_stdp_stream(v_init, u_init, s_init, stdp_state, ...) takes "
                  "raw arrays and an STDPState carrying its own dense W; it never reads "
                  "model.params, so no model array can be consumed by it."),
    "protocol_d": ("jaxfne.protocol_d_biological_rbs.d2b_execution."
                   "run_d2b_activity_h_k_coupling(spec, package_head) builds its own "
                   "model from a spec and takes no Model argument."),
    "continuation_lowlevel": ("jaxfne.run_continuation(step_fn, state, drive_schedule) "
                              "operates on a ContinuationState, not a Model. The "
                              "model-level state-continuation path is checkpoint/restore, "
                              "which is probed as 'restore'."),
}
# hdp is configuration-driven and therefore surfaces through the dynamics probe on an
# HDP-enabled configuration; run the tool with such a config to measure it.
UNPROBED_CONSUMERS = tuple(NOT_APPLICABLE_CONSUMERS)


def _digest(value) -> str:
    """Stable hash of a probe result, tolerant of arrays and nested containers."""
    import hashlib

    h = hashlib.sha256()

    def feed(v):
        if isinstance(v, np.ndarray):
            a = np.nan_to_num(v.astype(np.float64, copy=False), nan=_NAN_SENTINEL)                 if np.issubdtype(v.dtype, np.floating) else v
            h.update(np.ascontiguousarray(a).tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=repr):
                h.update(repr(k).encode())
                feed(v[k])
        elif isinstance(v, (list, tuple)):
            for item in v:
                feed(item)
        else:
            h.update(repr(v).encode())

    feed(value)
    return h.hexdigest()


def build_probes(duration_ms, dt_ms):
    """Return {consumer: callable(model) -> digestable result} for the probed classes."""
    import jaxfne as jtfne

    def dynamics(model):
        sig = jtfne.simulate(model, duration_ms=duration_ms, dt_ms=dt_ms, seed=0)
        return np.asarray(sig.V_m)

    def inspect(model):
        rows = model.edge_table()
        return [len(rows), rows[:INSPECT_ROW_CAP], model.summary(),
                model.connectivity_summary(), model.neuron_table()[:INSPECT_ROW_CAP]]

    def checkpoint(model):
        # Persistence is its own consumer class: an array can be irrelevant to
        # simulate() and still have to survive a save/restore round trip.
        import pathlib
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "w10_checkpoint"
            model.checkpoint(str(path))
            written = sorted(pathlib.Path(tmp).rglob("*"))
            return [f.name for f in written if f.is_file()] + [
                f.read_bytes() for f in written if f.is_file()
            ]

    def restore(model):
        # The model-level state-continuation path: an array can be irrelevant to
        # simulate() and to checkpoint() byte content and still change what a
        # restored model does.
        import pathlib
        import tempfile

        from jaxfne._model import Model

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "w10_restore"
            model.checkpoint(str(path))
            restored = Model.restore(str(path), model.cfg)
            return np.asarray(
                jtfne.simulate(restored, duration_ms=duration_ms, dt_ms=dt_ms, seed=0).V_m
            )

    def optimize(model):
        # Minimal-work optimiser pass: enough to exercise which arrays the tuner
        # reads, without paying for a real optimisation.
        result = jtfne.suite2_tune_noise_agsdr_adam(
            model, adam_steps=1, amplitudes=(0.0, 1.0), seed=7
        )
        return result.summary

    def manifest(model):
        return model.manifest()

    return {"dynamics": dynamics, "inspect": inspect, "checkpoint": checkpoint,
            "restore": restore, "optimize": optimize, "manifest": manifest}


def measure_usage(model, records, probes, baselines) -> None:
    """Set per-consumer U_k on each record by perturbing the array and re-probing."""
    for rec in records:
        target = rec.pop("_array")
        rec["U_k_by_consumer"] = {}
        rec["U_k_not_applicable"] = list(NOT_APPLICABLE_CONSUMERS)
        bad = perturb(target)
        if bad is None:
            rec["U_k"] = None
            rec["U_k_method"] = "undecidable_constant_or_empty"
            continue
        mutated = set_param_array(model, rec["name"], bad)
        if mutated is None:
            rec["U_k"] = None
            rec["U_k_method"] = "unreachable_for_substitution"
            continue
        for consumer, probe in probes.items():
            if consumer not in baselines:
                continue
            try:
                observed = _digest(probe(mutated))
            except Exception as exc:
                # A raise proves the value is *read*, but not that the consumer uses
                # it: a validation guard rejecting an out-of-range perturbation reads
                # the array without the solver ever consuming it. Keep that distinct.
                rec["U_k_by_consumer"][consumer] = f"read_but_unclassified:{type(exc).__name__}"
                rec.setdefault("U_k_detail", {})[consumer] = str(exc)[:200]
                continue
            rec["U_k_by_consumer"][consumer] = int(observed != baselines[consumer])
        values = list(rec["U_k_by_consumer"].values())
        if any(v == 1 for v in values):
            rec["U_k"] = 1
        elif all(v == 0 for v in values) and values:
            rec["U_k"] = 0
        else:
            rec["U_k"] = None
        rec["U_k_dynamics"] = rec["U_k_by_consumer"].get("dynamics")
        rec["U_k_method"] = "perturb_and_observe_multi_consumer"


# -- memory ------------------------------------------------------------------
class RSSSampler:
    """Sample resident set size on a background thread to capture M_peak."""

    def __init__(self, interval_s: float = 0.02):
        import psutil

        self._proc = psutil.Process()
        self._interval = interval_s
        self._stop = threading.Event()
        self.baseline = self._proc.memory_info().rss
        self.peak = self.baseline
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            time.sleep(self._interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.peak = max(self.peak, self._proc.memory_info().rss)


def total_bytes(obj) -> int:
    return sum(int(np.asarray(a).nbytes) for _, a in walk_arrays(obj))


# -- driver ------------------------------------------------------------------
def build_config(n, p_connect, max_in_degree, duration_ms, dt_ms, seed):
    import jaxfne as jtfne

    cfg = (
        jtfne.Configuration()
        .runtime(seed=seed, dtype="float32", duration_ms=duration_ms, dt_ms=dt_ms)
        .column(name="c", layers=["L4"], n=n)
        .cell_types({"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03})
    )
    if p_connect is not None:
        cfg = cfg.connectivity(p_connect=p_connect)
    cfg = (
        cfg.set_emitter("izhikevich", "cortical_eig")
        .probes(["spikes"])
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann")
    )
    if max_in_degree:
        cfg = cfg.mechanisms(
            name="ampa", kind="exponential", params={"tau_ms": 2.0, "receptor": "AMPA"}
        ).connections(
            name="rec",
            source={},
            target={},
            mechanism="ampa",
            weight=0.03,
            max_in_degree=max_in_degree,
            spatial_sigma=0.1,
        )
    return cfg


def main(argv=None) -> int:
    import jaxfne as jtfne

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--p-connect", type=float, default=None)
    ap.add_argument("--max-in-degree", type=int, default=None)
    ap.add_argument("--duration-ms", type=float, default=40.0)
    ap.add_argument("--dt-ms", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-bytes", type=int, default=MIN_BYTES_DEFAULT,
                    help="omit arrays smaller than this from the map")
    ap.add_argument("--no-usage", action="store_true",
                    help="skip U_k measurement (much faster)")
    ap.add_argument("--json", type=str, default=None)
    args = ap.parse_args(argv)

    cfg = build_config(args.n, args.p_connect, args.max_in_degree,
                       args.duration_ms, args.dt_ms, args.seed)

    probes = build_probes(args.duration_ms, args.dt_ms)

    with RSSSampler() as rss:
        model = jtfne.construct(cfg)
        signals = jtfne.simulate(model, duration_ms=args.duration_ms, dt_ms=args.dt_ms, seed=0)

    baselines = {}
    for consumer, probe in probes.items():
        try:
            baselines[consumer] = _digest(probe(model))
        except Exception as exc:  # a consumer unavailable for this configuration
            print(f"  probe {consumer!r} unavailable on the baseline model: "
                  f"{type(exc).__name__}: {str(exc)[:120]}")

    m_persistent = total_bytes(model)
    m_recording = total_bytes(signals)
    m_peak_delta = rss.peak - rss.baseline
    m_temporary_raw = m_peak_delta - m_persistent - m_recording
    m_temporary_underflow = m_temporary_raw < 0
    m_temporary = max(0, m_temporary_raw)

    records = []
    for path, array in walk_arrays(model):
        if np.asarray(array).nbytes < args.min_bytes:
            continue
        rec = describe(path, array)
        rec["lifetime"] = "persistent"
        rec["_array"] = array
        records.append(rec)
    records.sort(key=lambda r: -r["bytes"])

    if args.no_usage:
        for rec in records:
            rec.pop("_array")
            rec["U_k"] = None
            rec["U_k_method"] = "skipped"
    else:
        measure_usage(model, records, probes, baselines)

    edge_list = model.params.get("edge_list")
    report = {
        "schema": "jaxfne.w10.allocation_map.v1",
        "config": {
            "n": args.n,
            "p_connect": args.p_connect,
            "max_in_degree": args.max_in_degree,
            "duration_ms": args.duration_ms,
            "dt_ms": args.dt_ms,
        },
        "realized": {
            "n_edges": int(edge_list.n_edges) if edge_list is not None else 0,
            "recurrent_backend": signals.metadata.get("recurrent_backend"),
        },
        "memory_bytes": {
            "M_persistent": m_persistent,
            "M_recording": m_recording,
            "M_peak_rss_delta": m_peak_delta,
            "M_temporary_derived": m_temporary,
            "M_temporary_raw_derived": m_temporary_raw,
            "M_temporary_rss_underflow": m_temporary_underflow,
            "note": ("M_temporary is derived from RSS and includes interpreter and "
                     "allocator overhead; treat it as an upper bound, not an exact figure."),
        },
        "consumers": {
            "probed": [c for c in PROBED_CONSUMERS if c in baselines],
            "not_applicable": NOT_APPLICABLE_CONSUMERS,
            "note": ("U_k = 0 means no probed consumer observed a difference. It is "
                     "candidate-removable, not proven removable. Consumers listed under "
                     "not_applicable take no Model argument, so no model array can reach "
                     "them; hdp is configuration-driven and surfaces through the dynamics "
                     "probe on an HDP-enabled configuration."),
        },
        "arrays": records,
    }

    print(f"N={args.n}  p_connect={args.p_connect}  K_max={args.max_in_degree}  "
          f"E={report['realized']['n_edges']:,}  "
          f"backend={report['realized']['recurrent_backend']}")
    print(f"  M_persistent {m_persistent / 1e6:9.3f} MB   "
          f"M_recording {m_recording / 1e6:9.3f} MB")
    print(f"  M_peak(RSS)  {m_peak_delta / 1e6:9.3f} MB   "
          f"M_temporary {m_temporary / 1e6:9.3f} MB (derived)")
    if m_temporary_underflow:
        print(f"  note: RSS delta fell below M_persistent + M_recording "
              f"(raw residual {m_temporary_raw / 1e6:.3f} MB; allocator reuse or off-host memory)")
    probed = [c for c in PROBED_CONSUMERS if c in baselines]
    print(f"\n  probed consumers: {', '.join(probed) or 'none'}")
    print(f"  not applicable:   {', '.join(NOT_APPLICABLE_CONSUMERS)} "
          f"(no Model argument)")
    header = "".join(f"{c[:5]:>7}" for c in probed)
    print(f"\n{'bytes':>12} {'U_tot':>6}{header} {'R_k':>11}  name")
    for rec in records:
        u = "-" if rec["U_k"] is None else str(rec["U_k"])
        cells = "".join(
            f"{str(rec.get('U_k_by_consumer', {}).get(c, '-'))[:6]:>7}" for c in probed
        )
        r = "-" if rec["R_k"] is None else f"{rec['R_k']:,.0f}"
        print(f"{rec['bytes']:>12,} {u:>6}{cells} {r:>11}  "
              f"{rec['name'].replace('model.params', '')}")

    dead = [r for r in records if r["U_k"] == 0]
    if dead:
        total_dead = sum(r["bytes"] for r in dead)
        print(f"\nCandidate-removable -- no probed consumer saw a difference; "
              f"the unprobed consumers above are NOT cleared: "
              f"{len(dead)} array(s), "
              f"{total_dead / 1e6:.3f} MB "
              f"({100 * total_dead / max(m_persistent, 1):.1f}% of M_persistent)")
        for r in dead:
            print(f"  {r['name']}  {r['shape']}  {r['bytes'] / 1e6:.3f} MB")

    if args.json:
        out_path = Path(args.json)
        if out_path.is_symlink():
            raise OSError(f"refusing to write symlink: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, out_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        print(f"\nreport: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
