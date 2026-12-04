"""Read-only pytest plugin for the O-LAYERS decision packet (jaxfne P-079).

Proposed contract ("Option 1, area-local"; not implemented in the package): after the selector's other keys
are applied, each anatomical area resolves the requested layer names on its own:
  * a requested name that exists as a layer label in that area selects only that label there;
  * a superficial name (L2, L3, L2/3, L23) that does not exist there falls back to the superficial labels
    that do exist there;
  * any other absent name selects nothing there.

Modes (environment):
  LAYER_PROBE_LOG=<dir>      required: one JSON-lines file per process.
  LAYER_PROBE_MODE=observe   (default) the package functions return what they return today; every selector
                             with a layer key is compared with the proposed selection and logged.
  LAYER_PROBE_MODE=apply     the two selector functions return the proposed selection, so the rest of the
                             compile (sampling under the test's own seeds) realizes edges under the proposal.
  LAYER_PROBE_CAPTURE=1      also save the edge list of every model `construct`/`connect` returns
                             (npz per call, keyed by test id and call ordinal) for a current-vs-apply diff.
Load with `-p layer_probe_plugin` and PYTHONPATH on this file's folder.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

SUPERFICIAL = {"L2", "L3", "L2/3", "L23"}
_LOG_DIR = os.environ.get("LAYER_PROBE_LOG")
_MODE = os.environ.get("LAYER_PROBE_MODE", "observe")
_CAPTURE = os.environ.get("LAYER_PROBE_CAPTURE") == "1"
_STATS = {"calls": 0, "with_layer_key": 0, "with_superficial_name": 0, "differ": 0}
_ORDINAL = {}


def _write(record):
    if not _LOG_DIR:
        return
    with open(os.path.join(_LOG_DIR, f"probe_{_MODE}_{os.getpid()}.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _test_id():
    return os.environ.get("PYTEST_CURRENT_TEST", "").split(" (")[0]


def requested_names(selector):
    declared = {k: v for k, v in selector.items() if v is not None}
    value = declared.get("layers", declared.get("layer"))
    if value is None:
        return None
    return [value] if isinstance(value, str) else [str(v) for v in value]


def resolve_in_area(requested, present):
    """Labels one area contributes for the requested names, given the labels present in that area."""
    out = set()
    for name in requested:
        if name in present:
            out.add(name)
        elif name in SUPERFICIAL:
            out |= SUPERFICIAL & present
    return out


def proposed_selection(requested, base_ids, area_of, layer_of):
    """Proposed cell ids, plus a per-area breakdown, among `base_ids` (cells passing the other keys)."""
    by_area = {}
    for i in base_ids:
        by_area.setdefault(area_of[i], []).append(i)
    chosen, breakdown = set(), {}
    for area, ids in by_area.items():
        present = {layer_of[i] for i in ids}
        allowed = resolve_in_area(requested, present)
        picked = {i for i in ids if layer_of[i] in allowed}
        chosen |= picked
        breakdown[str(area)] = {"present": sorted(present), "allowed": sorted(allowed), "n": len(picked)}
    return chosen, breakdown


def _without_layer(selector):
    return {k: v for k, v in selector.items() if k not in ("layer", "layers")}


def _record(compiler, label, selector, requested, current, proposed, breakdown, area_of):
    _STATS["with_layer_key"] += 1
    if not (set(requested) & SUPERFICIAL):
        return
    _STATS["with_superficial_name"] += 1
    added, removed = proposed - current, current - proposed
    if added or removed:
        _STATS["differ"] += 1
    per_area = {}
    for i in added:
        per_area.setdefault(str(area_of[i]), {"added": 0, "removed": 0})["added"] += 1
    for i in removed:
        per_area.setdefault(str(area_of[i]), {"added": 0, "removed": 0})["removed"] += 1
    _write({
        "compiler": compiler, "label": label, "requested": requested, "mode": _MODE,
        "n_current": len(current), "n_option1": len(proposed), "n_added": len(added), "n_removed": len(removed),
        "differs": bool(added or removed), "delta_by_area": per_area, "areas": breakdown, "test": _test_id(),
        "selector": {k: (v if isinstance(v, (str, int, float, type(None))) else [str(x) for x in v]
                         if isinstance(v, (list, tuple)) else str(v))
                     for k, v in selector.items() if k != "ids"},
    })


def pytest_configure(config):
    import jaxfne
    from jaxfne import _construct_connectivity as cc
    from jaxfne import connectivity as cn

    orig_mask = cc._connection_selector_mask
    orig_select = cn._select_indices

    def mask(selector, area_labels, layer_labels, cell_labels, model_labels=None, **kw):
        result = orig_mask(selector, area_labels, layer_labels, cell_labels, model_labels, **kw)
        _STATS["calls"] += 1
        try:
            requested = requested_names(selector)
            if requested is None:
                return result
            base = np.asarray(orig_mask(_without_layer(selector), area_labels, layer_labels, cell_labels,
                                        model_labels, **kw))
            n = len(cell_labels)
            areas = [str(a) for a in area_labels]
            if model_labels is not None:
                areas = [f"model{int(m)}:{a}" for m, a in zip(model_labels, areas)]
            area_of = dict(enumerate(areas))
            layer_of = dict(enumerate(str(x) for x in layer_labels))
            proposed, breakdown = proposed_selection(requested, np.flatnonzero(base).tolist(), area_of, layer_of)
            current = set(np.flatnonzero(np.asarray(result)).tolist())
            _record("sign_only", kw.get("label", ""), selector, requested, current, proposed, breakdown, area_of)
            if _MODE == "apply":
                out = np.zeros(n, dtype=bool)
                out[sorted(proposed)] = True
                return out
        except Exception as exc:  # the probe must never change a test's outcome in observe mode
            _write({"probe_error": repr(exc), "compiler": "sign_only", "test": _test_id()})
        return result

    def select(neurons, selector, *, allow_empty, label, _index=None):
        _STATS["calls"] += 1
        proposed_ids = None
        if _MODE == "apply":
            # Structural refusals (unknown key, a key in both forms, a non-mapping) stay the package's own.
            orig_select(neurons, selector, allow_empty=True, label=label, _index=_index)
        try:
            requested = requested_names(selector) if hasattr(selector, "items") else None
            if requested is not None and neurons:
                base = orig_select(neurons, _without_layer(dict(selector)), allow_empty=True, label=label, _index=_index)
                area_of = {
                    int(r["neuron_id"]): (
                        f"model{int(r['model'])}:{r.get('area')}"
                        if r.get("model") is not None
                        else str(r.get("area"))
                    )
                    for r in neurons
                }
                layer_of = {int(r["neuron_id"]): str(r.get("layer")) for r in neurons}
                proposed, breakdown = proposed_selection(requested, [int(i) for i in base], area_of, layer_of)
                try:
                    current = set(int(i) for i in orig_select(neurons, selector, allow_empty=True, label=label, _index=_index))
                except Exception:
                    current = set()
                _record("mechanism_aware", label, dict(selector), requested, current, proposed, breakdown, area_of)
                proposed_ids = [int(i) for i in base if int(i) in proposed]
        except Exception as exc:
            _write({"probe_error": repr(exc), "compiler": "mechanism_aware", "test": _test_id()})
        if _MODE == "apply" and proposed_ids is not None:
            if not proposed_ids and not allow_empty:
                raise ValueError(f"selector {dict(selector)!r} ({label}) matched zero neurons")
            return proposed_ids
        return orig_select(neurons, selector, allow_empty=allow_empty, label=label, _index=_index)

    orig_interarea = cc._interarea_W

    def interarea_w(spec, area_labels, layer_labels, cell_labels, n, jdtype, default_seed):
        result = orig_interarea(spec, area_labels, layer_labels, cell_labels, n, jdtype, default_seed)
        try:
            src_area = str(spec.get("source_area", "V1"))
            dst_area = str(spec.get("target_area", "V4"))
            l2l = spec.get("layer_to_layer_map")
            pairs = (
                [(str(s), str(t)) for s, t in dict(l2l).items()]
                if l2l
                else [("L2/3", "L4"), ("L6", "L1"), ("L6", "L5")]
            )
            src_present = {str(layer_labels[j]) for j in range(n) if area_labels[j] == src_area}
            dst_present = {str(layer_labels[i]) for i in range(n) if area_labels[i] == dst_area}
            for src_layer, dst_layer in pairs:
                _STATS["calls"] += 1
                _STATS["with_layer_key"] += 1
                if src_layer not in SUPERFICIAL and dst_layer not in SUPERFICIAL:
                    continue
                _STATS["with_superficial_name"] += 1
                src_prop = resolve_in_area([src_layer], src_present)
                dst_prop = resolve_in_area([dst_layer], dst_present)
                src_cur = set(SUPERFICIAL) if src_layer in SUPERFICIAL else {src_layer}
                dst_cur = set(SUPERFICIAL) if dst_layer in SUPERFICIAL else {dst_layer}
                cur_pre = {j for j in range(n) if area_labels[j] == src_area and layer_labels[j] in src_cur and cell_labels[j] == "E"}
                prop_pre = {j for j in range(n) if area_labels[j] == src_area and layer_labels[j] in src_prop and cell_labels[j] == "E"}
                cur_post = {i for i in range(n) if area_labels[i] == dst_area and layer_labels[i] in dst_cur}
                prop_post = {i for i in range(n) if area_labels[i] == dst_area and layer_labels[i] in dst_prop}
                # Post-implementation, orig_interarea already implements Option 1; compare against legacy alias.
                differ = (cur_pre != prop_pre) or (cur_post != prop_post)
                _write({
                    "compiler": "interarea_W", "label": f"{src_area}->{dst_area}",
                    "requested": [src_layer, dst_layer], "mode": _MODE,
                    "legacy_differs_from_option1": differ,
                    "differs": False,
                    "test": _test_id(),
                })
        except Exception as exc:
            _write({"probe_error": repr(exc), "compiler": "interarea_W", "test": _test_id()})
        return result

    cc._connection_selector_mask = mask
    cn._select_indices = select
    cc._interarea_W = interarea_w

    if _CAPTURE:
        def capture(fn_name):
            orig = getattr(jaxfne, fn_name)

            def wrapped(*a, **k):
                model = orig(*a, **k)
                try:
                    params = getattr(model, "params", None) or {}
                    el = params.get("edge_list") if hasattr(params, "get") else None
                    if el is not None:
                        tid = _test_id()
                        k_ord = _ORDINAL[tid] = _ORDINAL.get(tid, 0) + 1
                        digest = hashlib.sha256(tid.encode()).hexdigest()[:16]
                        np.savez(os.path.join(_LOG_DIR, f"edges_{_MODE}_{digest}_{k_ord:03d}.npz"),
                                 pre=np.asarray(el.pre), post=np.asarray(el.post), test=np.array(tid), fn=np.array(fn_name))
                except Exception as exc:
                    _write({"probe_error": repr(exc), "compiler": "capture", "test": _test_id()})
                return model

            setattr(jaxfne, fn_name, wrapped)

        for name in ("construct", "connect"):
            if hasattr(jaxfne, name):
                capture(name)


def pytest_unconfigure(config):
    _write({"stats": dict(_STATS), "mode": _MODE})
