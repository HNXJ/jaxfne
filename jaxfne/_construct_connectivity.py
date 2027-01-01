"""Connectivity-rule compilation, inter-area weight construction, small
EdgeList helpers, and the multi-model ``connect()`` merge machinery.

Split out of ``jaxfne/_construct.py`` (Phase 2 defragmentation, 2026-07-20,
part of the 0.4.8-0.4.48 roadmap's Defragmentation wave 1). ``jaxfne/_construct.py``
re-exports every symbol here for backward compatibility. This module has no
dependency on ``_construct_core``/``_construct_population``/``_construct_presets``
-- it is a leaf in the internal dependency graph (they depend on it, not the
reverse), which is what keeps this split acyclic.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import warnings
from dataclasses import replace
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp

from .connectivity import (
    _filter_positions_by_area_layers,
    _parse_selector_ids,
    _resolve_area_layer_names,
)
from .emitters import EdgeList, IzhikevichParams, make_edge_list_from_dense
from ._config import (
    Configuration,
)
from ._model import Model


def _interarea_layer_set(name: str) -> set[str]:
    """Legacy unconditional superficial-layer alias set (kept for re-export only).

    Internal callers in ``_interarea_W`` and ``_connection_selector_mask`` now
    use the shared area-local primitive :func:`jaxfne.connectivity._resolve_area_layer_names`.
    """
    superficial = {"L2", "L3", "L2/3", "L23"}
    return set(superficial) if name in superficial else {name}


def _is_bool_scalar(value: Any) -> bool:
    """True for Python bool, NumPy bool_, or 0-D boolean arrays (including jnp.bool_)."""
    import numpy as _np

    return isinstance(value, (bool, _np.bool_)) or (
        getattr(value, "ndim", None) == 0 and getattr(value, "dtype", None) == _np.dtype(bool)
    )


def _require_nonneg_int_seed(value: Any, label: str) -> int:
    """Validate a seed is a non-bool integer >= 0."""
    if _is_bool_scalar(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{label} must be a non-negative integer; got {value!r}")
    seed = int(value)
    if seed < 0:
        raise ValueError(f"{label} must be a non-negative integer; got {value!r}")
    return seed


def _is_rejected_real_scalar(value: Any) -> bool:
    """True for bool/str/bytes/complex scalars, non-0-D arrays, and 0-D arrays of kind U/S/O/b/c."""
    if _is_bool_scalar(value) or isinstance(value, (str, bytes, bytearray)):
        return True
    if isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        if getattr(value, "ndim", None) != 0:
            return True
        import numpy as _np

        try:
            if _np.dtype(dtype).kind in ("U", "S", "O", "b", "c"):
                return True
        except TypeError:
            pass
    return False


def _require_finite_prob(value: Any, label: str) -> float:
    """Validate a probability is a finite non-bool real number in [0, 1]."""
    if _is_rejected_real_scalar(value):
        raise ValueError(f"{label} must be a real number in [0, 1]; got {value!r}")
    try:
        p = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a real number in [0, 1]; got {value!r}") from exc
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"{label} must be finite and in [0, 1]; got {value!r}")
    return p


def _require_finite_real(value: Any, label: str) -> float:
    """Validate a scalar is a finite non-bool real number."""
    if _is_rejected_real_scalar(value):
        raise ValueError(f"{label} must be a finite real number; got {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number; got {value!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{label} must be finite; got {value!r}")
    return val


def _require_weight_range(value: Any, label: str) -> tuple[float, float]:
    """Validate a (lo, hi) weight range has two finite non-bool endpoints with lo <= hi."""
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a (lo, hi) pair; got {value!r}")
    try:
        items = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a (lo, hi) pair; got {value!r}") from exc
    if len(items) != 2:
        raise ValueError(f"{label} must be a (lo, hi) pair; got {value!r}")
    lo = _require_finite_real(items[0], f"{label}[0]")
    hi = _require_finite_real(items[1], f"{label}[1]")
    if lo > hi:
        raise ValueError(f"{label} must satisfy lo <= hi; got ({lo}, {hi})")
    return lo, hi


def _interarea_W(
    spec: Mapping[str, Any],
    area_labels: Sequence[str],
    layer_labels: Sequence[str],
    cell_labels: Sequence[str],
    n: int,
    jdtype: Any,
    default_seed: int,
) -> jax.Array:
    """Build the additive cross-area weight contribution for one inter-column spec.

    Anatomical routing rules (default-to-rules, allow override):
      * feedforward: source L2/3 excitatory -> target L4
      * feedback:    source L6 -> target L1/L5
    A target layer of L4 is treated as feedforward (uses ``p_feedforward`` and
    ``feedforward_weight_range``); any other target layer is feedback. An
    explicit ``layer_to_layer_map`` replaces the default pairs. Edges are
    excitatory (positive) since the projecting source is an excitatory cell.
    """
    src_area = str(spec.get("source_area", "V1"))
    dst_area = str(spec.get("target_area", "V4"))
    l2l = spec.get("layer_to_layer_map")
    if l2l:
        if isinstance(l2l, Mapping):
            raw_pairs = list(l2l.items())
        else:
            raw_pairs = list(l2l)
        pairs: list[tuple[str, str]] = []
        seen_src: set[str] = set()
        for entry in raw_pairs:
            s, t = entry
            s_name, t_name = str(s), str(t)
            if s_name in seen_src:
                raise ValueError(
                    f"interarea layer_to_layer_map has duplicate source key {s_name!r}"
                )
            seen_src.add(s_name)
            pairs.append((s_name, t_name))
    else:
        # Anatomical routing. "L2/3" resolves area-locally to "L2/3" on merged
        # columns and "L2"+"L3" on split columns, so one feedforward pair suffices.
        pairs = [("L2/3", "L4"), ("L6", "L1"), ("L6", "L5")]
    p_ff = spec.get("p_feedforward")
    p_ff = 0.3 if p_ff is None else _require_finite_prob(p_ff, "interarea p_feedforward")
    p_fb = spec.get("p_feedback")
    p_fb = 0.2 if p_fb is None else _require_finite_prob(p_fb, "interarea p_feedback")
    ff_raw = spec.get("feedforward_weight_range")
    ff_range = (
        (0.5, 2.0)
        if ff_raw is None
        else _require_weight_range(ff_raw, "interarea feedforward_weight_range")
    )
    fb_raw = spec.get("feedback_weight_range")
    fb_range = (
        (0.3, 1.5)
        if fb_raw is None
        else _require_weight_range(fb_raw, "interarea feedback_weight_range")
    )
    seed_raw = spec.get("seed")
    seed = (
        _require_nonneg_int_seed(seed_raw, "interarea seed")
        if seed_raw is not None
        else _require_nonneg_int_seed(default_seed, "interarea default_seed")
    )
    key = jax.random.PRNGKey(seed + 7777)
    inv_sqrt = 1.0 / jnp.sqrt(jnp.asarray(max(n, 1), dtype=jdtype))
    Wadd = jnp.zeros((n, n), dtype=jdtype)
    src_present = {str(layer_labels[j]) for j in range(n) if area_labels[j] == src_area}
    dst_present = {str(layer_labels[i]) for i in range(n) if area_labels[i] == dst_area}
    for src_layer, dst_layer in pairs:
        src_layers = _resolve_area_layer_names((src_layer,), src_present)
        dst_layers = _resolve_area_layer_names((dst_layer,), dst_present)
        is_ff = bool(dst_layers & {"L4"})
        p = p_ff if is_ff else p_fb
        if p <= 0.0:
            continue
        wlo, whi = ff_range if is_ff else fb_range
        pre = jnp.asarray(
            [
                area_labels[j] == src_area
                and layer_labels[j] in src_layers
                and cell_labels[j] == "E"
                for j in range(n)
            ],
            dtype=jdtype,
        )
        post = jnp.asarray(
            [area_labels[i] == dst_area and layer_labels[i] in dst_layers for i in range(n)],
            dtype=jdtype,
        )
        pair_mask = post[:, None] * pre[None, :]
        key, k_bern, k_w = jax.random.split(key, 3)
        bern = (jax.random.uniform(k_bern, (n, n), dtype=jdtype) < p).astype(jdtype)
        wval = jax.random.uniform(k_w, (n, n), minval=float(wlo), maxval=float(whi), dtype=jdtype)
        Wadd = Wadd + pair_mask * bern * wval * inv_sqrt
    return Wadd


# Candidate (pre x post) product above which a connection rule falls back to
# binomial sampling instead of the exact cartesian product, so an unselective
# "any -> any" rule cannot materialize an O(N^2) index grid.
_CONNECTIONS_EXACT_PRODUCT_CAP = 4_000_000


def _connection_selector_mask(
    selector, area_labels, layer_labels, cell_labels, model_labels=None, *, label="connection"
):
    """Boolean neuron mask for a ``.connections()`` source/target selector.

    Recognized keys: ``area`` (exact), ``layer``/``layers`` (area-local
    resolution via :func:`jaxfne.connectivity._filter_positions_by_area_layers`:
    an exact match in an area selects only itself; an absent superficial name
    falls back to the superficial labels present in that area),
    ``cell_type``/``cell_types``. A missing key means "any" (no constraint). When
    ``model_labels`` is supplied (the :func:`connect` ensemble path), a ``model``
    key additionally restricts the selection to one member model by integer index,
    and area-local layer resolution keys each area by ``(model_idx, area)``.

    ``ids`` lists neuron ids (the row index); it combines with the other keys by AND.
    A key whose value is ``None`` counts as absent.

    Any other key is refused, as is a key declared in both its singular and its
    plural form (P-079: the same contract as the mechanism-aware
    ``connectivity._select_indices``); ``label`` names the rule and side in the message.
    """
    import numpy as _np

    declared = {k for k, v in selector.items() if v is not None}
    allowed = {"area", "layer", "layers", "cell_type", "cell_types", "ids"}
    if model_labels is not None:
        allowed = allowed | {"model"}
    unknown = sorted(str(k) for k in declared - allowed)
    if unknown:
        raise ValueError(
            f"{label} selector declares unknown key(s) {unknown}; the keys this "
            f"population can be selected by are {sorted(allowed)}"
        )
    for single, plural in (("layer", "layers"), ("cell_type", "cell_types")):
        if single in declared and plural in declared:
            raise ValueError(f"{label} selector declares both {single!r} and {plural!r}; declare one")

    n = len(cell_labels)
    mask = _np.ones(n, dtype=bool)
    area = selector.get("area")
    if area is not None:
        mask &= _np.asarray(area_labels) == str(area)
    cts = selector.get("cell_types") if "cell_types" in declared else selector.get("cell_type")
    if cts is not None:
        cts = [cts] if isinstance(cts, str) else list(cts)
        mask &= _np.isin(_np.asarray(cell_labels), [str(c) for c in cts])
    ids = selector.get("ids")
    if ids is not None:
        mask &= _np.isin(_np.arange(n), _parse_selector_ids(ids, label=label))
    mdl = selector.get("model")
    if mdl is not None and model_labels is not None:
        mask &= _np.asarray(model_labels) == int(mdl)

    # At most one of layer/layers is declared here (checked above); a None value is absent.
    layers = selector.get("layers") if "layers" in declared else selector.get("layer")
    if layers is not None:
        req_layers = [str(layers)] if isinstance(layers, str) else [str(v) for v in layers]
        cand_pos = _np.flatnonzero(mask).tolist()
        if cand_pos:
            cand_areas = (
                [(int(model_labels[p]), str(area_labels[p])) for p in cand_pos]
                if model_labels is not None
                else [str(area_labels[p]) for p in cand_pos]
            )
            cand_layers = [str(layer_labels[p]) for p in cand_pos]
            kept = _filter_positions_by_area_layers(cand_pos, req_layers, cand_areas, cand_layers)
            mask = _np.zeros(n, dtype=bool)
            if kept:
                mask[kept] = True
    return mask


def _apply_edge_sign_policy(sign_str, magnitude, pre_idx, sign_intrinsic):
    """Resolve a connection rule's declared ``sign`` into signed edge weight(s).

    Shared by :func:`_compile_connection_rules` (sign-only fallback) and
    :func:`_compile_mechanism_aware_connection_rules` so the
    excitatory/inhibitory/signed policy is defined exactly once instead of
    twice. ``magnitude`` is the per-edge weight magnitude (sign discarded via
    ``abs``); ``pre_idx`` indexes into ``sign_intrinsic`` (each neuron's
    intrinsic +1/-1 sign) for the ``"signed"``/unset case.
    """
    import numpy as _np

    magnitude = _np.abs(_np.asarray(magnitude, dtype=_np.float64))
    if sign_str == "excitatory":
        return magnitude
    elif sign_str == "inhibitory":
        return -magnitude
    elif sign_str is None or sign_str == "signed":
        return magnitude * _np.asarray(sign_intrinsic)[pre_idx]
    raise ValueError(
        f"connection rule sign must be 'excitatory', 'inhibitory', 'signed', or None; "
        f"got {sign_str!r}"
    )


def _compile_connection_rules(
    rules,
    area_labels,
    layer_labels,
    cell_labels,
    sign,
    n,
    jdtype,
    default_seed,
    model_labels=None,
    dt_ms=None,
):
    """Compile declarative ``.connections()`` rules into a sparse EdgeList.

    Each rule selects a source and target neuron set (see
    :func:`_connection_selector_mask`) and adds edges source->target. ``probability``
    is the target edge fraction (1.0 = full, 0.0 = none; default 1.0), realized
    per pair by Bernoulli inclusion, and ``sampling`` selects the large-rule
    regime: ``"density"`` (default) falls back to approximate binomial sampling
    with replacement (may produce duplicate/multiedge pairs)
    past :data:`_CONNECTIONS_EXACT_PRODUCT_CAP` candidates, while
    ``"bernoulli"`` stays exact at any scale via chunked per-pair draws (no
    approximate fallback, no warning). ``weight`` is the native edge magnitude
    (default ``1/sqrt(n)``), and ``sign`` maps
    ``"excitatory"``->positive, ``"inhibitory"``->negative, ``"signed"``/unset->the
    presynaptic neuron's intrinsic sign. Self-edges are dropped. Edge construction is
    sparse: the exact (pre x post) product is used for selective rules, falling back to
    binomial sampling past :data:`_CONNECTIONS_EXACT_PRODUCT_CAP` candidates so an
    unselective rule never builds an O(N^2) grid.

    A rule's ``delay_ms`` (None = undeclared) is realized to ``delay_steps``
    via :func:`jaxfne.connectivity.delay_steps_from_ms` at ``dt_ms``
    (0.5.2 decision 0b); a declared delay with no known ``dt_ms`` raises
    rather than zeroing. Rules without a delay produce zero steps;
    exactly the pre-0.5.2 EdgeList.

    Returns ``(edge_list_or_None, per_rule_edge_counts)``.

    This is the sign-only fallback compiler: receptor inferred from weight
    sign, tau hardcoded exc=2 ms/inh=5 ms, ignoring any declared ``mechanism``.
    ``construct()`` calls this only when the rule set does NOT fully resolve
    against declared ``.mechanisms()`` (see
    :func:`_all_connection_rules_declare_resolvable_mechanism`); when it does,
    :func:`_compile_mechanism_aware_connection_rules` runs instead, wrapping
    ``connectivity.compile_connection_rules`` → ``ConnectionCompileResult``
    for real per-edge tau from the declared mechanism.
    """
    import numpy as _np

    base_seed = _require_nonneg_int_seed(default_seed, "connection default_seed")
    sign_np = _np.asarray(sign, dtype=_np.float64)
    sqrt_n = float(max(n, 1)) ** 0.5
    pre_all, post_all, w_all = [], [], []
    dsteps_all: list[int] = []
    counts: list[int] = []
    for ri, rule in enumerate(rules):
        src = rule.get("source", {}) or {}
        tgt = rule.get("target", {}) or {}
        rule_name = rule.get("name")
        rule_delay_ms = rule.get("delay_ms")
        # Validated before any skip, so an empty or p <= 0 rule cannot carry a bad value.
        rule_delay_steps = 0
        if rule_delay_ms is not None:
            if dt_ms is None:
                raise ValueError(
                    f"connection rule {rule_name!r} declares delay_ms but no dt_ms "
                    "is known at construction; a delay cannot be realized to steps "
                    "without its timestep"
                )
            delay_val = _require_finite_real(
                rule_delay_ms, f"connection rule {rule_name!r} delay_ms"
            )
            from .connectivity import delay_steps_from_ms as _delay_steps_from_ms

            try:
                rule_delay_steps = int(_delay_steps_from_ms(delay_val, dt_ms))
            except OverflowError as exc:
                raise ValueError(
                    f"connection rule {rule_name!r} delay_ms is out of float range; "
                    f"got {rule_delay_ms!r}"
                ) from exc
        sampling = rule.get("sampling")
        sampling = "density" if sampling is None else sampling
        if not isinstance(sampling, str) or sampling not in ("density", "bernoulli"):
            raise ValueError(
                f"connection rule {rule_name!r} sampling must be 'density' "
                f"or 'bernoulli'; got {sampling!r}"
            )
        if rule.get("stream") is not None:
            raise ValueError(
                f"connection rule {rule_name!r} declares stream={rule['stream']!r}; drop "
                "stream. This sign-only compiler, which also serves connect(), draws from the "
                "rule's seed and would ignore it; a Configuration rule is keyed by stream only "
                "with a resolvable mechanism="
            )
        if (
            rule.get("weight_std") is not None
            or rule.get("delay_std_ms") is not None
            or rule.get("weight_range") is not None
        ):
            raise ValueError(
                f"connection rule {rule_name!r} declares a per-edge spread "
                f"(weight_std={rule.get('weight_std')!r}, "
                f"delay_std_ms={rule.get('delay_std_ms')!r}, "
                f"weight_range={rule.get('weight_range')!r}) but no resolvable "
                "mechanism; the sign-only fallback has no spread consumer — "
                "declare a resolvable mechanism= so the mechanism-aware "
                "compiler draws the spread"
            )
        p_raw = rule.get("probability")
        p = (
            1.0
            if p_raw is None
            else _require_finite_prob(p_raw, f"connection rule {rule_name!r} probability")
        )
        w_spec = rule.get("weight")
        w_mag = (
            (1.0 / sqrt_n)
            if w_spec is None
            else _require_finite_real(w_spec, f"connection rule {rule_name!r} weight")
        )
        rseed_raw = rule.get("seed")
        rseed = (
            _require_nonneg_int_seed(rseed_raw, f"connection rule {rule_name!r} seed")
            if rseed_raw is not None
            else (base_seed + 7919 * (ri + 1))
        )
        pre_idx = _np.where(
            _connection_selector_mask(
                src, area_labels, layer_labels, cell_labels, model_labels,
                label=f"{rule_name}.source")
        )[0]
        post_idx = _np.where(
            _connection_selector_mask(
                tgt, area_labels, layer_labels, cell_labels, model_labels,
                label=f"{rule_name}.target")
        )[0]
        if pre_idx.size == 0 or post_idx.size == 0 or p <= 0.0:
            counts.append(0)
            continue
        rng = _np.random.default_rng(rseed)

        n_cand = int(pre_idx.size) * int(post_idx.size)
        if n_cand <= _CONNECTIONS_EXACT_PRODUCT_CAP:
            # Exact cartesian product -> exact p=1 (full) / p=0 (none) semantics.
            pre_grid, post_grid = _np.meshgrid(pre_idx, post_idx, indexing="ij")
            pre_flat = pre_grid.ravel()
            post_flat = post_grid.ravel()
            non_self = pre_flat != post_flat
            pre_flat, post_flat = pre_flat[non_self], post_flat[non_self]
            keep = _np.ones(pre_flat.size, bool) if p >= 1.0 else (rng.random(pre_flat.size) < p)
            pre_g, post_g = pre_flat[keep], post_flat[keep]
        elif sampling == "bernoulli":
            # Exact per-pair Bernoulli at any scale: chunked uniform draws so no
            # dense (pre x post) grid is ever materialized; no warning, since
            # nothing approximate happens here.
            c_post = max(1, min(post_idx.size, _CONNECTIONS_EXACT_PRODUCT_CAP // max(pre_idx.size, 1)))
            c_pre = max(1, min(pre_idx.size, _CONNECTIONS_EXACT_PRODUCT_CAP // max(c_post, 1)))
            pre_parts, post_parts = [], []
            for js in range(0, post_idx.size, c_post):
                chunk_post = post_idx[js : js + c_post]
                for i_s in range(0, pre_idx.size, c_pre):
                    chunk_pre = pre_idx[i_s : i_s + c_pre]
                    if p >= 1.0:
                        keep = _np.ones((chunk_pre.size, chunk_post.size), dtype=bool)
                    else:
                        keep = rng.random((chunk_pre.size, chunk_post.size)) < p
                    keep &= chunk_pre[:, None] != chunk_post[None, :]
                    hit = _np.argwhere(keep)
                    if hit.size:
                        pre_parts.append(chunk_pre[hit[:, 0]])
                        post_parts.append(chunk_post[hit[:, 1]])
            if pre_parts:
                pre_g = _np.concatenate(pre_parts)
                post_g = _np.concatenate(post_parts)
            else:
                pre_g = _np.empty(0, dtype=pre_idx.dtype)
                post_g = _np.empty(0, dtype=post_idx.dtype)
        else:
            # Sparse fallback for huge unselective rules (statistical, not exact).
            import warnings as _warnings

            _warnings.warn(
                f"connection rule {rule_name!r} has {n_cand} candidate pairs "
                f"(> {_CONNECTIONS_EXACT_PRODUCT_CAP}); using binomial sampling with "
                "replacement instead of the exact product (may produce duplicate/multiedge "
                "pairs; use sampling='bernoulli' or add area/layer/cell_type selectors "
                "for exact simple graphs).",
                RuntimeWarning,
                stacklevel=2,
            )
            n_edges = int(rng.binomial(n_cand, min(p, 1.0)))
            pre_g = pre_idx[rng.integers(0, pre_idx.size, n_edges)]
            post_g = post_idx[rng.integers(0, post_idx.size, n_edges)]
            non_self = pre_g != post_g
            pre_g, post_g = pre_g[non_self], post_g[non_self]

        if pre_g.size == 0:
            counts.append(0)
            continue
        sgn = rule.get("sign")
        wv = _apply_edge_sign_policy(sgn, _np.full(pre_g.size, w_mag), pre_g, sign_np)
        pre_all.append(pre_g)
        post_all.append(post_g)
        w_all.append(wv)
        dsteps_all.extend([rule_delay_steps] * int(pre_g.size))
        counts.append(int(pre_g.size))

    if not pre_all:
        return None, counts
    pre = _np.concatenate(pre_all)
    post = _np.concatenate(post_all)
    w = _np.concatenate(w_all)
    receptor = (w < 0).astype(_np.int32)
    tau = _np.where(receptor == 0, 2.0, 5.0)
    edges = EdgeList(
        pre=jnp.asarray(pre, jnp.int32),
        post=jnp.asarray(post, jnp.int32),
        weight=jnp.asarray(w, jdtype),
        receptor_index=jnp.asarray(receptor, jnp.int32),
        tau_ms=jnp.asarray(tau, jdtype),
        delay_steps=jnp.asarray(_np.asarray(dsteps_all, dtype=_np.int32), dtype=jnp.int32),
    )
    return edges, counts


def _all_connection_rules_declare_resolvable_mechanism(rules, mechanisms):
    """Gate for the mechanism-aware connection-rule compiler.

    True only when every rule has a non-None ``mechanism`` that resolves
    against a declared name in ``mechanisms`` -- the same requirement
    :func:`connectivity.compile_connection_rules`/``_resolve_mechanism``
    enforces (it raises on an unresolvable/missing mechanism). Mixed or
    partially-declared rule sets fall back to the sign-only compiler so this
    switch never silently changes simulated dynamics for a model that did
    not fully opt in via ``.mechanisms()`` + ``.connections(mechanism=...)``.
    """
    if not rules or not mechanisms:
        return False
    known = {m.get("name") for m in mechanisms}
    return all(
        rule.get("mechanism") in known and rule.get("mechanism") is not None for rule in rules
    )


def _compile_mechanism_aware_connection_rules(
    rules,
    mechanisms,
    area_labels,
    layer_labels,
    cell_labels,
    sign,
    n,
    jdtype,
    default_seed,
    positions=None,
    dt_ms=None,
):
    """Mechanism-aware connection-rule compiler (Synaptic Tensor switch, gated path).

    Selected by :func:`construct` instead of :func:`_compile_connection_rules`
    only when :func:`_all_connection_rules_declare_resolvable_mechanism` is
    True. Wraps :func:`connectivity.compile_connection_rules` +
    :meth:`ConnectionCompileResult.to_edge_list` for mechanism-correct
    ``receptor_index``/``tau_ms``, then applies the SAME sign semantics as
    :func:`_compile_connection_rules` (excitatory/inhibitory/signed) on top --
    ``compile_connection_rules`` itself stores a rule's declared ``sign`` as
    metadata only and never applies it to ``edge_weight`` (verified: an
    inhibitory-mechanism rule otherwise keeps a positive weight), so without
    this post-correction the switch would silently break inhibition.

    A rule's ``delay_ms`` (None = undeclared) is realized to ``delay_steps``
    at ``dt_ms`` (0.5.2 decision 0b) inside :meth:`to_edge_list`; a declared
    delay with no known ``dt_ms`` raises rather than zeroing. ``dt_ms=None``
    keeps the pre-0.5.2 EdgeList exactly.

    Returns ``(edges, counts, sharing)``: the compiled edge list (None when
    no rule produced edges), per-rule edge counts, and per-rule
    weight-sharing group lists (the compiler table's
    ``sharing_group_of_edge`` for footprint rules declaring
    ``weight_sharing``, else None); the groups align with each rule's
    edges in order, for consumers (the lif route) that execute one shared
    weight per group.

    Validated for exact parity with :func:`_compile_connection_rules` when a
    declared mechanism's tau mirrors the legacy hardcoded default (AMPA-like
    exc=2ms, GABA_A-like inh=5ms) at ``probability=1.0`` -- see
    ``tests/test_mechanism_aware_connection_compiler.py``.
    """
    from .connectivity import compile_connection_rules

    import numpy as _np

    if positions is not None:
        neuron_rows = [
            {
                "neuron_id": i,
                "area": area_labels[i],
                "layer": layer_labels[i],
                "cell_type": cell_labels[i],
                "x": float(positions[i, 0]),
                "y": float(positions[i, 1]),
                "z": float(positions[i, 2]),
            }
            for i in range(n)
        ]
    else:
        neuron_rows = [
            {
                "neuron_id": i,
                "area": area_labels[i],
                "layer": layer_labels[i],
                "cell_type": cell_labels[i],
            }
            for i in range(n)
        ]
    dtype_name = "float64" if jdtype == jnp.float64 else "float32"
    if dt_ms is None and any(r.get("delay_ms") is not None for r in rules):
        _names = [r.get("name") for r in rules if r.get("delay_ms") is not None]
        raise ValueError(
            f"connection rule(s) {_names} declare delay_ms but no dt_ms "
            "is known at construction; a delay cannot be realized to steps "
            "without its timestep"
        )
    result = compile_connection_rules(
        neuron_rows, rules, mechanisms, seed=int(default_seed), allow_empty=True, dtype=dtype_name
    )
    counts = [int(row.get("n_edges", 0)) for row in result.connection_table]
    sharing = [row.get("sharing_group_of_edge") for row in result.connection_table]
    if result.n_edges == 0:
        return None, counts, sharing

    edges = result.to_edge_list(dtype=dtype_name, dt_ms=dt_ms)
    pre_np = _np.asarray(edges.pre)
    raw_weight = _np.asarray(edges.weight, dtype=_np.float64)
    out_weight = raw_weight.copy()
    sign_np = _np.asarray(sign, dtype=_np.float64)
    # Edges concatenate in rule order (compile appends one block per rule),
    # so each rule owns one slice: no full-array mask scan per rule.
    # The total guards the slice walk; a mismatch falls back to the
    # rule-id masks (the old path) rather than misaligning.
    lo = 0
    use_slices = sum(counts) == int(_np.asarray(edges.pre).shape[0])
    if use_slices:
        for ri, rule in enumerate(rules):
            cnt = int(counts[ri]) if ri < len(counts) else 0
            if cnt <= 0:
                continue
            hi = lo + cnt
            sgn = rule.get("sign")
            out_weight[lo:hi] = _apply_edge_sign_policy(
                sgn, raw_weight[lo:hi], pre_np[lo:hi], sign_np)
            lo = hi
    else:
        edge_rule_id = _np.asarray(result.edge_rule_id)
        for ri, rule in enumerate(rules):
            mask = edge_rule_id == ri
            if not _np.any(mask):
                continue
            sgn = rule.get("sign")
            out_weight[mask] = _apply_edge_sign_policy(sgn, raw_weight[mask], pre_np[mask], sign_np)
    edges = replace(edges, weight=jnp.asarray(out_weight, dtype=jdtype))
    return edges, counts, sharing


def _concat_edge_lists(
    a: "EdgeList",
    b: "EdgeList",
    *,
    presynaptic_sign=None,
) -> "EdgeList":
    """Concatenate two EdgeLists (reconciling calibration status across non-empty inputs)."""
    from ._edge_class_storage import (
        materialize_edge_list_arrays,
        try_compact_edge_list_class_storage,
    )

    a_full = materialize_edge_list_arrays(a, presynaptic_sign=presynaptic_sign)
    b_full = materialize_edge_list_arrays(b, presynaptic_sign=presynaptic_sign)
    non_empty_statuses = [el.source_calibration_status for el in (a, b) if el.n_edges > 0]
    if not non_empty_statuses:
        source_cal = a.source_calibration_status
    elif len(set(non_empty_statuses)) == 1:
        source_cal = non_empty_statuses[0]
    else:
        source_cal = "mixed_uncalibrated_proxy"
    combined = EdgeList(
        pre=jnp.concatenate([a_full.pre, b_full.pre]),
        post=jnp.concatenate([a_full.post, b_full.post]),
        weight=jnp.concatenate([a_full.weight, b_full.weight.astype(a_full.weight.dtype)]),
        receptor_index=jnp.concatenate([a_full.receptor_index, b_full.receptor_index]),
        tau_ms=jnp.concatenate([a_full.tau_ms, b_full.tau_ms.astype(a_full.tau_ms.dtype)]),
        source_calibration_status=source_cal,
        delay_steps=jnp.concatenate([a_full.delay_steps, b_full.delay_steps.astype(jnp.int32)]),
    )
    return try_compact_edge_list_class_storage(combined)


def _mark_connections_compiled(
    cfg: "Configuration",
    counts: Sequence[int],
    sharing: "Sequence[Sequence[int] | None] | None" = None,
) -> "Configuration":
    """Flip each connection rule's status from declared to compiled.

    Honestly lifts the ``declared_not_compiled`` fence: a rule that produced edges
    becomes ``"compiled"`` (with ``compiled_n_edges``); a rule that matched no
    neurons/edges becomes ``"compiled_no_matching_edges"`` so the no-op is visible.
    When ``sharing`` is given, a rule's compiler-side ``sharing_group_of_edge``
    (per-edge group ids in executed edge order, present only for footprint
    rules declaring ``weight_sharing``) is echoed onto its metadata row with
    ``n_sharing_groups``, so the lif route executes one shared weight per
    group; rules without sharing carry neither key (None passes through).
    """
    metadata = {**cfg.metadata}
    circuit = {**metadata.get("circuit", {})}
    conns = list(circuit.get("connections", []))
    updated = []
    for i, rule in enumerate(conns):
        c = int(counts[i]) if i < len(counts) else 0
        row = {
            **rule,
            "status": "compiled" if c > 0 else "compiled_no_matching_edges",
            "compiled_n_edges": c,
        }
        groups = sharing[i] if sharing is not None and i < len(sharing) else None
        if groups is not None:
            row["sharing_group_of_edge"] = [int(g) for g in groups]
            row["n_sharing_groups"] = (max(int(g) for g in groups) + 1) if groups else 0
        updated.append(row)
    circuit["connections"] = updated
    metadata["circuit"] = circuit
    return replace(cfg, metadata=metadata)


# _default_operator_status, _circuit_json_safe, _default_metadata,
# _counts_from_fractions, _reject_retired_like, _ProbeDeclarations,
# Configuration, Config moved to jaxfne/_config.py and re-exported above.

# RuntimeConfig, SurrogateConfig, _resolve_backend_device, _device_scope,
# _jaxlib_version moved to jaxfne/_runtime_config.py and re-exported above.

# Simulation, Probe, Signals, Objective, DatasetSpec, TrialSpec, TrialBatch,
# TrialResult, TrialBatchResult, ReadoutSpec, ReadoutResult, ObjectiveReport,
# RunReceipt, StimulusSchedule, LaminarPopulation, LaminarSourceGeometry, the
# metric/gate-evaluation helpers, AxisSpec, BasisSpec moved to
# jaxfne/_signals.py and re-exported above.


def _empty_edge_list(jdtype: Any) -> "EdgeList":
    """An EdgeList with zero edges (no recurrence)."""
    z_i = jnp.zeros((0,), dtype=jnp.int32)
    z_f = jnp.zeros((0,), dtype=jdtype)
    return EdgeList(pre=z_i, post=z_i, weight=z_f, receptor_index=z_i, tau_ms=z_f)


def _model_edge_list(model: "Model", jdtype: Any) -> "EdgeList":
    """Return a model's recurrence as an EdgeList.

    Uses ``params["edge_list"]`` when present; otherwise converts the dense
    ``emitter.W`` (the dense and edge_list backends are numerically equivalent),
    or returns an empty list when the model has no real recurrence.
    """
    el = model.params.get("edge_list")
    if el is not None:
        return el
    emitter: IzhikevichParams = model.params["emitter"]
    W = emitter.W
    if W.shape[0] == emitter.n_neurons and W.shape[0] > 0:
        return make_edge_list_from_dense(
            W, dtype=("float64" if jdtype == jnp.float64 else "float32")
        )
    return _empty_edge_list(jdtype)


def _connect_validate_models(models: "tuple[Model, ...]") -> "list[IzhikevichParams]":
    """``connect()`` stage: argument validation -> per-model emitter list."""
    if len(models) < 2:
        raise ValueError("connect() requires at least two models")
    for i, m in enumerate(models):
        if not isinstance(m, Model):
            raise TypeError(f"connect() argument {i} is not a Model (got {type(m).__name__})")
    emitters: list[IzhikevichParams] = []
    for i, m in enumerate(models):
        em = m.params.get("emitter")
        if not isinstance(em, IzhikevichParams):
            raise TypeError(
                f"connect() supports IzhikevichParams emitters only; model {i} has "
                f"{type(em).__name__}"
            )
        emitters.append(em)
    return emitters


def _connect_reconcile_runtime(
    models: "tuple[Model, ...]", emitters: "list[IzhikevichParams]", strict: bool
) -> Any:
    """``connect()`` stage: dtype + dt_ms must agree (strict) -> merged jdtype."""
    dtypes = {str(em.v0.dtype) for em in emitters}
    if len(dtypes) > 1:
        if strict:
            raise ValueError(f"connect() models have mismatched dtypes: {sorted(dtypes)}")
        warnings.warn(
            f"connect() mismatched dtypes {sorted(dtypes)}; using the first.",
            RuntimeWarning,
            stacklevel=2,
        )
    jdtype = emitters[0].v0.dtype
    dts = {
        float(m.cfg.metadata.get("dt_ms"))
        for m in models
        if m.cfg.metadata.get("dt_ms") is not None
    }
    if len(dts) > 1:
        if strict:
            raise ValueError(f"connect() models have mismatched dt_ms: {sorted(dts)}")
        warnings.warn(
            f"connect() mismatched dt_ms {sorted(dts)}; sim uses the duration/dt passed to simulate().",
            RuntimeWarning,
            stacklevel=2,
        )
    return jdtype


def _connect_resolve_namespace(
    models: "tuple[Model, ...]", namespace: "Sequence[str] | None", strict: bool
) -> "tuple[list[str] | None, list[list[dict[str, Any]]]]":
    """``connect()`` stage: namespace validation + area-collision check -> (ns, tables)."""
    ns = list(namespace) if namespace is not None else None
    if ns is not None and len(ns) != len(models):
        raise ValueError(f"namespace must have one entry per model ({len(models)}), got {len(ns)}")
    tables = [m.neuron_table() for m in models]
    if ns is None:
        seen: set[str] = set()
        for t in tables:
            areas_k = {str(r.get("area")) for r in t}
            clash = seen & areas_k
            if clash:
                msg = (
                    f"connect() area label collision across models ({sorted(clash)}); "
                    f"pass namespace=(...) to disambiguate"
                )
                if strict:
                    raise ValueError(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            seen |= areas_k
    return ns, tables


def _connect_merge_emitter(emitters: "list[IzhikevichParams]", jdtype: Any) -> "IzhikevichParams":
    """``connect()`` stage: concat per-neuron arrays, reconcile scalars -> merged emitter."""

    def _cat(attr: str) -> jax.Array:
        return jnp.concatenate([getattr(em, attr).astype(jdtype) for em in emitters], axis=0)

    sign_cat = _cat("sign")
    labels = tuple(lbl for em in emitters for lbl in em.labels)
    layer_labels = tuple(
        (em.layer_labels[i] if em.layer_labels is not None else "unspecified")
        for em in emitters
        for i in range(em.n_neurons)
    )
    scs = {em.source_calibration_status for em in emitters}
    source_cal = (
        emitters[0].source_calibration_status if len(scs) == 1 else "mixed_uncalibrated_proxy"
    )
    vcoef = {}
    if any(em.v_lin is not None for em in emitters):
        from .emitters import IZH_V_CONST_STANDARD, IZH_V_LIN_STANDARD

        def _cat_v(attr: str, standard: float) -> jax.Array:
            return jnp.concatenate([
                getattr(em, attr).astype(jdtype) if getattr(em, attr) is not None
                else jnp.full((em.n_neurons,), standard, dtype=jdtype)
                for em in emitters], axis=0)

        vcoef = {"v_lin": _cat_v("v_lin", IZH_V_LIN_STANDARD),
                 "v_const": _cat_v("v_const", IZH_V_CONST_STANDARD)}
    return IzhikevichParams(
        a=_cat("a"),
        b=_cat("b"),
        c=_cat("c"),
        d=_cat("d"),
        drive=_cat("drive"),
        sign=sign_cat,
        W=jnp.zeros((0, 0), dtype=jdtype),
        v0=_cat("v0"),
        u0=_cat("u0"),
        source_scale=emitters[0].source_scale,
        labels=labels,
        layer_labels=layer_labels,
        source_calibration_status=source_cal,
        **vcoef,
    )


def _connect_merge_edges(models: "tuple[Model, ...]", offsets: Any, jdtype: Any) -> "EdgeList":
    """``connect()`` stage: member edges (offset), block-concatenated, sparse.

    Members couple ONLY through explicit cross-model edges (no spurious
    cross-recurrence -- the sparse realization of a block-diagonal W).
    """
    import numpy as _np
    from ._edge_class_storage import materialize_edge_list_arrays

    merged_edges = _empty_edge_list(jdtype)
    for k, m in enumerate(models):
        el = _model_edge_list(m, jdtype)
        # Materialize with each member's own presynaptic sign before offsetting pre/post.
        el = materialize_edge_list_arrays(
            el, presynaptic_sign=_np.asarray(m.params["emitter"].sign)
        )
        off = int(offsets[k])
        el = replace(el, pre=el.pre + off, post=el.post + off)
        merged_edges = _concat_edge_lists(merged_edges, el)
    return merged_edges


def _connect_merge_positions(models: "tuple[Model, ...]", layout: str, jdtype: Any) -> "jax.Array":
    """``connect()`` stage: merged positions (offset_x keeps columns spatially distinct)."""
    if layout not in ("offset_x", "keep"):
        raise ValueError(f"connect() layout must be 'offset_x' or 'keep'; got {layout!r}")
    pos_parts: list[jax.Array] = []
    xcursor = 0.0
    for m in models:
        p = m.params["positions"].astype(jdtype)
        if layout == "offset_x" and p.shape[0] > 0:
            xmin = float(jnp.min(p[:, 0]))
            xmax = float(jnp.max(p[:, 0]))
            p = p + jnp.asarray([xcursor - xmin, 0.0, 0.0], dtype=jdtype)
            xcursor += (xmax - xmin) + 1.0
        pos_parts.append(p)
    return jnp.concatenate(pos_parts, axis=0) if pos_parts else jnp.zeros((0, 3), dtype=jdtype)


def _connect_merge_neuron_metadata(
    tables: "list[list[dict[str, Any]]]", ns: "list[str] | None", counts: "list[int]"
) -> "tuple[list[dict[str, Any]], list[str], list[str], list[str], Any]":
    """``connect()`` stage: reindex ids, namespace areas, tag model index.

    Returns ``(merged_rows, orig_area, layer_lab, cell_lab, model_labels)``.
    """
    import numpy as np

    merged_rows: list[dict[str, Any]] = []
    orig_area: list[str] = []
    layer_lab: list[str] = []
    cell_lab: list[str] = []
    model_labels = (
        np.concatenate([np.full(c, k, dtype=int) for k, c in enumerate(counts)])
        if counts
        else np.zeros(0, int)
    )
    nid = 0
    for k, t in enumerate(tables):
        prefix = (ns[k] + "/") if ns is not None else ""
        for r in t:
            row = dict(r)
            a_orig = str(row.get("area"))
            orig_area.append(a_orig)
            layer_lab.append(str(row.get("layer")))
            cell_lab.append(str(row.get("cell_type")))
            row["neuron_id"] = nid
            row["model"] = k
            row["area"] = prefix + a_orig
            merged_rows.append(row)
            nid += 1
    return merged_rows, orig_area, layer_lab, cell_lab, model_labels


def _connect_compile_cross_edges(
    edges: "Sequence[Mapping[str, Any]] | None",
    models: "tuple[Model, ...]",
    orig_area: "list[str]",
    layer_lab: "list[str]",
    cell_lab: "list[str]",
    sign_cat: Any,
    n_total: int,
    jdtype: Any,
    model_labels: Any,
    dt_ms: "float | None" = None,
) -> "tuple['EdgeList | None', list[int]]":
    """``connect()`` stage: compile cross-model edges (selectors match original area + model idx)."""
    import numpy as np

    if not edges:
        return None, []
    default_seed = int(models[0].cfg.metadata.get("seed", 0) or 0)
    return _compile_connection_rules(
        list(edges),
        orig_area,
        layer_lab,
        cell_lab,
        np.asarray(sign_cat),
        n_total,
        jdtype,
        default_seed,
        model_labels=model_labels,
        dt_ms=dt_ms,
    )


def _connect_member_dt_ms(models: "tuple[Model, ...]") -> "float | None":
    """``connect()`` stage: reconciled member dt_ms (None when undeclared).

    Strict mismatches already raise in ``_connect_reconcile_runtime``; here
    the first sorted value wins deterministically so cross-edge ``delay_ms``
    realizes to steps under the 0.5.2 ``round(ms/dt)`` rule.
    """
    dts = sorted(
        {
            float(m.cfg.metadata.get("dt_ms"))
            for m in models
            if m.cfg.metadata.get("dt_ms") is not None
        }
    )
    return dts[0] if dts else None


def _connect_merge_cfg(
    models: "tuple[Model, ...]",
    ns: "list[str] | None",
    name: "str | None",
    layout: str,
    counts: "list[int]",
    n_total: int,
    edges: "Sequence[Mapping[str, Any]] | None",
    cross_counts: "list[int]",
    member_edge_counts: "list[int] | None" = None,
) -> "Configuration":
    """``connect()`` stage: merged cfg -- conservative truth gates, ensemble marker, cross rules."""
    cfg2 = models[0].cfg
    # A merged ensemble runs on concatenated edges, which no single model's dense
    # W carries. Refuse an explicit contradiction rather than reinterpreting it --
    # the bare try/except below is for configurations that cannot carry a runtime
    # override at all, not a licence to discard a request the caller made.
    _requested = cfg2.metadata.get("recurrent_backend")
    if _requested not in (None, "auto", "edge_list"):
        raise ValueError(
            f"recurrent_backend={_requested!r} cannot be realized by connect(): the "
            "merged ensemble runs on concatenated edges that no single model's dense "
            "W carries. Drop the explicit recurrent_backend, or set it to 'edge_list'."
        )
    try:
        cfg2 = cfg2.runtime(recurrent_backend="edge_list")
    except ValueError as exc:
        # Configuration.runtime refuses keys no consumer reads (ValueError);
        # a configuration that cannot carry the override keeps its own cfg.
        # Any other exception is a defect, not an unsupported override.
        md_override = f"not_supported: {type(exc).__name__}"
    else:
        md_override = "applied"
    md = {**cfg2.metadata}
    md["recurrent_backend_override"] = md_override
    md["claim_level"] = "computational_scaffold"
    md["field_solver_status"] = "linear_solver"
    md["physical_amplitude_calibrated"] = all(
        bool(m.cfg.metadata.get("physical_amplitude_calibrated", False)) for m in models
    )
    all_area_names: list[str] = []
    for k, m in enumerate(models):
        for ar in m.cfg.metadata.get("column_names") or []:
            all_area_names.append((ns[k] + "/" + str(ar)) if ns is not None else str(ar))
    if all_area_names:
        md["column_names"] = all_area_names
        md["column_count"] = len(all_area_names)
    total_cross = int(sum(cross_counts)) if cross_counts else 0
    md["ensemble"] = {
        "name": str(name) if name is not None else None,
        "n_models": len(models),
        "model_sizes": [int(x) for x in counts],
        "n_neurons_total": n_total,
        "namespace": list(ns) if ns is not None else None,
        "cross_model_edges": total_cross,
        "layout": str(layout),
        "dt_ms": _connect_member_dt_ms(models),
        "member_edge_counts": (
            [int(c) for c in member_edge_counts] if member_edge_counts else None
        ),
    }
    existing_circuit = md.get("circuit")
    existing_conns = (
        list(existing_circuit.get("connections", []))
        if isinstance(existing_circuit, dict)
        else []
    )
    has_inherited_cross = any(
        isinstance(r, dict) and r.get("scope") == "cross_model" for r in existing_conns
    )
    if edges or has_inherited_cross:
        circuit = {**existing_circuit} if isinstance(existing_circuit, dict) else {}
        # Nested-ensemble cross rules already live inside the member's edge_list slice.
        conns = [
            (
                {**r, "scope": "member_ensemble"}
                if isinstance(r, dict) and r.get("scope") == "cross_model"
                else r
            )
            for r in existing_conns
        ]
        if edges:
            for i, rule in enumerate(edges):
                c = int(cross_counts[i]) if i < len(cross_counts) else 0
                conns.append(
                    {
                        **dict(rule),
                        "scope": "cross_model",
                        "status": "compiled" if c > 0 else "compiled_no_matching_edges",
                        "compiled_n_edges": c,
                    }
                )
        circuit["connections"] = conns
        md["circuit"] = circuit
    return replace(cfg2, metadata=md)


def _connect_merge_static(
    models: "tuple[Model, ...]",
    merged_rows: "list[dict[str, Any]]",
    strict: bool,
    ensemble: dict,
) -> "dict[str, Any]":
    """``connect()`` stage: merged static -- reconcile n_contacts, most-conservative operator_status."""
    n_contacts_set = {int(m.static.get("n_contacts", 16)) for m in models}
    if len(n_contacts_set) > 1 and strict:
        raise ValueError(
            f"connect() models have mismatched n_contacts {sorted(n_contacts_set)}; "
            f"field projection needs equal contacts"
        )
    if len(n_contacts_set) > 1:
        warnings.warn(
            f"connect() mismatched n_contacts {sorted(n_contacts_set)}; using the first.",
            RuntimeWarning,
            stacklevel=2,
        )
    rank = {"not_implemented": 0, "prototype_api": 1, "experimental": 2, "validated": 3}
    op: dict[str, str] = {}
    for m in models:
        for key, val in (m.static.get("operator_status") or {}).items():
            if key not in op or rank.get(val, 1) < rank.get(op[key], 1):
                op[key] = val
    summary = {
        "n_rows": len(merged_rows),
        "areas": sorted({str(r.get("area")) for r in merged_rows}),
        "layers": sorted({str(r.get("layer")) for r in merged_rows}),
        "cell_types": sorted({str(r.get("cell_type")) for r in merged_rows}),
    }
    return {
        **models[0].static,
        "n_contacts": int(models[0].static.get("n_contacts", 16)),
        "operator_status": op,
        "geometry": {**models[0].static.get("geometry", {}), "neuron_rows": merged_rows},
        "neuron_metadata": merged_rows,
        "neuron_metadata_summary": summary,
        "ensemble": ensemble,
    }


def ensemble_member_seed(ensemble_seed: int, member: int, n_members: int) -> int:
    """Derive member ``member``'s solo-equivalent seed from an ensemble seed.

    ``connect(*models)`` + ``simulate(seed=S)`` draws member ``m``'s unit-noise
    stream from ``PRNGKey(ensemble_member_seed(S, m, n))``. Running member ``m``
    alone with ``seed=ensemble_member_seed(S, m, n)`` therefore reproduces that
    member's slice of the ensemble trajectory exactly (plain edge_list path,
    no paradigm, no poisson_drive, cross-model edges zero). The derivation is
    a sha256 domain tag: deterministic, version-stable, no JAX dependency.
    """
    n = int(n_members)
    m = int(member)
    if n < 2:
        raise ValueError(f"n_members must be >= 2, got {n}")
    if not (0 <= m < n):
        raise ValueError(f"member must satisfy 0 <= member < {n}, got {m}")
    tag = f"jaxfne-ensemble-v1:{int(ensemble_seed)}:{m}:{n}".encode("utf-8")
    return int(hashlib.sha256(tag).hexdigest()[:8], 16) % 2_147_483_647


def ensemble_edge_ownership(model: "Model") -> dict[str, list[tuple[int, int]]]:
    """Edge-index ownership of a ``connect()`` ensemble (0.5.4 item 4).

    Returns ``{"member_ranges": [(lo, hi)] * n_models, "cross_ranges":
    [(lo, hi)] * n_cross_rules}`` over the merged ``edge_list``: member
    ``m``'s internal edges occupy its range, cross-model rule ``r``'s
    edges occupy its range in rule order. A ``plasticity_mask`` built
    from these ranges scopes HDP to the cross-area projection
    (``W_12(t)``, ``W_21(t)``) or freezes it, with the 0.5.3
    clamp/disable/replay semantics. Non-ensembles fail closed.
    """
    try:
        ens = model.cfg.metadata.get("ensemble")
    except (AttributeError, TypeError):
        # Narrow: only a missing/malformed metadata mapping reads as "no ensemble".
        ens = None
    if not isinstance(ens, dict):
        raise ValueError("ensemble_edge_ownership requires a connect() ensemble model")
    member_counts = ens.get("member_edge_counts")
    if not member_counts:
        raise ValueError(
            "ensemble metadata lacks member_edge_counts; "
            "reconnect the members with this jaxfne version"
        )
    member_ranges: list[tuple[int, int]] = []
    cursor = 0
    for c in member_counts:
        member_ranges.append((cursor, cursor + int(c)))
        cursor += int(c)
    n_edges = int(model.params["edge_list"].n_edges)
    md_circuit = model.cfg.metadata.get("circuit", {})
    rules = md_circuit.get("connections", []) if isinstance(md_circuit, dict) else []
    cross_ranges: list[tuple[int, int]] = []
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("scope") != "cross_model":
            continue
        n = int(rule.get("compiled_n_edges", 0) or 0)
        cross_ranges.append((cursor, cursor + n))
        cursor += n
    if cursor != n_edges:
        raise ValueError(
            f"ensemble edge ranges cover {cursor} edges but the edge_list carries {n_edges}"
        )
    return {"member_ranges": member_ranges, "cross_ranges": cross_ranges}


def connect(
    *models: "Model",
    edges: "Sequence[Mapping[str, Any]] | None" = None,
    namespace: "Sequence[str] | None" = None,
    layout: str = "offset_x",
    strict: bool = True,
    name: "str | None" = None,
) -> "Model":
    """Fuse two or more constructed :class:`Model` s into one ensemble Model.

    This is the model-to-model composition operator of the jaxfne grammar
    (``construct`` builds one model; ``connect`` joins several). The result is a
    normal ``Model``: ``simulate`` / ``tune`` / ``manifest`` / ``vis.*`` all
    work on it unchanged. The merge is purely structural and stays on the sparse
    edge_list backend: each member's neurons, per-neuron emitter parameters,
    positions, and recurrence are concatenated with index offsets, and optional
    cross-model edges are compiled from ``edges``. No simulation numerics of a
    member change; the math/physics layer stays valid and the biological claim is
    only ever as strong as the member configurations back.

    Parameters
    ----------
    *models:
        Two or more Models built by :func:`construct`. Each must use an
        ``IzhikevichParams`` emitter (the only family supported in this version).
    edges:
        Optional list of cross-model connection rules using the
        :meth:`Configuration.connections` selector grammar, extended with a
        ``"model"`` key (integer member index). Example::

            edges=[dict(source={"model": 0, "area": "V1", "cell_type": "E",
                                "layers": ["L2/3"]},
                        target={"model": 1, "area": "V2", "layers": ["L4"]},
                        probability=0.1, weight=0.5, sign="excitatory")]

        ``probability`` / ``weight`` / ``sign`` behave exactly as in
        :func:`_compile_connection_rules`. Selectors match members' original
        (pre-``namespace``) area labels, so a rule reads the same whether or not
        ``namespace`` is set.
    namespace:
        Optional per-model area prefix (one string per model), e.g.
        ``("A", "B")``. Areas become ``"A/V1"``, ``"B/V1"`` in the merged neuron
        table so two members sharing an area name don't collide. Without it, an
        area-label collision across members raises (``strict=True``).
    layout:
        ``"offset_x"`` (default) translates each member along x so columns are
        spatially distinct for field projection (depth/z preserved). ``"keep"``
        leaves member coordinates untouched.
    strict:
        When True, mismatched ``dt_ms`` / dtype / ``n_contacts`` or an
        un-namespaced area collision raise. When False they warn and coerce
        (take the first member's value).
    name:
        Optional label recorded in ``metadata["ensemble"]["name"]``.

    Returns
    -------
    Model
        The ensemble model. Recurrence lives entirely in ``params["edge_list"]``
        (member-internal edges, offset, plus cross-model edges); ``emitter.W`` is
        the ``(0, 0)`` placeholder, so the edge_list backend is auto-selected.
    """
    import numpy as np

    emitters = _connect_validate_models(models)
    jdtype = _connect_reconcile_runtime(models, emitters, strict)

    counts = [int(em.n_neurons) for em in emitters]
    offsets = np.cumsum([0, *counts])[:-1]
    n_total = int(sum(counts))
    member_edge_counts = [int(_model_edge_list(m, jdtype).n_edges) for m in models]

    ns, tables = _connect_resolve_namespace(models, namespace, strict)
    merged_emitter = _connect_merge_emitter(emitters, jdtype)
    sign_cat = merged_emitter.sign
    merged_edges = _connect_merge_edges(models, offsets, jdtype)
    merged_positions = _connect_merge_positions(models, layout, jdtype)
    merged_rows, orig_area, layer_lab, cell_lab, model_labels = _connect_merge_neuron_metadata(
        tables, ns, counts
    )

    cross_el, cross_counts = _connect_compile_cross_edges(
        edges,
        models,
        orig_area,
        layer_lab,
        cell_lab,
        sign_cat,
        n_total,
        jdtype,
        model_labels,
        dt_ms=_connect_member_dt_ms(models),
    )
    if cross_el is not None:
        merged_edges = _concat_edge_lists(merged_edges, cross_el)

    cfg2 = _connect_merge_cfg(
        models, ns, name, layout, counts, n_total, edges, cross_counts, member_edge_counts
    )
    merged_static = _connect_merge_static(models, merged_rows, strict, cfg2.metadata["ensemble"])

    # T-24: no stored input-source record; Model.x_sources derives the
    # constant entries at access from the merged drive + namespaced rows.
    merged_params = {
        "emitter": merged_emitter,
        "positions": merged_positions,
        "edge_list": merged_edges,
    }
    # P-066: members carry mm z plus their height, or neither. Mixing them would put
    # relative and mm depth in one position array, so refuse it.
    has_height = [m.params.get("column_height_mm") is not None for m in models]
    if any(has_height):
        if not all(has_height):
            raise ValueError("connect: refusing to merge laminar (mm z) and non-laminar member models")
        heights = {float(m.params["column_height_mm"]) for m in models}
        if len(heights) > 1:
            raise ValueError(f"connect: member models declare different column_height_mm {sorted(heights)}")
        merged_params["column_height_mm"] = heights.pop()
    return Model(cfg=cfg2, params=merged_params, static=merged_static)
