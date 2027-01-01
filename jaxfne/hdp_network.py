"""Generic, size-agnostic builder for TFNE-Izhikevich+HDP laminar columns.

Single reusable network maker for any neuron count. No function here is
named after a specific N -- structural size, layer geometry, cell-type
mix, drive correction, layer-size scaling, and HDP gains are all config
fields on `HDPColumnConfig`, analogous to a torch `nn.Module` taking
`in_channels`/`out_channels` etc. as constructor args rather than being
redefined per width. This consolidates the near-duplicate `build_model`/
`apply_drive_correction` pairs previously copy-pasted across
`scripts/hdp_1000_laminar_column_boosted.py` and
`scripts/hdp_100_stability_sweep.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional

import jax.numpy as jnp
import numpy as np

import jaxfne as jtfne

LAYERS_DEFAULT = ["L1", "L2", "L3", "L4", "L5", "L6"]

# Canonical z-bands (width prop. to neuron count): 100,250,200,100,200,150.
ZBANDS_DEFAULT = {
    "L1": (0.00, 0.10), "L2": (0.10, 0.35), "L3": (0.35, 0.55),
    "L4": (0.55, 0.65), "L5": (0.65, 0.85), "L6": (0.85, 1.00),
}

# HDP-lane default PV-peak-at-L4-only cell-type mix (E:I gradient deep->E,
# superficial->I; see project memory `canonical-cortical-column-template`).
# P-029: this is NOT builders.CANONICAL_LAYER_CELL_TYPE_FRACTIONS (the
# qualitative builder scaffold, quantitative_cell_fraction=false). This table
# is the HDP lane's own default, re-derived and verified STATIONARY over 20 s
# at N=250, K_HDP=0 (see below); unifying the numbers would void that receipt.
HDP_LAYER_CELL_TYPE_FRAC_DEFAULT = {
    "L1": {"E": 0.50, "PV": 0.00, "SST": 0.15, "VIP": 0.35},
    "L2": {"E": 0.65, "PV": 0.20, "SST": 0.10, "VIP": 0.05},
    "L3": {"E": 0.80, "PV": 0.08, "SST": 0.08, "VIP": 0.04},
    "L4": {"E": 0.75, "PV": 0.18, "SST": 0.04, "VIP": 0.03},
    "L5": {"E": 0.88, "PV": 0.06, "SST": 0.04, "VIP": 0.02},
    "L6": {"E": 0.90, "PV": 0.05, "SST": 0.03, "VIP": 0.02},
}

BASE_DRIVE_BY_CELL_TYPE_DEFAULT = {"E": 4.0, "PV": 4.0, "SST": 4.0, "VIP": 4.0}

# Re-derived (N=250, see scripts/hdp_100_stability_sweep.py docstring) and
# verified STATIONARY over 20s at K_HDP=0 -- the prerequisite fixed point
# any HDP plasticity setting is layered on top of. Caveat: a drive
# correction found at one N is a starting point, not guaranteed to hold
# exactly at every N -- re-verify stationarity before trusting a new size.
DRIVE_CORRECTION_BY_CELL_TYPE_DEFAULT = {
    "E": 1.0, "PV": 0.8757734374999999, "SST": 0.06492187500000002, "VIP": 5.7509375,
}

# RE-VERIFIED 2026-07-01 (F-017/F-019 resolved): K_ctrl=5.0 below was already
# the declared value, but K_ctrl was DEAD CODE until this pass -- computed and
# never used in dH/dt, so this preset had ZERO active restoring force despite
# looking configured. Root cause: rho_passive/H^2 is >=0 everywhere and cannot
# pull H back down from above H*=1 (confirmed via the full rho_passive sweep,
# scripts/hdp_v2_rho_sweep.py: 0/75 candidates passed). K_ctrl*(1-H) is a real
# two-sided restoring term, now live in jaxfne/emitters.py. Re-verified at the
# full 20s/5-seed gate with K_ctrl actually active: H_mean=1.0020+-0.0000,
# H_std=0.0002 (tighter at 20s than at a 5s smoke check -- genuine convergence,
# not slow drift), rate~10.8Hz, all 5 seeds pass. tau_0_ms multiplies the
# per-neuron size**3 term (cube law: size=2.0 -> 8x tau_0_ms, larger neurons
# adapt slower).
DEFAULT_HDP = dict(
    K_HDP=0.01,
    tau_0_ms=200.0,
    K_ctrl=5.0,
    rho_passive=0.0,
    barrier_c=0.01,
    barrier_d=0.01,
)
# NOTE (external review 2026-07-14): barrier_c==barrier_d==0.01 gives a 1:1
# ratio, not the 100:1 ratio emitters.py's own docstring says is required for
# the barrier potential's minimum to coincide with H*=1
# (barrier_d/barrier_c=((H_max-1)/(1-H_min))**2=100 at H_min=0.1/H_max=10.0).
# Left as-is: this preset's verified dynamics keep H tightly pinned near
# H*=1 via K_ctrl (see the block above), so H rarely nears either boundary
# and the barrier asymmetry is dormant in practice, not exercised. Re-tune
# barrier_d before relying on barrier repulsion near a boundary.
#
# NOTE (found 2026-07-14): DEFAULT_HDP ships K_w_ctrl=0.0 (no weight-magnitude
# restoring term -- see K_w_ctrl below). This preset's own verification runs
# never exceeded the trial lengths already on record; an 80s continuous run
# on a separate, custom 20-neuron all-to-all topology (not one of this
# module's named presets) showed |w|_mean growing monotonically with no
# asymptote over that window. K_w_ctrl=0.0 is unbounded-safe only at the
# trial lengths this preset has actually been verified at -- for a new
# long-horizon or custom-topology caller building directly on DEFAULT_HDP,
# sweep K_w_ctrl for that topology rather than assuming 0.0 (this preset's
# default) or 0.001 (DEFAULT_HDP_V1_PFC_AAAB's value, tuned for a different
# topology and confirmed to over-correct here) is safe by default.

BASE_HDP_KWARGS_DEFAULT = dict(
    H_min=0.1, H_max=10.0,
    alpha=0.01, beta=0.0, gamma=0.0, delta=0.0, C_spike=0.0,
    barrier_eps=1.0e-3, w_floor=0.01, w_ceiling=10.0, H_boost_gain=4.0,
)

# Faster, less-overdamped H dynamics: DEFAULT_HDP's tau_0_ms=200 combined
# with size**3 scaling (E size=5 -> tau_i=25000ms) makes H_i nearly static
# (H_std~0.0006), which in turn keeps every neuron's spiking near-regular
# ("ECG-like") -- low population-level rate variance even though overall
# rate is in-band. This profile trades that overdamping for faster H
# integration (tau_0_ms=5, 40x faster) plus a rate-drain term (gamma>0,
# previously 0.0) so H genuinely responds to each neuron's own activity
# instead of being pinned by K_ctrl alone.
#
# Second-pass refinement (gamma/alpha/K_ctrl re-swept around the first
# candidate, N=500, 2000ms, drive_scale=1.2x BASE_DRIVE_BY_CELL_TYPE_DEFAULT):
# raising gamma from 0.3 to 0.5 tightened BOTH tails (the rate-drain term
# is rate-bounded, not weight-multiplicative, so it doesn't amplify the
# H>1 weight-growth feedback loop the way alpha does); gamma>=0.55 hits a
# stability cliff (weight runaway, H pinned to the H_max clamp) at every
# K_ctrl/alpha tried. Lowering alpha from 0.07 to 0.05 at gamma=0.5 then
# tightened the upper tail further (alpha>=0.08 also hits the same
# runaway cliff). The lower tail (~0.95) did not move further down across
# the K_ctrl range tried (0.08-0.15) -- it appears structurally bottlenecked
# by E neurons' large tau_i (tau_0_ms*size**3, size=5 for E) keeping the
# majority population's H sluggish, not by these three gains. Verified
# 5-seed stable (N=500, 2000ms): rate=12.6Hz, H=1.028+-0.023 in
# [0.953,1.227] (vs the first-pass [0.96,1.47]), rate_std~6.0Hz (vs 0.99Hz
# at DEFAULT_HDP), kappa~0.044 (still async-irregular). Tighter and more
# symmetric than the first pass but still does not reach the requested
# [0.8,1.2] floor -- treat as the current best candidate, not a finished/
# frozen point like DEFAULT_HDP.
# Note (0.4.7 HDP v2 blocking F-017): K_ctrl=0.15 remains active; rho_passive abandoned.
# 0.5.5 re-measure (scripts/measure_hdp_presets.py, per-neuron means over the last
# 1 s, no layer size inflation): rate 12.6 Hz, H 1.016+-0.017 in [0.986,1.077],
# kappa 0.032 on 0.5 ms bins; the H statistic of the figures above is unrecorded.
DEFAULT_HDP_DESYNC = dict(
    K_HDP=0.01,
    tau_0_ms=5.0,
    K_ctrl=0.15,
    rho_passive=0.0,
    barrier_c=0.01,
    barrier_d=0.01,
    alpha=0.05,
    gamma=0.5,
    C_spike=0.0,
)

# K_HDP/K_w_ctrl overrides layered on DEFAULT_HDP_DESYNC for the V1-PFC
# continuous AAAB adaptation paradigm (scripts/v1_pfc_continuous_aaab_smoke_test.py).
# K_HDP dialed DOWN from DEFAULT_HDP_DESYNC's 0.01 to 0.003 -- retained as a
# conservative default even after the K_w_ctrl fix below, since 0.003 was
# independently verified stable and adaptation is already clearly visible at
# this gain; K_HDP=0.01 is also stable now (verified), but 0.003 is kept as
# the shipped default rather than re-tuning upward without a dedicated reason
# to. K_w_ctrl=0.001 is the weight-magnitude two-sided restoring term added
# 2026-07-04 to jaxfne/emitters.py::simulate_edge_recurrent_izhikevich_hdp
# (mirrors K_ctrl's own form for H, applied one level down to wmag) --
# verified directly on this exact topology: fully stabilizes 20 chained
# trials with weight carryover even at the previously-unstable K_HDP=0.01 (w
# stays at its ~0.071-0.075 baseline magnitude throughout; without K_w_ctrl
# the same K_HDP=0.01 config runs away by trial 15).
DEFAULT_HDP_V1_PFC_AAAB = dict(
    DEFAULT_HDP_DESYNC,
    K_HDP=0.003,
    K_w_ctrl=0.001,
)


def v1_pfc_aaab_hdp_params() -> dict:
    """Full HDP kwargs for the V1-PFC continuous AAAB paradigm.

    BASE_HDP_KWARGS_DEFAULT (H_min/H_max/barrier/w-clamp scaffold) folded
    with DEFAULT_HDP_V1_PFC_AAAB (K_HDP=0.003, K_w_ctrl=0.001, tau_0_ms=5,
    K_ctrl=0.15, alpha=0.05, gamma=0.5 -- DEFAULT_HDP_DESYNC's "responsive H"
    profile), plus cube-law per-cell-type size scaling from
    jaxfne.emitters.DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE (E=5 -> tau_i =
    tau_0_ms * 5**3, so E adapts far slower than interneurons). This is the
    single source of truth for this paradigm's HDP config -- replaces the
    inline dict assembly previously duplicated in
    scripts/v1_pfc_continuous_aaab_smoke_test.py's own build_hdp_params().
    """
    from .emitters import DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE

    hp = dict(BASE_HDP_KWARGS_DEFAULT)
    hp.update(DEFAULT_HDP_V1_PFC_AAAB)
    hp["size_scale_by_cell_type"] = dict(DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE)
    return hp


# Drive scale paired with DEFAULT_HDP_DESYNC: x1.2 on
# BASE_DRIVE_BY_CELL_TYPE_DEFAULT raises overall rate from ~7.3Hz to
# ~12.6Hz while keeping H pinned (H_mean=1.001) at DEFAULT_HDP -- found by
# sweeping drive_scale in {1.0,1.2,1.4,...} and picking the point with the
# best variance/rate tradeoff before H itself was made faster.
DRIVE_SCALE_DESYNC = 1.2

# Deep-layer size inflation, per user spec: makes deep layers appear
# visually less dense and (via tau_i = tau_0_ms * size_i**3 in
# jaxfne.emitters) makes deep-layer H integrate slower. Multiplies
# whatever cell-type size the neuron already has; 1.0 = no change.
LAYER_SIZE_SCALE_DEFAULT = {
    "L1": 1.0, "L2": 1.0, "L3": 1.0, "L4": 1.0, "L5": 1.5, "L6": 2.0,
}


@dataclass
class HDPColumnConfig:
    """Fully-flexible spec for a TFNE-Izhikevich+HDP laminar column.

    `n_neurons` is just a field, not part of any function/file name --
    the same builder produces a 100-neuron smoke test or a 10000-neuron
    production run from the same code path.
    """

    n_neurons: int
    duration_ms: float
    dt_ms: float = 0.5
    seed: int = 0
    areas: list[str] = field(default_factory=lambda: ["V1"])
    layers: list[str] = field(default_factory=lambda: list(LAYERS_DEFAULT))
    layer_fractions: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(ZBANDS_DEFAULT))
    layer_cell_type_frac: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in HDP_LAYER_CELL_TYPE_FRAC_DEFAULT.items()})
    # F-023: Optional[...] = None is a real passthrough sentinel, NOT the same
    # as BASE_DRIVE_BY_CELL_TYPE_DEFAULT. None means "do not pass
    # baseline_drive_by_cell_type to laminar_cortex_config at all -- let the
    # izhikevich emitter's own per-cell-type preset drive apply"
    # (E=5.0/PV=3.0/SST=3.5/VIP=3.0, jaxfne/emitters.py IZHIKEVICH_PRESETS).
    # Existing callers that relied on the old always-4.0-for-all dataclass
    # default must now pass base_drive_by_cell_type=dict(BASE_DRIVE_BY_CELL_TYPE_DEFAULT)
    # explicitly to preserve their prior behavior -- see skills/FRICTIONS_STACK.md F-023.
    base_drive_by_cell_type: "Optional[Mapping[str, float]]" = None
    drive_correction_by_cell_type: Mapping[str, float] = field(
        default_factory=lambda: dict(DRIVE_CORRECTION_BY_CELL_TYPE_DEFAULT))
    layer_size_scale: "Mapping[str, float] | None" = field(
        default_factory=lambda: dict(LAYER_SIZE_SCALE_DEFAULT))
    probe_name: str = "hdp_column_probe"


def build_model(cfg: HDPColumnConfig) -> "jtfne.core.Model":
    """Construct an HDP-ready laminar column Model from `cfg`. The single
    network maker -- vary `cfg.n_neurons` (or any other field) to scale up
    or down; never copy this function to add a new size.

    `cfg.base_drive_by_cell_type is None` (F-023 passthrough sentinel) is
    forwarded as "don't pass baseline_drive_by_cell_type at all" so
    `laminar_cortex_config`'s own None-fallthrough (emitter preset drive)
    runs unchanged -- NOT the same as passing an explicit 4.0-for-all dict.
    """
    laminar_kwargs: dict[str, Any] = dict(
        areas=cfg.areas, layers=cfg.layers, n=cfg.n_neurons,
        duration_ms=cfg.duration_ms, dt_ms=cfg.dt_ms, seed=cfg.seed,
        emitter="izhikevich",
    )
    if cfg.base_drive_by_cell_type is not None:
        laminar_kwargs["baseline_drive_by_cell_type"] = dict(cfg.base_drive_by_cell_type)
    builder = (
        jtfne.laminar_cortex_config(**laminar_kwargs)
        .layer_fractions(layer_fractions=dict(cfg.layer_fractions))
        .area_layer_cell_types(cfg.areas[0], {k: dict(v) for k, v in cfg.layer_cell_type_frac.items()})
        .field(domain="laminar_column", conductivity="proxy",
               boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name=cfg.probe_name, modes=["spikes", "V_m"])
    )
    return jtfne.construct(builder)


def apply_drive_correction(
    model: "jtfne.core.Model",
    cfg: HDPColumnConfig,
    mode: Literal["multiplicative", "absolute"] = "multiplicative",
) -> "jtfne.core.Model":
    """Per-cell-type drive correction, applied post-hoc via
    with_emitter_parameters (no rebuild needed).

    mode="multiplicative" (default, preserves prior behavior of every
    existing caller): `corrected = existing_drive_on_model * factor`, i.e.
    scales whatever drive the model already has (preset or explicit).

    mode="absolute" (F-023): `corrected = cfg.base_drive_by_cell_type[ct] *
    cfg.drive_correction_by_cell_type[ct]`, ignoring the model's existing
    drive entirely. Use this for callers that compute a fully-explicit
    override (e.g. scripts/hdp_1000_neuronal_tensor_column.py's local
    apply_drive_correction) -- forcing them through "multiplicative" would
    silently compute a different final drive whenever the model's
    pre-correction drive differs from cfg.base_drive_by_cell_type (e.g. a
    tensor-first construct() path using emitter presets rather than an
    explicit baseline). Requires cfg.base_drive_by_cell_type to be set
    (not the None passthrough sentinel).
    """
    labels = np.asarray(model.params["emitter"].labels)
    base_drive = np.asarray(model.params["emitter"].drive)
    corrected = base_drive.copy()
    if mode == "multiplicative":
        for ct, factor in cfg.drive_correction_by_cell_type.items():
            corrected[labels == ct] = base_drive[labels == ct] * factor
    elif mode == "absolute":
        if cfg.base_drive_by_cell_type is None:
            raise ValueError(
                "apply_drive_correction(mode='absolute') requires "
                "cfg.base_drive_by_cell_type to be an explicit dict, not the "
                "None passthrough sentinel -- there is no explicit base drive "
                "to multiply by the correction factor."
            )
        for ct, factor in cfg.drive_correction_by_cell_type.items():
            if ct not in cfg.base_drive_by_cell_type:
                continue
            corrected[labels == ct] = cfg.base_drive_by_cell_type[ct] * factor
    else:
        raise ValueError(f"Unknown mode: {mode!r}. Choose 'multiplicative' or 'absolute'.")
    return model.with_emitter_parameters(drive_per_neuron=jnp.asarray(corrected))


def layer_size_scale_override(model: "jtfne.core.Model", cfg: HDPColumnConfig) -> "np.ndarray | None":
    """Per-neuron size array combining the kernel's existing per-cell-type
    size table (jaxfne.emitters.DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE) with
    `cfg.layer_size_scale` (a per-layer multiplier, e.g. deep layers
    inflated to read less dense and integrate H more slowly via
    tau_i = tau_0_ms * size_i**3). Returns None if cfg.layer_size_scale is
    unset, so callers can pass it straight through to
    `simulate_edge_recurrent_izhikevich_hdp(size_scale_override=...)`.
    """
    if not cfg.layer_size_scale:
        return None
    from jaxfne.emitters import DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE

    rows = model.neuron_table()
    out = np.empty(len(rows), dtype=np.float32)
    for i, row in enumerate(rows):
        base = DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE.get(row["cell_type"], 1.0)
        layer_mult = cfg.layer_size_scale.get(row["layer"], 1.0)
        out[i] = base * layer_mult
    return out


def run(
    model: "jtfne.core.Model",
    cfg: HDPColumnConfig,
    duration_ms: float,
    seed: int,
    hdp_kwargs: "Mapping[str, Any] | None" = None,
    size_scale_override: "np.ndarray | None" = None,
):
    """Run simulate_edge_recurrent_izhikevich_hdp for `duration_ms` with the
    DEFAULT_HDP+BASE_HDP_KWARGS_DEFAULT defaults, overridable via `hdp_kwargs`."""
    import jax
    from jaxfne.emitters import simulate_edge_recurrent_izhikevich_hdp

    kw = dict(BASE_HDP_KWARGS_DEFAULT)
    kw.update(DEFAULT_HDP)
    if hdp_kwargs:
        kw.update(hdp_kwargs)
    # 0.5.3 item 5: control-path validation (item-7b helper) -- unknown keys
    # fail closed here, not as a bare TypeError from inside the kernel.
    from .hdp_rule import reject_unknown_hdp_kwargs

    reject_unknown_hdp_kwargs(kw, kernel="hdp")
    if "hdp_rule_params" in kw:
        raise ValueError(
            "hdp_network.run forwards to simulate_edge_recurrent_izhikevich_hdp, "
            "which does not accept 'hdp_rule_params'; use "
            "simulate_edge_recurrent_izhikevich_hdp_registered or jaxfne.simulate"
        )
    from ._signals import _n_steps_from_grid

    n_steps = _n_steps_from_grid(duration_ms, cfg.dt_ms, owner="hdp run")
    key = jax.random.PRNGKey(seed)
    voltages, spikes, sources, diagnostics = simulate_edge_recurrent_izhikevich_hdp(
        model.params["emitter"], model.params["edge_list"], n_steps, cfg.dt_ms, key,
        size_scale_override=size_scale_override,
        **kw,
    )
    return {"voltages": voltages, "spikes": spikes, "sources": sources,
            "diagnostics": diagnostics, "n_steps": n_steps, "hdp_kwargs": kw}


# --- 0.5.3 item 5: plasticity controls (enable / disable / clamp) -----------
#
# Declarative per-rule and per-projection controls over HDP weight dynamics.
# The K_HDP=0 null is the template: disabling zeroes the weight-drive gains
# (legacy: K_HDP and K_w_ctrl together -- K_HDP=0 alone leaves the K_w_ctrl
# restoring term live) or freezes edges via ``plasticity_mask``. Clamp holds
# W exactly: the projection's weights are pinned (see
# :func:`pin_projection_weights`) and its mask entries are 0, so the kernel
# carries w_next = w with no float ops on those edges. H dynamics are never
# frozen by these controls (H != W separation).

PLASTICITY_CONTROL_MODES = ("enable", "disable", "clamp")
_LEGACY_HDP_RULES = ("signed_linear", "signed_quadratic", "hebbian_product")


def projection_mask(n_edges: int, include=None, *, values=None) -> "np.ndarray":
    """Canonical per-edge boolean mask for one projection (True = plastic).

    Exactly one of ``include`` / ``values``: ``include`` is a sequence of
    plastic edge indices; ``values`` is a 0/1 array-like of length
    ``n_edges``. The split keeps 0/1 arrays unambiguous (they are masks,
    never index sets). Returns ``bool`` of shape ``(n_edges,)``; out of
    range, wrong length, non-1D, or non-finite input raises (H5).
    """
    n = int(n_edges)
    if (include is None) == (values is None):
        raise ValueError("projection_mask needs exactly one of include / values")
    if values is not None:
        arr = np.asarray(values, dtype=float)
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(
                f"projection values must have shape ({n},), got {arr.shape}"
            )
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("projection values must be finite (got NaN/inf)")
        return arr > 0.5
    raw_idx = np.asarray(include)
    if raw_idx.ndim != 1:
        raise ValueError(f"projection include must be 1-D, got shape {raw_idx.shape}")
    if raw_idx.size == 0:
        if raw_idx.dtype == np.bool_:
            raise ValueError(
                f"projection include must have integer dtype, got {raw_idx.dtype}"
            )
        return np.zeros(n, dtype=bool)
    if not np.issubdtype(raw_idx.dtype, np.integer):
        raise ValueError(
            f"projection include must have integer dtype, got {raw_idx.dtype}"
        )
    idx = raw_idx.astype(np.int64, copy=False)
    if bool((idx < 0).any()) or bool((idx >= n).any()):
        raise ValueError(f"projection indices out of range for n_edges={n}")
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


def _validated_mask(mask) -> "np.ndarray":
    arr = np.asarray(mask, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"plasticity_mask must be 1-D, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("plasticity_mask must be finite (got NaN/inf)")
    return (arr > 0.5).astype(float)


def enable_plasticity(hdp_kwargs: "Mapping[str, Any]") -> dict:
    """Return validated plastic kwargs (fail closed on typos, item 7b).

    A stale ``plasticity_mask`` contradicts ``enable`` and raises: enable
    means every edge plastic, so a mask can only come from a disable/clamp
    that was not cleared.
    """
    from .hdp_rule import reject_unknown_hdp_kwargs

    kw = dict(hdp_kwargs)
    if "plasticity_mask" in kw:
        raise ValueError(
            "enable_plasticity contradicts a present plasticity_mask; clear "
            "the mask or use disable_plasticity with an all-plastic mask"
        )
    reject_unknown_hdp_kwargs(kw, kernel="hdp")
    return kw


def disable_plasticity(
    hdp_kwargs: "Mapping[str, Any]", *, mask=None
) -> dict:
    """Freeze weights: globally (gain zeroing, the K_HDP=0 template) or one
    projection (mask; gains kept so the rest stays plastic).

    Global disable zeroes ``K_HDP`` and ``K_w_ctrl`` together for legacy
    rules. For a registered rule it zeroes the ``k_w`` coefficient; rules
    without a ``k_w`` default cannot be globally disabled this way and
    raise, directing the caller to an explicit all-zero mask. With ``mask``,
    the mask is attached (validated 1-D finite; length checked by the
    kernel) and gains are untouched.
    """
    from .hdp_rule import get_hdp_rule, reject_unknown_hdp_kwargs

    kw = dict(hdp_kwargs)
    reject_unknown_hdp_kwargs(
        {k: v for k, v in kw.items() if k != "plasticity_mask"}, kernel="hdp"
    )
    if mask is None:
        kw.pop("plasticity_mask", None)
        rule = kw.get("hdp_rule")
        if rule is not None and rule not in _LEGACY_HDP_RULES:
            try:
                descriptor, _ = get_hdp_rule(str(rule))
            except ValueError:
                raise ValueError(
                    f"disable_plasticity: unknown hdp_rule {rule!r}; expected one of "
                    f"{list(_LEGACY_HDP_RULES)} or a registered rule"
                ) from None
            if "k_w" not in descriptor.default_params:
                raise ValueError(
                    f"disable_plasticity: registered rule {rule!r} has no "
                    "'k_w' coefficient; pass an explicit all-zero mask"
                )
            rp = dict(kw.get("hdp_rule_params") or {})
            rp["k_w"] = 0.0
            kw["hdp_rule_params"] = rp
            return kw
        kw["K_HDP"] = 0.0
        kw["K_w_ctrl"] = 0.0
        return kw
    kw["plasticity_mask"] = _validated_mask(mask)
    return kw


def clamp_plasticity(
    hdp_kwargs: "Mapping[str, Any]", *, mask, value: float
) -> dict:
    """Clamp one projection: attach its freeze mask (gains untouched, so the
    rest of the network stays plastic). Pair with
    :func:`pin_projection_weights` for the pinned ``w0``: clamp holds W
    exactly at the pinned value. Non-finite ``value`` raises (H5).
    """
    from .hdp_rule import reject_unknown_hdp_kwargs

    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"clamp value must be a finite float, got {value!r}"
        ) from None
    if not np.isfinite(v):
        raise ValueError(f"clamp value must be a finite float, got {value!r}")
    kw = dict(hdp_kwargs)
    reject_unknown_hdp_kwargs(
        {k: v_ for k, v_ in kw.items() if k != "plasticity_mask"}, kernel="hdp"
    )
    kw["plasticity_mask"] = _validated_mask(mask)
    return kw


def pin_projection_weights(weights, mask, value: float):
    """Return weights with the clamped projection pinned to ``value``.

    Takes the SAME mask object as :func:`clamp_plasticity` (True = plastic):
    the frozen entries (mask False) are set to ``value``. Length mismatch
    or non-finite value raises. Use the result as the clamped run's initial
    weights (edge ``weight`` or ``Model.with_hdp_initial_state(w0=...)``);
    the mask then holds them exactly.
    """
    import jax.numpy as jnp

    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"clamp value must be a finite float, got {value!r}"
        ) from None
    if not np.isfinite(v):
        raise ValueError(f"clamp value must be a finite float, got {value!r}")
    w = jnp.asarray(weights)
    m_raw = np.asarray(mask, dtype=float)
    if w.ndim != 1 or m_raw.ndim != 1 or w.shape[0] != m_raw.shape[0]:
        raise ValueError(
            f"weights {w.shape} and mask {m_raw.shape} must both be 1-D with equal length"
        )
    if not bool(np.all(np.isfinite(m_raw))):
        raise ValueError("mask must be finite (got NaN/inf)")
    m = m_raw > 0.5
    return w.at[~m].set(v)
