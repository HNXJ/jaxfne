"""Emitter kernels for :mod:`jaxfne`.

Docs: ``docs/reference/api/model/emitters.md`` (https://jaxfne.readthedocs.io/en/latest/reference/api/model/emitters/):
update that page when this module's public API changes.

The current implementation is a small E/I/G-like Izhikevich scaffold.  It is a
reduced emitter: its native drive is **not** a physical current in amperes unless
an explicit calibration bridge is supplied later.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as dataclass_replace
from functools import lru_cache, partial
from typing import Any, Literal, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ._hdp_adaptive import (
    INTERNAL_HDP_RULE_POPULATION,
    PopulationRestoringLayout,
    ThetaChannelSpec,
    bind_theta_to_plant,
    expected_h_shape as _expected_h_shape,
    initial_theta_vector,
    parse_population_restoring_layout,
    population_rate_error,
    population_restoring_derivatives,
    resolve_h_state_locality,
    theta_bounds,
)
from ._noise_blocks import NoiseChain, as_noise_input, scan_with_noise, validate_scan_unroll
from ._runtime_config import is_real_scalar, refuse_float64_without_x64
from .presets import CELL_TYPE_SIGN, DEFAULT_SPIKE_IMPULSE_GAIN
from .validation import _holds_tracer


def _source_proxy_from_components(
    current_native: jax.Array,
    spikes: jax.Array,
    source_scale: jax.Array,
    *,
    dtype: Any,
) -> jax.Array:
    """Compose the canonical relative source from its declared components.

    ``current_native`` already contains the drive, recurrent synaptic, and
    stochastic-current terms for the active emitter path.  The spike impulse is
    added exactly once at this boundary, using the canonical gain owned by
    :mod:`jaxfne.presets`.
    """
    spike_gain = jnp.asarray(DEFAULT_SPIKE_IMPULSE_GAIN, dtype=dtype)
    return source_scale * (current_native + spike_gain * spikes)


# Reference step (ms) at which ``noise_scale`` is defined. The per-step unit
# Gaussian draw is scaled so the per-ms noise variance is dt-invariant.
DT_REF_MS = 0.5

# Realized Izhikevich update orders on the dense kernel. ``default`` is the
# historical path (post-update threshold test, ``weights @ prev_spikes``);
# ``net_m`` is the paper's net.m order (threshold test on the v left by the
# previous step, within-step ``weights @ fired``, two 0.5 ms v half-steps and
# one u step per 1 ms step).
IZHIKEVICH_UPDATE_ORDERS = ("default", "net_m")


def _require_net_m_zero_noise(noise_scale: "jax.Array | float | None") -> None:
    """Fail closed unless ``noise_scale`` is explicitly zero for ``net_m``.

    The net.m order realizes the paper's noise-free thal drive
    (``I = thal[t] + S @ fired``); ``None`` would silently apply the 0.5
    default noise and any nonzero value would diverge from the oracle.
    """
    if noise_scale is None:
        raise ValueError(
            "update_order='net_m' realizes the paper's noise-free thal drive "
            "(I = thal[t] + S @ fired); pass noise_scale=0.0 explicitly "
            "(None would apply the 0.5 default noise)"
        )
    try:
        host = np.asarray(noise_scale)
    except Exception:
        raise ValueError(
            "update_order='net_m' requires a concrete noise_scale=0.0 "
            "(zero cannot be verified under trace)"
        )
    if not bool(np.all(host == 0)):
        raise ValueError(
            "update_order='net_m' realizes the paper's noise-free thal drive; "
            f"got nonzero noise_scale={noise_scale!r}"
        )


def _noise_coef(
    noise_scale: "jax.Array | float | None", dt_ms: float, dtype: Any
) -> jax.Array:
    """Realize the dt-invariant stochastic-current coefficient.

    ``noise_scale`` carries the coefficient at ``DT_REF_MS``; the realized
    value is scaled by ``sqrt(DT_REF_MS / dt_ms)``. At ``dt_ms == DT_REF_MS``
    the unscaled value is returned exactly (bit-identical to the historical
    behavior).
    """
    base = (
        jnp.asarray(0.5, dtype=dtype)
        if noise_scale is None
        else jnp.asarray(noise_scale, dtype=dtype)
    )
    try:
        dt_host = np.asarray(dt_ms, dtype=np.dtype(base.dtype))  # realized dtype (x64 off: float32)
    except jax.errors.TracerArrayConversionError:
        dt = jnp.asarray(dt_ms, dtype=dtype)
        ref = jnp.asarray(DT_REF_MS, dtype=dtype)
        return jnp.where(dt == ref, base, base * jnp.sqrt(ref / dt))
    # Concrete dt: the factor sqrt(ref / dt) is computed on the host in the run dtype (IEEE,
    # correctly rounded). GPU eager sqrt is not (sqrt(5.0) was 1 ulp low), so eager and jitted
    # runs differed on GPU; on CPU the value is unchanged bit for bit.
    ref_host = np.asarray(DT_REF_MS, dtype=dt_host.dtype)
    if dt_host.ndim == 0 and dt_host == ref_host:
        return base
    # dt == ref entries get factor 1, so base * 1 keeps them exact (as the device jnp.where did).
    factor = np.where(dt_host == ref_host, np.ones_like(dt_host), np.sqrt(ref_host / dt_host))
    return base * jnp.asarray(factor, dtype=dtype)


# Canonical Izhikevich cell-type parameter defaults.
# Single source of truth for E/PV-like/SST-like/VIP-like reduced-model parameters.
# Labels "E", "PV", "SST", "VIP" denote reduced emitter classes (E-like, PV-like,
# SST-like, VIP-like): phenomenological Izhikevich presets that do not warrant
# literal transcriptomic/morphological identity.
IZHIKEVICH_CELL_TYPE_DEFAULTS: dict[str, dict[str, float]] = {
    "E": {"a": 0.02, "b": 0.20, "c": -65.0, "d": 8.0, "drive": 5.0, "sign": CELL_TYPE_SIGN["E"]},
    "PV": {"a": 0.10, "b": 0.20, "c": -65.0, "d": 2.0, "drive": 3.0, "sign": CELL_TYPE_SIGN["PV"]},
    "Inl": {"a": 0.10, "b": 0.20, "c": -65.0, "d": 2.0, "drive": 3.0, "sign": CELL_TYPE_SIGN["Inl"]},
    "SST": {"a": 0.05, "b": 0.25, "c": -65.0, "d": 2.0, "drive": 3.5, "sign": CELL_TYPE_SIGN["SST"]},
    "Ing": {"a": 0.05, "b": 0.25, "c": -65.0, "d": 2.0, "drive": 3.5, "sign": CELL_TYPE_SIGN["Ing"]},
    # VIP and I: Izhikevich 2004 class-1 excitable (figure1.m panel G), with that panel's
    # v equation 0.04 v^2 + 4.1 v + 108 (rheobase 2.25; P-054, Hamm 2026-11-02).
    "VIP": {"a": 0.02, "b": -0.10, "c": -55.0, "d": 6.0, "drive": 3.0, "sign": CELL_TYPE_SIGN["VIP"],
            "v_lin": 4.1, "v_const": 108.0},
    # "I" (generic Inhibitory) is a widely-used two-population E/I shorthand
    # across examples/, scripts/evidence_figures/, and tests/ -- explicit alias
    # to VIP's parameters (2026-07-13: this matches the exact values every
    # real "I" caller was already getting via a since-removed silent VIP
    # fallback in _get_cell_type_params; made explicit, not changed).
    "I": {"a": 0.02, "b": -0.10, "c": -55.0, "d": 6.0, "drive": 3.0, "sign": CELL_TYPE_SIGN["I"],
          "v_lin": 4.1, "v_const": 108.0},
}
# The standard v equation 0.04 v^2 + 5 v + 140 (Izhikevich 2003); a preset without
# v_lin/v_const uses it.
IZH_V_LIN_STANDARD = 5.0
IZH_V_CONST_STANDARD = 140.0


def _v_coef_lists(labels) -> "tuple[list[float], list[float]] | tuple[None, None]":
    """Per-cell (v_lin, v_const) from the presets; (None, None) when every cell is standard."""
    rows = [_get_cell_type_params(name) for name in labels]
    lin = [float(p.get("v_lin", IZH_V_LIN_STANDARD)) for p in rows]
    const = [float(p.get("v_const", IZH_V_CONST_STANDARD)) for p in rows]
    if all(x == IZH_V_LIN_STANDARD for x in lin) and all(x == IZH_V_CONST_STANDARD for x in const):
        return None, None
    return lin, const


def _get_cell_type_params(name: str) -> dict[str, float]:
    """Look up canonical Izhikevich parameters for a cell type.

    Raises ValueError on an unrecognized name rather than silently falling
    back to VIP parameters -- a typo'd cell-type key (e.g. "pv" instead of
    "PV") previously simulated silently as VIP with no warning.
    """
    if name in IZHIKEVICH_CELL_TYPE_DEFAULTS:
        return IZHIKEVICH_CELL_TYPE_DEFAULTS[name]
    raise ValueError(
        f"unknown Izhikevich cell type {name!r}; expected one of "
        f"{sorted(IZHIKEVICH_CELL_TYPE_DEFAULTS)}"
    )


@dataclass(frozen=True)
class ReceptorSpec:
    """Metadata declaration for a synaptic receptor. Not a biological kernel."""

    name: str
    receptor_index: int
    sign: int
    tau_ms: float
    reversal_mV: float | None
    source_calibration_status: str = "metadata_only_uncalibrated"
    claim_level: str = "computational_scaffold"


@dataclass(frozen=True)
class SynapseSpec:
    """Metadata declaration for a synapse. Not a biological kernel."""

    receptors: tuple[ReceptorSpec, ...]
    source_calibration_status: str = "metadata_only_uncalibrated"
    physical_amplitude_calibrated: bool = False


def standard_receptor_specs() -> dict[str, ReceptorSpec]:
    """Provide standard declarative receptor metadata. No biological claim."""
    return {
        "AMPA": ReceptorSpec(name="AMPA", receptor_index=0, sign=1, tau_ms=2.0, reversal_mV=0.0),
        "GABA_A": ReceptorSpec(
            name="GABA_A", receptor_index=1, sign=-1, tau_ms=5.0, reversal_mV=-80.0
        ),
        "NMDA": ReceptorSpec(name="NMDA", receptor_index=2, sign=1, tau_ms=100.0, reversal_mV=0.0),
        "GABA_B": ReceptorSpec(
            name="GABA_B", receptor_index=3, sign=-1, tau_ms=150.0, reversal_mV=-95.0
        ),
    }


@dataclass(frozen=True)
class IzhikevichParams:
    """Parameter container for a reduced Izhikevich population.

    Fields:
    - labels: tuple of reduced-class labels (E-like, PV-like, SST-like,
      VIP-like: stored as "E", "PV", "SST", "VIP"; no literal identity claim)
    - layer_labels: optional tuple of layer names (L1, L2/3, L4, L5, L6, etc)
    - v_lin, v_const: per-cell linear and constant coefficients of the v equation
      0.04 v^2 + v_lin v + v_const; None means the standard 5 and 140 for every cell
    """

    a: jax.Array
    b: jax.Array
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    sign: jax.Array
    W: jax.Array
    v0: jax.Array
    u0: jax.Array
    source_scale: jax.Array
    labels: tuple[str, ...]
    layer_labels: tuple[str, ...] | None = None
    source_calibration_status: str = "uncalibrated_izhikevich_native_current"
    v_lin: jax.Array | None = None
    v_const: jax.Array | None = None

    @property
    def n_neurons(self) -> int:
        """Documented public function `n_neurons`."""
        return int(self.v0.shape[0])


def _izhikevich_params_flatten(params):
    children = (
        params.a,
        params.b,
        params.c,
        params.d,
        params.drive,
        params.sign,
        params.W,
        params.v0,
        params.u0,
        params.source_scale,
        params.v_lin,
        params.v_const,
    )
    aux_data = {
        "labels": params.labels,
        "layer_labels": params.layer_labels,
        "source_calibration_status": params.source_calibration_status,
    }
    return children, aux_data


def _izhikevich_params_unflatten(aux_data, children):
    return IzhikevichParams(
        a=children[0],
        b=children[1],
        c=children[2],
        d=children[3],
        drive=children[4],
        sign=children[5],
        W=children[6],
        v0=children[7],
        u0=children[8],
        source_scale=children[9],
        labels=aux_data["labels"],
        layer_labels=aux_data["layer_labels"],
        source_calibration_status=aux_data["source_calibration_status"],
        v_lin=children[10],
        v_const=children[11],
    )


try:
    jax.tree_util.register_pytree_node(
        IzhikevichParams,
        _izhikevich_params_flatten,
        _izhikevich_params_unflatten,
    )
except ValueError:
    pass  # Already registered (re-import / notebook reload)


def _segment_sum(data, segment_ids, num_segments):
    """Compatibility wrapper for segment_sum across JAX versions."""
    return jax.ops.segment_sum(data, segment_ids, num_segments=num_segments)


def _v_coefs(params: IzhikevichParams, dtype: Any) -> tuple[Any, Any]:
    """The v-equation (v_lin, v_const) of ``params`` cast to ``dtype``; the standard floats when None."""
    if params.v_lin is None and params.v_const is None:
        return IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD
    if params.v_lin is None or params.v_const is None:
        raise ValueError("IzhikevichParams: v_lin and v_const must both be set or both be None")
    return params.v_lin.astype(dtype), params.v_const.astype(dtype)


def _barrier_with_identity_jvp(barrier):
    """``barrier`` on the primal with the identity as its derivative (a barrier moves no value)."""

    @jax.custom_jvp
    def wrapped(x):
        return barrier(x)

    @wrapped.defjvp
    def _jvp(primals, tangents):
        (x,), (t,) = primals, tangents
        return wrapped(x), t

    return wrapped


@lru_cache(maxsize=None)
def _select_optimization_barrier(barrier):
    """The barrier to use given ``jax.lax.optimization_barrier`` (None when the JAX in use lacks it).

    ``jax.lax.optimization_barrier`` is missing before JAX 0.4.33 and has no differentiation rule
    through 0.5.2. A missing barrier becomes the identity; one that cannot be differentiated is
    wrapped so that its derivative is the identity. A barrier that differentiates is used as it is.
    """
    if barrier is None:
        return lambda x: x
    try:
        jax.eval_shape(jax.grad(barrier), jax.ShapeDtypeStruct((), jnp.float32))
    except Exception:  # no differentiation rule: NotImplementedError, or TypeError on a stand-in
        return _barrier_with_identity_jvp(barrier)
    return barrier


def _optimization_barrier(x):
    return _select_optimization_barrier(getattr(jax.lax, "optimization_barrier", None))(x)


def _izhikevich_dv_du(v, u, current_native, a, b, h_k=1.0, vq=(IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)):
    """Izhikevich (2003) fast-subsystem derivatives -- shared by every scan-body
    closure in this module (F-028: was duplicated verbatim 11 times).

    ``h_k=1.0`` recovers the classical drive; Protocol D1 uses ``h_k = H_K``.
    ``vq`` is (v_lin, v_const) from :func:`_v_coefs` (P-054: class-1 cells use 4.1 and 108).
    """
    v_lin, v_const = vq
    # The barrier keeps XLA from fusing the current into the voltage update differently when other
    # consumers of it (the source proxy) are not recorded: that one-ulp change in dv flips later
    # threshold crossings, so spikes would depend on the recording flags.
    current_native = _optimization_barrier(current_native)
    dv = 0.04 * v * v + v_lin * v + v_const - u + current_native
    du = a * (h_k * b * v - u)
    return dv, du


@jax.custom_jvp
def spike_sigmoid_beta(x, beta):
    """Heaviside spike ``x >= 0`` whose derivative is the sigmoid slope ``beta s (1 - s)``, ``s = sigmoid(beta x)``.

    ``x`` is the distance to threshold in mV and ``beta`` is in 1/mV. The forward value is the hard spike
    exactly; only the tangent is replaced (P-052).
    """
    return (x >= 0.0).astype(x.dtype)


@spike_sigmoid_beta.defjvp
def _spike_sigmoid_beta_jvp(primals, tangents):
    x, beta = primals
    x_dot, _ = tangents
    s = jax.nn.sigmoid(beta * x)
    return spike_sigmoid_beta(x, beta), beta * s * (1.0 - s) * x_dot


def _izhikevich_dv_du_recovery_h_k(v, u, current_native, a, b, h_k,
                                   vq=(IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)):
    """Protocol D1: static recovery drive ``du = a * (H_K * b * v - u)``."""
    return _izhikevich_dv_du(v, u, current_native, a, b, h_k, vq)


@dataclass(frozen=True)
class EIGNetwork:
    """Lightweight description of an E/PV-like/SST-like/VIP-like reduced network
    (labels are reduced emitter classes, not literal cell identity)."""

    params: IzhikevichParams
    positions: jax.Array
    metadata: dict

    @property
    def n_neurons(self) -> int:
        """Documented public function `n_neurons`."""
        return self.params.n_neurons


def _dtype_from_policy(dtype: str) -> jnp.dtype:
    refuse_float64_without_x64(dtype)
    if dtype == "float64":
        return jnp.float64
    return jnp.float32


def _cell_labels(n: int, cell_type_fractions: Mapping[str, float]) -> tuple[str, ...]:
    labels: list[str] = []
    remaining = int(n)
    items = list(cell_type_fractions.items()) or [("E", 1.0)]
    values: list[tuple[str, float]] = []
    for name, frac in items:
        if not is_real_scalar(frac) or not np.isfinite(frac) or frac < 0.0:
            raise ValueError(
                f"cell_type_fractions[{str(name)!r}] must be finite and non-negative; got {frac!r}"
            )
        values.append((str(name), float(frac)))
    mass = sum(value for _, value in values)
    if mass <= 0.0:
        raise ValueError(f"cell_type_fractions must have positive mass; got {dict(values)!r}")
    if abs(mass - 1.0) > 1e-9:
        values = [(name, value / mass) for name, value in values]
    for idx, (name, frac) in enumerate(values):
        count = int(round(n * frac)) if idx < len(values) - 1 else remaining
        count = max(0, min(count, remaining))
        labels.extend([str(name)] * count)
        remaining -= count
    labels = labels[:n] + ["E"] * max(0, n - len(labels))
    return tuple(labels[:n])


def _default_eig_connectivity(sign: jax.Array, dtype: jnp.dtype) -> jax.Array:
    n = sign.shape[0]
    pre_sign = sign[None, :]
    weights = jnp.ones((n, n), dtype=dtype) * pre_sign
    weights = weights * (1.0 - jnp.eye(n, dtype=dtype)) / jnp.sqrt(jnp.maximum(1, n))
    return 0.5 * weights


def izhikevich_eig_params(
    n: int,
    cell_type_fractions: Mapping[str, float],
    *,
    dtype: str = "float32",
) -> IzhikevichParams:
    """Create E/PV-like/SST-like/VIP-like Izhikevich parameters (reduced
    emitter classes; does not warrant literal PV/SST/VIP identity).

    Labels (stored without suffix; described with "-like" when claiming dynamics):
    - ``E``: E-like regular-spiking excitatory emitter.
    - ``PV`` or ``Inl``: PV-like fast-spiking local inhibitory emitter.
    - ``SST`` or ``Ing``: SST-like low-threshold/dendrite-related inhibitory emitter.
    - ``VIP``: VIP-like inhibitory/disinhibitory emitter class.
    """

    jdtype = _dtype_from_policy(dtype)
    labels = _cell_labels(int(n), cell_type_fractions)
    a: list[float] = []
    b: list[float] = []
    c: list[float] = []
    d: list[float] = []
    drive: list[float] = []
    sign: list[float] = []

    for name in labels:
        p = _get_cell_type_params(name)
        a.append(p["a"])
        b.append(p["b"])
        c.append(p["c"])
        d.append(p["d"])
        drive.append(p["drive"])
        sign.append(p["sign"])

    sign_array = jnp.asarray(sign, dtype=jdtype)
    return IzhikevichParams(
        a=jnp.asarray(a, dtype=jdtype),
        b=jnp.asarray(b, dtype=jdtype),
        c=jnp.asarray(c, dtype=jdtype),
        d=jnp.asarray(d, dtype=jdtype),
        drive=jnp.asarray(drive, dtype=jdtype),
        sign=sign_array,
        W=_default_eig_connectivity(sign_array, jdtype),
        v0=jnp.full((n,), -65.0, dtype=jdtype),
        u0=jnp.asarray(b, dtype=jdtype) * jnp.asarray(-65.0, dtype=jdtype),
        source_scale=jnp.asarray(1.0, dtype=jdtype),
        labels=labels,
        **_v_coef_fields(labels, jdtype),
    )


def refresh_v_coefs(params: "IzhikevichParams") -> "IzhikevichParams":
    """Re-derive ``v_lin``/``v_const`` from the labels and the realized a, b, c, d.

    A preset's own v equation (the class-1 4.1 and 108 of ``VIP``/``I``) belongs to its a, b, c, d
    (figure1.m panel G); a cell whose a, b, c or d were set to other values (``cell_params``,
    ``with_emitter_parameters``) integrates the standard 5 and 140. Needs concrete arrays.
    """
    lin, const = _v_coef_lists(params.labels)
    if lin is None:
        return dataclass_replace(params, v_lin=None, v_const=None)
    realized = {k: np.asarray(getattr(params, k)) for k in ("a", "b", "c", "d")}
    lin, const = np.asarray(lin), np.asarray(const)
    for i, name in enumerate(params.labels):
        p = _get_cell_type_params(name)
        if "v_lin" not in p:
            continue
        if any(realized[k][i] != np.asarray(p[k], dtype=realized[k].dtype) for k in realized):
            lin[i], const[i] = IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD
    if np.all(lin == IZH_V_LIN_STANDARD) and np.all(const == IZH_V_CONST_STANDARD):
        return dataclass_replace(params, v_lin=None, v_const=None)
    dt = params.a.dtype
    return dataclass_replace(params, v_lin=jnp.asarray(lin, dtype=dt), v_const=jnp.asarray(const, dtype=dt))


def _v_coef_fields(labels, jdtype) -> dict:
    """``v_lin``/``v_const`` keyword arrays for a labelled population (empty when all standard)."""
    lin, const = _v_coef_lists(labels)
    if lin is None:
        return {}
    return {"v_lin": jnp.asarray(lin, dtype=jdtype), "v_const": jnp.asarray(const, dtype=jdtype)}


def izhikevich_params_from_labels(
    labels: tuple[str, ...] | list[str],
    *,
    layer_labels: tuple[str, ...] | list[str] | None = None,
    dtype: str = "float32",
    drive_overrides: Mapping[str, float] | None = None,
    source_scale: float = 1.0,
    build_dense_connectivity: bool = True,
) -> IzhikevichParams:
    """Create reduced Izhikevich parameters from explicit cell labels.

    This is the package-native path used by Suite No. 2 when a notebook needs
    deterministic E/PV/SST/VIP populations without local simulator code.  The
    returned native drive values are reduced-model drive units.  They are suited
    to relative proxy readouts unless a caller supplies an external calibration
    bridge.

    ``build_dense_connectivity=False`` skips materializing the default dense
    ``(N,N)`` ``W`` (returns a cheap ``(0,0)`` placeholder instead) -- for a
    caller that is about to overwrite ``W`` unconditionally anyway (e.g.
    ``jaxfne._construct._neuron_population_from_config``, whose very
    next step, ``_apply_connectivity``, replaces ``W`` in every branch
    regardless of this default). Found 2026-07-17: at N=100,000 the default
    dense build alone allocates 40GB before being discarded, a real OOM on
    real GPU hardware, not a theoretical concern. Default stays ``True`` --
    zero behavior change for every other caller.
    """

    label_tuple = tuple(str(x) for x in labels)
    if not label_tuple:
        raise ValueError("labels must contain at least one emitter label")
    if layer_labels is not None and len(layer_labels) != len(label_tuple):
        raise ValueError("layer_labels length must match labels length")

    overrides = {str(k): float(v) for k, v in (drive_overrides or {}).items()}
    jdtype = _dtype_from_policy(dtype)
    a: list[float] = []
    b: list[float] = []
    c: list[float] = []
    d: list[float] = []
    drive: list[float] = []
    sign: list[float] = []

    for name in label_tuple:
        p = _get_cell_type_params(name)
        if name not in IZHIKEVICH_CELL_TYPE_DEFAULTS:
            raise ValueError(f"unknown Suite No. 2 cell type label: {name!r}")
        a.append(p["a"])
        b.append(p["b"])
        c.append(p["c"])
        d.append(p["d"])
        drive.append(overrides.get(name, p["drive"]))
        sign.append(p["sign"])

    n = len(label_tuple)
    sign_array = jnp.asarray(sign, dtype=jdtype)
    W = (
        _default_eig_connectivity(sign_array, jdtype)
        if build_dense_connectivity
        else jnp.zeros((0, 0), dtype=jdtype)
    )
    return IzhikevichParams(
        a=jnp.asarray(a, dtype=jdtype),
        b=jnp.asarray(b, dtype=jdtype),
        c=jnp.asarray(c, dtype=jdtype),
        d=jnp.asarray(d, dtype=jdtype),
        drive=jnp.asarray(drive, dtype=jdtype),
        sign=sign_array,
        W=W,
        v0=jnp.full((n,), -65.0, dtype=jdtype),
        u0=jnp.asarray(b, dtype=jdtype) * jnp.asarray(-65.0, dtype=jdtype),
        source_scale=jnp.asarray(source_scale, dtype=jdtype),
        labels=label_tuple,
        layer_labels=tuple(str(x) for x in layer_labels) if layer_labels is not None else None,
        source_calibration_status="uncalibrated_izhikevich_native_current",
        **_v_coef_fields(label_tuple, jdtype),
    )


def make_eig_network(
    n: int = 128,
    cell_type_fractions: Mapping[str, float] | None = None,
    *,
    dtype: str = "float32",
) -> EIGNetwork:
    """Build a minimal EIG network with laminar depth positions.

    Parameters
    ----------
    n : int, default 128
        Number of neurons; depth positions are spread evenly over [0, 1].
    cell_type_fractions : Mapping[str, float], optional
        E/PV/SST/VIP fractions. Default: ``{E:0.8, PV:0.1, SST:0.07, VIP:0.03}``.
    dtype : str, keyword-only, default "float32"
        Array dtype policy.
    """

    if cell_type_fractions is None:
        cell_type_fractions = {"E": 0.8, "PV": 0.1, "SST": 0.07, "VIP": 0.03}
    params = izhikevich_eig_params(n, cell_type_fractions, dtype=dtype)
    jdtype = _dtype_from_policy(dtype)
    depth = jnp.linspace(0.0, 1.0, int(n), dtype=jdtype)
    positions = jnp.stack([jnp.zeros(n, dtype=jdtype), jnp.zeros(n, dtype=jdtype), depth], axis=1)
    return EIGNetwork(
        params=params,
        positions=positions,
        metadata={
            "emitter_family": "izhikevich",
            "source_calibration_status": params.source_calibration_status,
            "position_units": "relative_laminar_depth_proxy",
        },
    )


def simulate_eig_izhikevich(
    params: IzhikevichParams,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    update_order: str = "default",
    surrogate_beta: float | None = None,
    unroll: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Simulate a reduced EIG Izhikevich scaffold using ``jax.lax.scan``.

    Cell model: Izhikevich (2003), Eqs. 1-3, doi:10.1109/TNN.2003.820440, one
    forward-Euler step of ``dt_ms`` for ``v`` and ``u`` with the spike test after it.

    Synaptic semantics: the dense backend couples ``weights @ prev_spikes``:
    an instantaneous one-step spike-jump current with no synaptic time
    constant. This is a distinct supported synaptic model, NOT a
    trajectory-equivalent representation of the edge-list backend, whose
    synapses are receptor-filtered exponentials with per-edge ``tau_ms``
    (see :func:`simulate_edge_recurrent_izhikevich`).

    When ``drive_schedule`` is None it is treated as an exact-zero schedule,
    so the legacy no-schedule trajectory is preserved bit-for-bit.
    When provided, it must have shape ``(n_steps, n_neurons)`` and is added to
    ``params.drive`` at each timestep as native (uncalibrated) current.
    ``noise_scale`` sets the stochastic-current coefficient: ``None`` keeps the
    historical 0.5 scalar; a scalar or ``(n_neurons,)`` array gives per-neuron
    control of the internal noise. The coefficient is defined at the reference
    step 0.5 ms (``DT_REF_MS``); the realized value is scaled by
    ``sqrt(0.5 / dt_ms)``. No physical-amplitude or calibration claim is
    introduced.

    ``update_order`` selects the update order: ``"default"`` is the path above;
    ``"net_m"`` is the paper's net.m order (one ``jax.lax.scan`` step is 1 ms:
    threshold test on the v left by the previous step, reset of the fired
    cells, ``I = drive + schedule[t] + W @ fired``, two 0.5 ms forward-Euler v
    half-steps with the same current and no clamp, then one u step on the v
    after both half-steps). ``net_m`` requires ``dt_ms == 1.0`` (the oracle
    hard-codes two 0.5 ms half-steps) and an explicit ``noise_scale=0.0`` (the
    paper's drive is noise-free thal); both refuse otherwise. Its ``voltages``
    rows are the v each step's threshold test reads and its ``spikes`` rows are
    that step's fired cells, matching ``kernel_net_m.simulate_net_m`` row for
    row. ``silence_mask`` applies with the same pin-to-c pattern as the
    default path (an all-ones mask is an exact no-op).

    ``surrogate_beta`` (1/mV, default order only) emits the spikes through
    :func:`spike_sigmoid_beta` on ``v_next - 30``: every output is unchanged,
    and the gradient reaches presynaptic neurons through ``W @ spikes``. The
    reset stays detached (it reads the hard spike). ``None`` keeps the hard
    spike, whose gradient is zero.
    """

    unroll = validate_scan_unroll(unroll)
    if update_order not in IZHIKEVICH_UPDATE_ORDERS:
        raise ValueError(
            f"update_order must be one of {list(IZHIKEVICH_UPDATE_ORDERS)}; "
            f"got {update_order!r}"
        )
    if surrogate_beta is not None and update_order != "default":
        raise ValueError(
            f"surrogate_beta is realized in update_order='default' only; got {update_order!r}"
        )

    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    weights = params.W.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)

    if update_order == "net_m":
        if isinstance(dt_ms, (bool, np.bool_)):
            raise ValueError(f"dt_ms must be numeric 1.0, got bool {dt_ms!r}")
        try:
            dt_val = float(dt_ms)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"dt_ms must be numeric 1.0, got {dt_ms!r}") from exc
        if not np.isfinite(dt_val) or dt_val != 1.0:
            raise ValueError(
                "update_order='net_m' hard-codes two 0.5 ms v half-steps per "
                f"1 ms step; dt_ms must be 1.0, got {dt_ms!r}"
            )
        _require_net_m_zero_noise(noise_scale)
        if silence_mask is not None:
            s_mask = silence_mask.astype(jdtype)
        else:
            s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)
        if drive_schedule is None:
            sched = None
        else:
            sched = drive_schedule.astype(jdtype)
        has_custom_vq = params.v_lin is not None
        cfg = _EIGScanConfig(
            n_steps=int(n_steps),
            unroll=unroll,
            dtype=jnp.dtype(jdtype).name,
            update_order="net_m",
            has_custom_vq=has_custom_vq,
            has_surrogate=False,
        )
        consts = _EIGScanConsts(
            a=a,
            b=b,
            v_lin=vq[0] if has_custom_vq else None,
            v_const=vq[1] if has_custom_vq else None,
            c=c,
            d=d,
            drive=drive,
            weights=weights,
            source_scale=source_scale,
            dt=dt,
            noise_coef=None,
            s_mask=s_mask,
            surrogate_beta=None,
        )
        return _run_eig_scan(
            cfg,
            consts,
            (params.v0.astype(jdtype), params.u0.astype(jdtype)),
            sched,
            None,
        )

    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    if _is_concrete_zero(noise_scale):
        bulk_noise = None
    else:
        key, noise_key = jax.random.split(key)
        bulk_noise = jax.random.normal(
            noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
        )

    init = (
        params.v0.astype(jdtype),
        params.u0.astype(jdtype),
        jnp.zeros_like(params.v0, dtype=jdtype),
    )

    # Single scan path: a None schedule is an exact-zero schedule, so the
    # legacy no-schedule trajectory is preserved bit-for-bit (x + 0.0 == x)
    # while the reset/spike/source body exists exactly once.
    if drive_schedule is None:
        sched = None
    else:
        sched = drive_schedule.astype(jdtype)

    has_custom_vq = params.v_lin is not None
    has_surrogate = surrogate_beta is not None
    cfg = _EIGScanConfig(
        n_steps=int(n_steps),
        unroll=unroll,
        dtype=jnp.dtype(jdtype).name,
        update_order="default",
        has_custom_vq=has_custom_vq,
        has_surrogate=has_surrogate,
    )
    consts = _EIGScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if has_custom_vq else None,
        v_const=vq[1] if has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        weights=weights,
        source_scale=source_scale,
        dt=dt,
        noise_coef=noise_coef,
        s_mask=s_mask,
        surrogate_beta=jnp.asarray(surrogate_beta, dtype=jdtype) if has_surrogate else None,
    )
    return _run_eig_scan(cfg, consts, init, sched, bulk_noise)


class _EIGScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_eig_scan`."""

    n_steps: int
    unroll: int
    dtype: str
    update_order: str
    has_custom_vq: bool
    has_surrogate: bool


class _EIGScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_eig_scan` (never closed over)."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    weights: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    noise_coef: jax.Array | None
    s_mask: jax.Array
    surrogate_beta: jax.Array | None


@partial(jax.jit, static_argnums=(0,))
def _run_eig_scan(
    cfg: _EIGScanConfig,
    consts: _EIGScanConsts,
    init: tuple[jax.Array, ...],
    sched: jax.Array | None,
    bulk_noise: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Hoisted scan kernel for :func:`simulate_eig_izhikevich`."""
    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )
    if cfg.update_order == "net_m":

        def step_net_m(carry, sched_t):
            v, u = carry
            v_test = v
            fired = (v >= 30.0) & (consts.s_mask > 0.5)
            v_r = jnp.where(fired, consts.c, v)
            u_r = jnp.where(fired, u + consts.d, u)
            sched_term = 0.0 if sched_t is None else sched_t
            cur = (
                sched_term
                + consts.drive
                + jnp.matmul(
                    consts.weights,
                    fired.astype(jdtype),
                    precision=jax.lax.Precision.HIGHEST,
                )
            )
            v_lin, v_const = vq
            v1 = v_r + 0.5 * (0.04 * v_r * v_r + v_lin * v_r + v_const - u_r + cur)
            v2 = v1 + 0.5 * (0.04 * v1 * v1 + v_lin * v1 + v_const - u_r + cur)
            u_next = u_r + consts.a * (consts.b * v2 - u_r)
            spikes = fired.astype(jdtype)
            source_proxy = _source_proxy_from_components(
                cur, spikes, consts.source_scale, dtype=jdtype
            )
            v_out = jnp.where(consts.s_mask > 0.5, v_test, consts.c)
            v_carry = jnp.where(consts.s_mask > 0.5, v2, consts.c)
            return (v_carry, u_next), (v_out, spikes, source_proxy)

        _, (voltages, spikes, sources) = jax.lax.scan(
            step_net_m,
            init,
            sched,
            length=cfg.n_steps,
            unroll=cfg.unroll,
        )
        return voltages, spikes, sources

    def step(carry, xs_t):
        sched_t, noise_t = xs_t
        v, u, prev_spikes = carry
        syn = jnp.matmul(consts.weights, prev_spikes, precision=jax.lax.Precision.HIGHEST)
        sched_term = 0.0 if sched_t is None else sched_t
        noise_term = 0.0 if noise_t is None else consts.noise_coef * noise_t
        current_native = consts.drive + sched_term + syn + noise_term
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du

        # Apply silence_mask
        v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
        spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
        if not cfg.has_surrogate:
            spikes = spikes_bool.astype(jdtype)
        else:
            spikes = jnp.where(
                consts.s_mask > 0.5,
                spike_sigmoid_beta(v_next - 30.0, consts.surrogate_beta),
                jnp.zeros_like(v_next),
            )

        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
        source_proxy = _source_proxy_from_components(
            current_native, spikes, consts.source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, spikes), (v_reset, spikes, source_proxy)

    _, (voltages, spikes, sources) = jax.lax.scan(
        step, init, xs=(sched, bulk_noise), length=cfg.n_steps, unroll=cfg.unroll
    )
    return voltages, spikes, sources


def edge_delay_steps_from_ms(
    delay_ms: float | np.ndarray | jax.Array,
    dt_ms: float,
) -> np.ndarray:
    """Convert grid-aligned edge delays in ms to integer step counts.

    Protocol D (0.4.16): ``n_ij = delay_ms / dt_ms`` must be an integer within
    tolerance. Non-grid-aligned values reject rather than round.
    """
    if isinstance(dt_ms, (bool, np.bool_)):
        raise ValueError(f"dt_ms must be numeric and positive, got bool {dt_ms!r}")
    dt_val = float(dt_ms)
    if not np.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f"dt_ms must be finite and positive, got {dt_ms}")
    if isinstance(delay_ms, (bool, np.bool_)) or np.asarray(delay_ms).dtype == np.bool_:
        raise ValueError(f"edge delay_ms must be numeric, got bool {delay_ms!r}")
    arr = np.asarray(delay_ms, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("edge delay_ms must be finite (got NaN/inf)")
    if np.any(arr < 0.0):
        raise ValueError(
            f"edge delay_ms must be >= 0 (got min={float(np.min(arr))!r} at dt_ms={dt_ms}); "
            "pass non-negative delays in ms"
        )
    steps = arr / dt_val
    rounded = np.rint(steps)
    if not np.allclose(steps, rounded, rtol=0.0, atol=1e-9):
        raise ValueError(
            "edge delay_ms must be grid-aligned to dt_ms "
            f"(delay_ms/dt_ms not integer within tolerance; dt_ms={dt_ms})"
        )
    if np.any(rounded > float(np.iinfo(np.int32).max)):
        raise ValueError(
            f"edge delay_ms exceeds int32 step range (max steps={float(np.max(rounded))!r})"
        )
    return rounded.astype(np.int32)


def edge_list_with_delay_ms(
    edges: "EdgeList",
    delay_ms: float | np.ndarray | jax.Array,
    dt_ms: float,
) -> "EdgeList":
    """Return a copy of ``edges`` with per-edge ``delay_steps`` from ms delays.

    Only the delay field is touched: weight/tau stay in whatever storage
    they already use (full materialization here used to crash on compact
    weight modes that need a presynaptic sign the delay path cannot know).
    """
    steps = edge_delay_steps_from_ms(delay_ms, dt_ms)
    if np.ndim(steps) == 0:
        steps_arr = jnp.full((edges.n_edges,), int(steps), dtype=jnp.int32)
    else:
        steps_arr = jnp.asarray(steps, dtype=jnp.int32)
        if int(steps_arr.shape[0]) != edges.n_edges:
            raise ValueError(f"delay_ms length {steps_arr.shape[0]} != n_edges {edges.n_edges}")
    return dataclass_replace(
        edges,
        delay_steps=steps_arr,
        delay_storage="per_edge",
        uniform_delay_steps=0,
    )


_VALID_TAU_STORAGE = ("per_edge", "sign_from_receptor", "from_mechanism_table")
_VALID_WEIGHT_STORAGE = ("per_edge", "sign_from_receptor", "magnitude_times_presynaptic_sign")
_VALID_DELAY_STORAGE = ("per_edge", "uniform", "uniform_zero")
_VALID_RECEPTOR_INDEX_STORAGE = ("per_edge_int32", "per_edge_uint8")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class EdgeList:
    """Sparse recurrent connectivity as a JAX pytree.

    Edges carry signed native weights and first-order synaptic decay constants.
    This is a computational backend for recurrent reduced emitters; weights are
    native/unphysical unless a future calibration bridge declares otherwise.

    Optional ``delay_steps`` (integer axonal delay per edge, in simulation steps)
    implements Protocol D finite edge delay. When all entries are zero, the
    legacy instantaneous recurrent kernel is used unchanged.
    """

    pre: jax.Array
    post: jax.Array
    weight: jax.Array
    receptor_index: jax.Array
    tau_ms: jax.Array
    source_calibration_status: str = "uncalibrated_izhikevich_native_current"
    delay_steps: jax.Array | None = None
    # Class-shared execution layouts (23-REP-01). Realized topology stays in
    # pre/post/weight/receptor_index; tau/delay may be compacted when derivable.
    tau_storage: str = "per_edge"
    delay_storage: str = "per_edge"
    uniform_delay_steps: int = 0
    receptor_index_storage: str = "per_edge_int32"
    mechanism_tau_table: jax.Array | None = None
    weight_storage: str = "per_edge"
    weight_magnitude: jax.Array | None = None
    mechanism_weight_magnitude_table: jax.Array | None = None

    def __post_init__(self) -> None:
        if self.delay_steps is None:
            object.__setattr__(
                self,
                "delay_steps",
                jnp.zeros(self.pre.shape[0], dtype=jnp.int32),
            )

    @property
    def n_edges(self) -> int:
        """Documented public function `n_edges`."""
        return int(self.pre.shape[0])

    def tree_flatten(self):
        """Documented public function `tree_flatten`."""
        children = (
            self.pre,
            self.post,
            self.weight,
            self.receptor_index,
            self.tau_ms,
            self.delay_steps,
            self.mechanism_tau_table,
            self.weight_magnitude,
            self.mechanism_weight_magnitude_table,
        )
        aux = {
            "source_calibration_status": self.source_calibration_status,
            "tau_storage": self.tau_storage,
            "delay_storage": self.delay_storage,
            "uniform_delay_steps": self.uniform_delay_steps,
            "receptor_index_storage": self.receptor_index_storage,
            "weight_storage": self.weight_storage,
        }
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Documented public function `tree_unflatten`."""
        if len(children) == 5:
            pre, post, weight, receptor_index, tau_ms = children
            delay_steps = jnp.zeros(pre.shape[0], dtype=jnp.int32)
            mechanism_tau_table = aux.get("mechanism_tau_table")
            weight_magnitude = aux.get("weight_magnitude")
            mechanism_weight_magnitude_table = aux.get("mechanism_weight_magnitude_table")
        elif len(children) == 6:
            pre, post, weight, receptor_index, tau_ms, delay_steps = children
            mechanism_tau_table = aux.get("mechanism_tau_table")
            weight_magnitude = aux.get("weight_magnitude")
            mechanism_weight_magnitude_table = aux.get("mechanism_weight_magnitude_table")
        else:
            (
                pre,
                post,
                weight,
                receptor_index,
                tau_ms,
                delay_steps,
                mechanism_tau_table,
                weight_magnitude,
                mechanism_weight_magnitude_table,
            ) = children
        return cls(
            pre,
            post,
            weight,
            receptor_index,
            tau_ms,
            aux.get("source_calibration_status", "uncalibrated_izhikevich_native_current"),
            delay_steps,
            tau_storage=aux.get("tau_storage", "per_edge"),
            delay_storage=aux.get("delay_storage", "per_edge"),
            uniform_delay_steps=int(aux.get("uniform_delay_steps", 0)),
            receptor_index_storage=aux.get("receptor_index_storage", "per_edge_int32"),
            mechanism_tau_table=mechanism_tau_table,
            weight_storage=aux.get("weight_storage", "per_edge"),
            weight_magnitude=weight_magnitude,
            mechanism_weight_magnitude_table=mechanism_weight_magnitude_table,
        )

    def to_dict(self) -> dict:
        """JSON-safe serialization including full edge payloads.

        The summary keys are the historical surface; ``pre``/``post``/``weight``/
        ``receptor_index``/``tau_ms``/``delay_steps`` carry the complete state so
        :meth:`from_dict` restores a bit-exact copy under the recorded dtypes.
        """
        from .io import json_safe

        array_dtypes = {
            "pre": str(self.pre.dtype),
            "post": str(self.post.dtype),
            "weight": str(self.weight.dtype),
            "receptor_index_arr": str(self.receptor_index.dtype),
            "tau_ms": str(self.tau_ms.dtype),
            "delay_steps": str(self.delay_steps.dtype),
        }
        for key in (
            "mechanism_tau_table",
            "weight_magnitude",
            "mechanism_weight_magnitude_table",
        ):
            val = getattr(self, key)
            if val is not None:
                array_dtypes[key] = str(
                    val.dtype if hasattr(val, "dtype") else np.asarray(val).dtype
                )

        return json_safe(
            {
                "backend": "edge_list_recurrent_v0.0.9",
                "n_edges": self.n_edges,
                "receptors": {"0": "excitatory_native", "1": "inhibitory_native"},
                "source_calibration_status": self.source_calibration_status,
                "physical_amplitude_calibrated": False,
                "pre": self.pre,
                "post": self.post,
                "weight": self.weight,
                "receptor_index_arr": self.receptor_index,
                "tau_ms": self.tau_ms,
                "delay_steps": self.delay_steps,
                "tau_storage": self.tau_storage,
                "delay_storage": self.delay_storage,
                "uniform_delay_steps": int(self.uniform_delay_steps),
                "receptor_index_storage": self.receptor_index_storage,
                "mechanism_tau_table": self.mechanism_tau_table,
                "weight_storage": self.weight_storage,
                "weight_magnitude": self.weight_magnitude,
                "mechanism_weight_magnitude_table": self.mechanism_weight_magnitude_table,
                "array_dtypes": array_dtypes,
            }
        )

    @classmethod
    def from_dict(cls, d: dict) -> "EdgeList":
        """Reconstruct an :class:`EdgeList` from :meth:`to_dict` output.

        Bit-exact for payloads produced by the same backend version: arrays are
        rebuilt with their recorded dtypes and equality-checked lengths. Older
        summary-only payloads (no array keys) raise a clear error directing the
        caller to the constructor.
        """
        if d.get("backend") != "edge_list_recurrent_v0.0.9":
            raise ValueError(f"unsupported EdgeList payload backend: {d.get('backend')!r}")
        required = ("pre", "post", "weight", "receptor_index_arr", "tau_ms", "delay_steps")
        missing = [k for k in required if k not in d]
        if missing:
            raise ValueError(
                "EdgeList payload lacks full array fields "
                f"(missing: {missing}); only summary payloads predate this "
                "serializer and cannot be reconstructed"
            )
        dtypes = d.get("array_dtypes", {})

        def _as_typed_arr(key: str, value: Any):
            dtype = dtypes.get(key, None)
            if dtype is None:
                return jnp.asarray(value)
            return jnp.asarray(value, dtype=_safe_jax_dtype(dtype))

        def _arr(key: str):
            return _as_typed_arr(key, d[key])

        pre = _arr("pre").astype(jnp.int32)
        post = _arr("post").astype(jnp.int32)
        weight = _arr("weight")
        receptor_index = _arr("receptor_index_arr")
        tau_ms = _arr("tau_ms")
        delay_steps = _arr("delay_steps")
        n = int(d["n_edges"])
        tau_storage = str(d.get("tau_storage", "per_edge"))
        delay_storage = str(d.get("delay_storage", "per_edge"))
        weight_storage = str(d.get("weight_storage", "per_edge"))
        receptor_index_storage = str(d.get("receptor_index_storage", "per_edge_int32"))
        if tau_storage not in _VALID_TAU_STORAGE:
            raise ValueError(
                f"unsupported EdgeList tau_storage={tau_storage!r}; "
                "expected 'per_edge', 'sign_from_receptor', or 'from_mechanism_table'"
            )
        if delay_storage not in _VALID_DELAY_STORAGE:
            raise ValueError(
                f"unsupported EdgeList delay_storage={delay_storage!r}; "
                "expected 'per_edge', 'uniform', or 'uniform_zero'"
            )
        if receptor_index_storage not in _VALID_RECEPTOR_INDEX_STORAGE:
            raise ValueError(
                f"unsupported EdgeList receptor_index_storage={receptor_index_storage!r}; "
                "expected 'per_edge_int32' or 'per_edge_uint8'"
            )
        if weight_storage not in _VALID_WEIGHT_STORAGE:
            raise ValueError(
                f"unsupported EdgeList weight_storage={weight_storage!r}; "
                "expected 'per_edge', 'sign_from_receptor', or 'magnitude_times_presynaptic_sign'"
            )
        expected = {
            "pre": n,
            "post": n,
            "receptor_index": n,
            "weight": n if weight_storage == "per_edge" else 0,
            "tau_ms": n if tau_storage == "per_edge" else 0,
            "delay_steps": (n if delay_storage == "per_edge" else 0),
        }
        for name, arr in (
            ("pre", pre),
            ("post", post),
            ("weight", weight),
            ("receptor_index", receptor_index),
            ("tau_ms", tau_ms),
            ("delay_steps", delay_steps),
        ):
            exp_len = expected[name]
            if int(arr.shape[0]) != exp_len:
                raise ValueError(
                    f"EdgeList payload length mismatch: {name} has {arr.shape[0]} "
                    f"rows, expected {exp_len} for n_edges={n} "
                    f"(tau_storage={tau_storage!r}, delay_storage={delay_storage!r}, "
                    f"weight_storage={weight_storage!r})"
                )
        mechanism_tau_table = d.get("mechanism_tau_table")
        if mechanism_tau_table is not None:
            mechanism_tau_table = _as_typed_arr("mechanism_tau_table", mechanism_tau_table)
        if (
            tau_storage == "from_mechanism_table"
            and n > 0
            and (mechanism_tau_table is None or int(mechanism_tau_table.size) == 0)
        ):
            raise ValueError(
                "EdgeList tau_storage='from_mechanism_table' requires a non-empty "
                "mechanism_tau_table when n_edges > 0"
            )
        weight_magnitude = d.get("weight_magnitude")
        if weight_magnitude is not None:
            weight_magnitude = _as_typed_arr("weight_magnitude", weight_magnitude)
        if weight_storage == "sign_from_receptor" and n > 0 and weight_magnitude is None:
            raise ValueError(
                "EdgeList weight_storage='sign_from_receptor' requires weight_magnitude "
                "when n_edges > 0"
            )
        mechanism_weight_magnitude_table = d.get("mechanism_weight_magnitude_table")
        if mechanism_weight_magnitude_table is not None:
            mechanism_weight_magnitude_table = _as_typed_arr(
                "mechanism_weight_magnitude_table", mechanism_weight_magnitude_table
            )
        return cls(
            pre,
            post,
            weight,
            receptor_index,
            tau_ms,
            d.get("source_calibration_status", "uncalibrated_izhikevich_native_current"),
            delay_steps.astype(jnp.int32),
            tau_storage=tau_storage,
            delay_storage=delay_storage,
            uniform_delay_steps=int(d.get("uniform_delay_steps", 0)),
            receptor_index_storage=receptor_index_storage,
            mechanism_tau_table=mechanism_tau_table,
            weight_storage=weight_storage,
            weight_magnitude=weight_magnitude,
            mechanism_weight_magnitude_table=mechanism_weight_magnitude_table,
        )


def sign_only_tau_exc_ms() -> float:
    return 2.0


def sign_only_tau_inh_ms() -> float:
    return 5.0


def resolve_receptor_index(edges: EdgeList) -> jax.Array:
    """Return per-edge receptor indices as int32 regardless of storage width."""
    return edges.receptor_index.astype(jnp.int32)


def _excitatory_edges(weight: jax.Array, receptor_index: jax.Array) -> jax.Array:
    """Per-edge excitatory mask from the sign of the baseline weight.

    The receptor index is the position of a mechanism in the declared table, so index 0 can be
    GABA_A and NMDA can be index 1. It decides only for a weight of exactly zero (0 = excitatory).
    """
    return jnp.where(weight == 0, receptor_index == 0, weight > 0)


# Name of the mechanism whose ``tau_ms`` is the tau -> 0 limit (P-051, ruled 2026-10-28).
# Its edge current at step t is the weighted sum of presynaptic spikes at t-1, with no
# carry-over: the dense backend's ``weights @ prev_spikes``. It is the only mechanism
# that may declare ``tau_ms = 0``.
INSTANTANEOUS_MECHANISM = "instantaneous"


def _is_concrete_zero(val: Any) -> bool:
    """True only for concrete Python numeric zero (never True/False or JAX tracers)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == 0.0


def _safe_jax_dtype(jdtype: Any) -> Any:
    """Return ``jnp.float32`` instead of ``float64`` when ``jax_enable_x64`` is off."""
    if not jax.config.read("jax_enable_x64") and jdtype in (
        jnp.float64,
        np.float64,
        "float64",
        float,
    ):
        return jnp.float32
    return jdtype


def resolve_edge_tau_ms(edges: EdgeList, jdtype: Any) -> jax.Array:
    """Materialize per-edge ``tau_ms`` for kernel consumption."""
    jdtype = _safe_jax_dtype(jdtype)
    if edges.tau_storage == "sign_from_receptor":
        exc = jnp.asarray(sign_only_tau_exc_ms(), dtype=jdtype)
        inh = jnp.asarray(sign_only_tau_inh_ms(), dtype=jdtype)
        ri = resolve_receptor_index(edges)
        return jnp.where(ri == 0, exc, inh).astype(jdtype)
    if edges.tau_storage == "from_mechanism_table":
        table = edges.mechanism_tau_table
        if table is None:
            raise ValueError(
                "edge_list.tau_storage='from_mechanism_table' requires "
                "mechanism_tau_table to be set"
            )
        ri = resolve_receptor_index(edges)
        return jnp.take(jnp.asarray(table, dtype=jdtype), ri).astype(jdtype)
    if edges.tau_storage != "per_edge":
        raise ValueError(
            f"unsupported edge_list.tau_storage={edges.tau_storage!r}; "
            "expected 'per_edge', 'sign_from_receptor', or 'from_mechanism_table'"
        )
    if int(edges.tau_ms.shape[0]) != int(edges.n_edges):
        raise ValueError(
            f"edge_list.tau_ms has shape {edges.tau_ms.shape}, expected "
            f"({edges.n_edges},) or a derivable tau_storage mode"
        )
    return edges.tau_ms.astype(jdtype)


def _uniform_delay_value(edges: EdgeList) -> int | None:
    """Static delay for compact modes (metadata-only, tracer-safe), else ``None``."""
    if edges.delay_storage == "uniform_zero":
        return 0
    if edges.delay_storage == "uniform":
        return int(edges.uniform_delay_steps)
    return None


def resolve_edge_delay_steps(edges: EdgeList) -> jax.Array:
    """Materialize per-edge ``delay_steps`` for kernel consumption."""
    n = int(edges.n_edges)
    u = _uniform_delay_value(edges)
    if u is not None:
        return jnp.full((n,), u, dtype=jnp.int32)
    if edges.delay_storage != "per_edge":
        raise ValueError(
            f"unsupported edge_list.delay_storage={edges.delay_storage!r}; "
            "expected 'per_edge', 'uniform', or 'uniform_zero'"
        )
    ds = edges.delay_steps
    if ds is None or int(ds.shape[0]) != n:
        shape = None if ds is None else ds.shape
        raise ValueError(
            f"edge_list.delay_steps has shape {shape}, expected ({n},) "
            "or a derivable delay_storage mode"
        )
    return ds.astype(jnp.int32)


def resolve_edge_weight(
    edges: EdgeList,
    jdtype: Any,
    *,
    presynaptic_sign: jax.Array | None = None,
) -> jax.Array:
    """Materialize per-edge signed weights for kernel consumption."""
    jdtype = _safe_jax_dtype(jdtype)
    n = int(edges.n_edges)
    if edges.weight_storage == "sign_from_receptor":
        if edges.weight_magnitude is None:
            raise ValueError(
                "edge_list.weight_storage='sign_from_receptor' requires weight_magnitude"
            )
        mag = jnp.asarray(edges.weight_magnitude, dtype=jdtype).reshape(())
        ri = resolve_receptor_index(edges)
        return jnp.where(ri == 0, mag, -mag).astype(jdtype)
    if edges.weight_storage == "magnitude_times_presynaptic_sign":
        if presynaptic_sign is None:
            raise ValueError(
                "edge_list.weight_storage='magnitude_times_presynaptic_sign' requires "
                "presynaptic_sign"
            )
        sign_pre = presynaptic_sign[edges.pre.astype(jnp.int32)]
        if edges.mechanism_weight_magnitude_table is not None:
            table = jnp.asarray(edges.mechanism_weight_magnitude_table, dtype=jdtype)
            ri = resolve_receptor_index(edges)
            mag = jnp.take(table, ri)
        elif edges.weight_magnitude is not None:
            mag = jnp.asarray(edges.weight_magnitude, dtype=jdtype).reshape(())
        else:
            raise ValueError(
                "edge_list.weight_storage='magnitude_times_presynaptic_sign' requires "
                "weight_magnitude or mechanism_weight_magnitude_table"
            )
        return (mag * sign_pre).astype(jdtype)
    if edges.weight_storage != "per_edge":
        raise ValueError(
            f"unsupported edge_list.weight_storage={edges.weight_storage!r}; "
            "expected 'per_edge', 'sign_from_receptor', or 'magnitude_times_presynaptic_sign'"
        )
    if int(edges.weight.shape[0]) != n:
        raise ValueError(
            f"edge_list.weight has shape {edges.weight.shape}, expected "
            f"({n},) or a derivable weight_storage mode"
        )
    return edges.weight.astype(jdtype)


def edge_list_per_edge_zeros(edges: EdgeList, jdtype: Any) -> EdgeList:
    """Return edges with explicit per-edge zero weights (ablation-safe)."""
    from dataclasses import replace as _replace

    return _replace(
        edges,
        weight=jnp.zeros((edges.n_edges,), dtype=jdtype),
        weight_storage="per_edge",
        weight_magnitude=None,
        mechanism_weight_magnitude_table=None,
    )


def _resolved_edge_weight(edges: EdgeList, jdtype: Any, params: IzhikevichParams) -> jax.Array:
    """Resolve edge weights using the emitter's presynaptic intrinsic signs."""
    return resolve_edge_weight(edges, jdtype, presynaptic_sign=params.sign.astype(jdtype))


def is_placeholder_dense_W(W: jax.Array, n_neurons: int) -> bool:
    """True when ``W`` is the sparse-direct ``(0, 0)`` placeholder, not ``(n, n)``.

    Models with placeholder ``emitter.W`` run on the edge_list backend; realized
    topology lives in ``params['edge_list']``.
    """
    return int(W.shape[0]) != int(n_neurons)


def materialize_dense_W_from_edge_list(
    edge_list: EdgeList,
    n_neurons: int,
    *,
    dtype: Any = None,
    presynaptic_sign: jax.Array | None = None,
) -> jax.Array:
    """Build a dense ``(n, n)`` weight matrix from an authoritative edge list.

    Compatibility materialization for checkpoint/inspect/optim consumers that
    expect a dense layout. Duplicate ``(post, pre)`` pairs use last-writer-wins
    assignment; this is not a lossless inverse of ``make_edge_list_from_dense``
    when parallel edges exist.
    """
    jdtype = dtype if dtype is not None else edge_list.weight.dtype
    W = jnp.zeros((int(n_neurons), int(n_neurons)), dtype=jdtype)
    if edge_list.n_edges > 0:
        if edge_list.weight_storage != "per_edge" and presynaptic_sign is None:
            raise ValueError(
                "materialize_dense_W_from_edge_list requires presynaptic_sign when "
                "edge weights use compact storage"
            )
        w = resolve_edge_weight(edge_list, jdtype, presynaptic_sign=presynaptic_sign)
        W = W.at[edge_list.post, edge_list.pre].set(w)
    return W


def make_edge_list_from_dense(
    weights: jax.Array,
    *,
    threshold: float = 1e-12,
    dtype: str = "float32",
) -> EdgeList:
    """Convert a dense recurrent weight matrix into a sparse EdgeList.

    The dense matrix uses rows as postsynaptic targets and columns as
    presynaptic sources, matching ``weights @ spikes`` in the baseline backend.

    Semantics: this is a representation conversion, NOT a dynamics
    conversion. The dense backend couples ``weights @ prev_spikes``
    (instantaneous one-step spike jump, no synaptic time constant) while the
    edge-list backend applies receptor-filtered exponential synapses. The
    ``tau_exc``/``tau_inh`` defaults assigned here (2.0 ms / 5.0 ms by weight
    sign) are declared conversion defaults for that filter; simulated
    trajectories under the two backends are therefore not
    trajectory-equivalent and parity claims are statistical only.
    """

    jdtype = _dtype_from_policy(dtype)
    if not isinstance(weights, jax.core.Tracer):
        # Concrete input: the same selection in NumPy (no op-by-op JAX dispatch or
        # compilation); element values, order and dtypes equal the JAX path below on
        # CPU, whose comparisons flush subnormal numbers to zero. The comparisons
        # here flush them too; the stored weight values are kept as they are.
        ndtype = np.dtype(jdtype)
        tiny = np.finfo(ndtype).tiny
        W = np.asarray(weights, dtype=ndtype)
        if W.ndim != 2:
            raise ValueError(f"weights must be a 2D matrix, got shape {W.shape}")
        thr = np.asarray(threshold, dtype=ndtype)
        thr = np.where(np.abs(thr) < tiny, ndtype.type(0.0), thr)
        mag = np.abs(W)
        mag = np.where(mag < tiny, ndtype.type(0.0), mag)
        post, pre = np.nonzero(mag > thr)
        signed_weight = W[post, pre]
        receptor_index = ((signed_weight < 0) & (np.abs(signed_weight) >= tiny)).astype(np.int32)
        tau_ms = np.where(receptor_index == 0, ndtype.type(2.0), ndtype.type(5.0)).astype(ndtype)
        return EdgeList(
            pre=jnp.asarray(pre.astype(np.int32)),
            post=jnp.asarray(post.astype(np.int32)),
            weight=jnp.asarray(signed_weight),
            receptor_index=jnp.asarray(receptor_index),
            tau_ms=jnp.asarray(tau_ms),
        )
    if weights.ndim != 2:
        raise ValueError(f"weights must be a 2D matrix, got shape {weights.shape}")
    W = jnp.asarray(weights, dtype=jdtype)
    post, pre = jnp.nonzero(jnp.abs(W) > jnp.asarray(threshold, dtype=jdtype))
    signed_weight = W[post, pre].astype(jdtype)
    receptor_index = (signed_weight < 0).astype(jnp.int32)
    tau_exc = jnp.asarray(2.0, dtype=jdtype)
    tau_inh = jnp.asarray(5.0, dtype=jdtype)
    tau_ms = jnp.where(receptor_index == 0, tau_exc, tau_inh).astype(jdtype)
    return EdgeList(
        pre=pre.astype(jnp.int32),
        post=post.astype(jnp.int32),
        weight=signed_weight,
        receptor_index=receptor_index,
        tau_ms=tau_ms,
    )


def _edge_delay_steps_numpy(edges: EdgeList) -> np.ndarray | None:
    """Return concrete host delay steps, or ``None`` when JAX arrays are traced."""
    ds = resolve_edge_delay_steps(edges)
    try:
        return np.asarray(jax.device_get(ds), dtype=np.int32)
    except (jax.errors.TracerArrayConversionError, TypeError, ValueError):
        return None


def _edge_delay_steps_host(edges: EdgeList) -> np.ndarray:
    """Host-side delay_steps array for eager dispatch before JIT."""
    host = _edge_delay_steps_numpy(edges)
    if host is None:
        raise jax.errors.TracerArrayConversionError(
            "_edge_delay_steps_host requires concrete edges; use delay_storage "
            "metadata or resolve_edge_delay_steps under JAX"
        )
    return host


def _edge_delays_any_positive(edges: EdgeList) -> bool:
    """True when any edge carries a positive delay (JIT-safe for compact storage)."""
    u = _uniform_delay_value(edges)
    if u is not None:
        return u > 0
    host = _edge_delay_steps_numpy(edges)
    if host is not None:
        return bool(np.any(host > 0))
    return edges.delay_storage == "per_edge"


def _edge_delays_all_zero(edges: EdgeList) -> bool:
    """True when every edge delay is zero (JIT-safe for compact storage)."""
    u = _uniform_delay_value(edges)
    if u is not None:
        return u == 0
    host = _edge_delay_steps_numpy(edges)
    if host is not None:
        return not bool(np.any(host != 0))
    return False


def _edge_max_delay_steps(edges: EdgeList) -> int:
    """Maximum per-edge delay in simulation steps."""
    u = _uniform_delay_value(edges)
    if u is not None:
        return max(0, u)
    host = _edge_delay_steps_numpy(edges)
    if host is not None:
        return int(np.max(host)) if host.size else 0
    raise ValueError(
        "cannot resolve max edge delay under JAX trace without delay_storage "
        "metadata; set delay_storage to uniform/uniform_zero or pass concrete "
        "delay_steps before tracing"
    )


def _validate_edge_delays_nonnegative_eager(edges: EdgeList) -> None:
    """Reject negative delays when edge arrays are concrete (no-op under JAX trace)."""
    host = _edge_delay_steps_numpy(edges)
    if host is not None and host.size and int(host.min()) < 0:
        raise ValueError("edge delay_steps must be >= 0")


def _delayed_presynaptic_spikes(
    spikes: jax.Array,
    spike_hist: jax.Array,
    t_idx: jax.Array,
    pre: jax.Array,
    delay_steps: jax.Array,
) -> jax.Array:
    """Per-edge presynaptic spikes entering the synaptic update at step ``t_idx``.

    Indexing convention (Protocol D0/D1):
      - ``delay_steps[e] == 0``: use presynaptic spikes from the *current* step
        ``spikes[pre[e]]`` (matches the legacy kernel's ``spikes[pre]`` term).
      - ``delay_steps[e] == n > 0``: use ``spikes_{t-n}[pre[e]]`` from the ring
        buffer; invalid when ``t < n`` yields zero.
    """
    bufsize = spike_hist.shape[0]
    hist_slots = (t_idx - delay_steps) % bufsize
    from_hist = spike_hist[hist_slots, pre]
    valid_hist = (delay_steps > 0) & (t_idx >= delay_steps)
    from_hist = jnp.where(valid_hist, from_hist, jnp.zeros_like(from_hist))
    from_current = spikes[pre]
    return jnp.where(delay_steps == 0, from_current, from_hist)


def _simulate_edge_recurrent_izhikevich_delayed(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    noise_schedule: "jax.Array | None" = None,
    init_state: "dict | None" = None,
    step_indices: "jax.Array | None" = None,
    record_edge_current: bool = False,
    record_current_trace: bool = False,
    record_u_trace: bool = False,
    record_v: bool = True,
    record_sources: bool = True,
    unroll: int = 1,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None, dict[str, jax.Array]]:
    """Finite edge-delay recurrent kernel (Protocol D).

    Memory: ``O(N * D_max)`` spike-history ring per neuron plus ``O(E)`` synaptic
    state, where ``D_max = max(delay_steps)``.

    Segmented continuation requires full ``init_state`` including canonical
    ``delay_state`` (legacy alias ``spike_history``) and
    ``continuation_step_offset`` (global step index at segment start).
    ``noise_schedule`` optionally supplies the exact per-step unit-noise
    draws (same contract as the zero-delay kernel); ``None`` keeps the
    legacy bulk draw.
    """
    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)
    delay_steps = resolve_edge_delay_steps(edges)
    _validate_edge_delays_nonnegative_eager(edges)
    n_neurons = params.v0.shape[0]
    max_delay = _edge_max_delay_steps(edges)
    bufsize = max_delay + 1

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    if noise_schedule is None:
        key, noise_key = jax.random.split(key)
        bulk_noise = jax.random.normal(
            noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
        )
    else:
        # 0.5.3 item 3 (P-010): chain-consistent draws supplied by the
        # caller (Model plain path); per-step continuation draws equal
        # these by construction, so chunked == continuous.
        bulk_noise = as_noise_input(noise_schedule, jdtype)
        if bulk_noise.shape != (int(n_steps), int(params.v0.shape[0])):
            raise ValueError(
                "noise_schedule must have shape "
                f"({int(n_steps)}, {int(params.v0.shape[0])}), got {bulk_noise.shape}"
            )
    time_step_offset = _rbd_continuation_step_offset_array(init_state)
    if init_state is not None and "v" in init_state:
        _validate_delayed_init_state(
            init_state,
            bufsize=bufsize,
            n_neurons=n_neurons,
            n_edges=edges.n_edges,
        )
        delay0 = _rbd_delay_state_from_init(
            init_state, bufsize=bufsize, n_neurons=n_neurons, jdtype=jdtype
        )
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
            delay0,
        )
    else:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
            jnp.zeros((bufsize, n_neurons), dtype=jdtype),
        )
    if step_indices is not None:
        step_indices = jnp.asarray(step_indices, dtype=jnp.int32).reshape(-1)
        if int(step_indices.shape[0]) != int(n_steps):
            raise ValueError(
                "step_indices must have shape (n_steps,) when provided; got "
                f"{step_indices.shape} for n_steps={n_steps}"
            )
    else:
        off = time_step_offset
        if isinstance(off, int):
            step_indices = jnp.arange(off, off + int(n_steps), dtype=jnp.int32)
        else:
            # off may be traced under jit: shift a concrete-length range.
            step_indices = jnp.asarray(off, dtype=jnp.int32) + jnp.arange(
                int(n_steps), dtype=jnp.int32
            )

    if not isinstance(record_v, bool):
        raise TypeError(f"record_v must be a bool, got {type(record_v).__name__}")
    if not isinstance(record_sources, bool):
        raise TypeError(f"record_sources must be a bool, got {type(record_sources).__name__}")
    record_traces = record_edge_current or record_current_trace or record_u_trace
    has_schedule = drive_schedule is not None
    if has_schedule:
        sched = drive_schedule.astype(jdtype)

    has_custom_vq = params.v_lin is not None
    cfg = _EdgeIzhDelayedScanConfig(
        n_neurons=int(n_neurons),
        n_steps=int(n_steps),
        bufsize=int(bufsize),
        unroll=unroll,
        dtype=jnp.dtype(jdtype).name,
        has_schedule=has_schedule,
        has_custom_vq=has_custom_vq,
        record_v=record_v,
        record_sources=record_sources,
        record_traces=record_traces,
    )
    consts = _EdgeIzhDelayedScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if has_custom_vq else None,
        v_const=vq[1] if has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        source_scale=source_scale,
        dt=dt,
        noise_coef=noise_coef,
        pre=pre,
        post=post,
        weight=weight,
        decay=decay,
        delay_steps=delay_steps,
        s_mask=s_mask,
    )
    xs = (step_indices, sched, bulk_noise) if has_schedule else (step_indices, bulk_noise)
    final, ys = _run_edge_izh_delayed_scan(cfg, consts, init, xs)
    spikes, presyn_trace = ys[0], ys[1]
    _idx = 2
    voltages = ys[_idx] if record_v else None
    if record_v:
        _idx += 1
    sources = ys[_idx] if record_sources else None
    if record_sources:
        _idx += 1
    if record_traces:
        edge_current_trace, current_trace, u_trace = ys[_idx:]

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "delay_state": final[4],
        "spike_history": final[4],
        "delay_steps_max": jnp.asarray(max_delay, dtype=jnp.int32),
        "continuation_step_offset": (
            jnp.asarray(time_step_offset, dtype=jnp.int32)
            if int(n_steps) == 0
            else step_indices[-1] + jnp.asarray(1, dtype=jnp.int32)
        ),
        "presynaptic_drive_trace": presyn_trace,
    }
    if record_edge_current:
        final_state["edge_current_trace"] = edge_current_trace
    if record_current_trace:
        final_state["current_trace"] = current_trace
    if record_u_trace:
        final_state["u_trace"] = u_trace
    return voltages, spikes, sources, final_state


class _EdgeIzhDelayedScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_edge_izh_delayed_scan`."""

    n_neurons: int
    n_steps: int
    bufsize: int
    unroll: int
    dtype: str
    has_schedule: bool
    has_custom_vq: bool
    record_v: bool
    record_sources: bool
    record_traces: bool


class _EdgeIzhDelayedScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_edge_izh_delayed_scan`."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    noise_coef: jax.Array
    pre: jax.Array
    post: jax.Array
    weight: jax.Array
    decay: jax.Array
    delay_steps: jax.Array
    s_mask: jax.Array


@partial(jax.jit, static_argnums=(0,))
def _run_edge_izh_delayed_scan(
    cfg: _EdgeIzhDelayedScanConfig,
    consts: _EdgeIzhDelayedScanConsts,
    init: tuple[jax.Array, ...],
    xs: tuple[Any, ...],
):
    """Hoisted scan kernel for :func:`_simulate_edge_recurrent_izhikevich_delayed`."""
    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )

    def step_delayed(carry, xs_t):
        if cfg.has_schedule:
            t_idx, sched_t, noise_t = xs_t
        else:
            t_idx, noise_t = xs_t
        v, u, prev_spikes, syn_state, spike_hist = carry
        edge_current = consts.weight * syn_state
        syn = _segment_sum(edge_current, consts.post, cfg.n_neurons)
        if cfg.has_schedule:
            current_native = consts.drive + sched_t + syn + consts.noise_coef * noise_t
        else:
            current_native = consts.drive + syn + consts.noise_coef * noise_t
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du
        v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
        spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
        presyn = _delayed_presynaptic_spikes(
            spikes, spike_hist, t_idx, consts.pre, consts.delay_steps
        )
        syn_next = syn_state * consts.decay + presyn
        slot = jnp.mod(t_idx, cfg.bufsize)
        spike_hist_next = spike_hist.at[slot].set(spikes)
        ys: tuple[Any, ...] = (spikes, presyn)
        if cfg.record_v:
            ys = ys + (v_reset,)
        if cfg.record_sources:
            source_proxy = _source_proxy_from_components(
                current_native, spikes, consts.source_scale, dtype=jdtype
            )
            ys = ys + (source_proxy,)
        if cfg.record_traces:
            ys = ys + (edge_current, current_native, u_reset)
        return (v_reset, u_reset, spikes, syn_next, spike_hist_next), ys

    return scan_with_noise(step_delayed, init, xs, length=cfg.n_steps, unroll=cfg.unroll)


# ``edge_delivery="event"`` keeps one synaptic state per target neuron and distinct time constant;
# more distinct time constants than this are refused.
_EVENT_MAX_TIME_CONSTANTS = 16
_EVENT_PLAN_KEEP = 2


@dataclass(frozen=True)
class _IzhikevichEventPlan:
    """Host-built tables of ``edge_delivery="event"`` (see :func:`_izhikevich_event_plan`)."""

    deliver: Any
    src_pre: Any
    src_lag: Any
    decay: Any
    n_neurons: int
    n_tau: int
    bufsize: int
    fingerprint: str
    edges_fingerprint: str
    dt_ms: float
    dtype: str
    info: dict
    delivery_arrays: Any = None
    delivery_spec: Any = None


def _izhikevich_event_edges_fingerprint(
    edges: EdgeList, n_neurons: int, jdtype: Any, dt_ms: float
) -> str:
    """Hash of concrete edge topology, delays, time constants and raw weight fields.

    Independent of ``params.sign`` so a jitted caller that traces ``params`` can
    still reject an ``event_plan`` built for other edges.
    """
    import hashlib

    pre = np.asarray(edges.pre, dtype=np.int64)
    post = np.asarray(edges.post, dtype=np.int64)
    tau = np.asarray(
        jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    )
    delay = np.asarray(resolve_edge_delay_steps(edges), dtype=np.int64)
    ws = str(edges.weight_storage)
    digest = hashlib.sha256(
        repr((int(n_neurons), jnp.dtype(jdtype).name, float(dt_ms), ws)).encode()
    )
    for arr in (pre, post, tau, delay):
        c = np.ascontiguousarray(arr)
        digest.update(repr((c.shape, c.dtype.str)).encode())
        digest.update(c.tobytes())
    raw_fields: list[Any] = []
    if ws == "sign_from_receptor":
        if edges.weight_magnitude is None:
            raise ValueError(
                "edge_list.weight_storage='sign_from_receptor' requires weight_magnitude"
            )
        raw_fields.append(jnp.asarray(edges.weight_magnitude, dtype=jdtype).reshape(()))
        raw_fields.append(resolve_receptor_index(edges))
    elif ws == "magnitude_times_presynaptic_sign":
        raw_fields.append(resolve_receptor_index(edges))
        if edges.mechanism_weight_magnitude_table is not None:
            raw_fields.append(jnp.asarray(edges.mechanism_weight_magnitude_table, dtype=jdtype))
        elif edges.weight_magnitude is not None:
            raw_fields.append(jnp.asarray(edges.weight_magnitude, dtype=jdtype).reshape(()))
        else:
            raise ValueError(
                "edge_list.weight_storage='magnitude_times_presynaptic_sign' requires "
                "weight_magnitude or mechanism_weight_magnitude_table"
            )
    else:
        raw_fields.append(edges.weight.astype(jdtype))
    for field in raw_fields:
        c = np.ascontiguousarray(np.asarray(field))
        digest.update(repr((c.shape, c.dtype.str)).encode())
        digest.update(c.tobytes())
    return digest.hexdigest()


def _izhikevich_event_fingerprint(
    params: IzhikevichParams, edges: EdgeList, jdtype: Any, dt_ms: float
) -> str:
    """Hash of resolved signed weights, topology, delays and time constants."""
    import hashlib

    n_neurons = int(params.v0.shape[0])
    pre = np.asarray(edges.pre, dtype=np.int64)
    post = np.asarray(edges.post, dtype=np.int64)
    weight = np.asarray(_resolved_edge_weight(edges, jdtype, params))
    tau = np.asarray(
        jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    )
    delay = np.asarray(resolve_edge_delay_steps(edges), dtype=np.int64)
    digest = hashlib.sha256(
        repr((n_neurons, jnp.dtype(jdtype).name, float(dt_ms))).encode()
    )
    for arr in (pre, post, weight, tau, delay):
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def _izhikevich_event_plan(
    params: IzhikevichParams,
    edges: EdgeList,
    dtype: str,
    dt_ms: float,
    *,
    cache: "dict | None" = None,
) -> _IzhikevichEventPlan:
    """Delivery tables for the event-driven edge sum of the Izhikevich edge-list kernel.

    Built on the host from concrete edges and emitter parameters; the result is closed over by a
    jitted kernel, never passed through it. Each distinct ``(presynaptic cell, delay)`` pair is
    one source, active at step ``t`` when its cell spiked ``delay`` steps earlier. The synaptic
    state is kept per target neuron and distinct (floored) time constant: slot ``(n, k)`` holds
    ``sum_e weight[e] * syn_state[e]`` over the edges into ``n`` that decay with ``tau[k]``, which
    obeys ``S <- S * exp(-dt / tau[k]) + (weights of the edges whose source is active)``; the
    current into ``n`` is ``sum_k S[n, k]``. The arrival sum is :func:`.emitters_adex._event_delivery`.

    ``cache`` (a dict the caller keeps) holds the last plans by a hash of the resolved edge
    arrays, so a repeated run rebuilds nothing.
    """
    if _holds_tracer(params, edges):
        raise ValueError(
            "edge_delivery='event' builds its delivery tables on the host, so the edges and "
            "the emitter parameters must be concrete values, not jit, vmap or grad arguments"
        )
    # Under an outer jit every jnp operation yields a tracer, which a host table cannot be built
    # from and a kept plan must not hold: evaluate eagerly.
    with jax.ensure_compile_time_eval():
        return _build_izhikevich_event_plan(params, edges, dtype, dt_ms, cache)


def _build_izhikevich_event_plan(
    params: IzhikevichParams, edges: EdgeList, dtype: str, dt_ms: float, cache: "dict | None"
) -> _IzhikevichEventPlan:
    """The host build of :func:`_izhikevich_event_plan`, for concrete inputs."""
    from .emitters_adex import _event_deliver, _event_delivery_core

    jdtype = _dtype_from_policy(dtype)
    _validate_edge_delays_nonnegative_eager(edges)
    n_neurons = int(params.v0.shape[0])
    pre = np.asarray(edges.pre, dtype=np.int64)
    post = np.asarray(edges.post, dtype=np.int64)
    weight = np.asarray(_resolved_edge_weight(edges, jdtype, params))
    tau = np.asarray(
        jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    )
    delay = np.asarray(resolve_edge_delay_steps(edges), dtype=np.int64)
    n_edges = int(pre.size)
    fingerprint = _izhikevich_event_fingerprint(params, edges, jdtype, dt_ms)
    if cache is not None and fingerprint in cache:
        return cache[fingerprint]
    edges_fingerprint = _izhikevich_event_edges_fingerprint(edges, n_neurons, jdtype, dt_ms)

    bufsize = int(delay.max()) + 1 if n_edges else 1
    taus, tau_of_edge = np.unique(tau, return_inverse=True)
    if taus.size > _EVENT_MAX_TIME_CONSTANTS:
        raise ValueError(
            f"edge_delivery='event' keeps one synaptic state per target neuron and time "
            f"constant, and this edge list carries {taus.size} distinct time constants "
            f"(at most {_EVENT_MAX_TIME_CONSTANTS}); use edge_delivery='all_edges'"
        )
    n_tau = max(int(taus.size), 1)
    decay = jnp.exp(
        -jnp.asarray(dt_ms, dtype=jdtype) / jnp.asarray(taus if n_edges else [1.0], dtype=jdtype)
    )
    if n_edges:
        src_key, src_of_edge = np.unique(pre * bufsize + delay, return_inverse=True)
        # The weights are the signed ones: the arrival sum adds them as given.
        delivery_arrays, delivery_spec, info = _event_delivery_core(
            src_of_edge.reshape(-1), int(src_key.size), post * n_tau + tau_of_edge.reshape(-1),
            weight, None, n_neurons * n_tau, jdtype,
        )

        def deliver(active, g_t=None):
            return _event_deliver(delivery_arrays, delivery_spec, active, g_t)

        src_pre = jnp.asarray(src_key // bufsize, jnp.int32)
        src_lag = jnp.asarray(src_key % bufsize, jnp.int32)
    else:
        delivery_arrays = None
        delivery_spec = None

        def deliver(active, g_t=None):
            return jnp.zeros((n_neurons * n_tau,), jdtype)

        info = {"tiers": [], "max_out_degree": 0, "n_sources": 0}
        src_pre = src_lag = jnp.zeros((0,), jnp.int32)
    plan = _IzhikevichEventPlan(
        deliver=deliver,
        src_pre=src_pre,
        src_lag=src_lag,
        decay=decay,
        n_neurons=n_neurons,
        n_tau=n_tau,
        bufsize=bufsize,
        fingerprint=fingerprint,
        edges_fingerprint=edges_fingerprint,
        dt_ms=float(dt_ms),
        dtype=jnp.dtype(jdtype).name,
        info={
            "tiers": [int(k) for k in info["tiers"]],
            "max_out_degree": int(info["max_out_degree"]),
            "n_sources": int(info["n_sources"]),
            "n_time_constants": n_tau,
        },
        delivery_arrays=delivery_arrays,
        delivery_spec=delivery_spec,
    )
    if cache is not None:
        while len(cache) >= _EVENT_PLAN_KEEP:
            cache.pop(next(iter(cache)))
        cache[fingerprint] = plan
    return plan


def _simulate_edge_recurrent_izhikevich_event_from_plan(
    params: IzhikevichParams,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str,
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    noise_schedule: "jax.Array | None" = None,
    n_tau: int,
    bufsize: int,
    src_pre: jax.Array,
    src_lag: jax.Array,
    decay: jax.Array,
    delivery_arrays: Any,
    delivery_spec: Any,
    record_current_trace: bool = False,
    record_u_trace: bool = False,
    record_v: bool = True,
    record_sources: bool = True,
    unroll: int = 1,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None, dict[str, jax.Array]]:
    """Run the event-driven Izhikevich edge-list scan from explicit plan arrays and static spec."""
    n_neurons = int(params.v0.shape[0])
    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones((n_neurons,), dtype=jdtype)

    if noise_schedule is None:
        if _is_concrete_zero(noise_scale):
            bulk_noise = None
        else:
            key, noise_key = jax.random.split(key)
            bulk_noise = jax.random.normal(noise_key, shape=(int(n_steps), n_neurons), dtype=jdtype)
    else:
        bulk_noise = as_noise_input(noise_schedule, jdtype)
        if bulk_noise.shape != (int(n_steps), n_neurons):
            raise ValueError(
                f"noise_schedule must have shape ({int(n_steps)}, {n_neurons}), got {bulk_noise.shape}"
            )
    sched = None if drive_schedule is None else drive_schedule.astype(jdtype)

    init = (
        params.v0.astype(jdtype),
        params.u0.astype(jdtype),
        jnp.zeros((n_neurons,), dtype=jdtype),
        jnp.zeros((n_neurons, n_tau), dtype=jdtype),
        jnp.zeros((bufsize if bufsize > 1 else 0, n_neurons), dtype=bool),
    )

    steps = jnp.arange(int(n_steps), dtype=jnp.int32)
    has_custom_vq = params.v_lin is not None
    cfg = _EdgeIzhEventScanConfig(
        n_neurons=int(n_neurons),
        n_tau=int(n_tau),
        n_steps=int(n_steps),
        bufsize=int(bufsize),
        unroll=unroll,
        dtype=jnp.dtype(jdtype).name,
        has_custom_vq=has_custom_vq,
        record_v=record_v,
        record_sources=record_sources,
        record_current_trace=record_current_trace,
        record_u_trace=record_u_trace,
        delivery_spec=delivery_spec,
    )
    consts = _EdgeIzhEventScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if has_custom_vq else None,
        v_const=vq[1] if has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        source_scale=source_scale,
        dt=dt,
        noise_coef=noise_coef,
        s_mask=s_mask,
        src_pre=src_pre,
        src_lag=src_lag,
        decay=decay,
    )
    final, ys = _run_edge_izh_event_scan(
        cfg, consts, delivery_arrays, init, steps, sched, bulk_noise
    )
    spikes = ys[0]
    idx = 1
    voltages = ys[idx] if record_v else None
    idx += int(record_v)
    sources = ys[idx] if record_sources else None
    idx += int(record_sources)
    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "event_syn_state": final[3],
    }
    if record_current_trace:
        final_state["current_trace"] = ys[idx]
        idx += 1
    if record_u_trace:
        final_state["u_trace"] = ys[idx]
    return voltages, spikes, sources, final_state


def _simulate_edge_recurrent_izhikevich_event(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str,
    drive_schedule: "jax.Array | None",
    silence_mask: "jax.Array | None",
    noise_scale: "jax.Array | float | None",
    noise_schedule: "jax.Array | None",
    init_state: "dict | None",
    step_indices: "jax.Array | None",
    record_edge_current: bool,
    record_current_trace: bool,
    record_u_trace: bool,
    record_v: bool,
    record_sources: bool,
    event_plan: "_IzhikevichEventPlan | None",
    unroll: int = 1,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None, dict[str, jax.Array]]:
    """The edge-list kernel with ``edge_delivery="event"``; see :func:`simulate_edge_recurrent_izhikevich`."""
    if init_state is not None or step_indices is not None:
        raise ValueError(
            "edge_delivery='event' does not take init_state or step_indices: a continuation "
            "carries the per-edge synaptic state, which this delivery does not keep"
        )
    if record_edge_current:
        raise ValueError(
            "record_edge_current needs the per-edge synaptic state, which edge_delivery='event' "
            "does not keep (one state per target neuron and time constant); use 'all_edges'"
        )
    if not isinstance(record_v, bool):
        raise TypeError(f"record_v must be a bool, got {type(record_v).__name__}")
    if not isinstance(record_sources, bool):
        raise TypeError(f"record_sources must be a bool, got {type(record_sources).__name__}")
    n_neurons = int(params.v0.shape[0])
    jdtype = _dtype_from_policy(dtype)
    if event_plan is None:
        plan = _izhikevich_event_plan(params, edges, dtype, dt_ms)
    else:
        plan = event_plan
        if _holds_tracer(edges):
            raise ValueError(
                "event_plan holds the edge weights, delays and time constants it was built from, "
                "so the edges must be concrete values, not jit, vmap or grad arguments: a traced "
                "edge array would reach no output (its gradient would be silently zero)"
            )
        if plan.n_neurons != n_neurons:
            raise ValueError(
                f"event_plan was built for {plan.n_neurons} neurons; this run has {n_neurons}"
            )
        if plan.dtype != jnp.dtype(jdtype).name:
            raise ValueError(
                f"event_plan was built for dtype {plan.dtype!r}; this run has "
                f"{jnp.dtype(jdtype).name!r}"
            )
        if plan.dt_ms != float(dt_ms):
            raise ValueError(
                f"event_plan was built for dt_ms={plan.dt_ms}; this run has dt_ms={float(dt_ms)}"
            )
        with jax.ensure_compile_time_eval():
            got_edges_fp = _izhikevich_event_edges_fingerprint(edges, n_neurons, jdtype, dt_ms)
            if plan.edges_fingerprint != got_edges_fp:
                raise ValueError(
                    "event_plan does not match the supplied edges (weights, delays, time "
                    "constants or topology differ); rebuild it with _izhikevich_event_plan "
                    "or pass event_plan=None"
                )
            if not _holds_tracer(params.sign):
                got_fp = _izhikevich_event_fingerprint(params, edges, jdtype, dt_ms)
                if plan.fingerprint != got_fp:
                    raise ValueError(
                        "event_plan does not match the supplied edges and presynaptic signs; "
                        "rebuild it with _izhikevich_event_plan or pass event_plan=None"
                    )
    return _simulate_edge_recurrent_izhikevich_event_from_plan(
        params,
        n_steps,
        dt_ms,
        key,
        dtype=dtype,
        drive_schedule=drive_schedule,
        silence_mask=silence_mask,
        noise_scale=noise_scale,
        noise_schedule=noise_schedule,
        n_tau=plan.n_tau,
        bufsize=plan.bufsize,
        src_pre=plan.src_pre,
        src_lag=plan.src_lag,
        decay=plan.decay,
        delivery_arrays=plan.delivery_arrays,
        delivery_spec=plan.delivery_spec,
        record_current_trace=record_current_trace,
        record_u_trace=record_u_trace,
        record_v=record_v,
        record_sources=record_sources,
        unroll=unroll,
    )


class _EdgeIzhEventScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_edge_izh_event_scan`."""

    n_neurons: int
    n_tau: int
    n_steps: int
    bufsize: int
    unroll: int
    dtype: str
    has_custom_vq: bool
    record_v: bool
    record_sources: bool
    record_current_trace: bool
    record_u_trace: bool
    delivery_spec: Any


class _EdgeIzhEventScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_edge_izh_event_scan`."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    noise_coef: jax.Array
    s_mask: jax.Array
    src_pre: jax.Array
    src_lag: jax.Array
    decay: jax.Array


@partial(jax.jit, static_argnums=(0,))
def _run_edge_izh_event_scan(
    cfg: _EdgeIzhEventScanConfig,
    consts: _EdgeIzhEventScanConsts,
    delivery_arrays: Any,
    init: tuple[jax.Array, ...],
    steps: jax.Array,
    sched: jax.Array | None,
    bulk_noise: Any,
):
    """Hoisted scan kernel for :func:`_simulate_edge_recurrent_izhikevich_event`."""
    from .emitters_adex import _event_deliver

    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )

    def step(carry, xs_t):
        t_idx, sched_t, noise_t = xs_t
        v, u, _prev, syn_state, hist = carry
        current_native = consts.drive
        if sched_t is not None:
            current_native = current_native + sched_t
        current_native = current_native + jnp.sum(syn_state, axis=1)
        if noise_t is not None:
            current_native = current_native + consts.noise_coef * noise_t
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du
        v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
        spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
        if cfg.bufsize > 1:
            hist = hist.at[jnp.mod(t_idx, cfg.bufsize)].set(spikes_bool)
            active = (
                hist[jnp.mod(t_idx - consts.src_lag, cfg.bufsize), consts.src_pre]
                & (t_idx >= consts.src_lag)
            )
        else:
            active = spikes_bool[consts.src_pre]
        if cfg.delivery_spec is None:
            arrivals = jnp.zeros((cfg.n_neurons, cfg.n_tau), jdtype)
        else:
            arrivals = _event_deliver(delivery_arrays, cfg.delivery_spec, active, None).reshape(
                cfg.n_neurons, cfg.n_tau
            )
        syn_next = syn_state * consts.decay[None, :] + arrivals
        ys: tuple[Any, ...] = (spikes,)
        if cfg.record_v:
            ys = ys + (v_reset,)
        if cfg.record_sources:
            ys = ys + (
                _source_proxy_from_components(
                    current_native, spikes, consts.source_scale, dtype=jdtype
                ),
            )
        if cfg.record_current_trace:
            ys = ys + (current_native,)
        if cfg.record_u_trace:
            ys = ys + (u_reset,)
        return (v_reset, u_reset, spikes, syn_next, hist), ys

    return scan_with_noise(
        step, init, (steps, sched, bulk_noise), length=cfg.n_steps, unroll=cfg.unroll
    )


def simulate_edge_recurrent_izhikevich(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    noise_schedule: "jax.Array | None" = None,
    init_state: "dict | None" = None,
    step_indices: "jax.Array | None" = None,
    record_edge_current: bool = False,
    record_current_trace: bool = False,
    record_u_trace: bool = False,
    record_v: bool = True,
    record_sources: bool = True,
    edge_delivery: str = "all_edges",
    event_plan: "_IzhikevichEventPlan | None" = None,
    unroll: int = 1,
) -> tuple[jax.Array | None, jax.Array, jax.Array | None, dict[str, jax.Array]]:
    """Simulate reduced Izhikevich emitters with sparse recurrent synapses.

    Cell model: Izhikevich (2003), Eqs. 1-3, doi:10.1109/TNN.2003.820440, one
    forward-Euler step of ``dt_ms`` for ``v`` and ``u`` with the spike test after it.

    Synaptic semantics: each edge carries a receptor-filtered exponential
    synaptic state (``tau_ms`` per edge); this is a distinct supported
    synaptic model and is NOT trajectory-equivalent to the dense backend's
    instantaneous ``weights @ prev_spikes`` coupling. The mechanism named
    ``instantaneous`` (``tau_ms`` 0, the tau -> 0 limit) is the exception: its
    current at step t is the weighted sum of presynaptic spikes at t-1, as on the
    dense backend. Its zero tau is floored at 1e-6 ms like every edge tau, so the
    decay underflows to exactly 0 at ``dt_ms`` of 1e-3 ms or more in float32 and
    float64.

    The implementation uses ``jax.lax.scan`` over time and
    ``jax.ops.segment_sum`` over edges. It is JIT/vmap compatible and preserves
    the uncalibrated proxy-source truth status.

    When ``drive_schedule`` is None the existing scan path is preserved exactly.
    When provided, it must have shape ``(n_steps, n_neurons)`` and is added as
    native uncalibrated current at each timestep. ``noise_scale`` sets the
    stochastic-current coefficient: ``None`` keeps the historical 0.5 scalar; a
    scalar or ``(n_neurons,)`` array gives per-neuron control of internal noise.
    It is defined at the reference step 0.5 ms (``DT_REF_MS``); the realized
    coefficient is scaled by ``sqrt(0.5 / dt_ms)``.
    ``noise_schedule`` optionally supplies the exact per-step unit-noise
    draws; the Model plain path passes the continuation-chain schedule so
    chunked == continuous, while ``None`` keeps the legacy bulk draw.
    ``init_state`` optionally supplies ``v``, ``u``, ``prev_spikes``, and
    ``syn_state`` for deterministic or explicitly keyed segmented continuation.
    ``prev_spikes`` is an interface-parity compatibility carry: it is part of
    the canonical state tuple shared across kernels but is not read by this
    kernel's update (dead-by-design on this path, retained for checkpoint and
    continuation-contract stability).
    Nonzero ``edges.delay_steps`` select the finite-delay kernel; segmented
    continuation with positive delays requires full ``init_state`` including
    ``delay_state`` (legacy alias ``spike_history``).

    ``edge_delivery`` selects how the synaptic current is formed. ``"all_edges"``
    (default) is the per-edge state above. ``"event"`` visits only the out-edges of
    the cells that spiked (one source per presynaptic cell and delay), in the capacity
    tiers of :func:`jaxfne.emitters_adex._event_delivery`: a step with more active
    sources than the largest tier runs the all-edges sum, so no spike is dropped. It
    keeps one synaptic state per target neuron and distinct time constant (at most 16;
    more are refused), ``event_syn_state`` of shape ``(n_neurons, n_time_constants)``,
    the sum of ``weight * syn_state`` over the edges that share a target and a time
    constant. That is the same linear filter as the per-edge state, so in exact
    arithmetic the spikes are equal; the floating-point sums differ in rounding, so a
    float32 run can part from the default after some steps, and a float64 run later,
    once rounding differences of about 1e-16 have grown with the network's own
    dynamics. The synaptic current never depends on the target voltage or on a
    reversal potential, which is what lets one state stand for all edges of a target
    and time constant. ``init_state``, ``step_indices`` and ``record_edge_current`` are
    refused, and the final state carries no per-edge entry (no ``syn_state``,
    ``presynaptic_drive_trace`` or ``edge_current_trace``). The edge arrays and emitter
    parameters must be concrete (the tables are built on the host); ``event_plan``
    takes a plan built once from them. The plan holds the edge weights, delays and time
    constants, ``dt_ms`` and the dtype it was built for: traced edges, another ``dt_ms`` or
    another dtype are refused.
    """

    unroll = validate_scan_unroll(unroll)
    if edge_delivery not in ("all_edges", "event"):
        raise ValueError(f"edge_delivery must be 'all_edges' or 'event', got {edge_delivery!r}")
    if edge_delivery == "event":
        return _simulate_edge_recurrent_izhikevich_event(
            params, edges, n_steps, dt_ms, key,
            dtype=dtype, drive_schedule=drive_schedule, silence_mask=silence_mask,
            noise_scale=noise_scale, noise_schedule=noise_schedule, init_state=init_state,
            step_indices=step_indices, record_edge_current=record_edge_current,
            record_current_trace=record_current_trace, record_u_trace=record_u_trace,
            record_v=record_v, record_sources=record_sources, event_plan=event_plan,
            unroll=unroll,
        )
    if event_plan is not None:
        raise ValueError("event_plan is read only with edge_delivery='event'")
    _validate_edge_delays_nonnegative_eager(edges)
    if _edge_delays_any_positive(edges):
        return _simulate_edge_recurrent_izhikevich_delayed(
            params,
            edges,
            n_steps,
            dt_ms,
            key,
            dtype=dtype,
            drive_schedule=drive_schedule,
            silence_mask=silence_mask,
            noise_scale=noise_scale,
            noise_schedule=noise_schedule,
            init_state=init_state,
            step_indices=step_indices,
            record_edge_current=record_edge_current,
            record_current_trace=record_current_trace,
            record_u_trace=record_u_trace,
            record_v=record_v,
            record_sources=record_sources,
            unroll=unroll,
        )

    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)
    n_neurons = params.v0.shape[0]

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    if noise_schedule is None:
        if _is_concrete_zero(noise_scale):
            bulk_noise = None
        else:
            key, noise_key = jax.random.split(key)
            bulk_noise = jax.random.normal(
                noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
            )
    else:
        # 0.5.3 item 3 (P-010): chain-consistent draws supplied by the
        # caller (Model plain path); per-step continuation draws equal
        # these by construction, so chunked == continuous.
        bulk_noise = as_noise_input(noise_schedule, jdtype)
        if bulk_noise.shape != (int(n_steps), int(params.v0.shape[0])):
            raise ValueError(
                "noise_schedule must have shape "
                f"({int(n_steps)}, {int(params.v0.shape[0])}), got {bulk_noise.shape}"
            )

    if init_state is None:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
        )
    else:
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
        )

    # Single schedule path: None is an exact-zero schedule (bit-for-bit
    # legacy trajectory); the record-flag branches differ in outputs, so both
    # bodies stay, each threaded with sched_t exactly once.
    if drive_schedule is None:
        sched = None
    else:
        sched = drive_schedule.astype(jdtype)

    if not isinstance(record_v, bool):
        raise TypeError(f"record_v must be a bool, got {type(record_v).__name__}")
    if not isinstance(record_sources, bool):
        raise TypeError(f"record_sources must be a bool, got {type(record_sources).__name__}")
    record_traces = record_edge_current or record_current_trace or record_u_trace

    has_custom_vq = params.v_lin is not None
    cfg = _EdgeIzhScanConfig(
        n_neurons=int(n_neurons),
        n_steps=int(n_steps),
        unroll=unroll,
        dtype=jnp.dtype(jdtype).name,
        has_custom_vq=has_custom_vq,
        record_v=record_v,
        record_sources=record_sources,
        record_traces=record_traces,
    )
    consts = _EdgeIzhScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if has_custom_vq else None,
        v_const=vq[1] if has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        source_scale=source_scale,
        dt=dt,
        noise_coef=noise_coef,
        pre=pre,
        post=post,
        weight=weight,
        decay=decay,
        s_mask=s_mask,
    )
    final, ys = _run_edge_izh_scan(cfg, consts, init, sched, bulk_noise)
    spikes = ys[0]
    _idx = 1
    voltages = ys[_idx] if record_v else None
    if record_v:
        _idx += 1
    sources = ys[_idx] if record_sources else None
    if record_sources:
        _idx += 1
    if record_traces:
        edge_current_trace, current_trace, u_trace = ys[_idx:]

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
    }
    if record_edge_current:
        final_state["edge_current_trace"] = edge_current_trace
    if record_current_trace:
        final_state["current_trace"] = current_trace
    if record_u_trace:
        final_state["u_trace"] = u_trace
    return voltages, spikes, sources, final_state


class _EdgeIzhScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_edge_izh_scan`."""

    n_neurons: int
    n_steps: int
    unroll: int
    dtype: str
    has_custom_vq: bool
    record_v: bool
    record_sources: bool
    record_traces: bool


class _EdgeIzhScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_edge_izh_scan`."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    noise_coef: jax.Array
    pre: jax.Array
    post: jax.Array
    weight: jax.Array
    decay: jax.Array
    s_mask: jax.Array


@partial(jax.jit, static_argnums=(0,))
def _run_edge_izh_scan(
    cfg: _EdgeIzhScanConfig,
    consts: _EdgeIzhScanConsts,
    init: tuple[jax.Array, ...],
    sched: jax.Array | None,
    bulk_noise: Any,
):
    """Hoisted scan kernel for zero-delay :func:`simulate_edge_recurrent_izhikevich`."""
    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )

    def step(carry, xs_t):
        sched_t, noise_t = xs_t
        v, u, prev_spikes, syn_state = carry
        edge_current = consts.weight * syn_state
        syn = _segment_sum(edge_current, consts.post, cfg.n_neurons)
        sched_term = 0.0 if sched_t is None else sched_t
        noise_term = 0.0 if noise_t is None else consts.noise_coef * noise_t
        current_native = consts.drive + sched_term + syn + noise_term
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du

        # Apply silence_mask
        v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
        spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)

        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
        syn_next = syn_state * consts.decay + spikes[consts.pre]
        ys: tuple[Any, ...] = (spikes,)
        if cfg.record_v:
            ys = ys + (v_reset,)
        if cfg.record_sources:
            source_proxy = _source_proxy_from_components(
                current_native, spikes, consts.source_scale, dtype=jdtype
            )
            ys = ys + (source_proxy,)
        if cfg.record_traces:
            ys = ys + (edge_current, current_native, u_reset)
        return (v_reset, u_reset, spikes, syn_next), ys

    return scan_with_noise(step, init, (sched, bulk_noise), length=cfg.n_steps, unroll=cfg.unroll)


def simulate_edge_recurrent_izhikevich_static_h_k_recovery(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    h_k: jax.Array,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    init_state: "dict | None" = None,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Protocol D1: static ``H_K`` on Izhikevich recovery drive (``dot W=0``).

    Typed map (frozen D1):

    ``du = a * (H_K * b * v - u)``  equivalently ``b_eff = H_K * b``.

    ``H_K`` is constant per neuron for the full run (``dH_K/dt = 0``). When
    ``H_K \\equiv 1``, this reduces to the classical
    :func:`simulate_edge_recurrent_izhikevich` zero-delay kernel (bit-exact target
    with ``noise_scale`` matched). Nonzero edge delays are rejected; use the
    classical delay kernel without RBS for delay studies.
    ``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``); the
    realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``.
    """
    if _edge_delays_any_positive(edges):
        raise ValueError(
            "static H_K recovery kernel requires zero edge delays; "
            "use simulate_edge_recurrent_izhikevich for delayed recurrence"
        )

    jdtype = _dtype_from_policy(dtype)
    h_k_arr = jnp.asarray(h_k, dtype=jdtype)
    n_neurons = params.v0.shape[0]
    if h_k_arr.shape != (n_neurons,):
        raise ValueError(f"h_k must have shape ({n_neurons},), got {h_k_arr.shape}")
    try:
        h_host = np.asarray(jax.device_get(h_k_arr))
    except (jax.errors.TracerArrayConversionError, TypeError, ValueError):
        h_host = None
    if h_host is not None and not bool(np.all(np.isfinite(h_host) & (h_host > 0))):
        raise ValueError("static H_K recovery requires H_K > 0")

    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    key, noise_key = jax.random.split(key)
    bulk_noise = jax.random.normal(
        noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
    )

    if init_state is None:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
        )
    else:
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
        )

    # Single schedule path (None = exact-zero schedule, bit-for-bit legacy).
    if drive_schedule is None:
        sched = jnp.zeros_like(bulk_noise)
    else:
        sched = drive_schedule.astype(jdtype)

    def step(carry, xs_t):
        sched_t, noise_t = xs_t
        v, u, prev_spikes, syn_state = carry
        edge_current = weight * syn_state
        syn = _segment_sum(edge_current, post, n_neurons)
        current_native = drive + sched_t + syn + noise_coef * noise_t
        dv, du = _izhikevich_dv_du_recovery_h_k(v, u, current_native, a, b, h_k_arr, vq=vq)
        v_next = v + dt * dv
        u_next = u + dt * du
        v_next = jnp.where(s_mask > 0.5, v_next, c)
        spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + d, u_next)
        syn_next = syn_state * decay + spikes[pre]
        source_proxy = _source_proxy_from_components(
            current_native, spikes, source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, spikes, syn_next), (
            v_reset,
            u_reset,
            spikes,
            source_proxy,
        )

    final, (voltages, u_trace, spikes, sources) = jax.lax.scan(step, init, xs=(sched, bulk_noise))

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "u_trace": u_trace,
        "H_K_static": h_k_arr,
    }
    return voltages, spikes, sources, final_state


def _advance_h_k_f1_autonomous(
    H: jax.Array,
    dt: jax.Array,
    tau_k_ms: jax.Array,
) -> jax.Array:
    """Protocol D2a: ``tau_K * dH_K/dt = 1 - H_K`` with ``kappa_K = 0`` (Euler)."""
    return H + dt * (1.0 - H) / tau_k_ms


def simulate_edge_recurrent_izhikevich_dynamic_h_k_recovery(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    h_k0: jax.Array,
    tau_k_ms: float,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    init_state: "dict | None" = None,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Protocol D2a: autonomous F1 ``H_K`` relaxation on D1 recovery map.

    Dynamics (frozen D2a):

    ``tau_K * dH_K/dt = 1 - H_K``, ``kappa_K = 0``.

    Coupling (frozen D1): ``du = a * (H_K * b * v - u)``.

    Discrete contract: ``H_K^{n+1} = H_K^n + dt * (1 - H_K^n) / tau_K``.

    When ``H_K \\equiv 1``, ``dH_K/dt = 0`` and the kernel matches the classical
    :func:`simulate_edge_recurrent_izhikevich` zero-delay path (bit-exact target).
    ``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``); the
    realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``.
    """
    if not _holds_tracer(tau_k_ms) and (
        isinstance(tau_k_ms, (bool, np.bool_))
        or not (np.isfinite(float(tau_k_ms)) and float(tau_k_ms) > 0)
    ):
        raise ValueError("tau_k_ms must be > 0")

    if _edge_delays_any_positive(edges):
        raise ValueError("dynamic H_K recovery kernel requires zero edge delays")

    jdtype = _dtype_from_policy(dtype)
    h_k_init = jnp.asarray(h_k0, dtype=jdtype)
    n_neurons = params.v0.shape[0]
    if h_k_init.shape != (n_neurons,):
        raise ValueError(f"h_k0 must have shape ({n_neurons},), got {h_k_init.shape}")
    try:
        h_host = np.asarray(jax.device_get(h_k_init))
    except (jax.errors.TracerArrayConversionError, TypeError, ValueError):
        h_host = None
    if h_host is not None and not bool(np.all(np.isfinite(h_host) & (h_host > 0))):
        raise ValueError("dynamic H_K recovery requires H_K > 0")

    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    tau_k = jnp.asarray(tau_k_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    key, noise_key = jax.random.split(key)
    bulk_noise = jax.random.normal(
        noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
    )

    if init_state is None:
        H0 = h_k_init
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
            H0,
        )
    else:
        H0 = jnp.asarray(init_state.get("H_K", init_state.get("H", h_k_init)), dtype=jdtype)
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
            H0,
        )

    # Single schedule path (None = exact-zero schedule, bit-for-bit legacy).
    if drive_schedule is None:
        sched = jnp.zeros_like(bulk_noise)
    else:
        sched = drive_schedule.astype(jdtype)

    def step(carry, xs_t):
        sched_t, noise_t = xs_t
        v, u, prev_spikes, syn_state, H = carry
        edge_current = weight * syn_state
        syn = _segment_sum(edge_current, post, n_neurons)
        current_native = drive + sched_t + syn + noise_coef * noise_t
        dv, du = _izhikevich_dv_du_recovery_h_k(v, u, current_native, a, b, H, vq=vq)
        v_next = v + dt * dv
        u_next = u + dt * du
        v_next = jnp.where(s_mask > 0.5, v_next, c)
        spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + d, u_next)
        syn_next = syn_state * decay + spikes[pre]
        H_next = _advance_h_k_f1_autonomous(H, dt, tau_k)
        source_proxy = _source_proxy_from_components(
            current_native, spikes, source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, spikes, syn_next, H_next), (
            v_reset,
            u_reset,
            spikes,
            source_proxy,
            H_next,
        )

    final, (voltages, u_trace, spikes, sources, H_trace) = jax.lax.scan(
        step, init, xs=(sched, bulk_noise)
    )

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "u_trace": u_trace,
        "H_K_trace": H_trace,
        "H_K_final": final[4],
        "H_K0": H0,
        "tau_k_ms": tau_k,
    }
    return voltages, spikes, sources, final_state


def simulate_edge_recurrent_izhikevich_owned_h_k_delayed(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    h_k0: jax.Array,
    owner_mask: jax.Array,
    tau_k_ms: float = 100.0,
    dynamic: bool = False,
    gamma_h_enabled: bool = True,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    init_state: "dict | None" = None,
    step_indices: "jax.Array | None" = None,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Protocol E3: owned D1/D2a ``H_K`` on delayed edge-recurrent Izhikevich.

    Coupling (frozen D1): ``du = a * (H_K * b * v - u)`` on all neurons; non-owners
    keep ``H_K \\equiv 1`` so ``b_eff = b``.

    Dynamics on owner support only when ``dynamic=True``:

    ``tau_K * dH_K/dt = 1 - H_K`` (D2a F1 Euler).

    When ``dynamic=False``, ``H_K`` is fixed at ``h_k0`` (E3-null / static reference).

    When ``gamma_h_enabled=False``, ``H_K`` may still evolve but coupling uses
    ``b_eff = b`` (``Gamma_H = I``); used for E5 N1 state-only null arm.

    Non-owner semantics: ``H_K`` is held at the reference coordinate ``1``; the F1
    recurrence is masked off outside ``owner_mask`` (not a separate unallocated
    coordinate).

    Supports finite edge delays (E2 composition) with ``delay_state`` continuation.
    ``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``); the
    realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``.
    """
    if dynamic and not _holds_tracer(tau_k_ms) and (
        isinstance(tau_k_ms, (bool, np.bool_))
        or not (np.isfinite(float(tau_k_ms)) and float(tau_k_ms) > 0)
    ):
        raise ValueError("dynamic owned H_K requires tau_k_ms > 0")

    jdtype = _dtype_from_policy(dtype)
    h_k_init = jnp.asarray(h_k0, dtype=jdtype)
    owner = jnp.asarray(owner_mask, dtype=jdtype)
    n_neurons = params.v0.shape[0]
    if h_k_init.shape != (n_neurons,):
        raise ValueError(f"h_k0 must have shape ({n_neurons},), got {h_k_init.shape}")
    if owner.shape != (n_neurons,):
        raise ValueError(f"owner_mask must have shape ({n_neurons},), got {owner.shape}")

    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    tau_k = jnp.asarray(tau_k_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)
    delay_steps = resolve_edge_delay_steps(edges)
    max_delay = _edge_max_delay_steps(edges)
    bufsize = max_delay + 1

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    key, noise_key = jax.random.split(key)
    bulk_noise = jax.random.normal(
        noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
    )
    time_step_offset = _rbd_continuation_step_offset_array(init_state)
    if init_state is not None and "v" in init_state:
        if max_delay > 0:
            _validate_delayed_init_state(
                init_state,
                bufsize=bufsize,
                n_neurons=n_neurons,
                n_edges=edges.n_edges,
            )
            delay0 = _rbd_delay_state_from_init(
                init_state, bufsize=bufsize, n_neurons=n_neurons, jdtype=jdtype
            )
        else:
            delay0 = jnp.zeros((bufsize, n_neurons), dtype=jdtype)
        H0 = jnp.asarray(init_state.get("H_K", init_state.get("H", h_k_init)), dtype=jdtype)
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
            delay0,
            H0,
        )
    else:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
            jnp.zeros((bufsize, n_neurons), dtype=jdtype),
            h_k_init,
        )

    if step_indices is not None:
        step_indices = jnp.asarray(step_indices, dtype=jnp.int32).reshape(-1)
        if int(step_indices.shape[0]) != int(n_steps):
            raise ValueError(
                "step_indices must have shape (n_steps,) when provided; got "
                f"{step_indices.shape} for n_steps={n_steps}"
            )
    else:
        off = time_step_offset
        if isinstance(off, int):
            step_indices = jnp.arange(off, off + int(n_steps), dtype=jnp.int32)
        else:
            # off may be traced under jit: shift a concrete-length range.
            step_indices = jnp.asarray(off, dtype=jnp.int32) + jnp.arange(
                int(n_steps), dtype=jnp.int32
            )

    one = jnp.asarray(1.0, dtype=jdtype)

    def _coupling_h(H: jax.Array) -> jax.Array:
        return H if gamma_h_enabled else one

    def _h_next(H: jax.Array) -> jax.Array:
        advanced = _advance_h_k_f1_autonomous(H, dt, tau_k)
        return jnp.where(owner > 0.5, advanced, one)

    def step_delayed(carry, xs_t):
        t_idx, noise_t = xs_t
        v, u, prev_spikes, syn_state, spike_hist, H = carry
        edge_current = weight * syn_state
        syn = _segment_sum(edge_current, post, n_neurons)
        current_native = drive + syn + noise_coef * noise_t
        dv, du = _izhikevich_dv_du_recovery_h_k(v, u, current_native, a, b, _coupling_h(H), vq=vq)
        v_next = v + dt * dv
        u_next = u + dt * du
        v_next = jnp.where(s_mask > 0.5, v_next, c)
        spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + d, u_next)
        presyn = _delayed_presynaptic_spikes(spikes, spike_hist, t_idx, pre, delay_steps)
        syn_next = syn_state * decay + presyn
        slot = jnp.mod(t_idx, bufsize)
        spike_hist_next = spike_hist.at[slot].set(spikes)
        H_next = _h_next(H) if dynamic else H
        source_proxy = _source_proxy_from_components(
            current_native, spikes, source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, spikes, syn_next, spike_hist_next, H_next), (
            v_reset,
            spikes,
            source_proxy,
            H_next,
        )

    if drive_schedule is not None:
        sched = drive_schedule.astype(jdtype)

        def step_delayed_sched(carry, xs_t):
            t_idx, sched_t, noise_t = xs_t
            v, u, prev_spikes, syn_state, spike_hist, H = carry
            edge_current = weight * syn_state
            syn = _segment_sum(edge_current, post, n_neurons)
            current_native = drive + sched_t + syn + noise_coef * noise_t
            dv, du = _izhikevich_dv_du_recovery_h_k(v, u, current_native, a, b, _coupling_h(H), vq=vq)
            v_next = v + dt * dv
            u_next = u + dt * du
            v_next = jnp.where(s_mask > 0.5, v_next, c)
            spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
            spikes = spikes_bool.astype(jdtype)
            v_reset = jnp.where(spikes_bool, c, v_next)
            u_reset = jnp.where(spikes_bool, u_next + d, u_next)
            presyn = _delayed_presynaptic_spikes(spikes, spike_hist, t_idx, pre, delay_steps)
            syn_next = syn_state * decay + presyn
            slot = jnp.mod(t_idx, bufsize)
            spike_hist_next = spike_hist.at[slot].set(spikes)
            H_next = _h_next(H) if dynamic else H
            source_proxy = _source_proxy_from_components(
                current_native, spikes, source_scale, dtype=jdtype
            )
            return (v_reset, u_reset, spikes, syn_next, spike_hist_next, H_next), (
                v_reset,
                spikes,
                source_proxy,
                H_next,
            )

        final, (voltages, spikes, sources, H_trace) = jax.lax.scan(
            step_delayed_sched,
            init,
            xs=(step_indices, sched, bulk_noise),
        )
    else:
        final, (voltages, spikes, sources, H_trace) = jax.lax.scan(
            step_delayed, init, xs=(step_indices, bulk_noise)
        )

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "delay_state": final[4],
        "spike_history": final[4],
        "H_K_final": final[5],
        "H_K_trace": H_trace,
        "owner_mask": owner,
        "h_k_non_owner_semantics": ("fixed_reference_H_K_equals_1_with_F1_recurrence_masked_off"),
        "gamma_h_enabled": jnp.asarray(gamma_h_enabled),
        "gamma_h_semantics": (
            "b_eff_equals_H_K_times_b" if gamma_h_enabled else "Gamma_H_identity_b_eff_equals_b"
        ),
        "delay_steps_max": jnp.asarray(max_delay, dtype=jnp.int32),
        "continuation_step_offset": (
            jnp.asarray(time_step_offset, dtype=jnp.int32)
            if int(n_steps) == 0
            else step_indices[-1] + jnp.asarray(1, dtype=jnp.int32)
        ),
    }
    return voltages, spikes, sources, final_state


def _advance_h_a_trace(
    H_A: jax.Array,
    S: jax.Array,
    dt: jax.Array,
    tau_a_ms: jax.Array,
) -> jax.Array:
    """Protocol D2b: ``tau_A * dH_A/dt = -H_A + S`` with ``S in {0, 1}`` (Euler)."""
    return H_A + dt * (-H_A + S) / tau_a_ms


def _advance_h_k_activity_coupled(
    H_K: jax.Array,
    H_A_old: jax.Array,
    dt: jax.Array,
    tau_k_ms: jax.Array,
    kappa_ak: jax.Array,
) -> jax.Array:
    """Protocol D2b: uses **old** ``H_A^n`` in the ``H_K`` update (causal one-step lag)."""
    return H_K + dt * ((1.0 - H_K) + kappa_ak * H_A_old) / tau_k_ms


def simulate_edge_recurrent_izhikevich_activity_h_k_rbd(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    h_a0: jax.Array | None = None,
    h_k0: jax.Array,
    tau_a_ms: float,
    tau_k_ms: float,
    kappa_ak: float,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    init_state: "dict | None" = None,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Protocol D2b: two-coordinate RBS ``[H_A, H_K]`` with node-local spike drive.

    Frozen discrete updates (causal ordering):

    ``S^n``: binary per-neuron spike indicator in ``{0, 1}`` (timestep-independent
    unit event; not scaled by ``dt``).

    ``H_A^{n+1} = H_A^n + dt/tau_A * (-H_A^n + S^n)``

    ``H_K^{n+1} = H_K^n + dt/tau_K * ((1 - H_K^n) + kappa_AK * H_A^n)``

    Emitter coupling at step ``n``: ``b_eff = H_K^n * b`` (D1 map).

    ``kappa_AK = 0`` reduces to D2a ``H_K`` dynamics; ``H_A`` may still evolve from
    local spikes but does not write ``H_K``.
    ``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``); the
    realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``.
    """
    for _name, _val in (("tau_a_ms", tau_a_ms), ("tau_k_ms", tau_k_ms)):
        if not _holds_tracer(_val) and (
            isinstance(_val, (bool, np.bool_))
            or not (np.isfinite(float(_val)) and float(_val) > 0)
        ):
            raise ValueError(f"{_name} must be finite and > 0, got {_val!r}")

    if _edge_delays_any_positive(edges):
        raise ValueError("activity H_K RBD kernel requires zero edge delays")

    jdtype = _dtype_from_policy(dtype)
    n_neurons = params.v0.shape[0]
    h_k_init = jnp.asarray(h_k0, dtype=jdtype)
    if h_k_init.shape != (n_neurons,):
        raise ValueError(f"h_k0 must have shape ({n_neurons},), got {h_k_init.shape}")
    if h_a0 is None:
        h_a_init = jnp.zeros((n_neurons,), dtype=jdtype)
    else:
        h_a_init = jnp.asarray(h_a0, dtype=jdtype)
        if h_a_init.shape != (n_neurons,):
            raise ValueError(f"h_a0 must have shape ({n_neurons},), got {h_a_init.shape}")

    try:
        h_host = np.asarray(jax.device_get(h_k_init))
        ha_host = np.asarray(jax.device_get(h_a_init))
    except (jax.errors.TracerArrayConversionError, TypeError, ValueError):
        h_host = ha_host = None
    if h_host is not None and not bool(np.all(np.isfinite(h_host) & (h_host > 0))):
        raise ValueError("D2b requires H_K > 0")
    if ha_host is not None and not bool(np.all(np.isfinite(ha_host) & (ha_host >= 0))):
        raise ValueError("D2b requires H_A >= 0")

    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    tau_a = jnp.asarray(tau_a_ms, dtype=jdtype)
    tau_k = jnp.asarray(tau_k_ms, dtype=jdtype)
    kappa = jnp.asarray(kappa_ak, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)
    w_initial = weight

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    key, noise_key = jax.random.split(key)
    bulk_noise = jax.random.normal(
        noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
    )

    if init_state is None:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
            h_a_init,
            h_k_init,
        )
    else:
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
            jnp.asarray(init_state.get("H_A", h_a_init), dtype=jdtype),
            jnp.asarray(init_state.get("H_K", h_k_init), dtype=jdtype),
        )

    def _rbd_updates(H_A: jax.Array, H_K: jax.Array, S: jax.Array) -> tuple[jax.Array, jax.Array]:
        H_A_old = H_A
        H_A_next = _advance_h_a_trace(H_A_old, S, dt, tau_a)
        H_K_next = _advance_h_k_activity_coupled(H_K, H_A_old, dt, tau_k, kappa)
        return H_A_next, H_K_next

    # Single schedule path (None = exact-zero schedule, bit-for-bit legacy).
    if drive_schedule is None:
        sched = jnp.zeros_like(bulk_noise)
    else:
        sched = drive_schedule.astype(jdtype)

    def step(carry, xs_t):
        sched_t, noise_t = xs_t
        v, u, prev_spikes, syn_state, H_A, H_K = carry
        edge_current = weight * syn_state
        syn = _segment_sum(edge_current, post, n_neurons)
        current_native = drive + sched_t + syn + noise_coef * noise_t
        dv, du = _izhikevich_dv_du_recovery_h_k(v, u, current_native, a, b, H_K, vq=vq)
        v_next = v + dt * dv
        u_next = u + dt * du
        v_next = jnp.where(s_mask > 0.5, v_next, c)
        spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
        S_n = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + d, u_next)
        syn_next = syn_state * decay + S_n[pre]
        H_A_next, H_K_next = _rbd_updates(H_A, H_K, S_n)
        source_proxy = _source_proxy_from_components(
            current_native, S_n, source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, S_n, syn_next, H_A_next, H_K_next), (
            v_reset,
            u_reset,
            S_n,
            source_proxy,
            H_A_next,
            H_K_next,
            S_n,
        )

    final, outs = jax.lax.scan(step, init, xs=(sched, bulk_noise))

    voltages, u_trace, spikes, sources, H_A_trace, H_K_trace, S_trace = outs
    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "u_trace": u_trace,
        "H_A_trace": H_A_trace,
        "H_K_trace": H_K_trace,
        "H_trace": jnp.stack([H_A_trace, H_K_trace], axis=-1),
        "S_trace": S_trace,
        "H_A_final": final[4],
        "H_K_final": final[5],
        "H_A0": h_a_init,
        "H_K0": h_k_init,
        "tau_a_ms": tau_a,
        "tau_k_ms": tau_k,
        "kappa_ak": kappa,
        "w_initial": w_initial,
        "w_final": weight,
    }
    return voltages, spikes, sources, final_state


RBD_FAMILIES = ("f0", "f1", "f2")
RbdFamily = Literal["f0", "f1", "f2"]


def _validate_rbd_family(family: str) -> str:
    fam = str(family).lower()
    if fam not in RBD_FAMILIES:
        raise ValueError(f"rbd_family must be one of {RBD_FAMILIES}, got {family!r}")
    return fam


def _rbd_restoring_term(family: str, H: jax.Array, *, jdtype: jnp.dtype) -> jax.Array:
    """Restoring term ``R(H)`` in ``tau_H * dH/dt = R(H) + kappa_H * I_rel``."""
    if family == "f0":
        return jnp.zeros_like(H, dtype=jdtype)
    if family == "f1":
        return jnp.ones_like(H, dtype=jdtype) - H
    safe_H = jnp.where(H > 0, H, jnp.ones_like(H, dtype=jdtype))
    return jnp.where(H > 0, (1.0 / safe_H) - 1.0, jnp.nan)


def _rbd_advance_h(
    family: str,
    H: jax.Array,
    I_syn: jax.Array,
    dt: jax.Array,
    tau_h_ms: jax.Array,
    kappa_h: jax.Array,
    i_ref: jax.Array,
    *,
    jdtype: jnp.dtype,
) -> jax.Array:
    """Advance scalar per-neuron RBS by one Euler step (Protocol H1, ``d_H=1``)."""
    if family == "f0":
        return jnp.ones_like(H, dtype=jdtype)
    I_rel = I_syn / i_ref
    R = _rbd_restoring_term(family, H, jdtype=jdtype)
    dH = (R + kappa_h * I_rel) / tau_h_ms
    H_next = H + dt * dH
    if family == "f2":
        valid = (H > 0) & (H_next > 0)
        H_next = jnp.where(valid, H_next, jnp.nan)
    return H_next


def rbd_recurrent_gain(
    family: str,
    H: jax.Array,
    beta_h: jax.Array,
    *,
    jdtype: jnp.dtype,
) -> jax.Array:
    """Typed coupling map ``G_H(H;beta_H)=1+beta_H(H-1)`` on the recurrent current (Protocol H1c-C).

    Neutral cases return 1 exactly: RBD family ``"f0"``, or ``beta_h == 0``, so the
    composed drive reduces to the H-free model. A non-positive gain returns NaN.
    """
    one = jnp.ones_like(H, dtype=jdtype)
    if family == "f0":
        return one
    g = 1.0 + beta_h * (H - 1.0)
    g = jnp.where(beta_h == 0.0, one, g)
    return jnp.where(g > 0, g, jnp.nan)


_rbd_recurrent_gain_affine = rbd_recurrent_gain


def _rbd_compose_native_current(
    I_ext: jax.Array,
    I_rec: jax.Array,
    H: jax.Array,
    family: str,
    beta_h: jax.Array,
    noise: jax.Array,
    *,
    jdtype: jnp.dtype,
) -> jax.Array:
    """``I_drive = I_ext + G_H(H) * I_rec + noise``; ``F_H`` uses pre-gain ``I_rec``."""
    g_h = rbd_recurrent_gain(family, H, beta_h, jdtype=jdtype)
    return I_ext + g_h * I_rec + noise


def _rbd_host_validate_gain_if_concrete(family: str, H0: jax.Array, beta_h: float) -> None:
    if family == "f0" or beta_h == 0.0:
        return
    try:
        h_host = np.asarray(jax.device_get(H0))
    except (jax.errors.TracerArrayConversionError, TypeError, ValueError):
        return
    g0 = 1.0 + beta_h * (h_host - 1.0)
    if not bool(np.all(np.isfinite(g0) & (g0 > 0))):
        raise ValueError(
            "Protocol H1c requires G_H(H;beta_H)>0; nonpositive recurrent gain "
            "invalidates the trajectory"
        )


def _rbd_host_validate_h0_if_concrete(family: str, H0: jax.Array) -> None:
    if family != "f2":
        return
    try:
        h_host = np.asarray(jax.device_get(H0))
    except (jax.errors.TracerArrayConversionError, TypeError, ValueError):
        return
    _rbd_host_validate_h0(family, h_host)


def _rbd_host_validate_h0(family: str, H0_host: np.ndarray) -> None:
    if family == "f2" and not bool(np.all(np.isfinite(H0_host) & (H0_host > 0))):
        raise ValueError(
            "Protocol H F2 requires H>0; nonpositive initial H invalidates the trajectory"
        )


def _rbd_delay_state_from_init(
    init_state: "dict | None",
    *,
    bufsize: int,
    n_neurons: int,
    jdtype: jnp.dtype,
) -> jax.Array:
    """Protocol H2: canonical delay-line state ``delay_state`` (alias ``spike_history``)."""
    if init_state is None:
        return jnp.zeros((bufsize, n_neurons), dtype=jdtype)
    if "delay_state" in init_state:
        return jnp.asarray(init_state["delay_state"], dtype=jdtype)
    if "spike_history" in init_state:
        return jnp.asarray(init_state["spike_history"], dtype=jdtype)
    return jnp.zeros((bufsize, n_neurons), dtype=jdtype)


def _rbd_continuation_step_offset(init_state: "dict | None") -> int:
    return int(np.asarray(_rbd_continuation_step_offset_array(init_state)))


def _rbd_continuation_step_offset_array(init_state: "dict | None") -> int | jax.Array:
    if init_state is None:
        return 0
    if "continuation_step_offset" in init_state:
        return jnp.asarray(init_state["continuation_step_offset"], dtype=jnp.int32)
    if "time_step_offset" in init_state:
        return jnp.asarray(init_state["time_step_offset"], dtype=jnp.int32)
    return jnp.asarray(0, dtype=jnp.int32)


def _validate_delayed_init_state(
    init_state: dict,
    *,
    bufsize: int,
    n_neurons: int,
    n_edges: int,
) -> None:
    required = ("v", "u", "prev_spikes", "syn_state")
    missing = [k for k in required if k not in init_state]
    if missing:
        raise ValueError(
            f"delayed continuation requires init_state keys {list(required)}; missing {missing}"
        )
    if "delay_state" not in init_state and "spike_history" not in init_state:
        raise ValueError("delayed continuation requires delay_state (or legacy spike_history)")
    ds = init_state.get("delay_state", init_state.get("spike_history"))
    ds_shape = getattr(ds, "shape", None)
    if ds_shape is None:
        ds_shape = np.shape(ds)
    if tuple(ds_shape) != (bufsize, n_neurons):
        raise ValueError(
            f"delay_state must have shape ({bufsize}, {n_neurons}), got {tuple(ds_shape)}"
        )
    syn = init_state["syn_state"]
    syn_shape = getattr(syn, "shape", None)
    if syn_shape is None:
        syn_shape = np.shape(syn)
    if tuple(syn_shape) != (n_edges,):
        raise ValueError(f"syn_state must have shape ({n_edges},), got {tuple(syn_shape)}")


def _rbd_validate_delayed_init_state(
    init_state: dict,
    *,
    bufsize: int,
    n_neurons: int,
    n_edges: int,
) -> None:
    _validate_delayed_init_state(
        init_state,
        bufsize=bufsize,
        n_neurons=n_neurons,
        n_edges=n_edges,
    )


def simulate_edge_recurrent_izhikevich_rbd(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    init_state: "dict | None" = None,
    rbd_family: RbdFamily = "f1",
    tau_h_ms: float = 100.0,
    kappa_h: float = 0.0,
    i_ref: float = 1.0,
    beta_h: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Protocol H1: RBD with fixed weights (``d_H=1``, ``dot W=0``).

    Couples the standard edge-recurrent Izhikevich kernel (including Protocol D
    finite delays when ``delay_steps > 0``) to scalar per-neuron RBS ``H_i``.

    **H1c-C (postsynaptic recurrent gain):** native drive is

    ``I_i^drive = I_i^ext + G_H(H_i; beta_H) * I_i^rec + noise``,

    with ``G_H(H; beta_H) = 1 + beta_H (H - 1)``. External drive is untouched.
    ``F_H`` sees **pre-gain** recurrent aggregate ``I_i^rec`` (not
    ``G_H * I_i^rec``). ``beta_H=0`` and ``H=1`` (F0) recover H1a activity.

    ``F_H`` families:

    * **F0**: RBS disabled: ``H_i \\equiv 1``
    * **F1**: ``tau_H * dH_i/dt = (1 - H_i) + kappa_H * I_i^rel``
    * **F2**: ``tau_H * dH_i/dt = (1/H_i - 1) + kappa_H * I_i^rel`` (requires ``H>0``)

    ``I_i^rel = I_i^rec / i_ref`` uses pre-gain recurrent input. Nonpositive
    ``G_H`` propagates non-finite activity (no clip).

    Nonzero delays use the D kernel's spike ring buffer. Protocol H2 continuation
    requires full ``init_state`` including ``delay_state`` (alias
    ``spike_history``) and ``continuation_step_offset`` (global step index at
    segment start).
    ``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``); the
    realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``.
    """
    family = _validate_rbd_family(rbd_family)
    if not _holds_tracer(tau_h_ms) and (
        isinstance(tau_h_ms, (bool, np.bool_))
        or not (np.isfinite(float(tau_h_ms)) and float(tau_h_ms) > 0)
    ):
        raise ValueError("tau_h_ms must be > 0")
    if not _holds_tracer(i_ref) and (
        isinstance(i_ref, (bool, np.bool_))
        or not (np.isfinite(float(i_ref)) and float(i_ref) > 0)
    ):
        raise ValueError("i_ref must be > 0")

    _validate_edge_delays_nonnegative_eager(edges)

    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    tau_h = jnp.asarray(tau_h_ms, dtype=jdtype)
    kappa = jnp.asarray(kappa_h, dtype=jdtype)
    beta = jnp.asarray(beta_h, dtype=jdtype)
    i_ref_arr = jnp.asarray(i_ref, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)
    n_neurons = params.v0.shape[0]

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    if init_state is None:
        H0 = jnp.ones(n_neurons, dtype=jdtype)
    else:
        H0 = jnp.asarray(
            init_state.get("H_final", init_state.get("H", jnp.ones(n_neurons))),
            dtype=jdtype,
        )
    if H0.shape != (n_neurons,):
        raise ValueError(f"H0 must have shape ({n_neurons},), got {H0.shape}")
    _rbd_host_validate_h0_if_concrete(family, H0)
    _rbd_host_validate_gain_if_concrete(family, H0, beta_h)

    key, noise_key = jax.random.split(key)
    bulk_noise = jax.random.normal(
        noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
    )

    use_delays = _edge_delays_any_positive(edges)
    if use_delays:
        delay_steps = resolve_edge_delay_steps(edges)
        max_delay = _edge_max_delay_steps(edges)
        bufsize = max_delay + 1
        time_step_offset = _rbd_continuation_step_offset_array(init_state)
        if init_state is not None and "v" in init_state:
            _rbd_validate_delayed_init_state(
                init_state,
                bufsize=bufsize,
                n_neurons=n_neurons,
                n_edges=edges.n_edges,
            )
            delay0 = _rbd_delay_state_from_init(
                init_state, bufsize=bufsize, n_neurons=n_neurons, jdtype=jdtype
            )
            init = (
                jnp.asarray(init_state["v"], dtype=jdtype),
                jnp.asarray(init_state["u"], dtype=jdtype),
                jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
                jnp.asarray(init_state["syn_state"], dtype=jdtype),
                delay0,
                H0,
            )
        else:
            init = (
                params.v0.astype(jdtype),
                params.u0.astype(jdtype),
                jnp.zeros_like(params.v0, dtype=jdtype),
                jnp.zeros((edges.n_edges,), dtype=jdtype),
                jnp.zeros((bufsize, n_neurons), dtype=jdtype),
                H0,
            )
        if isinstance(time_step_offset, int):
            step_indices = jnp.arange(
                time_step_offset,
                time_step_offset + int(n_steps),
                dtype=jnp.int32,
            )
        else:
            step_indices = jnp.asarray(time_step_offset, dtype=jnp.int32) + jnp.arange(
                int(n_steps), dtype=jnp.int32
            )

        def step_delayed_rbd(carry, xs_t):
            t_idx, noise_t = xs_t
            v, u, prev_spikes, syn_state, spike_hist, H = carry
            edge_current = weight * syn_state
            I_rec = _segment_sum(edge_current, post, n_neurons)
            H_next = _rbd_advance_h(family, H, I_rec, dt, tau_h, kappa, i_ref_arr, jdtype=jdtype)
            current_native = _rbd_compose_native_current(
                drive,
                I_rec,
                H,
                family,
                beta,
                noise_coef * noise_t,
                jdtype=jdtype,
            )
            dv, du = _izhikevich_dv_du(v, u, current_native, a, b, vq=vq)
            v_next = v + dt * dv
            u_next = u + dt * du
            v_next = jnp.where(s_mask > 0.5, v_next, c)
            spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
            spikes = spikes_bool.astype(jdtype)
            v_reset = jnp.where(spikes_bool, c, v_next)
            u_reset = jnp.where(spikes_bool, u_next + d, u_next)
            presyn = _delayed_presynaptic_spikes(spikes, spike_hist, t_idx, pre, delay_steps)
            syn_next = syn_state * decay + presyn
            slot = jnp.mod(t_idx, bufsize)
            spike_hist_next = spike_hist.at[slot].set(spikes)
            source_proxy = _source_proxy_from_components(
                current_native, spikes, source_scale, dtype=jdtype
            )
            return (
                v_reset,
                u_reset,
                spikes,
                syn_next,
                spike_hist_next,
                H_next,
            ), (v_reset, spikes, source_proxy, H_next)

        if drive_schedule is not None:
            sched = drive_schedule.astype(jdtype)

            def step_delayed_rbd_sched(carry, xs_t):
                t_idx, sched_t, noise_t = xs_t
                v, u, prev_spikes, syn_state, spike_hist, H = carry
                edge_current = weight * syn_state
                I_rec = _segment_sum(edge_current, post, n_neurons)
                H_next = _rbd_advance_h(
                    family, H, I_rec, dt, tau_h, kappa, i_ref_arr, jdtype=jdtype
                )
                current_native = _rbd_compose_native_current(
                    drive + sched_t,
                    I_rec,
                    H,
                    family,
                    beta,
                    noise_coef * noise_t,
                    jdtype=jdtype,
                )
                dv, du = _izhikevich_dv_du(v, u, current_native, a, b, vq=vq)
                v_next = v + dt * dv
                u_next = u + dt * du
                v_next = jnp.where(s_mask > 0.5, v_next, c)
                spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
                spikes = spikes_bool.astype(jdtype)
                v_reset = jnp.where(spikes_bool, c, v_next)
                u_reset = jnp.where(spikes_bool, u_next + d, u_next)
                presyn = _delayed_presynaptic_spikes(spikes, spike_hist, t_idx, pre, delay_steps)
                syn_next = syn_state * decay + presyn
                slot = jnp.mod(t_idx, bufsize)
                spike_hist_next = spike_hist.at[slot].set(spikes)
                source_proxy = _source_proxy_from_components(
                    current_native, spikes, source_scale, dtype=jdtype
                )
                return (
                    v_reset,
                    u_reset,
                    spikes,
                    syn_next,
                    spike_hist_next,
                    H_next,
                ), (v_reset, spikes, source_proxy, H_next)

            final, (voltages, spikes, sources, H_trace) = jax.lax.scan(
                step_delayed_rbd_sched,
                init,
                xs=(step_indices, sched, bulk_noise),
            )
        else:
            final, (voltages, spikes, sources, H_trace) = jax.lax.scan(
                step_delayed_rbd,
                init,
                xs=(step_indices, bulk_noise),
            )

        final_state = {
            "v": final[0],
            "u": final[1],
            "prev_spikes": final[2],
            "syn_state": final[3],
            "delay_state": final[4],
            "spike_history": final[4],
            "delay_steps_max": jnp.asarray(max_delay, dtype=jnp.int32),
            "continuation_step_offset": jnp.asarray(time_step_offset, dtype=jnp.int32)
            + jnp.asarray(int(n_steps), dtype=jnp.int32),
            "H_final": final[5],
            "H_trace": H_trace,
            "tau_h_ms": tau_h,
            "kappa_h": kappa,
            "beta_h": beta,
            "i_ref": i_ref_arr,
            "w_fixed": weight,
        }
        return voltages, spikes, sources, final_state

    if init_state is None or "v" not in init_state:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
            H0,
        )
    else:
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
            H0,
        )

    time_step_offset = _rbd_continuation_step_offset_array(init_state)

    # Single schedule path (None = exact-zero schedule, bit-for-bit legacy).
    if drive_schedule is None:
        sched = jnp.zeros_like(bulk_noise)
    else:
        sched = drive_schedule.astype(jdtype)

    def step_rbd(carry, xs_t):
        sched_t, noise_t = xs_t
        v, u, prev_spikes, syn_state, H = carry
        edge_current = weight * syn_state
        I_rec = _segment_sum(edge_current, post, n_neurons)
        H_next = _rbd_advance_h(family, H, I_rec, dt, tau_h, kappa, i_ref_arr, jdtype=jdtype)
        current_native = _rbd_compose_native_current(
            drive + sched_t,
            I_rec,
            H,
            family,
            beta,
            noise_coef * noise_t,
            jdtype=jdtype,
        )
        dv, du = _izhikevich_dv_du(v, u, current_native, a, b, vq=vq)
        v_next = v + dt * dv
        u_next = u + dt * du
        v_next = jnp.where(s_mask > 0.5, v_next, c)
        spikes_bool = (v_next >= 30.0) & (s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + d, u_next)
        syn_next = syn_state * decay + spikes[pre]
        source_proxy = _source_proxy_from_components(
            current_native, spikes, source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, spikes, syn_next, H_next), (
            v_reset,
            spikes,
            source_proxy,
            H_next,
        )

    final, (voltages, spikes, sources, H_trace) = jax.lax.scan(
        step_rbd, init, xs=(sched, bulk_noise)
    )

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "continuation_step_offset": jnp.asarray(time_step_offset, dtype=jnp.int32)
        + jnp.asarray(int(n_steps), dtype=jnp.int32),
        "H_final": final[4],
        "H_trace": H_trace,
        "tau_h_ms": tau_h,
        "kappa_h": kappa,
        "beta_h": beta,
        "i_ref": i_ref_arr,
        "w_fixed": weight,
    }
    return voltages, spikes, sources, final_state


def simulate_edge_recurrent_izhikevich_homeostatic(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    noise_schedule: "jax.Array | None" = None,
    init_state: "dict | None" = None,
    # Homeostasis control parameters (all defaulted; k_gain=0 disables)
    r_star: float = 0.05,
    tau_r_ms: float = 300.0,
    alpha: float = 1.0,
    k_gain: float = 1.0,
    g_min: float = -12.0,
    g_max: float = 8.0,
    r_max: float = 1.0,
    # Homeostatic synaptic plasticity (off when eta == 0):
    #   dw_{j->i} = eta * (r_star - r_i) * x_j   (homeostatic sign: inputs to an
    #   over-active post-neuron i downscale; to a silent one upscale). x_j is a
    #   presynaptic activity trace (tau_x_ms). Clipping preserves each edge's
    #   baseline sign: [max(w_min, 0), max(w_max, 0)] for excitatory edges and
    #   [min(w_min, 0), min(w_max, 0)] for inhibitory edges.
    eta: float = 0.0,
    tau_x_ms: float = 100.0,
    w_min: float = -10.0,
    w_max: float = 10.0,
    # Hard state bounds (numerical-stability safety net; set far outside normal
    # Izhikevich dynamics so they never alter physiological behaviour, only catch
    # overflow/underflow). With these, every step stays finite in float32 for any
    # finite, or even +/-inf, input current. v upper is already caught by the
    # spike reset; these guarantee the lower/recovery/synaptic state too.
    v_floor: float = -150.0,
    v_ceiling: float = 100.0,
    u_abs_max: float = 2000.0,
    syn_abs_max: float = 1.0e4,
    record_weight_trace: bool = True,
    unroll: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Simulate Izhikevich emitters with sparse recurrent synapses and per-neuron homeostasis.

    Adds a slow activity trace `r_i` per neuron that generates a homeostatic excitability
    bias `g_i = clip(k_gain * (r_star - r_i), g_min, g_max)` added to input current.

    Behavior: firing → r_i↑ → g_i↓ (harder to fire); quiet → r_i leaks → g_i↑ (subsidy floor).
    Never forces spikes; g_i only biases input. Unconditionally stable via exponential leak
    and bounded clipping.

    Args:
        params, edges, n_steps, dt_ms, key: as in simulate_edge_recurrent_izhikevich
        dtype, drive_schedule, silence_mask, noise_scale: as in simulate_edge_recurrent_izhikevich
        (``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``);
        the realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``)
        noise_schedule: optional exact per-step unit-noise array (chain schedule from the
            Model path); None keeps the legacy bulk draw, bit-identical.
        r_star: target activity trace (default 0.05, ~expected spikes/step)
        tau_r_ms: slow leak timescale in ms (default 300, >> dt for stability)
        alpha: per-spike jump in r_i (default 1.0)
        k_gain: homeostatic restoring gain (0 = disabled, default 1.0; a gentle
            nudge that keeps rates in-band and synchrony low). This is a one-sided
            damper, not a bidirectional rate-setpoint controller: it can suppress
            firing below baseline but cannot reliably drive it above baseline
            (verified: the activity trace r settles well above any small r_star,
            so g=clip(k_gain*(r_star-r)) stays negative in practice; raising
            r_star/g_max doesn't change this). At the default tau_r_ms=300,
            suppression stays smooth up to about k_gain~1.5-2.0; beyond
            k_gain~2.5 the population enters a bursty bang-bang relaxation
            oscillation (full-silence windows recurring on a tau_r_ms-scale
            period) rather than settling to a lower mean rate. Check a
            20-100ms-windowed rate trace, not just the mean, before treating a
            high-k_gain result as a smooth target.
        g_min, g_max: clipped excitability bias bounds (default [-12, 8])
        r_max: clipped trace bound (default 1.0)
        eta: rate of synaptic scaling, ``dw/dt = eta (r_star - r_post) x_pre`` (default 0: weights
            stay fixed). Must be a concrete number; it selects the code path.
        tau_x_ms: time constant of the presynaptic trace ``x_pre`` in ms (default 100)
        w_min, w_max: weight bounds when ``eta != 0`` (defaults -10, 10), scalars or one value per
            edge. Each weight keeps its sign: a positive weight stays in ``[w_min, w_max]`` with
            both ends raised to at least 0, a negative one with both ends lowered to at most 0.
            So ``w_min > 0`` sets every inhibitory weight to 0, and ``w_max < 0`` every
            excitatory one. ``w_min > w_max`` raises ``ValueError``; the check is skipped when a
            bound is traced.

    Returns:
        (voltages, spikes, sources, diagnostics_dict) where diagnostics_dict includes
        "g_bias" (shape [n_steps, n_neurons]) and "r_trace" (shape [n_steps, n_neurons]).
    """

    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_ms)
    n_neurons = params.v0.shape[0]

    if not isinstance(record_weight_trace, bool):
        raise TypeError(
            f"record_weight_trace must be a bool, got {type(record_weight_trace).__name__}"
        )
    # Homeostasis parameters (cast to dtype)
    if not _holds_tracer(tau_r_ms) and (
        isinstance(tau_r_ms, (bool, np.bool_))
        or not (np.isfinite(float(tau_r_ms)) and float(tau_r_ms) > 0)
    ):
        raise ValueError(f"tau_r_ms must be finite and > 0, got {tau_r_ms!r}")
    r_star_arr = jnp.asarray(r_star, dtype=jdtype)
    tau_r = jnp.asarray(tau_r_ms, dtype=jdtype)
    decay_r = jnp.exp(-dt / tau_r)  # unconditionally stable (in (0,1))
    alpha_arr = jnp.asarray(alpha, dtype=jdtype)
    k_gain_arr = jnp.asarray(k_gain, dtype=jdtype)
    g_min_arr = jnp.asarray(g_min, dtype=jdtype)
    g_max_arr = jnp.asarray(g_max, dtype=jdtype)
    r_max_arr = jnp.asarray(r_max, dtype=jdtype)
    # Hard state bounds (cast once; applied to the carried state every step).
    v_floor_arr = jnp.asarray(v_floor, dtype=jdtype)
    v_ceiling_arr = jnp.asarray(v_ceiling, dtype=jdtype)
    u_abs_max_arr = jnp.asarray(u_abs_max, dtype=jdtype)
    syn_abs_max_arr = jnp.asarray(syn_abs_max, dtype=jdtype)

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    if noise_schedule is None:
        key, noise_key = jax.random.split(key)
        bulk_noise = jax.random.normal(
            noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
        )
    else:
        # 0.5.3 item 3 (P-010 follow-up): chain-consistent draws supplied by
        # the Model path so the k_gain=0 null matches the baseline exactly.
        # None keeps the legacy bulk draw, bit-identical.
        bulk_noise = as_noise_input(noise_schedule, jdtype)
        if bulk_noise.shape != (int(n_steps), int(params.v0.shape[0])):
            raise ValueError(
                "noise_schedule must have shape "
                f"({int(n_steps)}, {int(params.v0.shape[0])}), got {bulk_noise.shape}"
            )

    # Carry includes r_i (activity trace). When ``init_state`` is given (the
    # ``final_state`` dict returned by a previous call) the carry resumes from it,
    # enabling exact pause/resume / continuous chunked simulation through the public
    # API. Otherwise it starts from params.v0/u0 with zero synapses and r=r_star.
    if init_state is not None:
        _r0 = init_state.get("r_final")
        if _r0 is None:
            _rt = jnp.asarray(init_state["r_trace"], dtype=jdtype)
            _r0 = _rt[-1] if _rt.ndim == 2 else _rt  # accept full trajectory or final vector
        init = (
            jnp.asarray(init_state["v"], dtype=jdtype),
            jnp.asarray(init_state["u"], dtype=jdtype),
            jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
            jnp.asarray(init_state["syn_state"], dtype=jdtype),
            jnp.asarray(_r0, dtype=jdtype),
        )
    else:
        init = (
            params.v0.astype(jdtype),
            params.u0.astype(jdtype),
            jnp.zeros_like(params.v0, dtype=jdtype),
            jnp.zeros((edges.n_edges,), dtype=jdtype),
            jnp.full((n_neurons,), r_star, dtype=jdtype),  # r_i initialized to r_star
        )

    # Homeostatic synaptic plasticity engages only when eta != 0; otherwise the
    # existing (byte-identical) non-plastic scan runs. eta is a Python-level kwarg,
    # so this is a trace-time branch (no jit conditional).
    if not _holds_tracer(eta) and (
        isinstance(eta, (bool, np.bool_)) or not np.isfinite(float(eta))
    ):
        raise ValueError(f"eta must be finite and numeric, got {eta!r}")
    enable_plasticity = float(eta) != 0.0
    if enable_plasticity:
        # A traced bound (jit, grad or vmap over w_min or w_max) has no value to check here.
        for _bname, _bval in (("w_min", w_min), ("w_max", w_max)):
            if not _holds_tracer(_bval) and not bool(
                np.all(np.isfinite(np.asarray(_bval, dtype=np.float64)))
            ):
                raise ValueError(f"{_bname} must be finite, got {_bval!r}")
        if not _holds_tracer(w_min, w_max) and np.any(np.asarray(w_min) > np.asarray(w_max)):
            raise ValueError(f"w_min ({w_min}) must be <= w_max ({w_max})")
        if not _holds_tracer(tau_x_ms) and (
            isinstance(tau_x_ms, (bool, np.bool_))
            or not (np.isfinite(float(tau_x_ms)) and float(tau_x_ms) > 0)
        ):
            raise ValueError(f"tau_x_ms must be finite and > 0, got {tau_x_ms!r}")
        eta_arr: jax.Array | None = jnp.asarray(eta, dtype=jdtype)
        decay_x: jax.Array | None = jnp.exp(-dt / jnp.asarray(tau_x_ms, dtype=jdtype))
        w_min_arr = jnp.asarray(w_min, dtype=jdtype)
        w_max_arr = jnp.asarray(w_max, dtype=jdtype)
        exc_mask = _excitatory_edges(weight, resolve_receptor_index(edges))
        zero = jnp.asarray(0.0, dtype=jdtype)
        w_lo: jax.Array | None = jnp.where(
            exc_mask, jnp.maximum(w_min_arr, zero), jnp.minimum(w_min_arr, zero)
        )
        w_hi: jax.Array | None = jnp.where(
            exc_mask, jnp.maximum(w_max_arr, zero), jnp.minimum(w_max_arr, zero)
        )
        if init_state is not None and "w" in init_state:
            w0 = jnp.asarray(init_state["w"], dtype=jdtype)
        else:
            w0 = weight
        if init_state is not None and "x" in init_state:
            x0 = jnp.asarray(init_state["x"], dtype=jdtype)
        else:
            x0 = jnp.zeros((n_neurons,), dtype=jdtype)
        init_scan: tuple[jax.Array, ...] = (*init, w0, x0)
    else:
        eta_arr = None
        decay_x = None
        w_lo = None
        w_hi = None
        init_scan = init

    sched = (
        jnp.zeros((int(n_steps), n_neurons), dtype=jdtype)
        if drive_schedule is None
        else drive_schedule.astype(jdtype)
    )
    has_custom_vq = params.v_lin is not None
    cfg = _EdgeIzhHomScanConfig(
        n_neurons=int(n_neurons),
        n_steps=int(n_steps),
        unroll=unroll,
        dtype=jnp.dtype(jdtype).name,
        has_custom_vq=has_custom_vq,
        enable_plasticity=enable_plasticity,
        record_weight_trace=record_weight_trace,
    )
    consts = _EdgeIzhHomScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if has_custom_vq else None,
        v_const=vq[1] if has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        source_scale=source_scale,
        dt=dt,
        noise_coef=noise_coef,
        pre=pre,
        post=post,
        weight=weight,
        decay=decay,
        s_mask=s_mask,
        r_star=r_star_arr,
        decay_r=decay_r,
        alpha=alpha_arr,
        k_gain=k_gain_arr,
        g_min=g_min_arr,
        g_max=g_max_arr,
        r_max=r_max_arr,
        v_floor=v_floor_arr,
        v_ceiling=v_ceiling_arr,
        u_abs_max=u_abs_max_arr,
        syn_abs_max=syn_abs_max_arr,
        eta=eta_arr,
        decay_x=decay_x,
        w_lo=w_lo,
        w_hi=w_hi,
    )
    final, scan_outputs = _run_edge_izh_hom_scan(cfg, consts, init_scan, sched, bulk_noise)
    if enable_plasticity and record_weight_trace:
        voltages, spikes, sources, g_bias, r_trace, w_trace = scan_outputs
    else:
        voltages, spikes, sources, g_bias, r_trace = scan_outputs
        w_trace = None

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "r_trace": final[4],
    }
    if enable_plasticity:
        final_state["w"] = final[5]  # final plastic edge weights (n_edges,)
        final_state["x"] = final[6]  # final presynaptic trace (n_neurons,)

    diagnostics_dict = {
        **final_state,
        "r_final": final[4],  # final r_i (N,), distinct from the (T,N) r_trace below
        "g_bias": g_bias,
        "r_trace": r_trace,  # full per-step trajectory (n_steps, n_neurons)
    }
    if enable_plasticity:
        diagnostics_dict["w_final"] = final[5]
        if record_weight_trace:
            diagnostics_dict["w_trace"] = w_trace  # (n_steps, n_edges) plastic-weight trajectory

    return voltages, spikes, sources, diagnostics_dict


class _EdgeIzhHomScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_edge_izh_hom_scan`."""

    n_neurons: int
    n_steps: int
    unroll: int
    dtype: str
    has_custom_vq: bool
    enable_plasticity: bool
    record_weight_trace: bool


class _EdgeIzhHomScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_edge_izh_hom_scan`."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    noise_coef: jax.Array
    pre: jax.Array
    post: jax.Array
    weight: jax.Array
    decay: jax.Array
    s_mask: jax.Array
    r_star: jax.Array
    decay_r: jax.Array
    alpha: jax.Array
    k_gain: jax.Array
    g_min: jax.Array
    g_max: jax.Array
    r_max: jax.Array
    v_floor: jax.Array
    v_ceiling: jax.Array
    u_abs_max: jax.Array
    syn_abs_max: jax.Array
    eta: jax.Array | None
    decay_x: jax.Array | None
    w_lo: jax.Array | None
    w_hi: jax.Array | None


@partial(jax.jit, static_argnums=(0,))
def _run_edge_izh_hom_scan(
    cfg: _EdgeIzhHomScanConfig,
    consts: _EdgeIzhHomScanConsts,
    init: tuple[jax.Array, ...],
    sched: jax.Array,
    bulk_noise: Any,
):
    """Hoisted scan kernel for :func:`simulate_edge_recurrent_izhikevich_homeostatic`."""
    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )

    def _bound_state(v_s, u_s, syn_s):
        return (
            jnp.clip(v_s, consts.v_floor, consts.v_ceiling),
            jnp.clip(u_s, -consts.u_abs_max, consts.u_abs_max),
            jnp.clip(syn_s, -consts.syn_abs_max, consts.syn_abs_max),
        )

    if cfg.enable_plasticity:

        def step_plastic(carry, xs_t):
            """Homeostasis + online homeostatic synaptic plasticity."""
            sched_t, noise_t = xs_t
            v, u, prev_spikes, syn_state, r, w, x = carry
            edge_current = w * syn_state  # plastic weights
            syn = _segment_sum(edge_current, consts.post, cfg.n_neurons)
            g = jnp.clip(consts.k_gain * (consts.r_star - r), consts.g_min, consts.g_max)
            current_native = consts.drive + sched_t + syn + consts.noise_coef * noise_t + g
            dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
            v_next = v + consts.dt * dv
            u_next = u + consts.dt * du
            v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
            spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
            spikes = spikes_bool.astype(jdtype)
            v_reset = jnp.where(spikes_bool, consts.c, v_next)
            u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
            syn_next = syn_state * consts.decay + spikes[consts.pre]
            r_next = jnp.clip(
                consts.r_star + (r - consts.r_star) * consts.decay_r + consts.alpha * spikes,
                0.0,
                consts.r_max,
            )
            x_next = x * consts.decay_x + spikes  # presynaptic trace
            # Homeostatic synaptic scaling: dw = eta*(r* - r_post)*x_pre, clipped without crossing zero.
            dw = consts.eta * (consts.r_star - r_next[consts.post]) * x_next[consts.pre]
            w_next = jnp.clip(w + consts.dt * dw, consts.w_lo, consts.w_hi)
            v_reset, u_reset, syn_next = _bound_state(v_reset, u_reset, syn_next)
            source_proxy = _source_proxy_from_components(
                current_native, spikes, consts.source_scale, dtype=jdtype
            )
            outputs: tuple[Any, ...] = (v_reset, spikes, source_proxy, g, r_next)
            if cfg.record_weight_trace:
                outputs = (*outputs, w_next)
            return (v_reset, u_reset, spikes, syn_next, r_next, w_next, x_next), outputs

        return scan_with_noise(step_plastic, init, (sched, bulk_noise), unroll=cfg.unroll)

    def step(carry, xs_t):
        """Step with homeostasis (None schedule = exact-zero schedule)."""
        sched_t, noise_t = xs_t
        v, u, prev_spikes, syn_state, r = carry

        # Synaptic current
        edge_current = consts.weight * syn_state
        syn = _segment_sum(edge_current, consts.post, cfg.n_neurons)

        # Homeostatic excitability bias: tax hyperactive, subsidize silent
        g = jnp.clip(consts.k_gain * (consts.r_star - r), consts.g_min, consts.g_max)

        # Effective input current
        current_native = consts.drive + sched_t + syn + consts.noise_coef * noise_t + g

        # Izhikevich dynamics
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du

        # Apply silence_mask
        v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
        spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)

        # Reset voltage and recovery variable on spike
        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)

        # Update synaptic state
        syn_next = syn_state * consts.decay + spikes[consts.pre]

        # Update activity trace: slow leak toward r_star, jump on spike
        r_next = jnp.clip(
            consts.r_star + (r - consts.r_star) * consts.decay_r + consts.alpha * spikes,
            0.0,
            consts.r_max,
        )

        # Hard state bounds: overflow/underflow guard (no effect in normal regime)
        v_reset, u_reset, syn_next = _bound_state(v_reset, u_reset, syn_next)

        # Proxy current for field source
        source_proxy = _source_proxy_from_components(
            current_native, spikes, consts.source_scale, dtype=jdtype
        )

        return (v_reset, u_reset, spikes, syn_next, r_next), (
            v_reset,
            spikes,
            source_proxy,
            g,
            r_next,
        )

    return scan_with_noise(step, init, (sched, bulk_noise), unroll=cfg.unroll)


# Default per-cell-type relative size used by HDP's size-scaled input-current
# time constant (tau_i = tau_0_ms * size_i**3). Matches the canonical E:I size
# ratio used elsewhere in jaxfne (large E somas integrate slower than small
# interneurons); not a calibrated morphological measurement.
DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE: dict[str, float] = {
    "E": 5.0,
    "PV": 1.0,
    "Inl": 1.0,
    "SST": 1.5,
    "Ing": 1.5,
    "VIP": 1.5,
    # Explicit alias of VIP, matching IZHIKEVICH_CELL_TYPE_DEFAULTS["I"].
    "I": 1.5,
}


@lru_cache(maxsize=64)
def _hdp_size_scale_array_np(
    labels: tuple[str, ...],
    overrides: tuple[tuple[str, float], ...],
    dtype_name: str,
) -> np.ndarray:
    """Python-loop lookup, cached by (labels, overrides, dtype).

    ``labels`` is the same static tuple across every ``simulate()`` call on a
    given tensor (construct-time metadata, not traced), so repeated calls --
    the common case in tuning/sweep loops -- hit this cache instead of
    re-running an O(n_neurons) Python loop every time.
    """
    table = dict(DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE)
    table.update(dict(overrides))
    return np.asarray([float(table.get(name, 1.0)) for name in labels], dtype=dtype_name)


def _hdp_size_scale_array(
    labels: tuple[str, ...],
    size_scale_by_cell_type: "Mapping[str, float] | None",
    dtype: jnp.dtype,
) -> jax.Array:
    overrides = tuple(sorted(size_scale_by_cell_type.items())) if size_scale_by_cell_type else ()
    dtype_name = jnp.dtype(dtype).name
    return jnp.asarray(_hdp_size_scale_array_np(tuple(labels), overrides, dtype_name))


def _validate_recording_budget(
    record_stride,
    record_h_subset,
    record_w_subset,
    *,
    n_neurons: int,
    n_edges: int,
    record_weight_trace: bool,
    allow_h_subset: bool = True,
):
    """0.5.3 item 2: validate declared H/W recording budgets. Fail closed.

    Returns ``(stride, h_idx, w_idx)`` with subsets as host int64 arrays or
    None. Full recording (stride 1, subsets None) is the default and returns
    the inputs untouched downstream.
    """
    if isinstance(record_stride, bool) or not isinstance(record_stride, (int, np.integer)):
        raise ValueError(f"record_stride must be a positive integer; got {record_stride!r}")
    stride = int(record_stride)
    if stride < 1:
        raise ValueError(f"record_stride must be a positive integer; got {record_stride!r}")

    def _norm_subset(sub, size, name):
        if sub is None:
            return None
        arr = np.asarray(sub)
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"{name} must be a 1D integer index array; got shape {arr.shape} dtype {arr.dtype}"
            )
        if arr.size == 0:
            raise ValueError(f"{name} must be non-empty (None records all)")
        idx = arr.astype(np.int64)
        if bool((idx < 0).any()) or bool((idx >= int(size)).any()):
            raise ValueError(f"{name} indices out of range for size {int(size)}")
        return idx

    h_idx = _norm_subset(record_h_subset, n_neurons, "record_h_subset")
    if h_idx is not None and not allow_h_subset:
        raise ValueError(
            "record_h_subset selects per-neuron H coordinates, which do not "
            "exist under population H locality (H has no neuron axis)"
        )
    w_idx = _norm_subset(record_w_subset, n_edges, "record_w_subset")
    if w_idx is not None and not bool(record_weight_trace):
        raise ValueError(
            "record_w_subset requires record_weight_trace=True (no W trace is recorded to subset)"
        )
    return stride, h_idx, w_idx


def _decimate_hw_traces(H_trace, w_trace, record_stride, h_idx, w_idx):
    """0.5.3 item 2: keep declared H/W recording frames (post-scan slice).

    Kept frame j equals the full-trace frame at that index exactly; the
    dynamics that produced the traces are untouched. With defaults
    (stride 1, subsets None) the inputs are returned unchanged.
    """
    if int(record_stride) == 1 and h_idx is None and w_idx is None:
        return H_trace, w_trace
    Hk = H_trace[:: int(record_stride)]
    if h_idx is not None:
        Hk = jnp.take(Hk, jnp.asarray(h_idx), axis=1)
    Wk = w_trace
    if w_trace is not None:
        Wk = w_trace[:: int(record_stride)]
        if w_idx is not None:
            Wk = jnp.take(Wk, jnp.asarray(w_idx), axis=1)
    return Hk, Wk


def _scan_hw_strided(
    step_fn, init, xs, n_steps: int, stride: int, hw_indices: tuple[int, ...], *, unroll: int = 1
):
    """Run ``jax.lax.scan`` while emitting H/W traces only every ``stride`` steps.

    When ``stride > 1`` and ``n_steps % stride == 0``, uses a two-level chunked
    ``lax.scan`` over ``(n_steps // stride, stride)`` capturing step 0 of each
    chunk (matching ``[::stride]``) so full-length ``H_trace`` / ``w_trace`` are
    never materialized. Falls back to flat scan + slice otherwise.
    """
    unroll = validate_scan_unroll(unroll)
    if stride <= 1 or n_steps % stride != 0:
        final, scan_outputs = scan_with_noise(step_fn, init, xs, unroll=unroll)
        if stride > 1:
            hw_set = set(hw_indices)
            scan_outputs = tuple(
                out[::stride] if i in hw_set else out
                for i, out in enumerate(scan_outputs)
            )
        return final, scan_outputs

    n_chunks = n_steps // stride
    hw_set = set(hw_indices)
    # A strided H/W run keeps its two-level scan over a dense noise array.
    xs = tuple(x.dense() if isinstance(x, NoiseChain) else x for x in xs)
    xs_chunks = jax.tree_util.tree_map(
        lambda a: a.reshape((n_chunks, stride) + a.shape[1:]), xs
    )

    def _outer(carry, xs_chunk):
        x0 = jax.tree_util.tree_map(lambda a: a[0], xs_chunk)
        carry, out0 = step_fn(carry, x0)
        rest_idx = [i for i in range(len(out0)) if i not in hw_set]
        hw0 = tuple(out0[i] for i in hw_indices)
        rest0 = tuple(out0[i] for i in rest_idx)
        xs_rest = jax.tree_util.tree_map(lambda a: a[1:], xs_chunk)

        def _inner(c, x):
            c_next, o = step_fn(c, x)
            return c_next, tuple(o[i] for i in rest_idx)

        carry, rest_tail = jax.lax.scan(_inner, carry, xs_rest, unroll=unroll)
        rest_chunk = jax.tree_util.tree_map(
            lambda a0, at: jnp.concatenate([a0[None, ...], at], axis=0),
            rest0,
            rest_tail,
        )
        return carry, (rest_chunk, hw0)

    final, (rest_chunks, hw_strided) = jax.lax.scan(_outer, init, xs_chunks)
    rest_flat = jax.tree_util.tree_map(
        lambda a: a.reshape((n_steps,) + a.shape[2:]), rest_chunks
    )
    hw_map = {idx: hw_strided[k] for k, idx in enumerate(hw_indices)}
    rest_iter = iter(rest_flat)
    n_out = len(hw_indices) + len(rest_flat)
    scan_outputs = tuple(hw_map[i] if i in hw_map else next(rest_iter) for i in range(n_out))
    return final, scan_outputs


def simulate_edge_recurrent_izhikevich_hdp(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    noise_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
    init_state: "dict | None" = None,
    # Hidden-state Dependent Plasticity (HDP) parameters. With the default
    # zero H-driving terms, H_i stays at its 1.0 initial value and the
    # difference/product weight term is null regardless of K_HDP. This is the
    # default H-state/weight-term null, not a general full-system equivalence.
    H_min: float = 0.1,
    H_max: float = 10.0,
    tau_0_ms: float = 100.0,
    size_scale_by_cell_type: "Mapping[str, float] | None" = None,
    size_scale_override: "jax.Array | None" = None,
    alpha: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    delta: float = 0.0,
    C_spike: float = 0.0,
    K_HDP: float = 1.0,
    K_ctrl: float = 0.0,
    K_w_ctrl: float = 0.0,
    rho_passive: float = 0.0,
    barrier_c: float = 0.0,
    barrier_d: float = 0.0,
    barrier_eps: float = 1.0e-3,
    w_floor: float = 1.0e-3,
    w_ceiling: float = 50.0,
    v_floor: float = -150.0,
    v_ceiling: float = 100.0,
    u_abs_max: float = 2000.0,
    syn_abs_max: float = 1.0e4,
    record_dH_components: bool = False,
    record_edge_current: bool = False,
    record_weight_trace: bool = True,
    record_stride: int = 1,
    record_h_subset: "jax.Array | None" = None,
    record_w_subset: "jax.Array | None" = None,
    H_boost_gain: float = 0.0,
    hdp_rule: str = "signed_linear",
    h_state_dim: int = 1,
    h_state_readout: "jax.Array | None" = None,
    h_state_coupling: "jax.Array | None" = None,
    h_state_locality: "str | None" = None,
    controller_B: "jax.Array | None" = None,
    controller_lambda: float | None = None,
    controller_tau_H_s: float | None = None,
    controller_tau_theta_s: float | None = None,
    controller_rate_setpoint_E_hz: float | None = None,
    controller_rate_setpoint_I_hz: float | None = None,
    controller_theta_S_init: "Sequence[float] | None" = None,
    m_ei_edge_mask: "jax.Array | None" = None,
    e_neuron_mask: "jax.Array | None" = None,
    theta_m_EI_bounds: "tuple[float, float]" = (0.1, 5.0),
    theta_eta_a_bounds: "tuple[float, float]" = (0.25, 4.0),
    enable_boundary_stabilization: bool = False,
    tau_r_s: float = 0.3,
    tau_H_E_s: float = 4.0,
    tau_H_I_s: float = 1.0,
    K_H: float = 0.1,
    g_H: float = 0.22,
    k_L: float = 1.0,
    k_H: float = 1.0,
    beta_softplus: float = 25.0,
    r_L: float = 0.5,
    r_H: float = 20.0,
    r_bar_init: "float | None" = 8.0,
    record_boundary_components: bool = False,
    step_indices: "jax.Array | None" = None,
    plasticity_mask: "jax.Array | None" = None,
    unroll: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """Simulate Izhikevich emitters with sparse recurrent synapses and HDP.

    **Hidden-state Dependent Plasticity (HDP)** carries per-neuron Relative
    Biophysical State (RBS) coordinates ``H_i`` (public/API field names retain
    ``H``/``h_state_*`` for compatibility). The legacy scalar state has shape
    ``(n_neurons,)``; a generalized state has shape ``(n_neurons, h_state_dim)``.
    Componentwise RBS dynamics are the default, with optional explicit linear
    coupling. The current weight rules consume a configurable readout of the
    generalized state; this is a compatibility projection, not the definition
    of RBS.

        I_syn_i = sum_j w_ji * x_j                              (incoming synaptic current; this module's existing ``syn``)
        W_i     = sum_j |w_ij|                                  (i's own outgoing synaptic burden)
        C(H_i)  = barrier_c/(H_i-H_min) + barrier_d/(H_max-H_i) (asymmetric safety barrier, H_min<H_i<H_max)
        tau_i * dH_i/dt = alpha*I_syn_i + beta - gamma*H_i*r_i - delta*W_i
                          + rho_passive/H_i**2 - dC/dH_i        (r_i = previous step's spike indicator)
        H_i    <- H_i - C_spike                                 (discrete drain on H_i when i itself spikes)

    ``hdp_rule`` determines the weight-magnitude update family (default
    "signed_linear").  Let ``m = abs(w)`` and
    ``delta_H = H_post - H_pre``:

        difference family:
          signed_linear:    dm_E/dt = +K_HDP * delta_H * m_E
                            dm_I/dt = -K_HDP * delta_H * m_I
          signed_quadratic: dm_E/dt = +K_HDP * delta_H*abs(delta_H) * m_E
                            dm_I/dt = -K_HDP * delta_H*abs(delta_H) * m_I

        product modulation:
          hebbian_product:  dm_E/dt = +K_HDP * H_pre * H_post * m_E
                            dm_I/dt = -K_HDP * H_pre * H_post * m_I

    ``signed_linear`` and ``signed_quadratic`` are the difference-family HDP
    rules.  ``hebbian_product`` is a separate product modulation: it does not
    compare pre/post RBS coordinates and is not sign-equivalent to either
    difference rule.

    ``gamma*H_i*r_i`` is an H-taxed output drain: firing costs more for neurons
    with higher H_i (resource-abundant neurons can sustain more activity without
    resource cost, but paying the full ``gamma*H_i*r_i`` when active ensures
    resource balance). The passive-income term ``rho_passive/H_i**2`` provides
    a restoring force toward ``H_i=1`` without the explicit linear controller
    ``K_ctrl*(1-H_i)`` -- low H receives stronger push than high H.
    ``C(H_i)`` is a separate, asymmetric double-barrier safety potential
    (not a controller in its own right -- ``-dC/dH_i`` is the corresponding
    restoring force): it repels H_i from both ``H_min`` and ``H_max`` but does
    *not* by itself define the equilibrium, since for ``H_min`` far below
    ``H*=1`` and ``H_max`` far above it, placing the *minimum of C* exactly at
    ``H*=1`` forces ``barrier_d/barrier_c = ((H_max-H*)/(H*-H_min))**2``
    (with the canonical defaults, ``=100``) -- a large, deliberately
    asymmetric ratio (gentle push near the floor where small deviations
    are normal, increasingly strong rescue only very close to ``H_min``,
    and comparably gentle taxation near ``H_max`` since resource surplus
    is not pathological the way near-collapse is). Both ``rho_passive`` and
    ``barrier_c``/``barrier_d`` default to 0.0 (no contribution; fully
    backward compatible with the income/spending-only kernel above).
    ``barrier_eps`` floors the ``(H_i-H_min)``/``(H_max-H_i)`` denominators
    to avoid a divide-by-zero singularity at the exact clamp boundary.
    ``K_ctrl`` is a live linear restoring term ``K_ctrl*(1-H_i)`` (REVIVED
    2026-07-01, F-017/F-019: previously dead code -- ``rho_passive/H_i**2``
    alone is >=0 everywhere and cannot pull ``H_i`` back down from above
    ``H*=1``, confirmed via a full 20s/5-seed sweep failing at all 15
    candidates; ``K_ctrl*(1-H_i)`` is genuinely two-sided and closes that
    gap). ``K_ctrl=0.0`` (default) is the null control -- no behavior change
    unless explicitly set.

    ``pre`` and ``post`` index the presynaptic and postsynaptic endpoints in
    the weight update. ``K_HDP`` is a single global gain for the
    homeostatic-difference-driven term (or the separate product-modulation
    term when ``hdp_rule="hebbian_product"``): ``K_HDP=0`` makes that
    plasticity term null, but does not disable the H equation or the
    independent ``K_w_ctrl`` weight-restoration term. ``K_HDP<0`` is an
    explicit anti-homeostatic stress-test mode, and ``|K_HDP|>1``/``<1``
    over/under-weights the selected term.

    H_i is a resource-capacity reading, not a stress accumulator: synaptic
    *input* (``alpha*I_syn_i``) raises it (income), while the neuron's own
    *output* -- its recent firing (``gamma*H_i*r_i``, scaled by own resource
    level) and the synaptic weight it must maintain (``delta*W_i``) -- drains
    it (spending), plus the discrete ``C_spike`` drain on a spike. Sign check
    for stability: an overactive neuron spends faster than it earns, so
    ``H_i`` falls below 1; this must *weaken* its excitatory weights and
    *strengthen* its inhibitory weights to correct the overactivity. With the
    ``hdp_rule="signed_linear"`` (the default), a lower-H target has
    ``H_post-H_pre < 0``, so ``dm_E/dt < 0`` (weakens excitation) and
    ``dm_I/dt > 0`` (strengthens inhibitory magnitude) -- the restoring
    direction. The ``signed_quadratic`` rule preserves this orientation while
    scaling the difference quadratically. ``hebbian_product`` is different:
    for positive H and positive ``K_HDP`` it increases excitatory magnitude and
    decreases inhibitory magnitude unless another term or a bound opposes it.

    Update order per step (as specified): (1) synaptic current, (2) update
    H_i, (3) update plastic weights from the updated H_i, (4) integrate the
    neuron (Izhikevich + spike detection), (5) spikes consume H_i. Step 2
    uses the *previous* step's spikes for ``r_i`` so the H_i update and the
    weight update (steps 2-3) do not depend on this step's own spike
    outcome, which is only known after step 4.

    jaxfne's native synapse model is current-based: each edge carries one
    signed scalar weight (``edges.weight``) added directly to input current.
    ``edges.receptor_index`` is the position of the edge's mechanism in the
    declared receptor table. The four declarative
    :func:`standard_receptor_specs` receptor classes (AMPA, NMDA, GABA_A, GABA_B) are metadata only and are not instantiated as
    separate synapse populations in the constructed network, and there is no
    conductance/reversal-potential term in the dynamics. HDP's excitatory
    weight class is therefore the edges with a positive baseline weight and its
    inhibitory class those with a negative one; an edge of weight zero counts as
    excitatory at ``receptor_index == 0`` -- the weight ODEs operate on
    the edge's existing signed native weight, not on a separately-modeled conductance. ``W_i`` is computed from
    a neuron's *outgoing* edges (``edges.pre == i``); ``I_syn_i`` from its
    *incoming* edges (``edges.post == i``, the existing ``syn`` term).

    Args:
        params, edges, n_steps, dt_ms, key: as in simulate_edge_recurrent_izhikevich
        dtype, drive_schedule, silence_mask, noise_scale: as in simulate_edge_recurrent_izhikevich
        (``noise_scale`` is defined at the reference step 0.5 ms (``DT_REF_MS``);
        the realized coefficient is scaled by ``sqrt(0.5 / dt_ms)``)
        H_min, H_max: clamp bounds for H_i (default [0.1, 10.0])
        tau_0_ms: base H_i integration time constant (default 100 ms);
            per-neuron tau_i = tau_0_ms * size_i**3 (larger/slower for E,
            faster for PV, matching the existing size-scaling table; e.g.
            size_i=2.0 -> tau_i = 8 * tau_0_ms)
        size_scale_by_cell_type: override the default per-cell-type relative
            size table (see DEFAULT_HDP_SIZE_SCALE_BY_CELL_TYPE)
        size_scale_override: optional explicit per-neuron size array
            (n_neurons,), e.g. computed by the caller from each neuron's
            (layer, cell_type) so size can vary by layer (the cell-type-only
            table above cannot express that, since params.labels carries
            only cell-type identity). When given, takes precedence over
            size_scale_by_cell_type entirely.
        alpha: H_i income gain on incoming synaptic current (default 0.0)
        beta: constant H_i bias term (default 0.0)
        gamma: H_i spending gain on the neuron's own (previous-step) firing
            (default 0.0)
        delta: H_i spending gain on the neuron's own outgoing synaptic
            weight burden W_i (default 0.0)
        C_spike: discrete H_i drain charged when the neuron itself spikes,
            not scaled by tau_i (default 0.0)
        K_HDP: global gain on the selected weight-modulation term (default
            1.0; 0.0 nulls that term, negative is anti-homeostatic for the
            difference family)
        K_ctrl: linear restoring-force gain, dH/dt += K_ctrl*(1-H_i) (default
            0.0, null control). Two-sided: pulls H_i up when below 1, down
            when above -- unlike rho_passive (always >=0, floor-only rescue).
        K_w_ctrl: linear restoring-force gain on the synaptic weight
            magnitude, dwmag/dt += K_w_ctrl*(wmag_baseline - wmag), where
            wmag_baseline = |edges.weight| (the network's originally-declared
            wiring, captured once from the ``edges`` argument -- NOT the
            carried/chained weight from a prior trial). Default 0.0, null
            control -- no behavior change unless explicitly set. Added
            2026-07-04 to close the same structural gap K_ctrl closed for
            H_i: previously the only thing bounding wmag was the hard
            [w_floor, w_ceiling] clip, with no restoring pull back toward
            the calibrated baseline, so chaining HDP across trials (each
            trial's final weights feeding the next via
            Model.with_hdp_initial_state) compounds unbounded drift with no
            ceiling until the hard clip saturates every edge (verified:
            reproduces the repo's chained-multi-trial HDP weight-runaway,
            see scripts/v1_pfc_continuous_aaab_smoke_test.py's carry_weights
            note). Sign-agnostic: applies identically to excitatory and
            inhibitory edges since it targets the unsigned magnitude.
        rho_passive: passive-income gain on H_i (default 0.0; positive values
            add rho_passive/H_i**2 to dH_i/dt, pulling H_i toward 1 without
            an explicit linear controller)
        hdp_rule: weight-update rule family (default "signed_linear"):
            difference family:
              "signed_linear": dw_mag ~ (H_post - H_pre)
              "signed_quadratic": dw_mag ~ (H_post - H_pre)|H_post - H_pre|
            separate product modulation:
              "hebbian_product": dw_mag ~ H_pre * H_post
        plasticity_mask: optional per-edge plasticity gate, shape (n_edges,)
            (default None = every edge plastic, bit-exact legacy path).
            Entries > 0.5 stay plastic; all other entries freeze that
            edge's weight exactly (w_next = w, no clip, no float ops).
            Non-1D, wrong-length, or non-finite masks raise. Refused with
            population h_state_locality (per-edge weights there are derived
            from theta channels, not carried). 0.5.3 item 5 control surface.
        barrier_c, barrier_d: asymmetric double-barrier safety-potential
            coefficients repelling H_i from H_min/H_max respectively
            (default 0.0/0.0, no contribution); for the minimum of
            C(H)=barrier_c/(H-H_min)+barrier_d/(H_max-H) to coincide with
            H*=1 requires barrier_d/barrier_c=((H_max-1)/(1-H_min))**2 (100
            at the canonical H_min=0.1/H_max=10.0) -- but barrier_c/d are
            meant only as a safety constraint, not the equilibrium
            definition; use rho_passive for that. NOTE: hdp_network.py's
            DEFAULT_HDP preset sets barrier_c=barrier_d=0.01 (ratio 1, not
            the 100 this equilibrium condition calls for) -- a real gap
            between this docstring's stated requirement and the shipped
            preset, left as-is since the tuned/verified DEFAULT_HDP dynamics
            keep H tightly pinned near H*=1 in practice (H rarely nears
            either boundary), so the asymmetry is dormant, not exercised --
            external review 2026-07-14; re-tune before relying on the
            barrier near a boundary.
        barrier_eps: floor on the barrier denominators (default 1e-3)
        w_floor, w_ceiling: clip bounds for edge weight magnitude (default
            [1e-3, 50.0]; prevents collapse-to-zero and unbounded divergence)
        v_floor, v_ceiling, u_abs_max, syn_abs_max: hard numerical-stability
            bounds, as in simulate_edge_recurrent_izhikevich_homeostatic
        record_dH_components: if True, also return per-step, per-neuron
            decomposition of dH_i/dt's five additive terms -- income
            (alpha*I_syn), H-taxed rate-spending (-gamma*H_i*r), weight-spending
            (-delta*W), passive-income restoring (rho_passive/H_i**2), and the
            barrier force -- as "dH_income_trace"/"dH_rate_trace"/
            "dH_weight_trace"/"dH_passive_trace"/"dH_barrier_trace" (each
            ``(n_steps, n_neurons)`` for scalar H or
            ``(n_steps, n_neurons, h_state_dim)`` for vector H) in
            diagnostics_dict. Default False (no extra
            compute/memory); for isolating which term drives an observed
            H/weight runaway.
        record_edge_current: if True, also return the per-step, per-edge
            synaptic current contribution ``w * syn_state`` (the summand
            that ``segment_sum`` aggregates by post-neuron into ``syn``,
            i.e. into ``dH_income``'s ``alpha*I_syn`` term) as
            "edge_current_trace" (n_steps, n_edges) in diagnostics_dict.
            Default False; combine with edges.pre/edges.post and cell-type
            labels post-hoc to decompose I_syn by connection class
            (E->E, E->PV, PV->E, ...) and find which synaptic pathway
            drives an income-term runaway.
        record_weight_trace: if False, do not stack the per-step, per-edge
            plastic-weight snapshot into "w_trace" -- diagnostics_dict["w_trace"]
            is then None (diagnostics_dict["w_final"] is always the correct
            terminal weight state regardless). Default True (existing
            behavior, matches the documented ``Model.last_hdp_diagnostics()``
            contract). The kernel's actual H/weight dynamics are identical
            either way -- this only controls what gets returned/stacked, not
            what's computed. Set False for large N and/or long durations:
            "w_trace" is (n_steps, n_edges), which dominates memory at scale
            (e.g. 10,000 steps x 2,000,000 edges x 4 bytes = 80GB -- a real
            reproduced OOM at N=20,000/5000ms; "H_trace"/"voltages"/"spikes"
            are only (n_steps, n_neurons), ~100x smaller at typical
            max_in_degree and not the source of this OOM).
        record_stride: 0.5.3 item 2 declared H/W recording stride (positive
            int, default 1 = full recording). Kept H/W frame j equals the
            full-trace frame at step j*stride exactly; dynamics are
            untouched. Declared via ``hdp_params["record_stride"]``.
        record_h_subset / record_w_subset: 0.5.3 item 2 declared H/W
            recording subsets (1D integer index arrays, default None = all
            neurons/edges). Out-of-range, empty, or non-integer selections
            fail closed; ``record_w_subset`` requires
            ``record_weight_trace=True``. Declared via
            ``hdp_params["record_h_subset"/"record_w_subset"]``.
        H_boost_gain: homeostatic drive compensation -- scales each
            neuron's (drive + sched_t) input by
            ``1 + H_boost_gain * max(0, 1 - H)`` using the carry's
            incoming (previous-step) H_i, so a neuron starved below its
            H=1.0 equilibrium receives a proportionally larger drive.
            Default 0.0 reproduces existing (unboosted) behavior exactly.
        h_state_dim: number of H coordinates. ``1`` preserves the legacy
            external shape ``(n_neurons,)``; values greater than one use
            ``(n_neurons, h_state_dim)``.
        h_state_readout: optional linear readout vector used by the current
            scalar drive/weight rules. Defaults to the first coordinate.
        h_state_coupling: optional ``(h_state_dim, h_state_dim)`` matrix added
            to the componentwise H derivative. Omitted means zero coupling.

    Returns:
        (voltages, spikes, sources, diagnostics_dict) where diagnostics_dict
        includes "H_trace" (n_steps, n_neurons) for scalar H or
        (n_steps, n_neurons, h_state_dim) for vector H, "w_trace"
        (n_steps, n_edges)
        or None if record_weight_trace=False, and "*_final" vectors (always
        present regardless of record_weight_trace).
    """

    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    tau_syn_ms = jnp.maximum(resolve_edge_tau_ms(edges, jdtype), jnp.asarray(1e-6, dtype=jdtype))
    decay = jnp.exp(-dt / tau_syn_ms)
    n_neurons = params.v0.shape[0]
    resolved_edge_weight = _resolved_edge_weight(edges, jdtype, params)
    exc_mask = _excitatory_edges(resolved_edge_weight, resolve_receptor_index(edges))

    if isinstance(h_state_dim, bool) or not isinstance(h_state_dim, (int, np.integer)):
        raise ValueError("h_state_dim must be a positive integer")
    h_dim = int(h_state_dim)
    if h_dim < 1:
        raise ValueError("h_state_dim must be a positive integer")

    _adaptive_hp = {
        "hdp_rule": hdp_rule,
        "h_state_locality": h_state_locality,
        "h_state_dim": h_dim,
        "controller_B": controller_B,
        "controller_lambda": controller_lambda if controller_lambda is not None else 0.45,
        "controller_tau_H_s": controller_tau_H_s if controller_tau_H_s is not None else 0.2,
        "controller_tau_theta_s": controller_tau_theta_s
        if controller_tau_theta_s is not None
        else 2.0,
        "controller_rate_setpoint_E_hz": controller_rate_setpoint_E_hz,
        "controller_rate_setpoint_I_hz": controller_rate_setpoint_I_hz,
        "controller_theta_S_init": controller_theta_S_init,
        "m_ei_edge_mask": m_ei_edge_mask,
        "e_neuron_mask": e_neuron_mask,
        "theta_m_EI_bounds": theta_m_EI_bounds,
        "theta_eta_a_bounds": theta_eta_a_bounds,
    }
    locality = resolve_h_state_locality(_adaptive_hp)
    _valid_node_hdp_rules = ("signed_linear", "signed_quadratic", "hebbian_product")
    _valid_hdp_rules = (
        _valid_node_hdp_rules + (INTERNAL_HDP_RULE_POPULATION,)
        if locality == "population" and not enable_boundary_stabilization
        else _valid_node_hdp_rules
    )
    if hdp_rule not in _valid_hdp_rules:
        raise ValueError(
            f"Unknown hdp_rule: {hdp_rule!r}. Must be one of: "
            "signed_linear, signed_quadratic, hebbian_product"
        )
    # 0.5.3 item 5: refused before the population layout parse so the error
    # names the control boundary, not a missing population key.
    if plasticity_mask is not None and locality == "population":
        raise ValueError(
            "plasticity_mask is a node-local control and is refused with "
            "population h_state_locality (per-edge weights there are "
            "derived from theta channels, not carried)."
        )
    pop_layout = None
    theta_lo = theta_hi = None
    if locality == "population":
        pop_layout = parse_population_restoring_layout(
            _adaptive_hp,
            edges_weight=resolved_edge_weight,
            labels=params.labels,
            dtype=jdtype,
        )
        theta_lo, theta_hi = theta_bounds(pop_layout, dtype=jdtype)

    # 0.5.3 item 2: declared H/W recording budgets (fail closed; defaults
    # keep full recording and return traces untouched downstream).
    record_stride_n, record_h_idx, record_w_idx = _validate_recording_budget(
        record_stride,
        record_h_subset,
        record_w_subset,
        n_neurons=n_neurons,
        n_edges=int(edges.n_edges),
        record_weight_trace=record_weight_trace,
        allow_h_subset=(locality != "population"),
    )
    record_h_idx_j = jnp.asarray(record_h_idx) if record_h_idx is not None else None
    record_w_idx_j = jnp.asarray(record_w_idx) if record_w_idx is not None else None
    # 0.5.3 item 5: per-projection plasticity gate. Validated eagerly (this
    # kernel is eager-only: has_plastic_weights below already branches on
    # Python bools). plastic_edge=None selects the bit-exact legacy path.
    if plasticity_mask is not None:
        _mask_raw = np.asarray(plasticity_mask)
        if _mask_raw.ndim != 1 or _mask_raw.shape[0] != edges.n_edges:
            raise ValueError(
                f"plasticity_mask must have shape ({edges.n_edges},), got {_mask_raw.shape}"
            )
        if not bool(np.all(np.isfinite(_mask_raw))):
            raise ValueError("plasticity_mask must be finite (got NaN/inf)")
        plastic_edge = jnp.asarray(_mask_raw > 0.5)
    else:
        plastic_edge = None

    def _h_component_param(value: Any, name: str) -> jax.Array:
        arr = jnp.asarray(value, dtype=jdtype)
        if arr.ndim == 0:
            return arr
        if arr.shape == (h_dim,):
            return arr
        raise ValueError(f"{name} must be scalar or have shape ({h_dim},), got {arr.shape}")

    if h_state_readout is None:
        readout = jnp.zeros((h_dim,), dtype=jdtype).at[0].set(1.0)
    else:
        readout = jnp.asarray(h_state_readout, dtype=jdtype)
        if readout.shape != (h_dim,):
            raise ValueError(f"h_state_readout must have shape ({h_dim},), got {readout.shape}")
    if h_state_coupling is None:
        coupling = jnp.zeros((h_dim, h_dim), dtype=jdtype)
    else:
        coupling = jnp.asarray(h_state_coupling, dtype=jdtype)
        if coupling.shape != (h_dim, h_dim):
            raise ValueError(
                f"h_state_coupling must have shape ({h_dim}, {h_dim}), got {coupling.shape}"
            )

    if not _holds_tracer(tau_0_ms) and (
        isinstance(tau_0_ms, (bool, np.bool_))
        or not (np.isfinite(float(tau_0_ms)) and float(tau_0_ms) > 0)
    ):
        raise ValueError(f"tau_0_ms must be finite and > 0, got {tau_0_ms!r}")
    if size_scale_override is not None:
        size_arr = jnp.asarray(size_scale_override, dtype=jdtype)
    else:
        size_arr = _hdp_size_scale_array(params.labels, size_scale_by_cell_type, jdtype)
    tau_i = jnp.asarray(tau_0_ms, dtype=jdtype) * size_arr * size_arr * size_arr
    tau_i = jnp.maximum(tau_i, jnp.asarray(1e-6, dtype=jdtype))

    H_min_arr = _h_component_param(H_min, "H_min")
    H_max_arr = _h_component_param(H_max, "H_max")
    alpha_arr = jnp.asarray(alpha, dtype=jdtype)
    beta_arr = jnp.asarray(beta, dtype=jdtype)
    gamma_arr = jnp.asarray(gamma, dtype=jdtype)
    delta_arr = jnp.asarray(delta, dtype=jdtype)
    C_spike_arr = _h_component_param(C_spike, "C_spike")
    try:
        _c_spike_off = bool(np.all(np.asarray(C_spike_arr) == 0))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        _c_spike_off = False  # non-concrete gain: keep the explicit drain
    K_HDP_arr = jnp.asarray(K_HDP, dtype=jdtype)
    K_ctrl_arr = jnp.asarray(
        K_ctrl, dtype=jdtype
    )  # Live linear restoring term (revived 2026-07-01)
    K_w_ctrl_arr = jnp.asarray(K_w_ctrl, dtype=jdtype)  # Weight restoring term (added 2026-07-04)
    wmag_baseline_arr = jnp.abs(resolved_edge_weight).astype(
        jdtype
    )  # Calibrated wiring, not the carried w
    rho_passive_arr = _h_component_param(rho_passive, "rho_passive")
    barrier_c_arr = _h_component_param(barrier_c, "barrier_c")
    barrier_d_arr = _h_component_param(barrier_d, "barrier_d")
    barrier_eps_arr = jnp.asarray(barrier_eps, dtype=jdtype)
    w_floor_arr = jnp.asarray(w_floor, dtype=jdtype)
    w_ceiling_arr = jnp.asarray(w_ceiling, dtype=jdtype)
    v_floor_arr = jnp.asarray(v_floor, dtype=jdtype)
    v_ceiling_arr = jnp.asarray(v_ceiling, dtype=jdtype)
    u_abs_max_arr = jnp.asarray(u_abs_max, dtype=jdtype)
    syn_abs_max_arr = jnp.asarray(syn_abs_max, dtype=jdtype)
    H_boost_gain_arr = jnp.asarray(H_boost_gain, dtype=jdtype)

    if enable_boundary_stabilization:
        if h_dim != 1:
            raise ValueError(
                f"enable_boundary_stabilization=True requires h_state_dim=1, got {h_dim}"
            )
        if _holds_tracer(H_min, H_max):
            raise ValueError(
                "enable_boundary_stabilization=True requires concrete H_min=0.1 and H_max=10.0"
            )
        _h_min_np = np.asarray(H_min, dtype=np.float64)
        _h_max_np = np.asarray(H_max, dtype=np.float64)
        if not bool(np.all(np.isfinite(_h_min_np)) and np.allclose(_h_min_np, 0.1, rtol=0.0, atol=1e-6)):
            raise ValueError(
                f"enable_boundary_stabilization=True requires H_min=0.1 (hard-coded barrier); got {H_min!r}"
            )
        if not bool(np.all(np.isfinite(_h_max_np)) and np.allclose(_h_max_np, 10.0, rtol=0.0, atol=1e-6)):
            raise ValueError(
                f"enable_boundary_stabilization=True requires H_max=10.0 (hard-coded barrier); got {H_max!r}"
            )
        if (
            _holds_tracer(beta)
            or isinstance(beta, (bool, np.bool_))
            or np.asarray(beta).dtype == np.bool_
            or not bool(
                np.all(np.isfinite(np.asarray(beta, dtype=np.float64)))
                and np.all(np.asarray(beta, dtype=np.float64) == 0.0)
            )
        ):
            raise ValueError(
                f"enable_boundary_stabilization=True does not accept nonzero beta (got {beta!r}); "
                "use beta_softplus instead"
            )
        c_val = 0.01 if barrier_c == 0.0 and barrier_d == 0.0 else barrier_c
        d_val = 1.00 if barrier_c == 0.0 and barrier_d == 0.0 else barrier_d
        c_arr = _h_component_param(c_val, "barrier_c")
        d_arr = _h_component_param(d_val, "barrier_d")
        K_H_arr = jnp.asarray(K_H, dtype=jdtype)
        g_H_arr = jnp.asarray(g_H, dtype=jdtype)
        k_L_arr = jnp.asarray(k_L, dtype=jdtype)
        k_H_arr = jnp.asarray(k_H, dtype=jdtype)
        beta_arr = jnp.asarray(beta_softplus, dtype=jdtype)
        r_L_arr = jnp.asarray(r_L, dtype=jdtype)
        r_H_arr = jnp.asarray(r_H, dtype=jdtype)
        tau_r_arr = jnp.asarray(tau_r_s, dtype=jdtype)
        if e_neuron_mask is not None:
            e_mask = jnp.asarray(e_neuron_mask, dtype=jdtype)
        elif params.labels is not None and len(params.labels) == n_neurons:
            e_mask = jnp.array([str(lbl).startswith("E") for lbl in params.labels], dtype=jdtype)
        else:
            e_mask = jnp.ones((n_neurons,), dtype=jdtype)
        tau_H_arr = jnp.where(e_mask > 0.5, tau_H_E_s, tau_H_I_s).astype(jdtype)

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    if noise_schedule is None:
        key, noise_key = jax.random.split(key)
        bulk_noise = jax.random.normal(
            noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
        )
    else:
        bulk_noise = as_noise_input(noise_schedule, jdtype)
        expected_noise_shape = (int(n_steps), int(n_neurons))
        if bulk_noise.shape != expected_noise_shape:
            raise ValueError(
                f"noise_schedule must have shape {expected_noise_shape}, got {bulk_noise.shape}"
            )
    sched = (
        jnp.zeros((int(n_steps), n_neurons), dtype=jdtype)
        if drive_schedule is None
        else drive_schedule.astype(jdtype)
    )

    if _holds_tracer(K_HDP, K_w_ctrl):
        raise ValueError(
            "simulate_edge_recurrent_izhikevich_hdp requires concrete K_HDP and K_w_ctrl "
            "(they select the static scan graph)"
        )
    has_plastic_weights = bool(
        np.any(np.asarray(K_HDP) != 0.0) or np.any(np.asarray(K_w_ctrl) != 0.0)
    )
    _validate_edge_delays_nonnegative_eager(edges)
    has_nonzero_delay = _edge_delays_any_positive(edges)
    bufsize = 0
    delay_steps_arr: jax.Array | None = None
    if has_nonzero_delay:
        max_delay = _edge_max_delay_steps(edges)
        bufsize = max_delay + 1
        delay_steps_arr = resolve_edge_delay_steps(edges)
        time_step_offset = _rbd_continuation_step_offset_array(init_state)
        # Partial H/W initializer from Model.with_hdp_initial_state() carries
        # v/u/prev_spikes/syn_state plus H_final and/or w_final with no delay or
        # continuation-offset keys; keep strict validation for continuations.
        _is_hdp_partial_hw_init = (
            init_state is not None
            and ("H_final" in init_state or "w_final" in init_state)
            and set(init_state.keys())
            <= {"v", "u", "prev_spikes", "syn_state", "H_final", "w_final"}
        )
        if (
            init_state is not None
            and not _is_hdp_partial_hw_init
            and (
                "v" in init_state or "delay_state" in init_state or "spike_history" in init_state
            )
        ):
            _validate_delayed_init_state(
                init_state, bufsize=bufsize, n_neurons=n_neurons, n_edges=edges.n_edges
            )
            spike_hist0 = _rbd_delay_state_from_init(
                init_state, bufsize=bufsize, n_neurons=n_neurons, jdtype=jdtype
            )
        else:
            spike_hist0 = jnp.zeros((bufsize, n_neurons), dtype=jdtype)
        if step_indices is not None:
            step_indices_arr = jnp.asarray(step_indices, dtype=jnp.int32).reshape(-1)
            if int(step_indices_arr.shape[0]) != int(n_steps):
                raise ValueError(
                    "step_indices must have shape (n_steps,) when provided; got "
                    f"{step_indices_arr.shape} for n_steps={n_steps}"
                )
        else:
            off = time_step_offset
            if isinstance(off, int):
                step_indices_arr = jnp.arange(off, off + int(n_steps), dtype=jnp.int32)
            else:
                # off may be traced (jit with an initial state): shift a
                # concrete-length range instead of passing traced bounds.
                step_indices_arr = jnp.asarray(off, dtype=jnp.int32) + jnp.arange(
                    int(n_steps), dtype=jnp.int32
                )

    if pop_layout is not None:
        expected_h_shape_pop = _expected_h_shape(
            locality="population", n_neurons=n_neurons, h_state_dim=h_dim
        )
        theta_default = initial_theta_vector(pop_layout, dtype=jdtype)
        if init_state is not None:
            H0 = jnp.asarray(
                init_state.get("H_final", jnp.zeros(expected_h_shape_pop, dtype=jdtype)),
                dtype=jdtype,
            )
            if H0.shape != expected_h_shape_pop:
                raise ValueError(
                    "H_final must have shape "
                    f"{expected_h_shape_pop} for population H, got {H0.shape}"
                )
            theta0 = jnp.asarray(init_state.get("theta_S_final", theta_default), dtype=jdtype)
            if theta0.shape != (len(pop_layout.channels),):
                raise ValueError(
                    f"theta_S_final must have shape ({len(pop_layout.channels)},), "
                    f"got {theta0.shape}"
                )
            init = (
                jnp.asarray(init_state["v"], dtype=jdtype),
                jnp.asarray(init_state["u"], dtype=jdtype),
                jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
                jnp.asarray(init_state["syn_state"], dtype=jdtype),
                H0,
                theta0,
            )
        else:
            init = (
                params.v0.astype(jdtype),
                params.u0.astype(jdtype),
                jnp.zeros_like(params.v0, dtype=jdtype),
                jnp.zeros((edges.n_edges,), dtype=jdtype),
                jnp.zeros(expected_h_shape_pop, dtype=jdtype),
                jnp.clip(theta_default, theta_lo, theta_hi),
            )
    elif enable_boundary_stabilization:
        expected_h_shape = _expected_h_shape(
            locality="node", n_neurons=n_neurons, h_state_dim=h_dim
        )
        if init_state is not None and "r_bar" in init_state:
            r_bar0 = jnp.asarray(init_state["r_bar"], dtype=jdtype)
        elif init_state is not None and "r_bar_final" in init_state:
            r_bar0 = jnp.asarray(init_state["r_bar_final"], dtype=jdtype)
        else:
            init_r = 8.0 if r_bar_init is None else float(r_bar_init)
            r_bar0 = jnp.full((n_neurons,), init_r, dtype=jdtype)

        if init_state is not None:
            H0 = jnp.asarray(
                init_state.get("H_final", jnp.ones(expected_h_shape, dtype=jdtype)),
                dtype=jdtype,
            )
            if H0.shape != expected_h_shape:
                raise ValueError(
                    "H_final must have shape "
                    f"{expected_h_shape} for h_state_dim={h_dim}, got {H0.shape}"
                )
            w0 = jnp.asarray(init_state.get("w_final", resolved_edge_weight), dtype=jdtype)
            init = (
                jnp.asarray(init_state["v"], dtype=jdtype),
                jnp.asarray(init_state["u"], dtype=jdtype),
                jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
                jnp.asarray(init_state["syn_state"], dtype=jdtype),
                H0,
                w0,
                r_bar0,
            )
        else:
            init = (
                params.v0.astype(jdtype),
                params.u0.astype(jdtype),
                jnp.zeros_like(params.v0, dtype=jdtype),
                jnp.zeros((edges.n_edges,), dtype=jdtype),
                jnp.ones(expected_h_shape, dtype=jdtype),  # H_i(0) = 1.0
                resolved_edge_weight,  # w(0) = native edge weight
                r_bar0,
            )
    else:
        expected_h_shape = _expected_h_shape(
            locality="node", n_neurons=n_neurons, h_state_dim=h_dim
        )
        if init_state is not None:
            H0 = jnp.asarray(
                init_state.get("H_final", jnp.ones(expected_h_shape, dtype=jdtype)),
                dtype=jdtype,
            )
            if H0.shape != expected_h_shape:
                raise ValueError(
                    "H_final must have shape "
                    f"{expected_h_shape} for h_state_dim={h_dim}, got {H0.shape}"
                )
            w0 = jnp.asarray(init_state.get("w_final", resolved_edge_weight), dtype=jdtype)
            init = (
                jnp.asarray(init_state["v"], dtype=jdtype),
                jnp.asarray(init_state["u"], dtype=jdtype),
                jnp.asarray(init_state["prev_spikes"], dtype=jdtype),
                jnp.asarray(init_state["syn_state"], dtype=jdtype),
                H0,
                w0,
            )
        else:
            init = (
                params.v0.astype(jdtype),
                params.u0.astype(jdtype),
                jnp.zeros_like(params.v0, dtype=jdtype),
                jnp.zeros((edges.n_edges,), dtype=jdtype),
                jnp.ones(expected_h_shape, dtype=jdtype),  # H_i(0) = 1.0
                resolved_edge_weight,  # w(0) = native edge weight
            )

    if has_nonzero_delay:
        init = init + (spike_hist0,)

    # Loop-invariant scalars hoisted out of the scan body (Batch F1):
    # identical IEEE division on identical operands, computed once.
    dt_s = dt / jnp.asarray(1000.0, dtype=jdtype)
    tau_factor = dt / tau_i if h_dim == 1 else (dt / tau_i)[:, None]

    if pop_layout is not None:
        hw_indices: tuple[int, ...] = (3, 5) if record_weight_trace else (3,)
        pop_channel_kinds = tuple(ch.kind for ch in pop_layout.channels)
        pop_scalars: tuple[float, ...] = (
            float(pop_layout.lambda_),
            float(pop_layout.tau_H_s),
            float(pop_layout.tau_theta_s),
            float(pop_layout.setpoint_E_hz),
            float(pop_layout.setpoint_I_hz),
        )
        pop_consts: _EdgeIzhHDPPopConsts | None = _EdgeIzhHDPPopConsts(
            B=pop_layout.B,
            e_mask=pop_layout.e_mask,
            i_mask=pop_layout.i_mask,
            w_sign=pop_layout.w_sign,
            w_baseline=pop_layout.w_baseline,
            edge_mask=pop_layout.channels[0].edge_mask,
            neuron_mask=pop_layout.channels[1].neuron_mask,
            theta_lo=theta_lo,
            theta_hi=theta_hi,
        )
    else:
        hw_indices = (3, 4) if record_weight_trace else (3,)
        pop_channel_kinds = ()
        pop_scalars = ()
        pop_consts = None

    has_custom_vq = params.v_lin is not None
    cfg = _EdgeIzhHDPScanConfig(
        n_neurons=int(n_neurons),
        n_steps=int(n_steps),
        unroll=unroll,
        dtype=jnp.dtype(jdtype).name,
        has_custom_vq=has_custom_vq,
        h_dim=h_dim,
        has_pop_layout=pop_layout is not None,
        pop_channel_kinds=pop_channel_kinds,
        pop_scalars=pop_scalars,
        enable_boundary_stabilization=bool(enable_boundary_stabilization),
        has_nonzero_delay=bool(has_nonzero_delay),
        bufsize=int(bufsize),
        has_plastic_weights=has_plastic_weights,
        has_plastic_edge=plastic_edge is not None,
        hdp_rule=hdp_rule,
        c_spike_off=_c_spike_off,
        record_dH_components=bool(record_dH_components),
        record_edge_current=bool(record_edge_current),
        record_weight_trace=bool(record_weight_trace),
        record_boundary_components=bool(record_boundary_components),
        record_stride=int(record_stride_n),
        has_record_h_idx=record_h_idx_j is not None,
        has_record_w_idx=record_w_idx_j is not None,
        hw_indices=hw_indices,
    )
    consts = _EdgeIzhHDPScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if has_custom_vq else None,
        v_const=vq[1] if has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        source_scale=source_scale,
        dt=dt,
        dt_s=dt_s,
        tau_factor=tau_factor,
        noise_coef=noise_coef,
        pre=pre,
        post=post,
        decay=decay,
        exc_mask=exc_mask,
        s_mask=s_mask,
        readout=readout,
        coupling=coupling,
        H_min=H_min_arr,
        H_max=H_max_arr,
        alpha=alpha_arr,
        beta=beta_arr,
        gamma=gamma_arr,
        delta=delta_arr,
        C_spike=C_spike_arr,
        K_HDP=K_HDP_arr,
        K_ctrl=K_ctrl_arr,
        K_w_ctrl=K_w_ctrl_arr,
        wmag_baseline=wmag_baseline_arr,
        rho_passive=rho_passive_arr,
        barrier_c=barrier_c_arr,
        barrier_d=barrier_d_arr,
        barrier_eps=barrier_eps_arr,
        w_floor=w_floor_arr,
        w_ceiling=w_ceiling_arr,
        v_floor=v_floor_arr,
        v_ceiling=v_ceiling_arr,
        u_abs_max=u_abs_max_arr,
        syn_abs_max=syn_abs_max_arr,
        H_boost_gain=H_boost_gain_arr,
        delay_steps=delay_steps_arr,
        plastic_edge=plastic_edge,
        record_h_idx=record_h_idx_j,
        record_w_idx=record_w_idx_j,
        c_b=c_arr if enable_boundary_stabilization else None,
        d_b=d_arr if enable_boundary_stabilization else None,
        K_H=K_H_arr if enable_boundary_stabilization else None,
        g_H=g_H_arr if enable_boundary_stabilization else None,
        k_L=k_L_arr if enable_boundary_stabilization else None,
        k_H=k_H_arr if enable_boundary_stabilization else None,
        r_L=r_L_arr if enable_boundary_stabilization else None,
        r_H=r_H_arr if enable_boundary_stabilization else None,
        tau_r=tau_r_arr if enable_boundary_stabilization else None,
        tau_H=tau_H_arr if enable_boundary_stabilization else None,
    )
    xs: tuple[Any, ...] = (
        (step_indices_arr, sched, bulk_noise) if has_nonzero_delay else (sched, bulk_noise)
    )
    final, scan_outputs = _run_edge_izh_hdp_scan(cfg, consts, pop_consts, init, xs)

    if pop_layout is not None:
        if record_weight_trace:
            voltages, spikes, sources, H_trace, theta_trace, w_trace = scan_outputs
        else:
            voltages, spikes, sources, H_trace, theta_trace = scan_outputs
            w_trace = None
        w_final, _ = bind_theta_to_plant(final[5], pop_layout, a_base=a, w_ceiling=w_ceiling_arr)
        diagnostics_dict = {
            "v": final[0],
            "u": final[1],
            "prev_spikes": final[2],
            "syn_state": final[3],
            "H_final": final[4],
            "theta_S_final": final[5],
            "w_final": w_final,
            "H_trace": H_trace,
            "theta_S_trace": theta_trace,
            "w_trace": w_trace,
            "h_state_locality": "population",
        }
        if has_nonzero_delay:
            diagnostics_dict["delay_state"] = final[-1]
            diagnostics_dict["spike_history"] = final[-1]
            diagnostics_dict["delay_steps_max"] = jnp.asarray(max_delay, dtype=jnp.int32)
            diagnostics_dict["continuation_step_offset"] = (
                jnp.asarray(time_step_offset, dtype=jnp.int32)
                if int(n_steps) == 0
                else step_indices_arr[-1] + jnp.asarray(1, dtype=jnp.int32)
            )
        return voltages, spikes, sources, diagnostics_dict

    if enable_boundary_stabilization:
        base_arity = 5 if record_weight_trace else 4
        if record_weight_trace:
            voltages, spikes, sources, H_trace, w_trace = scan_outputs[:5]
        else:
            voltages, spikes, sources, H_trace = scan_outputs[:4]
            w_trace = None
        r_bar_trace, I_H_trace = scan_outputs[base_arity : base_arity + 2]
        final_state = {
            "v": final[0],
            "u": final[1],
            "prev_spikes": final[2],
            "syn_state": final[3],
            "H_final": final[4],
            "w_final": final[5],
            "r_bar_final": final[6],
            "I_H_final": -g_H_arr * (final[4] - 1.0),
        }
        diagnostics_dict = {
            **final_state,
            "H_trace": H_trace,
            "w_trace": w_trace,
            "r_bar_trace": r_bar_trace,
            "I_H_trace": I_H_trace,
        }
        tail = scan_outputs[base_arity + 2 :]
        if record_boundary_components:
            S_L_trace, S_H_trace, minus_B_prime_trace, dh_trace = tail[:4]
            diagnostics_dict.update(
                {
                    "S_L_trace": S_L_trace,
                    "S_H_trace": S_H_trace,
                    "minus_B_prime_trace": minus_B_prime_trace,
                    "dh_trace": dh_trace,
                }
            )
            tail = tail[4:]
        if record_edge_current:
            diagnostics_dict["edge_current_trace"] = tail[0]
        if has_nonzero_delay:
            diagnostics_dict["delay_state"] = final[-1]
            diagnostics_dict["spike_history"] = final[-1]
            diagnostics_dict["delay_steps_max"] = jnp.asarray(max_delay, dtype=jnp.int32)
            diagnostics_dict["continuation_step_offset"] = (
                jnp.asarray(time_step_offset, dtype=jnp.int32)
                if int(n_steps) == 0
                else step_indices_arr[-1] + jnp.asarray(1, dtype=jnp.int32)
            )
        return voltages, spikes, sources, diagnostics_dict

    base_arity = 5 if record_weight_trace else 4
    if record_weight_trace:
        voltages, spikes, sources, H_trace, w_trace = scan_outputs[:5]
    else:
        voltages, spikes, sources, H_trace = scan_outputs[:4]
        w_trace = None

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "H_final": final[4],
        "w_final": final[5],
    }
    diagnostics_dict = {
        **final_state,
        "H_trace": H_trace,
        "w_trace": w_trace,
    }
    tail = scan_outputs[base_arity:]
    if record_dH_components:
        dH_income_trace, dH_rate_trace, dH_weight_trace, dH_passive_trace, dH_barrier_trace = tail[
            :5
        ]
        diagnostics_dict.update(
            {
                "dH_income_trace": dH_income_trace,
                "dH_rate_trace": dH_rate_trace,
                "dH_weight_trace": dH_weight_trace,
                "dH_passive_trace": dH_passive_trace,
                "dH_barrier_trace": dH_barrier_trace,
            }
        )
        tail = tail[5:]
    if record_edge_current:
        diagnostics_dict["edge_current_trace"] = tail[0]
    if has_nonzero_delay:
        diagnostics_dict["delay_state"] = final[-1]
        diagnostics_dict["spike_history"] = final[-1]
        diagnostics_dict["delay_steps_max"] = jnp.asarray(max_delay, dtype=jnp.int32)
        diagnostics_dict["continuation_step_offset"] = (
            jnp.asarray(time_step_offset, dtype=jnp.int32)
            if int(n_steps) == 0
            else step_indices_arr[-1] + jnp.asarray(1, dtype=jnp.int32)
        )
    return voltages, spikes, sources, diagnostics_dict


class _EdgeIzhHDPScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_edge_izh_hdp_scan`."""

    n_neurons: int
    n_steps: int
    unroll: int
    dtype: str
    has_custom_vq: bool
    h_dim: int
    has_pop_layout: bool
    pop_channel_kinds: tuple[str, ...]
    pop_scalars: tuple[float, ...]
    enable_boundary_stabilization: bool
    has_nonzero_delay: bool
    bufsize: int
    has_plastic_weights: bool
    has_plastic_edge: bool
    hdp_rule: str
    c_spike_off: bool
    record_dH_components: bool
    record_edge_current: bool
    record_weight_trace: bool
    record_boundary_components: bool
    record_stride: int
    has_record_h_idx: bool
    has_record_w_idx: bool
    hw_indices: tuple[int, ...]


class _EdgeIzhHDPPopConsts(NamedTuple):
    """Explicit traced array inputs for population-locality HDP."""

    B: jax.Array
    e_mask: jax.Array
    i_mask: jax.Array
    w_sign: jax.Array
    w_baseline: jax.Array
    edge_mask: jax.Array | None
    neuron_mask: jax.Array | None
    theta_lo: jax.Array
    theta_hi: jax.Array


class _EdgeIzhHDPScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_edge_izh_hdp_scan`."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    dt_s: jax.Array
    tau_factor: jax.Array
    noise_coef: jax.Array
    pre: jax.Array
    post: jax.Array
    decay: jax.Array
    exc_mask: jax.Array
    s_mask: jax.Array
    readout: jax.Array
    coupling: jax.Array
    H_min: jax.Array
    H_max: jax.Array
    alpha: jax.Array
    beta: jax.Array
    gamma: jax.Array
    delta: jax.Array
    C_spike: jax.Array
    K_HDP: jax.Array
    K_ctrl: jax.Array
    K_w_ctrl: jax.Array
    wmag_baseline: jax.Array
    rho_passive: jax.Array
    barrier_c: jax.Array
    barrier_d: jax.Array
    barrier_eps: jax.Array
    w_floor: jax.Array
    w_ceiling: jax.Array
    v_floor: jax.Array
    v_ceiling: jax.Array
    u_abs_max: jax.Array
    syn_abs_max: jax.Array
    H_boost_gain: jax.Array
    delay_steps: jax.Array | None
    plastic_edge: jax.Array | None
    record_h_idx: jax.Array | None
    record_w_idx: jax.Array | None
    c_b: jax.Array | None
    d_b: jax.Array | None
    K_H: jax.Array | None
    g_H: jax.Array | None
    k_L: jax.Array | None
    k_H: jax.Array | None
    r_L: jax.Array | None
    r_H: jax.Array | None
    tau_r: jax.Array | None
    tau_H: jax.Array | None


@partial(jax.jit, static_argnums=(0,))
def _run_edge_izh_hdp_scan(
    cfg: _EdgeIzhHDPScanConfig,
    consts: _EdgeIzhHDPScanConsts,
    pop_consts: _EdgeIzhHDPPopConsts | None,
    init: tuple[jax.Array, ...],
    xs: tuple[Any, ...],
):
    """Hoisted scan kernel for :func:`simulate_edge_recurrent_izhikevich_hdp`."""
    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )
    pop_layout: PopulationRestoringLayout | None = None
    if cfg.has_pop_layout:
        assert pop_consts is not None
        channels = (
            ThetaChannelSpec(
                name="edge_channel_0",
                kind=cfg.pop_channel_kinds[0],  # type: ignore[arg-type]
                initial=0.0,
                bounds_lo=0.0,
                bounds_hi=0.0,
                edge_mask=pop_consts.edge_mask,
            ),
            ThetaChannelSpec(
                name="intrinsic_channel_1",
                kind=cfg.pop_channel_kinds[1],  # type: ignore[arg-type]
                initial=0.0,
                bounds_lo=0.0,
                bounds_hi=0.0,
                neuron_mask=pop_consts.neuron_mask,
            ),
        )
        lam_s, tau_H_s, tau_theta_s, sp_E_hz, sp_I_hz = cfg.pop_scalars
        pop_layout = PopulationRestoringLayout(
            h_dim=cfg.h_dim,
            channels=channels,
            B=pop_consts.B,
            lambda_=lam_s,
            tau_H_s=tau_H_s,
            tau_theta_s=tau_theta_s,
            setpoint_E_hz=sp_E_hz,
            setpoint_I_hz=sp_I_hz,
            e_mask=pop_consts.e_mask,
            i_mask=pop_consts.i_mask,
            w_sign=pop_consts.w_sign,
            w_baseline=pop_consts.w_baseline,
        )

    def _bound_state(v_s, u_s, syn_s):
        return (
            jnp.clip(v_s, consts.v_floor, consts.v_ceiling),
            jnp.clip(u_s, -consts.u_abs_max, consts.u_abs_max),
            jnp.clip(syn_s, -consts.syn_abs_max, consts.syn_abs_max),
        )

    def step(carry, xs_t):
        """HDP step: population restoring or node-local income/spending plasticity."""
        if cfg.has_nonzero_delay:
            t_idx, sched_t, noise_t = xs_t
            spike_hist = carry[-1]
            carry_core = carry[:-1]
        else:
            sched_t, noise_t = xs_t
            carry_core = carry

        if pop_layout is not None:
            assert pop_consts is not None
            v, u, prev_spikes, syn_state, H_pop, theta_S = carry_core
            w_eff, a_eff = bind_theta_to_plant(
                theta_S,
                pop_layout,
                a_base=consts.a,
                w_ceiling=consts.w_ceiling,
            )
            edge_current = w_eff * syn_state
            syn = _segment_sum(edge_current, consts.post, cfg.n_neurons)
            current_native = (
                (consts.drive + sched_t) * consts.s_mask + syn + consts.noise_coef * noise_t
            )
            e_vec = population_rate_error(
                prev_spikes, pop_layout, dt_ms=consts.dt, dtype=jdtype
            )
            dH, d_theta = population_restoring_derivatives(
                H_pop, e_vec, pop_layout, dtype=jdtype
            )
            H_next = H_pop + consts.dt_s * dH
            theta_next = jnp.clip(
                theta_S + consts.dt_s * d_theta, pop_consts.theta_lo, pop_consts.theta_hi
            )
            dv, du = _izhikevich_dv_du(v, u, current_native, a_eff, consts.b, vq=vq)
            v_next = v + consts.dt * dv
            u_next = u + consts.dt * du
            v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
            spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
            spikes = spikes_bool.astype(jdtype)
            v_reset = jnp.where(spikes_bool, consts.c, v_next)
            u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
            if cfg.has_nonzero_delay:
                presyn = _delayed_presynaptic_spikes(
                    spikes, spike_hist, t_idx, consts.pre, consts.delay_steps
                )
                syn_next = syn_state * consts.decay + presyn
                slot = jnp.mod(t_idx, cfg.bufsize)
                spike_hist_next = spike_hist.at[slot].set(spikes)
            else:
                syn_next = syn_state * consts.decay + spikes[consts.pre]
            v_reset, u_reset, syn_next = _bound_state(v_reset, u_reset, syn_next)
            source_proxy = _source_proxy_from_components(
                current_native, spikes, consts.source_scale, dtype=jdtype
            )
            H_rec = (
                H_next
                if not cfg.has_record_h_idx
                else jnp.take(H_next, consts.record_h_idx, axis=0)
            )
            if cfg.record_weight_trace:
                w_rec = (
                    w_eff
                    if not cfg.has_record_w_idx
                    else jnp.take(w_eff, consts.record_w_idx, axis=0)
                )
                outputs: tuple[Any, ...] = (
                    v_reset,
                    spikes,
                    source_proxy,
                    H_rec,
                    theta_next,
                    w_rec,
                )
            else:
                outputs = (v_reset, spikes, source_proxy, H_rec, theta_next)
            carry_out: tuple[Any, ...] = (v_reset, u_reset, spikes, syn_next, H_next, theta_next)
            if cfg.has_nonzero_delay:
                carry_out = carry_out + (spike_hist_next,)
            return carry_out, outputs

        if cfg.enable_boundary_stabilization:
            v, u, prev_spikes, syn_state, H, w, r_bar = carry_core

            # (1) Synaptic current and native input
            edge_current = w * syn_state
            syn = _segment_sum(edge_current, consts.post, cfg.n_neurons)
            current_native = (consts.drive + sched_t) + syn + consts.noise_coef * noise_t

            # (2) Homeostatic current from h = H - 1
            h = H - 1.0
            I_H = -consts.g_H * h
            current_total = current_native + I_H

            # (3) Integrate neuron (Izhikevich)
            dv, du = _izhikevich_dv_du(v, u, current_total, consts.a, consts.b, vq=vq)
            v_next = v + consts.dt * dv
            u_next = u + consts.dt * du
            v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
            spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
            spikes = spikes_bool.astype(jdtype)
            v_reset = jnp.where(spikes_bool, consts.c, v_next)
            u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
            if cfg.has_nonzero_delay:
                presyn = _delayed_presynaptic_spikes(
                    spikes, spike_hist, t_idx, consts.pre, consts.delay_steps
                )
                syn_next = syn_state * consts.decay + presyn
                slot = jnp.mod(t_idx, cfg.bufsize)
                spike_hist_next = spike_hist.at[slot].set(spikes)
            else:
                syn_next = syn_state * consts.decay + spikes[consts.pre]

            # (4) Update rate filter: r_bar_{n+1} = r_bar_n + (dt_s / tau_r) * (spikes / dt_s - r_bar_n)
            r_inst = spikes / consts.dt_s
            r_bar_next = r_bar + (consts.dt_s / consts.tau_r) * (r_inst - r_bar)

            # (5) Boundary drives S_L and S_H
            S_L = consts.k_L * (
                jax.nn.softplus(consts.beta * (consts.r_L - r_bar_next)) / consts.beta
            )
            S_H = consts.k_H * (
                jax.nn.softplus(consts.beta * (r_bar_next - consts.r_H)) / consts.beta
            )

            # (6) Barrier force: -B'(h) = c/(h+0.9)^2 - d/(9-h)^2
            dist_floor = jnp.clip(h + 0.9, consts.barrier_eps, None)
            dist_ceil = jnp.clip(9.0 - h, consts.barrier_eps, None)
            minus_B_prime = (consts.c_b / (dist_floor * dist_floor)) - (
                consts.d_b / (dist_ceil * dist_ceil)
            )

            # (7) dh/dt = (-K_H * h - S_L + S_H - B'(h)) / tau_H
            dh = (-consts.K_H * h - S_L + S_H + minus_B_prime) / consts.tau_H
            h_next = h + consts.dt_s * dh
            h_next = jnp.clip(h_next, -0.9 + consts.barrier_eps, 9.0 - consts.barrier_eps)
            H_next = h_next + 1.0

            # (8) Plastic weights
            if cfg.has_plastic_weights:
                H_pre = H_next[consts.pre]
                H_post = H_next[consts.post]
                if cfg.hdp_rule == "signed_linear":
                    rule_basis = H_post - H_pre
                elif cfg.hdp_rule == "signed_quadratic":
                    diff = H_post - H_pre
                    rule_basis = diff * jnp.abs(diff)
                elif cfg.hdp_rule == "hebbian_product":
                    rule_basis = H_pre * H_post
                else:
                    raise ValueError(
                        f"Unknown hdp_rule: {cfg.hdp_rule!r}. Must be one of: "
                        "signed_linear, signed_quadratic, hebbian_product"
                    )

                wmag = jnp.abs(w)
                dw_exc = consts.K_HDP * rule_basis * wmag
                dw_inh = -consts.K_HDP * rule_basis * wmag
                dw_w_ctrl = consts.K_w_ctrl * (consts.wmag_baseline - wmag)
                dw = jnp.where(consts.exc_mask, dw_exc, dw_inh) + dw_w_ctrl
                wmag_next = jnp.clip(wmag + consts.dt * dw, consts.w_floor, consts.w_ceiling)
                w_next = jnp.where(consts.exc_mask, wmag_next, -wmag_next)
                if cfg.has_plastic_edge:
                    w_next = jnp.where(consts.plastic_edge, w_next, w)
            else:
                w_next = w

            v_reset, u_reset, syn_next = _bound_state(v_reset, u_reset, syn_next)
            source_proxy = _source_proxy_from_components(
                current_total, spikes, consts.source_scale, dtype=jdtype
            )

            H_rec = (
                H_next
                if not cfg.has_record_h_idx
                else jnp.take(H_next, consts.record_h_idx, axis=0)
            )
            if cfg.record_weight_trace:
                w_rec = (
                    w_next
                    if not cfg.has_record_w_idx
                    else jnp.take(w_next, consts.record_w_idx, axis=0)
                )
                outputs = (v_reset, spikes, source_proxy, H_rec, w_rec, r_bar_next, I_H)
            else:
                outputs = (v_reset, spikes, source_proxy, H_rec, r_bar_next, I_H)
            if cfg.record_boundary_components:
                outputs = outputs + (S_L, S_H, minus_B_prime, dh)
            if cfg.record_edge_current:
                outputs = outputs + (edge_current,)
            carry_out = (v_reset, u_reset, spikes, syn_next, H_next, w_next, r_bar_next)
            if cfg.has_nonzero_delay:
                carry_out = carry_out + (spike_hist_next,)
            return carry_out, outputs

        v, u, prev_spikes, syn_state, H, w = carry_core

        # (1) Synaptic current.
        edge_current = w * syn_state
        syn = _segment_sum(edge_current, consts.post, cfg.n_neurons)
        wmag = jnp.abs(w)
        W_burden = _segment_sum(wmag, consts.pre, cfg.n_neurons)
        # NOTE: uses the carry (previous-step) H, one step lagged behind H_next
        # computed below in (2) -- negligible at small dt but not exact. Also
        # note dH_income below is alpha*syn only, so the extra current this
        if cfg.h_dim == 1:
            h_readout = H
            syn_h = syn
            prev_spikes_h = prev_spikes
            W_burden_h = W_burden
        else:
            h_readout = jnp.matmul(H, consts.readout, precision=jax.lax.Precision.HIGHEST)
            syn_h = syn[:, None]
            prev_spikes_h = prev_spikes[:, None]
            W_burden_h = W_burden[:, None]
        boost = 1.0 + consts.H_boost_gain * jnp.maximum(0.0, 1.0 - h_readout)
        current_native = (consts.drive + sched_t) * boost + syn + consts.noise_coef * noise_t

        # (2) Update H_i: income from incoming synaptic current, spending
        # from the neuron's own previous-step firing and outgoing weight
        # burden (prev_spikes avoids circularity with this step's spikes,
        # which are only known after step 4). Passive income restores H toward
        # 1 without an explicit linear controller (rho_passive/H_i**2).
        # W_burden is an abs-sum over a neuron's outgoing edges (E and I
        # pooled) -- intentional metabolic-cost framing (both excitation and
        # inhibition consume resources), not an E/I-signed drive term; it can
        # therefore stay near-constant even while HDP redistributes weight
        # between E and I edges on the same neuron.
        dist_floor = jnp.clip(H - consts.H_min, consts.barrier_eps, None)
        dist_ceil = jnp.clip(consts.H_max - H, consts.barrier_eps, None)
        barrier_force = consts.barrier_c / (dist_floor * dist_floor) - consts.barrier_d / (
            dist_ceil * dist_ceil
        )
        dH_income = consts.alpha * syn_h + consts.beta
        dH_rate = (
            -consts.gamma * H * prev_spikes_h
        )  # H-taxed: output spending scaled by resource level
        dH_weight = -consts.delta * W_burden_h
        dH_passive = consts.rho_passive / jnp.maximum(
            H * H, 1e-8
        )  # Passive income: stronger at low H -- NOTE this
        # term is >=0 everywhere H>0, so it can cushion H near the floor but can NEVER pull H back
        # down from above H*=1 on its own. Root-caused 2026-07-01 (F-017/F-019): with gamma=delta=0
        # (DEFAULT_HDP's own base kwargs), dH_income/dH_rate/dH_weight/dH_passive are ALL >=0, so
        # nothing opposes upward drift except barrier_force very close to H_max -- confirmed via the
        # full rho_passive sweep (scripts/hdp_v2_rho_sweep.py): H_max_obs pinned near H_max=10 across
        # nearly the entire swept range, at every rho_passive value, because H is only ever stopped by
        # the hard clip, never by a real restoring force. K_ctrl_arr*(1-H) is genuinely two-sided
        # (positive below H*=1, negative above) -- reviving it as a live term below closes this gap.
        dH_ctrl = consts.K_ctrl * (1.0 - H)  # Revived 2026-07-01 -- was dead code (computed, unused).
        dH = dH_income + dH_rate + dH_weight + dH_passive + dH_ctrl + barrier_force
        if cfg.h_dim > 1:
            dH = dH + jnp.matmul(H, consts.coupling.T, precision=jax.lax.Precision.HIGHEST)
        H_next = jnp.clip(H + consts.tau_factor * dH, consts.H_min, consts.H_max)

        # (3) Update plastic weights from the updated H_i using the selected rule family.
        # All rules use postsynaptic-indexed weight updates (sign safety applied via exc_mask).
        if cfg.h_dim == 1:
            H_pre = H_next[consts.pre]
            H_post = H_next[consts.post]
        else:
            H_pre = jnp.matmul(H_next[consts.pre], consts.readout, precision=jax.lax.Precision.HIGHEST)
            H_post = jnp.matmul(H_next[consts.post], consts.readout, precision=jax.lax.Precision.HIGHEST)

        # Compute rule basis per edge, depending on hdp_rule.
        # signed_linear: basis ~ (H_post - H_pre), flipped to preserve postsynaptic-indexing invariant
        # signed_quadratic: basis ~ (H_post - H_pre)|H_post - H_pre|, preserving quadratic shape
        # hebbian_product: basis ~ H_pre * H_post, applied symmetrically
        if cfg.hdp_rule == "signed_linear":
            rule_basis = H_post - H_pre
        elif cfg.hdp_rule == "signed_quadratic":
            diff = H_post - H_pre
            rule_basis = diff * jnp.abs(diff)
        elif cfg.hdp_rule == "hebbian_product":
            rule_basis = H_pre * H_post
        else:
            raise ValueError(
                f"Unknown hdp_rule: {cfg.hdp_rule}. Must be one of: signed_linear, signed_quadratic, hebbian_product"
            )

        # NOTE: dw is proportional to the edge's current wmag (multiplicative
        # rule) -- an edge clipped to w_floor gets a proportionally tiny
        # learning signal and stops evolving in practice. Intentional (mirrors
        # multiplicative/log-domain plasticity rules and keeps dw scale-free
        # across a wide weight range), but not swap-in-additive without
        # re-verifying every tuned preset's dynamics -- external review 2026-07-14.
        if cfg.has_plastic_weights:
            dw_exc = consts.K_HDP * rule_basis * wmag
            dw_inh = -consts.K_HDP * rule_basis * wmag
            dw_w_ctrl = consts.K_w_ctrl * (consts.wmag_baseline - wmag)
            dw = jnp.where(consts.exc_mask, dw_exc, dw_inh) + dw_w_ctrl
            wmag_next = jnp.clip(wmag + consts.dt * dw, consts.w_floor, consts.w_ceiling)
            w_next = jnp.where(consts.exc_mask, wmag_next, -wmag_next)
            if cfg.has_plastic_edge:
                w_next = jnp.where(consts.plastic_edge, w_next, w)
        else:
            w_next = w

        # (4) Integrate the neuron (Izhikevich) and detect spikes.
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du
        v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
        spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
        if cfg.has_nonzero_delay:
            presyn = _delayed_presynaptic_spikes(
                spikes, spike_hist, t_idx, consts.pre, consts.delay_steps
            )
            syn_next = syn_state * consts.decay + presyn
            slot = jnp.mod(t_idx, cfg.bufsize)
            spike_hist_next = spike_hist.at[slot].set(spikes)
        else:
            syn_next = syn_state * consts.decay + spikes[consts.pre]

        # (5) Spikes consume H_i (discrete drain on neurons that just fired).
        # NOTE: intentionally NOT divided by tau_i (see docstring) -- at any
        # nonzero C_spike this drain is the same absolute size regardless of a
        # neuron's size-scaled tau_i, so it does not follow the "larger/slower
        # neurons adapt slower" contract the continuous dH/dt terms follow.
        # C_spike=0.0 in every shipped preset today, so this is currently
        # inert everywhere; flagged, not changed, without re-verifying presets
        # that would enable it -- external review 2026-07-14.
        if cfg.c_spike_off:
            # Bit-exact skip: C_spike=0 with finite 0/1 spikes makes the drain
            # bitwise +0, and H_next is already clipped above, so
            # clip(H_next - 0) == H_next == clip(H_next). I-006: covered by
            # tests/test_h_boundary_isolated.py.
            H_final = H_next
        else:
            spike_drain = spikes if cfg.h_dim == 1 else spikes[:, None]
            H_final = jnp.clip(
                H_next - consts.C_spike * spike_drain,
                consts.H_min,
                consts.H_max,
            )

        v_reset, u_reset, syn_next = _bound_state(v_reset, u_reset, syn_next)
        source_proxy = _source_proxy_from_components(
            current_native, spikes, consts.source_scale, dtype=jdtype
        )
        H_rec = (
            H_final
            if not cfg.has_record_h_idx
            else jnp.take(H_final, consts.record_h_idx, axis=0)
        )
        if cfg.record_weight_trace:
            w_rec = (
                w_next
                if not cfg.has_record_w_idx
                else jnp.take(w_next, consts.record_w_idx, axis=0)
            )
            outputs = (v_reset, spikes, source_proxy, H_rec, w_rec)
        else:
            outputs = (v_reset, spikes, source_proxy, H_rec)
        if cfg.record_dH_components:
            outputs = outputs + (dH_income, dH_rate, dH_weight, dH_passive, barrier_force)
        if cfg.record_edge_current:
            outputs = outputs + (edge_current,)
        carry_out = (v_reset, u_reset, spikes, syn_next, H_final, w_next)
        if cfg.has_nonzero_delay:
            carry_out = carry_out + (spike_hist_next,)
        return carry_out, outputs

    return _scan_hw_strided(
        step,
        init,
        xs,
        cfg.n_steps,
        cfg.record_stride,
        cfg.hw_indices,
        unroll=cfg.unroll,
    )


def standard_receptor_tau_table(dtype: str = "float32") -> jax.Array:
    """Return the receptor_index → tau_ms lookup table used by v0.0.11.

    The table is built from :func:`standard_receptor_specs` so the kernel and
    the declarative receptor metadata cannot drift apart. It carries no
    biological-calibration claim: the entries are native time constants for a
    reduced exponential synaptic state, not patch-clamp-derived kinetics.
    """

    jdtype = _dtype_from_policy(dtype)
    specs = standard_receptor_specs()
    by_index = {spec.receptor_index: spec for spec in specs.values()}
    n = max(by_index) + 1 if by_index else 0
    return jnp.asarray(
        [float(by_index[i].tau_ms) for i in range(n)],
        dtype=jdtype,
    )


def _edge_tau_from_receptor_index(receptor_index: jax.Array, dtype: str = "float32") -> jax.Array:
    """Map ``edges.receptor_index`` to the v0.0.11 standard tau table."""

    jdtype = _dtype_from_policy(dtype)
    table = standard_receptor_tau_table(dtype=dtype)
    if not _holds_tracer(receptor_index):
        idx_host = np.asarray(receptor_index)
        if idx_host.size > 0 and not bool(
            np.all((idx_host >= 0) & (idx_host < table.shape[0]))
        ):
            raise ValueError(
                f"receptor_index values must be in [0, {table.shape[0] - 1}], "
                f"got min={np.min(idx_host)!r}, max={np.max(idx_host)!r}"
            )
    idx = jnp.clip(receptor_index.astype(jnp.int32), 0, table.shape[0] - 1)
    return jnp.take(table, idx).astype(jdtype)


def synaptic_tau_from_mechanism(mechanism: Sequence[str], *, dtype: str = "float32") -> jax.Array:
    """Map declared receptor-mechanism names to per-edge tau (Synaptic Tensor, tau stage).

    Vectorized lookup over :func:`standard_receptor_specs` -- the same table
    :func:`standard_receptor_tau_table`/:func:`_edge_tau_from_receptor_index`
    use, but keyed by mechanism name (``"AMPA"``, ``"GABA_A"``, ``"NMDA"``,
    ``"GABA_B"``) instead of an already-resolved ``receptor_index``. This is
    additive: it does not change how ``core._compile_connection_rules`` infers
    tau from weight sign today.

    Raises ``ValueError`` on an unrecognized mechanism name -- unlike
    :func:`cable_filter_tau`'s cell-type fallback, silently substituting the
    wrong synaptic mechanism is worse than failing loudly.
    """

    jdtype = _dtype_from_policy(dtype)
    specs = standard_receptor_specs()
    try:
        tau_ms = [float(specs[m].tau_ms) for m in mechanism]
    except KeyError as exc:
        raise ValueError(
            f"unrecognized receptor mechanism {exc.args[0]!r}; valid names: {sorted(specs)}"
        ) from exc
    return jnp.asarray(tau_ms, dtype=jdtype)


def synaptic_current_tensor(spikes_pre: jax.Array, tau_ms: jax.Array, dt_ms: float) -> jax.Array:
    """Standalone single-pole synaptic current tensor (Synaptic Tensor, filter stage).

    Factors out the exact per-edge synaptic state update used inline by
    :func:`simulate_edge_recurrent_izhikevich`/
    :func:`simulate_receptor_exponential_izhikevich`
    (``syn_next = syn_state * exp(-dt/tau) + spike``) as an explicit, named,
    reusable operator -- usable outside the full ``simulate()`` orchestration
    for diagnostics or parameter sweeps. A single-exponential decay model
    (no separate rise time constant), matching the kernels exactly.

    Parameters:
        spikes_pre: per-channel spike/input trace, shape ``[T, E]``.
        tau_ms: per-channel time constant in milliseconds, shape ``[E]``.
        dt_ms: simulation timestep in milliseconds.

    Returns: synaptic state trace, shape ``[T, E]``.
    """

    if spikes_pre.shape[-1] != tau_ms.shape[0]:
        raise ValueError(
            f"spikes_pre channel dim {spikes_pre.shape[-1]} != tau_ms length {tau_ms.shape[0]}"
        )
    if not _holds_tracer(dt_ms) and (
        isinstance(dt_ms, (bool, np.bool_))
        or not (np.isfinite(float(dt_ms)) and float(dt_ms) >= 0.0)
    ):
        raise ValueError(f"dt_ms must be finite and >= 0, got {dt_ms!r}")
    if not _holds_tracer(tau_ms):
        tau_host = np.asarray(tau_ms)
        if tau_host.size > 0 and not bool(np.all(np.isfinite(tau_host) & (tau_host > 0.0))):
            raise ValueError("tau_ms entries must be finite and > 0")
    jdtype = tau_ms.dtype
    decay = jnp.exp(-jnp.asarray(dt_ms, dtype=jdtype) / tau_ms)
    spikes_pre = spikes_pre.astype(jdtype)

    def step(syn, spk):
        syn_next = syn * decay + spk
        return syn_next, syn_next

    syn0 = jnp.zeros_like(tau_ms)
    _, trace = jax.lax.scan(step, syn0, spikes_pre)
    return trace


def synaptic_tensor_report(
    tau_ms: jax.Array, mechanism: "Sequence[str] | None" = None
) -> dict[str, Any]:
    """JSON-safe truth-gate report for a :func:`synaptic_current_tensor` call."""

    has_vals = int(tau_ms.size) > 0
    finite = bool(jnp.all(jnp.isfinite(tau_ms)))
    return {
        "tau_ms_mean": float(jnp.mean(tau_ms)) if (finite and has_vals) else None,
        "tau_ms_min": float(jnp.min(tau_ms)) if (finite and has_vals) else None,
        "tau_ms_max": float(jnp.max(tau_ms)) if (finite and has_vals) else None,
        "mechanism": list(mechanism) if mechanism is not None else None,
        "finite_tau": finite,
        "source_calibration_status": "metadata_only_uncalibrated",
        "physical_amplitude_calibrated": False,
        "claim_level": "computational_scaffold",
    }


def simulate_receptor_exponential_izhikevich(
    params: IzhikevichParams,
    edges: EdgeList,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    dtype: str = "float32",
    drive_schedule: "jax.Array | None" = None,
    silence_mask: "jax.Array | None" = None,
    noise_scale: "jax.Array | float | None" = None,
) -> tuple[jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """v0.0.11 receptor-indexed exponential recurrent kernel.

    The kernel keeps one scalar synaptic state per edge (``syn_state.shape ==
    (n_edges,)``) and selects the exponential decay per edge from
    ``edges.receptor_index`` via :func:`standard_receptor_tau_table`. Two
    different receptor channels on the same anatomical connection are
    represented as two separate edges with identical ``pre``/``post`` but
    different ``receptor_index``; the kernel does not expand state to
    ``(n_edges, n_receptors)``.

    The aggregation rule ``segment_sum(weight * syn_state, post, n_neurons)``
    guarantees each edge contributes exactly once to its postsynaptic native
    recurrent input. Receptor reversal potentials are metadata-only and are
    not used in the current computation; weights remain native/unphysical and
    no conductance equation ``g * (V - E_rev)`` is computed.

    When ``drive_schedule`` is None the existing scan path is preserved exactly.
    When provided, it must have shape ``(n_steps, n_neurons)`` and is added as
    native uncalibrated current at each timestep. ``noise_scale`` sets the
    stochastic-current coefficient: ``None`` keeps the historical 0.5 scalar; a
    scalar or ``(n_neurons,)`` array gives per-neuron control of internal noise.
    It is defined at the reference step 0.5 ms (``DT_REF_MS``); the realized
    coefficient is scaled by ``sqrt(0.5 / dt_ms)``.

    Delay contract: this kernel has no finite-delay path; ``edges.delay_steps``
    must be all zero (negative values are rejected outright). Nonzero delays
    select ``simulate_edge_recurrent_izhikevich`` instead.
    """

    _validate_edge_delays_nonnegative_eager(edges)
    if not _edge_delays_all_zero(edges):
        raise ValueError(
            "receptor_exponential synaptic_kernel has no finite-delay path; "
            "edges.delay_steps must be all zero (use the default exponential "
            "synaptic kernel for finite edge delays)"
        )

    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(noise_scale, dt_ms, jdtype)
    pre = edges.pre.astype(jnp.int32)
    post = edges.post.astype(jnp.int32)
    weight = _resolved_edge_weight(edges, jdtype, params)
    tau_per_edge = jnp.maximum(
        _edge_tau_from_receptor_index(resolve_receptor_index(edges), dtype=dtype),
        jnp.asarray(1e-6, dtype=jdtype),
    )
    decay = jnp.exp(-dt / tau_per_edge)
    n_neurons = params.v0.shape[0]

    if silence_mask is not None:
        s_mask = silence_mask.astype(jdtype)
    else:
        s_mask = jnp.ones(params.v0.shape[0], dtype=jdtype)

    key, noise_key = jax.random.split(key)
    bulk_noise = jax.random.normal(
        noise_key, shape=(int(n_steps), params.v0.shape[0]), dtype=jdtype
    )

    init = (
        params.v0.astype(jdtype),
        params.u0.astype(jdtype),
        jnp.zeros_like(params.v0, dtype=jdtype),
        jnp.zeros((edges.n_edges,), dtype=jdtype),
    )

    # Single schedule path (None = exact-zero schedule, bit-for-bit legacy).
    if drive_schedule is None:
        sched = jnp.zeros_like(bulk_noise)
    else:
        sched = drive_schedule.astype(jdtype)

    cfg = _ReceptorExpIzhScanConfig(
        n_neurons=n_neurons,
        n_steps=int(n_steps),
        dtype=dtype,
        has_custom_vq=params.v_lin is not None,
    )
    consts = _ReceptorExpIzhScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if cfg.has_custom_vq else None,
        v_const=vq[1] if cfg.has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        source_scale=source_scale,
        dt=dt,
        noise_coef=noise_coef,
        pre=pre,
        post=post,
        weight=weight,
        decay=decay,
        s_mask=s_mask,
    )
    final, (voltages, spikes, sources) = _run_receptor_exp_izh_scan(
        cfg, consts, init, sched, bulk_noise
    )

    final_state = {
        "v": final[0],
        "u": final[1],
        "prev_spikes": final[2],
        "syn_state": final[3],
        "tau_per_edge": tau_per_edge,
    }
    return voltages, spikes, sources, final_state


class _ReceptorExpIzhScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_receptor_exp_izh_scan`."""

    n_neurons: int
    n_steps: int
    dtype: str
    has_custom_vq: bool


class _ReceptorExpIzhScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_receptor_exp_izh_scan`."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    noise_coef: jax.Array
    pre: jax.Array
    post: jax.Array
    weight: jax.Array
    decay: jax.Array
    s_mask: jax.Array


@partial(jax.jit, static_argnums=(0,))
def _run_receptor_exp_izh_scan(
    cfg: _ReceptorExpIzhScanConfig,
    consts: _ReceptorExpIzhScanConsts,
    init: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    sched: jax.Array,
    bulk_noise: jax.Array,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
]:
    """Hoisted scan kernel for :func:`simulate_receptor_exponential_izhikevich`."""
    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )

    def step(carry, xs_t):
        sched_t, noise_t = xs_t
        v, u, prev_spikes, syn_state = carry
        edge_drive = consts.weight * syn_state
        syn = _segment_sum(edge_drive, consts.post, cfg.n_neurons)
        current_native = consts.drive + sched_t + syn + consts.noise_coef * noise_t
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du

        # Apply silence_mask
        v_next = jnp.where(consts.s_mask > 0.5, v_next, consts.c)
        spikes_bool = (v_next >= 30.0) & (consts.s_mask > 0.5)
        spikes = spikes_bool.astype(jdtype)

        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)
        syn_next = syn_state * consts.decay + spikes[consts.pre]
        source_proxy = _source_proxy_from_components(
            current_native, spikes, consts.source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, spikes, syn_next), (v_reset, spikes, source_proxy)

    return jax.lax.scan(step, init, xs=(sched, bulk_noise), length=cfg.n_steps)


def simulate_dynamic_ei_coupling(
    params: IzhikevichParams,
    n_steps: int,
    dt_ms: float,
    key: jax.Array,
    *,
    g_ei: float = 5.0,
    g_ie: float = 3.0,
    tau_syn_e_ms: float = 5.0,
    tau_syn_i_ms: float = 10.0,
    dtype: str = "float32",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Simulate two-neuron E/I with dynamic synaptic coupling via lax.scan.

    Uses first-order exponential synaptic traces with per-neuron decay.
    syn_traces is included in the carry tuple so it evolves across timesteps.

    Args:
        params: IzhikevichParams for the network (expects n_neurons=2,
            neurons[0]=E, neurons[1]=I).
        n_steps: Number of simulation timesteps.
        dt_ms: Timestep in milliseconds.
        key: JAX PRNG key.
        g_ei: E→I coupling conductance (excitatory, model units).
        g_ie: I→E coupling conductance (inhibitory, magnitude, model units).
        tau_syn_e_ms: Excitatory synaptic time constant (ms).
        tau_syn_i_ms: Inhibitory synaptic time constant (ms).
        dtype: Float dtype policy.

    Returns:
        Tuple of (voltages, spikes, syn_currents, sources), each shape
        (n_steps, n_neurons). syn_currents is the dynamic synaptic current
        injected into each neuron at each timestep.

    Note: source_calibration_status = uncalibrated_izhikevich_native_current.
    No physical amplitude claim is made.
    """
    if params.n_neurons != 2:
        raise ValueError(
            f"simulate_dynamic_ei_coupling expects n_neurons=2, got {params.n_neurons}"
        )
    if not _holds_tracer(dt_ms) and (
        isinstance(dt_ms, (bool, np.bool_))
        or not (np.isfinite(float(dt_ms)) and float(dt_ms) > 0.0)
    ):
        raise ValueError(f"dt_ms must be finite and > 0, got {dt_ms!r}")
    for name, val in (("tau_syn_e_ms", tau_syn_e_ms), ("tau_syn_i_ms", tau_syn_i_ms)):
        if not _holds_tracer(val) and (
            isinstance(val, (bool, np.bool_))
            or not (np.isfinite(float(val)) and float(val) > 0.0)
        ):
            raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    jdtype = _dtype_from_policy(dtype)
    a = params.a.astype(jdtype)
    b = params.b.astype(jdtype)
    vq = _v_coefs(params, jdtype)
    c = params.c.astype(jdtype)
    d = params.d.astype(jdtype)
    drive = params.drive.astype(jdtype)
    source_scale = params.source_scale.astype(jdtype)
    dt = jnp.asarray(dt_ms, dtype=jdtype)
    noise_coef = _noise_coef(None, dt_ms, jdtype)

    # Per-synapse exponential decay constants
    # syn_traces[0] = E neuron trace (used to compute E→I current)
    # syn_traces[1] = I neuron trace (used to compute I→E current)
    tau_syn = jnp.asarray([tau_syn_e_ms, tau_syn_i_ms], dtype=jdtype)
    decay = jnp.exp(-dt / jnp.maximum(tau_syn, jnp.asarray(1e-6, dtype=jdtype)))

    # Coupling gain vector: syn_traces @ gain_matrix gives per-neuron syn current
    # E→I: g_ei * syn_traces[0] injected into neuron 1 (I)
    # I→E: -g_ie * syn_traces[1] injected into neuron 0 (E)
    g_ei_scalar = jnp.asarray(g_ei, dtype=jdtype)
    g_ie_scalar = jnp.asarray(g_ie, dtype=jdtype)

    syn_traces_init = jnp.zeros(2, dtype=jdtype)

    init = (
        params.v0.astype(jdtype),
        params.u0.astype(jdtype),
        jnp.zeros_like(params.v0, dtype=jdtype),
        syn_traces_init,  # syn_traces in carry
        key,
    )

    cfg = _DynamicEICouplingScanConfig(
        n_steps=int(n_steps),
        dtype=dtype,
        has_custom_vq=params.v_lin is not None,
    )
    consts = _DynamicEICouplingScanConsts(
        a=a,
        b=b,
        v_lin=vq[0] if cfg.has_custom_vq else None,
        v_const=vq[1] if cfg.has_custom_vq else None,
        c=c,
        d=d,
        drive=drive,
        source_scale=source_scale,
        dt=dt,
        noise_coef=noise_coef,
        decay=decay,
        g_ei_scalar=g_ei_scalar,
        g_ie_scalar=g_ie_scalar,
    )
    return _run_dynamic_ei_coupling_scan(cfg, consts, init)


class _DynamicEICouplingScanConfig(NamedTuple):
    """Hashable static configuration for :func:`_run_dynamic_ei_coupling_scan`."""

    n_steps: int
    dtype: str
    has_custom_vq: bool


class _DynamicEICouplingScanConsts(NamedTuple):
    """Explicit traced array inputs for :func:`_run_dynamic_ei_coupling_scan`."""

    a: jax.Array
    b: jax.Array
    v_lin: jax.Array | None
    v_const: jax.Array | None
    c: jax.Array
    d: jax.Array
    drive: jax.Array
    source_scale: jax.Array
    dt: jax.Array
    noise_coef: jax.Array
    decay: jax.Array
    g_ei_scalar: jax.Array
    g_ie_scalar: jax.Array


@partial(jax.jit, static_argnums=(0,))
def _run_dynamic_ei_coupling_scan(
    cfg: _DynamicEICouplingScanConfig,
    consts: _DynamicEICouplingScanConsts,
    init: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Hoisted scan kernel for :func:`simulate_dynamic_ei_coupling`."""
    jdtype = _dtype_from_policy(cfg.dtype)
    vq = (
        (consts.v_lin, consts.v_const)
        if cfg.has_custom_vq
        else (IZH_V_LIN_STANDARD, IZH_V_CONST_STANDARD)
    )

    def step(carry, _):
        v, u, prev_spikes, syn_traces, rng = carry
        rng, noise_key = jax.random.split(rng)
        noise = consts.noise_coef * jax.random.normal(noise_key, shape=v.shape).astype(jdtype)

        # Dynamic synaptic current from traces
        # E→I: positive current into neuron 1
        # I→E: negative current into neuron 0
        syn_current_ei = consts.g_ei_scalar * syn_traces[0]  # excitatory to I
        syn_current_ie = -consts.g_ie_scalar * syn_traces[1]  # inhibitory to E
        syn_currents = jnp.asarray([syn_current_ie, syn_current_ei], dtype=jdtype)

        current_native = consts.drive + syn_currents + noise
        dv, du = _izhikevich_dv_du(v, u, current_native, consts.a, consts.b, vq=vq)
        v_next = v + consts.dt * dv
        u_next = u + consts.dt * du
        spikes_bool = v_next >= 30.0
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, consts.c, v_next)
        u_reset = jnp.where(spikes_bool, u_next + consts.d, u_next)

        # Update synaptic traces (exponential decay + spike injection)
        syn_traces_next = syn_traces * consts.decay + spikes

        source_proxy = _source_proxy_from_components(
            current_native, spikes, consts.source_scale, dtype=jdtype
        )
        return (v_reset, u_reset, spikes, syn_traces_next, rng), (
            v_reset,
            spikes,
            syn_currents,
            source_proxy,
        )

    _, (voltages, spikes, syn_currents, sources) = jax.lax.scan(
        step, init, xs=None, length=cfg.n_steps
    )
    return voltages, spikes, syn_currents, sources


# Backwards-compatible name from v0.0.3.
simulate_izhikevich_eig = simulate_eig_izhikevich


# =============================================================================
# Patch C: Multi-Area Emitter Runtime
# =============================================================================


def simulate_multi_area_izhikevich(
    neurons_df: "Mapping[str, any]",
    positions_m: "jax.Array",
    W: "jax.Array",
    source_tensor: "jax.Array | None" = None,
    control_params: "Mapping[str, float] | None" = None,
    cfg: "any" = None,
    n_steps: "int | None" = None,
    dt_ms: float = 0.1,
    seed: int = 0,
    dtype: str = "float32",
) -> tuple["jax.Array", "jax.Array"]:
    """Simulate multi-area Izhikevich network with laminar connectivity.

    Parameters
    ----------
    neurons_df : Mapping[str, Any]
        Neuron dataframe with keys: area, layer, cell_type, and positional data.
    positions_m : jax.Array
        Neuron positions [N, 3].
    W : jax.Array
        Connectivity matrix [N, N]. The kernel receives ``0.1 * W`` (a fixed
        gain for emitter compatibility, not a parameter).
    source_tensor : jax.Array, optional
        Driving source tensor [T, N]. If provided, used as drive_schedule.
    control_params : Mapping[str, float], optional
        ``drive_scale`` multiplies the drive (default 1.0); ``noise_scale`` is the
        stochastic-current coefficient (undeclared: the kernel's 0.5).
    cfg : Any, optional
        Configuration object (used for metadata only).
    n_steps : int, optional
        Number of simulation steps. If None, inferred from source_tensor or cfg.
    dt_ms : float
        Time step in milliseconds (default 0.1).
    seed : int
        PRNG seed (default 0).
    dtype : str
        Data type (default "float32").

    Returns
    -------
    spikes : jax.Array
        Spike raster [T, N].
    voltages : jax.Array
        Membrane potentials [T, N].
    """
    import jax
    import jax.numpy as jnp

    if control_params is None:
        control_params = {}

    n = len(neurons_df.get("area", [""]))
    if n == 0:
        raise ValueError("neurons_df is empty")

    # Infer number of steps
    if n_steps is None:
        if source_tensor is not None:
            n_steps = source_tensor.shape[0]
        elif cfg is not None and hasattr(cfg, "metadata") and "duration_ms" in cfg.metadata:
            duration_ms = cfg.metadata["duration_ms"]
            from ._signals import _grid_step_index

            n_steps = _grid_step_index(duration_ms, dt_ms)
        else:
            n_steps = 1000  # Default fallback

    # Create Izhikevich parameters from neuron metadata while preserving input order.
    cell_types = tuple(neurons_df.get("cell_type", ["E"] * n))
    if len(cell_types) != n:
        raise ValueError(
            f"neurons_df['cell_type'] length {len(cell_types)} != neuron count {n}"
        )
    layer_labels = tuple(neurons_df.get("layer", ["unknown"] * n))
    params = izhikevich_params_from_labels(
        cell_types,
        layer_labels=layer_labels,
        dtype=dtype,
        build_dense_connectivity=False,
    )

    # Rescale connectivity matrix to be compatible with emitter gains
    W_compat = jnp.asarray(W, dtype=_dtype_from_policy(dtype)) * 0.1

    # Update params with custom connectivity
    params = IzhikevichParams(
        a=params.a,
        b=params.b,
        c=params.c,
        d=params.d,
        drive=params.drive * control_params.get("drive_scale", 1.0),
        sign=params.sign,
        W=W_compat,
        v0=params.v0,
        u0=params.u0,
        source_scale=params.source_scale,
        labels=params.labels,
        layer_labels=layer_labels,
        v_lin=params.v_lin,
        v_const=params.v_const,
    )

    # Create PRNG key
    key = jax.random.PRNGKey(seed)

    # Simulate with optional source drive schedule
    voltages, spikes, _ = simulate_eig_izhikevich(
        params,
        n_steps=n_steps,
        dt_ms=dt_ms,
        key=key,
        dtype=dtype,
        drive_schedule=source_tensor,
        noise_scale=control_params.get("noise_scale"),
    )

    return spikes, voltages


# -----------------------------------------------------------------------------
# Generalized emitter facade classes used by tutorials and smoke tests.
# -----------------------------------------------------------------------------
from typing import NamedTuple as _NamedTuple


class EmitterState(_NamedTuple):
    """Documented public class `EmitterState`."""

    v: jax.Array
    u: jax.Array
    spikes: jax.Array
    key: jax.Array
    step_count: jax.Array


class EmitterOutput(_NamedTuple):
    """Documented public class `EmitterOutput`."""

    voltage: jax.Array
    spikes: jax.Array
    source: jax.Array
    finite: jax.Array

    @property
    def dtype(self) -> str:
        """Documented public function `dtype`."""
        return str(self.voltage.dtype)


class Emitter:
    """Base class for package-level emitter facades."""

    def initial_state(self, seed: int = 0) -> EmitterState:
        raise NotImplementedError(
            "Emitter.initial_state is not implemented on the base Emitter class; "
            "use a concrete emitter such as IzhikevichEmitter"
        )

    def step(
        self, state: EmitterState, input_t: jax.Array, *, dt_ms: float = 0.1
    ) -> tuple[EmitterState, EmitterOutput]:
        raise NotImplementedError(
            "Emitter.step is not implemented on the base Emitter class; "
            "use a concrete emitter such as IzhikevichEmitter"
        )


class IzhikevichEmitter(Emitter):
    """Reduced Izhikevich emitter facade with a JAX step function."""

    def __init__(
        self,
        n: int | None = None,
        *,
        n_neurons: int | None = None,
        dtype: str = "float32",
        cell_type_fractions: Mapping[str, float] | None = None,
    ):
        self.n = int(n if n is not None else (n_neurons if n_neurons is not None else 1))
        if self.n <= 0:
            raise ValueError(
                f"IzhikevichEmitter(n={self.n!r}) must be positive (>= 1); pass n >= 1"
            )
        self.dtype = dtype
        self.params = izhikevich_eig_params(
            self.n,
            cell_type_fractions or {"E": 0.75, "PV": 0.10, "SST": 0.08, "VIP": 0.07},
            dtype=dtype,
        )

    def initial_state(self, seed: int = 0) -> EmitterState:
        """Documented public function `initial_state`."""
        jdtype = _dtype_from_policy(self.dtype)
        return EmitterState(
            v=self.params.v0.astype(jdtype),
            u=self.params.u0.astype(jdtype),
            spikes=jnp.zeros((self.n,), dtype=jdtype),
            key=jax.random.PRNGKey(int(seed)),
            step_count=jnp.asarray(0, dtype=jnp.int32),
        )

    def step(
        self, state: EmitterState, input_t: jax.Array, *, dt_ms: float = 0.1
    ) -> tuple[EmitterState, EmitterOutput]:
        """Documented public function `step`."""
        jdtype = _dtype_from_policy(self.dtype)
        rng, noise_key = jax.random.split(state.key)
        input_t = jnp.asarray(input_t, dtype=jdtype)
        noise = _noise_coef(None, dt_ms, jdtype) * jax.random.normal(
            noise_key, shape=state.v.shape
        ).astype(jdtype)
        syn = jnp.matmul(self.params.W.astype(jdtype), state.spikes.astype(jdtype), precision=jax.lax.Precision.HIGHEST)
        current_native = self.params.drive.astype(jdtype) + input_t + syn + noise
        dt = jnp.asarray(dt_ms, dtype=jdtype)
        dv, du = _izhikevich_dv_du(state.v, state.u, current_native, self.params.a.astype(jdtype),
                                   self.params.b.astype(jdtype), vq=_v_coefs(self.params, jdtype))
        v_next = state.v + dt * dv
        u_next = state.u + dt * du
        spikes_bool = v_next >= 30.0
        spikes = spikes_bool.astype(jdtype)
        v_reset = jnp.where(spikes_bool, self.params.c.astype(jdtype), v_next)
        u_reset = jnp.where(spikes_bool, u_next + self.params.d.astype(jdtype), u_next)
        source = _source_proxy_from_components(
            current_native,
            spikes,
            self.params.source_scale.astype(jdtype),
            dtype=jdtype,
        )
        next_state = EmitterState(
            v=v_reset, u=u_reset, spikes=spikes, key=rng, step_count=state.step_count + 1
        )
        output = EmitterOutput(
            voltage=v_reset,
            spikes=spikes,
            source=source,
            finite=jnp.all(jnp.isfinite(v_reset)) & jnp.all(jnp.isfinite(source)),
        )
        return next_state, output


class GLIFEmitter(Emitter):
    """Generalized Leaky Integrate-and-Fire emitter: NOT implemented.

    Intentional placeholder (exported for API-surface stability) for a future
    multi-compartment or highly parameterized GLIF implementation. It cannot be
    constructed; instantiating it raises ``NotImplementedError``.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "GLIFEmitter is an intentional placeholder with no dynamics "
            "implemented; it cannot be constructed. Use NeuronalTensor with "
            "RuntimeConfiguration(emitter='lif') instead"
        )


class LIFEmitter(Emitter):
    """Leaky Integrate-and-Fire emitter: NOT implemented.

    Intentional placeholder (exported for API-surface stability) for a future
    standard single-compartment LIF implementation. It cannot be constructed;
    instantiating it raises ``NotImplementedError``.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "LIFEmitter is an intentional placeholder with no dynamics "
            "implemented; it cannot be constructed. Use NeuronalTensor with "
            "RuntimeConfiguration(emitter='lif') instead"
        )


class SynapseState(_NamedTuple):
    """Per-step synaptic state carried through the recurrent scan.

    ``trace`` is the synaptic activation/conductance trace array (one entry per
    synapse or edge), advanced by the synapse kernel at each time step. A
    NamedTuple so it registers as a JAX pytree for ``lax.scan``.
    """

    trace: jax.Array


class SynapseLayer:
    """Exponential synapse layer returning recurrent input currents."""

    def __init__(self, n: int, W: jax.Array, tau_ms: float = 5.0, dtype: str = "float32"):
        self.n = int(n)
        self.W = jnp.asarray(W, dtype=_dtype_from_policy(dtype))
        if self.W.shape != (self.n, self.n):
            raise ValueError(f"W must have shape {(self.n, self.n)}, got {self.W.shape}")
        if isinstance(tau_ms, (bool, np.bool_)) or not (
            np.isfinite(float(tau_ms)) and float(tau_ms) > 0.0
        ):
            raise ValueError(f"tau_ms must be finite and > 0, got {tau_ms!r}")
        self.tau_ms = float(tau_ms)
        self.dtype = dtype

    def initial_state(self) -> SynapseState:
        """Documented public function `initial_state`."""
        return SynapseState(trace=jnp.zeros((self.n,), dtype=_dtype_from_policy(self.dtype)))

    def step(
        self, state: SynapseState, pre_spikes: jax.Array, *, dt_ms: float = 0.1
    ) -> tuple[SynapseState, jax.Array]:
        """Documented public function `step`."""
        jdtype = _dtype_from_policy(self.dtype)
        decay = jnp.exp(-jnp.asarray(dt_ms, dtype=jdtype) / jnp.asarray(self.tau_ms, dtype=jdtype))
        trace_next = state.trace.astype(jdtype) * decay + jnp.asarray(pre_spikes, dtype=jdtype)
        current = jnp.matmul(self.W.astype(jdtype), trace_next, precision=jax.lax.Precision.HIGHEST)
        return SynapseState(trace=trace_next), current


# Re-export the second canonical HDP sanity emitter (jaxfne/emitters_homeostatic_ei.py)
# so `jaxfne.emitters.HomeostaticEIParams`/`.simulate_homeostatic_ei` work without a
# second import path -- the implementation lives in its own sibling module (this file
# is already 5000+ lines and organized around the Izhikevich/EIG scaffold).
from .emitters_homeostatic_ei import (  # noqa: E402
    ACTIVATION_RULES,
    CONDUCTANCE_RULES,
    HOMEOSTASIS_RULES,
    HomeostaticEIParams,
    simulate_homeostatic_ei,
    make_minimal_ei_params,
    make_hebbian_pairwise_rule,
)

# AdEx conductance kernel, same pattern (jaxfne/emitters_adex.py).
from .emitters_adex import (  # noqa: E402
    ADEX_CELL_TYPE_DEFAULTS,
    AdExParams,
    adex_step,
    make_adex_params,
    simulate_adex,
)
