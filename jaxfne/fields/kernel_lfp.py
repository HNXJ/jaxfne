"""Hybrid kernel LFP: the laminar LFP of passive multicompartment cells driven by point-network spikes.

The network runs on point neurons; the LFP is computed separately from multicompartment cells
(the hybrid scheme of Hagen et al. 2016, Cereb. Cortex 26:4461, doi:10.1093/cercor/bhw237). Each connection class (presynaptic
population onto a postsynaptic cell type, synapses on the compartments within a depth range) has a
kernel: the extracellular potential at each contact after one presynaptic spike. The LFP is the sum
over classes of the presynaptic spike count convolved with that class's kernel.

Cells are vertical cables (compartments are segments along the depth axis z, in um below the pia).
A synapse injects a current-based exponential input ``exp(-t / tau_syn)`` (nA; positive is inward,
depolarizing) into a passive cable:

    C_i dV_i/dt = -gL_i V_i + sum_j g_ij (V_j - V_i) + I_i(t)

solved exactly on the time grid (matrix exponential of the system augmented with the synaptic
trace). The transmembrane current of compartment i (capacitive + leak + synaptic, outward) equals
the axial current flowing into it, ``i_m = sum_j g_ij (V_j - V_i)``, and sums to zero over the cell.
Each compartment's current is spread uniformly along its segment (line source) in an infinite
homogeneous medium of conductivity sigma:

    phi_c = 1 / (4 pi sigma) * sum_k i_k / L_k * [asinh((z_k1 - z_c) / rho) - asinh((z_k0 - z_c) / rho)]

averaged over the lateral distances rho of the cells from the electrode axis.

Units: um, ms, nA, uF/cm^2, ohm cm^2, ohm cm, S/m; potentials in mV
(1 nA / (4 pi * 1 S/m * 1 um) = 1/(4 pi) mV). Every biophysical parameter is a required argument;
this module holds no biological defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..validation import _asarray_fixed, _is_bool_like, _is_traced

__all__ = [
    "CableCell",
    "cable_cell",
    "profile_cell",
    "synapse_weights_in_depth_range",
    "passive_membrane_currents",
    "line_source_matrix",
    "synapse_kernel",
    "kernel_lfp",
    "coherence_patches",
    "coherence_limited_lfp_power",
    "ElectrodeProbe",
    "make_dbc_probe",
    "make_neuropixels_probe",
    "line_source_matrix_3d",
    "probe_synapse_kernel",
    "apply_probe_impedance",
]


@dataclass(frozen=True)
class CableCell:
    """Vertical multicompartment cell.

    ``z0``/``z1`` are each compartment's end depths (um below the pia), ``diam`` its diameter (um),
    ``parent`` the index of the compartment it attaches to (-1 for the root, parents precede
    children). ``area_factor`` (default 1) multiplies the membrane area ``pi * diam * length`` while
    ``diam`` alone sets the axial resistance: a compartment can stand for several branches at one depth
    (or for spines).
    """

    z0: np.ndarray
    z1: np.ndarray
    diam: np.ndarray
    parent: tuple[int, ...]
    area_factor: np.ndarray | None = None

    def __post_init__(self) -> None:
        z0, z1, d = (np.asarray(a, np.float64) for a in (self.z0, self.z1, self.diam))
        n = len(self.parent)
        if not (z0.shape == z1.shape == d.shape == (n,)) or n == 0:
            raise ValueError("z0, z1, diam and parent must have one entry per compartment")
        af = np.ones(n) if self.area_factor is None else np.asarray(self.area_factor, np.float64)
        if af.shape != (n,) or not np.all(np.isfinite(af)) or not np.all(af > 0):
            raise ValueError("area_factor must be finite and positive, one per compartment")
        object.__setattr__(self, "area_factor", af.copy())
        if self.parent[0] != -1 or any(not (0 <= p < k) for k, p in enumerate(self.parent) if k > 0):
            raise ValueError("parent[0] must be -1 and every other parent must precede its child")
        if not (np.all(np.isfinite(z0)) and np.all(np.isfinite(z1))) or np.any(np.abs(z1 - z0) <= 0):
            raise ValueError("every compartment needs finite depths and a nonzero length")
        if not (np.all(np.isfinite(d)) and np.all(d > 0)):
            raise ValueError("every compartment diameter must be finite and positive")
        object.__setattr__(self, "z0", z0.copy())
        object.__setattr__(self, "z1", z1.copy())
        object.__setattr__(self, "diam", d.copy())

    @property
    def n_comp(self) -> int:
        return len(self.parent)

    @property
    def length(self) -> np.ndarray:
        return np.abs(self.z1 - self.z0)

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.z0 + self.z1)

    @property
    def area_cm2(self) -> np.ndarray:
        return np.pi * self.diam * self.length * self.area_factor * 1e-8


def cable_cell(sections: Sequence[Mapping]) -> CableCell:
    """Build a :class:`CableCell` from sections, each split into equal compartments.

    Each section is a mapping with ``z0``, ``z1`` (um), ``diam`` (um), ``n`` (compartments),
    ``parent`` (index of an earlier section, or -1 for the first) and optionally ``area_factor``.
    A section attaches to the last compartment of its parent section.
    """
    z0, z1, diam, factor, parent, last = [], [], [], [], [], []
    for s_idx, s in enumerate(sections):
        n_raw, p_raw = s["n"], s["parent"]
        if _is_bool_like(n_raw) or _is_bool_like(p_raw):
            raise ValueError(f"section {s_idx}: n and parent must not be boolean")
        n = int(n_raw)
        p = int(p_raw)
        if n < 1 or (s_idx == 0) != (p == -1) or (s_idx > 0 and not (0 <= p < s_idx)):
            raise ValueError(f"section {s_idx}: n must be >= 1, only section 0 has parent -1, parents precede")
        edges = np.linspace(float(s["z0"]), float(s["z1"]), n + 1)
        for k in range(n):
            parent.append(-1 if (p == -1 and k == 0) else (len(z0) - 1 if k > 0 else last[p]))
            z0.append(edges[k])
            z1.append(edges[k + 1])
            diam.append(float(s["diam"]))
            factor.append(float(s.get("area_factor", 1.0)))
        last.append(len(z0) - 1)
    return CableCell(np.array(z0), np.array(z1), np.array(diam), tuple(parent), np.array(factor))


def profile_cell(soma_z_um: float, soma_diam_um: float, soma_length_um: float,
                 branches: Sequence[Mapping]) -> CableCell:
    """Build a :class:`CableCell` from depth profiles: a soma compartment centred at ``soma_z_um`` and
    one chain per branch (e.g. up and down), each attached to the soma.

    A branch maps ``edges_um`` (n + 1 depths, strictly monotone, the first on the soma's surface) to
    ``area_um2`` (membrane area per bin, > 0) and ``diam_um`` (axial-equivalent diameter per bin, > 0,
    e.g. Rall's ``(sum d^1.5)^(2/3)`` over the branches crossing the bin). Each bin becomes a compartment
    with that diameter and the area factor that restores its membrane area.
    """
    half = 0.5 * _positive("soma_length_um", soma_length_um)
    z0, z1, diam, factor = [soma_z_um - half], [soma_z_um + half], [float(soma_diam_um)], [1.0]
    parent = [-1]
    for b in branches:
        e = np.asarray(b["edges_um"], np.float64)
        area = np.asarray(b["area_um2"], np.float64)
        d = np.asarray(b["diam_um"], np.float64)
        if e.ndim != 1 or len(e) < 2 or area.shape != (len(e) - 1,) or d.shape != (len(e) - 1,):
            raise ValueError("a branch needs n + 1 edges and n areas and diameters")
        step = np.diff(e)
        if not (np.all(step > 0) or np.all(step < 0)):
            raise ValueError("branch edges must be strictly monotone")
        if not (np.isclose(abs(e[0] - soma_z_um), half, rtol=0, atol=1e-9)):
            raise ValueError("a branch must start on the soma's surface")
        if not (np.all(area > 0) and np.all(d > 0)):
            raise ValueError("branch areas and diameters must be positive")
        for k in range(len(area)):
            parent.append(0 if k == 0 else len(z0) - 1)
            z0.append(e[k])
            z1.append(e[k + 1])
            diam.append(d[k])
            factor.append(area[k] / (np.pi * d[k] * abs(step[k])))
    return CableCell(np.array(z0), np.array(z1), np.array(diam), tuple(parent), np.array(factor))


def synapse_weights_in_depth_range(cell: CableCell, z_min: float, z_max: float) -> np.ndarray:
    """Synapse fraction per compartment: proportional to membrane area over the compartments whose
    midpoint depth lies in ``[z_min, z_max]`` (um); sums to 1. A range holding no compartment is
    refused."""
    m = (cell.mid >= z_min) & (cell.mid <= z_max)
    if not m.any():
        raise ValueError(f"no compartment midpoint in depth range [{z_min}, {z_max}] um")
    w = np.where(m, cell.area_cm2, 0.0)
    return w / w.sum()


def _positive(name: str, v: float) -> float:
    if _is_bool_like(v):
        raise ValueError(f"{name} must be finite and positive, not boolean; got {v!r}")
    fv = _finite_real(name, v)
    if fv <= 0:
        raise ValueError(f"{name} must be finite and positive; got {v!r}")
    return fv


def _finite_real(name: str, v: Any) -> float:
    if (
        _is_bool_like(v)
        or isinstance(v, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating))
    ):
        raise ValueError(f"{name} must be a finite real scalar; got {v!r}")
    ndim = getattr(v, "ndim", None)
    if ndim is not None and ndim != 0:
        raise ValueError(f"{name} must be a finite real scalar; got {v!r}")
    dtype = getattr(v, "dtype", None)
    if dtype is not None:
        try:
            kind = np.dtype(dtype).kind
        except TypeError:
            kind = None
        if kind in ("b", "c", "U", "S", "O"):
            raise ValueError(f"{name} must be a finite real scalar; got {v!r}")
    try:
        fv = float(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar; got {v!r}") from exc
    if not np.isfinite(fv):
        raise ValueError(f"{name} must be finite; got {v!r}")
    return fv


def _has_disallowed_leaf(value: Any) -> bool:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, (np.ndarray, jax.Array)):
            if np.dtype(item.dtype).kind in ("b", "c", "U", "S", "O"):
                return True
        elif (
            _is_bool_like(item)
            or isinstance(item, (bool, np.bool_, str, bytes, bytearray, complex, np.complexfloating))
        ):
            return True
    return False


def passive_membrane_currents(
    cell: CableCell,
    syn_weights: np.ndarray,
    *,
    tau_syn_ms: float,
    dt_ms: float,
    n_steps: int,
    cm_uF_cm2: float,
    rm_ohm_cm2: float,
    ra_ohm_cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Membrane potential (mV, from rest) and transmembrane current (nA, outward) per compartment,
    ``[n_steps, n_comp]`` at t = 0, dt, ..., after a synaptic current ``exp(-t / tau_syn)`` nA starts
    at t = 0, split over compartments by ``syn_weights`` (non-negative, summing to 1)."""
    tau, dt = _positive("tau_syn_ms", tau_syn_ms), _positive("dt_ms", dt_ms)
    cm, rm, ra = _positive("cm_uF_cm2", cm_uF_cm2), _positive("rm_ohm_cm2", rm_ohm_cm2), _positive("ra_ohm_cm", ra_ohm_cm)
    if _is_bool_like(n_steps):
        raise ValueError(f"n_steps must be an integer >= 1, not boolean; got {n_steps!r}")
    n_steps = int(n_steps)
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    w = np.asarray(syn_weights, np.float64)
    if w.shape != (cell.n_comp,) or np.any(w < 0) or not np.isclose(w.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("syn_weights must be non-negative, one per compartment, summing to 1")
    n = cell.n_comp
    c_nF = cm * cell.area_cm2 * 1e3                     # uF/cm2 * cm2 = uF -> nF
    gl_uS = cell.area_cm2 / rm * 1e6                    # S -> uS
    r_half = ra * (cell.length * 1e-4 / 2.0) / (np.pi * (cell.diam * 1e-4 / 2.0) ** 2)   # ohm
    lap = np.zeros((n, n))
    for k, p in enumerate(cell.parent):
        if p >= 0:
            g = 1e6 / (r_half[k] + r_half[p])           # uS
            lap[k, k] += g
            lap[p, p] += g
            lap[k, p] -= g
            lap[p, k] -= g
    m = np.zeros((n + 1, n + 1))
    m[:n, :n] = -(np.diag(gl_uS) + lap) / c_nF[:, None]
    m[:n, n] = w / c_nF
    m[n, n] = -1.0 / tau
    from scipy.linalg import expm

    phi = expm(m * dt)
    x = np.zeros(n + 1)
    x[n] = 1.0
    v = np.empty((n_steps, n))
    for t in range(n_steps):
        v[t] = x[:n]
        x = phi @ x
    return v, -(v @ lap.T)


def line_source_matrix(
    cell: CableCell,
    contact_depths_um: np.ndarray,
    *,
    radii_um: np.ndarray,
    sigma_S_m: float,
    min_distance_um: float,
) -> np.ndarray:
    """Potential (mV) at each contact per 1 nA of transmembrane current in each compartment,
    ``[n_contacts, n_comp]``, averaged with equal weight over cells at lateral distances ``radii_um``
    from the electrode axis (each floored at ``min_distance_um``). For cells uniform in a disk of radius
    R, pass equal-area radii ``R * sqrt((k + 0.5) / n)``."""
    sigma = _positive("sigma_S_m", sigma_S_m)
    dmin = _positive("min_distance_um", min_distance_um)
    zc = np.asarray(contact_depths_um, np.float64).reshape(-1, 1, 1)
    if zc.size == 0 or not np.all(np.isfinite(zc)):
        raise ValueError("contact_depths_um must be a non-empty finite array")
    r = np.asarray(radii_um, np.float64)
    if r.size == 0 or not (np.all(np.isfinite(r)) and np.all(r >= 0)):
        raise ValueError("radii_um must be a non-empty finite array of non-negative distances")
    rho = np.maximum(r.reshape(1, -1, 1), dmin)
    lo, hi = np.minimum(cell.z0, cell.z1), np.maximum(cell.z0, cell.z1)
    dz_mid = 0.5 * (lo + hi) - zc
    r_mid = np.sqrt(rho * rho + dz_mid * dz_mid)
    small = cell.length < 0.5 * r_mid
    gl_x, gl_w = np.polynomial.legendre.leggauss(6)
    z_gl = 0.5 * (lo + hi)[..., None] + 0.5 * cell.length[..., None] * gl_x
    small_f = np.sum(gl_w / np.sqrt(rho[..., None] ** 2 + (z_gl - zc[..., None]) ** 2), axis=-1) * 0.5
    arcsinh_f = (np.arcsinh((hi - zc) / rho) - np.arcsinh((lo - zc) / rho)) / cell.length
    f = np.where(small, small_f, arcsinh_f)
    return f.mean(1) / (4.0 * np.pi * sigma)


def synapse_kernel(
    cell: CableCell,
    syn_weights: np.ndarray,
    contact_depths_um: np.ndarray,
    *,
    tau_syn_ms: float,
    dt_ms: float,
    n_steps: int,
    cm_uF_cm2: float,
    rm_ohm_cm2: float,
    ra_ohm_cm: float,
    radii_um: np.ndarray,
    sigma_S_m: float,
    min_distance_um: float,
) -> np.ndarray:
    """LFP kernel ``[n_contacts, n_steps]`` (mV) of one synapse of 1 nA peak current: the line-source
    potential of the cell's transmembrane currents after one presynaptic spike.

    Hybrid scheme of Hagen et al. 2016, doi:10.1093/cercor/bhw237.
    """
    _, i_m = passive_membrane_currents(cell, syn_weights, tau_syn_ms=tau_syn_ms, dt_ms=dt_ms, n_steps=n_steps,
                                       cm_uF_cm2=cm_uF_cm2, rm_ohm_cm2=rm_ohm_cm2, ra_ohm_cm=ra_ohm_cm)
    mat = line_source_matrix(cell, contact_depths_um, radii_um=radii_um, sigma_S_m=sigma_S_m,
                             min_distance_um=min_distance_um)
    return mat @ i_m.T


@jax.jit
def kernel_lfp(spike_counts: jax.Array, kernels: jax.Array) -> jax.Array:
    """LFP ``[T, n_contacts]`` from presynaptic spike counts ``[T, n_classes]`` (spikes per step of each
    connection class, already multiplied by its synapse count and signed peak current) and kernels
    ``[n_classes, n_contacts, K]``: the causal convolution summed over classes, truncated to T,
    computed by FFT over T + K - 1 points.

    Hybrid scheme of Hagen et al. 2016, doi:10.1093/cercor/bhw237.
    """
    from scipy.fft import next_fast_len

    if spike_counts.ndim != 2:
        raise ValueError(f"spike_counts must be 2D [T, n_classes], got shape {spike_counts.shape}")
    if kernels.ndim != 3:
        raise ValueError(f"kernels must be 3D [n_classes, n_contacts, K], got shape {kernels.shape}")
    t, k = spike_counts.shape[0], kernels.shape[-1]
    if t < 1 or k < 1:
        raise ValueError(f"spike_counts time length T and kernel length K must be >= 1, got T={t}, K={k}")
    n = int(next_fast_len(t + k - 1))
    s = jnp.fft.rfft(spike_counts, n=n, axis=0)                 # [F, C]
    h = jnp.fft.rfft(kernels, n=n, axis=-1)                     # [C, P, F]
    return jnp.fft.irfft(
        jnp.einsum("fc,cpf->fp", s, h, precision=jax.lax.Precision.HIGHEST), n=n, axis=0
    )[:t]


def coherence_patches(positions_um: np.ndarray, coherence_radius_um: float) -> np.ndarray:
    """Patch index ``[n_sources]`` of each source at lateral position ``positions_um`` ``[n_sources, 2]``:
    square patches of side ``2 * coherence_radius_um`` on a grid anchored at the smallest coordinates,
    the last row and column closed, so a radius of at least half the sheet's span gives one patch."""
    r = _positive("coherence_radius_um", coherence_radius_um)
    xy = np.asarray(positions_um, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"positions_um must be [n_sources, 2], got shape {xy.shape}")
    if xy.shape[0] == 0:
        raise ValueError("positions_um must be non-empty")
    if not np.all(np.isfinite(xy)):
        raise ValueError("positions_um must be finite")
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        raw_n_bins = np.maximum(1.0, np.ceil((hi - lo) / (2.0 * r)))
        raw_ij = np.floor((xy - lo) / (2.0 * r))
    max_i64 = float(2**63)
    if (
        not np.all(np.isfinite(raw_n_bins))
        or not np.all(raw_n_bins < max_i64)
        or not np.all(np.isfinite(raw_ij))
        or not np.all(raw_ij >= 0.0)
        or not np.all(raw_ij < max_i64)
    ):
        raise ValueError("positions_um / coherence_radius_um grid indices exceed int64 range")
    n_bins = raw_n_bins.astype(np.int64)
    ij = np.minimum(raw_ij.astype(np.int64), n_bins - 1)
    _, idx = np.unique(ij, axis=0, return_inverse=True)
    return idx.reshape(-1)


def coherence_limited_lfp_power(spike_counts: jax.Array, kernels: jax.Array, positions_um: np.ndarray,
                                coherence_radius_um: float) -> jax.Array:
    """LFP power spectrum ``[T // 2 + 1, n_contacts]`` when sources sum in phase within a coherence
    radius R_c and with independent random phase between patches: ``sum_q |rfft(phi_q)|^2``, where
    ``phi_q`` is ``kernel_lfp`` of the sources in patch q (``coherence_patches``). Spike counts
    ``[T, n_sources]`` and kernels ``[n_sources, n_contacts, K]`` as in ``kernel_lfp``, one source per
    column at lateral position ``positions_um`` ``[n_sources, 2]``. The patch sum is the expected power
    under uniform random phases between patches. R_c at the sheet's half span gives
    ``|rfft(kernel_lfp)|^2`` (coherent); R_c below half the source spacing gives the sum of per-source
    powers (incoherent)."""
    if spike_counts.ndim != 2:
        raise ValueError(f"spike_counts must be 2D [T, n_sources], got shape {spike_counts.shape}")
    if kernels.ndim != 3:
        raise ValueError(f"kernels must be 3D [n_sources, n_contacts, K], got shape {kernels.shape}")
    t, k = spike_counts.shape[0], kernels.shape[-1]
    if t < 1 or k < 1:
        raise ValueError(f"spike_counts time length T and kernel length K must be >= 1, got T={t}, K={k}")
    patch = coherence_patches(positions_um, coherence_radius_um)
    if patch.shape[0] != spike_counts.shape[1] or patch.shape[0] != kernels.shape[0]:
        raise ValueError("positions_um, spike_counts columns and kernels must count the same sources")
    from scipy.fft import next_fast_len

    n = int(next_fast_len(t + k - 1))
    s = jnp.fft.rfft(spike_counts, n=n, axis=0)                 # [F, C]
    h = jnp.fft.rfft(kernels, n=n, axis=-1)                     # [C, P, F]
    patch_j = jnp.asarray(patch, jnp.int32)
    n_patches = int(patch.max()) + 1
    sh = s[:, :, None] * jnp.transpose(h, (2, 0, 1))            # [F, C, P]
    phi_f = jax.vmap(lambda sh_f: jax.ops.segment_sum(sh_f, patch_j, num_segments=n_patches))(sh)
    phi = jnp.fft.irfft(phi_f, n=n, axis=0)[:t]                 # [T, Q, P]
    spec = jnp.fft.rfft(phi, axis=0)
    return jnp.sum(spec.real**2 + spec.imag**2, axis=1)


@dataclass(frozen=True)
class ElectrodeProbe:
    """3D extracellular recording probe geometry and linear RC impedance specification.

    Contact coordinates are ``[n_contacts, 3]`` in um (``(x, y, z)``, ``z`` increasing downward
    below the pia). Impedance parameters follow the series-contact / shunt-capacitance /
    amplifier-input divider:

        H(omega) = G_DC / (1 + j * omega * tau_eff),
        G_DC = R_in / (R_e + R_in),  tau_eff = (R_e * R_in / (R_e + R_in)) * C_in.

    Units: positions in um, resistances in MOhm, capacitance in pF (``1 MOhm * 1 pF = 1 us = 1e-3 ms``).
    """

    name: str
    positions_um: np.ndarray
    angle_deg: float = 0.0
    azimuth_deg: float = 0.0
    tip_um: tuple[float, float, float] = (0.0, 0.0, 0.0)
    contact_impedance_mohm: float = 0.0
    shunt_capacitance_pf: float = 0.0
    input_impedance_mohm: float = 1000.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ElectrodeProbe.name must be non-empty")
        if _has_disallowed_leaf(self.positions_um):
            raise ValueError("positions_um must be finite real numeric")
        try:
            pos = np.asarray(self.positions_um, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("positions_um must be finite real numeric") from exc
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
            raise ValueError(f"positions_um must be non-empty [n_contacts, 3], got {pos.shape}")
        if not np.all(np.isfinite(pos)):
            raise ValueError("positions_um must be finite")
        angle = _finite_real("angle_deg", self.angle_deg)
        azimuth = _finite_real("azimuth_deg", self.azimuth_deg)
        if (
            not isinstance(self.tip_um, (tuple, list, np.ndarray, jax.Array))
            or (isinstance(self.tip_um, (np.ndarray, jax.Array)) and self.tip_um.ndim != 1)
            or len(self.tip_um) != 3
        ):
            raise ValueError(f"tip_um must be a 3-tuple of finite real scalars, got {self.tip_um!r}")
        tip = tuple(_finite_real("tip_um", x) for x in self.tip_um)
        r_e = _finite_real("contact_impedance_mohm", self.contact_impedance_mohm)
        if r_e < 0.0:
            raise ValueError(f"contact_impedance_mohm must be finite and >= 0, got {self.contact_impedance_mohm}")
        c_in = _finite_real("shunt_capacitance_pf", self.shunt_capacitance_pf)
        if c_in < 0.0:
            raise ValueError(f"shunt_capacitance_pf must be finite and >= 0, got {self.shunt_capacitance_pf}")
        r_in = _finite_real("input_impedance_mohm", self.input_impedance_mohm)
        if r_in <= 0.0:
            raise ValueError(f"input_impedance_mohm must be finite and > 0, got {self.input_impedance_mohm}")
        object.__setattr__(self, "positions_um", pos.copy())
        object.__setattr__(self, "angle_deg", angle)
        object.__setattr__(self, "azimuth_deg", azimuth)
        object.__setattr__(self, "tip_um", tip)
        object.__setattr__(self, "contact_impedance_mohm", r_e)
        object.__setattr__(self, "shunt_capacitance_pf", c_in)
        object.__setattr__(self, "input_impedance_mohm", r_in)


def _shank_frame(angle_deg: float, azimuth_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit shank axis ``u`` (pointing downward at 0 deg) and horizontal lateral vector ``e_lat``."""
    theta = np.deg2rad(float(angle_deg))
    phi = np.deg2rad(float(azimuth_deg))
    u = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], dtype=np.float64)
    e_lat = np.array([-np.sin(phi), np.cos(phi), 0.0], dtype=np.float64)
    return u, e_lat


def make_dbc_probe(
    n_contacts: int = 32,
    pitch_um: float = 50.0,
    *,
    tip_z_um: float = 1600.0,
    x_um: float = 0.0,
    y_um: float = 0.0,
    angle_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    contact_impedance_mohm: float = 0.5,
    shunt_capacitance_pf: float = 15.0,
    input_impedance_mohm: float = 1000.0,
    name: str = "dbc_linear",
) -> ElectrodeProbe:
    """Linear laminar probe (DBC-style) extending upward from ``(x_um, y_um, tip_z_um)``."""
    if _is_bool_like(n_contacts) or n_contacts < 1:
        raise ValueError(f"n_contacts must be >= 1 (not boolean), got {n_contacts!r}")
    pitch = _positive("pitch_um", pitch_um)
    x0 = _finite_real("x_um", x_um)
    y0 = _finite_real("y_um", y_um)
    z0 = _finite_real("tip_z_um", tip_z_um)
    angle = _finite_real("angle_deg", angle_deg)
    azimuth = _finite_real("azimuth_deg", azimuth_deg)
    r_e = _finite_real("contact_impedance_mohm", contact_impedance_mohm)
    c_in = _finite_real("shunt_capacitance_pf", shunt_capacitance_pf)
    r_in = _finite_real("input_impedance_mohm", input_impedance_mohm)
    tip = np.array([x0, y0, z0], dtype=np.float64)
    u, _ = _shank_frame(angle, azimuth)
    s = np.arange(int(n_contacts), dtype=np.float64) * pitch
    positions = tip[None, :] - s[:, None] * u[None, :]
    return ElectrodeProbe(
        name=name,
        positions_um=positions,
        angle_deg=angle,
        azimuth_deg=azimuth,
        tip_um=(x0, y0, z0),
        contact_impedance_mohm=r_e,
        shunt_capacitance_pf=c_in,
        input_impedance_mohm=r_in,
    )


def make_neuropixels_probe(
    n_contacts: int = 32,
    row_pitch_um: float = 20.0,
    col_pitch_um: float = 32.0,
    stagger_um: float = 16.0,
    *,
    tip_z_um: float = 1600.0,
    x_um: float = 0.0,
    y_um: float = 0.0,
    angle_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    contact_impedance_mohm: float = 0.15,
    shunt_capacitance_pf: float = 12.0,
    input_impedance_mohm: float = 1000.0,
    name: str = "neuropixels_staggered",
) -> ElectrodeProbe:
    """Staggered 2-column high-density probe (Neuropixels-style) extending upward from tip."""
    if _is_bool_like(n_contacts) or n_contacts < 1:
        raise ValueError(f"n_contacts must be >= 1 (not boolean), got {n_contacts!r}")
    rp = _positive("row_pitch_um", row_pitch_um)
    cp = _positive("col_pitch_um", col_pitch_um)
    stag = _finite_real("stagger_um", stagger_um)
    if stag < 0.0:
        raise ValueError(f"stagger_um must be finite and >= 0, got {stagger_um}")
    x0 = _finite_real("x_um", x_um)
    y0 = _finite_real("y_um", y_um)
    z0 = _finite_real("tip_z_um", tip_z_um)
    angle = _finite_real("angle_deg", angle_deg)
    azimuth = _finite_real("azimuth_deg", azimuth_deg)
    r_e = _finite_real("contact_impedance_mohm", contact_impedance_mohm)
    c_in = _finite_real("shunt_capacitance_pf", shunt_capacitance_pf)
    r_in = _finite_real("input_impedance_mohm", input_impedance_mohm)
    tip = np.array([x0, y0, z0], dtype=np.float64)
    u, e_lat = _shank_frame(angle, azimuth)
    idx = np.arange(int(n_contacts), dtype=np.int64)
    row = idx // 2
    col = idx % 2
    s = row.astype(np.float64) * rp
    # Checkerboard lateral offset matching Neuropixels 1.0 staggered two-column layout.
    sign = np.where(col == 0, -0.5, 0.5)
    shift = np.where((row % 2) == 1, 0.5 * stag, -0.5 * stag)
    lat = sign * cp + shift
    positions = tip[None, :] - s[:, None] * u[None, :] + lat[:, None] * e_lat[None, :]
    return ElectrodeProbe(
        name=name,
        positions_um=positions,
        angle_deg=angle,
        azimuth_deg=azimuth,
        tip_um=(x0, y0, z0),
        contact_impedance_mohm=r_e,
        shunt_capacitance_pf=c_in,
        input_impedance_mohm=r_in,
    )


def line_source_matrix_3d(
    cell: CableCell,
    probe: ElectrodeProbe,
    *,
    cell_xy_um: np.ndarray,
    sigma_S_m: float,
    min_distance_um: float,
) -> np.ndarray:
    """3D line-source potential matrix ``[n_contacts, n_comp]`` (mV / nA) for an ``ElectrodeProbe``.

    Vertical cells lie at lateral coordinates ``cell_xy_um`` ``[n_cells, 2]`` (um). Reduces to
    :func:`line_source_matrix` to machine precision when the probe is vertical at ``(0, 0)``.
    """
    sigma = _positive("sigma_S_m", sigma_S_m)
    dmin = _positive("min_distance_um", min_distance_um)
    cxy = np.asarray(cell_xy_um, dtype=np.float64)
    if cxy.ndim != 2 or cxy.shape[1] != 2 or cxy.shape[0] == 0 or not np.all(np.isfinite(cxy)):
        raise ValueError(f"cell_xy_um must be non-empty finite [n_cells, 2], got {cxy.shape}")
    pos = probe.positions_um
    dx = pos[:, 0:1] - cxy[None, :, 0]
    dy = pos[:, 1:2] - cxy[None, :, 1]
    rho = np.maximum(np.sqrt(dx * dx + dy * dy), dmin)[..., None]       # [P, M, 1]
    zc = pos[:, 2].reshape(-1, 1, 1)                                    # [P, 1, 1]
    lo, hi = np.minimum(cell.z0, cell.z1), np.maximum(cell.z0, cell.z1)
    dz_mid = 0.5 * (lo + hi) - zc
    r_mid = np.sqrt(rho * rho + dz_mid * dz_mid)
    small = cell.length < 0.5 * r_mid
    gl_x, gl_w = np.polynomial.legendre.leggauss(6)
    z_gl = 0.5 * (lo + hi)[..., None] + 0.5 * cell.length[..., None] * gl_x
    small_f = np.sum(gl_w / np.sqrt(rho[..., None] ** 2 + (z_gl - zc[..., None]) ** 2), axis=-1) * 0.5
    arcsinh_f = (np.arcsinh((hi - zc) / rho) - np.arcsinh((lo - zc) / rho)) / cell.length
    f = np.where(small, small_f, arcsinh_f)
    return f.mean(1) / (4.0 * np.pi * sigma)


def probe_synapse_kernel(
    cell: CableCell,
    syn_weights: np.ndarray,
    probe: ElectrodeProbe,
    *,
    tau_syn_ms: float,
    dt_ms: float,
    n_steps: int,
    cm_uF_cm2: float,
    rm_ohm_cm2: float,
    ra_ohm_cm: float,
    cell_xy_um: np.ndarray,
    sigma_S_m: float,
    min_distance_um: float,
) -> np.ndarray:
    """3D probe LFP kernel ``[n_contacts, n_steps]`` (mV) of one 1 nA peak synapse."""
    _, i_m = passive_membrane_currents(
        cell, syn_weights, tau_syn_ms=tau_syn_ms, dt_ms=dt_ms, n_steps=n_steps,
        cm_uF_cm2=cm_uF_cm2, rm_ohm_cm2=rm_ohm_cm2, ra_ohm_cm=ra_ohm_cm,
    )
    mat = line_source_matrix_3d(
        cell, probe, cell_xy_um=cell_xy_um, sigma_S_m=sigma_S_m, min_distance_um=min_distance_um,
    )
    return mat @ i_m.T


def apply_probe_impedance(
    signal: jax.Array,
    dt_ms: float,
    *,
    contact_impedance_mohm: float | jax.Array,
    shunt_capacitance_pf: float | jax.Array,
    input_impedance_mohm: float | jax.Array = 1000.0,
    axis: int = -1,
) -> jax.Array:
    """Causal, differentiable RC electrode-amplifier voltage-divider filter.

    Models ``H(omega) = G_DC / (1 + j * omega * tau_eff)`` with
    ``G_DC = R_in / (R_e + R_in)`` and ``tau_eff_ms = (R_e * R_in / (R_e + R_in)) * C_in * 1e-3``.
    Implemented as an exact exponential-ZOH ``jax.lax.scan`` (unconditionally stable, causal,
    linear, zero wrap-around). Reduces identically to ``G_DC * signal`` when ``tau_eff == 0``.
    """
    x_raw = _asarray_fixed(signal)
    if x_raw.ndim < 1:
        raise ValueError("signal must have at least 1 dimension")
    if jnp.issubdtype(x_raw.dtype, jnp.complexfloating):
        raise ValueError(f"signal must be real-valued, got complex dtype {x_raw.dtype}")
    dt_raw = _asarray_fixed(dt_ms)
    re_raw = _asarray_fixed(contact_impedance_mohm)
    cin_raw = _asarray_fixed(shunt_capacitance_pf)
    rin_raw = _asarray_fixed(input_impedance_mohm)
    for name, raw in (
        ("dt_ms", dt_raw),
        ("contact_impedance_mohm", re_raw),
        ("shunt_capacitance_pf", cin_raw),
        ("input_impedance_mohm", rin_raw),
    ):
        if jnp.issubdtype(raw.dtype, jnp.bool_):
            raise ValueError(f"{name} must be real numeric, not boolean (got {raw.dtype})")
        if jnp.issubdtype(raw.dtype, jnp.complexfloating):
            raise ValueError(f"{name} must be real-valued, got complex dtype {raw.dtype}")
    dtype = jnp.promote_types(
        jnp.result_type(x_raw, dt_raw, re_raw, cin_raw, rin_raw), jnp.float32
    )
    x = _asarray_fixed(x_raw, dtype)
    dt = _asarray_fixed(dt_raw, dtype)
    r_e = _asarray_fixed(re_raw, dtype)
    c_in = _asarray_fixed(cin_raw, dtype)
    r_in = _asarray_fixed(rin_raw, dtype)

    x_moved = jnp.moveaxis(x, axis, 0)
    if x_moved.shape[0] < 1:
        raise ValueError(f"signal time axis (axis={axis}) must be non-empty")

    if not _is_traced(dt):
        dt_np = np.asarray(jax.device_get(dt), dtype=np.float64)
        if not np.all(np.isfinite(dt_np)) or not np.all(dt_np > 0.0):
            raise ValueError("dt_ms must be finite and strictly positive (> 0)")
    if not _is_traced(r_e):
        re_np = np.asarray(jax.device_get(r_e), dtype=np.float64)
        if not np.all(np.isfinite(re_np)) or not np.all(re_np >= 0.0):
            raise ValueError("contact_impedance_mohm must be finite and >= 0")
    if not _is_traced(c_in):
        cin_np = np.asarray(jax.device_get(c_in), dtype=np.float64)
        if not np.all(np.isfinite(cin_np)) or not np.all(cin_np >= 0.0):
            raise ValueError("shunt_capacitance_pf must be finite and >= 0")
    if not _is_traced(r_in):
        rin_np = np.asarray(jax.device_get(r_in), dtype=np.float64)
        if not np.all(np.isfinite(rin_np)) or not np.all(rin_np > 0.0):
            raise ValueError("input_impedance_mohm must be finite and strictly positive (> 0)")

    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    valid = (
        jnp.isfinite(dt) & (dt > zero)
        & jnp.isfinite(r_e) & (r_e >= zero)
        & jnp.isfinite(c_in) & (c_in >= zero)
        & jnp.isfinite(r_in) & (r_in > zero)
    )
    safe_dt = jnp.where(jnp.isfinite(dt) & (dt > zero), dt, one)
    safe_r_e = jnp.where(jnp.isfinite(r_e) & (r_e >= zero), r_e, zero)
    safe_c_in = jnp.where(jnp.isfinite(c_in) & (c_in >= zero), c_in, zero)
    safe_r_in = jnp.where(jnp.isfinite(r_in) & (r_in > zero), r_in, one)

    r_max = jnp.maximum(safe_r_e, safe_r_in)
    r_e_scaled = safe_r_e / r_max
    r_in_scaled = safe_r_in / r_max
    g_dc = r_in_scaled / (r_e_scaled + r_in_scaled)
    tau_ms = (safe_r_e * g_dc) * safe_c_in * jnp.asarray(1e-3, dtype=dtype)
    has_cap = tau_ms > jnp.asarray(1e-12, dtype=dtype)
    safe_tau = jnp.where(has_cap, tau_ms, one)
    neg_ratio = -safe_dt / safe_tau
    a = jnp.exp(neg_ratio)
    one_minus_a = -jnp.expm1(neg_ratio)

    y0 = g_dc * x_moved[0]

    def _step(y_prev: jax.Array, x_t: jax.Array) -> tuple[jax.Array, jax.Array]:
        y_rc = a * y_prev + g_dc * one_minus_a * x_t
        y_next = jnp.where(has_cap, y_rc, g_dc * x_t)
        return y_next, y_next

    _, y_rest = jax.lax.scan(_step, y0, x_moved[1:])
    y_all = jnp.concatenate([y0[None, ...], y_rest], axis=0)
    y_all = jnp.where(valid, y_all, jnp.asarray(jnp.nan, dtype=dtype))
    return jnp.moveaxis(y_all, 0, axis)
