"""Column tiling and spherical-head MEG and EEG forward models.

One simulated column becomes a cortex: :func:`column_dipole` reduces the column's
sources to a current dipole along its axis, :func:`folded_sphere_surface` places
column copies on a folded surface with outward normals, and
:func:`tile_column_dipoles` copies simulated realizations onto those columns, and
:func:`signals_dipole` takes the dipole straight from a simulation's ``Signals``.
:func:`line_source_lfp` gives the laminar LFP of the same currents with
two-compartment (soma plus line-source dendrite) neurons.
:func:`meg_sphere_leadfield` (Sarvas 1987) and :func:`eeg_sphere_leadfield`
(homogeneous sphere, Frank 1952) map oriented dipoles to sensors.

The geometry and leadfield functions check their inputs eagerly, so call them outside
`jax.jit` (their outputs are plain arrays that jitted code can use).

Units: positions in metres, dipoles in A·m, MEG leadfields in T/(A·m), EEG
leadfields in V/(A·m). :func:`column_dipole` returns the source's relative
units; an absolute dipole needs an explicit, declared scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..validation import _holds_tracer, _is_bool_like

MU0 = 4e-7 * np.pi


def _check_axis(axis: int) -> None:
    if _is_bool_like(axis) or axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis}")


def _finite_real_scalar(value: Any, name: str) -> float:
    """Convert value to a finite float, rejecting booleans."""
    if _is_bool_like(value):
        raise ValueError(f"{name} must be a finite real number, not bool; got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number; got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return out


def column_dipole(source: jax.Array, positions: jax.Array, axis: int = 2) -> jax.Array:
    """Current dipole of one column along its axis: ``p(t) = Σ_i Q_i(t) (z_i − z̄)``.

    ``source`` is ``[T, N]`` (per-neuron sources), ``positions`` ``[N, 3]``; ``z``
    is ``positions[:, axis]``. The first moment about the mean depth cancels the
    column's common-mode current. Output ``[T]`` in the source's relative units.
    """
    q = jnp.asarray(source)
    pos = jnp.asarray(positions)
    if q.ndim != 2 or pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] != q.shape[1]:
        raise ValueError(f"source [T, N] and positions [N, 3] required, got {q.shape} and {pos.shape}")
    _check_axis(axis)
    z = pos[:, axis]
    return jnp.matmul(q, z - z.mean(), precision=jax.lax.Precision.HIGHEST)


def _number(value: jax.Array) -> Any:
    """A fixed scalar as a Python float, so that two arrays on different devices compare; a tracer unchanged."""
    return value if isinstance(value, jax.core.Tracer) else float(value)


def _host_bool(condition: Any, *given: Any) -> bool | None:
    """``bool(condition())``, or ``None`` when an input in ``given`` is traced and its value is unknown.

    ``condition`` takes no arguments and builds its arrays from the inputs the caller gave. Fixed inputs are
    judged under ``jax.ensure_compile_time_eval``, because inside ``jax.jit`` an array computed from them is
    itself traced. A traced input is judged when it carries a concrete value (``jax.grad``, ``jax.jvp``) and
    gives ``None`` when it does not (``jax.jit``, ``jax.vmap``).
    """
    if _holds_tracer(*given):
        try:
            return bool(condition())
        except jax.errors.ConcretizationTypeError:
            return None
    with jax.ensure_compile_time_eval():
        return bool(condition())


def _validate_dendrite_length(dendrite_length: Any, n: int, dtype: Any) -> jax.Array:
    """Validate scalar or ``[N]`` finite dendrite length vector."""
    length = jnp.asarray(dendrite_length, dtype=dtype)
    if length.ndim == 0:
        length = jnp.full((n,), length)
    if length.shape != (n,):
        raise ValueError(f"dendrite_length must be a finite scalar or [{n}], got shape {length.shape}")
    fin = _host_bool(lambda: jnp.all(jnp.isfinite(jnp.asarray(dendrite_length, dtype=dtype))), dendrite_length)
    if fin is False:
        raise ValueError(f"dendrite_length must be a finite scalar or [{n}], got shape {length.shape}")
    return length


def signals_dipole(
    signals: Any,
    model: Any,
    axis: int = 2,
    *,
    dendrite_length: Any | None = None,
) -> jax.Array:
    """Column dipole ``[T]`` of a simulation: :func:`column_dipole` of its sources at the model's positions.

    The bridge from a laminar run to MEG and EEG: the sources that make the
    run's LFP also give its dipole, which :class:`SphereForward` maps to sensors
    once scaled to A·m. ``signals`` must carry sources (``record_sources=True``).
    When ``dendrite_length`` is given (soma+dendrite line-source convention),
    returns ``-0.5 * (sources @ dendrite_length)``.
    """
    sources = getattr(signals, "sources", None)
    if sources is None:
        raise ValueError("signals carry no sources; simulate with record_sources=True")
    params = getattr(model, "params", None)
    if not isinstance(params, dict) or "positions" not in params:
        raise ValueError("model must carry params['positions'] (a constructed jaxfne Model)")
    _check_axis(axis)
    if dendrite_length is not None:
        q = jnp.asarray(sources)
        pos = jnp.asarray(params["positions"])
        if q.ndim != 2:
            raise ValueError(f"signals.sources must be [T, N], got {q.shape}")
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] != q.shape[1]:
            raise ValueError(f"source [T, N] and positions [N, 3] required, got {q.shape} and {pos.shape}")
        work_dtype = jnp.result_type(q, jnp.float32)
        q = jnp.asarray(q, dtype=work_dtype)
        length = _validate_dendrite_length(dendrite_length, q.shape[1], work_dtype)
        return -0.5 * jnp.matmul(q, length, precision=jax.lax.Precision.HIGHEST)
    return column_dipole(sources, params["positions"], axis=axis)


def line_source_lfp(
    source: jax.Array,
    positions: jax.Array,
    contact_depths: jax.Array,
    dendrite_length: jax.Array,
    *,
    min_distance: float,
    electrode_xy: tuple[float, float] | None = None,
    conductivity: float = 1.0,
    axis: int = 2,
) -> jax.Array:
    """Laminar LFP ``[T, C]`` of two-compartment neurons in an infinite homogeneous medium.

    Neuron ``i`` emits ``source[:, i]`` at its soma and takes the same current back
    evenly along a straight dendrite from the soma to ``z_i + dendrite_length[i]``
    on the column axis (signed: negative points to lower depth values). Each
    neuron is current-balanced, so the column has no monopole and its far field
    is the dipole ``−I L/2``. Contacts sit on a line parallel to the axis at
    ``electrode_xy`` (default: the mean lateral position), at ``contact_depths``::

        φ_c = Σ_i I_i [1/√(ρ_i² + (z_i − z_c)²) − (asinh((z_i + L_i − z_c)/ρ_i) − asinh((z_i − z_c)/ρ_i))/L_i] / (4π σ)

    with ``ρ_i`` the lateral distance to the electrode, floored at
    ``min_distance``. ``dendrite_length`` is a scalar or ``[N]``; a zero length
    is a closed field and contributes nothing. Units follow the inputs
    (relative unless the source and positions are calibrated).
    """
    q = jnp.asarray(source)
    pos = jnp.asarray(positions)
    if q.ndim != 2 or pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] != q.shape[1]:
        raise ValueError(f"source [T, N] and positions [N, 3] required, got {q.shape} and {pos.shape}")
    if _host_bool(lambda: jnp.all(jnp.isfinite(jnp.asarray(positions))), positions) is False:
        raise ValueError("positions must be finite")
    _check_axis(axis)
    cond_arr = jnp.asarray(conductivity)
    if _is_bool_like(conductivity) or cond_arr.ndim != 0 or _host_bool(
        lambda: jnp.isfinite(jnp.asarray(conductivity)) & (jnp.asarray(conductivity) > 0),
        conductivity,
    ) is False:
        raise ValueError(f"conductivity must be finite and > 0, got {conductivity}")
    md_arr = jnp.asarray(min_distance)
    if _is_bool_like(min_distance) or md_arr.ndim != 0 or _host_bool(
        lambda: jnp.isfinite(jnp.asarray(min_distance)) & (jnp.asarray(min_distance) > 0),
        min_distance,
    ) is False:
        raise ValueError(f"min_distance must be finite and > 0, got {min_distance}")
    n = pos.shape[0]
    work_dtype = jnp.result_type(pos, jnp.float32)
    pos = jnp.asarray(pos, dtype=work_dtype)
    length = _validate_dendrite_length(dendrite_length, n, work_dtype)
    lateral = [k for k in range(3) if k != axis]
    xy = pos[:, lateral]
    if electrode_xy is None:
        exy = xy.mean(axis=0)
    else:
        exy = jnp.asarray(electrode_xy, dtype=work_dtype)
        if exy.shape != (2,):
            raise ValueError(f"electrode_xy must have shape (2,), got {exy.shape}")
        if _host_bool(lambda: jnp.all(jnp.isfinite(jnp.asarray(electrode_xy, dtype=work_dtype))), electrode_xy) is False:
            raise ValueError("electrode_xy must be finite")
    dxy = xy - exy
    r2 = jnp.sum(dxy * dxy, axis=1)
    safe_r2 = jnp.where(r2 > 0.0, r2, 1.0)
    r_xy = jnp.where(r2 > 0.0, jnp.sqrt(safe_r2), 0.0)
    rho = jnp.maximum(r_xy, min_distance)[None, :]
    z = pos[:, axis][None, :]
    zc_raw = jnp.asarray(contact_depths, dtype=work_dtype)
    if zc_raw.ndim > 1 or zc_raw.size == 0:
        raise ValueError(f"contact_depths must be a non-empty 1D sequence, got shape {zc_raw.shape}")
    if _host_bool(lambda: jnp.all(jnp.isfinite(jnp.asarray(contact_depths, dtype=work_dtype))), contact_depths) is False:
        raise ValueError("contact_depths must be finite")
    zc = zc_raw.reshape(-1, 1)
    dz = z - zc
    r0 = jnp.sqrt(rho**2 + dz**2)
    soma = 1.0 / r0
    len_2d = length[None, :]
    small_ratio = jnp.abs(len_2d) < 0.5 * r0
    _gl_u = jnp.asarray([
        -0.93246951420315202781, -0.66120938646626451366, -0.23861918608319690863,
         0.23861918608319690863,  0.66120938646626451366,  0.93246951420315202781,
    ], dtype=work_dtype)
    _gl_w = jnp.asarray([
        0.17132449237917034504, 0.36076157304813860757, 0.46791393457269104739,
        0.46791393457269104739, 0.36076157304813860757, 0.17132449237917034504,
    ], dtype=work_dtype) * 0.5
    t_gl = (0.5 * (_gl_u + 1.0))[:, None, None]
    w_gl = _gl_w[:, None, None]
    s_gl = t_gl * len_2d[None, :, :]
    r_gl = jnp.sqrt(rho[None, :, :] ** 2 + (dz[None, :, :] + s_gl) ** 2)
    integrand = (2.0 * dz[None, :, :] * t_gl + len_2d[None, :, :] * (t_gl**2)) / (
        r0[None, :, :] * r_gl * (r0[None, :, :] + r_gl)
    )
    small_kernel = len_2d * jnp.sum(w_gl * integrand, axis=0)
    safe_len = jnp.where(small_ratio, 1.0, len_2d)
    line = (jnp.arcsinh((dz + safe_len) / rho) - jnp.arcsinh(dz / rho)) / safe_len
    kernel = jnp.where(small_ratio, small_kernel, soma - line) / (4 * jnp.pi * conductivity)
    return jnp.matmul(q, kernel.T, precision=jax.lax.Precision.HIGHEST)


def _unit(v: jax.Array) -> jax.Array:
    return v / jnp.linalg.norm(v, axis=-1, keepdims=True)


def folded_sphere_surface(
    n_columns: int,
    *,
    radius_m: float = 0.068,
    fold_amplitude_m: float = 0.009,
    fold_frequencies: tuple[int, int] = (12, 16),
    max_polar_deg: float = 110.0,
) -> tuple[jax.Array, jax.Array]:
    """Column positions and outward normals on a folded sphere ``[M, 3]`` each.

    Radius ``r(θ, φ) = radius_m + fold_amplitude_m · cos(kφ φ + 2.5 sin 3θ) · sin(kθ θ)``
    with ``(kφ, kθ) = fold_frequencies``; columns sit on a Fibonacci lattice from
    the pole down to ``max_polar_deg``. A normal points from deep to superficial
    layers, so folding sets each column's orientation (radial on crowns,
    tangential on sulcal walls). A synthetic cortex, not an individual anatomy.
    """
    if _is_bool_like(n_columns) or n_columns < 1:
        raise ValueError(f"n_columns must be >= 1, got {n_columns}")
    radius = _finite_real_scalar(radius_m, "radius_m")
    fold_amp = _finite_real_scalar(fold_amplitude_m, "fold_amplitude_m")
    if radius <= 0 or fold_amp < 0 or fold_amp >= radius:
        raise ValueError("need radius_m > 0 and 0 <= fold_amplitude_m < radius_m")
    polar_deg = _finite_real_scalar(max_polar_deg, "max_polar_deg")
    if not 0.0 < polar_deg <= 180.0:
        raise ValueError(f"max_polar_deg must be in (0, 180], got {max_polar_deg}")
    k_phi, k_theta = (int(k) for k in fold_frequencies)

    def surf(th, ph):
        r = radius + fold_amp * jnp.cos(k_phi * ph + 2.5 * jnp.sin(3 * th)) * jnp.sin(k_theta * th)
        return jnp.stack([r * jnp.sin(th) * jnp.cos(ph), r * jnp.sin(th) * jnp.sin(ph), r * jnp.cos(th)], -1)

    i = jnp.arange(n_columns) + 0.5
    cos_max = float(np.cos(np.radians(polar_deg)))
    th = jnp.arccos(1.0 - i / n_columns * (1.0 - cos_max))
    ph = jnp.pi * (1.0 + 5.0**0.5) * i
    pos = surf(th, ph)
    d_th = jax.vmap(jax.jacfwd(surf, argnums=0))(th, ph)
    d_ph = jax.vmap(jax.jacfwd(surf, argnums=1))(th, ph)
    nrm = _unit(jnp.cross(d_th, d_ph))
    nrm = nrm * jnp.sign(jnp.sum(nrm * pos, axis=1))[:, None]
    if not bool(jnp.all(jnp.isfinite(nrm))) or not bool(jnp.all(jnp.abs(jnp.linalg.norm(nrm, axis=1) - 1) < 1e-3)):
        raise ValueError("degenerate surface normal; change n_columns or the fold parameters")
    return pos, nrm


def tile_column_dipoles(
    realizations: jax.Array,
    n_columns: int,
    key: jax.Array,
    *,
    in_phase: jax.Array | None = None,
    in_phase_realization: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Copy simulated column dipoles onto ``n_columns`` columns.

    ``realizations`` is ``[K, T]`` (one dipole time course per simulated seed).
    Each column draws a realization and a circular time shift from ``key``;
    columns where the boolean ``in_phase`` ``[M]`` is set share realization
    ``in_phase_realization`` with zero shift (a coherent patch). Returns
    ``(dipoles [T, M], assignment [M], shift [M])``.
    """
    r = jnp.asarray(realizations)
    if r.ndim != 2:
        raise ValueError(f"realizations must be [K, T], got {r.shape}")
    k_real, t_len = r.shape
    if _is_bool_like(n_columns) or n_columns < 1:
        raise ValueError(f"n_columns must be >= 1, got {n_columns}")
    if t_len < 1:
        raise ValueError(f"realizations must have T >= 1, got shape {r.shape}")
    if _is_bool_like(in_phase_realization) or not 0 <= in_phase_realization < k_real:
        raise ValueError(f"in_phase_realization must index one of {k_real} realizations")
    if in_phase is None and in_phase_realization != 0:
        raise ValueError("in_phase_realization needs an in_phase mask")
    k_a, k_s = jax.random.split(key)
    assign = jax.random.randint(k_a, (n_columns,), 0, k_real)
    shift = jax.random.randint(k_s, (n_columns,), 0, t_len)
    if in_phase is not None:
        mask = jnp.asarray(in_phase, dtype=bool)
        if mask.shape != (n_columns,):
            raise ValueError(f"in_phase must be [{n_columns}], got {mask.shape}")
        assign = jnp.where(mask, in_phase_realization, assign)
        shift = jnp.where(mask, 0, shift)
    t_idx = (jnp.arange(t_len)[:, None] - shift[None, :]) % t_len
    return r[assign[None, :], t_idx], assign, shift


def sphere_sensor_cap(n: int, radius_m: float, max_polar_deg: float = 98.6) -> tuple[jax.Array, jax.Array]:
    """``n`` sensors on a spherical cap (Fibonacci lattice) and their radial normals."""
    if _is_bool_like(n) or n < 1:
        raise ValueError("need n >= 1 and finite radius_m > 0")
    radius = _finite_real_scalar(radius_m, "radius_m")
    if radius <= 0:
        raise ValueError("need n >= 1 and finite radius_m > 0")
    polar_deg = _finite_real_scalar(max_polar_deg, "max_polar_deg")
    if not 0.0 < polar_deg <= 180.0:
        raise ValueError(f"max_polar_deg must be in (0, 180], got {max_polar_deg}")
    j = jnp.arange(n) + 0.5
    cos_max = float(np.cos(np.radians(polar_deg)))
    th = jnp.arccos(1.0 - j / n * (1.0 - cos_max))
    ph = jnp.pi * (1.0 + 5.0**0.5) * j
    nrm = jnp.stack([jnp.sin(th) * jnp.cos(ph), jnp.sin(th) * jnp.sin(ph), jnp.cos(th)], -1)
    return radius * nrm, nrm


def _check_dipoles(dipole_pos: jax.Array, dipole_ori: jax.Array) -> tuple[jax.Array, jax.Array]:
    pos, ori = jnp.asarray(dipole_pos), jnp.asarray(dipole_ori)
    if pos.ndim != 2 or pos.shape[1] != 3 or ori.shape != pos.shape:
        raise ValueError(f"dipole_pos and dipole_ori must both be [M, 3], got {pos.shape} and {ori.shape}")
    if pos.shape[0] == 0:
        raise ValueError("dipole_pos and dipole_ori must be non-empty")
    fin = [_host_bool(lambda a=a: jnp.all(jnp.isfinite(jnp.asarray(a))), a) for a in (dipole_pos, dipole_ori)]
    if False in fin:
        raise ValueError("dipole_pos and dipole_ori must be finite")
    return pos, ori


def meg_sphere_leadfield(
    sensor_pos: jax.Array, sensor_ori: jax.Array, dipole_pos: jax.Array, dipole_ori: jax.Array
) -> jax.Array:
    """MEG leadfield ``[S, M]`` in T/(A·m) for a conducting sphere centred at the origin.

    Sarvas (1987), doi:10.1088/0031-9155/32/1/004, closed form, which includes the volume currents and does not
    depend on the conductivity profile: ``B · sensor_ori`` per unit dipole along
    ``dipole_ori``. Radial dipoles give zero field. Sensors must lie outside the
    dipoles' radius.
    """
    rs, ns = jnp.asarray(sensor_pos), jnp.asarray(sensor_ori)
    if rs.ndim != 2 or rs.shape[1] != 3 or ns.shape != rs.shape:
        raise ValueError(f"sensor_pos and sensor_ori must both be [S, 3], got {rs.shape} and {ns.shape}")
    if rs.shape[0] == 0:
        raise ValueError("sensor_pos and sensor_ori must be non-empty")
    fin = [_host_bool(lambda a=a: jnp.all(jnp.isfinite(jnp.asarray(a))), a) for a in (sensor_pos, sensor_ori)]
    if False in fin:
        raise ValueError("sensor_pos and sensor_ori must be finite")
    r0, q = _check_dipoles(dipole_pos, dipole_ori)
    enclosed = _host_bool(
        lambda: _number(jnp.min(jnp.linalg.norm(jnp.asarray(sensor_pos), axis=1)))
        <= _number(jnp.max(jnp.linalg.norm(jnp.asarray(dipole_pos), axis=1))),
        sensor_pos, dipole_pos,
    )
    if enclosed is True:
        raise ValueError("every sensor must lie farther from the centre than every dipole")

    def one(r0_m, q_m):
        a_vec = rs - r0_m
        a = jnp.linalg.norm(a_vec, axis=1)
        r = jnp.linalg.norm(rs, axis=1)
        adotr = jnp.sum(a_vec * rs, axis=1)
        f = a * (r * a + adotr)
        grad_f = (a**2 / r + adotr / a + 2 * a + 2 * r)[:, None] * rs - (a + 2 * r + adotr / a)[:, None] * r0_m
        qxr0 = jnp.cross(q_m, r0_m)
        rs_dot_qxr0 = jnp.sum(rs * qxr0[None, :], axis=1)
        b = MU0 / (4 * jnp.pi * f[:, None] ** 2) * (f[:, None] * qxr0 - rs_dot_qxr0[:, None] * grad_f)
        return jnp.sum(b * ns, axis=1)

    return jax.vmap(one, out_axes=1)(r0, q)


def eeg_sphere_leadfield(
    electrode_pos: jax.Array,
    dipole_pos: jax.Array,
    dipole_ori: jax.Array,
    *,
    conductivity_s_per_m: float,
    average_reference: bool = True,
) -> jax.Array:
    """EEG leadfield ``[E, M]`` in V/(A·m) for a homogeneous sphere centred at the origin.

    Electrodes must lie on one sphere (radius ``R``, 0.1% tolerance) enclosing
    the dipoles. Frank (1952), doi:10.1063/1.1702037, closed form, the sum of the Neumann series
    ``Σ (2n+1)/n (b/R)^n P_n(cos γ)``::

        V = q · [2 d/|d|³ + (r + R d/|d|) / (R (R² − r·r₀ + R|d|))] / (4π σ),  d = r − r₀.

    ``average_reference`` subtracts the electrode mean. A single shell: skull
    and scalp layers are not modelled.
    """
    if not isinstance(conductivity_s_per_m, jax.core.Tracer):
        cond = _finite_real_scalar(conductivity_s_per_m, "conductivity_s_per_m")
        if cond <= 0:
            raise ValueError(f"conductivity_s_per_m must be finite and > 0, got {conductivity_s_per_m}")
        conductivity_s_per_m = cond
    re = jnp.asarray(electrode_pos)
    if re.ndim != 2 or re.shape[1] != 3:
        raise ValueError(f"electrode_pos must be [E, 3], got {re.shape}")
    if re.shape[0] == 0:
        raise ValueError("electrode_pos must be non-empty")
    fin_re = _host_bool(lambda: jnp.all(jnp.isfinite(jnp.asarray(electrode_pos))), electrode_pos)
    if fin_re is False:
        raise ValueError("electrode_pos must be finite")
    r0, q = _check_dipoles(dipole_pos, dipole_ori)
    radii = jnp.linalg.norm(re, axis=1)
    big_r = jnp.mean(radii)

    def host_radii():
        host = jnp.linalg.norm(jnp.asarray(electrode_pos), axis=1)
        return host, jnp.mean(host)

    if _host_bool(lambda: jnp.min(host_radii()[0]) <= 0.0, electrode_pos) is True:
        raise ValueError("electrode sphere radius must be > 0")
    if _host_bool(
        lambda: jnp.max(jnp.abs(host_radii()[0] - host_radii()[1])) > 1e-3 * host_radii()[1], electrode_pos
    ) is True:
        raise ValueError("electrodes must lie on one sphere centred at the origin")
    if _host_bool(
        lambda: _number(jnp.max(jnp.linalg.norm(jnp.asarray(dipole_pos), axis=1)))
        >= _number(jnp.min(host_radii()[0])),
        dipole_pos, electrode_pos,
    ) is True:
        raise ValueError("every dipole must lie inside the electrode sphere")

    def one(r0_m, q_m):
        d_vec = re - r0_m
        d = jnp.linalg.norm(d_vec, axis=1)
        re_dot_r0 = jnp.sum(re * r0_m[None, :], axis=1)
        den = big_r * (big_r**2 - re_dot_r0 + big_r * d)
        g = 2 * d_vec / d[:, None] ** 3 + (re + big_r * d_vec / d[:, None]) / den[:, None]
        return jnp.sum(g * q_m[None, :], axis=1) / (4 * jnp.pi * conductivity_s_per_m)

    lead = jax.vmap(one, out_axes=1)(r0, q)
    if average_reference:
        lead = lead - lead.mean(axis=0, keepdims=True)
    return lead


@dataclass(frozen=True)
class SphereForward:
    """An oriented-dipole forward map ``y = dipoles @ Wᵀ`` with its model and units.

    ``W`` comes from :func:`meg_sphere_leadfield` or :func:`eeg_sphere_leadfield`;
    ``modality`` is ``"meg"`` or ``"eeg"``. Output amplitudes are physical only
    when the dipoles are in calibrated A·m.
    """

    modality: str
    W: jax.Array
    model: str
    units: str

    def __post_init__(self) -> None:
        if self.modality not in ("meg", "eeg"):
            raise ValueError(f"modality must be 'meg' or 'eeg', got {self.modality!r}")
        if jnp.asarray(self.W).ndim != 2:
            raise ValueError("W must be [n_sensors, n_dipoles]")

    def apply(self, dipoles: jax.Array) -> jax.Array:
        """Sensor signals ``[T, n_sensors]`` from dipole moments ``[T, n_dipoles]`` (A·m)."""
        p = jnp.asarray(dipoles)
        if p.ndim != 2 or p.shape[1] != self.W.shape[1]:
            raise ValueError(f"dipoles must be [T, {self.W.shape[1]}], got {p.shape}")
        return jnp.matmul(p, jnp.asarray(self.W).T, precision=jax.lax.Precision.HIGHEST)

    def report(self) -> dict[str, Any]:
        """Model, units and claim level of this forward map."""
        return {
            "modality": self.modality,
            "model": self.model,
            "leadfield_units": self.units,
            "orientation_claim": "dipole_along_column_normal",
            "matrix_shape": [int(self.W.shape[0]), int(self.W.shape[1])],
            "head_model": "sphere",
            "physical_amplitude_calibrated": False,
        }


__all__ = [
    "MU0",
    "SphereForward",
    "column_dipole",
    "eeg_sphere_leadfield",
    "folded_sphere_surface",
    "line_source_lfp",
    "meg_sphere_leadfield",
    "signals_dipole",
    "sphere_sensor_cap",
    "tile_column_dipoles",
]
