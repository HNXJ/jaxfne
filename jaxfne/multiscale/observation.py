"""Physically justified cross-scale current-source and observation interfaces."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.fields.head import eeg_sphere_leadfield
from jaxfne.fields.solvers import experimental_poisson_1d
from jaxfne.validation import _holds_tracer

_VALID_SOURCE_CLASSES = frozenset({"physical_dipolar", "neural_mass_dipole_proxy"})


def _as_float_array(value: Any, dtype: Any = None) -> jax.Array:
    arr = jnp.asarray(value)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr if dtype is None else arr.astype(dtype)
    target = (jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32) if dtype is None else dtype
    return arr.astype(target)


def conserved_dipole_sources(
    i_axial_nA: jax.Array,
    z_soma_m: jax.Array | float,
    z_dend_m: jax.Array | float,
) -> dict[str, Any]:
    """Construct strictly Kirchhoff-conserved somatic-dendritic dipolar currents.

    Args:
        i_axial_nA: Dendrite-to-soma axial current in nA, shape ``(T,)`` or ``(T, N)``.
        z_soma_m: Soma depth/position in meters.
        z_dend_m: Dendrite depth/position in meters.

    Returns:
        Dict with ``currents_nA`` (soma ``-I_ax``, dendrite ``+I_ax``, zero net sum),
        ``dipole_Am``, ``net_current_nA``, and ``source_class='physical_dipolar'``.
    """
    i_ax = _as_float_array(i_axial_nA)
    zs = jnp.asarray(z_soma_m, dtype=i_ax.dtype)
    zd = jnp.asarray(z_dend_m, dtype=i_ax.dtype)
    dz = zd - zs
    if not _holds_tracer(z_soma_m, z_dend_m):
        # ``dz`` is traced inside ``jax.jit`` even for fixed depths, so the depths are compared at compile time,
        # as NumPy arrays because the two may sit on different devices.
        with jax.ensure_compile_time_eval(), np.errstate(invalid="ignore"):
            soma, dend = (np.asarray(jnp.asarray(z, dtype=i_ax.dtype)) for z in (z_soma_m, z_dend_m))
            degenerate = bool(np.any(dend - soma == 0.0))
        if degenerate:
            raise ValueError("z_dend_m and z_soma_m must be distinct for a non-degenerate dipole")
    currents = jnp.stack([-i_ax, i_ax], axis=-1)
    net = jnp.sum(currents, axis=-1)
    dipole_Am = i_ax * jnp.asarray(1e-9, dtype=i_ax.dtype) * dz
    return {
        "currents_nA": currents,
        "dipole_Am": dipole_Am,
        "net_current_nA": net,
        "source_class": "physical_dipolar",
    }


def laminar_csd_from_dipole(
    i_axial_nA: jax.Array,
    dz_bin_m: float,
    n_bins: int,
    idx_soma: int,
    idx_dend: int,
    sigma_S_m: jax.Array | float = 0.3,
    *,
    column_area_m2: float | None = None,
) -> tuple[jax.Array, jax.Array, dict[str, Any]]:
    """Deposit conserved ``(-I_ax, +I_ax)`` dipolar currents onto a 1D laminar grid and solve Poisson.

    When ``column_area_m2`` is provided (m^2), converts ``nA`` currents to volumetric
    current-source density ``s_k = +/- I_sum * 1e-9 / (column_area_m2 * dz_bin_m)`` (A/m^3)
    so ``experimental_poisson_1d`` returns ``phi_V`` in exact Volts (V) and ``field`` in V/m.
    When ``column_area_m2 is None``, preserves unscaled ``nA`` proxy semantics and records
    ``units="nA_proxy_unscaled"``.
    """
    if not (math.isfinite(float(dz_bin_m)) and float(dz_bin_m) > 0.0):
        raise ValueError(f"dz_bin_m must be finite and > 0, got {dz_bin_m}")
    if not (0 <= idx_soma < n_bins and 0 <= idx_dend < n_bins and idx_soma != idx_dend):
        raise ValueError("idx_soma and idx_dend must be distinct valid bin indices")
    if column_area_m2 is not None and column_area_m2 <= 0.0:
        raise ValueError(f"column_area_m2 must be > 0, got {column_area_m2}")
    i_ax = _as_float_array(i_axial_nA)
    if i_ax.ndim not in (1, 2):
        raise ValueError(f"i_axial_nA must be 1-D or 2-D, got shape {i_ax.shape}")
    if i_ax.shape[0] < 1:
        raise ValueError(f"i_axial_nA must have at least 1 time step, got shape {i_ax.shape}")
    if i_ax.ndim == 1:
        i_ax = i_ax[:, None]
    i_sum = jnp.sum(i_ax, axis=1)  # (T,)
    scale = (1e-9 / (float(column_area_m2) * float(dz_bin_m))) if column_area_m2 is not None else 1.0
    src_vals = i_sum * jnp.asarray(scale, dtype=i_sum.dtype)

    def _solve_one(val: jax.Array) -> tuple[jax.Array, jax.Array]:
        src = jnp.zeros((n_bins,), dtype=val.dtype)
        src = src.at[idx_soma].add(-val).at[idx_dend].add(val)
        phi, field, _ = experimental_poisson_1d(src, sigma_S_m, dz_bin_m)
        return phi, field

    phi_t, field_t = jax.vmap(_solve_one)(src_vals)
    # Also return exact compatibility check on one representative step
    src_chk = jnp.zeros((n_bins,), dtype=src_vals.dtype).at[idx_soma].add(-src_vals[-1]).at[idx_dend].add(src_vals[-1])
    _, _, info = experimental_poisson_1d(src_chk, sigma_S_m, dz_bin_m)
    info = dict(info)
    if column_area_m2 is not None:
        info["units"] = "V"
        info["field_units"] = "V/m"
        info["csd_units"] = "A/m^3"
        info["column_area_m2"] = float(column_area_m2)
    else:
        info["units"] = "nA_proxy_unscaled"
        info["csd_units"] = "nA_proxy"
    return phi_t, field_t, info


def onesided_psd_and_bandpower(
    signal: jax.Array | Any,
    dt_s: float,
    f_lo_hz: float,
    f_hi_hz: float,
) -> dict[str, Any]:
    """Compute Parseval-consistent one-sided bin power, PSD (x^2/Hz), and band power (x^2).

    Removes the sample mean and applies one-sided weights (1 at DC and even-N Nyquist,
    2 at interior bins) so ``sum(power_bins) == var(signal)`` identically for any ``N`` and ``dt_s``.
    """
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be > 0, got {dt_s}")
    if f_hi_hz < f_lo_hz:
        raise ValueError(f"f_hi_hz ({f_hi_hz}) must be >= f_lo_hz ({f_lo_hz})")
    dt = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    x = jnp.asarray(signal, dtype=dt)
    if x.ndim != 1:
        raise ValueError(f"signal must be 1-D, got shape {x.shape}")
    n = int(x.shape[0])
    if n < 2:
        raise ValueError(f"signal must have at least 2 samples, got {n}")
    x0 = x - jnp.mean(x)
    spec = jnp.fft.rfft(x0)
    freqs = jnp.fft.rfftfreq(n, d=float(dt_s))
    weights = jnp.full((spec.shape[0],), 2.0, dtype=dt).at[0].set(1.0)
    if n % 2 == 0:
        weights = weights.at[-1].set(1.0)
    power_bins = weights * (jnp.abs(spec) ** 2) / float(n * n)
    df = 1.0 / (float(n) * float(dt_s))
    psd_per_hz = power_bins / df
    band_mask = (freqs >= float(f_lo_hz)) & (freqs <= float(f_hi_hz))
    band_power = jnp.sum(jnp.where(band_mask, power_bins, 0.0))
    total_power = jnp.sum(power_bins)
    signal_var = jnp.var(x0)
    parseval_rel_err = jnp.abs(total_power - signal_var) / jnp.maximum(jnp.asarray(1e-30, dtype=dt), signal_var)
    return {
        "freqs_hz": freqs,
        "power_bins": power_bins,
        "psd_per_hz": psd_per_hz,
        "band_power": band_power,
        "total_power": total_power,
        "signal_var": signal_var,
        "parseval_rel_err": parseval_rel_err,
        "df_hz": df,
    }


def population_dipole_from_psp(
    psp_mV: jax.Array,
    dipole_moment_scale_Am_per_mV: jax.Array | float,
    orientation_vec: jax.Array,
) -> dict[str, Any]:
    """Explicitly typed phenomenological mapping from neural-mass PSP (mV) to dipole (A*m)."""
    psp = _as_float_array(psp_mV)
    scale = jnp.asarray(dipole_moment_scale_Am_per_mV, dtype=psp.dtype)
    ori = jnp.asarray(orientation_vec, dtype=psp.dtype)
    # Inside ``jax.jit`` the converted arrays are traced even when the inputs are fixed: judge those at compile time.
    if not _holds_tracer(dipole_moment_scale_Am_per_mV):
        with jax.ensure_compile_time_eval():
            fixed_scale = jnp.asarray(dipole_moment_scale_Am_per_mV, dtype=psp.dtype)
            scale_refused = not bool(jnp.isfinite(fixed_scale)) or float(fixed_scale) <= 0.0
        if scale_refused:
            raise ValueError(f"dipole_moment_scale_Am_per_mV must be finite and > 0, got {fixed_scale}")
    norm = jnp.linalg.norm(ori)
    if not _holds_tracer(orientation_vec):
        with jax.ensure_compile_time_eval():
            fixed_norm = jnp.linalg.norm(jnp.asarray(orientation_vec, dtype=psp.dtype))
            norm_refused = not bool(jnp.isfinite(fixed_norm)) or float(fixed_norm) <= 0.0
        if norm_refused:
            raise ValueError("orientation_vec must be finite with positive norm")
    ori_unit = ori / norm
    dipole_Am = psp * scale
    return {
        "dipole_Am": dipole_Am,
        "orientation_unit": ori_unit,
        "source_class": "neural_mass_dipole_proxy",
    }


def combine_multiscale_eeg(
    dipoles_Am: list[jax.Array] | tuple[jax.Array, ...],
    positions_m: jax.Array,
    orientations: jax.Array,
    sensor_positions_m: jax.Array,
    source_classes: list[str] | tuple[str, ...],
    *,
    sigma_S_m: float = 0.33,
    average_reference: bool = True,
) -> tuple[jax.Array, dict[str, Any]]:
    """Linearly superpose physical and proxy dipoles through ``eeg_sphere_leadfield``.

    Returns ``(total_eeg_V, provenance)`` with separate ``physical_dipolar_V`` and
    ``neural_mass_dipole_proxy_V`` subtotals so model provenance is never conflated.
    """
    n_src = len(dipoles_Am)
    if n_src == 0:
        raise ValueError("dipoles_Am must be non-empty")
    if len(source_classes) != n_src:
        raise ValueError("dipoles_Am and source_classes must have matching length")
    for sc in source_classes:
        if sc not in _VALID_SOURCE_CLASSES:
            raise ValueError(f"Unknown source_class {sc!r}; expected one of {sorted(_VALID_SOURCE_CLASSES)}")

    first = _as_float_array(dipoles_Am[0])
    if first.ndim != 1:
        raise ValueError(f"each entry in dipoles_Am must be 1-D (T,), got shape {first.shape} at index 0")
    t_len = first.shape[0]
    dip_arrays = [first]
    for idx, dip in enumerate(dipoles_Am[1:], start=1):
        d_arr = jnp.asarray(dip, dtype=first.dtype)
        if d_arr.ndim != 1 or d_arr.shape[0] != t_len:
            raise ValueError(
                f"each entry in dipoles_Am must have matching 1-D shape ({t_len},), got {d_arr.shape} at index {idx}"
            )
        dip_arrays.append(d_arr)

    pos_np = jnp.asarray(positions_m)
    ori_np = jnp.asarray(orientations)
    sens_np = jnp.asarray(sensor_positions_m)
    if pos_np.ndim < 1 or pos_np.shape[0] != n_src:
        raise ValueError(f"positions_m must have first dimension {n_src}, got shape {pos_np.shape}")
    if ori_np.ndim < 1 or ori_np.shape[0] != n_src:
        raise ValueError(f"orientations must have first dimension {n_src}, got shape {ori_np.shape}")
    lead = eeg_sphere_leadfield(
        sens_np,
        pos_np,
        ori_np,
        conductivity_s_per_m=sigma_S_m,
        average_reference=average_reference,
    )
    # lead shape: (n_sensors, n_sources)

    total = jnp.zeros((t_len, sens_np.shape[0]), dtype=first.dtype)
    phys = jnp.zeros_like(total)
    proxy = jnp.zeros_like(total)

    for idx, (d_arr, sc) in enumerate(zip(dip_arrays, source_classes)):
        contrib = d_arr[:, None] * lead[:, idx][None, :]  # (T, n_sensors)
        total = total + contrib
        if sc == "physical_dipolar":
            phys = phys + contrib
        else:
            proxy = proxy + contrib

    provenance = {
        "source_classes": tuple(source_classes),
        "n_physical_dipolar": sum(1 for sc in source_classes if sc == "physical_dipolar"),
        "n_neural_mass_dipole_proxy": sum(1 for sc in source_classes if sc == "neural_mass_dipole_proxy"),
        "physical_dipolar_V": phys,
        "neural_mass_dipole_proxy_V": proxy,
    }
    return total, provenance
