"""Physically justified cross-scale current-source and observation interfaces."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from jaxfne.fields.head import eeg_sphere_leadfield
from jaxfne.fields.solvers import experimental_poisson_1d

_VALID_SOURCE_CLASSES = frozenset({"physical_dipolar", "neural_mass_dipole_proxy"})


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
    i_ax = jnp.asarray(i_axial_nA)
    zs = jnp.asarray(z_soma_m, dtype=i_ax.dtype)
    zd = jnp.asarray(z_dend_m, dtype=i_ax.dtype)
    dz = zd - zs
    if not isinstance(dz, jax.core.Tracer) and bool(jnp.any(dz == 0.0)):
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
) -> tuple[jax.Array, jax.Array, dict[str, Any]]:
    """Deposit conserved ``(-I_ax, +I_ax)`` dipolar currents onto a 1D laminar grid and solve Poisson."""
    if not (0 <= idx_soma < n_bins and 0 <= idx_dend < n_bins and idx_soma != idx_dend):
        raise ValueError("idx_soma and idx_dend must be distinct valid bin indices")
    i_ax = jnp.asarray(i_axial_nA)
    if i_ax.ndim == 1:
        i_ax = i_ax[:, None]
    i_sum = jnp.sum(i_ax, axis=1)  # (T,)

    def _solve_one(val: jax.Array) -> tuple[jax.Array, jax.Array]:
        src = jnp.zeros((n_bins,), dtype=val.dtype)
        src = src.at[idx_soma].add(-val).at[idx_dend].add(val)
        phi, field, _ = experimental_poisson_1d(src, sigma_S_m, dz_bin_m)
        return phi, field

    phi_t, field_t = jax.vmap(_solve_one)(i_sum)
    # Also return exact compatibility check on one representative step
    src_chk = jnp.zeros((n_bins,), dtype=i_sum.dtype).at[idx_soma].add(-i_sum[-1]).at[idx_dend].add(i_sum[-1])
    _, _, info = experimental_poisson_1d(src_chk, sigma_S_m, dz_bin_m)
    return phi_t, field_t, info


def population_dipole_from_psp(
    psp_mV: jax.Array,
    dipole_moment_scale_Am_per_mV: jax.Array | float,
    orientation_vec: jax.Array,
) -> dict[str, Any]:
    """Explicitly typed phenomenological mapping from neural-mass PSP (mV) to dipole (A*m)."""
    psp = jnp.asarray(psp_mV)
    scale = jnp.asarray(dipole_moment_scale_Am_per_mV, dtype=psp.dtype)
    ori = jnp.asarray(orientation_vec, dtype=psp.dtype)
    if not isinstance(scale, jax.core.Tracer) and (not bool(jnp.isfinite(scale)) or float(scale) <= 0.0):
        raise ValueError(f"dipole_moment_scale_Am_per_mV must be finite and > 0, got {scale}")
    norm = jnp.linalg.norm(ori)
    if not isinstance(norm, jax.core.Tracer) and (not bool(jnp.isfinite(norm)) or float(norm) <= 0.0):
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
    if len(source_classes) != n_src:
        raise ValueError("dipoles_Am and source_classes must have matching length")
    for sc in source_classes:
        if sc not in _VALID_SOURCE_CLASSES:
            raise ValueError(f"Unknown source_class {sc!r}; expected one of {sorted(_VALID_SOURCE_CLASSES)}")

    pos_np = jnp.asarray(positions_m)
    ori_np = jnp.asarray(orientations)
    sens_np = jnp.asarray(sensor_positions_m)
    lead = eeg_sphere_leadfield(
        sens_np,
        pos_np,
        ori_np,
        conductivity_s_per_m=sigma_S_m,
        average_reference=average_reference,
    )
    # lead shape: (n_sensors, n_sources)

    first = jnp.asarray(dipoles_Am[0])
    total = jnp.zeros((first.shape[0], sens_np.shape[0]), dtype=first.dtype)
    phys = jnp.zeros_like(total)
    proxy = jnp.zeros_like(total)

    for idx, (dip, sc) in enumerate(zip(dipoles_Am, source_classes)):
        d_arr = jnp.asarray(dip, dtype=first.dtype)[:, None]  # (T, 1)
        contrib = d_arr * lead[:, idx][None, :]  # (T, n_sensors)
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
