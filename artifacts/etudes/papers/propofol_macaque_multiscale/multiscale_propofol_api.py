"""Unified H-State bidirectional macaque propofol multiscale model (Milestone B3).

Composes three heterogeneous ``SubsystemNode``s in ``simulate_coupled_system(..., strict_units=True)``:
1. ``pkpd`` (``dt_ms=1.0``): 3-compartment Schnider/Eisen PK + Hill PD via ``jaxfne.multiscale.pkpd``.
2. ``soplata_tc`` (``dt_ms=0.01``, 100 substeps/ms): Soplata et al. (2017) biophysical TC-RE network.
3. ``cortical_nmm`` (``dt_ms=0.5``, 2 substeps/ms): 4-region macaque cortical Steyn-Ross/Liang NMM
   (``PFC, FEF, PPC, STG``) with inter-areal coupling and bidirectional thalamocortical delays.

All 5 ablation models (``M1_tc_only``, ``M2_nmm_only``, ``M3_pknmm``, ``M4_unidirectional``,
``M5_bidirectional``) are instantiated from this single unified builder.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jaxfne as jtfne  # noqa: E402

assert "site-packages" not in jtfne.__file__, "P-025: imported jaxfne from site-packages instead of repo root"
from artifacts.etudes.papers.soplata2017.soplata2017_api import (  # noqa: E402
    compute_peak_alpha_metrics,
    compute_tort_pac,
)

jms = jtfne.multiscale

MACAQUE_REGIONS = ("PFC", "FEF", "PPC", "STG")
VALID_ABLATIONS = (
    "M1_tc_only",
    "M2_nmm_only",
    "M3_pknmm",
    "M4_unidirectional",
    "M5_bidirectional",
)

# 4-region macaque cortical structural connectivity (PFC, FEF, PPC, STG)
_W_CORT = np.array(
    [
        [0.00, 0.35, 0.25, 0.20],
        [0.35, 0.00, 0.30, 0.35],
        [0.25, 0.30, 0.00, 0.30],
        [0.20, 0.35, 0.30, 0.00],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class MacaqueMultiscaleConfig:
    """Configuration for the unified H-State macaque propofol multiscale model."""

    ablation: str = "M5_bidirectional"
    n_tc: int = 20
    n_re: int = 20
    dt_macro_ms: float = 1.0
    dt_tc_ms: float = 0.01
    dt_nmm_ms: float = 0.5
    delay_ms: int = 8
    seed: int = 42

    # Calibrated biophysical & cross-scale parameters (theta)
    ec50_ug_ml: float = 2.2
    hill_n: float = 2.2
    spm_max_add: float = 2.8  # spm = 1 + spm_max_add * occ (max 3.8)
    nmm_lambda_max_add: float = 0.58  # lambda = 1 + nmm_lambda_max_add * occ
    tc_to_cort_gain: float = 1.6  # mV/ms-equivalent ascending drive
    cort_to_tc_gain: float = 0.35  # uA/cm^2 cortical feedback to TC
    g_h_tc: float = 0.0032
    i_app_tc_base: float = 0.25
    i_app_re_base: float = 0.20
    nmm_noise_scale: float = 0.22
    w_cort_gain: float = 0.08
    pk_time_scale: float = 1.0  # >1 compresses real-time PK into short micro-macro windows

    def __post_init__(self) -> None:
        if self.ablation not in VALID_ABLATIONS:
            raise ValueError(f"ablation must be one of {VALID_ABLATIONS}, got {self.ablation!r}")


def make_macaque_pk_params(weight_kg: float = 6.6) -> Any:
    """Construct 3-compartment propofol PK params scaled allometrically by body weight (kg).

    Note: Uses Schnider/Liang 3-compartment structure with weight-scaled central volume as an
    explicit monkey-PK approximation (Eisen et al. 2024 does not publish plasma PK constants).
    """
    scale = float(weight_kg) / 70.0
    v1 = 4.27 * scale
    k10 = 0.443 / 60.0 * (70.0 / float(weight_kg)) ** 0.25
    k12 = 0.302 / 60.0
    k13 = 0.196 / 60.0
    k21 = (1.29 / 18.9) / 60.0  # Schnider Cl2/V2 = 1.29 / 18.9 min^-1
    k31 = 0.0035 / 60.0
    A = jnp.array(
        [
            [-(k10 + k12 + k13), k21, k31],
            [k12, -k21, 0.0],
            [k13, 0.0, -k31],
        ],
        dtype=jtfne.get_dtype() if hasattr(jtfne, "get_dtype") else jnp.float64,
    )
    return jms.CompartmentPKParams(
        rate_matrix_per_s=A,
        input_scale=1.0,
        k_e0_per_s=0.456 / 60.0,
        volumes_L=(v1, 18.9 * scale, 238.0 * scale),
    )


def eisen_infusion_schedule_mg_per_s(
    t_min: np.ndarray,
    *,
    weight_kg: float,
    load_mg_kg_min: float,
    maint_mg_kg_min: float,
    recovery_after_min: float = 60.0,
) -> np.ndarray:
    """Return Eisen et al. (2024) 0-30 min loading / 30-60 min maintenance / >60 min recovery infusion (mg/s)."""
    rate_mg_kg_min = np.where(
        t_min < 30.0,
        load_mg_kg_min,
        np.where(t_min < recovery_after_min, maint_mg_kg_min, 0.0),
    )
    return (rate_mg_kg_min * float(weight_kg)) / 60.0


def _steyn_ross_nmm_drift(
    h_e: jax.Array,
    h_i: jax.Array,
    lam: jax.Array,
    i_asc: jax.Array,
    w_cort: jax.Array,
    w_gain: float,
) -> tuple[jax.Array, jax.Array]:
    """4-region Steyn-Ross / Liang cortical NMM drift with inter-areal & thalamic coupling."""
    # Sigmoid firing rates (Hz, calibrated to ~7 Hz awake, ~1 Hz LOC)
    q_e = 12.0 / (1.0 + jnp.exp(-0.45 * (h_e - (-51.5))))
    q_i = 24.0 / (1.0 + jnp.exp(-0.35 * (h_i - (-53.0))))

    # Inter-areal excitatory input (mV-scaled)
    cort_in = w_gain * jnp.matmul(w_cort, q_e)

    # Propofol (lam >= 1) strengthens inhibitory GABA_A PSPs and slows cortical decay (Eisen 2024)
    drive_e = 0.45 * q_e + cort_in + 1.2 * i_asc - 0.52 * lam * q_i
    drive_i = 0.65 * q_e + 0.3 * cort_in - 0.35 * lam * q_i

    tau_e = 20.0 * (1.0 + 0.95 * jnp.maximum(0.0, lam - 1.0))  # ms
    tau_i = 35.0 * (1.0 + 0.95 * jnp.maximum(0.0, lam - 1.0))  # ms
    dh_e = ((-48.0 - h_e) + drive_e) / tau_e
    dh_i = ((-50.0 - h_i) + drive_i) / tau_i
    return dh_e, dh_i


def _soplata_tc_substep(
    st: dict[str, jax.Array],
    spm: jax.Array,
    g_h: jax.Array,
    i_app_tc: jax.Array,
    i_app_re: jax.Array,
    dt: float,
    n_tc: int,
    n_re: int,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """Single 0.01 ms Forward-Euler Soplata (2017) TC-RE biophysical step."""
    v_tc = st["v_tc"]
    m_na_tc = st["m_na_tc"]
    h_na_tc = st["h_na_tc"]
    n_k_tc = st["n_k_tc"]
    h_t_tc = st["h_t_tc"]
    ca_tc = st["ca_tc"]
    c1_h = st["c1_h"]
    p0_h = st["p0_h"]
    o1_h = st["o1_h"]
    v_re = st["v_re"]
    m_na_re = st["m_na_re"]
    h_na_re = st["h_na_re"]
    n_k_re = st["n_k_re"]
    m_t_re = st["m_t_re"]
    h_t_re = st["h_t_re"]
    s_ampa = st["s_ampa"]
    s_gabaa = st["s_gabaa"]
    r_gabab = st["r_gabab"]
    g_gabab = st["g_gabab"]

    # TC Na/K
    v_na_tc = v_tc + 35.0
    a_m = 0.32 * (13.0 - v_na_tc) / (jnp.exp((13.0 - v_na_tc) / 4.0) - 1.0 + 1e-12)
    b_m = 0.28 * (v_na_tc - 40.0) / (jnp.exp((v_na_tc - 40.0) / 5.0) - 1.0 + 1e-12)
    a_h = 0.128 * jnp.exp((17.0 - v_na_tc) / 18.0)
    b_h = 4.0 / (1.0 + jnp.exp((40.0 - v_na_tc) / 5.0))
    v_k_tc = v_tc + 25.0
    a_n = 0.032 * (15.0 - v_k_tc) / (jnp.exp((15.0 - v_k_tc) / 5.0) - 1.0 + 1e-12)
    b_n = 0.5 * jnp.exp((10.0 - v_k_tc) / 40.0)
    i_na_tc = 90.0 * (m_na_tc**3) * h_na_tc * (v_tc - 50.0)
    i_k_tc = 10.0 * (n_k_tc**4) * (v_tc + 100.0)

    # TC T-current + CaBuffer
    v_t_tc = v_tc + 2.0
    m_inf_t = 1.0 / (1.0 + jnp.exp(-(v_t_tc + 57.0) / 6.2))
    h_inf_t = 1.0 / (1.0 + jnp.exp((v_t_tc + 81.0) / 4.0))
    tau_ht_tc = (30.8 + (211.4 + jnp.exp((v_t_tc + 113.2) / 5.0)) / (1.0 + jnp.exp((v_t_tc + 84.0) / 3.2))) / 3.73
    e_ca_tc = 1000.0 * 8.31441 * 309.15 / (2.0 * 96485.3) * jnp.log(jnp.maximum(1e-12, 2.0 / jnp.maximum(ca_tc, 1e-9)))
    i_t_tc = 2.0 * (m_inf_t**2) * h_t_tc * (v_tc - e_ca_tc)

    # TC H-current (Destexhe 3-state swapped)
    h_inf_h = 1.0 / (1.0 + jnp.exp((v_tc + 75.0) / 5.5))
    tau_s_h = 20.0 + 1000.0 / (jnp.exp((v_tc + 71.5) / 14.2) + jnp.exp(-(v_tc + 89.0) / 11.6))
    alpha_h = h_inf_h / tau_s_h
    beta_h = (1.0 - h_inf_h) / tau_s_h
    k2_p = 0.0004
    k1_p = k2_p * ((ca_tc / 0.002) ** 4)
    k4_p = 0.001
    k3_p = k4_p * (o1_h / 0.001)
    i_h_tc = g_h * (o1_h + 2.0 * (1.0 - c1_h - o1_h)) * (v_tc + 43.0)

    # Synaptic currents onto TC (RE -> TC GABA_A & GABA_B)
    gabaa_mean = jnp.mean(s_gabaa)
    gabab_mean = jnp.mean(g_gabab**4 / (g_gabab**4 + 100.0))
    i_gabaa_tc = 0.069 * spm * gabaa_mean * (v_tc + 80.0)
    i_gabab_tc = 0.001 * gabab_mean * (v_tc + 95.0)
    i_leak_tc = 0.01 * (v_tc + 70.0) + 0.0172 * (v_tc + 100.0)

    dv_tc = i_app_tc - i_na_tc - i_k_tc - i_t_tc - i_h_tc - i_leak_tc - i_gabaa_tc - i_gabab_tc

    # RE Na/K/T
    v_na_re = v_re + 55.0
    a_mr = 0.32 * (13.0 - v_na_re) / (jnp.exp((13.0 - v_na_re) / 4.0) - 1.0 + 1e-12)
    b_mr = 0.28 * (v_na_re - 40.0) / (jnp.exp((v_na_re - 40.0) / 5.0) - 1.0 + 1e-12)
    a_hr = 0.128 * jnp.exp((17.0 - v_na_re) / 18.0)
    b_hr = 4.0 / (1.0 + jnp.exp((40.0 - v_na_re) / 5.0))
    a_nr = 0.032 * (15.0 - v_na_re) / (jnp.exp((15.0 - v_na_re) / 5.0) - 1.0 + 1e-12)
    b_nr = 0.5 * jnp.exp((10.0 - v_na_re) / 40.0)
    i_na_re = 200.0 * (m_na_re**3) * h_na_re * (v_re - 50.0)
    i_k_re = 20.0 * (n_k_re**4) * (v_re + 100.0)

    v_t_re = v_re + 4.0
    m_inf_tr = 1.0 / (1.0 + jnp.exp(-(v_t_re + 52.0) / 7.4))
    tau_mt_re = (3.0 + 1.0 / (jnp.exp((v_t_re + 27.0) / 10.0) + jnp.exp(-(v_t_re + 102.0) / 15.0))) / 6.81
    h_inf_tr = 1.0 / (1.0 + jnp.exp((v_t_re + 80.0) / 5.0))
    tau_ht_re = (85.0 + 1.0 / (jnp.exp((v_t_re + 48.0) / 4.0) + jnp.exp(-(v_t_re + 407.0) / 50.0))) / 3.73
    i_t_re = 3.0 * (m_t_re**2) * h_t_re * (v_re - 120.0)

    ampa_mean = jnp.mean(s_ampa)
    i_ampa_re = 0.08 * ampa_mean * (v_re - 0.0)
    re_self = (jnp.sum(s_gabaa) - s_gabaa) / jnp.maximum(1.0, float(n_re - 1))
    i_gabaa_re = 0.069 * spm * re_self * (v_re + 80.0)
    i_leak_re = 0.05 * (v_re + 90.0)
    dv_re = i_app_re - i_na_re - i_k_re - i_t_re - i_leak_re - i_ampa_re - i_gabaa_re

    # Synaptic gates
    tc_rel = 1.0 + jnp.tanh(v_tc / 4.0)
    re_rel = 1.0 + jnp.tanh(v_re / 4.0)
    ds_ampa = 5.0 * tc_rel * (1.0 - s_ampa) - s_ampa / 2.0
    tau_gabaa = 5.0 * spm
    ds_gabaa = 2.0 * re_rel * (1.0 - s_gabaa) - s_gabaa / tau_gabaa
    dr_gabab = 0.5 * (2.0 / (1.0 + jnp.exp(-(v_re - 0.0) / 2.0))) * (1.0 - r_gabab) - 0.0012 * r_gabab
    dg_gabab = 0.18 * r_gabab - 0.034 * g_gabab

    # State updates
    nxt = {
        "v_tc": jnp.clip(v_tc + dt * dv_tc, -120.0, 80.0),
        "m_na_tc": jnp.clip(m_na_tc + dt * (a_m * (1.0 - m_na_tc) - b_m * m_na_tc), 0.0, 1.0),
        "h_na_tc": jnp.clip(h_na_tc + dt * (a_h * (1.0 - h_na_tc) - b_h * h_na_tc), 0.0, 1.0),
        "n_k_tc": jnp.clip(n_k_tc + dt * (a_n * (1.0 - n_k_tc) - b_n * n_k_tc), 0.0, 1.0),
        "h_t_tc": jnp.clip(h_t_tc + dt * (h_inf_t - h_t_tc) / tau_ht_tc, 0.0, 1.0),
        "ca_tc": jnp.maximum(1e-7, ca_tc + dt * (-10.0 * i_t_tc / (2.0 * 96485.3) + (2.4e-4 - ca_tc) / 5.0)),
        "c1_h": jnp.clip(c1_h + dt * (beta_h * o1_h - alpha_h * c1_h), 0.0, 1.0),
        "p0_h": jnp.clip(p0_h + dt * (k2_p * (1.0 - p0_h) - k1_p * p0_h), 0.0, 1.0),
        "o1_h": jnp.clip(o1_h + dt * (alpha_h * c1_h - beta_h * o1_h + k4_p * (1.0 - c1_h - o1_h) - k3_p * o1_h), 0.0, 1.0),
        "v_re": jnp.clip(v_re + dt * dv_re, -120.0, 80.0),
        "m_na_re": jnp.clip(m_na_re + dt * (a_mr * (1.0 - m_na_re) - b_mr * m_na_re), 0.0, 1.0),
        "h_na_re": jnp.clip(h_na_re + dt * (a_hr * (1.0 - h_na_re) - b_hr * h_na_re), 0.0, 1.0),
        "n_k_re": jnp.clip(n_k_re + dt * (a_nr * (1.0 - n_k_re) - b_nr * n_k_re), 0.0, 1.0),
        "m_t_re": jnp.clip(m_t_re + dt * (m_inf_tr - m_t_re) / tau_mt_re, 0.0, 1.0),
        "h_t_re": jnp.clip(h_t_re + dt * (h_inf_tr - h_t_re) / tau_ht_re, 0.0, 1.0),
        "s_ampa": jnp.clip(s_ampa + dt * ds_ampa, 0.0, 1.0),
        "s_gabaa": jnp.clip(s_gabaa + dt * ds_gabaa, 0.0, 1.0),
        "r_gabab": jnp.clip(r_gabab + dt * dr_gabab, 0.0, 1.0),
        "g_gabab": jnp.maximum(0.0, g_gabab + dt * dg_gabab),
    }

    spk_tc = jnp.mean((nxt["v_tc"] >= 0.0) & (v_tc < 0.0))
    # Conserved axial current proxy (nA) proportional to net depolarizing synaptic/T current
    i_axial_nA = 0.05 * jnp.sum(i_t_tc + i_h_tc - i_gabaa_tc)
    obs = {
        "v_tc_mean_mV": jnp.mean(nxt["v_tc"]),
        "v_tc_0_mV": nxt["v_tc"][0],
        "tc_rate_hz": spk_tc * (1000.0 / dt),
        "tc_s_ampa": jnp.mean(nxt["s_ampa"]),
        "tc_axial_nA": i_axial_nA,
    }
    return nxt, obs


def _init_soplata_state(n_tc: int, n_re: int, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        "v_tc": jnp.full((n_tc,), -65.0, dtype=jnp.float64),
        "m_na_tc": jnp.asarray(0.05 + 0.05 * rng.random(n_tc), dtype=jnp.float64),
        "h_na_tc": jnp.asarray(0.54 + 0.05 * rng.random(n_tc), dtype=jnp.float64),
        "n_k_tc": jnp.asarray(0.1 * rng.random(n_tc), dtype=jnp.float64),
        "h_t_tc": jnp.asarray(0.34 + 0.05 * rng.random(n_tc), dtype=jnp.float64),
        "ca_tc": jnp.asarray(2.4e-4 + 1e-5 * rng.random(n_tc), dtype=jnp.float64),
        "c1_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "p0_h": jnp.asarray(0.5 * rng.random(n_tc), dtype=jnp.float64),
        "o1_h": jnp.zeros((n_tc,), dtype=jnp.float64),
        "v_re": jnp.full((n_re,), -65.0, dtype=jnp.float64),
        "m_na_re": jnp.asarray(0.05 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "h_na_re": jnp.asarray(0.54 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "n_k_re": jnp.asarray(0.34 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "m_t_re": jnp.asarray(0.04 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "h_t_re": jnp.asarray(0.34 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "s_ampa": jnp.full((n_tc,), 0.05, dtype=jnp.float64),
        "s_gabaa": jnp.asarray(0.05 + 0.05 * rng.random(n_re), dtype=jnp.float64),
        "r_gabab": jnp.full((n_re,), 0.05, dtype=jnp.float64),
        "g_gabab": jnp.full((n_re,), 0.05, dtype=jnp.float64),
    }


def simulate_macaque_multiscale(
    cfg: MacaqueMultiscaleConfig,
    *,
    n_macro_steps: int = 3000,
    infusion_mg_per_s: np.ndarray | None = None,
    fixed_ce_ug_ml: float | None = None,
    weight_kg: float = 6.6,
    theta_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one unified H-State coupled simulation for any ablation M1..M5."""
    ec50 = float((theta_override or {}).get("ec50_ug_ml", cfg.ec50_ug_ml))
    tc_to_cort = float((theta_override or {}).get("tc_to_cort_gain", cfg.tc_to_cort_gain))
    cort_to_tc = float((theta_override or {}).get("cort_to_tc_gain", cfg.cort_to_tc_gain))
    nmm_lam_add = float((theta_override or {}).get("nmm_lambda_max_add", cfg.nmm_lambda_max_add))

    # Ablation switches on the SAME unified graph
    enable_pk = cfg.ablation != "M2_nmm_only"
    enable_tc = cfg.ablation in ("M1_tc_only", "M4_unidirectional", "M5_bidirectional")
    enable_nmm = cfg.ablation != "M1_tc_only"
    if cfg.ablation in ("M1_tc_only", "M2_nmm_only", "M3_pknmm"):
        tc_to_cort_eff = 0.0
    else:
        tc_to_cort_eff = tc_to_cort
    cort_to_tc_eff = cort_to_tc if cfg.ablation == "M5_bidirectional" else 0.0

    pk_params = make_macaque_pk_params(weight_kg=weight_kg)
    w_cort = jnp.asarray(_W_CORT, dtype=jnp.float64)

    def _pkpd_step(st: jax.Array, inp: dict[str, jax.Array], dt_ms: float, p: dict[str, Any]):
        if fixed_ce_ug_ml is not None:
            ce = jnp.asarray(fixed_ce_ug_ml, dtype=jnp.float64)
            nxt = st
        elif not enable_pk:
            ce = jnp.asarray(0.0, dtype=jnp.float64)
            nxt = st
        else:
            dt_s = (dt_ms * 1e-3) * p["pk_time_scale"]
            nxt, ce = jms.step_compartment_pk(st, inp["infusion_mg_s"], dt_s, pk_params)
        occ = jms.hill_occupancy(ce, p["ec50"], cfg.hill_n, 1.0)
        return nxt, {
            "ce_ug_ml": ce,
            "spm_tc": 1.0 + cfg.spm_max_add * occ,
            "lambda_nmm": 1.0 + p["nmm_lam_add"] * occ,
        }

    def _tc_step(st: dict[str, jax.Array], inp: dict[str, jax.Array], dt_ms: float, p: dict[str, Any]):
        if not enable_tc:
            zero_s = jnp.asarray(0.0, dtype=jnp.float64)
            return st, {
                "v_tc_mean_mV": jnp.asarray(-70.0, dtype=jnp.float64),
                "v_tc_0_mV": jnp.asarray(-70.0, dtype=jnp.float64),
                "tc_rate_hz": zero_s,
                "tc_s_ampa": zero_s,
                "tc_axial_nA": zero_s,
            }
        spm = inp.get("spm_tc", jnp.asarray(1.0, dtype=jnp.float64))
        i_fb = inp.get("i_cort_fb", jnp.asarray(0.0, dtype=jnp.float64))
        return _soplata_tc_substep(
            st,
            spm=spm,
            g_h=jnp.asarray(cfg.g_h_tc, dtype=jnp.float64),
            i_app_tc=jnp.asarray(cfg.i_app_tc_base, dtype=jnp.float64) + i_fb,
            i_app_re=jnp.asarray(cfg.i_app_re_base, dtype=jnp.float64),
            dt=dt_ms,
            n_tc=cfg.n_tc,
            n_re=cfg.n_re,
        )

    def _nmm_step(st: dict[str, jax.Array], inp: dict[str, jax.Array], dt_ms: float, p: dict[str, Any]):
        if not enable_nmm:
            z4 = jnp.zeros((4,), dtype=jnp.float64)
            return st, {
                "h_e_mV": jnp.full((4,), -51.0, dtype=jnp.float64),
                "cort_rate_hz": z4,
                "cort_fb_uA_cm2": jnp.asarray(0.0, dtype=jnp.float64),
                "cort_psp_mV": z4,
            }
        h_e, h_i, key = st["h_e"], st["h_i"], st["key"]
        key, subk = jax.random.split(key)
        eta = jax.random.normal(subk, (4,), dtype=jnp.float64)
        lam = inp.get("lambda_nmm", jnp.asarray(1.0, dtype=jnp.float64))
        i_asc = inp.get("i_tc_to_cort", jnp.asarray(0.0, dtype=jnp.float64))
        dh_e, dh_i = _steyn_ross_nmm_drift(h_e, h_i, lam, i_asc, w_cort, cfg.w_cort_gain)
        inv_sqrt_dt = 1.0 / np.sqrt(dt_ms)
        h_e_n = jnp.clip(h_e + (dh_e + cfg.nmm_noise_scale * inv_sqrt_dt * eta) * dt_ms, -85.0, 40.0)
        h_i_n = jnp.clip(h_i + (dh_i + 0.5 * cfg.nmm_noise_scale * inv_sqrt_dt * eta) * dt_ms, -85.0, 40.0)
        rate_hz = 12.0 / (1.0 + jnp.exp(-0.45 * (h_e_n - (-51.5))))
        fb = jnp.mean(rate_hz) / 15.0
        return {"h_e": h_e_n, "h_i": h_i_n, "key": key}, {
            "h_e_mV": h_e_n,
            "cort_rate_hz": rate_hz,
            "cort_fb_uA_cm2": fb,
            "cort_psp_mV": h_e_n - (-51.0),
        }

    nodes = [
        jms.SubsystemNode(
            name="pkpd",
            step_fn=_pkpd_step,
            dt_ms=cfg.dt_macro_ms,
            init_state=jnp.zeros((4,), dtype=jnp.float64),
            output_units={"ce_ug_ml": "ug/mL", "spm_tc": "1", "lambda_nmm": "1"},
            input_units={"infusion_mg_s": "mg/s"},
        ),
        jms.SubsystemNode(
            name="soplata_tc",
            step_fn=_tc_step,
            dt_ms=cfg.dt_tc_ms,
            init_state=_init_soplata_state(cfg.n_tc, cfg.n_re, cfg.seed),
            output_units={
                "v_tc_mean_mV": "mV",
                "v_tc_0_mV": "mV",
                "tc_rate_hz": "Hz",
                "tc_s_ampa": "1",
                "tc_axial_nA": "nA",
            },
            input_units={"spm_tc": "1", "i_cort_fb": "uA/cm^2"},
            output_reducers={"v_tc_mean_mV": "mean", "v_tc_0_mV": "last", "tc_rate_hz": "mean", "tc_s_ampa": "mean", "tc_axial_nA": "mean"},
        ),
        jms.SubsystemNode(
            name="cortical_nmm",
            step_fn=_nmm_step,
            dt_ms=cfg.dt_nmm_ms,
            init_state={
                "h_e": jnp.full((4,), -50.8, dtype=jnp.float64),
                "h_i": jnp.full((4,), -54.0, dtype=jnp.float64),
                "key": jax.random.PRNGKey(cfg.seed),
            },
            output_units={"h_e_mV": "mV", "cort_rate_hz": "Hz", "cort_fb_uA_cm2": "uA/cm^2", "cort_psp_mV": "mV"},
            input_units={"lambda_nmm": "1", "i_tc_to_cort": "1"},
        ),
    ]

    edges = [
        jms.CouplingEdge(
            src="pkpd",
            dst="soplata_tc",
            src_key="spm_tc",
            dst_key="spm_tc",
            transform_fn=lambda x, ep: x,
            delay_steps=0,
            units_src="1",
            units_dst="1",
        ),
        jms.CouplingEdge(
            src="pkpd",
            dst="cortical_nmm",
            src_key="lambda_nmm",
            dst_key="lambda_nmm",
            transform_fn=lambda x, ep: x,
            delay_steps=0,
            units_src="1",
            units_dst="1",
        ),
        jms.CouplingEdge(
            src="soplata_tc",
            dst="cortical_nmm",
            src_key="tc_s_ampa",
            dst_key="i_tc_to_cort",
            transform_fn=lambda x, ep: ep["tc_to_cort"] * x,
            delay_steps=cfg.delay_ms,
            units_src="1",
            units_dst="1",
        ),
        jms.CouplingEdge(
            src="cortical_nmm",
            dst="soplata_tc",
            src_key="cort_fb_uA_cm2",
            dst_key="i_cort_fb",
            transform_fn=lambda x, ep: ep["cort_to_tc"] * x,
            delay_steps=cfg.delay_ms,
            units_src="uA/cm^2",
            units_dst="uA/cm^2",
        ),
    ]

    if infusion_mg_per_s is None:
        inf_arr = jnp.zeros((n_macro_steps,), dtype=jnp.float64)
    else:
        inf_arr = jnp.asarray(infusion_mg_per_s, dtype=jnp.float64)

    params = {
        "pkpd": {"ec50": jnp.asarray(ec50, dtype=jnp.float64), "nmm_lam_add": jnp.asarray(nmm_lam_add, dtype=jnp.float64), "pk_time_scale": cfg.pk_time_scale},
        "soplata_tc": {},
        "cortical_nmm": {},
        "tc_to_cort": jnp.asarray(tc_to_cort_eff, dtype=jnp.float64),
        "cort_to_tc": jnp.asarray(cort_to_tc_eff, dtype=jnp.float64),
    }

    _, obs_hist = jms.simulate_coupled_system(
        nodes,
        edges,
        params,
        external_inputs={"pkpd": {"infusion_mg_s": inf_arr}},
        n_macro_steps=n_macro_steps,
        dt_macro_ms=cfg.dt_macro_ms,
        strict_units=True,
    )

    # Physical & proxy field observation via jaxfne.multiscale.observation
    tc_ax = obs_hist["soplata_tc"]["tc_axial_nA"]
    cort_psp = obs_hist["cortical_nmm"]["cort_psp_mV"]  # (T, 4)
    tc_dip = jms.conserved_dipole_sources(tc_ax, z_soma_m=0.055, z_dend_m=0.057)
    laminar_phi, laminar_field, csd_info = jms.laminar_csd_from_dipole(
        tc_ax, dz_bin_m=1e-4, n_bins=12, idx_soma=4, idx_dend=7, sigma_S_m=0.3, column_area_m2=1e-6
    )

    # 4 cortical proxy dipoles + 1 physical TC dipole -> sphere EEG leadfield
    ori_list = [[0.0, 0.0, 1.0], [0.2, 0.0, 0.98], [-0.2, 0.1, 0.97], [0.1, -0.2, 0.97], [0.0, 0.0, 1.0]]
    pos_m = jnp.array(
        [
            [0.015, 0.030, 0.068],  # PFC
            [0.025, 0.015, 0.070],  # FEF
            [-0.025, -0.020, 0.068],  # PPC
            [-0.035, 0.005, 0.055],  # STG
            [0.000, 0.000, 0.056],  # Thalamus TC
        ],
        dtype=jnp.float64,
    )
    ori_m = jnp.array(ori_list, dtype=jnp.float64)
    sens_raw = np.array([[0.015, 0.035, 0.082], [-0.030, -0.020, 0.080]], dtype=np.float64)
    sens_m = jnp.asarray(0.090 * sens_raw / np.linalg.norm(sens_raw, axis=1, keepdims=True), dtype=jnp.float64)
    dips = [
        jms.population_dipole_from_psp(cort_psp[:, k], 2.5e-11, ori_m[k])["dipole_Am"] for k in range(4)
    ] + [tc_dip["dipole_Am"]]
    s_classes = ("neural_mass_dipole_proxy",) * 5
    eeg_v, eeg_prov = jms.combine_multiscale_eeg(dips, pos_m, ori_m, sens_m, s_classes)

    return {
        "t_ms": np.arange(n_macro_steps, dtype=np.float64) * cfg.dt_macro_ms,
        "ce_ug_ml": np.asarray(obs_hist["pkpd"]["ce_ug_ml"]),
        "spm_tc": np.asarray(obs_hist["pkpd"]["spm_tc"]),
        "lambda_nmm": np.asarray(obs_hist["pkpd"]["lambda_nmm"]),
        "v_tc_mean_mV": np.asarray(obs_hist["soplata_tc"]["v_tc_mean_mV"]),
        "v_tc_0_mV": np.asarray(obs_hist["soplata_tc"]["v_tc_0_mV"]),
        "tc_rate_hz": np.asarray(obs_hist["soplata_tc"]["tc_rate_hz"]),
        "h_e_mV": np.asarray(obs_hist["cortical_nmm"]["h_e_mV"]),
        "cort_rate_hz": np.asarray(obs_hist["cortical_nmm"]["cort_rate_hz"]),
        "eeg_v": np.asarray(eeg_v),
        "eeg_phys_v": np.asarray(eeg_prov["physical_dipolar_V"]),
        "eeg_proxy_v": np.asarray(eeg_prov["neural_mass_dipole_proxy_V"]),
        "laminar_potential_units": csd_info["units"],
        "laminar_field_units": csd_info["field_units"],
        "laminar_csd_source_units": csd_info["csd_units"],
        "laminar_peak_abs_phi_V": float(np.max(np.abs(np.asarray(laminar_phi)))),
        "laminar_peak_abs_field_V_m": float(np.max(np.abs(np.asarray(laminar_field)))),
        "tc_net_current_max_abs_nA": float(np.max(np.abs(np.asarray(tc_dip["net_current_nA"])))),
    }


def estimate_var1_timescale(h_e_traj: np.ndarray, dt_s: float = 1e-3, ridge: float = 1e-4) -> float:
    """Estimate dominant linear-stability decay timescale tau (s) via ridge-regularized VAR(1)."""
    X = np.asarray(h_e_traj[:-1], dtype=np.float64)
    Y = np.asarray(h_e_traj[1:], dtype=np.float64)
    X0 = X - np.mean(X, axis=0, keepdims=True)
    Y0 = Y - np.mean(Y, axis=0, keepdims=True)
    XtX = X0.T @ X0 + ridge * np.eye(X0.shape[1])
    A = np.linalg.solve(XtX, X0.T @ Y0).T
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    rho = min(max(rho, 1e-6), 0.9999)
    return float(-dt_s / np.log(rho))


def summarize_epoch_biomarkers(sim: dict[str, Any], transient_ms: int = 500) -> dict[str, Any]:
    """Extract firing rate, spectral powers, PAC, inter-areal FEF-STG coupling, and stability timescale."""
    dt_s = 1e-3
    eeg = sim["eeg_v"][transient_ms:, 0]
    sw = jms.onesided_psd_and_bandpower(eeg, dt_s, 0.5, 4.0)
    al = jms.onesided_psd_and_bandpower(eeg, dt_s, 8.0, 13.0)
    ab = jms.onesided_psd_and_bandpower(eeg, dt_s, 8.0, 30.0)
    gm = jms.onesided_psd_and_bandpower(eeg, dt_s, 40.0, 100.0)
    tc_m = compute_peak_alpha_metrics(sim["v_tc_0_mV"], dt_s=dt_s, transient_s=transient_ms * 1e-3)
    pac = compute_tort_pac(eeg, dt_s=dt_s)

    # Inter-areal FEF (idx 1) <-> STG (idx 3) zero-lag & lagged correlation
    he = sim["h_e_mV"][transient_ms:]
    fef_stg_corr = float(np.corrcoef(he[:, 1], he[:, 3])[0, 1]) if np.std(he[:, 1]) > 1e-9 and np.std(he[:, 3]) > 1e-9 else 0.0
    tau_s = estimate_var1_timescale(he, dt_s=dt_s)

    return {
        "cort_rate_hz": float(np.mean(sim["cort_rate_hz"][transient_ms:])),
        "tc_rate_hz": float(np.mean(sim["tc_rate_hz"][transient_ms:])),
        "tc_alpha_peak_hz": float(tc_m["peak_hz"]),
        "tc_alpha_power": float(tc_m["alpha_power"]),
        "tc_alpha_frac": float(tc_m["alpha_frac"]),
        "eeg_slow_wave_power": float(sw["band_power"]),
        "eeg_alpha_power": float(al["band_power"]),
        "eeg_alpha_beta_power": float(ab["band_power"]),
        "eeg_gamma_power": float(gm["band_power"]),
        "parseval_rel_err": float(al["parseval_rel_err"]),
        "pac_mi": float(pac["mi"]),
        "pac_phase_label": str(pac["phase_label"]),
        "fef_stg_corr": fef_stg_corr,
        "var1_tau_s": tau_s,
    }


def compute_nhp_calibration_and_identifiability(
    cfg_base: MacaqueMultiscaleConfig,
    theta_nom: dict[str, float],
    *,
    n_macro_steps: int = 2000,
) -> dict[str, Any]:
    """Compute NHP1 local log-parameter sensitivity (whitened by 3-seed SD) and NHP2 benchmark check."""
    from dataclasses import replace as _dc_replace

    sim_aw = simulate_macaque_multiscale(cfg_base, n_macro_steps=n_macro_steps, fixed_ce_ug_ml=0.0, theta_override=theta_nom)
    bm_aw = summarize_epoch_biomarkers(sim_aw)

    # Nominal clamped effect-site concentrations (not real-time Schnider PK peaks)
    ce_nhp1 = 3.4
    ce_nhp2 = 2.6

    def _eval_cont(th: dict[str, float], ce_val: float) -> np.ndarray:
        sim_loc = simulate_macaque_multiscale(cfg_base, n_macro_steps=n_macro_steps, fixed_ce_ug_ml=ce_val, theta_override=th)
        bm_loc = summarize_epoch_biomarkers(sim_loc)
        tau_ratio = bm_loc["var1_tau_s"] / max(1e-6, bm_aw["var1_tau_s"])
        sw_ratio = bm_loc["eeg_slow_wave_power"] / max(1e-24, bm_aw["eeg_slow_wave_power"])
        return np.array(
            [
                bm_loc["cort_rate_hz"],
                tau_ratio,
                np.log10(max(1e-6, sw_ratio)),
            ],
            dtype=np.float64,
        )

    y_nhp1 = _eval_cont(theta_nom, ce_nhp1)

    # 3-seed uncertainty for out-of-protocol NHP2 literature-benchmark comparison (Q1, Q5)
    nhp2_seeds = (42, 43, 44)
    nhp2_vecs = []
    for s in nhp2_seeds:
        cfg_s = _dc_replace(cfg_base, seed=s)
        sim_aw_s = simulate_macaque_multiscale(cfg_s, n_macro_steps=n_macro_steps, fixed_ce_ug_ml=0.0, theta_override=theta_nom)
        bm_aw_s = summarize_epoch_biomarkers(sim_aw_s)
        sim_n2_s = simulate_macaque_multiscale(cfg_s, n_macro_steps=n_macro_steps, fixed_ce_ug_ml=ce_nhp2, theta_override=theta_nom)
        bm_n2_s = summarize_epoch_biomarkers(sim_n2_s)
        nhp2_vecs.append(
            [
                bm_n2_s["cort_rate_hz"],
                bm_n2_s["var1_tau_s"] / max(1e-6, bm_aw_s["var1_tau_s"]),
                float(np.log10(max(1e-6, bm_n2_s["eeg_slow_wave_power"] / max(1e-24, bm_aw_s["eeg_slow_wave_power"])))),
                bm_n2_s["tc_alpha_peak_hz"],
            ]
        )
    nhp2_arr = np.asarray(nhp2_vecs, dtype=np.float64)
    nhp2_mean = np.mean(nhp2_arr, axis=0)
    nhp2_sd = np.std(nhp2_arr, axis=0, ddof=1)

    # Whitened 3 x 4 log-parameter Jacobian J_w[i, j] = (d y_i / sd_i) / d(log theta_j)
    # Excludes quantized FFT peak bin; no observation-noise covariance is fit, so no CRLB SEs are claimed.
    sd_w = np.maximum(nhp2_sd[:3], 1e-4)
    keys = ("ec50_ug_ml", "tc_to_cort_gain", "cort_to_tc_gain", "nmm_lambda_max_add")
    eps_rel = 0.05
    J_w = np.zeros((3, 4), dtype=np.float64)
    for j, k in enumerate(keys):
        th_p = dict(theta_nom)
        th_p[k] = theta_nom[k] * (1.0 + eps_rel)
        J_w[:, j] = ((_eval_cont(th_p, ce_nhp1) - y_nhp1) / sd_w) / eps_rel

    svals = np.linalg.svd(J_w, compute_uv=False)
    cond_j = float(svals[0] / max(1e-12, svals[-1]))

    nhp2_benchmark_comparison = {
        "cort_rate_hz": {
            "predicted_mean": float(nhp2_mean[0]),
            "predicted_sd_3seed": float(nhp2_sd[0]),
            "observed_target": 1.0,
            "target_provenance": "Xiong 2024 cohort LOC ~1.0 Hz (not NHP2-specific; awake model 3.98 vs 6-8 Hz)",
            "signed_error": float(nhp2_mean[0] - 1.0),
            "rel_error_pct": float(100.0 * (nhp2_mean[0] - 1.0) / 1.0),
        },
        "var1_tau_ratio": {
            "predicted_mean": float(nhp2_mean[1]),
            "predicted_sd_3seed": float(nhp2_sd[1]),
            "observed_target": 2.0,
            "target_provenance": "Eisen 2024 DeLASE unconscious/awake ~2.0x (NHP2 p<0.001)",
            "signed_error": float(nhp2_mean[1] - 2.0),
            "rel_error_pct": float(100.0 * (nhp2_mean[1] - 2.0) / 2.0),
        },
        "log10_sw_ratio": {
            "predicted_mean": float(nhp2_mean[2]),
            "predicted_sd_3seed": float(nhp2_sd[2]),
            "observed_target": None,
            "target_provenance": "Xiong 2024 qualitative slow (~1 Hz) increase >0 (numeric ratio unpublished)",
            "signed_error": None,
            "rel_error_pct": None,
        },
        "tc_alpha_peak_hz": {
            "predicted_mean": float(nhp2_mean[3]),
            "predicted_sd_3seed": float(nhp2_sd[3]),
            "observed_target": None,
            "target_provenance": "Soplata/frontal 8-13 Hz alpha reference (no thalamic recordings in Xiong/Eisen 2024)",
            "signed_error": None,
            "rel_error_pct": None,
        },
        "parameter_uncertainty_note": (
            f"Whitened 3x4 log-parameter sensitivity at C_e=3.4 ug/mL has cond(J_w)={cond_j:.1f} "
            "(rank <= 3 for 4 parameters); no observation-noise covariance was fit, so parameter SEs are not reported."
        ),
    }

    return {
        "epistemic_classification": {
            "architecture": "exploratory_mechanistic_reconstruction",
            "nhp1_evaluation": "nominal_parameter_local_sensitivity_not_optimized_fit",
            "nhp2_evaluation": "out_of_protocol_literature_benchmark_check_not_raw_data_validation",
        },
        "theta_keys": list(keys),
        "theta_nominal": theta_nom,
        "awake_biomarkers": bm_aw,
        "nhp1_loc_vector": y_nhp1.tolist(),
        "nhp1_targets": [1.0, 2.0, None],
        "nhp2_heldout_ce_ug_ml": ce_nhp2,
        "nhp2_heldout_vector": nhp2_mean[:3].tolist(),
        "nhp2_benchmark_comparison": nhp2_benchmark_comparison,
        "whitened_log_jacobian": J_w.tolist(),
        "singular_values": svals.tolist(),
        "cond_j_whitened": cond_j,
    }
