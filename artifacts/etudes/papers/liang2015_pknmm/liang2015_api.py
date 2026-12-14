"""JaxFNE replication of Liang et al. (2015) PK-NMM (PLOS ONE 10(12): e0145959).

Combines Schnider (1998) 3-compartment + effect-site pharmacokinetics (via
``jaxfne.multiscale.CompartmentPKParams`` / ``step_compartment_pk``) with the
reduced Steyn-Ross cortical NMM SDE (S1 File Eqs. 1-22, Euler-Maruyama dt=0.1 ms).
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

jax.config.update("jax_enable_x64", True)
jms = jtfne.multiscale


# Table 2 & Table 3 from Liang et al. (2015)
VOLUNTEERS: dict[int, dict[str, Any]] = {
    1: {"sex": "M", "age": 39, "weight": 98, "height": 191, "t_obj_s": 180, "t_loc_s": 283, "t_num_s": 435, "t_roc_s": 475},
    2: {"sex": "M", "age": 26, "weight": 78, "height": 179, "t_obj_s": 90, "t_loc_s": 357, "t_num_s": 639, "t_roc_s": 649},
    3: {"sex": "M", "age": 30, "weight": 120, "height": 198, "t_obj_s": 90, "t_loc_s": 421, "t_num_s": 792, "t_roc_s": 802},
    4: {"sex": "F", "age": 26, "weight": 81, "height": 178, "t_obj_s": 30, "t_loc_s": 454, "t_num_s": None, "t_roc_s": 650},
    5: {"sex": "M", "age": 37, "weight": 78, "height": 177, "t_obj_s": 120, "t_loc_s": 289, "t_num_s": 360, "t_roc_s": 380},
    6: {"sex": "M", "age": 27, "weight": 95, "height": 183, "t_obj_s": 180, "t_loc_s": 433, "t_num_s": None, "t_roc_s": 588},
    7: {"sex": "F", "age": 42, "weight": 68, "height": 165, "t_obj_s": 90, "t_loc_s": 202, "t_num_s": None, "t_roc_s": 545},
    8: {"sex": "M", "age": 36, "weight": 89, "height": 176, "t_obj_s": 30, "t_loc_s": 401, "t_num_s": 822, "t_roc_s": 832},
    9: {"sex": "F", "age": 35, "weight": 74, "height": 169, "t_obj_s": 90, "t_loc_s": 355, "t_num_s": 560, "t_roc_s": 570},
}


@dataclass(frozen=True)
class LiangConfig:
    dt_ms: float = 0.1
    sample_hz: float = 100.0
    lineage: str = "L0_smax11"  # "L0_smax11" (literal Table A 1.1) | "L0_smax10" (1.0)
    alpha_noise: float = 0.01
    k_e0_per_min: float = 0.456
    seed: int = 0


def schnider_subject_pk_params(
    *, sex: str, age: float, weight: float, height: float, k_e0_per_min: float = 0.456
) -> jms.CompartmentPKParams:
    """Build demographic Schnider (1998) 3-compartment PK params (volumes L, rates s^-1)."""
    if sex.upper() == "M":
        lbm = 1.1 * weight - 128.0 * (weight ** 2) / (height ** 2)
    else:
        lbm = 1.07 * weight - 148.0 * (weight ** 2) / (height ** 2)

    v1 = 4.27
    v2 = 18.9 - 0.391 * (age - 53.0)
    v3 = 238.0
    cl1 = 1.89 + 0.0456 * (weight - 77.0) - 0.0681 * (lbm - 59.0) + 0.0264 * (height - 177.0)
    cl2 = 1.29 - 0.024 * (age - 53.0)
    cl3 = 0.836

    # Convert clearances (L/min) -> rates (s^-1) via /60
    k10 = (cl1 / v1) / 60.0
    k12 = (cl2 / v1) / 60.0
    k13 = (cl3 / v1) / 60.0
    k21 = (cl2 / v2) / 60.0
    k31 = (cl3 / v3) / 60.0

    # step_compartment_pk integrates dC/dt with matrix A * C + u/V1 (u in mg/s, V1 in L -> mg/L = ug/mL)
    rate_mat = np.array(
        [
            [-(k10 + k12 + k13), k21 * (v2 / v1), k31 * (v3 / v1)],
            [k12 * (v1 / v2), -k21, 0.0],
            [k13 * (v1 / v3), 0.0, -k31],
        ],
        dtype=np.float64,
    )
    return jms.CompartmentPKParams(
        rate_matrix_per_s=jnp.asarray(rate_mat, dtype=jnp.float64),
        input_scale=1.0,
        k_e0_per_s=k_e0_per_min / 60.0,
        volumes_L=jnp.asarray([v1, v2, v3], dtype=jnp.float64),
    )


def simulate_subject_pk(
    *,
    sex: str,
    age: float,
    weight: float,
    height: float,
    t_loc_s: float,
    t_end_s: float,
    dt_s: float = 0.01,
    infusion_mg_per_min: float = 25.0,
    k_e0_per_min: float = 0.456,
) -> dict[str, np.ndarray]:
    """Simulate constant-rate induction (25 mg/min until t_loc_s) + passive recovery."""
    pk_p = schnider_subject_pk_params(sex=sex, age=age, weight=weight, height=height, k_e0_per_min=k_e0_per_min)
    n_steps = int(round(t_end_s / dt_s))
    t_s = np.arange(n_steps, dtype=np.float64) * dt_s
    u_mg_s = jnp.asarray(np.where(t_s <= t_loc_s, infusion_mg_per_min / 60.0, 0.0), dtype=jnp.float64)

    @jax.jit
    def _scan_pk(u_arr):
        def _step(st, u):
            nxt, ce = jms.step_compartment_pk(st, u, dt_s, pk_p)
            return nxt, ce

        _, ce_tr = jax.lax.scan(_step, jnp.zeros((4,), dtype=jnp.float64), u_arr)
        return ce_tr

    ce = np.asarray(_scan_pk(u_mg_s), dtype=np.float64)
    ce_max = max(1e-12, float(np.max(ce)))
    lam = 0.49 * (ce / ce_max) + 1.0
    return {"t_s": t_s, "c_eff": ce, "lambda_t": lam}


def _nmm_drift(he: jax.Array, hi: jax.Array, lam: jax.Array, s_max: float) -> tuple[jax.Array, jax.Array]:
    """Deterministic drift F1, F2 from S1 Eqs. (13)-(14) & Table A."""
    e_const = float(np.e)
    ge_fac = (0.18 * e_const) / 0.3  # G_e * e / gamma_e
    gi_fac = (0.37 * e_const) / 0.065  # G_i * e / gamma_i

    se = s_max / (1.0 + jnp.exp(-0.28 * (he + 60.0)))
    si = s_max / (1.0 + jnp.exp(-0.14 * (hi + 60.0)))

    psi_ee = (45.0 - he) / 115.0
    psi_ei = (45.0 - hi) / 115.0
    psi_ie = (-90.0 - he) / 20.0
    psi_ii = (-90.0 - hi) / 20.0

    # N_ee^a + N_ee^b = 4000 + 3034 = 7034; N_ei^a + N_ei^b = 2000 + 3034 = 5034
    f1 = (
        -70.0
        - he
        + psi_ee * (7034.0 * se + 1.1) * ge_fac
        + lam * psi_ie * (536.0 * si + 1.6) * gi_fac
    ) / 40.0
    f2 = (
        -70.0
        - hi
        + psi_ei * (5034.0 * se + 1.6) * ge_fac
        + lam * psi_ii * (536.0 * si + 1.1) * gi_fac
    ) / 40.0
    return f1, f2


def solve_steady_states(lam_arr: np.ndarray, s_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous deterministic fixed points (h_e^0(t), h_i^0(t)) via damped Newton."""
    lam_j = jnp.asarray(lam_arr, dtype=jnp.float64)

    def _solve_one(lam):
        def _body(_, state):
            he, hi = state
            f1, f2 = _nmm_drift(he, hi, lam, s_max)
            eps = 1e-6
            f1_e, f2_e = _nmm_drift(he + eps, hi, lam, s_max)
            f1_i, f2_i = _nmm_drift(he, hi + eps, lam, s_max)
            j11 = (f1_e - f1) / eps
            j21 = (f2_e - f2) / eps
            j12 = (f1_i - f1) / eps
            j22 = (f2_i - f2) / eps
            det = j11 * j22 - j12 * j21
            det_s = jnp.where(jnp.abs(det) < 1e-12, 1e-12, det)
            dhe = -(j22 * f1 - j12 * f2) / det_s
            dhi = -(-j21 * f1 + j11 * f2) / det_s
            return jnp.clip(he + 0.8 * dhe, -89.9, 44.9), jnp.clip(hi + 0.8 * dhi, -89.9, 44.9)

        return jax.lax.fori_loop(0, 40, _body, (jnp.array(-50.0, dtype=jnp.float64), jnp.array(-58.0, dtype=jnp.float64)))

    @jax.jit
    def _vmap_solve(l_arr):
        return jax.vmap(_solve_one)(l_arr)

    he0, hi0 = _vmap_solve(lam_j)
    return np.asarray(he0), np.asarray(hi0)


def simulate_liang_pknmm(cfg: LiangConfig, subject_id: int) -> dict[str, Any]:
    """Simulate full PK-NMM (S1 Eqs. 11-22) for a Table 2-3 volunteer."""
    sub = VOLUNTEERS[subject_id]
    t_end_s = float(sub["t_roc_s"]) + 20.0  # include recovery window past command time
    dt_s = 1.0 / cfg.sample_hz
    pk = simulate_subject_pk(
        sex=sub["sex"],
        age=sub["age"],
        weight=sub["weight"],
        height=sub["height"],
        t_loc_s=float(sub["t_loc_s"]),
        t_end_s=t_end_s,
        dt_s=dt_s,
        k_e0_per_min=cfg.k_e0_per_min,
    )
    s_max = 1.1 if cfg.lineage == "L0_smax11" else 1.0
    he0_tr, hi0_tr = solve_steady_states(pk["lambda_t"], s_max)

    n_samples = len(pk["t_s"])
    dt_ms = float(cfg.dt_ms)
    inner_steps = max(1, int(round((1000.0 / cfg.sample_hz) / dt_ms)))
    alpha_noise = float(cfg.alpha_noise)
    inv_sqrt_dt = float(1.0 / np.sqrt(dt_ms))
    e_const = float(np.e)
    ge_fac = (0.18 * e_const) / 0.3
    gi_fac = (0.37 * e_const) / 0.065
    sq_pee = float(np.sqrt(1.1))
    sq_pie = float(np.sqrt(1.6))
    sq_pei = float(np.sqrt(1.6))
    sq_pii = float(np.sqrt(1.1))

    def _outer_step(carry, inp):
        he, hi, key = carry
        lam = inp

        def _inner(c, _):
            h_e, h_i, k = c
            k, subk = jax.random.split(k)
            eta = jax.random.normal(subk, (4,), dtype=jnp.float64)
            f1, f2 = _nmm_drift(h_e, h_i, lam, s_max)
            psi_ee = (45.0 - h_e) / 115.0
            psi_ei = (45.0 - h_i) / 115.0
            psi_ie = (-90.0 - h_e) / 20.0
            psi_ii = (-90.0 - h_i) / 20.0
            gam_e = (alpha_noise / 40.0) * inv_sqrt_dt * (
                eta[0] * sq_pee * ge_fac * psi_ee + eta[1] * sq_pie * gi_fac * psi_ie * lam
            )
            gam_i = (alpha_noise / 40.0) * inv_sqrt_dt * (
                eta[2] * sq_pei * ge_fac * psi_ei + eta[3] * sq_pii * gi_fac * psi_ii * lam
            )
            he_n = jnp.clip(h_e + (f1 + gam_e) * dt_ms, -89.9, 44.9)
            hi_n = jnp.clip(h_i + (f2 + gam_i) * dt_ms, -89.9, 44.9)
            return (he_n, hi_n, k), None

        (he_end, hi_end, key_end), _ = jax.lax.scan(_inner, (he, hi, key), None, length=inner_steps)
        return (he_end, hi_end, key_end), (he_end, hi_end)

    @jax.jit
    def _run_nmm(he_init, hi_init, lam_j, k0):
        _, (he_s, hi_s) = jax.lax.scan(_outer_step, (he_init, hi_init, k0), lam_j)
        return he_s, hi_s

    he_trace, hi_trace = _run_nmm(
        jnp.array(he0_tr[0], dtype=jnp.float64),
        jnp.array(hi0_tr[0], dtype=jnp.float64),
        jnp.asarray(pk["lambda_t"], dtype=jnp.float64),
        jax.random.PRNGKey(cfg.seed + subject_id),
    )
    he_np = np.asarray(he_trace)
    hi_np = np.asarray(hi_trace)
    seeg = he_np - he0_tr
    return {
        "subject_id": subject_id,
        "subject": sub,
        "t_s": pk["t_s"],
        "c_eff": pk["c_eff"],
        "lambda_t": pk["lambda_t"],
        "he_0": he0_tr,
        "hi_0": hi0_tr,
        "he": he_np,
        "hi": hi_np,
        "seeg": seeg,
        "n_samples": n_samples,
    }


def simulate_liang_cohort_batch(cfg: LiangConfig, subject_ids: list[int] | None = None) -> dict[int, dict[str, Any]]:
    """Simulate all volunteers in one vmapped GPU launch (padded to max duration)."""
    sids = subject_ids if subject_ids is not None else sorted(VOLUNTEERS.keys())
    pks = {}
    he0s = {}
    hi0s = {}
    s_max = 1.1 if cfg.lineage == "L0_smax11" else 1.0
    dt_s = 1.0 / cfg.sample_hz
    max_len = 0
    for sid in sids:
        sub = VOLUNTEERS[sid]
        t_end_s = float(sub["t_roc_s"]) + 20.0
        pk = simulate_subject_pk(
            sex=sub["sex"], age=sub["age"], weight=sub["weight"], height=sub["height"],
            t_loc_s=float(sub["t_loc_s"]), t_end_s=t_end_s, dt_s=dt_s, k_e0_per_min=cfg.k_e0_per_min,
        )
        he0, hi0 = solve_steady_states(pk["lambda_t"], s_max)
        pks[sid] = pk
        he0s[sid] = he0
        hi0s[sid] = hi0
        max_len = max(max_len, len(pk["lambda_t"]))

    lam_mat = np.ones((len(sids), max_len), dtype=np.float64)
    he_init_vec = np.zeros((len(sids),), dtype=np.float64)
    hi_init_vec = np.zeros((len(sids),), dtype=np.float64)
    keys = []
    for i, sid in enumerate(sids):
        n = len(pks[sid]["lambda_t"])
        lam_mat[i, :n] = pks[sid]["lambda_t"]
        lam_mat[i, n:] = pks[sid]["lambda_t"][-1]
        he_init_vec[i] = he0s[sid][0]
        hi_init_vec[i] = hi0s[sid][0]
        keys.append(jax.random.PRNGKey(cfg.seed + sid))

    dt_ms = float(cfg.dt_ms)
    inner_steps = max(1, int(round((1000.0 / cfg.sample_hz) / dt_ms)))
    alpha_noise = float(cfg.alpha_noise)
    inv_sqrt_dt = float(1.0 / np.sqrt(dt_ms))
    e_const = float(np.e)
    ge_fac = (0.18 * e_const) / 0.3
    gi_fac = (0.37 * e_const) / 0.065
    sq_pee, sq_pie = float(np.sqrt(1.1)), float(np.sqrt(1.6))
    sq_pei, sq_pii = float(np.sqrt(1.6)), float(np.sqrt(1.1))

    def _run_one(he_init, hi_init, lam_seq, k0):
        def _outer(carry, lam):
            he, hi, key = carry

            def _inner(c, _):
                h_e, h_i, k = c
                k, subk = jax.random.split(k)
                eta = jax.random.normal(subk, (4,), dtype=jnp.float64)
                f1, f2 = _nmm_drift(h_e, h_i, lam, s_max)
                psi_ee = (45.0 - h_e) / 115.0
                psi_ei = (45.0 - h_i) / 115.0
                psi_ie = (-90.0 - h_e) / 20.0
                psi_ii = (-90.0 - h_i) / 20.0
                gam_e = (alpha_noise / 40.0) * inv_sqrt_dt * (
                    eta[0] * sq_pee * ge_fac * psi_ee + eta[1] * sq_pie * gi_fac * psi_ie * lam
                )
                gam_i = (alpha_noise / 40.0) * inv_sqrt_dt * (
                    eta[2] * sq_pei * ge_fac * psi_ei + eta[3] * sq_pii * gi_fac * psi_ii * lam
                )
                return (
                    jnp.clip(h_e + (f1 + gam_e) * dt_ms, -89.9, 44.9),
                    jnp.clip(h_i + (f2 + gam_i) * dt_ms, -89.9, 44.9),
                    k,
                ), None

            (he_e, hi_e, k_e), _ = jax.lax.scan(_inner, (he, hi, key), None, length=inner_steps)
            return (he_e, hi_e, k_e), (he_e, hi_e)

        _, (he_s, hi_s) = jax.lax.scan(_outer, (he_init, hi_init, k0), lam_seq)
        return he_s, hi_s

    @jax.jit
    def _vmap_cohort(he0_v, hi0_v, lam_m, k_v):
        return jax.vmap(_run_one)(he0_v, hi0_v, lam_m, k_v)

    he_all, hi_all = _vmap_cohort(
        jnp.asarray(he_init_vec, dtype=jnp.float64),
        jnp.asarray(hi_init_vec, dtype=jnp.float64),
        jnp.asarray(lam_mat, dtype=jnp.float64),
        jnp.stack(keys),
    )
    out = {}
    for i, sid in enumerate(sids):
        n = len(pks[sid]["lambda_t"])
        he_np = np.asarray(he_all[i, :n])
        hi_np = np.asarray(hi_all[i, :n])
        out[sid] = {
            "subject_id": sid,
            "subject": VOLUNTEERS[sid],
            "t_s": pks[sid]["t_s"],
            "c_eff": pks[sid]["c_eff"],
            "lambda_t": pks[sid]["lambda_t"],
            "he_0": he0s[sid],
            "hi_0": hi0s[sid],
            "he": he_np,
            "hi": hi_np,
            "seeg": he_np - he0s[sid],
            "n_samples": n,
        }
    return out


def permutation_entropy(x: np.ndarray, m: int = 6, tau: int = 1) -> float:
    """Normalized permutation entropy (Eqs. 5-6) in [0, 1]."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr) - (m - 1) * tau
    if n <= 0:
        return 0.0
    idx = np.arange(n)[:, None] + np.arange(m)[None, :] * tau
    patterns = np.argsort(arr[idx], axis=1, kind="mergesort")
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    p = counts / float(np.sum(counts))
    hp = -float(np.sum(p * np.log(p)))
    return hp / float(np.sum(np.log(np.arange(1, m + 1))))


def bispectral_sfs(x: np.ndarray, fs: float = 100.0, literal_eq9: bool = True) -> float:
    """Compute bispectral SynchFastSlow (Eq. 9) on an epoch (vectorized)."""
    arr = np.asarray(x, dtype=np.float64) - np.mean(x)
    n = len(arr)
    spec = np.fft.rfft(arr)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    idx_pos = np.where((freqs > 0.5) & (freqs <= 47.0))[0]
    if len(idx_pos) < 3:
        return 0.0
    f_max_idx = int(np.searchsorted(freqs, 47.0, side="right")) - 1
    f_40_idx = int(np.searchsorted(freqs, 40.0, side="left"))
    i1_grid, i2_grid = np.meshgrid(idx_pos, idx_pos, indexing="ij")
    i3_grid = i1_grid + i2_grid
    valid = (i2_grid > i1_grid) & (i3_grid <= f_max_idx)
    i1 = i1_grid[valid]
    i2 = i2_grid[valid]
    i3 = i3_grid[valid]
    b_vals = np.abs(spec[i1] * spec[i2] * np.conj(spec[i3]))
    sum_all = float(np.sum(b_vals))
    sum_fast = float(np.sum(b_vals[i3 >= f_40_idx]))
    if literal_eq9:
        return float(np.log10(max(1e-30, sum_all) / max(1e-30, sum_fast)))
    return float(np.log10(max(1e-30, sum_fast) / max(1e-30, sum_all)))


def sliding_pe_and_sfs(
    seeg: np.ndarray,
    fs: float = 100.0,
    win_s: float = 10.0,
    step_s: float = 2.5,
    bandpass_hz: tuple[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute sliding-window PE (m=6, tau=1) and SFS over 10 s windows (2.5 s step)."""
    sig = np.asarray(seeg, dtype=np.float64)
    if bandpass_hz is not None:
        from scipy.signal import butter, filtfilt

        b, a = butter(3, [bandpass_hz[0] / (0.5 * fs), bandpass_hz[1] / (0.5 * fs)], btype="band")
        sig = filtfilt(b, a, sig)
    w_n = int(round(win_s * fs))
    s_n = int(round(step_s * fs))
    t_centers = []
    pe_vals = []
    sfs_lit = []
    sfs_std = []
    for start in range(0, len(sig) - w_n + 1, s_n):
        ep = sig[start : start + w_n]
        t_centers.append((start + 0.5 * w_n) / fs)
        pe_vals.append(permutation_entropy(ep, m=6, tau=1))
        sfs_lit.append(bispectral_sfs(ep, fs=fs, literal_eq9=True))
        sfs_std.append(bispectral_sfs(ep, fs=fs, literal_eq9=False))
    return {
        "t_s": np.asarray(t_centers),
        "pe": np.asarray(pe_vals),
        "sfs_literal_eq9": np.asarray(sfs_lit),
        "sfs_standard_rampil": np.asarray(sfs_std),
    }
