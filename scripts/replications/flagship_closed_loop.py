"""Flagship closed-loop source-to-field, identifiability, and inverse-recovery benchmark.

Composes all four JaxFNE architecture equations in a single differentiable graph:
  1. M(z) dz/dt = F(z, u, phi; theta)   [AdEx2Comp + endogenous ephaptic return]
  2. s = C(z, dz/dt, u; theta)          [KCL-conserved axial/transmembrane dipoles]
  3. L_sigma phi = s                    [1D layered-conductivity Poisson PDE]
  4. y = H(z, phi) + eps                [Sparse noisy extracellular electrode contacts]

Demonstrates:
  - Exact coupled temporal AD vs central finite differences across all 5 parameters.
  - Scale degeneracy (s, sigma) -> (c*s, c*sigma) under single-condition LFP observation.
  - Degeneracy resolution via a known calibrated current perturbation (Protocol 2),
    quantified by the noise-whitened Fisher information I = J_w^T J_w singular spectrum.
  - Inverse recovery from noisy sparse LFP alone (no latent states, no LFP-derived CSD).
  - Generalization to held-out stimulation and held-out electrodes, plus mechanistic
    discrimination against scale-degenerate, ephaptic-ablated (alpha=0), compartmental
    decoupling (g_c=0), and matched isopotential (g_c -> inf) models.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import jaxfne  # noqa: E402

assert "site-packages" not in jaxfne.__file__, "P-025: jaxfne must import from repo root"

from jaxfne.analysis.fisher_design import fisher_report, protocol_gain  # noqa: E402
from jaxfne.emitters_adex2comp import (  # noqa: E402
    make_adex2comp_explicit_params,
    simulate_adex2comp_hdp_registered,
)
from jaxfne.fields.solvers import experimental_poisson_1d  # noqa: E402
from jaxfne.hdp_rules_ephaptic import (  # noqa: E402
    EPHAPTIC_RULE_NAME,
    ephaptic_kernel,
    ephaptic_rule_params,
)

PARAM_NAMES = ("I_drive", "sigma_0", "r_sigma", "g_c", "alpha")
THETA_TRUE = np.array([120.0, 0.30, 2.0, 15.0, 0.032], dtype=np.float64)
THETA_INIT = np.array([180.0, 0.45, 2.7, 9.75, 0.016], dtype=np.float64)

N_NEURONS = 16
N_STEPS = 200
DT_MS = 0.2
N_BINS = 21
DX_MM = 0.1
TRAIN_ELEC = np.array([2, 4, 6, 9, 12, 15, 17, 19], dtype=np.int32)
HELDOUT_ELEC = np.array([3, 7, 13, 16], dtype=np.int32)

DEFAULT_OUT_JSON = (
    _REPO_ROOT
    / "artifacts"
    / "runs"
    / "benchmark"
    / "foundational_replications"
    / "flagship_closed_loop.json"
)


def _build_circuit_static() -> dict[str, Any]:
    """Construct static circuit geometry, incidence matrix, and stimulation waveforms."""
    labels = ["E"] * N_NEURONS
    p_base = make_adex2comp_explicit_params(
        labels,
        Cs_pF=np.full(N_NEURONS, 100.0),
        Cd_pF=np.full(N_NEURONS, 100.0),
        gLs_nS=np.full(N_NEURONS, 5.0),
        gLd_nS=np.full(N_NEURONS, 5.0),
        gc_nS=np.full(N_NEURONS, float(THETA_TRUE[3])),
        ELs_mV=np.full(N_NEURONS, -65.0),
        ELd_mV=np.full(N_NEURONS, -65.0),
        overrides={
            "E": {
                "VT_mV": -45.0,
                "Delta_mV": 2.0,
                "a_nS": 2.0,
                "b_pA": 0.0,
                "tauw_ms": 100.0,
            }
        },
    )

    # 3D cell positions (um): two interleaved groups within 150 um for ephaptic coupling
    rng = np.random.default_rng(20261210)
    pos = np.zeros((N_NEURONS, 3), dtype=np.float64)
    pos[:, 0] = rng.uniform(-80.0, 80.0, size=N_NEURONS)
    pos[:, 1] = rng.uniform(-80.0, 80.0, size=N_NEURONS)
    z_dend_idx = np.array([3, 4, 5, 6, 3, 5, 4, 6, 4, 5, 6, 7, 3, 5, 6, 7], dtype=np.int32)
    z_soma_idx = np.array([12, 13, 14, 15, 13, 14, 15, 12, 13, 14, 15, 16, 12, 14, 15, 16], dtype=np.int32)
    pos[:, 2] = z_soma_idx * (DX_MM * 1000.0)
    kernel = ephaptic_kernel(pos, sigma=250.0, cutoff=600.0, normalize="row")

    # Conservative dipolar incidence matrix B in R^{N_BINS x N_NEURONS}, 1^T B = 0
    B = np.zeros((N_BINS, N_NEURONS), dtype=np.float64)
    for k in range(N_NEURONS):
        B[z_dend_idx[k], k] += 1.0
        B[z_soma_idx[k], k] -= 1.0
    assert np.allclose(B.sum(axis=0), 0.0)

    t_ms = np.arange(N_STEPS, dtype=np.float64) * DT_MS

    # Protocol 1 (baseline): smooth oscillatory drive on neurons 0..7 only
    w_base = np.where(
        (t_ms >= 2.0) & (t_ms <= 38.0),
        0.5 * (1.0 - np.cos(2.0 * np.pi * (t_ms - 2.0) / 18.0)) + 0.35 * np.sin(2.0 * np.pi * (t_ms - 2.0) / 36.0),
        0.0,
    )
    stim_base = np.zeros((N_STEPS, N_NEURONS), dtype=np.float64)
    stim_base[:, :8] = w_base[:, None]

    # Protocol 2 (calibrated perturbation): known 60 pA step-pulse on neurons 4..11
    w_cal = np.where(
        (t_ms >= 4.0) & (t_ms <= 34.0),
        np.sin(np.pi * (t_ms - 4.0) / 30.0) ** 2,
        0.0,
    )
    cal_drive = np.zeros((N_STEPS, N_NEURONS), dtype=np.float64)
    cal_drive[:, 4:12] = 60.0 * w_cal[:, None]

    # Protocol 3 (held-out test): higher-frequency biphasic drive across all 16 neurons + known 45 pA offset
    w_hold = np.where(
        (t_ms >= 2.0) & (t_ms <= 38.0),
        np.sin(2.0 * np.pi * (t_ms - 2.0) / 12.0) * np.sin(np.pi * (t_ms - 2.0) / 36.0),
        0.0,
    )
    stim_hold = np.zeros((N_NEURONS,), dtype=np.float64)
    stim_hold[:8] = 1.0
    stim_hold[8:] = -0.6
    stim_hold_tx = w_hold[:, None] * stim_hold[None, :]
    hold_cal_tx = np.where((t_ms >= 6.0) & (t_ms <= 26.0), 45.0, 0.0)[:, None] * np.ones((1, N_NEURONS))

    return {
        "p_base": p_base,
        "kernel": kernel,
        "B_jnp": jnp.asarray(B, dtype=jnp.float64),
        "stim_base_jnp": jnp.asarray(stim_base, dtype=jnp.float64),
        "cal_drive_jnp": jnp.asarray(cal_drive, dtype=jnp.float64),
        "stim_hold_jnp": jnp.asarray(stim_hold_tx, dtype=jnp.float64),
        "hold_cal_jnp": jnp.asarray(hold_cal_tx, dtype=jnp.float64),
        "t_ms": t_ms,
        "z_mm": np.arange(N_BINS, dtype=np.float64) * DX_MM,
    }


def _forward_trial(
    theta: jax.Array,
    static: dict[str, Any],
    stim_unit: jax.Array,
    cal_pA: jax.Array,
    *,
    isopotential: bool = False,
) -> dict[str, jax.Array]:
    """Run one coupled source-to-field trial for theta = [I_drive, sigma_0, r_sigma, g_c, alpha]."""
    I_drive, sigma_0, r_sigma, g_c, alpha = theta[0], theta[1], theta[2], theta[3], theta[4]
    p_base = static["p_base"]
    if isopotential:
        # Matched isopotential regime: g_c -> 1e4 nS with consistent C_eff = Cs + Cd, gL_eff = gLs + gLd
        p_eff = p_base._replace(gc_nS=jnp.full((N_NEURONS,), 1.0e4, dtype=jnp.float64))
    else:
        p_eff = p_base._replace(gc_nS=jnp.full((N_NEURONS,), g_c, dtype=jnp.float64))

    rule_params = ephaptic_rule_params(static["kernel"], alpha=alpha, v_rest=-65.0)
    I_ext_d = I_drive * stim_unit + cal_pA
    sim = simulate_adex2comp_hdp_registered(
        p_eff,
        n_steps=N_STEPS,
        dt_ms=DT_MS,
        decay="exp",
        I_ext_d_pA=I_ext_d,
        record_v=True,
        hdp_rule=EPHAPTIC_RULE_NAME,
        hdp_rule_params=rule_params,
        record_w_trace=False,
    )
    I_ax = sim["I_ax_solved_pA"]  # (T, N_NEURONS)
    # Scale current sources by 1e-3 (pA -> nA-proxy scale) for O(1) mV-scale proxy potential
    S_tx = jnp.matmul(I_ax * 1.0e-3, static["B_jnp"].T, precision=jax.lax.Precision.HIGHEST)

    idx_layer = jnp.arange(N_BINS - 1)
    sigma_face = jnp.where(idx_layer < 10, sigma_0, sigma_0 * r_sigma)

    def _solve_step(s_t: jax.Array) -> jax.Array:
        phi_t, _, _ = experimental_poisson_1d(s_t, sigma_face, DX_MM, precision="float64")
        return phi_t

    phi_tx = jax.vmap(_solve_step)(S_tx)
    return {
        "phi_tx": phi_tx,
        "S_tx": S_tx,
        "I_ax": I_ax,
        "V_s": sim["V_s_mV"],
        "V_d": sim["V_d_mV"],
    }


def _nrmse(pred: np.ndarray, target: np.ndarray) -> float:
    denom = float(np.std(target))
    return float(np.sqrt(np.mean((pred - target) ** 2)) / max(denom, 1e-12))


def _fit_lbfgs(
    loss_and_grad_fn,
    eta_init: np.ndarray,
    bounds: list[tuple[float, float]],
) -> tuple[np.ndarray, list[float]]:
    history: list[float] = []

    def _obj(eta_np: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = loss_and_grad_fn(jnp.asarray(eta_np, dtype=jnp.float64))
        v_f = float(val)
        history.append(v_f)
        return v_f, np.asarray(grad, dtype=np.float64)

    res = minimize(
        _obj,
        eta_init.copy(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 150},
    )
    return np.asarray(res.x, dtype=np.float64), history


def run_flagship_experiment(out_json: Path | None = DEFAULT_OUT_JSON) -> dict[str, Any]:
    """Execute the full closed-loop forward, AD, identifiability, inverse & generalization study."""
    t0 = time.perf_counter()
    with jax.enable_x64():
        static = _build_circuit_static()
        theta_true_j = jnp.asarray(THETA_TRUE, dtype=jnp.float64)
        eta_true = np.log(THETA_TRUE)
        eta_init = np.log(THETA_INIT)

        train_idx = jnp.asarray(TRAIN_ELEC, dtype=jnp.int32)
        held_idx = jnp.asarray(HELDOUT_ELEC, dtype=jnp.int32)

        @jax.jit
        def obs_base(eta: jax.Array) -> jax.Array:
            tr = _forward_trial(
                jnp.exp(eta), static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"])
            )
            return tr["phi_tx"][:, train_idx].reshape(-1)

        @jax.jit
        def obs_pert(eta: jax.Array) -> jax.Array:
            tr = _forward_trial(
                jnp.exp(eta), static, static["stim_base_jnp"], static["cal_drive_jnp"]
            )
            return tr["phi_tx"][:, train_idx].reshape(-1)

        @jax.jit
        def obs_hold_all(eta: jax.Array) -> tuple[jax.Array, jax.Array]:
            tr = _forward_trial(
                jnp.exp(eta), static, static["stim_hold_jnp"], static["hold_cal_jnp"]
            )
            return tr["phi_tx"][:, train_idx].reshape(-1), tr["phi_tx"][:, held_idx].reshape(-1)

        # 1. Ground-truth forward trials + conservation + noisy electrode observations
        tr_base_true = _forward_trial(
            theta_true_j, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"])
        )
        tr_pert_true = _forward_trial(
            theta_true_j, static, static["stim_base_jnp"], static["cal_drive_jnp"]
        )
        y_hold_train_true, y_hold_elec_true = obs_hold_all(jnp.asarray(eta_true))
        y_hold_train_np = np.asarray(y_hold_train_true)
        y_hold_elec_np = np.asarray(y_hold_elec_true)

        kcl_max_source_sum = float(jnp.max(jnp.abs(jnp.sum(tr_base_true["S_tx"], axis=1))))
        y_base_clean = np.asarray(tr_base_true["phi_tx"][:, train_idx]).reshape(-1)
        y_pert_clean = np.asarray(tr_pert_true["phi_tx"][:, train_idx]).reshape(-1)

        sigma_eps = 0.02 * float(np.std(y_base_clean))
        if not (math.isfinite(sigma_eps) and sigma_eps > 0.0):
            raise ValueError(
                f"Observation noise scale sigma_eps must be finite and > 0; got {sigma_eps!r}"
            )
        rng = np.random.default_rng(42)
        y_base_obs = y_base_clean + rng.normal(0.0, sigma_eps, size=y_base_clean.shape)
        y_pert_obs = y_pert_clean + rng.normal(0.0, sigma_eps, size=y_pert_clean.shape)

        # Forward ablations on Protocol 1 for Fig. 12A
        theta_noeph = theta_true_j.at[4].set(0.0)
        theta_decoupled = theta_true_j.at[3].set(0.0)
        tr_noeph = _forward_trial(
            theta_noeph, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"])
        )
        tr_decoupled = _forward_trial(
            theta_decoupled, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"])
        )
        tr_isopot = _forward_trial(
            theta_true_j,
            static,
            static["stim_base_jnp"],
            jnp.zeros_like(static["cal_drive_jnp"]),
            isopotential=True,
        )

        # 2. Coupled temporal AD vs central FD across all 5 log-parameters
        def scalar_loss_base(eta: jax.Array) -> jax.Array:
            pred = obs_base(eta)
            return 0.5 * jnp.mean((pred - jnp.asarray(y_base_obs)) ** 2)

        g_ad = np.asarray(jax.grad(scalar_loss_base)(jnp.asarray(eta_init)))
        eps_fd = 1e-6
        g_fd = np.zeros(5, dtype=np.float64)
        for j in range(5):
            ep = eta_init.copy()
            em = eta_init.copy()
            ep[j] += eps_fd
            em[j] -= eps_fd
            g_fd[j] = (
                float(scalar_loss_base(jnp.asarray(ep))) - float(scalar_loss_base(jnp.asarray(em)))
            ) / (2.0 * eps_fd)
        ad_fd_rel_err = np.abs(g_ad - g_fd) / np.maximum(np.abs(g_fd), 1e-12)

        # 3. Noise-whitened Jacobian & Fisher information identifiability analysis
        rep_base = fisher_report([obs_base], eta_true, noise_sigma=sigma_eps)
        rep_multi = fisher_report([obs_base, obs_pert], eta_true, noise_sigma=sigma_eps)
        gain_multi = protocol_gain(rep_base, rep_multi)

        _, _, vh_base = np.linalg.svd(rep_base.jacobian, full_matrices=False)
        sv_base = rep_base.singular_values
        sv_multi = rep_multi.singular_values

        # Pure feedforward (alpha=0) single-condition Jacobian for exact (s, sigma) null mode
        eta_ff = eta_true.copy()
        eta_ff[4] = np.log(1e-12)
        rep_ff = fisher_report(
            [lambda e4: obs_base(jnp.concatenate([e4, jnp.array([eta_ff[4]], dtype=e4.dtype)]))],
            eta_ff[:4],
            noise_sigma=sigma_eps,
        )
        sv_ff = rep_ff.singular_values
        _, _, vh_ff = np.linalg.svd(rep_ff.jacobian, full_matrices=False)
        e_scale_5 = np.array([1.0, 1.0, 0.0, 0.0, 0.0]) / np.sqrt(2.0)
        e_scale_4 = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2.0)
        null_align_base = float(np.abs(np.dot(vh_base[-1], e_scale_5)))
        null_align_ff = float(np.abs(np.dot(vh_ff[-1], e_scale_4)))

        cond_base = float(rep_base.condition)
        cond_multi = float(rep_multi.condition)

        # 4. Inverse recovery from noisy LFP alone (4 models)
        y_base_obs_j = jnp.asarray(y_base_obs)
        y_pert_obs_j = jnp.asarray(y_pert_obs)
        bounds_5 = [
            (np.log(20.0), np.log(500.0)),
            (np.log(0.05), np.log(2.0)),
            (np.log(0.5), np.log(8.0)),
            (np.log(1.0), np.log(100.0)),
            (np.log(0.001), np.log(0.048)),
        ]

        @jax.jit
        def loss_proto1(eta: jax.Array) -> tuple[jax.Array, jax.Array]:
            def _f(e):
                r = (obs_base(e) - y_base_obs_j) / sigma_eps
                return 0.5 * jnp.mean(r ** 2)

            return jax.value_and_grad(_f)(eta)

        @jax.jit
        def loss_proto2(eta: jax.Array) -> tuple[jax.Array, jax.Array]:
            def _f(e):
                r1 = (obs_base(e) - y_base_obs_j) / sigma_eps
                r2 = (obs_pert(e) - y_pert_obs_j) / sigma_eps
                return 0.5 * (jnp.mean(r1 ** 2) + jnp.mean(r2 ** 2))

            return jax.value_and_grad(_f)(eta)

        @jax.jit
        def loss_proto2_noeph(eta4: jax.Array) -> tuple[jax.Array, jax.Array]:
            def _f(e4):
                theta5 = jnp.concatenate([jnp.exp(e4), jnp.array([0.0], dtype=jnp.float64)])
                tr1 = _forward_trial(
                    theta5, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"])
                )
                tr2 = _forward_trial(
                    theta5, static, static["stim_base_jnp"], static["cal_drive_jnp"]
                )
                r1 = (tr1["phi_tx"][:, train_idx].reshape(-1) - y_base_obs_j) / sigma_eps
                r2 = (tr2["phi_tx"][:, train_idx].reshape(-1) - y_pert_obs_j) / sigma_eps
                return 0.5 * (jnp.mean(r1 ** 2) + jnp.mean(r2 ** 2))

            return jax.value_and_grad(_f)(eta4)

        eta_p1, _ = _fit_lbfgs(loss_proto1, eta_init, bounds_5)
        eta_p2, _ = _fit_lbfgs(loss_proto2, eta_init, bounds_5)
        eta_noeph4, _ = _fit_lbfgs(loss_proto2_noeph, eta_init[:4], bounds_5[:4])

        theta_p1 = np.exp(eta_p1)
        theta_p2 = np.exp(eta_p2)
        theta_noeph_fit = np.concatenate([np.exp(eta_noeph4), [0.0]])

        # 5. Held-out generalization & mechanistic discrimination
        def _eval_model(theta_np: np.ndarray, *, isopotential: bool = False) -> dict[str, Any]:
            th_j = jnp.asarray(theta_np, dtype=jnp.float64)
            y_b = np.asarray(
                _forward_trial(
                    th_j, static, static["stim_base_jnp"], jnp.zeros_like(static["cal_drive_jnp"]),
                    isopotential=isopotential,
                )["phi_tx"][:, train_idx]
            ).reshape(-1)
            y_p = np.asarray(
                _forward_trial(
                    th_j, static, static["stim_base_jnp"], static["cal_drive_jnp"],
                    isopotential=isopotential,
                )["phi_tx"][:, train_idx]
            ).reshape(-1)
            tr_h = _forward_trial(
                th_j, static, static["stim_hold_jnp"], static["hold_cal_jnp"],
                isopotential=isopotential,
            )
            y_ht = np.asarray(tr_h["phi_tx"][:, train_idx]).reshape(-1)
            y_he = np.asarray(tr_h["phi_tx"][:, held_idx]).reshape(-1)
            return {
                "theta": theta_np.tolist(),
                "param_rel_err_pct": (np.abs(theta_np - THETA_TRUE) / THETA_TRUE * 100.0).tolist(),
                "train_base_nrmse": _nrmse(y_b, y_base_clean),
                "train_pert_nrmse": _nrmse(y_p, y_pert_clean),
                "heldout_stim_train_elec_nrmse": _nrmse(y_ht, y_hold_train_np),
                "heldout_stim_heldout_elec_nrmse": _nrmse(y_he, y_hold_elec_np),
                "heldout_elec_pred": np.asarray(tr_h["phi_tx"][:, int(HELDOUT_ELEC[1])]).tolist(),
            }

        eval_p1 = _eval_model(theta_p1)
        eval_p2 = _eval_model(theta_p2)
        eval_noeph = _eval_model(theta_noeph_fit)
        eval_isopot = _eval_model(THETA_TRUE, isopotential=True)
        eval_decoupled = _eval_model(np.array([120.0, 0.30, 2.0, 0.0, 0.032], dtype=np.float64))

        # Depth profiles at peak time for Fig. 12A
        t_peak = int(np.argmax(np.max(np.abs(np.asarray(tr_base_true["phi_tx"])), axis=1)))
        isopot_v_diff = float(jnp.max(jnp.abs(tr_isopot["V_s"] - tr_isopot["V_d"])))

        result: dict[str, Any] = {
            "schema": "jaxfne.flagship_closed_loop.v1",
            "wall_s": round(time.perf_counter() - t0, 3),
            "param_names": list(PARAM_NAMES),
            "theta_true": THETA_TRUE.tolist(),
            "theta_init": THETA_INIT.tolist(),
            "sigma_eps_mV": sigma_eps,
            "kcl_max_source_sum": kcl_max_source_sum,
            "isopotential_max_vs_vd_diff_mV": isopot_v_diff,
            "ad_vs_fd_rel_err": ad_fd_rel_err.tolist(),
            "ad_vs_fd_max_rel_err": float(np.max(ad_fd_rel_err)),
            "identifiability": {
                "sv_single_condition": sv_base.tolist(),
                "sv_multi_condition": sv_multi.tolist(),
                "sv_feedforward_single": sv_ff.tolist(),
                "cond_single": cond_base,
                "cond_multi": cond_multi,
                "sv_min_gain": float(gain_multi["sv_min_gain"]),
                "null_align_single_scale": null_align_base,
                "null_align_ff_scale": null_align_ff,
            },
            "models": {
                "scale_degenerate_p1": eval_p1,
                "identified_p2": eval_p2,
                "ephaptic_ablated_p2": eval_noeph,
                "isopotential_reduction": eval_isopot,
                "compartmental_decoupled_gc0": eval_decoupled,
            },
            "profiles": {
                "t_ms": static["t_ms"].tolist(),
                "z_mm": static["z_mm"].tolist(),
                "t_peak_ms": float(static["t_ms"][t_peak]),
                "phi_true_depth": np.asarray(tr_base_true["phi_tx"][t_peak]).tolist(),
                "phi_noeph_depth": np.asarray(tr_noeph["phi_tx"][t_peak]).tolist(),
                "phi_isopot_depth": np.asarray(tr_isopot["phi_tx"][t_peak]).tolist(),
                "phi_decoupled_depth": np.asarray(tr_decoupled["phi_tx"][t_peak]).tolist(),
                "heldout_contact_z_mm": float(static["z_mm"][int(HELDOUT_ELEC[1])]),
                "heldout_true_trace": np.asarray(
                    _forward_trial(
                        theta_true_j, static, static["stim_hold_jnp"], static["hold_cal_jnp"]
                    )["phi_tx"][:, int(HELDOUT_ELEC[1])]
                ).tolist(),
            },
        }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    res = run_flagship_experiment(DEFAULT_OUT_JSON)
    p2 = res["models"]["identified_p2"]
    p1 = res["models"]["scale_degenerate_p1"]
    ne = res["models"]["ephaptic_ablated_p2"]
    print(f"Flagship closed-loop finished in {res['wall_s']}s")
    print(f"KCL max |sum s|: {res['kcl_max_source_sum']:.3e}")
    print(f"AD vs FD max rel err: {res['ad_vs_fd_max_rel_err']:.3e}")
    print(
        f"Identifiability: cond_single={res['identifiability']['cond_single']:.2f} -> "
        f"cond_multi={res['identifiability']['cond_multi']:.2f} "
        f"(sv_min gain={res['identifiability']['sv_min_gain']:.2f}x, "
        f"ff null align={res['identifiability']['null_align_ff_scale']:.4f})"
    )
    print(f"P1 param err %: {[round(x, 2) for x in p1['param_rel_err_pct']]}")
    print(f"P2 param err %: {[round(x, 2) for x in p2['param_rel_err_pct']]}")
    print(
        f"Held-out elec NRMSE: P2={p2['heldout_stim_heldout_elec_nrmse']:.4f}, "
        f"P1={p1['heldout_stim_heldout_elec_nrmse']:.4f}, "
        f"NoEph={ne['heldout_stim_heldout_elec_nrmse']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
