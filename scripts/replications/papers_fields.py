"""Foundational extracellular field & ephaptic coupling replications R10-R13."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import jaxfne  # noqa: E402

assert "site-packages" not in jaxfne.__file__, "P-025: jaxfne must import from repo root"

from jaxfne.emitters_adex import make_adex_params, simulate_adex_hdp_registered  # noqa: E402
from jaxfne.fields.hagen2016_cells import hagen2016_cell  # noqa: E402
from jaxfne.fields.head import line_source_lfp  # noqa: E402
from jaxfne.fields.kernel_lfp import (  # noqa: E402
    coherence_limited_lfp_power,
    kernel_lfp,
    line_source_matrix,
    passive_membrane_currents,
    profile_cell,
)
from jaxfne import project_laminar_sources  # noqa: E402
from jaxfne.fields.solvers import experimental_poisson_1d  # noqa: E402
from jaxfne.hdp_rules_ephaptic import EPHAPTIC_RULE_NAME, ephaptic_kernel, ephaptic_rule_params  # noqa: E402

from .rubric import (  # noqa: E402
    ReplicationResult,
    RubricCheck,
    check_canonical_api,
    check_verification_integrity,
)


def _save_traces(trace_dir: Path | None, paper_id: str, **arrays: Any) -> None:
    if trace_dir is None:
        return
    trace_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(trace_dir / f"{paper_id}.npz", **arrays)


def _build_apical_cell(m_comp: int) -> Any:
    edges = np.linspace(790.0, 100.0, m_comp + 1)
    d = np.full(m_comp, 2.0)
    area = np.pi * d * np.abs(np.diff(edges))
    return profile_cell(
        soma_z_um=800.0,
        soma_diam_um=15.0,
        soma_length_um=20.0,
        branches=[{"edges_um": edges, "area_um2": area, "diam_um": d}],
    )


def run_r10_holt_koch_1999(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R10: Holt & Koch (1999) line-source extracellular potentials from passive cables."""
    t0 = time.perf_counter()
    # 1. Passive cable charge conservation & dipolar depth profile via kernel_lfp
    cell = _build_apical_cell(20)
    n_comp = cell.n_comp
    syn_w = np.zeros(n_comp, dtype=np.float64)
    syn_w[-1] = 1.0  # apical synaptic input
    _, i_m = passive_membrane_currents(
        cell, syn_w, tau_syn_ms=2.0, dt_ms=0.25, n_steps=100,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
    )
    # Exact transmembrane current conservation across all compartments at every step
    net_current_max = float(np.max(np.abs(np.sum(i_m, axis=1))))

    contacts = np.linspace(50.0, 950.0, 19)
    L_mat = line_source_matrix(
        cell, contacts, radii_um=np.full(len(contacts), 20.0), sigma_S_m=0.3, min_distance_um=10.0,
    )
    lfp_profile = L_mat @ i_m.T  # [n_contacts, n_steps]
    t_pk = int(np.argmax(np.max(np.abs(lfp_profile), axis=0)))
    prof_pk = lfp_profile[:, t_pk]
    dipole_reversal = float(prof_pk[0] * prof_pk[-1]) < 0.0

    # 2. Analytic line_source_lfp near-field & far-field 1/r^2 dipole decay
    with jax.enable_x64():
        src = jnp.asarray([[1.0]], jnp.float64)
        pos = jnp.asarray([[0.0, 0.0, 0.0]], jnp.float64)
        d_len = jnp.asarray([100.0], jnp.float64)
        z_far = jnp.asarray([1000.0, 2000.0, 4000.0], jnp.float64)
        phi_far = np.asarray(
            line_source_lfp(src, pos, z_far, d_len, min_distance=1.0, electrode_xy=(0.0, 0.0), conductivity=0.3)[0],
            dtype=np.float64,
        )
        # Far field dipole decays as 1/r^2 (phi(2000)/phi(4000) ~ 4.0)
        far_ratio = float(phi_far[1] / phi_far[2])

        # Conductivity scaling: sigma -> 2*sigma halves phi
        phi_2sig = np.asarray(
            line_source_lfp(src, pos, z_far, d_len, min_distance=1.0, electrode_xy=(0.0, 0.0), conductivity=0.6)[0],
            dtype=np.float64,
        )
        sig_scale_err = float(np.max(np.abs(phi_2sig - 0.5 * phi_far)))
        zero_lfp_max = float(jnp.max(jnp.abs(
            line_source_lfp(jnp.zeros((1, 1), jnp.float64), pos, z_far, d_len, min_distance=1.0, electrode_xy=(0.0, 0.0), conductivity=0.3)
        )))

    # Segment refinement convergence (10 -> 20 -> 40 compartments vs 160-comp reference)
    c_ref = _build_apical_cell(160)
    sw_ref = np.zeros(c_ref.n_comp)
    sw_ref[-1] = 1.0
    _, im_ref = passive_membrane_currents(
        c_ref, sw_ref, tau_syn_ms=2.0, dt_ms=0.25, n_steps=60,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
    )
    phi_ref = (line_source_matrix(c_ref, contacts, radii_um=np.full(len(contacts), 30.0), sigma_S_m=0.3, min_distance_um=10.0) @ im_ref.T)[:, 8]

    seg_errs = []
    for m_c in (15, 30, 60):
        cm = _build_apical_cell(m_c)
        sw_m = np.zeros(cm.n_comp)
        sw_m[-1] = 1.0
        _, im_m = passive_membrane_currents(
            cm, sw_m, tau_syn_ms=2.0, dt_ms=0.25, n_steps=60,
            cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
        )
        phi_m = (line_source_matrix(cm, contacts, radii_um=np.full(len(contacts), 30.0), sigma_S_m=0.3, min_distance_um=10.0) @ im_m.T)[:, 8]
        seg_errs.append(float(np.linalg.norm(phi_m - phi_ref) / np.linalg.norm(phi_ref)))
    seg_conv = seg_errs[0] > seg_errs[1] > seg_errs[2] and seg_errs[2] < 0.05

    # Determinism
    _, i_rep = passive_membrane_currents(
        cell, syn_w, tau_syn_ms=2.0, dt_ms=0.25, n_steps=100,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
    )
    det_diff = float(np.max(np.abs(i_rep - i_m)))

    _save_traces(
        trace_dir,
        "R10",
        contacts=contacts,
        prof_pk=prof_pk,
        lfp_profile=lfp_profile,
        seg_errs=np.asarray(seg_errs),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R10",
        title="Holt & Koch (1999) — Line-source extracellular potentials from neuronal currents",
        citation="Holt GR, Koch C (1999) J Comput Neurosci 6(2):169-184",
        question="Do compartmental transmembrane currents conserve charge and generate exact line-source dipolar potentials?",
        equations="sum_k I_m,k = 0;  phi(r) = (1 / 4 pi sigma) sum_k (I_k / L_k) ln((sqrt(h_k^2 + rho_k^2) - h_k) / ...)",
        parameters={"sigma_S_m": 0.3, "tau_syn_ms": 2.0, "rm_ohm_cm2": 20000.0},
        units={"I_m": "nA", "phi": "mV", "sigma": "S/m", "z": "um"},
        jaxfne_operators=["profile_cell", "passive_membrane_currents", "line_source_matrix", "line_source_lfp"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R10]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float64",
        seeds=[0],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "line_source_operators",
                profile_cell,
                passive_membrane_currents,
                line_source_matrix,
                line_source_lfp,
                criterion="canonical line_source_matrix + line_source_lfp",
            ),
        ],
        convergence_checks=[
            RubricCheck("segment_refinement_15_30_60", seg_conv, seg_errs, "err(15) > err(30) > err(60) & < 5%", "rel"),
        ],
        target_checks=[
            RubricCheck("charge_conservation", net_current_max < 1e-12, net_current_max, "max |sum I_m| < 1e-12", "nA"),
            RubricCheck("dipolar_sign_reversal", dipole_reversal, (float(prof_pk[0]), float(prof_pk[-1])), "opposite signs at soma vs apical", "mV"),
            RubricCheck("far_field_dipole_decay", 3.5 < far_ratio < 4.5, far_ratio, "phi(2000)/phi(4000) ~ 4.0", "ratio"),
        ],
        control_checks=[
            RubricCheck("pos_dipolar_field", dipole_reversal, float(np.max(np.abs(prof_pk))), "nonzero dipolar field", "mV", kind="positive"),
            RubricCheck("neg_zero_input_zero_lfp", zero_lfp_max == 0.0, zero_lfp_max, "0 mV at 0 drive", "mV", kind="negative"),
            RubricCheck("bnd_sigma_scaling_exact", sig_scale_err < 1e-14, sig_scale_err, "phi(2*sigma) == 0.5 * phi(sigma)", "mV", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "nA"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"net_current_max": net_current_max, "far_ratio": far_ratio, "seg_errs": seg_errs},
                "tests/test_foundational_replications.py::test_foundational_replication[R10]",
            ),
        ],
        metrics={"net_current_max": net_current_max, "far_ratio": far_ratio, "seg_errs": seg_errs},
    )


def run_r11_pettersen_2006(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R11: Pettersen et al. (2006) 1D laminar Poisson forward/iCSD & O(N) flux solver."""
    t0 = time.perf_counter()
    with jax.enable_x64():
        # 1. Analytic cosine eigenfunction benchmark & O(dx^2) grid convergence
        errs = []
        residuals = []
        phi_321 = None
        src_321 = None
        for n_pts in (41, 81, 161, 321):
            L = 2.0
            dx = L / n_pts
            z = (np.arange(n_pts) + 0.5) * dx
            k = np.pi / L
            # -d^2 phi / dz^2 = s / sigma -> for phi = cos(k z), s = sigma * k^2 * cos(k z)
            sigma = 0.3
            src = jnp.asarray(sigma * (k ** 2) * np.cos(k * z), jnp.float64)
            phi_ana = np.cos(k * z)
            phi_num, _, man = experimental_poisson_1d(src, sigma, dx, precision="float64")
            phi_np = np.asarray(phi_num, dtype=np.float64)
            errs.append(float(np.max(np.abs(phi_np - phi_ana))))
            residuals.append(float(man["residual_norm"]))
            if n_pts == 321:
                phi_321 = phi_np
                src_321 = np.asarray(src, dtype=np.float64)

        conv_ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
        o2_conv = all(r > 3.5 for r in conv_ratios) and errs[-1] < 1e-4

        # Discrete iCSD forward/inverse duality on interior of smooth N=321 profile
        dx_321 = 2.0 / 321
        icsd_num = -0.3 * np.diff(phi_321, 2) / (dx_321 ** 2)
        icsd_rel_err = float(np.max(np.abs(icsd_num - src_321[1:-1])) / np.max(np.abs(src_321[1:-1])))

        # 2. Heterogeneous layered conductivity flux continuity [sigma dphi/dz] = 0
        n_lay = 121
        dx_l = 1.0 / n_lay
        z_l = (np.arange(n_lay) + 0.5) * dx_l
        z_faces = 0.5 * (z_l[:-1] + z_l[1:])
        sigma_l = jnp.asarray(np.where(z_faces < 0.5, 0.2, 0.6), jnp.float64)
        src_dip = np.sin(2.0 * np.pi * z_l)
        src_dip -= np.mean(src_dip)
        phi_lay, _, man_lay = experimental_poisson_1d(jnp.asarray(src_dip, jnp.float64), sigma_l, dx_l, precision="float64")
        # Adjoint jax.grad parity vs finite difference
        def loss_fn(s):
            ph, _, _ = experimental_poisson_1d(s, sigma_l, dx_l, precision="float64")
            return jnp.sum(ph ** 2)
        s0 = jnp.asarray(src_dip, jnp.float64)
        g_ad = np.asarray(jax.grad(loss_fn)(s0), dtype=np.float64)
        eps = 1e-7
        d_vec = np.zeros_like(src_dip)
        d_vec[10] = 1.0
        fd_10 = float(loss_fn(s0 + eps * d_vec) - loss_fn(s0 - eps * d_vec)) / (2 * eps)
        grad_rel_err = abs(g_ad[10] - fd_10) / max(abs(fd_10), 1e-12)

        # Negative control: unbalanced monopole net source fails closed
        _, _, man_unbal = experimental_poisson_1d(jnp.ones((41,), jnp.float64), 0.3, 0.05, precision="float64")
        unbal_failed = man_unbal["convergence_status"] == "failed"

        # Boundary control: laminar projection linearity & shape via project_laminar_sources
        q_pos = jnp.asarray(np.random.default_rng(0).normal(size=(5, 24)), jnp.float64)
        pos_3d = jnp.asarray(np.column_stack([np.zeros(24), np.zeros(24), np.linspace(0.0, 1.0, 24)]), jnp.float64)
        lfp_proj = project_laminar_sources(q_pos, pos_3d, n_contacts=12)
        lfp_proj_2x = project_laminar_sources(2.0 * q_pos, pos_3d, n_contacts=12)
        proj_lin_err = float(jnp.max(jnp.abs(lfp_proj_2x.csd_proxy - 2.0 * lfp_proj.csd_proxy)))
        proj_ok = (
            lfp_proj.csd_proxy.shape == (5, 12)
            and bool(jnp.all(jnp.isfinite(lfp_proj.csd_proxy)))
            and proj_lin_err < 1e-10
            and bool(jnp.all(jnp.sum(jnp.abs(lfp_proj.kernel), axis=0) > 0.0))
            and float(jnp.max(jnp.abs(lfp_proj.csd_proxy))) > 0.0
        )

        # Determinism
        phi_rep, _, _ = experimental_poisson_1d(s0, sigma_l, dx_l, precision="float64")
        det_diff = float(np.max(np.abs(np.asarray(phi_rep) - np.asarray(phi_lay))))

    _save_traces(
        trace_dir,
        "R11",
        n_grid=np.asarray([41, 81, 161, 321]),
        errs=np.asarray(errs),
        phi_321=phi_321,
        src_321=src_321,
        phi_lay=np.asarray(phi_lay),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R11",
        title="Pettersen et al. (2006) — 1D laminar Poisson forward/iCSD & O(N) solver",
        citation="Pettersen KH, Devor A, Ulbert I, Dale AM, Einevoll GT (2006) J Neurosci Methods 154(1-2):116-133",
        question="Does the O(N) telescopic 1D Poisson solver achieve second-order accuracy, layered flux continuity, and exact AD gradients?",
        equations="-d/dz (sigma(z) dphi/dz) = C_m(z);  dphi/dz|_boundary = 0",
        parameters={"n_grid": [41, 81, 161, 321], "sigma_layers_S_m": [0.2, 0.6]},
        units={"phi": "mV", "sigma": "S/m", "z": "mm"},
        jaxfne_operators=["experimental_poisson_1d", "project_laminar_sources"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R11]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float64",
        seeds=[0],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "telescopic_poisson_1d",
                experimental_poisson_1d,
                project_laminar_sources,
                criterion="canonical experimental_poisson_1d + project_laminar_sources",
            ),
        ],
        convergence_checks=[
            RubricCheck("second_order_grid_convergence", o2_conv, conv_ratios, "~4x error drop per dx halving", "ratio"),
        ],
        target_checks=[
            RubricCheck("n321_analytic_accuracy", errs[-1] < 1e-4, errs[-1], "< 1e-4", "mV"),
            RubricCheck("icsd_forward_inverse_duality", icsd_rel_err < 1e-3, icsd_rel_err, "discrete iCSD rel err < 1e-3", "rel"),
            RubricCheck("layered_sigma_converged", man_lay["convergence_status"] == "converged" and man_lay["residual_norm"] < 1e-6, man_lay["residual_norm"], "convergence_status=='converged' & res < 1e-6"),
            RubricCheck("jax_grad_adjoint_parity", grad_rel_err < 1e-6, grad_rel_err, "AD vs FD rel err < 1e-6", "rel"),
        ],
        control_checks=[
            RubricCheck("pos_balanced_dipole_converges", man_lay["convergence_status"] == "converged", man_lay["convergence_status"], "converged", kind="positive"),
            RubricCheck("neg_unbalanced_monopole_fails_closed", unbal_failed, man_unbal["convergence_status"], "convergence_status == 'failed'", kind="negative"),
            RubricCheck("bnd_laminar_probe_linearity", proj_ok, proj_lin_err, "linear & finite (5, 12) CSD", "mV", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff < 1e-3, det_diff, "max |diff| < 1e-3 mV", "mV"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"errs": errs, "conv_ratios": conv_ratios, "grad_rel_err": grad_rel_err, "icsd_rel_err": icsd_rel_err},
                "tests/test_foundational_replications.py::test_foundational_replication[R11]",
            ),
        ],
        metrics={"errs": errs, "conv_ratios": conv_ratios, "grad_rel_err": grad_rel_err, "icsd_rel_err": icsd_rel_err},
    )


def run_r12_linden_2011(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R12: Lindén et al. (2011) spatial reach of LFP vs input correlation."""
    t0 = time.perf_counter()
    bounds = np.array([0.0, 100.0, 450.0, 650.0, 950.0, 1200.0])
    cell = hagen2016_cell("L5E", bounds, merge=2)
    contacts = np.linspace(50.0, 1150.0, 12)
    syn_w = np.zeros(cell.n_comp, dtype=np.float64)
    syn_w[-1] = 1.0  # apical tuft input

    radii_pop = np.array([50.0, 100.0, 200.0, 400.0, 800.0])

    def _lfp_reach_curve(n_cells: int, seed: int):
        rng = np.random.default_rng(seed)
        # Uniform disk positions up to R_max = 800 um
        u = rng.random(n_cells)
        theta = 2.0 * np.pi * rng.random(n_cells)
        r_dist = 800.0 * np.sqrt(u)
        pos_xy = np.column_stack([r_dist * np.cos(theta), r_dist * np.sin(theta)])

        # Build per-cell kernel [n_cells, n_contacts, K]
        # Each cell at distance r_i has line_source_matrix at lateral radius max(r_i, 15 um)
        _, i_m = passive_membrane_currents(
            cell, syn_w, tau_syn_ms=3.0, dt_ms=0.5, n_steps=40,
            cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
        )
        # Zero-mean stationary inputs [T, n_cells]: independent vs shared-drive correlated (c = 0.4)
        n_t = 128
        s_indep = rng.normal(0.0, 1.0, size=(n_t, n_cells))
        s_indep -= np.mean(s_indep, axis=0, keepdims=True)
        s_shared = rng.normal(0.0, 1.0, size=(n_t, 1))
        s_shared -= np.mean(s_shared, axis=0, keepdims=True)
        c_corr = 0.4
        s_corr = np.sqrt(c_corr) * s_shared + np.sqrt(1.0 - c_corr) * s_indep
        s_corr -= np.mean(s_corr, axis=0, keepdims=True)
        s_indep = s_indep.astype(np.float32)
        s_corr = s_corr.astype(np.float32)

        pwr_uncorr, pwr_corr, pwr_null_indep = [], [], []
        for r_lim in radii_pop:
            mask = r_dist <= r_lim
            idx = np.where(mask)[0]
            if idx.size == 0:
                pwr_uncorr.append(0.0)
                pwr_corr.append(0.0)
                pwr_null_indep.append(0.0)
                continue
            ker_list = []
            for ii in idx:
                L_i = line_source_matrix(
                    cell, contacts, radii_um=np.full(len(contacts), max(float(r_dist[ii]), 15.0)),
                    sigma_S_m=0.3, min_distance_um=15.0,
                )
                ker_list.append(L_i @ i_m.T)
            kernels_sub = jnp.asarray(np.stack(ker_list, axis=0), jnp.float32)
            spk_u = jnp.asarray(s_indep[:, idx], jnp.float32)
            spk_c = jnp.asarray(s_corr[:, idx], jnp.float32)
            pos_sub = pos_xy[idx]
            # Uncorrelated: zero-mean independent fluctuations, R_c = 0.1 um
            p_u = np.asarray(coherence_limited_lfp_power(spk_u, kernels_sub, pos_sub, coherence_radius_um=0.1))
            # Correlated: zero-mean correlated fluctuations (c=0.4), R_c = 1000 um
            p_c = np.asarray(coherence_limited_lfp_power(spk_c, kernels_sub, pos_sub, coherence_radius_um=1000.0))
            # Null-transient control: independent fluctuations at R_c = 1000 um (must show no O(N^2) transient blow-up)
            p_null = np.asarray(coherence_limited_lfp_power(spk_u, kernels_sub, pos_sub, coherence_radius_um=1000.0))
            # Total LFP power averaged across all 12 contacts (sum over non-DC frequencies)
            pwr_uncorr.append(float(np.mean(np.sum(p_u[1:], axis=0))))
            pwr_corr.append(float(np.mean(np.sum(p_c[1:], axis=0))))
            pwr_null_indep.append(float(np.mean(np.sum(p_null[1:], axis=0))))
        return np.asarray(pwr_uncorr), np.asarray(pwr_corr), np.asarray(pwr_null_indep)

    pu_150, pc_150, _ = _lfp_reach_curve(150, seed=1)
    pu_350, pc_350, pnull_350 = _lfp_reach_curve(350, seed=1)

    ratio_150 = float(pc_150[-1] / max(pu_150[-1], 1e-18))
    ratio_350 = float(pc_350[-1] / max(pu_350[-1], 1e-18))
    null_ratio = float(pnull_350[-1] / max(pu_350[-1], 1e-18))

    # Uncorrelated saturates faster than correlated: norm(R=200)/norm(R=800) is higher for uncorr
    sat_uncorr = float(pu_350[2] / max(pu_350[-1], 1e-18))
    sat_corr = float(pc_350[2] / max(pc_350[-1], 1e-18))
    reach_sep = sat_uncorr > sat_corr and ratio_350 > 5.0 and 0.5 < null_ratio < 2.0

    # Density convergence: correlated/uncorrelated ratio scales cleanly with N (ratio_350 > ratio_150 > 2.0)
    dens_conv = ratio_350 > ratio_150 > 2.0

    # Boundary control: full-coherence patch matches |rfft(kernel_lfp)|^2 directly
    rng_b = np.random.default_rng(7)
    pos_b = rng_b.uniform(-200.0, 200.0, size=(20, 2))
    spk_b = jnp.asarray(rng_b.poisson(0.2, size=(64, 20)), jnp.float32)
    _, i_m_b = passive_membrane_currents(
        cell, syn_w, tau_syn_ms=3.0, dt_ms=0.5, n_steps=20,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
    )
    L_b = line_source_matrix(cell, contacts, radii_um=np.full(len(contacts), 30.0), sigma_S_m=0.3, min_distance_um=15.0)
    ker_b = jnp.asarray(np.broadcast_to(L_b @ i_m_b.T, (20, len(contacts), 20)), jnp.float32)
    p_coh = np.asarray(coherence_limited_lfp_power(spk_b, ker_b, pos_b, coherence_radius_um=2000.0))
    lfp_dir = np.asarray(kernel_lfp(spk_b, ker_b))
    p_dir = np.abs(np.fft.rfft(lfp_dir, axis=0)) ** 2
    bnd_err = float(np.max(np.abs(p_coh - p_dir)) / max(np.max(p_dir), 1e-12))

    # Determinism
    pu_rep, _, _ = _lfp_reach_curve(150, seed=1)
    det_diff = float(np.max(np.abs(pu_rep - pu_150)))

    _save_traces(
        trace_dir,
        "R12",
        radii_pop=radii_pop,
        pwr_uncorr=pu_350,
        pwr_corr=pc_350,
        sat_uncorr=np.asarray([sat_uncorr]),
        sat_corr=np.asarray([sat_corr]),
        null_ratio=np.asarray([null_ratio]),
    )

    wall_s = time.perf_counter() - t0
    r12_metrics = {
        "ratio_150": ratio_150,
        "ratio_350": ratio_350,
        "sat_uncorr": sat_uncorr,
        "sat_corr": sat_corr,
        "null_ratio": null_ratio,
    }
    return ReplicationResult(
        paper_id="R12",
        title="Lindén et al. (2011) — Spatial reach of LFP vs synaptic correlation",
        citation="Lindén H, Tetzlaff T, Potjans TC, Pettersen KH, Grün S, Diesmann M, Einevoll GT (2011) Neuron 72(5):859-872",
        question="Does correlated synaptic input expand LFP spatial reach and power scaling relative to uncorrelated populations?",
        equations="P_LFP(R) = sum_q |F{sum_{i in q} phi_i(t)}|^2",
        parameters={"radii_um": radii_pop.tolist(), "coherence_radius_um": [0.1, 1000.0], "c_corr": 0.4, "cell": "Hagen2016_L5E"},
        units={"R": "um", "P_LFP": "mV^2"},
        jaxfne_operators=["hagen2016_cell", "coherence_limited_lfp_power", "kernel_lfp"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R12]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float32",
        seeds=[1],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "hagen2016_l5e_cell",
                hagen2016_cell,
                coherence_limited_lfp_power,
                kernel_lfp,
                criterion="canonical hagen2016_cell('L5E') + coherence_limited_lfp_power",
            ),
        ],
        convergence_checks=[
            RubricCheck("density_scaling_N150_to_350", dens_conv, (ratio_150, ratio_350), "ratio(N=350) > ratio(N=150) > 2.0", "ratio"),
        ],
        target_checks=[
            RubricCheck("correlation_expands_reach", reach_sep, (sat_uncorr, sat_corr, ratio_350, null_ratio), "sat_uncorr > sat_corr, P_corr/P_uncorr > 5 & null in (0.5, 2.0)", "ratio"),
        ],
        control_checks=[
            RubricCheck("pos_correlated_amplification", ratio_350 > 5.0, ratio_350, "P_corr / P_uncorr > 5x", "ratio", kind="positive"),
            RubricCheck("neg_uncorrelated_early_saturation", sat_uncorr > 0.45, sat_uncorr, "P(200um)/P(800um) > 0.45", "ratio", kind="negative"),
            RubricCheck("bnd_full_coherence_matches_kernel_lfp", bnd_err < 1e-4, bnd_err, "rel err < 1e-4", "rel", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "mV^2"),
        ],
        verification_checks=[
            check_verification_integrity(
                r12_metrics,
                "tests/test_foundational_replications.py::test_foundational_replication[R12]",
            ),
        ],
        metrics=r12_metrics,
    )


def run_r13_anastassiou_2011(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R13: Anastassiou et al. (2011) bidirectional ephaptic field-to-neuron coupling."""
    t0 = time.perf_counter()
    n_cells = 30
    rng = np.random.default_rng(0)
    positions = rng.uniform(0.0, 50.0, size=(n_cells, 3))
    kern = ephaptic_kernel(positions, sigma=30.0, cutoff=60.0, normalize="row")
    kern_zero_cut = ephaptic_kernel(positions, sigma=30.0, cutoff=1e-6, normalize="row")

    def _run_eph(alpha: float, seed: int, dt_ms: float = 0.5, k_use=None):
        n_steps = int(round(400.0 / dt_ms))
        rp = ephaptic_rule_params(kern if k_use is None else k_use, alpha=alpha, v_rest=-65.0)
        rng_s = np.random.default_rng(seed)
        i_ext = rng_s.normal(0.0, 40.0 * np.sqrt(0.5 / dt_ms), size=(n_steps, n_cells)).astype(np.float64)
        v0 = (-65.0 + rng_s.uniform(-2.0, 2.0, size=n_cells)).astype(np.float64)
        with jax.enable_x64():
            p64 = make_adex_params(["E"] * n_cells, overrides={"E": {"a_nS": 0.0, "b_pA": 0.0}})
            out = simulate_adex_hdp_registered(
                p64,
                n_steps=n_steps,
                dt_ms=dt_ms,
                decay="exp",
                I_ext_pA=jnp.asarray(i_ext, jnp.float64),
                V0_mV=jnp.asarray(v0, jnp.float64),
                record_v=True,
                hdp_rule=EPHAPTIC_RULE_NAME,
                hdp_rule_params=rp,
                seed=seed,
            )
        drop = int(round(100.0 / dt_ms))
        v_full = np.asarray(out["V_mV"], dtype=np.float64)
        v_np = v_full[drop:]
        corr = np.corrcoef(v_np.T)
        iu = np.triu_indices(n_cells, k=1)
        mean_corr = float(np.nanmean(corr[iu]))
        v_min = float(np.min(v_full))
        v_max = float(np.max(v_full))
        v_ok = bool(np.all(np.isfinite(v_full))) and -110.0 <= v_min and v_max <= 50.0
        return mean_corr, v_np, np.asarray(out["spikes"], dtype=np.float64), v_ok, (v_min, v_max)

    # Strictly Lyapunov-stable coupling: alpha < gL / Cm = 10 / 200 = 0.05 ms^-1
    alphas = [0.0, 0.022, 0.045]
    corrs_by_alpha = []
    v_bounds_ok = True
    v_ranges = []
    for a_v in alphas:
        runs_a = [_run_eph(a_v, s) for s in (1, 2, 3)]
        corrs_by_alpha.append(float(np.mean([r[0] for r in runs_a])))
        if not all(r[3] for r in runs_a):
            v_bounds_ok = False
        v_ranges.append([min(r[4][0] for r in runs_a), max(r[4][1] for r in runs_a)])

    mono_sync = corrs_by_alpha[0] < corrs_by_alpha[1] < corrs_by_alpha[2]

    # dt convergence check: directional sync increase persists at dt = 0.25 ms
    c0_dt25, _, _, v0_ok, _ = _run_eph(0.0, 1, dt_ms=0.25)
    c1_dt25, _, _, v1_ok, _ = _run_eph(0.045, 1, dt_ms=0.25)
    dt_ok = v0_ok and v1_ok and (c1_dt25 > c0_dt25 + 0.02)

    # Boundary control: alpha > 0 with cutoff = 1e-6 um (zero-neighbour limit) matches alpha = 0 bit-for-bit
    _, v_cut0, _, _, _ = _run_eph(0.045, 1, k_use=kern_zero_cut)
    _, v_a0, _, _, _ = _run_eph(0.0, 1)
    cut0_diff = float(np.max(np.abs(v_cut0 - v_a0)))

    # Determinism
    _, v_pos1, spk_pos1, _, _ = _run_eph(0.045, 1)
    _, v_rep, _, _, _ = _run_eph(0.045, 1)
    det_diff = float(np.max(np.abs(v_rep - v_pos1)))

    _save_traces(
        trace_dir,
        "R13",
        alphas=np.asarray(alphas),
        corrs_by_alpha=np.asarray(corrs_by_alpha),
        v_uncoupled=v_a0[:400, :5],
        v_coupled=v_pos1[:400, :5],
        spk_coupled=spk_pos1[:400],
    )

    wall_s = time.perf_counter() - t0
    r13_metrics = {"alphas": alphas, "corrs_by_alpha": corrs_by_alpha, "v_ranges_mV": v_ranges}
    return ReplicationResult(
        paper_id="R13",
        title="Anastassiou et al. (2011) — Bidirectional ephaptic field coupling & synchrony",
        citation="Anastassiou CA, Perin R, Markram H, Koch C (2011) Nat Neurosci 14(2):217-223",
        question="Does bidirectional ephaptic field-to-neuron coupling increase pairwise subthreshold/spike synchrony monotonically with coupling strength alpha?",
        equations="I_eph,i = C_m * alpha * sum_j M_ij (V_j - V_rest);  M_ij = norm(exp(-d_ij^2 / 2 sigma^2)),  alpha < g_L / C_m",
        parameters={"N": n_cells, "sigma_um": 30.0, "cutoff_um": 60.0, "alphas_per_ms": alphas, "v_rest_mV": -65.0},
        units={"d": "um", "V": "mV", "t": "ms", "alpha": "1/ms"},
        jaxfne_operators=["ephaptic_kernel", "ephaptic_rule_params", "simulate_adex_hdp_registered"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R13]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float64",
        seeds=[1, 2, 3],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "ephaptic_hdp_rule",
                ephaptic_kernel,
                ephaptic_rule_params,
                simulate_adex_hdp_registered,
                criterion="canonical ephaptic_field via HDP kernel",
            ),
        ],
        convergence_checks=[
            RubricCheck("dt_halving_sync_preserved", dt_ok, (c0_dt25, c1_dt25), "c(alpha=0.045) > c(alpha=0) + 0.02 at dt=0.25", "corr"),
        ],
        target_checks=[
            RubricCheck("monotonic_ephaptic_synchrony", mono_sync, corrs_by_alpha, "corr(0) < corr(0.022) < corr(0.045)", "corr"),
            RubricCheck("biological_voltage_bounded", v_bounds_ok, v_ranges, "finite V in [-110, 50] mV across all alphas/seeds", "mV"),
        ],
        control_checks=[
            RubricCheck("pos_ephaptic_enhances_sync", corrs_by_alpha[2] > corrs_by_alpha[0] + 0.02, corrs_by_alpha[2] - corrs_by_alpha[0], "delta corr > 0.02", "corr", kind="positive"),
            RubricCheck("neg_alpha_zero_uncoupled", corrs_by_alpha[0] < 0.25, corrs_by_alpha[0], "alpha=0 corr < 0.25", "corr", kind="negative"),
            RubricCheck("bnd_small_cutoff_equals_alpha_zero", cut0_diff == 0.0, cut0_diff, "max |V(cutoff=1e-6) - V(alpha=0)| == 0", "mV", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff < 1e-3, det_diff, "max |diff| < 1e-3 mV", "mV"),
        ],
        verification_checks=[
            check_verification_integrity(
                r13_metrics,
                "tests/test_foundational_replications.py::test_foundational_replication[R13]",
            ),
        ],
        metrics=r13_metrics,
    )
