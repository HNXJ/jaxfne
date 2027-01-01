"""Foundational cellular and cable replications R01-R04 through canonical jaxfne APIs."""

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

from jaxfne.emitters import EdgeList, IzhikevichParams, simulate_edge_recurrent_izhikevich  # noqa: E402
from jaxfne.emitters_adex import make_adex_params, simulate_adex  # noqa: E402
from jaxfne.emitters_adex2comp import make_adex2comp_matched_params, simulate_adex2comp  # noqa: E402
from jaxfne.emitters_hh import HHMorphology, HHParams, make_hh_params, simulate_hh  # noqa: E402

from .rubric import (  # noqa: E402
    ReplicationResult,
    RubricCheck,
    check_canonical_api,
    check_verification_integrity,
    finite_spread_below,
)


def _save_traces(trace_dir: Path | None, paper_id: str, **arrays: Any) -> None:
    if trace_dir is None:
        return
    trace_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(trace_dir / f"{paper_id}.npz", **arrays)


def _izh_params(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    drive: np.ndarray,
    v0: np.ndarray,
    u0: np.ndarray,
    labels: tuple[str, ...],
) -> IzhikevichParams:
    n = int(a.shape[0])
    return IzhikevichParams(
        a=jnp.asarray(a, jnp.float32),
        b=jnp.asarray(b, jnp.float32),
        c=jnp.asarray(c, jnp.float32),
        d=jnp.asarray(d, jnp.float32),
        drive=jnp.asarray(drive, jnp.float32),
        sign=jnp.ones((n,), jnp.float32),
        W=jnp.zeros((n, n), jnp.float32),
        v0=jnp.asarray(v0, jnp.float32),
        u0=jnp.asarray(u0, jnp.float32),
        source_scale=jnp.ones((n,), jnp.float32),
        labels=labels,
    )


def _empty_edges() -> EdgeList:
    return EdgeList(
        pre=jnp.zeros((0,), jnp.int32),
        post=jnp.zeros((0,), jnp.int32),
        weight=jnp.zeros((0,), jnp.float32),
        receptor_index=jnp.zeros((0,), jnp.int32),
        tau_ms=jnp.zeros((0,), jnp.float32),
    )


def run_r01_hodgkin_huxley_1952(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R01: Hodgkin & Huxley (1952) conductance-based action potential and f-I curve."""
    t0 = time.perf_counter()
    p = make_hh_params(["E"])
    dt = 0.025
    n_steps = 2000  # 50 ms

    # Single AP & threshold
    res_supra = simulate_hh(p, n_steps=n_steps, dt_ms=dt, I_ext=jnp.asarray([10.0], jnp.float32), record_v=True)
    v_supra = np.asarray(res_supra["V_mV"][:, 0], dtype=np.float64)
    ap_peak = float(np.max(v_supra))
    ap_trough = float(np.min(v_supra))

    res_sub = simulate_hh(p, n_steps=n_steps, dt_ms=dt, I_ext=jnp.asarray([2.0], jnp.float32), record_v=True)
    spk_sub = int(np.sum(np.asarray(res_sub["spikes"][400:])))
    spk_supra = int(np.sum(np.asarray(res_supra["spikes"])))

    # f-I curve across drives (120 ms total; drop 20 ms gate-init transient -> 100 ms steady window)
    drives = np.array([0.0, 5.0, 10.0, 20.0, 40.0], dtype=np.float32)
    rates_hz = []
    drop_fi = int(round(20.0 / dt))
    steps_fi = int(round(120.0 / dt))
    dur_s = ((steps_fi - drop_fi) * dt) / 1000.0
    for i_val in drives:
        r = simulate_hh(p, n_steps=steps_fi, dt_ms=dt, I_ext=jnp.asarray([i_val], jnp.float32), record_v=False)
        rates_hz.append(float(np.sum(np.asarray(r["spikes"][drop_fi:]))) / dur_s)
    fi_monotonic = (
        rates_hz[0] == 0.0
        and rates_hz[1] == 0.0
        and all(rates_hz[k] <= rates_hz[k + 1] for k in range(len(rates_hz) - 1))
        and rates_hz[-1] > rates_hz[1]
    )

    # Convergence: dt = 0.05, 0.025, 0.0125 ms vs dt = 0.00625 ms reference (subthreshold smooth trajectory, I_ext=0 after 10ms init)
    t_window = 20.0
    dt_ref = 0.00625
    v_ref_dt = np.asarray(
        simulate_hh(p, n_steps=int(round(t_window / dt_ref)), dt_ms=dt_ref, I_ext=jnp.asarray([0.0], jnp.float32), record_v=True)["V_mV"][:, 0],
        dtype=np.float64,
    )
    dt_errs = []
    for dt_c in (0.05, 0.025, 0.0125):
        stride = int(round(dt_c / dt_ref))
        vc = np.asarray(
            simulate_hh(p, n_steps=int(round(t_window / dt_c)), dt_ms=dt_c, I_ext=jnp.asarray([0.0], jnp.float32), record_v=True)["V_mV"][:, 0],
            dtype=np.float64,
        )
        # Skip initial 10 ms gate-init transient
        s_off = int(round(10.0 / dt_c))
        r_off = int(round(10.0 / dt_ref)) + stride - 1
        vc_tail = vc[s_off:]
        vr_tail = v_ref_dt[r_off::stride]
        m_len = min(vc_tail.shape[0], vr_tail.shape[0])
        dt_errs.append(float(np.max(np.abs(vc_tail[:m_len] - vr_tail[:m_len]))))
    dt_conv = dt_errs[0] > dt_errs[1] > dt_errs[2] and dt_errs[2] < 0.05

    # float32 vs float64 parity
    with jax.enable_x64():
        p64 = make_hh_params(["E"])
        v64 = np.asarray(
            simulate_hh(p64, n_steps=800, dt_ms=0.025, I_ext=jnp.asarray([10.0], jnp.float64), record_v=True)["V_mV"][:, 0],
            dtype=np.float64,
        )
    v32 = v_supra[:800]
    f32_f64_diff = float(np.max(np.abs(v32 - v64)))

    # Controls
    # Negative control: gNa = 0 abolishes action potential
    p_no_na = p._replace(gNa_mS_cm2=jnp.asarray([0.0], jnp.float32))
    res_no_na = simulate_hh(p_no_na, n_steps=n_steps, dt_ms=dt, I_ext=jnp.asarray([15.0], jnp.float32), record_v=True)
    spk_no_na = int(np.sum(np.asarray(res_no_na["spikes"])))
    peak_no_na = float(np.max(np.asarray(res_no_na["V_mV"][:, 0])))

    # Boundary control: zero external current stays silent near resting potential (after 10 ms init transient)
    res_zero = simulate_hh(p, n_steps=n_steps, dt_ms=dt, I_ext=jnp.asarray([0.0], jnp.float32), record_v=True)
    spk_zero = int(np.sum(np.asarray(res_zero["spikes"][400:])))
    v_zero_end = float(np.asarray(res_zero["V_mV"][-1, 0]))

    # Determinism
    res_rep = simulate_hh(p, n_steps=n_steps, dt_ms=dt, I_ext=jnp.asarray([10.0], jnp.float32), record_v=True)
    det_diff = float(np.max(np.abs(np.asarray(res_rep["V_mV"][:, 0]) - v_supra)))

    _save_traces(
        trace_dir,
        "R01",
        t_ms=np.arange(n_steps) * dt,
        v_supra=v_supra,
        v_sub=np.asarray(res_sub["V_mV"][:, 0]),
        v_no_na=np.asarray(res_no_na["V_mV"][:, 0]),
        drives=drives,
        rates_hz=np.asarray(rates_hz),
        dt_errs=np.asarray(dt_errs),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R01",
        title="Hodgkin & Huxley (1952) — Conductance-based membrane dynamics",
        citation="Hodgkin AL, Huxley AF (1952) J Physiol 117(4):500-544",
        question="Does the canonical HH sodium/potassium/leak system reproduce action potential waveform, refractory/threshold separation, and monotonic f-I curve?",
        equations="C_m dV/dt = I_ext - g_Na m^3 h (V-E_Na) - g_K n^4 (V-E_K) - g_L (V-E_L)",
        parameters={"gNa_mS_cm2": 120.0, "gK_mS_cm2": 36.0, "gL_mS_cm2": 0.3, "Cm_uF_cm2": 1.0, "dt_ms": dt},
        units={"V": "mV", "I_ext": "uA/cm^2", "g": "mS/cm^2", "t": "ms"},
        jaxfne_operators=["make_hh_params", "simulate_hh"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R01]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float32/float64",
        seeds=[0],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api("hh_api_dispatch", make_hh_params, simulate_hh, criterion="canonical simulate_hh + make_hh_params"),
        ],
        convergence_checks=[
            RubricCheck("dt_refinement_monotonic", dt_conv, dt_errs, "err(0.05) > err(0.025) > err(0.0125) & < 0.05 mV", "mV"),
            RubricCheck("float32_vs_float64_parity", f32_f64_diff < 0.5, f32_f64_diff, "< 0.5 mV", "mV"),
        ],
        target_checks=[
            RubricCheck("ap_peak_mV", ap_peak > 25.0, ap_peak, "> 25.0 mV", "mV"),
            RubricCheck("ahp_trough_mV", ap_trough < -75.0, ap_trough, "< -75.0 mV", "mV"),
            RubricCheck("threshold_separation", spk_sub == 0 and spk_supra >= 1, (spk_sub, spk_supra), "sub=0, supra>=1", "spikes"),
            RubricCheck("fi_monotonic", fi_monotonic, rates_hz, "I=0,5 -> 0 Hz & monotonic rise", "Hz"),
        ],
        control_checks=[
            RubricCheck("pos_suprathreshold_ap", spk_supra >= 1, spk_supra, ">= 1 spike", "spikes", kind="positive"),
            RubricCheck("neg_gNa_zero_abolishes_ap", spk_no_na == 0 and peak_no_na < 0.0, (spk_no_na, peak_no_na), "0 spikes & peak < 0 mV", "spikes", kind="negative"),
            RubricCheck("bnd_zero_drive_rest", spk_zero == 0 and -75.0 < v_zero_end < -60.0, (spk_zero, v_zero_end), "0 spikes & V_end in (-75, -60)", "mV", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "mV"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"ap_peak_mV": ap_peak, "ap_trough_mV": ap_trough, "rates_hz": rates_hz, "dt_errs_mV": dt_errs},
                "tests/test_foundational_replications.py::test_foundational_replication[R01]",
            ),
        ],
        metrics={"ap_peak_mV": ap_peak, "ap_trough_mV": ap_trough, "rates_hz": rates_hz, "dt_errs_mV": dt_errs},
    )


def _passive_hh_params(cm: float = 1.0, gl: float = 0.3, el: float = -65.0) -> HHParams:
    return make_hh_params(
        ["E"],
        overrides={"E": {"gNa_mS_cm2": 0.0, "gK_mS_cm2": 0.0, "gL_mS_cm2": gl, "EL_mV": el, "Cm_uF_cm2": cm}},
    )


def _analytic_rall_profile(n_comp: int, dx_um: float, r_um: float, ra: float, gl_mS_cm2: float) -> np.ndarray:
    """Analytic sealed-end cable steady-state attenuation V(x)/V(0) = cosh((L-x)/lam)/cosh(L/lam)."""
    rm_ohm_cm2 = 1000.0 / gl_mS_cm2
    lam_cm = np.sqrt((r_um * 1e-4) * rm_ohm_cm2 / (2.0 * ra))
    L_cm = n_comp * dx_um * 1e-4
    x_cm = (np.arange(n_comp) + 0.5) * dx_um * 1e-4
    return np.cosh((L_cm - x_cm) / lam_cm) / np.cosh(L_cm / lam_cm)


def run_r02_rall_1959(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R02: Rall (1959) dendritic cable theory and 3/2-power equivalent cylinder."""
    t0 = time.perf_counter()
    with jax.enable_x64():
        gl = 0.3
        el = -65.0
        ra = 150.0
        r_um = 2.0
        total_len = 1000.0
        p64 = _passive_hh_params(gl=gl, el=el)

        # 1. Cable attenuation & spatial convergence C = 10, 20, 40
        errs = []
        profiles = {}
        for c_cnt in (10, 20, 40):
            dx = total_len / c_cnt
            parents = tuple([-1] + list(range(c_cnt - 1)))
            morph = HHMorphology(parents=parents, length_um=(dx,) * c_cnt, radius_um=(r_um,) * c_cnt, ra_ohmcm=ra)
            # Current clamp at comp 0; solve to steady state (120 ms)
            res = simulate_hh(
                p64, n_steps=2400, dt_ms=0.05, morphology=morph,
                I_ext_nA=jnp.asarray([0.2], jnp.float64), V0_mV=jnp.asarray([el], jnp.float64),
                stim_comp=0, record_v=True,
            )
            dv = np.asarray(res["V_mV"][-1, 0], dtype=np.float64) - el
            norm_sim = dv / dv[0]
            norm_ana = _analytic_rall_profile(c_cnt, dx, r_um, ra, gl)
            norm_ana = norm_ana / norm_ana[0]
            rel_err = float(np.max(np.abs(norm_sim - norm_ana)))
            errs.append(rel_err)
            if c_cnt == 20:
                profiles["sim_20"] = norm_sim
                profiles["ana_20"] = norm_ana

        # 2. 3/2-power branched tree vs equivalent unbranched cylinder
        # Parent: 4 comps of r0=2.0 um, length 50 um each (total 200 um)
        # Two symmetric daughter branches: 4 comps each of r1 = r0 * 2^(-2/3), length 50 um each
        # Total electrotonic length matches unbranched cylinder of 8 comps of r0=2.0 um
        r0 = 2.0
        r_eq = r0 * (2.0 ** (-2.0 / 3.0))
        dx_b = 50.0
        # Wait: Rall 3/2 power also requires matching electrotonic length dx_d / sqrt(r_d) = dx_p / sqrt(r_p)
        dx_d = dx_b * np.sqrt(r_eq / r0)
        parents_tree = (-1, 0, 1, 2, 3, 4, 5, 6, 3, 8, 9, 10)
        lens_tree = (dx_b,) * 4 + (dx_d,) * 8
        rads_tree = (r0,) * 4 + (r_eq,) * 8
        morph_tree = HHMorphology(parents=parents_tree, length_um=lens_tree, radius_um=rads_tree, ra_ohmcm=ra)
        morph_cyl = HHMorphology(
            parents=(-1, 0, 1, 2, 3, 4, 5, 6),
            length_um=(dx_b,) * 4 + (dx_b,) * 4,
            radius_um=(r0,) * 8,
            ra_ohmcm=ra,
        )
        r_tree = simulate_hh(
            p64, n_steps=1600, dt_ms=0.05, morphology=morph_tree,
            I_ext_nA=jnp.asarray([0.2], jnp.float64), V0_mV=jnp.asarray([el], jnp.float64),
            stim_comp=0, record_v=True,
        )
        r_cyl = simulate_hh(
            p64, n_steps=1600, dt_ms=0.05, morphology=morph_cyl,
            I_ext_nA=jnp.asarray([0.2], jnp.float64), V0_mV=jnp.asarray([el], jnp.float64),
            stim_comp=0, record_v=True,
        )
        dv_tree_soma = float(r_tree["V_mV"][-1, 0, 0] - el)
        dv_cyl_soma = float(r_cyl["V_mV"][-1, 0, 0] - el)
        rall_32_rel_err = abs(dv_tree_soma - dv_cyl_soma) / abs(dv_cyl_soma)

        # Negative control: broken 3/2-power (daughters have r_bad = 0.2 * r0)
        r_bad = 0.2 * r0
        morph_bad = HHMorphology(parents=parents_tree, length_um=lens_tree, radius_um=(r0,) * 4 + (r_bad,) * 8, ra_ohmcm=ra)
        r_bad_sim = simulate_hh(
            p64, n_steps=1600, dt_ms=0.05, morphology=morph_bad,
            I_ext_nA=jnp.asarray([0.2], jnp.float64), V0_mV=jnp.asarray([el], jnp.float64),
            stim_comp=0, record_v=True,
        )
        dv_bad_soma = float(r_bad_sim["V_mV"][-1, 0, 0] - el)
        bad_rel_err = abs(dv_bad_soma - dv_cyl_soma) / abs(dv_cyl_soma)

        # Boundary control: very low Ra (1.0 ohm*cm) approaches isopotential across cable
        morph_iso = HHMorphology(parents=(-1, 0, 1, 2, 3, 4, 5, 6), length_um=(50.0,) * 8, radius_um=(2.0,) * 8, ra_ohmcm=1.0)
        r_iso = simulate_hh(
            p64, n_steps=1600, dt_ms=0.05, morphology=morph_iso,
            I_ext_nA=jnp.asarray([0.2], jnp.float64), V0_mV=jnp.asarray([el], jnp.float64),
            stim_comp=0, record_v=True,
        )
        dv_iso = np.asarray(r_iso["V_mV"][-1, 0], dtype=np.float64) - el
        iso_ratio = float(dv_iso[-1] / dv_iso[0])

        # Determinism
        r_rep = simulate_hh(
            p64, n_steps=1600, dt_ms=0.05, morphology=morph_tree,
            I_ext_nA=jnp.asarray([0.2], jnp.float64), V0_mV=jnp.asarray([el], jnp.float64),
            stim_comp=0, record_v=True,
        )
        det_diff = float(np.max(np.abs(np.asarray(r_rep["V_mV"]) - np.asarray(r_tree["V_mV"]))))

    _save_traces(
        trace_dir,
        "R02",
        sim_20=profiles["sim_20"],
        ana_20=profiles["ana_20"],
        spatial_errs=np.asarray(errs),
        dv_tree=np.asarray(r_tree["V_mV"][-1, 0]) - el,
        dv_cyl=np.asarray(r_cyl["V_mV"][-1, 0]) - el,
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R02",
        title="Rall (1959) — Dendritic cable theory and 3/2-power equivalent cylinder",
        citation="Rall W (1959) Exp Neurol 1(5):491-527",
        question="Does the multi-compartment Hines solver reproduce steady-state cable attenuation and Rall's 3/2-power equivalent-cylinder law?",
        equations="lambda^2 d^2V/dx^2 = tau_m dV/dt + (V - E_L);  d_p^(3/2) = d_1^(3/2) + d_2^(3/2)",
        parameters={"ra_ohmcm": ra, "gL_mS_cm2": gl, "L_um": total_len, "r_um": r_um},
        units={"V": "mV", "L": "um", "Ra": "ohm*cm", "I": "nA"},
        jaxfne_operators=["HHMorphology", "simulate_hh (Hines O(N*C))"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R02]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float64",
        seeds=[0],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api("rall_geometry_loaded", HHMorphology, simulate_hh, criterion="HHMorphology tree + simulate_hh"),
        ],
        convergence_checks=[
            RubricCheck("spatial_refinement_C10_20_40", errs[0] > errs[1] > errs[2] and errs[2] < 0.01, errs, "monotonic drop & C=40 < 1%", "rel"),
        ],
        target_checks=[
            RubricCheck("cable_attenuation_C20", errs[1] < 0.02, errs[1], "< 2% max error vs cosh", "rel"),
            RubricCheck("rall_32_power_equivalence", rall_32_rel_err < 0.02, rall_32_rel_err, "< 2% soma V mismatch", "rel"),
        ],
        control_checks=[
            RubricCheck("pos_equivalent_cylinder", rall_32_rel_err < 0.02, rall_32_rel_err, "< 2%", "rel", kind="positive"),
            RubricCheck("neg_broken_32_ratio_diverges", bad_rel_err > 0.10, bad_rel_err, "> 10% mismatch", "rel", kind="negative"),
            RubricCheck("bnd_low_ra_isopotential", iso_ratio > 0.99, iso_ratio, "V_tip/V_soma > 0.99", "ratio", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "mV"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"spatial_errs": errs, "rall_32_rel_err": rall_32_rel_err, "bad_rel_err": bad_rel_err},
                "tests/test_foundational_replications.py::test_foundational_replication[R02]",
            ),
        ],
        metrics={"spatial_errs": errs, "rall_32_rel_err": rall_32_rel_err, "bad_rel_err": bad_rel_err},
    )


def run_r03_brette_gerstner_2005(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R03: Brette & Gerstner (2005) AdEx adaptation and 2-comp matched reduction."""
    t0 = time.perf_counter()
    p_rs = make_adex_params(["E"], overrides={"E": {"a_nS": 4.0, "b_pA": 80.0, "tauw_ms": 144.0, "Vreset_mV": -70.6}})
    dt = 0.1
    n_steps = 5000  # 500 ms
    i_drive = jnp.full((1,), 500.0, jnp.float32)
    r_rs = simulate_adex(p_rs, n_steps=n_steps, dt_ms=dt, I_ext_pA=i_drive, decay="exp", record_v=True)
    spk_idx = np.where(np.asarray(r_rs["spikes"][:, 0]))[0]
    isis = np.diff(spk_idx) * dt
    adapt_ratio = float(isis[-1] / isis[0]) if isis.size >= 2 else 0.0

    # Zero-adaptation control (a=0, b=0)
    p_no_adapt = make_adex_params(["E"], overrides={"E": {"a_nS": 0.0, "b_pA": 0.0, "Vreset_mV": -70.6}})
    r_na = simulate_adex(p_no_adapt, n_steps=n_steps, dt_ms=dt, I_ext_pA=i_drive, decay="exp", record_v=True)
    spk_na = np.where(np.asarray(r_na["spikes"][:, 0]))[0]
    isis_na = np.diff(spk_na) * dt
    adapt_ratio_na = float(isis_na[-1] / isis_na[0]) if isis_na.size >= 2 else 0.0

    # 1-comp vs 2-comp matched reduction (simulate_adex vs simulate_adex2comp in float64)
    v_1c = np.asarray(r_rs["V_mV"][:, 0], dtype=np.float64)
    with jax.enable_x64():
        p64 = make_adex_params(["E"], overrides={"E": {"a_nS": 4.0, "b_pA": 80.0, "tauw_ms": 144.0, "Vreset_mV": -70.6}})
        i_sub64 = jnp.full((1,), 50.0, jnp.float64)
        p2_iso = make_adex2comp_matched_params(p64, alpha_soma=0.5, g_c_nS=1e6)
        r_1c_sub = simulate_adex(p64, n_steps=2000, dt_ms=dt, I_ext_pA=i_sub64, decay="exp", record_v=True)
        r_2c_iso = simulate_adex2comp(p2_iso, n_steps=2000, dt_ms=dt, I_ext_s_pA=i_sub64, decay="exp", record_v=True)
        red_diff = float(np.max(np.abs(np.asarray(r_1c_sub["V_mV"][:, 0], dtype=np.float64) - np.asarray(r_2c_iso["V_s_mV"][:, 0], dtype=np.float64))))
        v_ref = np.asarray(simulate_adex(p64, n_steps=4000, dt_ms=0.025, I_ext_pA=i_sub64, decay="exp", record_v=True)["V_mV"][:, 0])
    i_sub = jnp.full((1,), 50.0, jnp.float32)
    dt_errs = []
    for dt_c in (0.2, 0.1, 0.05):
        stride = int(round(dt_c / 0.025))
        vc = np.asarray(simulate_adex(p_rs, n_steps=int(round(100.0 / dt_c)), dt_ms=dt_c, I_ext_pA=i_sub, decay="exp", record_v=True)["V_mV"][:, 0], dtype=np.float64)
        m_len = min(vc.shape[0], v_ref[stride - 1 :: stride].shape[0])
        dt_errs.append(float(np.max(np.abs(vc[:m_len] - v_ref[stride - 1 :: stride][:m_len]))))
    dt_conv = dt_errs[0] > dt_errs[1] > dt_errs[2] and dt_errs[2] < 0.05

    # Boundary: subthreshold drive produces 0 spikes & settles near EL + I / (gL + a)
    r_sub = simulate_adex(p_rs, n_steps=3000, dt_ms=0.1, I_ext_pA=i_sub, decay="exp", record_v=True)
    spk_sub = int(np.sum(np.asarray(r_sub["spikes"])))
    v_sub_end = float(r_sub["V_mV"][-1, 0])

    # Determinism
    r_rep = simulate_adex(p_rs, n_steps=n_steps, dt_ms=dt, I_ext_pA=i_drive, decay="exp", record_v=True)
    det_diff = float(np.max(np.abs(np.asarray(r_rep["V_mV"][:, 0]) - v_1c)))

    _save_traces(
        trace_dir,
        "R03",
        t_ms=np.arange(n_steps) * dt,
        v_adapting=v_1c,
        v_non_adapting=np.asarray(r_na["V_mV"][:, 0]),
        isis_adapting=isis,
        isis_non_adapting=isis_na,
        dt_errs=np.asarray(dt_errs),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R03",
        title="Brette & Gerstner (2005) — AdEx adaptation and compartmental reduction",
        citation="Brette R, Gerstner W (2005) J Neurophysiol 94(5):3637-3642",
        question="Does AdEx reproduce spike-frequency adaptation, subthreshold dt convergence, and exact matched 1-comp/2-comp reduction?",
        equations="C dV/dt = -g_L(V-E_L) + g_L Delta_T exp((V-V_T)/Delta_T) - w + I;  tau_w dw/dt = a(V-E_L) - w",
        parameters={"a_nS": 4.0, "b_pA": 80.0, "tau_w_ms": 144.0, "I_drive_pA": 500.0},
        units={"V": "mV", "I": "pA", "g": "nS", "t": "ms"},
        jaxfne_operators=["make_adex_params", "simulate_adex", "make_adex2comp_matched_params", "simulate_adex2comp"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R03]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float32/float64",
        seeds=[0],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "adex_1comp_2comp_apis",
                make_adex_params,
                simulate_adex,
                make_adex2comp_matched_params,
                simulate_adex2comp,
                criterion="canonical simulate_adex + simulate_adex2comp",
            ),
        ],
        convergence_checks=[
            RubricCheck("subthreshold_dt_convergence", dt_conv, dt_errs, "err(0.2) > err(0.1) > err(0.05) & < 0.05 mV", "mV"),
        ],
        target_checks=[
            RubricCheck("spike_frequency_adaptation", adapt_ratio > 1.5, adapt_ratio, "ISI_last/ISI_first > 1.5", "ratio"),
            RubricCheck("matched_2comp_reduction", red_diff < 0.02, red_diff, "max |V_1c - V_2c| < 0.02 mV", "mV"),
        ],
        control_checks=[
            RubricCheck("pos_adapting_isi_growth", adapt_ratio > 1.5, adapt_ratio, "> 1.5", "ratio", kind="positive"),
            RubricCheck("neg_zero_ab_no_adaptation", abs(adapt_ratio_na - 1.0) < 0.05, adapt_ratio_na, "|ratio - 1| < 0.05", "ratio", kind="negative"),
            RubricCheck("bnd_subthreshold_silent", spk_sub == 0 and v_sub_end < -50.0, (spk_sub, v_sub_end), "0 spikes & V_end < -50 mV", "mV", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "mV"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"adapt_ratio": adapt_ratio, "adapt_ratio_na": adapt_ratio_na, "red_diff_mV": red_diff, "dt_errs_mV": dt_errs},
                "tests/test_foundational_replications.py::test_foundational_replication[R03]",
            ),
        ],
        metrics={"adapt_ratio": adapt_ratio, "adapt_ratio_na": adapt_ratio_na, "red_diff_mV": red_diff, "dt_errs_mV": dt_errs},
    )


def run_r04_izhikevich_2003(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R04: Izhikevich (2003) single-cell firing classes (Fig. 2) and E/I network (Fig. 3)."""
    t0 = time.perf_counter()
    # Fig. 2 single-cell classes (RS, IB, CH, FS, LTS)
    # (a, b, c, d, drive, v0, u0)
    cell_specs = {
        "RS": (0.02, 0.2, -65.0, 8.0, 10.0, -70.0, -14.0),
        "IB": (0.02, 0.2, -55.0, 4.0, 10.0, -70.0, -14.0),
        "CH": (0.02, 0.2, -50.0, 2.0, 10.0, -70.0, -14.0),
        "FS": (0.10, 0.2, -65.0, 2.0, 10.0, -70.0, -14.0),
        "LTS": (0.02, 0.25, -65.0, 2.0, 10.0, -70.0, -17.5),
    }
    n_c = len(cell_specs)
    names = list(cell_specs.keys())
    arr = np.array([cell_specs[k] for k in names], dtype=np.float32)
    p_cells = _izh_params(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6], tuple(["E"] * n_c))
    v_c, spk_c, _, _ = simulate_edge_recurrent_izhikevich(p_cells, _empty_edges(), n_steps=600, dt_ms=0.5, key=jax.random.PRNGKey(0))
    spk_counts = {names[i]: int(np.sum(np.asarray(spk_c[:, i]))) for i in range(n_c)}
    isi_ratios = {}
    for i, nm in enumerate(names):
        idx = np.where(np.asarray(spk_c[:, i]) > 0.5)[0]
        if idx.size >= 3:
            isis = np.diff(idx)
            isi_ratios[nm] = float(isis[-1] / max(isis[0], 1.0))
        else:
            isi_ratios[nm] = 1.0
    classes_ok = (
        all(c >= 3 for c in spk_counts.values())
        and spk_counts["CH"] > spk_counts["RS"]
        and isi_ratios["FS"] < isi_ratios["RS"]
    )

    # Fig. 3 1000-cell cortical network (800 E + 200 I) across 3 seeds
    N_e, N_i = 800, 200
    N = N_e + N_i
    dt_net = 0.5
    n_steps_net = 1000  # 500 ms

    def _run_fig3(seed: int, inhib_scale: float = 1.0, drive_scale: float = 1.0):
        rng = np.random.default_rng(seed)
        re = rng.random(N_e)
        ri = rng.random(N_i)
        a = np.concatenate([np.full(N_e, 0.02), 0.02 + 0.08 * ri]).astype(np.float32)
        b = np.concatenate([np.full(N_e, 0.2), 0.25 - 0.05 * ri]).astype(np.float32)
        c = np.concatenate([-65.0 + 15.0 * (re ** 2), np.full(N_i, -65.0)]).astype(np.float32)
        d = np.concatenate([8.0 - 6.0 * (re ** 2), np.full(N_i, 2.0)]).astype(np.float32)
        v0 = np.full(N, -65.0, dtype=np.float32)
        u0 = b * v0
        drive = np.zeros(N, dtype=np.float32)
        # Random sparse connectivity (10% density)
        pre_l, post_l, w_l = [], [], []
        for dst in range(N):
            e_srcs = rng.choice(N_e, size=80, replace=False)
            i_srcs = N_e + rng.choice(N_i, size=20, replace=False)
            pre_l.append(e_srcs)
            post_l.append(np.full(80, dst, dtype=np.int32))
            w_l.append(2.5 * rng.random(80))
            pre_l.append(i_srcs)
            post_l.append(np.full(20, dst, dtype=np.int32))
            w_l.append(-7.5 * inhib_scale * rng.random(20))
        pre_a = jnp.asarray(np.concatenate(pre_l), jnp.int32)
        post_a = jnp.asarray(np.concatenate(post_l), jnp.int32)
        w_a = jnp.asarray(np.concatenate(w_l), jnp.float32)
        edges = EdgeList(
            pre=pre_a,
            post=post_a,
            weight=w_a,
            receptor_index=jnp.zeros_like(pre_a),
            tau_ms=jnp.full_like(w_a, 2.0),
        )
        p_net = _izh_params(a, b, c, d, drive, v0, u0, tuple(["E"] * N_e + ["PV"] * N_i))
        noise_sc = jnp.asarray(
            np.concatenate([6.0 * drive_scale * np.ones(N_e), 3.0 * drive_scale * np.ones(N_i)]),
            jnp.float32,
        )
        _, spk_n, _, _ = simulate_edge_recurrent_izhikevich(
            p_net, edges, n_steps=n_steps_net, dt_ms=dt_net,
            key=jax.random.PRNGKey(seed), noise_scale=noise_sc,
        )
        spk_np = np.asarray(spk_n, dtype=np.float64)[200:]  # discard 100 ms transient
        dur_s = spk_np.shape[0] * dt_net / 1000.0
        rate_e = float(np.mean(np.sum(spk_np[:, :N_e], axis=0)) / dur_s)
        rate_i = float(np.mean(np.sum(spk_np[:, N_e:], axis=0)) / dur_s)
        return rate_e, rate_i, spk_np

    seed_rates = [_run_fig3(s) for s in (1, 2, 3)]
    e_rates = [r[0] for r in seed_rates]
    i_rates = [r[1] for r in seed_rates]
    net_ok = all(1.0 <= er <= 25.0 and ir > er for er, ir in zip(e_rates, i_rates))

    # dt convergence on RS single cell first-spike time
    p_rs1 = _izh_params(
        np.array([0.02]), np.array([0.2]), np.array([-65.0]), np.array([8.0]),
        np.array([10.0]), np.array([-70.0]), np.array([-14.0]), ("E",),
    )
    t_first = []
    for dt_c in (0.5, 0.25, 0.125):
        _, spk_dt, _, _ = simulate_edge_recurrent_izhikevich(p_rs1, _empty_edges(), n_steps=int(round(100.0 / dt_c)), dt_ms=dt_c, key=jax.random.PRNGKey(0))
        idx_f = int(np.where(np.asarray(spk_dt[:, 0]) > 0.5)[0][0])
        t_first.append((idx_f + 1) * dt_c)
    dt_conv_ok = abs(t_first[1] - t_first[2]) <= abs(t_first[0] - t_first[1]) + 0.25

    # Negative control: silencing inhibition drives runaway E rate > 2x baseline
    e_no_inh, _, _ = _run_fig3(1, inhib_scale=0.0)
    neg_runaway = e_no_inh > 2.0 * e_rates[0]

    # Boundary control: zero drive stays silent
    e_zero, i_zero, _ = _run_fig3(1, drive_scale=0.0)
    bnd_silent = e_zero == 0.0 and i_zero == 0.0

    # Determinism
    e_rep, _, _ = _run_fig3(1)
    det_diff = abs(e_rep - e_rates[0])

    _save_traces(
        trace_dir,
        "R04",
        v_classes=np.asarray(v_c),
        spk_net=seed_rates[0][2][:400, :200],
        e_rates=np.asarray(e_rates),
        i_rates=np.asarray(i_rates),
        e_no_inh=np.asarray([e_no_inh]),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R04",
        title="Izhikevich (2003) — Cortical firing classes and 1,000-cell E/I network",
        citation="Izhikevich EM (2003) IEEE Trans Neural Netw 14(6):1569-1572",
        question="Does the reduced quadratic model reproduce canonical cortical firing classes and balanced asynchronous/gamma E/I network activity?",
        equations="dv/dt = 0.04 v^2 + 5 v + 140 - u + I;  du/dt = a(bv - u);  if v >= 30: v <- c, u <- u + d",
        parameters={"N_e": N_e, "N_i": N_i, "dt_ms": dt_net, "classes": names},
        units={"v": "mV", "t": "ms", "rate": "Hz"},
        jaxfne_operators=["IzhikevichParams", "EdgeList", "simulate_edge_recurrent_izhikevich"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R04]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float32",
        seeds=[1, 2, 3],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "izhikevich_params_and_edges",
                IzhikevichParams,
                EdgeList,
                simulate_edge_recurrent_izhikevich,
                criterion="canonical IzhikevichParams + EdgeList",
            ),
        ],
        convergence_checks=[
            RubricCheck("rs_first_spike_dt_stability", dt_conv_ok, t_first, "first spike converges across dt=0.5/0.25/0.125", "ms"),
            RubricCheck("multiseed_network_stability", finite_spread_below(e_rates, 5.0), e_rates, "seed spread < 5 Hz", "Hz"),
        ],
        target_checks=[
            RubricCheck("fig2_firing_classes", classes_ok, spk_counts, "CH > RS spikes & FS < RS adaptation"),
            RubricCheck("fig3_balanced_ei_rates", net_ok, list(zip(e_rates, i_rates)), "1 <= E <= 25 Hz & I > E across 3 seeds", "Hz"),
        ],
        control_checks=[
            RubricCheck("pos_balanced_network", net_ok, e_rates[0], "1 <= E <= 25 Hz", "Hz", kind="positive"),
            RubricCheck("neg_zero_inhibition_runaway", neg_runaway, (e_rates[0], e_no_inh), "E_no_inh > 2 * E_base", "Hz", kind="negative"),
            RubricCheck("bnd_zero_drive_silent", bnd_silent, (e_zero, i_zero), "0 Hz at zero drive", "Hz", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff < 0.25, det_diff, "|diff| < 0.25 Hz (GPU float32 atomic sum)", "Hz"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"spk_counts": spk_counts, "e_rates": e_rates, "i_rates": i_rates, "e_no_inh": e_no_inh},
                "tests/test_foundational_replications.py::test_foundational_replication[R04]",
            ),
        ],
        metrics={"spk_counts": spk_counts, "e_rates": e_rates, "i_rates": i_rates, "e_no_inh": e_no_inh},
    )
