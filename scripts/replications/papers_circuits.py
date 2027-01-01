"""Foundational plasticity, microcircuit & population replications R05-R09."""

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
from jaxfne.emitters_jansen_rit import simulate_jansen_rit  # noqa: E402
from jaxfne.emitters_lif import lif_network_params_from_labels, simulate_lif_edge  # noqa: E402
from jaxfne.emitters_rate import RateNetworkParams, simulate_rate_edge  # noqa: E402
from jaxfne.istdp_vogels2011 import ISTDP_RULE_NAME, istdp_plasticity_mask  # noqa: E402

from .rubric import (  # noqa: E402
    ReplicationResult,
    RubricCheck,
    check_canonical_api,
    check_verification_integrity,
    finite_min_above,
)


def _save_traces(trace_dir: Path | None, paper_id: str, **arrays: Any) -> None:
    if trace_dir is None:
        return
    trace_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(trace_dir / f"{paper_id}.npz", **arrays)


def _peak_freq_and_excess(signal_1d: np.ndarray, dt_s: float, f_min: float = 2.0, f_max: float = 250.0) -> tuple[float, float]:
    x = signal_1d - np.mean(signal_1d)
    if np.std(x) < 1e-12:
        return 0.0, 0.0
    freqs = np.fft.rfftfreq(x.size, d=dt_s)
    psd = np.abs(np.fft.rfft(x)) ** 2
    mask = (freqs >= f_min) & (freqs <= f_max)
    if not np.any(mask):
        return 0.0, 0.0
    sub_f = freqs[mask]
    sub_p = psd[mask]
    idx = int(np.argmax(sub_p))
    med = float(np.median(sub_p))
    excess = float(sub_p[idx] / max(med, 1e-18))
    return float(sub_f[idx]), excess


def run_r05_vogels_2011(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R05: Vogels et al. (2011) inhibitory STDP balancing a recurrent network."""
    t0 = time.perf_counter()
    n_e, n_i = 40, 10
    n_tot = n_e + n_i
    labels = tuple(["E"] * n_e + ["PV"] * n_i)
    p = make_adex_params(labels)

    def _run_istdp(seed: int, eta: float = 0.05, drive_pA: float = 560.0, dt_ms: float = 0.5):
        rng = np.random.default_rng(seed)
        pre_l, post_l, w_l, rec_l, is_i_pre, is_e_post = [], [], [], [], [], []
        # E->E, E->I, I->I fixed, I->E plastic
        for dst in range(n_tot):
            e_src = rng.choice(n_e, size=10, replace=False)
            i_src = n_e + rng.choice(n_i, size=5, replace=False)
            for s in e_src:
                if s != dst:
                    pre_l.append(int(s))
                    post_l.append(dst)
                    w_l.append(0.4)
                    rec_l.append(0)
                    is_i_pre.append(False)
                    is_e_post.append(dst < n_e)
            for s in i_src:
                if s != dst:
                    pre_l.append(int(s))
                    post_l.append(dst)
                    w_l.append(0.2 if dst < n_e else 0.5)
                    rec_l.append(1)
                    is_i_pre.append(True)
                    is_e_post.append(dst < n_e)
        mask = istdp_plasticity_mask(is_i_pre, is_e_post)
        steps_n = int(round(3000.0 / dt_ms))
        if drive_pA > 0.0:
            cell_bias = drive_pA * (1.0 + 0.12 * rng.standard_normal((1, n_tot)))
            i_ext = (cell_bias + 0.12 * drive_pA * rng.standard_normal((steps_n, n_tot))).astype(np.float32)
        else:
            i_ext = np.zeros((steps_n, n_tot), dtype=np.float32)
        out = simulate_adex_hdp_registered(
            p,
            n_steps=steps_n,
            dt_ms=dt_ms,
            edge_pre=np.asarray(pre_l, np.int32),
            edge_post=np.asarray(post_l, np.int32),
            edge_weight_nS=np.asarray(w_l, np.float32),
            edge_receptor=np.asarray(rec_l, np.int32),
            edge_delay_steps=np.ones(len(pre_l), np.int32),
            receptor_reversal_mV=(0.0, -80.0),
            receptor_tau_ms=(5.0, 10.0),
            decay="exp",
            I_ext_pA=jnp.asarray(i_ext, jnp.float32),
            record_v=False,
            record_w_trace=True,
            hdp_rule=ISTDP_RULE_NAME,
            hdp_rule_params={"eta": eta, "rho0_hz": 3.0, "tau_stdp_ms": 20.0},
            plasticity_mask=mask,
            seed=seed,
        )
        spk = np.asarray(out["spikes"], dtype=np.float64)
        q_len = steps_n // 4
        r_early = float(np.mean(np.sum(spk[:q_len, :n_e], axis=0)) / (q_len * dt_ms / 1000.0))
        r_late = float(np.mean(np.sum(spk[-q_len:, :n_e], axis=0)) / (q_len * dt_ms / 1000.0))
        w_tr = np.mean(np.asarray(out["w_trace_nS"], dtype=np.float64)[:, np.asarray(mask)], axis=1)
        return r_early, r_late, w_tr

    runs_pos = [_run_istdp(s, eta=0.08) for s in (1, 2, 3)]
    r_earlies = [r[0] for r in runs_pos]
    r_lates = [r[1] for r in runs_pos]
    drop_ratios = [re / max(rl, 0.1) for re, rl in zip(r_earlies, r_lates)]
    w_grew = all(r[2][-1] > r[2][0] * 1.5 for r in runs_pos)

    # dt sensitivity check
    _, r_late_dt25, _ = _run_istdp(1, eta=0.08, dt_ms=0.25)
    dt_ok = r_late_dt25 < r_earlies[0] * 0.5

    # Negative control: eta=0 keeps runaway rate
    _, r_late_frozen, w_frozen = _run_istdp(1, eta=0.0)
    neg_ok = r_late_frozen > r_lates[0] * 2.5 and float(np.max(np.abs(w_frozen - w_frozen[0]))) < 1e-6

    # Boundary control: zero drive -> 0 spikes, minimal weight drift
    r_zero_e, r_zero_l, w_zero = _run_istdp(1, eta=0.08, drive_pA=0.0)
    bnd_ok = r_zero_e == 0.0 and r_zero_l == 0.0 and abs(w_zero[-1] - w_zero[0]) < 1e-6

    # Determinism
    _, r_rep, _ = _run_istdp(1, eta=0.08)
    det_diff = abs(r_rep - r_lates[0])

    _save_traces(
        trace_dir,
        "R05",
        w_plastic=runs_pos[0][2],
        w_frozen=w_frozen,
        r_early=np.asarray(r_earlies),
        r_late=np.asarray(r_lates),
        r_frozen=np.asarray([r_late_frozen]),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R05",
        title="Vogels et al. (2011) — Inhibitory STDP E/I balance",
        citation="Vogels TP, Sprekeler H, Zenke F, Clopath C, Gerstner W (2011) Science 334(6062):1569-1573",
        question="Does inhibitory STDP potentiate I->E synapses to suppress runaway excitation and stabilize firing near rho_0?",
        equations="dw/dt = eta * (A_post - 2 rho_0 tau) S_pre + eta * A_pre S_post",
        parameters={"N_e": n_e, "N_i": n_i, "eta": 0.08, "rho0_hz": 3.0, "tau_ms": 20.0},
        units={"w": "nS", "rate": "Hz", "t": "ms"},
        jaxfne_operators=["istdp_vogels2011", "istdp_plasticity_mask", "simulate_adex_hdp_registered"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R05]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float32",
        seeds=[1, 2, 3],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "istdp_rule_registered",
                istdp_plasticity_mask,
                simulate_adex_hdp_registered,
                criterion="canonical istdp_vogels2011 via HDP kernel",
            ),
        ],
        convergence_checks=[
            RubricCheck(
                "multiseed_homeostasis",
                finite_min_above(drop_ratios, 2.5) and len({round(r, 3) for r in r_earlies}) >= 2,
                drop_ratios,
                "drop ratio > 2.5x & distinct seed rates across 3 seeds",
                "ratio",
            ),
            RubricCheck("dt_halving_stability", dt_ok, (r_earlies[0], r_late_dt25), "dt=0.25 suppresses rate < 0.5*early", "Hz"),
        ],
        target_checks=[
            RubricCheck("rate_suppression_drop", finite_min_above(drop_ratios, 2.5), drop_ratios, "early/late > 2.5x", "ratio"),
            RubricCheck("ie_weight_potentiation", w_grew, [float(r[2][-1] / r[2][0]) for r in runs_pos], "w_final > 1.5 * w_init", "ratio"),
        ],
        control_checks=[
            RubricCheck("pos_plastic_stabilizes", r_lates[0] < r_earlies[0] * 0.4, (r_earlies[0], r_lates[0]), "late < 0.4 * early", "Hz", kind="positive"),
            RubricCheck("neg_eta_zero_stays_high", neg_ok, (r_lates[0], r_late_frozen), "frozen > 2.5 * plastic", "Hz", kind="negative"),
            RubricCheck("bnd_zero_drive_zero_drift", bnd_ok, float(w_zero[-1] - w_zero[0]), "0 Hz & |dw| < 1e-6", "nS", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "|diff| == 0.0", "Hz"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"r_earlies": r_earlies, "r_lates": r_lates, "r_late_frozen": r_late_frozen},
                "tests/test_foundational_replications.py::test_foundational_replication[R05]",
            ),
        ],
        metrics={"r_earlies": r_earlies, "r_lates": r_lates, "r_late_frozen": r_late_frozen},
    )


def run_r06_brunel_2000(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R06: Brunel (2000) Fig. 8 dynamical regimes (SR, SI-fast, AI, SI-slow)."""
    t0 = time.perf_counter()
    n_e, n_i = 800, 200
    n_tot = n_e + n_i
    c_e, c_i = 80, 20
    j_exc = 0.5  # mV
    tau_m = 20.0
    v_th = 20.0
    # nu_thr = v_th / (c_e * j_exc * tau_m) in kHz
    nu_thr_khz = v_th / (c_e * j_exc * tau_m)

    def _run_brunel(g: float, eta: float, seed: int, dt_ms: float = 0.1, dur_ms: float = 1000.0, dtype_str: str = "float32"):
        rng = np.random.default_rng(seed)
        pre_l, post_l, w_l = [], [], []
        for dst in range(n_tot):
            e_src = rng.choice(n_e, size=c_e, replace=False)
            i_src = n_e + rng.choice(n_i, size=c_i, replace=False)
            pre_l.append(e_src)
            post_l.append(np.full(c_e, dst, np.int32))
            w_l.append(np.full(c_e, j_exc, np.float64))
            pre_l.append(i_src)
            post_l.append(np.full(c_i, dst, np.int32))
            w_l.append(np.full(c_i, -g * j_exc, np.float64))
        pre_a = np.concatenate(pre_l).astype(np.int32)
        post_a = np.concatenate(post_l).astype(np.int32)
        w_a = np.concatenate(w_l)
        delay_steps = np.full(pre_a.shape[0], int(round(1.5 / dt_ms)), dtype=np.int32)

        lam_step = eta * nu_thr_khz * c_e * dt_ms  # expected Poisson spikes per step
        n_steps = int(round(dur_ms / dt_ms))
        ext_counts = rng.poisson(lam_step, size=(n_steps, n_tot))
        i_ext = ext_counts * j_exc

        p = lif_network_params_from_labels(
            tuple(["E"] * n_e + ["PV"] * n_i),
            lif_overrides={
                "E": {"tau_m_ms": tau_m, "v_thresh_mV": v_th, "v_reset_mV": 10.0, "t_ref_ms": 2.0, "tau_syn_ms": 0.5, "eta_rp_mV": 0.0, "v_min_mV": -1e6, "delta_sra_mV": 0.0},
                "PV": {"tau_m_ms": tau_m, "v_thresh_mV": v_th, "v_reset_mV": 10.0, "t_ref_ms": 2.0, "tau_syn_ms": 0.5, "eta_rp_mV": 0.0, "v_min_mV": -1e6, "delta_sra_mV": 0.0},
            },
            dtype=dtype_str,
        )
        import dataclasses

        p = dataclasses.replace(p, tau_syn_ms=jnp.zeros((n_tot,), jnp.float64 if dtype_str == "float64" else jnp.float32))
        jdtype = jnp.float64 if dtype_str == "float64" else jnp.float32
        out = simulate_lif_edge(
            p.to_lif_params(),
            n_steps=n_steps,
            dt_ms=dt_ms,
            edge_pre=jnp.asarray(pre_a, jnp.int32),
            edge_post=jnp.asarray(post_a, jnp.int32),
            edge_weight=jnp.asarray(w_a, jdtype),
            edge_delay_steps=jnp.asarray(delay_steps, jnp.int32),
            I_ext_pA=jnp.asarray(i_ext, jdtype),
            V0_mV=jnp.zeros((n_tot,), jdtype),
        )
        drop = int(round(200.0 / dt_ms))
        spk = np.asarray(out["spikes"], dtype=np.float64)[drop:]
        pop_rate_hz = np.mean(spk, axis=1) / (dt_ms / 1000.0)
        mean_rate = float(np.mean(pop_rate_hz))
        f_pk, excess = _peak_freq_and_excess(pop_rate_hz, dt_ms / 1000.0, f_min=5.0, f_max=400.0)
        # CV of ISI on active neurons
        cvs = []
        for idx_n in range(min(200, n_e)):
            st = np.where(spk[:, idx_n] > 0.5)[0] * dt_ms
            if st.size >= 4:
                isi = np.diff(st)
                if np.mean(isi) > 0:
                    cvs.append(float(np.std(isi) / np.mean(isi)))
        mean_cv = float(np.mean(cvs)) if cvs else 0.0
        return mean_rate, f_pk, excess, mean_cv, pop_rate_hz

    # 4 Fig. 8 points across 3 seeds
    pts_cfg = {"SR": (3.0, 2.0), "SI_fast": (6.0, 4.0), "AI": (5.0, 2.0), "SI_slow": (4.5, 0.9)}
    res_pts: dict[str, list[tuple[float, float, float, float]]] = {k: [] for k in pts_cfg}
    traces_pts = {}
    for k, (g_v, eta_v) in pts_cfg.items():
        dur_v = 2000.0 if k == "SI_slow" else 1000.0
        for s in (4, 5, 6):
            mr, fpk, exc, cv, pr = _run_brunel(g_v, eta_v, s, dur_ms=dur_v)
            res_pts[k].append((mr, fpk, exc, cv))
            if s == 4:
                traces_pts[k] = pr

    sr_ok = all(r[0] > 100.0 for r in res_pts["SR"])
    si_fast_ok = all(r[1] > 100.0 and r[3] > 0.3 for r in res_pts["SI_fast"])
    ai_ok = all(15.0 < r[0] < 80.0 and r[3] > 0.5 and r[2] < 80.0 for r in res_pts["AI"])
    si_slow_ok = all(r[0] < 20.0 and 5.0 <= r[1] <= 60.0 and r[3] > 0.4 for r in res_pts["SI_slow"])

    # Convergence: dt=0.05 & float64 at AI (seed 4)
    ai_dt05, _, _, ai_cv05, _ = _run_brunel(5.0, 2.0, 4, dt_ms=0.05)
    with jax.enable_x64():
        ai_f64, _, _, _, _ = _run_brunel(5.0, 2.0, 4, dt_ms=0.1, dtype_str="float64")
    ai_f32 = res_pts["AI"][0][0]
    f64_rel = abs(ai_f64 - ai_f32) / max(ai_f32, 1.0)
    dt_rel = abs(ai_dt05 - ai_f32) / max(ai_f32, 1.0)

    # Negative control: g=0 (zero inhibition) destroys AI into runaway > 150 Hz
    r_no_inh, _, _, _, _ = _run_brunel(0.0, 2.0, 4)
    # Boundary control: subthreshold eta=0.3 stays near silent (< 0.5 Hz)
    r_sub, _, _, _, _ = _run_brunel(5.0, 0.3, 4)

    # Determinism
    r_rep, _, _, _, _ = _run_brunel(5.0, 2.0, 4)
    det_diff = abs(r_rep - ai_f32)

    _save_traces(
        trace_dir,
        "R06",
        sr_rate=traces_pts["SR"],
        si_fast_rate=traces_pts["SI_fast"],
        ai_rate=traces_pts["AI"],
        si_slow_rate=traces_pts["SI_slow"],
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R06",
        title="Brunel (2000) — Sparse LIF network dynamical regimes (Fig. 8)",
        citation="Brunel N (2000) J Comput Neurosci 8(3):183-208",
        question="Does the sparse delayed LIF network reproduce SR, SI-fast, AI, and SI-slow dynamical regimes across (g, eta)?",
        equations="tau_m dV/dt = -V + R I_syn(t - D) + R I_ext",
        parameters={"N": n_tot, "C_E": c_e, "C_I": c_i, "tau_m_ms": tau_m, "V_th_mV": v_th, "delay_ms": 1.5},
        units={"V": "mV", "t": "ms", "rate": "Hz", "f_pk": "Hz"},
        jaxfne_operators=["lif_network_params_from_labels", "simulate_lif_edge"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R06]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float32/float64",
        seeds=[4, 5, 6],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api(
                "lif_edge_kernel",
                lif_network_params_from_labels,
                simulate_lif_edge,
                criterion="canonical simulate_lif_edge with axonal delay",
            ),
        ],
        convergence_checks=[
            RubricCheck("ai_dt_halving_stability", dt_rel < 0.25, (ai_f32, ai_dt05), "dt=0.05 within 25% of dt=0.1", "rel"),
            RubricCheck("ai_float32_vs_float64", f64_rel < 0.05, f64_rel, "< 5% rel diff", "rel"),
        ],
        target_checks=[
            RubricCheck("regime_SR", sr_ok, res_pts["SR"], "rate > 100 Hz across 3 seeds", "Hz"),
            RubricCheck("regime_SI_fast", si_fast_ok, res_pts["SI_fast"], "f_pk > 100 Hz & CV > 0.3", "Hz"),
            RubricCheck("regime_AI", ai_ok, res_pts["AI"], "15 < rate < 80 Hz, CV > 0.5 & excess < 80", "Hz"),
            RubricCheck("regime_SI_slow", si_slow_ok, res_pts["SI_slow"], "rate < 20 Hz, 5 <= f_pk <= 60 Hz & CV > 0.4", "Hz"),
        ],
        control_checks=[
            RubricCheck("pos_four_regimes_separated", sr_ok and si_fast_ok and ai_ok and si_slow_ok, True, "all 4 regimes pass", kind="positive"),
            RubricCheck("neg_g_zero_runaway", r_no_inh > 150.0, r_no_inh, "g=0 rate > 150 Hz", "Hz", kind="negative"),
            RubricCheck("bnd_subthreshold_silent", r_sub < 0.5, r_sub, "eta=0.3 rate < 0.5 Hz", "Hz", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "|diff| == 0.0", "Hz"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"res_pts": {k: v[0] for k, v in res_pts.items()}, "r_no_inh": r_no_inh, "r_sub": r_sub},
                "tests/test_foundational_replications.py::test_foundational_replication[R06]",
            ),
        ],
        metrics={"res_pts": {k: v[0] for k, v in res_pts.items()}, "r_no_inh": r_no_inh, "r_sub": r_sub},
    )


def run_r07_wilson_cowan_1972(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R07: Wilson & Cowan (1972) fixed point, bistable hysteresis, and Hopf limit cycle."""
    t0 = time.perf_counter()
    # Set identical sigmoid parameters gain=1.0, effective threshold=4.0 via drive - 4.0, tau_E=10 ms, tau_I=20 ms
    def _wc_sim(w_ee: float, w_ei: float, w_ie: float, w_ii: float, p_e: float, p_i: float,
                r0_e: float = 0.05, r0_i: float = 0.05, dt_ms: float = 0.25, n_steps: int = 2000):
        pre = np.asarray([0, 1, 0, 1], np.int32)
        post = np.asarray([0, 0, 1, 1], np.int32)
        w = np.asarray([w_ee, -w_ei, w_ie, -w_ii], np.float64)
        delays = np.ones((4,), np.int32)
        drv = np.asarray([p_e - 4.0, p_i - 4.0], np.float64)
        p = RateNetworkParams(
            tau_ms=np.asarray([10.0, 20.0], np.float64),
            transfer=("sigmoid", "sigmoid"),
            gain=np.asarray([1.0, 1.0], np.float64),
            sigma=np.zeros((2,), np.float64),
            r0=np.asarray([r0_e, r0_i], np.float64),
            drive=drv,
            sign=np.asarray([1.0, -1.0], np.float64),
            W=np.zeros((0, 0), np.float64),
            labels=("E", "PV"),
        )
        out = simulate_rate_edge(
            p, n_steps=n_steps, dt_ms=dt_ms,
            edge_pre=pre, edge_post=post, edge_weight=w, edge_delay_steps=delays,
            drive=drv,
        )
        return np.asarray(out["rates"], dtype=np.float64)

    # 1. Monostable fixed point vs analytic root (rate_transfer sigmoid is 2 / (1 + exp(-x)))
    r_mono = _wc_sim(2.0, 1.0, 1.0, 0.0, p_e=3.0, p_i=1.0, n_steps=3000)
    e_star, i_star = float(r_mono[-1, 0]), float(r_mono[-1, 1])
    def _sig(x: float) -> float:
        return float(2.0 / (1.0 + np.exp(-(x - 4.0))))

    fp_res = max(abs(e_star - _sig(2.0 * e_star - 1.0 * i_star + 3.0)), abs(i_star - _sig(1.0 * e_star + 1.0)))

    # 2. Bistable hysteresis (un-coupled I, w_EE = 6.0 on [0, 2] sigmoid -> complete closed loop over [-10, 4])
    p_sweep = np.linspace(-10.0, 4.0, 29)
    up_e, down_e = [], []
    r_cur = 0.01
    for pe in p_sweep:
        r_sim = _wc_sim(6.0, 0.0, 0.0, 0.0, p_e=float(pe), p_i=0.0, r0_e=r_cur, n_steps=1200)
        r_cur = float(r_sim[-1, 0])
        up_e.append(r_cur)
    r_cur = 1.99
    for pe in reversed(p_sweep):
        r_sim = _wc_sim(6.0, 0.0, 0.0, 0.0, p_e=float(pe), p_i=0.0, r0_e=r_cur, n_steps=1200)
        r_cur = float(r_sim[-1, 0])
        down_e.append(r_cur)
    down_e = list(reversed(down_e))
    hyst_gap = float(np.max(np.abs(np.array(down_e) - np.array(up_e))))
    hyst_closed = up_e[0] < 0.25 and up_e[-1] > 1.75 and down_e[0] < 0.25 and down_e[-1] > 1.75 and hyst_gap > 1.0

    # 3. Hopf limit cycle (weights scaled 0.5x for [0, 2] sigmoid: w_EE=8, w_EI=6, w_IE=7.5, w_II=1.5, P_E=1.25)
    r_lc = _wc_sim(8.0, 6.0, 7.5, 1.5, p_e=1.25, p_i=0.0, dt_ms=0.25, n_steps=3000)
    lc_amp = float(np.max(r_lc[1000:, 0]) - np.min(r_lc[1000:, 0]))
    f_lc, _ = _peak_freq_and_excess(r_lc[1000:, 0], 0.25 / 1000.0, f_min=2.0, f_max=100.0)

    # dt convergence on limit cycle trajectory
    fp_errs = []
    for dt_c in (0.5, 0.25, 0.125):
        r_c = _wc_sim(8.0, 6.0, 7.5, 1.5, p_e=1.25, p_i=0.0, dt_ms=dt_c, n_steps=int(round(200.0 / dt_c)))
        fp_errs.append(float(r_c[-1, 0]))
    lc_ref = _wc_sim(8.0, 6.0, 7.5, 1.5, p_e=1.25, p_i=0.0, dt_ms=0.0625, n_steps=3200)[-1, 0]
    conv_errs = [abs(v - float(lc_ref)) for v in fp_errs]
    dt_conv = conv_errs[0] > conv_errs[1] > conv_errs[2] and conv_errs[2] < 1e-2

    # Negative control: w_EI = 0 abolishes limit cycle
    r_no_ei = _wc_sim(8.0, 0.0, 7.5, 1.5, p_e=1.25, p_i=0.0, dt_ms=0.25, n_steps=3000)
    no_ei_amp = float(np.max(r_no_ei[1000:, 0]) - np.min(r_no_ei[1000:, 0]))

    # Boundary control: negative drive P_E = -5 settles to < 0.05
    r_low = _wc_sim(8.0, 6.0, 7.5, 1.5, p_e=-5.0, p_i=0.0, dt_ms=0.25, n_steps=2000)
    low_end = float(r_low[-1, 0])

    # Determinism
    r_rep = _wc_sim(8.0, 6.0, 7.5, 1.5, p_e=1.25, p_i=0.0, dt_ms=0.25, n_steps=3000)
    det_diff = float(np.max(np.abs(r_rep - r_lc)))

    _save_traces(
        trace_dir,
        "R07",
        p_sweep=p_sweep,
        up_e=np.asarray(up_e),
        down_e=np.asarray(down_e),
        r_lc=r_lc,
        r_no_ei=r_no_ei,
        dt_errs=np.asarray(conv_errs),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R07",
        title="Wilson & Cowan (1972) — Population fixed points, hysteresis & limit cycles",
        citation="Wilson HR, Cowan JD (1972) Biophys J 12(1):1-24",
        question="Does the canonical rate emitter reproduce monostable fixed points, bistable hysteresis, and Hopf limit-cycle oscillations?",
        equations="tau_E dE/dt = -E + S(w_EE E - w_EI I + P_E);  tau_I dI/dt = -I + S(w_IE E - w_II I + P_I)",
        parameters={"tau_E_ms": 10.0, "tau_I_ms": 20.0, "theta": 4.0, "gain": 1.0},
        units={"r": "norm", "t": "ms", "f": "Hz"},
        jaxfne_operators=["RateNetworkParams", "simulate_rate_edge"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R07]",
        git_sha=git_sha,
        backend="cpu",
        dtype="float64",
        seeds=[0],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api("rate_edge_sigmoid", RateNetworkParams, simulate_rate_edge, criterion="canonical simulate_rate_edge nonlin='sigmoid'"),
        ],
        convergence_checks=[
            RubricCheck("dt_refinement_monotonic", dt_conv, conv_errs, "err(0.5) > err(0.25) > err(0.125) & < 1e-2", "norm"),
        ],
        target_checks=[
            RubricCheck("monostable_fixed_point", fp_res < 1e-3, fp_res, "fixed-point residual < 1e-3", "norm"),
            RubricCheck("bistable_hysteresis_gap", hyst_closed, hyst_gap, "closed loop & max |down - up| > 1.0", "norm"),
            RubricCheck("hopf_limit_cycle", lc_amp > 0.1 and 5.0 < f_lc < 60.0, (lc_amp, f_lc), "amp > 0.1 & f in (5, 60) Hz", "Hz"),
        ],
        control_checks=[
            RubricCheck("pos_coupled_limit_cycle", lc_amp > 0.1, lc_amp, "amp > 0.1", "norm", kind="positive"),
            RubricCheck("neg_wei_zero_kills_oscillation", no_ei_amp < 1e-3, no_ei_amp, "amp < 1e-3", "norm", kind="negative"),
            RubricCheck("bnd_negative_drive_rest", low_end < 0.05, low_end, "r_end < 0.05", "norm", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "norm"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"fp_res": fp_res, "hyst_gap": hyst_gap, "lc_amp": lc_amp, "f_lc_hz": f_lc},
                "tests/test_foundational_replications.py::test_foundational_replication[R07]",
            ),
        ],
        metrics={"fp_res": fp_res, "hyst_gap": hyst_gap, "lc_amp": lc_amp, "f_lc_hz": f_lc},
    )


def run_r08_jansen_rit_1995(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R08: Jansen & Rit (1995) Fig. 3 C-sweep across alpha and spike-wave regimes."""
    t0 = time.perf_counter()
    dt_ms = 0.1
    drop = 10000     # 1000 ms transient

    c_vals = [68.0, 128.0, 135.0, 270.0, 675.0, 1350.0]
    seeds = [10, 11, 12, 13, 14]

    def _run_jr(c_val: float, seed: int, dt_c: float = 0.1, dur_ms: float = 4000.0, sigma: float = 22.0):
        rng = np.random.default_rng(seed)
        n_s = int(round(dur_ms / dt_c))
        h_s = max(1, int(round(2.0 / dt_c)))
        n_h = (n_s + h_s - 1) // h_s
        p_hold = 220.0 + sigma * rng.standard_normal(n_h)
        p_in = np.repeat(p_hold, h_s)[:n_s].astype(np.float32)
        out = simulate_jansen_rit(
            A=3.25, B=22.0, a=100.0, b=50.0,
            C1=c_val, C2=0.8 * c_val, C3=0.25 * c_val, C4=0.25 * c_val,
            e0=2.5, v0=6.0, r=0.56,
            dt=dt_c / 1000.0, n_steps=n_s, drive=p_in,
        )
        eeg = np.asarray(out["eeg"], dtype=np.float64)
        return eeg

    class_pass = True
    osc_128_vals, osc_135_vals = [], []
    f_270_vals, f_675_vals = [], []
    mean_135_vals = []
    eeg_samples = {}
    for seed in seeds:
        row_classes = []
        for c_val in c_vals:
            eeg = _run_jr(c_val, seed)[drop:]
            if seed == 10:
                eeg_samples[str(int(c_val))] = eeg[:10000]
            sd = float(np.std(eeg))
            x = eeg - np.mean(eeg)
            freqs = np.fft.rfftfreq(x.size, d=dt_ms / 1000.0)
            psd = np.abs(np.fft.rfft(x)) ** 2
            band = (freqs >= 1.0) & (freqs <= 50.0)
            fb, pb = freqs[band], psd[band]
            k_pk = int(np.argmax(pb))
            f_pk = float(fb[k_pk])
            near = np.abs(fb - f_pk) <= 1.5
            osc = float(pb[near].sum() / pb.sum()) if pb.sum() > 0 else 0.0
            if osc < 0.4:
                cls = "noise"
            elif 8.0 <= f_pk <= 13.0:
                cls = "alpha"
            elif f_pk < 8.0 and sd >= 5.0:
                cls = "spike-wave"
            else:
                cls = "other"
            row_classes.append(cls)
            if c_val == 128.0:
                osc_128_vals.append(osc)
            elif c_val == 135.0:
                osc_135_vals.append(osc)
                mean_135_vals.append(float(np.mean(eeg)))
            elif c_val == 270.0:
                f_270_vals.append(f_pk)
            elif c_val == 675.0:
                f_675_vals.append(f_pk)
        if row_classes != ["noise", "alpha", "alpha", "spike-wave", "spike-wave", "noise"]:
            class_pass = False

    osc_order_ok = all(o135 > o128 for o135, o128 in zip(osc_135_vals, osc_128_vals))
    f_order_ok = all(f675 < f270 for f675, f270 in zip(f_675_vals, f_270_vals))
    mean_135_ok = all(5.0 <= m <= 10.0 for m in mean_135_vals)

    # RK4 dt convergence (deterministic p=220, C=135)
    with jax.enable_x64():
        ref_eeg = np.asarray(
            simulate_jansen_rit(
                A=3.25, B=22.0, a=100.0, b=50.0,
                C1=135.0, C2=0.8 * 135.0, C3=0.25 * 135.0, C4=0.25 * 135.0,
                e0=2.5, v0=6.0, r=0.56,
                dt=0.05 / 1000.0, n_steps=2000, drive=np.full((2000,), 220.0, np.float64),
            )["eeg"],
            dtype=np.float64,
        )
        rk4_errs = []
        for dt_c in (2.0, 1.0, 0.5):
            stride = int(round(dt_c / 0.05))
            n_s = int(round(100.0 / dt_c))
            ec = np.asarray(
                simulate_jansen_rit(
                    A=3.25, B=22.0, a=100.0, b=50.0,
                    C1=135.0, C2=0.8 * 135.0, C3=0.25 * 135.0, C4=0.25 * 135.0,
                    e0=2.5, v0=6.0, r=0.56,
                    dt=dt_c / 1000.0, n_steps=n_s, drive=np.full((n_s,), 220.0, np.float64),
                )["eeg"],
                dtype=np.float64,
            )
            m_len = min(ec.shape[0], ref_eeg[stride - 1 :: stride].shape[0])
            rk4_errs.append(float(np.max(np.abs(ec[:m_len] - ref_eeg[stride - 1 :: stride][:m_len]))))
    rk4_conv = rk4_errs[0] > rk4_errs[1] > rk4_errs[2] and rk4_errs[2] < 1e-2

    # Negative control: C=1e-6 uncoupled has vanishing EEG amplitude
    eeg_c0 = _run_jr(1e-6, 10)[drop:]
    sd_c0 = float(np.std(eeg_c0))
    # Boundary control: deterministic constant input sigma=0 at C=135 produces clean alpha limit cycle
    eeg_det135 = _run_jr(135.0, 10, sigma=0.0)[drop:]
    f_det135, exc_det135 = _peak_freq_and_excess(eeg_det135, dt_ms / 1000.0, f_min=1.0, f_max=50.0)

    # Determinism
    eeg_rep = _run_jr(135.0, 10)[drop:]
    det_diff = float(np.max(np.abs(eeg_rep[:10000] - eeg_samples["135"])))

    _save_traces(
        trace_dir,
        "R08",
        c_vals=np.asarray(c_vals),
        eeg_68=eeg_samples["68"],
        eeg_135=eeg_samples["135"],
        eeg_270=eeg_samples["270"],
        eeg_675=eeg_samples["675"],
        rk4_errs=np.asarray(rk4_errs),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R08",
        title="Jansen & Rit (1995) — Neural mass alpha & spike-wave bifurcations (Fig. 3)",
        citation="Jansen BH, Rit VG (1995) Biol Cybern 73(4):357-366",
        question="Does the RK4 Jansen-Rit column reproduce the Fig. 3 C-sweep regime sequence and frequency/level relationships?",
        equations="y'' = H_e/tau_e S(...) - 2/tau_e y' - 1/tau_e^2 y  (three coupled second-order PSP blocks)",
        parameters={"C_sweep": c_vals, "dt_ms": dt_ms, "p_mean_Hz": 220.0, "p_sd_Hz": 22.0},
        units={"eeg_mV": "mV", "t": "ms", "f": "Hz"},
        jaxfne_operators=["check_jansen_rit_params", "simulate_jansen_rit"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R08]",
        git_sha=git_sha,
        backend=jax.default_backend(),
        dtype="float32/float64",
        seeds=seeds,
        wall_s=wall_s,
        source_checks=[
            check_canonical_api("jansen_rit_rk4_kernel", simulate_jansen_rit, criterion="canonical simulate_jansen_rit RK4"),
        ],
        convergence_checks=[
            RubricCheck("rk4_dt_convergence", rk4_conv, rk4_errs, "err(2.0) > err(1.0) > err(0.5) & < 1e-2 mV", "mV"),
        ],
        target_checks=[
            RubricCheck("fig3_regime_sequence_5seeds", class_pass, True, "noise,alpha,alpha,spike-wave,spike-wave,noise on 5/5 seeds"),
            RubricCheck("osc_135_gt_128", osc_order_ok, (osc_128_vals[0], osc_135_vals[0]), "osc(135) > osc(128)"),
            RubricCheck("freq_675_lt_270", f_order_ok, (f_270_vals[0], f_675_vals[0]), "f(675) < f(270)", "Hz"),
            RubricCheck("mean_eeg_135_band", mean_135_ok, mean_135_vals, "mean in [5, 10] mV", "mV"),
        ],
        control_checks=[
            RubricCheck("pos_alpha_135", class_pass and mean_135_ok, mean_135_vals[0], "alpha in [5, 10] mV", "mV", kind="positive"),
            RubricCheck("neg_c_zero_no_oscillation", sd_c0 < 0.25, sd_c0, "C=1e-6 std < 0.25 mV", "mV", kind="negative"),
            RubricCheck("bnd_deterministic_alpha_limit_cycle", 8.0 <= f_det135 <= 13.0 and exc_det135 > 10.0, (f_det135, exc_det135), "8<=f<=13 Hz & excess > 10", "Hz", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "mV"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"osc_128": osc_128_vals, "osc_135": osc_135_vals, "f_270": f_270_vals, "f_675": f_675_vals, "rk4_errs": rk4_errs},
                "tests/test_foundational_replications.py::test_foundational_replication[R08]",
            ),
        ],
        metrics={"osc_128": osc_128_vals, "osc_135": osc_135_vals, "f_270": f_270_vals, "f_675": f_675_vals, "rk4_errs": rk4_errs},
    )


def run_r09_mejias_2016(
    git_sha: str, trace_dir: Path | None = None
) -> ReplicationResult:
    """R09: Mejias et al. (2016) laminar frequency separation & interlaminar coupling."""
    t0 = time.perf_counter()
    # 4 populations: 0=L2/3 E, 1=L2/3 I, 2=L5/6 E, 3=L5/6 I
    pre = np.asarray([0, 1, 0, 1, 2, 3, 2, 3, 0, 2, 2], np.int32)
    post = np.asarray([0, 0, 1, 1, 2, 2, 3, 3, 2, 1, 0], np.int32)
    def _run_laminar(seed: int, inter_scale: float = 1.0, infra_drive: float = 1.25, dt_ms: float = 0.1, sigma_v: float = 0.02):
        n_steps = int(round(3000.0 / dt_ms))
        delays = np.full((11,), max(1, int(round(0.2 / dt_ms))), np.int32)
        w = np.asarray(
            [
                8.0, -6.0, 7.5, -1.5,   # L2/3 E-I Hopf gamma oscillator (~40 Hz)
                8.0, -6.0, 7.5, -1.5,   # L5/6 E-I Hopf alpha oscillator (~10 Hz)
                0.8 * inter_scale,      # L2/3 E -> L5/6 E
                0.45 * inter_scale,     # L5/6 E -> L2/3 I (moderate downward inhibition; preserves global gamma peak in L2/3)
                0.25 * inter_scale,     # L5/6 E -> L2/3 E (weak feedback)
            ],
            np.float64,
        )
        drv = np.asarray([1.25 - 4.0, -4.0, infra_drive - 4.0, -4.0], np.float64)
        p = RateNetworkParams(
            tau_ms=np.asarray([2.0, 4.0, 9.0, 18.0], np.float64),
            transfer=("sigmoid", "sigmoid", "sigmoid", "sigmoid"),
            gain=np.asarray([1.0, 1.0, 1.0, 1.0], np.float64),
            sigma=np.full((4,), sigma_v, np.float64),
            r0=np.asarray([0.1, 0.1, 0.1, 0.1], np.float64),
            drive=drv,
            sign=np.asarray([1.0, -1.0, 1.0, -1.0], np.float64),
            W=np.zeros((0, 0), np.float64),
            labels=("E", "PV", "E", "PV"),
        )
        out = simulate_rate_edge(
            p, n_steps=n_steps, dt_ms=dt_ms,
            edge_pre=pre, edge_post=post, edge_weight=w, edge_delay_steps=delays,
            drive=drv, seed=seed,
        )
        drop = int(round(500.0 / dt_ms))
        r = np.asarray(out["rates"], dtype=np.float64)[drop:]
        f_sup, _ = _peak_freq_and_excess(r[:, 0], dt_ms / 1000.0, f_min=2.0, f_max=100.0)
        f_inf, _ = _peak_freq_and_excess(r[:, 2], dt_ms / 1000.0, f_min=2.0, f_max=30.0)
        # Alpha-band power in L2/3 E (6-18 Hz) and mean L2/3 E rate
        x = r[:, 0] - np.mean(r[:, 0])
        freqs = np.fft.rfftfreq(x.size, d=dt_ms / 1000.0)
        psd = np.abs(np.fft.rfft(x)) ** 2 / x.size
        alpha_mask = (freqs >= 6.0) & (freqs <= 18.0)
        l23_alpha_pwr = float(np.sum(psd[alpha_mask]))
        l23_mean_rate = float(np.mean(r[:, 0]))
        return f_sup, f_inf, l23_alpha_pwr, l23_mean_rate, r

    coupled = [_run_laminar(s, inter_scale=1.0) for s in (1, 2, 3)]
    iso = [_run_laminar(s, inter_scale=0.0) for s in (1, 2, 3)]
    f_sups = [c[0] for c in coupled]
    f_infs = [c[1] for c in coupled]
    alpha_coupled = [c[2] for c in coupled]
    alpha_iso = [c[2] for c in iso]

    # Top-down modulation: raising infra drive lowers L2/3 E mean rate (Mejias Fig. 3C)
    _, _, _, r23_low_inf, _ = _run_laminar(1, inter_scale=1.0, infra_drive=0.5)
    _, _, _, r23_hi_inf, _ = _run_laminar(1, inter_scale=1.0, infra_drive=3.0)

    # dt convergence (deterministic sigma=0, constant 0.2 ms delay, dt = 0.1 -> 0.05 -> 0.025 ms)
    f_sup_dt0, f_inf_dt0, _, _, _ = _run_laminar(1, inter_scale=1.0, dt_ms=0.1, sigma_v=0.0)
    f_sup_dt1, f_inf_dt1, _, _, _ = _run_laminar(1, inter_scale=1.0, dt_ms=0.05, sigma_v=0.0)
    f_sup_dt2, f_inf_dt2, _, _, _ = _run_laminar(1, inter_scale=1.0, dt_ms=0.025, sigma_v=0.0)
    d01 = abs(f_sup_dt1 - f_sup_dt0)
    d12 = abs(f_sup_dt2 - f_sup_dt1)
    dt_stable = d12 <= d01 and d12 < 5.0 and abs(f_inf_dt2 - f_inf_dt1) < 2.0

    # Determinism
    f_rep, _, _, _, r_rep = _run_laminar(1, inter_scale=1.0)
    det_diff = float(np.max(np.abs(r_rep - coupled[0][4])))

    _save_traces(
        trace_dir,
        "R09",
        r_coupled=coupled[0][4][:3000],
        r_iso=iso[0][4][:3000],
        f_sups=np.asarray(f_sups),
        f_infs=np.asarray(f_infs),
        alpha_coupled=np.asarray(alpha_coupled),
        alpha_iso=np.asarray(alpha_iso),
    )

    wall_s = time.perf_counter() - t0
    return ReplicationResult(
        paper_id="R09",
        title="Mejias et al. (2016) — Laminar gamma/alpha separation & interlaminar coupling",
        citation="Mejias JF, Murray JD, Kennedy H, Wang X-J (2016) Sci Adv 2(11):e1601335",
        question="Does the 4-population laminar rate circuit separate supragranular gamma from infragranular alpha and reproduce interlaminar alpha injection and downward suppression?",
        equations="tau_l dr_l/dt = -r_l + S_sig(sum_m W_lm r_m + I_l + xi_l)",
        parameters={"tau_ms": [2.0, 4.0, 9.0, 18.0], "dt_ms": 0.1, "nonlin": "sigmoid"},
        units={"r": "norm", "t": "ms", "f": "Hz"},
        jaxfne_operators=["RateNetworkParams", "simulate_rate_edge"],
        test_node_id="tests/test_foundational_replications.py::test_foundational_replication[R09]",
        git_sha=git_sha,
        backend="cpu",
        dtype="float64",
        seeds=[1, 2, 3],
        wall_s=wall_s,
        source_checks=[
            check_canonical_api("laminar_rate_circuit", RateNetworkParams, simulate_rate_edge, criterion="4-pop L2/3 + L5/6 via simulate_rate_edge"),
        ],
        convergence_checks=[
            RubricCheck("dt_halving_freq_stability", dt_stable, (f_sup_dt0, f_sup_dt1, f_sup_dt2, f_inf_dt1, f_inf_dt2), "df_sup(0.05->0.025) <= df(0.1->0.05) & < 5 Hz", "Hz"),
        ],
        target_checks=[
            RubricCheck("laminar_frequency_separation", all(25.0 <= fs <= 80.0 and 5.0 <= fi <= 22.0 for fs, fi in zip(f_sups, f_infs)), list(zip(f_sups, f_infs)), "supra in [25,80] Hz & infra in [5,22] Hz", "Hz"),
            RubricCheck("interlaminar_alpha_injection", all(ac > ai * 2.0 for ac, ai in zip(alpha_coupled, alpha_iso)), list(zip(alpha_coupled, alpha_iso)), "coupled L2/3 alpha > 2x isolated"),
            RubricCheck("downward_suppression", r23_hi_inf < r23_low_inf, (r23_low_inf, r23_hi_inf), "high infra drive lowers L2/3 E rate"),
        ],
        control_checks=[
            RubricCheck("pos_coupled_alpha_injection", alpha_coupled[0] > alpha_iso[0] * 2.0, alpha_coupled[0] / max(alpha_iso[0], 1e-12), "> 2x", "ratio", kind="positive"),
            RubricCheck("neg_uncoupled_no_alpha_injection", alpha_iso[0] < alpha_coupled[0] * 0.5, alpha_iso[0], "< 0.5 * coupled", kind="negative"),
            RubricCheck("bnd_isolated_intrinsic_bands", 25.0 <= iso[0][0] <= 80.0 and 5.0 <= iso[0][1] <= 22.0, (iso[0][0], iso[0][1]), "isolated layers keep gamma & alpha", "Hz", kind="boundary"),
        ],
        provenance_checks=[
            RubricCheck("deterministic_repeat", det_diff == 0.0, det_diff, "max |diff| == 0.0", "norm"),
        ],
        verification_checks=[
            check_verification_integrity(
                {"f_sups": f_sups, "f_infs": f_infs, "alpha_coupled": alpha_coupled, "alpha_iso": alpha_iso},
                "tests/test_foundational_replications.py::test_foundational_replication[R09]",
            ),
        ],
        metrics={"f_sups": f_sups, "f_infs": f_infs, "alpha_coupled": alpha_coupled, "alpha_iso": alpha_iso},
    )
