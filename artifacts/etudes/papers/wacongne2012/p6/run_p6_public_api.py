"""Prospective P6 public-API qualification for Wacongne, Changeux & Dehaene (2012).

Runs:
1. Public-API single-cell RS/FS parity and recurrent E/I subcircuit checks through
   ``jaxfne.construct(...)`` + ``.simulate(...)``.
2. Fresh held-out seeds ``[100, 101, 102]`` on ``WacongneConfig`` (disjoint from
   historical ``v0.5.15`` seeds ``0..7``) for Oddball (V1), Alternating (V3),
   Omission (V5), Fig. 9 negative control (V7-FIG9-NEG), and literal L0 (V0-LITERAL-L0).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jaxfne as jtfne  # noqa: E402
from artifacts.etudes.papers.wacongne2012.wacongne2012_api import (  # noqa: E402
    WacongneConfig,
    build_network,
    STANDARD_SELECTIONS,
    make_tone_schedule,
    select_standards,
    simulate_protocol,
    simulate_single_neuron,
)

assert "site-packages" not in jtfne.__file__, ("P-025: jaxfne resolved outside repo", jtfne.__file__)


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def parity_ok(api_spikes: int, ref_spikes: int, tol: int) -> bool:
    """Spike-count parity: the counts differ by at most ``tol``."""
    return abs(int(api_spikes) - int(ref_spikes)) <= int(tol)


def run_public_api_checks(declared_rule: bool = False) -> dict[str, Any]:
    """Verify jaxfne.construct() + .simulate() parity for RS, FS, and E/I subcircuit.

    The default is the check as first recorded: FS at dt 0.1 ms, a spike-count
    difference of at most 1 counts as a match. ``declared_rule=True`` applies
    what ``prereg/P3_v1_prospective.md`` declares: FS at dt 0.5 ms and an
    exact match (difference 0) for RS and FS.
    """
    tol = 0 if declared_rule else 1
    fs_dt = 0.5 if declared_rule else 0.1
    # 1. RS single-cell via public API vs reference izhikevich_step
    cfg_rs = (
        jtfne.configuration()
        .network(name="wacongne_rs", kind="cortical_column", n=1, cell_types={"E": 1.0})
        .emitter(family="izhikevich")
        .cell_params({"cell_type": "E"}, {"a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0, "drive": 10.0})
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="p", modes=["spikes", "V_m"])
    )
    sig_rs = jtfne.construct(cfg_rs).simulate(jtfne.Simulation(duration_ms=200.0, dt_ms=0.5, seed=0))
    rs_api_spikes = int(np.sum(np.asarray(sig_rs.spikes) > 0))
    rs_ref_v, rs_ref_spk = simulate_single_neuron(
        400, jnp.full((400,), 10.0), a=0.02, b=0.2, c=-65.0, d=8.0, dt_ms=0.5
    )
    rs_ref_spikes = int(np.sum(np.asarray(rs_ref_spk) > 0))
    rs_finite = bool(np.all(np.isfinite(np.asarray(sig_rs.V_m))) and np.all(np.isfinite(np.asarray(rs_ref_v))))

    # 2. FS single-cell via public API vs reference izhikevich_step (dt=0.1 ms step-converged parity)
    cfg_fs = (
        jtfne.configuration()
        .network(name="wacongne_fs", kind="cortical_column", n=1, cell_types={"PV": 1.0})
        .emitter(family="izhikevich")
        .cell_params({"cell_type": "PV"}, {"a": 0.1, "b": 0.2, "c": -65.0, "d": 2.0, "drive": 10.0})
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="p", modes=["spikes", "V_m"])
    )
    fs_steps = int(round(200.0 / fs_dt))
    sig_fs = jtfne.construct(cfg_fs).simulate(jtfne.Simulation(duration_ms=200.0, dt_ms=fs_dt, seed=0))
    fs_api_spikes = int(np.sum(np.asarray(sig_fs.spikes) > 0))
    _, fs_ref_spk = simulate_single_neuron(
        fs_steps, jnp.full((fs_steps,), 10.0), a=0.1, b=0.2, c=-65.0, d=2.0, dt_ms=fs_dt
    )
    fs_ref_spikes = int(np.sum(np.asarray(fs_ref_spk) > 0))

    # 3. 200-neuron recurrent E/I cortical column via public API
    cfg_ei = (
        jtfne.configuration()
        .network(name="wacongne_ei", kind="cortical_column", n=200, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="p", modes=["spikes", "V_m"])
    )
    sig_ei = jtfne.construct(cfg_ei).simulate(
        jtfne.Simulation(
            duration_ms=200.0,
            dt_ms=0.5,
            seed=100,
            gaussian_drive={"std_by_cell_type": {"E": 4.0, "PV": 3.0}},
        )
    )
    spk_ei = np.asarray(sig_ei.spikes)
    vm_ei = np.asarray(sig_ei.V_m)
    e_hz = float(np.mean(spk_ei[:, :160]) * 1000.0 / 0.5)
    i_hz = float(np.mean(spk_ei[:, 160:]) * 1000.0 / 0.5)
    ei_finite = bool(np.all(np.isfinite(vm_ei)) and np.all(np.isfinite(spk_ei)))

    return {
        "P6-API-RS": {
            "verdict": "pass" if (rs_finite and rs_api_spikes > 0 and parity_ok(rs_api_spikes, rs_ref_spikes, tol)) else "fail",
            "api_spikes": rs_api_spikes,
            "ref_spikes": rs_ref_spikes,
            "diff": abs(rs_api_spikes - rs_ref_spikes),
            "finite": rs_finite,
            "dt_ms": 0.5,
            "tolerance": tol,
        },
        "P6-API-FS": {
            "verdict": "pass" if (fs_api_spikes > rs_api_spikes and parity_ok(fs_api_spikes, fs_ref_spikes, tol)) else "fail",
            "api_spikes": fs_api_spikes,
            "ref_spikes": fs_ref_spikes,
            "diff": abs(fs_api_spikes - fs_ref_spikes),
            "dt_ms": fs_dt,
            "tolerance": tol,
        },
        "P6-API-EI": {
            "verdict": "pass" if (ei_finite and 0.0 < e_hz < 100.0 and 0.0 < i_hz < 150.0) else "fail",
            "e_hz": e_hz,
            "i_hz": i_hz,
            "finite": ei_finite,
        },
    }


def _epoch_indices(t_ms: float, lo_ms: float, hi_ms: float, dt_ms: float) -> slice:
    return slice(int(round((t_ms + lo_ms) / dt_ms)), int(round((t_ms + hi_ms) / dt_ms)))


def run_fresh_seed_protocols(seeds: list[int], standard_selection: str = "early") -> dict[str, Any]:
    """Run fresh held-out seeds [100, 101, 102] under frozen WacongneConfig + negative controls.

    ``standard_selection`` ``"early"`` takes the first standards of the run (the
    selection behind ``score_p6.json``); ``"time_matched"`` takes standards
    beside the deviants and repeats (``select_standards``).
    """
    cfg = WacongneConfig(dt_ms=0.5)
    dt = cfg.dt_ms

    # V1 Oddball (10%, 160 tones, 200 ms SOA)
    rng_odd = np.random.default_rng(1010)
    odd_seq = ["B" if rng_odd.random() < 0.10 else "A" for _ in range(160)]
    odd_t = [100.0 + i * 200.0 for i in range(160)]
    odd_dev_idx = [i for i in range(40, 160) if odd_seq[i] == "B"]
    odd_std_pool = [i for i in range(40, 160) if odd_seq[i] == "A" and i > 0 and odd_seq[i - 1] == "A"]
    odd_std_idx = select_standards(odd_std_pool, odd_dev_idx, len(odd_dev_idx), standard_selection)
    dev_d_rates, std_d_rates = [], []
    pb_nmda, pa_nmda = [], []
    for s in seeds:
        net = build_network(cfg, seed=s)
        total_ms = odd_t[-1] + 250.0
        n_steps = int(round(total_ms / dt))
        sched = make_tone_schedule(n_steps, dt, list(zip(odd_t, odd_seq)), tone_amp=cfg.tone_amp, tone_dur_ms=cfg.tone_dur_ms)
        res = simulate_protocol(cfg, net, sched, seed=s + 1000, plasticity_on=True)
        d_b = np.mean([np.mean(res["rate_D_B"][_epoch_indices(odd_t[i], 0.0, 100.0, dt)]) for i in odd_dev_idx])
        d_a = np.mean([np.mean(res["rate_D_A"][_epoch_indices(odd_t[i], 0.0, 100.0, dt)]) for i in odd_std_idx])
        nb = np.mean([np.max(res["I_NMDA_P_B"][_epoch_indices(odd_t[i], 0.0, 150.0, dt)]) for i in odd_dev_idx])
        na = np.mean([np.max(res["I_NMDA_P_A"][_epoch_indices(odd_t[i], 0.0, 150.0, dt)]) for i in odd_std_idx])
        dev_d_rates.append(float(d_b))
        std_d_rates.append(float(d_a))
        pb_nmda.append(float(nb))
        pa_nmda.append(float(na))
    v1_pass = all(d > st and nb > na for d, st, nb, na in zip(dev_d_rates, std_d_rates, pb_nmda, pa_nmda))

    # V3 Alternating (ABAB with rare AAA, 240 tones, 200 ms SOA, matching Fig. 5 0-60 ms window)
    alt_seq = ["A" if i % 2 == 0 else "B" for i in range(240)]
    rep_idx = list(range(41, 236, 24))
    for idx in rep_idx:
        alt_seq[idx] = "A"
    alt_pool = [i for i in range(42, 238, 2) if i not in rep_idx and (i - 1) not in rep_idx and (i + 1) not in rep_idx]
    alt_idx = select_standards(alt_pool, rep_idx, len(rep_idx) * 2, standard_selection)
    alt_t = [100.0 + i * 200.0 for i in range(240)]
    aaa_d, ab_d, aaa_n, ab_n = [], [], [], []
    for s in seeds:
        net = build_network(cfg, seed=s)
        total_ms = alt_t[-1] + 250.0
        n_steps = int(round(total_ms / dt))
        sched = make_tone_schedule(n_steps, dt, list(zip(alt_t, alt_seq)), tone_amp=cfg.tone_amp, tone_dur_ms=cfg.tone_dur_ms)
        res = simulate_protocol(cfg, net, sched, seed=s + 2000, plasticity_on=True)
        aaa_d.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_indices(alt_t[i], 0.0, 60.0, dt)]) for i in rep_idx])))
        ab_d.append(float(np.mean([np.mean(res["rate_D_A"][_epoch_indices(alt_t[i], 0.0, 60.0, dt)]) for i in alt_idx])))
        aaa_n.append(float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_indices(alt_t[i], 10.0, 120.0, dt)]) for i in rep_idx])))
        ab_n.append(float(np.mean([np.mean(res["I_NMDA_P_A"][_epoch_indices(alt_t[i], 10.0, 120.0, dt)]) for i in alt_idx])))
    v3_pass = all(ad > bd and an > bn for ad, bd, an, bn in zip(aaa_d, ab_d, aaa_n, ab_n))

    # V5 Omission (AB training -> A-only omission vs A-only control for P_B, and vs AB-present for D_B)
    omit_seq, omit_t, omit_b_t, pres_seq, pres_t = [], [], [], [], []
    t_cur = 100.0
    for p_i in range(80):
        omit_seq.append("A")
        omit_t.append(t_cur)
        pres_seq.append("A")
        pres_t.append(t_cur)
        pres_seq.append("B")
        pres_t.append(t_cur + 150.0)
        if p_i < 50 or p_i not in {55, 61, 67, 73}:
            omit_seq.append("B")
            omit_t.append(t_cur + 150.0)
        else:
            omit_b_t.append(t_cur + 150.0)
        t_cur += 550.0
    ctrl_seq, ctrl_t = ["A"] * 80, [100.0 + i * 550.0 for i in range(80)]
    ctrl_b_t = [ctrl_t[i] + 150.0 for i in [55, 61, 67, 73]]
    pb_ab_om, pb_a_ctrl, db_ab_om, db_ab_pres = [], [], [], []
    n_om_steps = int(round((omit_t[-1] + 250.0) / dt))
    n_ct_steps = int(round((ctrl_t[-1] + 250.0) / dt))
    n_pr_steps = int(round((pres_t[-1] + 250.0) / dt))
    for s in seeds:
        net1 = build_network(cfg, seed=s)
        sched_om = make_tone_schedule(n_om_steps, dt, list(zip(omit_t, omit_seq)), tone_amp=cfg.tone_amp, tone_dur_ms=cfg.tone_dur_ms)
        res_om = simulate_protocol(cfg, net1, sched_om, seed=s + 3000, plasticity_on=True)
        net2 = build_network(cfg, seed=s)
        sched_ct = make_tone_schedule(n_ct_steps, dt, list(zip(ctrl_t, ctrl_seq)), tone_amp=cfg.tone_amp, tone_dur_ms=cfg.tone_dur_ms)
        res_ct = simulate_protocol(cfg, net2, sched_ct, seed=s + 3000, plasticity_on=True)
        net3 = build_network(cfg, seed=s)
        sched_pr = make_tone_schedule(n_pr_steps, dt, list(zip(pres_t, pres_seq)), tone_amp=cfg.tone_amp, tone_dur_ms=cfg.tone_dur_ms)
        res_pr = simulate_protocol(cfg, net3, sched_pr, seed=s + 3000, plasticity_on=True)
        pb_ab_om.append(float(np.mean([np.mean(res_om["rate_P_B"][_epoch_indices(t0, 0.0, 100.0, dt)]) for t0 in omit_b_t])))
        pb_a_ctrl.append(float(np.mean([np.mean(res_ct["rate_P_B"][_epoch_indices(t0, 0.0, 100.0, dt)]) for t0 in ctrl_b_t])))
        db_ab_om.append(float(np.mean([np.mean(res_om["rate_D_B"][_epoch_indices(t0, 0.0, 100.0, dt)]) for t0 in omit_b_t])))
        db_ab_pres.append(float(np.mean([np.mean(res_pr["rate_D_B"][_epoch_indices(t0, 0.0, 100.0, dt)]) for t0 in omit_b_t])))
    v5_pass = all(po > pc and do < dp for po, pc, do, dp in zip(pb_ab_om, pb_a_ctrl, db_ab_om, db_ab_pres))

    # V7-FIG9-NEG (preserved negative result: AA vs AB on 120 pairs)
    rng9 = np.random.default_rng(910)
    pair_types = ["AB"] * 70 + ["AA"] * 10 + ["BA"] * 10 + ["BB"] * 10
    rng9.shuffle(pair_types)
    full_pairs = ["AB"] * 20 + pair_types
    f9_seq, f9_t, aa_t2, ab_t2 = [], [], [], []
    t9 = 100.0
    for idx_p, pt in enumerate(full_pairs):
        f9_seq.extend([pt[0], pt[1]])
        f9_t.extend([t9, t9 + 200.0])
        if idx_p >= 20:
            if pt == "AA":
                aa_t2.append(t9 + 200.0)
            elif pt == "AB":
                ab_t2.append(t9 + 200.0)
        t9 += 1200.0
    aa_rates, ab_rates = [], []
    n_f9_steps = int(round((f9_t[-1] + 300.0) / dt))
    for s in seeds:
        net9 = build_network(cfg, seed=s)
        sched9 = make_tone_schedule(n_f9_steps, dt, list(zip(f9_t, f9_seq)), tone_amp=cfg.tone_amp, tone_dur_ms=cfg.tone_dur_ms)
        res9 = simulate_protocol(cfg, net9, sched9, seed=s + 4000, plasticity_on=True)
        aa_rates.append(float(np.mean([np.mean(res9["rate_D_A"][_epoch_indices(t0, 0.0, 100.0, dt)]) for t0 in aa_t2])))
        ab_rates.append(float(np.mean([np.mean(res9["rate_D_B"][_epoch_indices(t0, 0.0, 100.0, dt)]) for t0 in ab_t2])))
    # Paper predicts AA > AB; known preserved reversal gives AA < AB -> fail
    v7_pass = float(np.mean(aa_rates)) > float(np.mean(ab_rates))

    # V0-LITERAL-L0 (preserved negative result: unscaled L0 on seed 100)
    cfg_l0 = WacongneConfig(dt_ms=0.5, tone_amp=1.0, nmda_dp_scale=1.0, ca_scale=1.0)
    net_l0 = build_network(cfg_l0, seed=seeds[0])
    n_l0_steps = int(round((odd_t[-1] + 250.0) / dt))
    sched_l0 = make_tone_schedule(n_l0_steps, dt, list(zip(odd_t, odd_seq)), tone_amp=cfg_l0.tone_amp, tone_dur_ms=cfg_l0.tone_dur_ms)
    res_l0 = simulate_protocol(cfg_l0, net_l0, sched_l0, seed=seeds[0] + 1000, plasticity_on=True)
    l0_pb_nmda = float(np.mean([np.max(res_l0["I_NMDA_P_B"][_epoch_indices(odd_t[i], 0.0, 150.0, dt)]) for i in odd_dev_idx]))
    v0_pass = l0_pb_nmda >= 1.5  # published oddball scale ~4.5; literal L0 stays ~0

    return {
        "V1-ODDBALL": {
            "verdict": "pass" if v1_pass else "fail",
            "dev_D_hz_mean": float(np.mean(dev_d_rates)),
            "std_D_hz_mean": float(np.mean(std_d_rates)),
            "dev_P_nmda_mean": float(np.mean(pb_nmda)),
            "std_P_nmda_mean": float(np.mean(pa_nmda)),
            "diff_D_hz": float(np.mean(dev_d_rates) - np.mean(std_d_rates)),
        },
        "V3-ALT": {
            "verdict": "pass" if v3_pass else "fail",
            "aaa_D_hz_mean": float(np.mean(aaa_d)),
            "ab_D_hz_mean": float(np.mean(ab_d)),
            "aaa_P_nmda_mean": float(np.mean(aaa_n)),
            "ab_P_nmda_mean": float(np.mean(ab_n)),
            "diff_D_hz": float(np.mean(aaa_d) - np.mean(ab_d)),
        },
        "V5-OMISSION": {
            "verdict": "pass" if v5_pass else "fail",
            "omit_P_B_hz_mean": float(np.mean(pb_ab_om)),
            "ctrl_P_B_hz_mean": float(np.mean(pb_a_ctrl)),
            "omit_D_B_hz_mean": float(np.mean(db_ab_om)),
            "pres_D_B_hz_mean": float(np.mean(db_ab_pres)),
            "diff_P_B_hz": float(np.mean(pb_ab_om) - np.mean(pb_a_ctrl)),
        },
        "V7-FIG9-NEG": {
            "verdict": "pass" if v7_pass else "fail",
            "aa_D_A_hz_mean": float(np.mean(aa_rates)),
            "ab_D_B_hz_mean": float(np.mean(ab_rates)),
            "diff_hz": float(np.mean(aa_rates) - np.mean(ab_rates)),
            "note": "Preserved negative result: AA < AB reversal under frozen WacongneConfig",
        },
        "V0-LITERAL-L0": {
            "verdict": "pass" if v0_pass else "fail",
            "l0_dev_P_B_nmda": l0_pb_nmda,
            "note": "Preserved negative result: unscaled literal L0 fails to reach oddball NMDA scale",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run public-API checks only")
    parser.add_argument(
        "--standard-selection",
        choices=STANDARD_SELECTIONS,
        default="time_matched",
        help="standards beside the deviants (default), or the earliest ones as in score_p6.json",
    )
    parser.add_argument(
        "--declared-rule",
        action="store_true",
        help="apply the preregistered parity rule (FS at dt 0.5 ms, exact spike match)",
    )
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    seeds = [100, 101, 102]
    criteria = run_public_api_checks(declared_rule=args.declared_rule)
    if not args.smoke:
        criteria.update(run_fresh_seed_protocols(seeds, standard_selection=args.standard_selection))

    lib_keys = ["P6-API-RS", "P6-API-FS", "P6-API-EI"] if args.smoke else [
        "P6-API-RS", "P6-API-FS", "P6-API-EI", "V1-ODDBALL", "V3-ALT", "V5-OMISSION"
    ]
    library_verdict = "pass" if all(criteria[k]["verdict"] == "pass" for k in lib_keys) else "fail"

    score = {
        "paper": "wacongne2012",
        "stage": "P6",
        "prereg": "artifacts/etudes/papers/wacongne2012/prereg/P3_v1_prospective.md",
        "seeds": seeds,
        "status": "post hoc, unsigned",
        "standard_selection": args.standard_selection,
        "declared_rule": args.declared_rule,
        "library_verdict": library_verdict,
        "criteria": criteria,
    }
    manifest = {
        "git_sha": _git_sha(),
        "backend": jax.default_backend(),
        "dtype": "float64" if jax.config.jax_enable_x64 else "float32",
        "seeds": seeds,
        "regime": "wacongne2012_p6_public_api_and_fresh_seeds",
        "library_verdict": library_verdict,
    }

    if not args.smoke:
        # score_p6.json and manifest.json are the signed receipts: never overwritten here.
        tag = args.standard_selection + ("_declared_rule" if args.declared_rule else "")
        (out_dir / f"score_p6_post_hoc_unsigned_{tag}.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"manifest_post_hoc_unsigned_{tag}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"library_verdict": library_verdict, "criteria": criteria}, indent=2))


if __name__ == "__main__":
    main()
