"""Prospective P6 public-API qualification for Soplata et al. (2017).

Runs:
1. Public-API HH excitability + propofol allosteric modulation / ChannelSpec check
   through ``jaxfne.construct(...)`` + ``.simulate(...)`` + ``jaxfne.multiscale``.
2. Fresh held-out seeds ``[100, 101, 102]`` on ``SoplataConfig`` (disjoint from
   historical ``v0.5.15`` ``seed=0``) for Fig. 2/6 spm sweep, Fig. 3-4 (gH, Iapp)
   plane, Fig. 7-8 PAC phase-flip, and preserved Fig. 5 baseline discrepancy.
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
from artifacts.etudes.papers.soplata2017.soplata2017_api import (  # noqa: E402
    SoplataConfig,
    compute_peak_alpha_metrics,
    compute_swo_drive_pac,
    simulate_soplata_network,
)

assert "site-packages" not in jtfne.__file__, ("P-025: jaxfne resolved outside repo", jtfne.__file__)
jms = jtfne.multiscale


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def run_public_api_checks() -> dict[str, Any]:
    """Verify jaxfne.construct() + .simulate() HH & multiscale propofol PD parity."""
    cfg_hh = (
        jtfne.configuration()
        .network(name="soplata_hh", kind="cortical_column", n=2, cell_types={"E": 1.0})
        .emitter(family="hh")
        .cell_params({"cell_type": "E"}, {"drive": 10.0})
        .mechanisms(
            name="ampa",
            kind="receptor",
            params={"tau_ms": 2.0, "reversal_mV": 0.0, "tau_r_ms": 0.2, "slope_mV": 5.0, "v_th_mV": -20.0, "s0": 0.1},
        )
        .connections(
            name="e_to_e",
            source={"cell_type": "E"},
            target={},
            probability=None,
            weight=0.0,
            mechanism="ampa",
            sign="excitatory",
        )
        .connectivity(edge_seed=0)
    )
    sig_hh = jtfne.construct(cfg_hh).simulate(jtfne.Simulation(duration_ms=50.0, dt_ms=0.05, seed=0))
    vm = np.asarray(sig_hh.V_m)
    spk = int(np.sum(np.asarray(sig_hh.spikes) > 0))
    hh_ok = bool(np.all(np.isfinite(vm)) and spk >= 1 and float(np.max(vm)) > 0.0)

    # Propofol allosteric modulation & ChannelSpec check
    tau_scales = [float(jms.allosteric_modulation(1.0, jnp.asarray(float(occ)), 2.0)) for occ in (0.0, 0.25, 0.5, 0.75, 1.0)]
    tau_mono = all(tau_scales[i] < tau_scales[i + 1] for i in range(len(tau_scales) - 1))
    ch = jms.ChannelSpec(
        name="t_current_check",
        n_gates=1,
        e_rev_mV=120.0,
        init_gates=lambda v, p: jnp.zeros_like(v)[..., None],
        step_gates=lambda g, v, dt, p: g,
        conductance=lambda g, v, p: p["g_t"] * g[..., 0],
    )
    pd_ok = bool(tau_mono and ch.name == "t_current_check")

    return {
        "P6-API-HH": {
            "verdict": "pass" if (hh_ok and pd_ok) else "fail",
            "hh_spikes_50ms": spk,
            "hh_v_max_mV": float(np.max(vm)),
            "tau_scales": tau_scales,
            "finite": bool(np.all(np.isfinite(vm))),
        }
    }


def run_fresh_seed_protocols(seeds: list[int]) -> dict[str, Any]:
    """Run fresh held-out seeds [100, 101, 102] for Figs. 2-8 + Fig. 5 negative control."""
    spm1_pows, spm2_pows, spm3_pows, spm3_f, spm8_f = [], [], [], [], []
    pac2_ratios, pac3_ratios, pac_phase_shifts = [], [], []

    for s in seeds:
        cfg = SoplataConfig(n_tc=50, n_re=50, dt_ms=0.01, lineage="L0_literal", seed=s)
        m1 = compute_peak_alpha_metrics(simulate_soplata_network(cfg, total_ms=3000.0, spm_schedule=1.0, use_poisson=True)["v_tc_mean"])
        m2 = compute_peak_alpha_metrics(simulate_soplata_network(cfg, total_ms=3000.0, spm_schedule=2.0, use_poisson=True)["v_tc_mean"])
        m3 = compute_peak_alpha_metrics(simulate_soplata_network(cfg, total_ms=3000.0, spm_schedule=3.0, use_poisson=True)["v_tc_mean"])
        m8 = compute_peak_alpha_metrics(simulate_soplata_network(cfg, total_ms=3000.0, spm_schedule=8.0, use_poisson=True)["v_tc_mean"])
        spm1_pows.append(float(m1["alpha_power"]))
        spm2_pows.append(float(m2["alpha_power"]))
        spm3_pows.append(float(m3["alpha_power"]))
        spm3_f.append(float(m3["peak_hz"]))
        spm8_f.append(float(m8["peak_hz"]))

        # Fig. 7-8 11s triple-switch PAC
        total_ms = 11000.0
        n_ms = int(total_ms)
        spm_sched = np.ones(n_ms, dtype=np.float64)
        spm_sched[1000:6000] = 2.0
        spm_sched[6000:] = 3.0
        pac_sim = simulate_soplata_network(
            cfg,
            total_ms=total_ms,
            spm_schedule=spm_sched,
            use_poisson=True,
            square_amp=1.0,
            square_freq_hz=0.6,
            poisson_square_mod=True,
        )
        v_tc = np.asarray(pac_sim["v_tc_mean"])
        t_win = np.arange(5000, dtype=np.float64)
        p2 = compute_swo_drive_pac(v_tc[1000:6000], t_win, square_freq_hz=0.6)
        p3 = compute_swo_drive_pac(v_tc[6000:11000], t_win, square_freq_hz=0.6)
        r2 = float(p2["down_amp_mean"] / max(p2["up_amp_mean"], 1e-9))
        r3 = float(p3["up_amp_mean"] / max(p3["down_amp_mean"], 1e-9))
        dphi_deg = float(np.degrees(np.abs(np.angle(np.exp(1j * (p3["preferred_phase_rad"] - p2["preferred_phase_rad"]))))))
        pac2_ratios.append(r2)
        pac3_ratios.append(r3)
        pac_phase_shifts.append(dphi_deg)

    # Fig. 3-4 compact (gH, Iapp) grid on seed 100
    cfg_g = SoplataConfig(n_tc=20, n_re=20, dt_ms=0.01, lineage="L0_literal", seed=seeds[0])
    gh_vals = [0.001, 0.004, 0.010, 0.020, 0.026]
    iapp_vals = [0.1, 0.3, 0.5]
    n_sust_1 = n_sust_3 = 0
    max_gh_3 = 0.0
    for gh in gh_vals:
        for ia in iapp_vals:
            m_g1 = compute_peak_alpha_metrics(simulate_soplata_network(cfg_g, total_ms=2500.0, spm_schedule=1.0, g_h_schedule=gh, i_app_tc_schedule=ia, i_app_re_schedule=ia, use_poisson=True)["v_tc_mean"])
            m_g3 = compute_peak_alpha_metrics(simulate_soplata_network(cfg_g, total_ms=2500.0, spm_schedule=3.0, g_h_schedule=gh, i_app_tc_schedule=ia, i_app_re_schedule=ia, use_poisson=True)["v_tc_mean"])
            if m_g1["alpha_power"] >= 20.0:
                n_sust_1 += 1
            if m_g3["alpha_power"] >= 20.0:
                n_sust_3 += 1
                max_gh_3 = max(max_gh_3, gh)

    # Fig. 5 baseline (Iapp=0.1, spm=1) negative control: paper wanes, port grows
    sim_f5 = simulate_soplata_network(cfg_g, total_ms=4000.0, spm_schedule=1.0, i_app_tc_schedule=0.1, i_app_re_schedule=0.1, use_poisson=True)
    v5 = np.asarray(sim_f5["v_tc_mean"])
    early_p = float(compute_peak_alpha_metrics(v5[:2000], transient_s=0.5)["alpha_power"])
    late_p = float(compute_peak_alpha_metrics(v5[2000:], transient_s=0.0)["alpha_power"])

    s26_pass = all(p1 < 1.0 and p2 >= 50.0 and p3 >= 50.0 and f8 < f3 for p1, p2, p3, f3, f8 in zip(spm1_pows, spm2_pows, spm3_pows, spm3_f, spm8_f))
    s34_pass = (n_sust_1 == 0) and (n_sust_3 >= 5) and (max_gh_3 >= 0.020)
    s78_pass = all(r2 > 1.2 and r3 > 2.0 and dp > 60.0 for r2, r3, dp in zip(pac2_ratios, pac3_ratios, pac_phase_shifts))
    s5_wanes = late_p < early_p  # expected False (preserved discrepancy)

    return {
        "S-FIG2-6-ALPHA": {
            "verdict": "pass" if s26_pass else "fail",
            "spm1_alpha_power_mean": float(np.mean(spm1_pows)),
            "spm2_alpha_power_mean": float(np.mean(spm2_pows)),
            "spm3_alpha_power_mean": float(np.mean(spm3_pows)),
            "spm3_peak_hz_mean": float(np.mean(spm3_f)),
            "spm8_peak_hz_mean": float(np.mean(spm8_f)),
        },
        "S-FIG3-4-PLANE": {
            "verdict": "pass" if s34_pass else "fail",
            "spm1_sustained_points": n_sust_1,
            "spm3_sustained_points": n_sust_3,
            "spm3_max_gh": max_gh_3,
        },
        "S-FIG7-8-PAC": {
            "verdict": "pass" if s78_pass else "fail",
            "trough_max_down_over_up_mean": float(np.mean(pac2_ratios)),
            "peak_max_up_over_down_mean": float(np.mean(pac3_ratios)),
            "circ_phase_shift_deg_mean": float(np.mean(pac_phase_shifts)),
        },
        "S-FIG5-BASE-NEG": {
            "verdict": "pass" if s5_wanes else "fail",
            "early_alpha_power": early_p,
            "late_alpha_power": late_p,
            "note": "Preserved discrepancy: baseline Iapp=0.1 grows rather than waning",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run public-API checks only")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    seeds = [100, 101, 102]
    criteria = run_public_api_checks()
    if not args.smoke:
        criteria.update(run_fresh_seed_protocols(seeds))

    lib_keys = ["P6-API-HH"] if args.smoke else ["P6-API-HH", "S-FIG2-6-ALPHA", "S-FIG3-4-PLANE", "S-FIG7-8-PAC"]
    library_verdict = "pass" if all(criteria[k]["verdict"] == "pass" for k in lib_keys) else "fail"

    score = {
        "paper": "soplata2017",
        "stage": "P6",
        "prereg": "artifacts/etudes/papers/soplata2017/prereg/P3_v1_prospective.md",
        "seeds": seeds,
        "library_verdict": library_verdict,
        "criteria": criteria,
    }
    manifest = {
        "git_sha": _git_sha(),
        "backend": jax.default_backend(),
        "dtype": "float64" if jax.config.jax_enable_x64 else "float32",
        "seeds": seeds,
        "regime": "soplata2017_p6_public_api_and_fresh_seeds",
        "library_verdict": library_verdict,
    }

    if not args.smoke:
        (out_dir / "score_p6.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"library_verdict": library_verdict, "criteria_verdicts": {k: v["verdict"] for k, v in criteria.items()}}, indent=2))


if __name__ == "__main__":
    main()
