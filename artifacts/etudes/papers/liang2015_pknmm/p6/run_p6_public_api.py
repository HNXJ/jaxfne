"""Prospective P6 public-API qualification for Liang et al. (2015) PK-NMM.

Runs:
1. Public-API Schnider PK + PD modulation (``jaxfne.multiscale``) and population-rate
   execution (``jaxfne.construct(family="homeostatic_ei", ...).simulate(...)``).
2. Fresh held-out noise seeds ``[100, 101, 102]`` across all 9 Table 2-3 volunteers
   (disjoint from historical ``v0.5.15`` ``seed=0``) for PK lambda collapse, Fig. 5A
   upper branch tracking, Fig. 6 cortical-NMM PSD, and preserved adiabatic PE negative.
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
from artifacts.etudes.papers.liang2015_pknmm.liang2015_api import (  # noqa: E402
    VOLUNTEERS,
    LiangConfig,
    simulate_liang_cohort_batch,
    sliding_pe_and_sfs,
    solve_steady_states,
)

assert "site-packages" not in jtfne.__file__, ("P-025: jaxfne resolved outside repo", jtfne.__file__)
jms = jtfne.multiscale


def _git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def run_public_api_checks() -> dict[str, Any]:
    """Verify jaxfne.multiscale PK/PD + jaxfne.construct(family='homeostatic_ei').simulate()."""
    cfg_rate = (
        jtfne.configuration()
        .network(name="liang_rate_api", kind="cortical_column", n=20)
        .set_emitter("homeostatic_ei", activation_rule="cubic", conductance_rule="hebbian", homeostasis_rule="linear")
        .field(domain="laminar_column", conductivity="proxy", boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="p", modes=["spikes", "V_m"])
    )
    sig_rate = jtfne.construct(cfg_rate).simulate(jtfne.Simulation(duration_ms=50.0, dt_ms=0.5, seed=0))
    vm = np.asarray(sig_rate.V_m)
    occ_half = float(jms.hill_occupancy(jnp.asarray(2.0), 2.0, 2.0))
    lam_mod = float(jms.allosteric_modulation(1.0, jnp.asarray(occ_half), 1.49))
    ok = bool(np.all(np.isfinite(vm)) and abs(occ_half - 0.5) < 1e-6 and lam_mod > 1.0)
    return {
        "P6-API-PKPD": {
            "verdict": "pass" if ok else "fail",
            "hill_occ_ec50": occ_half,
            "allosteric_mod": lam_mod,
            "rate_vm_finite": bool(np.all(np.isfinite(vm))),
        }
    }


def run_fresh_seed_protocols(seeds: list[int]) -> dict[str, Any]:
    """Run all 9 volunteers on fresh held-out seeds [100, 101, 102]."""
    ce_peaks_all, lam_peaks_all = [], []
    he0_awake_all, he0_min_all = [], []
    alpha_ratios_all = []
    pe_con_all, pe_unc_all, pe_rec_all = [], [], []

    for s in seeds:
        cfg = LiangConfig(dt_ms=0.1, sample_hz=100.0, lineage="L0_smax11", alpha_noise=0.01, seed=s)
        cohort = simulate_liang_cohort_batch(cfg, list(VOLUNTEERS.keys()))
        for sid, res in cohort.items():
            ce_peaks_all.append(float(np.max(res["c_eff"])))
            lam_peaks_all.append(float(np.max(res["lambda_t"])))
            he0_awake_all.append(float(res["he_0"][0]))
            he0_min_all.append(float(np.min(res["he_0"])))

            # Cortical NMM PSD alpha fraction (8-13 Hz / 1-45 Hz) on unconscious window
            seeg = np.asarray(res["seeg"])
            t_s = np.asarray(res["t_s"])
            vinfo = VOLUNTEERS[sid]
            mask_unc = (t_s >= float(vinfo["t_loc_s"])) & (t_s <= float(vinfo["t_roc_s"]))
            seg = seeg[mask_unc]
            if len(seg) > 256:
                freqs = np.fft.rfftfreq(len(seg), d=1.0 / cfg.sample_hz)
                psd = np.abs(np.fft.rfft(seg - np.mean(seg))) ** 2
                tot_m = (freqs >= 1.0) & (freqs <= 45.0)
                alp_m = (freqs >= 8.0) & (freqs <= 13.0)
                alpha_ratios_all.append(float(np.sum(psd[alp_m]) / max(float(np.sum(psd[tot_m])), 1e-12)))

            pe_sfs = sliding_pe_and_sfs(seeg, fs=cfg.sample_hz, win_s=10.0, step_s=5.0)
            t_w = np.asarray(pe_sfs["t_s"])
            pe = np.asarray(pe_sfs["pe"])
            m_con = t_w < float(vinfo["t_obj_s"])
            m_unc = (t_w >= float(vinfo["t_loc_s"])) & (t_w <= float(vinfo["t_roc_s"]))
            m_rec = t_w > float(vinfo["t_roc_s"])
            if np.any(m_con):
                pe_con_all.append(float(np.median(pe[m_con])))
            if np.any(m_unc):
                pe_unc_all.append(float(np.median(pe[m_unc])))
            if np.any(m_rec):
                pe_rec_all.append(float(np.median(pe[m_rec])))

    lam_spread = float(np.max(lam_peaks_all) - np.min(lam_peaks_all))
    pk_pass = (
        all(3.5 <= c <= 6.0 for c in ce_peaks_all)
        and abs(float(np.mean(lam_peaks_all)) - 1.49) < 0.02
        and lam_spread <= 1e-6
    )

    # Steady-state branch smoothness check
    lam_grid = np.linspace(1.0, 1.5, 51)
    he_top, _ = solve_steady_states(lam_grid, s_max=1.1)
    branch_smooth = bool(np.all(np.isfinite(he_top)) and np.max(np.abs(np.diff(he_top))) < 1.0)
    he0_pass = branch_smooth and (float(np.mean(he0_min_all)) < float(np.mean(he0_awake_all)) - 4.0)

    psd_no_alpha_pass = float(np.mean(alpha_ratios_all)) < 0.35
    pe_unc_med = float(np.median(pe_unc_all))
    pe_drop_pass = pe_unc_med <= 0.85  # expected False (literal S1 Eqs. 11-22 stays ~0.93)

    return {
        "L-PK-LAMBDA": {
            "verdict": "pass" if pk_pass else "fail",
            "ce_peak_min_ug_mL": float(np.min(ce_peaks_all)),
            "ce_peak_max_ug_mL": float(np.max(ce_peaks_all)),
            "lambda_peak_mean": float(np.mean(lam_peaks_all)),
            "lambda_spread": lam_spread,
        },
        "L-BRANCH-HE0": {
            "verdict": "pass" if he0_pass else "fail",
            "he0_awake_mV": float(np.mean(he0_awake_all)),
            "he0_min_mV": float(np.mean(he0_min_all)),
            "branch_smooth": branch_smooth,
        },
        "L-PSD-NO-ALPHA": {
            "verdict": "pass" if psd_no_alpha_pass else "fail",
            "alpha_to_total_ratio_mean": float(np.mean(alpha_ratios_all)),
        },
        "L-PE-ADIABATIC-NEG": {
            "verdict": "pass" if pe_drop_pass else "fail",
            "pe_conscious_median": float(np.median(pe_con_all)),
            "pe_unconscious_median": pe_unc_med,
            "pe_recovery_median": float(np.median(pe_rec_all)),
            "note": "Preserved negative result: literal S1 Eqs. 11-22 adiabatic NMM keeps PE ~0.93 instead of dropping to 0.80",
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

    lib_keys = ["P6-API-PKPD"] if args.smoke else ["P6-API-PKPD", "L-PK-LAMBDA", "L-BRANCH-HE0", "L-PSD-NO-ALPHA"]
    library_verdict = "pass" if all(criteria[k]["verdict"] == "pass" for k in lib_keys) else "fail"

    score = {
        "paper": "liang2015_pknmm",
        "stage": "P6",
        "prereg": "artifacts/etudes/papers/liang2015_pknmm/prereg/P3_v1_prospective.md",
        "seeds": seeds,
        "library_verdict": library_verdict,
        "criteria": criteria,
    }
    manifest = {
        "git_sha": _git_sha(),
        "backend": jax.default_backend(),
        "dtype": "float64" if jax.config.jax_enable_x64 else "float32",
        "seeds": seeds,
        "regime": "liang2015_p6_public_api_and_fresh_seeds",
        "library_verdict": library_verdict,
    }

    if not args.smoke:
        (out_dir / "score_p6.json").write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"library_verdict": library_verdict, "criteria_verdicts": {k: v["verdict"] for k, v in criteria.items()}}, indent=2))


if __name__ == "__main__":
    main()
