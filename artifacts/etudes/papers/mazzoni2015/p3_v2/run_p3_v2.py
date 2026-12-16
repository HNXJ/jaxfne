"""Frozen P3 v2 held-out execution (seeds 20-24) for Mazzoni et al. (2015)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PAPER_DIR = _HERE.parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(_PAPER_DIR))

import jax  # noqa: E402
import jaxfne as J  # noqa: E402
import numpy as np  # noqa: E402

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside repo", J.__file__)

from jaxfne import neuronal_tensor as nt  # noqa: E402
from mazzoni2015_api import (  # noqa: E402
    build_cable_operators,
    build_sim,
    build_spec,
    cable_modal_decomposition,
    compute_hagen_substitute_lfp,
    compute_mazzoni_table4_cable_lfp,
    compute_rws_proxies,
    evaluate_complex_cross_spectral_agreement,
    evaluate_dryad_j5r51_reference,
    evaluate_heldout_fidelity,
    evaluate_timestep_sensitivity_matched_grid,
    fit_m3_modal_transfer,
    predict_m3_modal_transfer,
)

SEEDS = (20, 21, 22, 23, 24)
DRIVE_I_RATE = 0.35 / (10.0 * (1.0 - float(np.exp(-0.2 / 10.0))))


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _sim_and_lfp(
    seed: int,
    rate_per_ms: float,
    *,
    t_s: float = 1.2,
    dt_ms: float = 0.2,
    drive_i_mV_per_ms: float = DRIVE_I_RATE,
    cm: float = 1.0,
    rm: float = 20000.0,
    ra: float = 150.0,
    ampa_max_um: float | None = 280.0,
) -> dict:
    model = J.construct(
        build_spec(n_e=400, n_i=100, seed=seed, drive_e_mV=0.0, drive_i_mV_per_ms=drive_i_mV_per_ms, dt_ms=dt_ms),
        nt.RuntimeConfiguration(seed=int(seed), duration_ms=float(t_s) * 1000.0, dt_ms=float(dt_ms), emitter="lif"),
    )
    sig = model.simulate(build_sim(rate_per_ms, T_s=t_s, dt_ms=dt_ms, seed=seed))
    v_m = np.asarray(sig.V_m)
    spikes = np.asarray(sig.spikes, dtype=bool)
    ctypes = np.array([str(r["cell_type"]) for r in model.neuron_table()])
    k_steps = max(80, int(round(16.0 / float(dt_ms))))
    if ampa_max_um is None:
        lfp, _ = compute_mazzoni_table4_cable_lfp(
            spikes, ctypes, dt_ms, kernel_steps=k_steps, rm_ohm_cm2=rm, ra_ohm_cm=ra, cm_uF_cm2=cm
        )
    else:
        lfp, _ = compute_hagen_substitute_lfp(
            spikes, ctypes, dt_ms, kernel_steps=k_steps, cm_uF_cm2=cm, rm_ohm_cm2=rm, ra_ohm_cm=ra, ampa_max_um=ampa_max_um
        )
    proxies = compute_rws_proxies(spikes, ctypes, dt_ms, v_m=v_m)
    burn = int(round(100.0 / float(dt_ms)))
    return {
        "dtype": str(v_m.dtype),
        "finite": bool(np.isfinite(v_m).all()),
        "rate_hz": float(spikes[burn:].sum() / ((t_s - 0.1) * spikes.shape[1])),
        "spikes": spikes,
        "ctypes": ctypes,
        "i_ampa": proxies["_ampa_mag"][burn:],
        "i_gaba": proxies["_gaba_mag"][burn:],
        "lfp": lfp[burn:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--float64-seed", type=int, default=None)
    args = ap.parse_args()
    if args.float64_seed is not None:
        r = _sim_and_lfp(args.float64_seed, 1.5, dt_ms=0.2, cm=1.0, rm=20000.0, ra=150.0, ampa_max_um=280.0)
        print(json.dumps({"dtype": r["dtype"], "rate_hz": r["rate_hz"], "lfp_std": float(np.std(r["lfp"]))}, allow_nan=False))
        return 0

    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()
    dt_ms = 0.2

    fit_a = _sim_and_lfp(0, 1.5, dt_ms=dt_ms, cm=1.0, rm=20000.0, ra=150.0, ampa_max_um=280.0)
    fit_b = _sim_and_lfp(0, 1.5, dt_ms=dt_ms, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    fit_m = _sim_and_lfp(0, 1.5, dt_ms=dt_ms, cm=1.0, rm=30000.0, ra=150.0, ampa_max_um=None)

    ops_a = build_cable_operators(cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0, ampa_max_um=280.0)
    ops_b = build_cable_operators(cm_uF_cm2=2.0, rm_ohm_cm2=20000.0, ra_ohm_cm=600.0, ampa_max_um=120.0)
    ops_m = build_cable_operators(cm_uF_cm2=1.0, rm_ohm_cm2=30000.0, ra_ohm_cm=150.0, ampa_max_um=float(ops_a["cell"].mid.max()) + 1e-6)
    m3_a = fit_m3_modal_transfer(fit_a["i_ampa"], fit_a["i_gaba"], fit_a["lfp"], dt_ms, cable_modal_decomposition(ops_a), n_modes=3)
    m3_b = fit_m3_modal_transfer(fit_b["i_ampa"], fit_b["i_gaba"], fit_b["lfp"], dt_ms, cable_modal_decomposition(ops_b), n_modes=3)
    m3_m = fit_m3_modal_transfer(fit_m["i_ampa"], fit_m["i_gaba"], fit_m["lfp"], dt_ms, cable_modal_decomposition(ops_m), n_modes=3)

    def _eval(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            **evaluate_heldout_fidelity(y_true, y_pred, dt_ms),
            "cross_spec": evaluate_complex_cross_spectral_agreement(y_true, y_pred, dt_ms, window_ms=204.8),
        }

    seed_rows = []
    for s in SEEDS:
        ta = _sim_and_lfp(s, 1.5, dt_ms=dt_ms, cm=1.0, rm=20000.0, ra=150.0, ampa_max_um=280.0)
        tb = _sim_and_lfp(s, 1.5, dt_ms=dt_ms, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
        tm = _sim_and_lfp(s, 1.5, dt_ms=dt_ms, cm=1.0, rm=30000.0, ra=150.0, ampa_max_um=None)
        ea = _eval(ta["lfp"], predict_m3_modal_transfer(m3_a, ta["i_ampa"], ta["i_gaba"]))
        eb = _eval(tb["lfp"], predict_m3_modal_transfer(m3_b, tb["i_ampa"], tb["i_gaba"]))
        em = _eval(tm["lfp"], predict_m3_modal_transfer(m3_m, tm["i_ampa"], tm["i_gaba"]))
        seed_pass = bool(
            ta["finite"]
            and ea["r2"] >= 0.90 and ea["cross_spec"]["complex_corr_gamma"] >= 0.85
            and em["r2"] >= 0.90 and em["cross_spec"]["complex_corr_gamma"] >= 0.85
            and eb["r2"] >= 0.70 and eb["cross_spec"]["complex_corr_gamma"] >= 0.85
        )
        seed_rows.append(
            {"seed": int(s), "finite": ta["finite"], "rate_hz": ta["rate_hz"], "S_GT1a": ea, "S_GT1b": eb, "M_GT1": em, "seed_pass": seed_pass}
        )

    # Identical-input matched-grid dt sensitivity & LIF network dt rate diagnostic (seed 20)
    fine_fit = _sim_and_lfp(0, 1.5, t_s=1.0, dt_ms=0.05, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    fine_test = _sim_and_lfp(20, 1.5, t_s=1.0, dt_ms=0.05, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    matched_grid = evaluate_timestep_sensitivity_matched_grid(
        fine_fit["spikes"], fine_test["spikes"], fine_test["ctypes"], dt_fine_ms=0.05, dts_ms=(0.05, 0.1, 0.2)
    )
    mid_rate = _sim_and_lfp(20, 1.5, t_s=0.8, dt_ms=0.1, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)["rate_hz"]
    lif_dt_diag = {"dt_0p2ms_rate_hz": seed_rows[0]["rate_hz"], "dt_0p1ms_rate_hz": float(mid_rate), "dt_0p05ms_rate_hz": fine_test["rate_hz"]}
    lif_dt_ratio = max(lif_dt_diag.values()) / max(min(lif_dt_diag.values()), 1e-12)

    env64 = dict(os.environ)
    env64["JAX_ENABLE_X64"] = "1"
    f64_proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--float64-seed", "20"],
        capture_output=True, text=True, env=env64, check=True,
    )
    f64_row = json.loads(f64_proc.stdout.strip().splitlines()[-1])

    n_seed_pass = sum(1 for r in seed_rows if r["seed_pass"])
    mean_a = float(np.mean([r["S_GT1a"]["r2"] for r in seed_rows]))
    mean_b = float(np.mean([r["S_GT1b"]["r2"] for r in seed_rows]))
    mean_m = float(np.mean([r["M_GT1"]["r2"] for r in seed_rows]))
    mono_dt = matched_grid["per_dt"]["dt_0p1ms"]["lfp_vs_fine_r2_matched_grid"] >= matched_grid["per_dt"]["dt_0p2ms"]["lfp_vs_fine_r2_matched_grid"]
    dryad_ref = evaluate_dryad_j5r51_reference("/mnt/f/warehouse/papers_o87/mazzoni2015/dryad_j5r51")

    criteria = {
        "MAZ-P3-V2-CABLE-SEED": {"pass": bool(n_seed_pass >= 4), "n_pass": n_seed_pass, "n_total": len(seed_rows)},
        "MAZ-P3-V2-CABLE-AGG": {
            "pass": bool(mean_a >= 0.90 and mean_m >= 0.90 and mean_b >= 0.70 and mono_dt and lif_dt_ratio <= 1.25),
            "mean_r2": {"S_GT1a": mean_a, "S_GT1b": mean_b, "M_GT1": mean_m},
            "matched_grid_monotonic": mono_dt,
            "lif_dt_rate_ratio": lif_dt_ratio,
        },
        "MAZ-P3-V2-DRYAD": {"pass": False, "status": "BLOCKED", "reason": dryad_ref.get("reason", "unavailable")},
    }
    cable_pass = criteria["MAZ-P3-V2-CABLE-SEED"]["pass"] and criteria["MAZ-P3-V2-CABLE-AGG"]["pass"]
    verdict = "surrogate-cable PASS; Dryad physical reference BLOCKED" if cable_pass else "FAIL"

    payload = {
        "paper": "mazzoni2015",
        "stage": "P3_v2",
        "git_sha": sha,
        "backend": backend,
        "seeds": list(SEEDS),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "float64_seed20": f64_row,
        "matched_grid_operator_dt_sensitivity": matched_grid,
        "lif_network_dt_rate_diagnostic": lif_dt_diag,
        "dryad_reference": dryad_ref,
        "criteria": criteria,
        "seed_rows": seed_rows,
        "verdict": verdict,
    }
    manifest = {
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32 (+float64 seed 20)",
        "seeds": list(SEEDS),
        "regime": "mazzoni2015_p3_v2_heldout",
    }
    (_HERE / "score_p3_v2.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary_md = (
        "# RESULT_P3_V2 — Mazzoni et al. (2015) Held-Out Evaluation (Seeds 20–24)\n\n"
        f"**Verdict:** `{verdict}` · **Git SHA:** `{sha}` · **Elapsed:** `{payload['elapsed_s']} s`\n\n"
        f"- `MAZ-P3-V2-CABLE-SEED`: `{criteria['MAZ-P3-V2-CABLE-SEED']['pass']}` (`{n_seed_pass}/5`)\n"
        f"- `MAZ-P3-V2-CABLE-AGG`: `{criteria['MAZ-P3-V2-CABLE-AGG']['pass']}` (`R^2`: `S_GT1a={mean_a:.4f}`, `S_GT1b={mean_b:.4f}`, `M_GT1={mean_m:.4f}`; `lif_dt_ratio={lif_dt_ratio:.4f}`)\n"
        "- `MAZ-P3-V2-DRYAD`: `BLOCKED` (Dryad `dryad.j5r51` HTTP `401/403`)\n"
    )
    (_HERE / "RESULT_P3_V2.md").write_text(summary_md, encoding="utf-8")
    print(json.dumps({"verdict": verdict, "criteria": criteria}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
