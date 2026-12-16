"""P6 public-API qualification for Mazzoni et al. (2015) RWS LFP proxy & M3 modal transfer.

Executes fresh-seed (100, 101) ``emitter="lif"`` + ``exponential_synaptic_trace`` +
``kernel_lfp`` (substitute cable ground truth S-GT1a/S-GT1b) via ``jaxfne.construct`` +
``model.simulate`` and evaluates RWS, M0/M1/M2, and physically constrained M3_K3
modal transfer, while preserving Dryad/LFPy ground-truth gap and 6 ms RWS lag mismatch.
"""

from __future__ import annotations

import json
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

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside the repo", J.__file__)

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
    exact_h2_truncation_metrics,
    fit_m3_modal_transfer,
    fit_nested_transfer_models,
    predict_m3_modal_transfer,
    predict_nested_transfer_models,
)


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
    drive_i_mV: float = 0.35,
    cm: float = 1.0,
    rm: float = 20000.0,
    ra: float = 150.0,
    ampa_max_um: float | None = 280.0,
):
    model = J.construct(
        build_spec(n_e=400, n_i=100, seed=seed, drive_e_mV=0.0, drive_i_mV=drive_i_mV),
        nt.RuntimeConfiguration(seed=int(seed), duration_ms=float(t_s) * 1000.0, dt_ms=float(dt_ms), emitter="lif"),
    )
    sig = model.simulate(build_sim(rate_per_ms, T_s=t_s, dt_ms=dt_ms, seed=seed))
    v_m = np.asarray(sig.V_m)
    assert bool(np.isfinite(v_m).all()), f"non-finite V_m at seed {seed}"
    spikes = np.asarray(sig.spikes, dtype=bool)
    ctypes = np.array([str(r["cell_type"]) for r in model.neuron_table()])
    kernel_steps = max(80, int(round(16.0 / float(dt_ms))))
    if ampa_max_um is None:
        lfp, _ = compute_mazzoni_table4_cable_lfp(
            spikes, ctypes, dt_ms, kernel_steps=kernel_steps, rm_ohm_cm2=rm, ra_ohm_cm=ra, cm_uF_cm2=cm
        )
    else:
        lfp, _ = compute_hagen_substitute_lfp(
            spikes, ctypes, dt_ms, kernel_steps=kernel_steps, cm_uF_cm2=cm, rm_ohm_cm2=rm, ra_ohm_cm=ra, ampa_max_um=ampa_max_um
        )
    proxies = compute_rws_proxies(spikes, ctypes, dt_ms, v_m=v_m)
    burn = int(round(100.0 / float(dt_ms)))
    return {
        "dtype": str(v_m.dtype),
        "rate_hz": float(spikes[burn:].sum() / ((t_s - 0.1) * spikes.shape[1])),
        "i_ampa": proxies["_ampa_mag"][burn:],
        "i_gaba": proxies["_gaba_mag"][burn:],
        "lfp": lfp[burn:],
    }


def run_p6(*, fit_seed: int = 0, test_seeds: tuple[int, ...] = (100, 101)) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()
    dt_ms = 0.2

    silent_probe = _sim_and_lfp(test_seeds[0], 0.5, t_s=0.6, dt_ms=dt_ms, drive_i_mV=0.0)
    fit_sgt1a = _sim_and_lfp(fit_seed, 1.5, dt_ms=dt_ms, cm=1.0, rm=20000.0, ra=150.0, ampa_max_um=280.0)
    fit_sgt1b = _sim_and_lfp(fit_seed, 1.5, dt_ms=dt_ms, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    fit_mgt1 = _sim_and_lfp(fit_seed, 1.5, dt_ms=dt_ms, cm=1.0, rm=30000.0, ra=150.0, ampa_max_um=None)

    ops_a = build_cable_operators(cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0, ampa_max_um=280.0)
    ops_b = build_cable_operators(cm_uF_cm2=2.0, rm_ohm_cm2=20000.0, ra_ohm_cm=600.0, ampa_max_um=120.0)
    ampa_full_max = float(ops_a["cell"].mid.max()) + 1e-6
    ops_m = build_cable_operators(cm_uF_cm2=1.0, rm_ohm_cm2=30000.0, ra_ohm_cm=150.0, ampa_max_um=ampa_full_max)
    mod_a = cable_modal_decomposition(ops_a)
    mod_b = cable_modal_decomposition(ops_b)
    mod_m = cable_modal_decomposition(ops_m)
    h2_a = exact_h2_truncation_metrics(mod_a, k_list=(1, 2, 3))
    h2_b = exact_h2_truncation_metrics(mod_b, k_list=(1, 2, 3))
    h2_m = exact_h2_truncation_metrics(mod_m, k_list=(1, 2, 3))

    nest_a = fit_nested_transfer_models(fit_sgt1a["i_ampa"], fit_sgt1a["i_gaba"], fit_sgt1a["lfp"], dt_ms)
    nest_b = fit_nested_transfer_models(fit_sgt1b["i_ampa"], fit_sgt1b["i_gaba"], fit_sgt1b["lfp"], dt_ms)
    nest_m = fit_nested_transfer_models(fit_mgt1["i_ampa"], fit_mgt1["i_gaba"], fit_mgt1["lfp"], dt_ms)
    m3_a = fit_m3_modal_transfer(fit_sgt1a["i_ampa"], fit_sgt1a["i_gaba"], fit_sgt1a["lfp"], dt_ms, mod_a, n_modes=3)
    m3_b = fit_m3_modal_transfer(fit_sgt1b["i_ampa"], fit_sgt1b["i_gaba"], fit_sgt1b["lfp"], dt_ms, mod_b, n_modes=3)
    m3_m = fit_m3_modal_transfer(fit_mgt1["i_ampa"], fit_mgt1["i_gaba"], fit_mgt1["lfp"], dt_ms, mod_m, n_modes=3)

    def _eval_block(true_lfp: np.ndarray, preds: dict[str, np.ndarray], pm3: np.ndarray) -> dict:
        return {
            "RWS": {
                **evaluate_heldout_fidelity(true_lfp, preds["RWS"], dt_ms),
                "cross_spec": evaluate_complex_cross_spectral_agreement(true_lfp, preds["RWS"], dt_ms),
            },
            "M2": {
                **evaluate_heldout_fidelity(true_lfp, preds["M2"], dt_ms),
                "cross_spec": evaluate_complex_cross_spectral_agreement(true_lfp, preds["M2"], dt_ms),
            },
            "M3_K3": {
                **evaluate_heldout_fidelity(true_lfp, pm3, dt_ms),
                "cross_spec": evaluate_complex_cross_spectral_agreement(true_lfp, pm3, dt_ms),
            },
        }

    seed_rows = []
    for s in test_seeds:
        ta = _sim_and_lfp(s, 1.5, dt_ms=dt_ms, cm=1.0, rm=20000.0, ra=150.0, ampa_max_um=280.0)
        tb = _sim_and_lfp(s, 1.5, dt_ms=dt_ms, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
        tm = _sim_and_lfp(s, 1.5, dt_ms=dt_ms, cm=1.0, rm=30000.0, ra=150.0, ampa_max_um=None)
        pa = predict_nested_transfer_models(nest_a, ta["i_ampa"], ta["i_gaba"])
        pb = predict_nested_transfer_models(nest_b, tb["i_ampa"], tb["i_gaba"])
        pm = predict_nested_transfer_models(nest_m, tm["i_ampa"], tm["i_gaba"])
        pm3_a = predict_m3_modal_transfer(m3_a, ta["i_ampa"], ta["i_gaba"])
        pm3_b = predict_m3_modal_transfer(m3_b, tb["i_ampa"], tb["i_gaba"])
        pm3_m = predict_m3_modal_transfer(m3_m, tm["i_ampa"], tm["i_gaba"])
        seed_rows.append(
            {
                "seed": int(s),
                "finite": True,
                "rate_hz": ta["rate_hz"],
                "S_GT1a": _eval_block(ta["lfp"], pa, pm3_a),
                "S_GT1b": _eval_block(tb["lfp"], pb, pm3_b),
                "M_GT1": _eval_block(tm["lfp"], pm, pm3_m),
            }
        )

    # Discretization diagnostic on S_GT1b M3_K3: dt=0.2 ms vs dt=0.05 ms (apples-to-apples t_s=0.8)
    fit_b_coarse = _sim_and_lfp(fit_seed, 1.5, t_s=0.8, dt_ms=0.2, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    m3_b_coarse = fit_m3_modal_transfer(fit_b_coarse["i_ampa"], fit_b_coarse["i_gaba"], fit_b_coarse["lfp"], 0.2, mod_b, n_modes=3)
    test_b_coarse = _sim_and_lfp(test_seeds[0], 1.5, t_s=0.8, dt_ms=0.2, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    pm3_b_coarse = predict_m3_modal_transfer(m3_b_coarse, test_b_coarse["i_ampa"], test_b_coarse["i_gaba"])

    fit_b_fine = _sim_and_lfp(fit_seed, 1.5, t_s=0.8, dt_ms=0.05, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    m3_b_fine = fit_m3_modal_transfer(fit_b_fine["i_ampa"], fit_b_fine["i_gaba"], fit_b_fine["lfp"], 0.05, mod_b, n_modes=3)
    test_b_fine = _sim_and_lfp(test_seeds[0], 1.5, t_s=0.8, dt_ms=0.05, cm=2.0, rm=20000.0, ra=600.0, ampa_max_um=120.0)
    pm3_b_fine = predict_m3_modal_transfer(m3_b_fine, test_b_fine["i_ampa"], test_b_fine["i_gaba"])
    dt_diag = {
        "S_GT1b_M3_K3_dt_0p2ms": {
            **evaluate_heldout_fidelity(test_b_coarse["lfp"], pm3_b_coarse, 0.2),
            "cross_spec": evaluate_complex_cross_spectral_agreement(test_b_coarse["lfp"], pm3_b_coarse, 0.2),
        },
        "S_GT1b_M3_K3_dt_0p05ms": {
            **evaluate_heldout_fidelity(test_b_fine["lfp"], pm3_b_fine, 0.05),
            "cross_spec": evaluate_complex_cross_spectral_agreement(test_b_fine["lfp"], pm3_b_fine, 0.05),
        },
    }
    dryad_ref = evaluate_dryad_j5r51_reference("/mnt/f/warehouse/papers_o87/mazzoni2015/dryad_j5r51")

    m3_r2_a = float(np.mean([r["S_GT1a"]["M3_K3"]["r2"] for r in seed_rows]))
    m3_r2_b = float(np.mean([r["S_GT1b"]["M3_K3"]["r2"] for r in seed_rows]))
    m3_r2_m = float(np.mean([r["M_GT1"]["M3_K3"]["r2"] for r in seed_rows]))
    criteria = {
        "MAZ-P6-API": {"pass": bool(all(r["finite"] for r in seed_rows) and silent_probe["rate_hz"] == 0.0)},
        "MAZ-P6-M3": {"pass": bool(m3_r2_a > 0.95 and m3_r2_b > 0.75 and m3_r2_m > 0.90)},
        "MAZ-P3-PRESERVED": {
            "pass": False,
            "note": "Unsigned P3_v2_draft.md; S-GT1/M-GT1 reduced cable != Dryad/LFPy 3D oracle (Dryad HTTP 401/403 gate) and RWS 6 ms lag mismatch preserved",
        },
    }
    score_payload = {
        "paper": "mazzoni2015",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": fit_sgt1a["dtype"],
        "fit_seed": int(fit_seed),
        "seeds": list(test_seeds),
        "dt_ms": dt_ms,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "silent_0p5_rate_hz": silent_probe["rate_hz"],
        "h2_exact_k3": {
            "S_GT1a_frac": float(h2_a["by_k"][3]["exact_h2_energy_captured"]),
            "S_GT1b_frac": float(h2_b["by_k"][3]["exact_h2_energy_captured"]),
            "M_GT1_frac": float(h2_m["by_k"][3]["exact_h2_energy_captured"]),
        },
        "mean_m3_k3_r2": {"S_GT1a": m3_r2_a, "S_GT1b": m3_r2_b, "M_GT1": m3_r2_m},
        "dt_discretization_diagnostic": dt_diag,
        "dryad_reference": dryad_ref,
        "criteria": criteria,
        "seed_rows": seed_rows,
        "verdict": "in progress",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": fit_sgt1a["dtype"],
        "seeds": list(test_seeds),
        "regime": "mazzoni2015_p6_public_api_fresh_seeds",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "criteria": res["criteria"]}, indent=2))
