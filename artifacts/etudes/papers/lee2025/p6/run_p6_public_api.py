"""P6 public-API qualification for Lee, Pennartz & Mejias (2025) Stage-0 motifs.

Executes native public-API ``emitter="rate"`` with zero-intercept ``transfer="relu"``
(closing Core gap G1) across ``(BU, TD)`` contrasts via ``jaxfne.construct`` +
``model.simulate`` and verifies convergence against the analytical KKT fixed point,
while preserving unresolved Fig. 7 stimulus magnitudes (173 vs [135, 215]) and
Stage-1 Hebbian gap G2.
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
from jaxfne._construct_rate import rate_edge_arrays  # noqa: E402
from lee2025_motif_check import (  # noqa: E402
    TAU_MS,
    build_microcircuit_spec,
    characterize_feasible_contrast_sets,
    enumerate_connectivity_matrices,
    matched_edge_transitions,
    run_cocopc_exact_stage0_search,
    run_stage1_hebbian_pc_experiment,
    solve_active_set_steady_state,
    verify_relu_stability_and_trajectory,
)


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_p6(*, t_s: float = 1.0, dt_ms: float = 0.5) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()

    cw = characterize_feasible_contrast_sets()
    trans = matched_edge_transitions(cw)
    W_all = enumerate_connectivity_matrices()
    univ_idx = int(np.argmax(cw["universal_mask"]))
    w_univ = W_all[univ_idx]

    contrasts = [
        {"name": "eq_1_1", "E": 1.0, "PV": 0.0, "SST": 0.0, "VIP": 1.0},
        {"name": "td_1_2", "E": 1.0, "PV": 0.0, "SST": 0.0, "VIP": 2.0},
        {"name": "bu_2_1", "E": 2.0, "PV": 0.0, "SST": 0.0, "VIP": 1.0},
    ]
    contrast_rows = []
    realized_dtype = "float32"
    for row in contrasts:
        drives = {k: float(row[k]) for k in ("E", "PV", "SST", "VIP")}
        model = J.construct(
            build_microcircuit_spec(w_univ, transfer="relu", drives=drives),
            nt.RuntimeConfiguration(seed=0, duration_ms=float(t_s) * 1000.0, dt_ms=float(dt_ms), emitter="rate"),
        )
        sig = model.simulate(
            J.Simulation(
                duration_ms=float(t_s) * 1000.0,
                dt_ms=float(dt_ms),
                seed=0,
                runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
            )
        )
        rates = np.asarray(sig.V_m, dtype=np.float64)
        assert bool(np.isfinite(rates).all()), f"non-finite rates for {row['name']}"
        realized_dtype = str(np.asarray(sig.V_m).dtype)
        r_end = rates[-1]

        arr = rate_edge_arrays(model)
        w_realized = np.zeros((4, 4), dtype=np.float64)
        for p, q, wt in zip(arr["pre"], arr["post"], arr["weight"], strict=True):
            w_realized[int(q), int(p)] += float(wt)
        u_ext = np.asarray(model.params["emitter"].drive, dtype=np.float64)
        ok, r_kkt = solve_active_set_steady_state(w_realized, u_ext)
        assert ok, f"KKT solver failed for {row['name']}"
        err = float(np.max(np.abs(r_end - r_kkt)))
        stability = verify_relu_stability_and_trajectory(
            w_realized, u_ext, r_end, tau_ms=TAU_MS, dt_ms=float(dt_ms), delay_steps=1, n_steps=1000
        )
        contrast_rows.append(
            {
                "contrast": row["name"],
                "finite": True,
                "r_end": [float(x) for x in r_end],
                "r_kkt": [float(x) for x in r_kkt],
                "max_abs_err": err,
                "stability": stability,
            }
        )

    unstable_neg_ctrl = verify_relu_stability_and_trajectory(
        np.array([[1.5]]), np.array([-0.5]), np.array([1.0]), tau_ms=TAU_MS, dt_ms=float(dt_ms), n_steps=1000
    )
    unstable_delay_ctrl = verify_relu_stability_and_trajectory(
        np.array([[-2.5]]), np.array([3.5]), np.array([1.0]), tau_ms=5.0, dt_ms=1.0, delay_steps=10, n_steps=600
    )
    cocopc_s0 = run_cocopc_exact_stage0_search()
    stage1_pc = run_stage1_hebbian_pc_experiment(seed=0, n_epochs=80)

    max_kkt_err = max(r["max_abs_err"] for r in contrast_rows)
    all_stable = all(
        r["stability"]["active_set_consistent"]
        and r["stability"]["dynamically_stable"]
        and r["stability"]["trajectory_converged"]
        for r in contrast_rows
    )
    neg_ctrl_caught = bool(
        unstable_neg_ctrl["active_set_consistent"]
        and not unstable_neg_ctrl["dynamically_stable"]
        and unstable_neg_ctrl["trajectory_diverged_or_oscillated"]
        and unstable_delay_ctrl["active_set_consistent"]
        and unstable_delay_ctrl["continuous_max_real_eig"] < 0.0
        and not unstable_delay_ctrl["dynamically_stable"]
        and unstable_delay_ctrl["trajectory_diverged_or_oscillated"]
    )
    criteria = {
        "LEE-P6-API-RELU": {"pass": bool(max_kkt_err < 1e-4)},
        "LEE-P6-RELU-STABILITY": {"pass": bool(all_stable and neg_ctrl_caught)},
        "LEE-P6-STAGE0-CW": {"pass": bool(cw["counts"]["total"] == 512 and cw["counts"]["universal"] == 135)},
        "LEE-P6-STAGE1-HEBBIAN": {
            "pass": bool(
                stage1_pc["beats_null_lr0_unseen"]
                and stage1_pc["beats_shuffled_unseen"]
                and len(stage1_pc["ablations_unseen"]) == 4
            )
        },
        "LEE-P3-PRESERVED": {
            "pass": False,
            "note": "Unsigned P3_v2_draft.md; Fig. 7 stimulus amplitudes (173 vs [135, 215]) & full MNIST Stage-1 scale remain open",
        },
    }
    score_payload = {
        "paper": "lee2025",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": [0],
        "tau_ms": TAU_MS,
        "dt_ms": float(dt_ms),
        "duration_s": float(t_s),
        "universal_motif_index": univ_idx,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "max_kkt_err": float(max_kkt_err),
        "unstable_negative_control": unstable_neg_ctrl,
        "unstable_delay_negative_control": unstable_delay_ctrl,
        "cocopc_exact_stage0": cocopc_s0,
        "stage1_hebbian_pc": stage1_pc,
        "cw_counts": cw["counts"],
        "key_edge_deltas": {
            "VIP->VIP": trans["VIP->VIP"]["net_universal_delta"],
            "SST->VIP": trans["SST->VIP"]["net_universal_delta"],
            "PV->VIP": trans["PV->VIP"]["net_universal_delta"],
            "PV->SST": trans["PV->SST"]["net_universal_delta"],
            "SST->PV": trans["SST->PV"]["net_universal_delta"],
        },
        "contrast_rows": contrast_rows,
        "criteria": criteria,
        "verdict": "in progress",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": [0],
        "regime": "lee2025_p6_public_api_relu_stage0",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "criteria": res["criteria"]}, indent=2))
