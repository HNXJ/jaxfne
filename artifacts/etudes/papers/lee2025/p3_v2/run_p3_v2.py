"""Frozen P3 v2 held-out execution (seeds 20-24) for Lee, Pennartz & Mejias (2025)."""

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

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside repo", J.__file__)

from jaxfne import neuronal_tensor as nt  # noqa: E402
from jaxfne._construct_rate import rate_edge_arrays  # noqa: E402
from lee2025_motif_check import (  # noqa: E402
    TAU_MS,
    build_microcircuit_spec,
    characterize_feasible_contrast_sets,
    enumerate_connectivity_matrices,
    run_stage1_hebbian_pc_experiment,
    solve_active_set_steady_state,
    verify_relu_stability_and_trajectory,
)

SEEDS = (20, 21, 22, 23, 24)


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def main() -> int:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()

    cw = characterize_feasible_contrast_sets()
    W_all = enumerate_connectivity_matrices()
    univ_idx = int(np.argmax(cw["universal_mask"]))
    w_univ = W_all[univ_idx]

    contrasts = [
        {"name": "eq_1_1", "E": 1.0, "PV": 0.0, "SST": 0.0, "VIP": 1.0},
        {"name": "td_1_2", "E": 1.0, "PV": 0.0, "SST": 0.0, "VIP": 2.0},
        {"name": "bu_2_1", "E": 2.0, "PV": 0.0, "SST": 0.0, "VIP": 1.0},
    ]
    contrast_rows = []
    disagreements = 0
    for row in contrasts:
        drives = {k: float(row[k]) for k in ("E", "PV", "SST", "VIP")}
        model = J.construct(
            build_microcircuit_spec(w_univ, transfer="relu", drives=drives),
            nt.RuntimeConfiguration(seed=0, duration_ms=1000.0, dt_ms=0.5, emitter="rate"),
        )
        sig = model.simulate(
            J.Simulation(duration_ms=1000.0, dt_ms=0.5, seed=0, runtime=J.RuntimeConfig(recurrent_backend="edge_list"))
        )
        r_end = np.asarray(sig.V_m, dtype=np.float64)[-1]
        arr = rate_edge_arrays(model)
        w_real = np.zeros((4, 4), dtype=np.float64)
        for p, q, wt in zip(arr["pre"], arr["post"], arr["weight"], strict=True):
            w_real[int(q), int(p)] += float(wt)
        u_ext = np.asarray(model.params["emitter"].drive, dtype=np.float64)
        ok, r_kkt = solve_active_set_steady_state(w_real, u_ext)
        stab = verify_relu_stability_and_trajectory(w_real, u_ext, r_end, tau_ms=TAU_MS, dt_ms=0.5, delay_steps=1, n_steps=1000)
        if stab["dynamically_stable"] != stab["trajectory_converged"]:
            disagreements += 1
        contrast_rows.append({"contrast": row["name"], "kkt_ok": ok, "max_abs_err": float(np.max(np.abs(r_end - r_kkt))), "stability": stab})

    neg_cont = verify_relu_stability_and_trajectory(np.array([[1.5]]), np.array([-0.5]), np.array([1.0]), tau_ms=TAU_MS, dt_ms=0.5, n_steps=1000)
    neg_del = verify_relu_stability_and_trajectory(np.array([[-2.5]]), np.array([3.5]), np.array([1.0]), tau_ms=5.0, dt_ms=1.0, delay_steps=10, n_steps=600)

    seed_rows = [run_stage1_hebbian_pc_experiment(seed=s, n_epochs=80) for s in SEEDS]
    n_seed_pass = sum(
        1
        for r in seed_rows
        if r["beats_null_lr0_unseen"]
        and r["beats_shuffled_unseen"]
        and r["shuffled_same_class_collisions"] == 0
        and r["shuffled_fixed_points"] == 0
        and all(np.isfinite(v["recon_mse"]) for v in r["ablations_unseen"].values())
    )
    mean_heb = float(np.mean([r["unseen_mse_hebbian"] for r in seed_rows]))
    mean_shuf = float(np.mean([r["unseen_mse_shuffled"] for r in seed_rows]))
    mean_null = float(np.mean([r["unseen_mse_null_lr0"] for r in seed_rows]))

    relu_pass = bool(
        all(
            r["kkt_ok"]
            and r["max_abs_err"] < 1e-4
            and r["stability"]["active_set_consistent"]
            and r["stability"]["dynamically_stable"]
            and r["stability"]["trajectory_converged"]
            for r in contrast_rows
        )
        and neg_cont["active_set_consistent"]
        and not neg_cont["dynamically_stable"]
        and neg_cont["trajectory_diverged_or_oscillated"]
        and neg_del["active_set_consistent"]
        and neg_del["continuous_max_real_eig"] < 0.0
        and not neg_del["dynamically_stable"]
        and neg_del["trajectory_diverged_or_oscillated"]
    )
    hebb_pass = bool(n_seed_pass >= 4 and mean_heb < mean_shuf and mean_heb < mean_null)

    criteria = {
        "LEE-P3-V2-RELU": {"pass": relu_pass, "n_classification_disagreements": disagreements},
        "LEE-P3-V2-HEBBIAN": {
            "pass": hebb_pass,
            "n_pass": n_seed_pass,
            "n_total": len(seed_rows),
            "mean_unseen_mse_hebbian": mean_heb,
            "mean_unseen_mse_shuffled": mean_shuf,
            "mean_unseen_mse_null_lr0": mean_null,
        },
        "LEE-P3-V2-FULLSCALE": {
            "pass": False,
            "status": "DEFERRED",
            "note": "Exact Fig. 7 173/512 stimulus magnitudes ([135, 215]) & full MNIST Stage-1 remain open",
        },
    }
    verdict = "Track1+Track2 PASS; full-scale MNIST/Fig7 DEFERRED" if (relu_pass and hebb_pass) else "FAIL"

    payload = {
        "paper": "lee2025",
        "stage": "P3_v2",
        "git_sha": sha,
        "backend": backend,
        "seeds": list(SEEDS),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "contrast_rows": contrast_rows,
        "unstable_continuous_negative_control": neg_cont,
        "unstable_delay_negative_control": neg_del,
        "stage1_seed_rows": seed_rows,
        "criteria": criteria,
        "verdict": verdict,
    }
    manifest = {
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32 (ReLU) + float64 (Stage-1 Hebbian)",
        "seeds": list(SEEDS),
        "regime": "lee2025_p3_v2_heldout",
    }
    (_HERE / "score_p3_v2.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary_md = (
        "# RESULT_P3_V2 — Lee, Pennartz & Mejias (2025) Held-Out Evaluation (Seeds 20–24)\n\n"
        f"**Verdict:** `{verdict}` · **Git SHA:** `{sha}` · **Elapsed:** `{payload['elapsed_s']} s`\n\n"
        f"- `LEE-P3-V2-RELU`: `{relu_pass}` (`disagreements={disagreements}`)\n"
        f"- `LEE-P3-V2-HEBBIAN`: `{hebb_pass}` (`{n_seed_pass}/5`; `mean_hebbian={mean_heb:.5f}` vs `shuffled={mean_shuf:.5f}` & `null={mean_null:.5f}`)\n"
        "- `LEE-P3-V2-FULLSCALE`: `DEFERRED` (Fig. 7 `173/512` & full MNIST Stage-1)\n"
    )
    (_HERE / "RESULT_P3_V2.md").write_text(summary_md, encoding="utf-8")
    print(json.dumps({"verdict": verdict, "criteria": criteria}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
