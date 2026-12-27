"""P6 public-API qualification tests for Lee, Pennartz & Mejias (2025)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_PAPER_DIR = HERE.parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(_PAPER_DIR))

import jaxfne as J  # noqa: E402

assert "site-packages" not in J.__file__, (
    f"P-025: imported jaxfne from {J.__file__}, expected repo tree"
)

import numpy as np  # noqa: E402
from jaxfne import neuronal_tensor as nt  # noqa: E402
from jaxfne._construct_rate import rate_edge_arrays  # noqa: E402
from lee2025_motif_check import (  # noqa: E402
    build_microcircuit_spec,
    enumerate_connectivity_matrices,
    solve_active_set_steady_state,
)


def test_lee2025_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "lee2025"
    assert score["criteria"]["LEE-P6-API-RELU"]["pass"] is True
    assert score["criteria"]["LEE-P6-RELU-STABILITY"]["pass"] is True
    assert score["criteria"]["LEE-P6-STAGE0-CW"]["pass"] is True
    assert score["criteria"]["LEE-P6-STAGE1-HEBBIAN"]["pass"] is True
    assert score["criteria"]["LEE-P3-PRESERVED"]["pass"] is False
    assert "cocopc_exact_stage0" in score
    assert "stage1_hebbian_pc" in score
    assert "unstable_negative_control" in score
    assert "unstable_delay_negative_control" in score
    assert "unseen_test_sha256" in score["stage1_hebbian_pc"]
    assert score["stage1_hebbian_pc"]["beats_shuffled_unseen"] is True
    assert score["max_kkt_err"] < 1e-4
    assert score["verdict"] == "in progress"


def test_lee2025_p6_result_page_quotes_the_receipt():
    """The Stage-1 numbers on RESULT_P6.md are the ones in score_p6.json."""
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))["stage1_hebbian_pc"]
    page = (HERE / "RESULT_P6.md").read_text(encoding="utf-8")
    want = [
        "unseen_mse_hebbian = %.5f" % score["unseen_mse_hebbian"],
        "unseen_mse_shuffled = %.5f" % score["unseen_mse_shuffled"],
        "unseen_mse_null_lr0 = %.5f" % score["unseen_mse_null_lr0"],
    ]
    for name in ("PV_off", "SST_off", "VIP_off"):
        row = score["ablations_unseen"][name]
        want.append("%s: %.5f (%+.5f)" % (name, row["recon_mse"], row["delta_mse_vs_control"]))
    missing = [w for w in want if w not in page]
    assert not missing, "RESULT_P6.md does not match score_p6.json: %s" % missing


def test_lee2025_p6_live_relu_public_api_smoke():
    w0 = enumerate_connectivity_matrices()[0]
    model = J.construct(
        build_microcircuit_spec(w0, transfer="relu", drives={"E": 1.0, "PV": 0.0, "SST": 0.0, "VIP": 2.0}),
        nt.RuntimeConfiguration(seed=0, duration_ms=1000.0, dt_ms=0.5, emitter="rate"),
    )
    sig = model.simulate(
        J.Simulation(
            duration_ms=1000.0,
            dt_ms=0.5,
            seed=0,
            runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
        )
    )
    rates = np.asarray(sig.V_m, dtype=np.float64)
    assert bool(np.isfinite(rates).all())
    arr = rate_edge_arrays(model)
    w_realized = np.zeros((4, 4), dtype=np.float64)
    for p, q, wt in zip(arr["pre"], arr["post"], arr["weight"], strict=True):
        w_realized[int(q), int(p)] += float(wt)
    u_ext = np.asarray(model.params["emitter"].drive, dtype=np.float64)
    ok, r_kkt = solve_active_set_steady_state(w_realized, u_ext)
    assert ok and float(np.max(np.abs(rates[-1] - r_kkt))) < 1e-4
