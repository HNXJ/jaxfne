"""P6 public-API qualification tests for Mazzoni et al. (2015)."""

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
from mazzoni2015_api import build_sim, build_spec  # noqa: E402


def test_mazzoni2015_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "mazzoni2015"
    assert score["criteria"]["MAZ-P6-API"]["pass"] is True
    assert score["criteria"]["MAZ-P6-M3"]["pass"] is True
    assert score["criteria"]["MAZ-P3-PRESERVED"]["pass"] is False
    assert "M_GT1" in score["mean_m3_k3_r2"]
    assert "matched_grid_operator_dt_sensitivity" in score
    assert "lif_network_dt_rate_diagnostic" in score
    assert "dryad_reference" in score
    row0 = score["seed_rows"][0]
    assert "M_GT1" in row0
    for key in ("coherence_gamma", "abs_phase_err_gamma_deg", "complex_corr_gamma"):
        assert key in row0["M_GT1"]["M3_K3"]["cross_spec"]
    assert score["verdict"] == "in progress"


def test_mazzoni2015_p6_live_public_api_smoke():
    model = J.construct(
        build_spec(n_e=80, n_i=20, seed=100),
        nt.RuntimeConfiguration(seed=100, duration_ms=50.0, dt_ms=0.2, emitter="lif"),
    )
    sig = model.simulate(build_sim(1.5, T_s=0.05, dt_ms=0.2, seed=100))
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
