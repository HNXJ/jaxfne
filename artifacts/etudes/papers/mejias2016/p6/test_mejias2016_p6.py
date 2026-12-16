"""P6 public-API qualification tests for Mejias et al. (2016)."""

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
from mejias2016_api import build_mejias_original_rate_spec  # noqa: E402


def test_mejias2016_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "mejias2016"
    assert score["criteria"]["MEJ-P6-API"]["pass"] is True
    assert score["criteria"]["MEJ-P6-EIGEN"]["pass"] is True
    assert score["criteria"]["MEJ-P3-PRESERVED"]["pass"] is False
    eig = score["eigenmode_summary"]
    for req in ("std_gamma_residue_norm", "orth_gamma_residue_norm", "abs_residue_reduction", "abs_psd_reduction", "suppression_ratio"):
        assert req in eig
    assert score["verdict"] == "in progress"


def test_mejias2016_p6_live_public_api_smoke():
    model = J.construct(
        build_mejias_original_rate_spec(two_area=True, s=0.05, gw=1.0, i_e=8.0, seed=100),
        nt.RuntimeConfiguration(seed=100, duration_ms=50.0, dt_ms=0.2, emitter="rate"),
    )
    sig = model.simulate(
        J.Simulation(
            duration_ms=50.0,
            dt_ms=0.2,
            seed=100,
            runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
        )
    )
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
