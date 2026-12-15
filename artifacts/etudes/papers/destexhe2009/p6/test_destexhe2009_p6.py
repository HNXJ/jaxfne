"""P6 public-API qualification tests for Destexhe (2009) (receipt + live runtime check)."""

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

import jaxfne as J
assert "site-packages" not in J.__file__, (
    f"P-025: imported jaxfne from {J.__file__}, expected repo tree"
)
import numpy as np
from destexhe_api import DT_MS, build_spec, kick_drive, single_cell  # noqa: E402


def test_destexhe2009_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "destexhe2009"
    assert score["criteria"]["DES-P6-API"]["pass"] is True
    assert score["criteria"]["DES-P3-PRESERVED"]["pass"] is False
    assert score["verdict"] == "FAIL"


def test_destexhe2009_p6_live_public_api_smoke():
    rs = np.asarray(single_cell("RS", "depol"), dtype=bool)
    assert int(rs.sum()) > 0
    model = build_spec(n_rs=40, n_fs=10, seed=100)
    sig = model.simulate(J.Simulation(duration_ms=20.0, dt_ms=DT_MS, poisson_drive=kick_drive(100)))
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
