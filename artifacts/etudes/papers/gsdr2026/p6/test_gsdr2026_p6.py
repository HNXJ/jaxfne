"""P6 public-API qualification tests for GSDR (2026) (receipt + live runtime check)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_RUN_DIR = HERE.parent / "run"
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_RUN_DIR) not in sys.path:
    sys.path.insert(0, str(_RUN_DIR))

import jaxfne as J
assert "site-packages" not in J.__file__, (
    f"P-025: imported jaxfne from {J.__file__}, expected repo tree"
)
import numpy as np
import run_gsdr as rg  # noqa: E402


def test_gsdr2026_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "gsdr2026"
    assert score["backend"] == "cpu"
    assert score["criteria"]["GSDR-P6-API"]["pass"] is True
    assert score["criteria"]["GSDR-P3-PRESERVED"]["pass"] is False
    assert score["verdict"] == "FAIL"
    for row in score["seed_rows"]:
        if row["spikes_500_1000"] == 0:
            assert row["kappa_500_1000"] is None
            assert row["driven"] is False


def test_gsdr2026_p6_live_public_api_smoke():
    cfg, _ = rg.build_spec(local_seed=100, edge_seed=100)
    model = J.construct(cfg)
    sig = model.simulate(J.Simulation(duration_ms=20.0, dt_ms=rg.DT_MS))
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
