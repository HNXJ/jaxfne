"""P6 qualification tests for Brunel (2000) Fig. 8 (receipt + live runtime check)."""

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
from brunel2000_api import DT_MS, build_sim, build_spec  # noqa: E402
from jaxfne import neuronal_tensor as nt  # noqa: E402


def test_brunel2000_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "brunel2000"
    assert score["n_neurons"] == 12500
    assert len(score["criteria"]) == 9
    assert sum(1 for v in score["criteria"].values() if v["pass"]) == 8
    assert score["criteria"]["BRU-E2"]["pass"] is False


def test_brunel2000_p6_dt0p1_receipt_closes_bru_e2():
    score = json.loads((HERE / "score_p6_dt0p1.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest_dt0p1.json").read_text(encoding="utf-8"))
    assert manifest["git_sha"] == score["git_sha"] and manifest["seeds"] == score["seeds"] == [100]
    assert score["dt_ms"] == 0.1 and score["n_neurons"] == 12500 and score["duration_s"] == 2.5
    crit = score["criteria"]
    assert len(crit) == 9 and all(c["pass"] for c in crit.values())
    e2 = crit["BRU-E2"]
    # Recompute the pass from the value: the stored flag alone cannot fail.
    assert abs(e2["value"] - 180.0) / 180.0 == e2["rel_err"] and e2["rel_err"] <= 0.06
    # The dt=0.5 ms receipt is preserved beside it, still failing BRU-E2.
    old = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    assert old["dt_ms"] == 0.5 and old["criteria"]["BRU-E2"]["pass"] is False


def test_brunel2000_p6_runner_default_dt_matches_its_preserved_receipt():
    """A no-argument rerun writes score_p6.json, so it must keep that receipt's dt."""
    import inspect

    sys.path.insert(0, str(HERE))
    from run_p6_public_api import run_p6

    old = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    assert inspect.signature(run_p6).parameters["dt_ms"].default == old["dt_ms"] == 0.5


def test_brunel2000_p6_live_public_api_smoke():
    model = J.construct(
        build_spec(point="C", n=100, seed=100),
        nt.RuntimeConfiguration(seed=100, duration_ms=50.0, dt_ms=DT_MS, emitter="lif", dtype="float32"),
    )
    sig = model.simulate(build_sim(point="C", n=100, T_s=0.05, dt_ms=DT_MS, seed=100, dtype="float32"))
    assert bool(np.isfinite(np.asarray(sig.V_m)).all())
