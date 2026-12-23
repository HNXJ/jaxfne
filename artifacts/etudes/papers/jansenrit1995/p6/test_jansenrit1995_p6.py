"""P6 qualification tests for Jansen & Rit (1995) Fig. 3 (receipt + live runtime check)."""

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

from run_jr_fig3 import run_c  # noqa: E402


def test_jansenrit1995_p6_score_and_manifest_schema():
    score = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for key in ("git_sha", "backend", "dtype", "seeds", "regime"):
        assert key in manifest
    assert score["paper"] == "jansenrit1995"
    assert score["science_verdict"] == "PASS"
    assert all(score["criteria"][k]["pass"] for k in ("JR-E1", "JR-E2", "JR-E3", "JR-E4"))
    assert score["criteria"]["JR-P6-API-CONFIG"]["pass"] is False


def test_jansenrit1995_p6_route_receipt_closes_the_api_gap():
    score = json.loads((HERE / "score_p6_route.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "manifest_route.json").read_text(encoding="utf-8"))
    assert score["stage"] == "P6-route" and score["dtype"] == "float64" and manifest["dtype"] == "float64"
    assert score["seeds"] == [100, 101] == manifest["seeds"]
    crit = score["criteria"]
    assert all(crit[k]["pass"] for k in ("JR-E1", "JR-E2", "JR-E3", "JR-E4", "JR-P6-API-CONFIG", "JR-P6-API-EQUIV"))
    assert score["p6_api_verdict"] == "PASS"
    # the earlier GAP receipt stays as evidence
    old = json.loads((HERE / "score_p6.json").read_text(encoding="utf-8"))
    assert old["criteria"]["JR-P6-API-CONFIG"]["pass"] is False


def test_jansenrit1995_p6_route_matches_function_level_live():
    import jax
    import jaxfne as J
    import numpy as np
    from run_jr_fig3 import P_HIGH, P_LOW, STANDARD, drive
    from jaxfne.emitters_jansen_rit import simulate_jansen_rit

    jax.config.update("jax_enable_x64", True)
    try:
        c, seed, t_s, dt_s = 135.0, 100, 1.0, 0.0001
        n = int(round(t_s / dt_s))
        want = simulate_jansen_rit(
            STANDARD["A"], STANDARD["B"], STANDARD["a"], STANDARD["b"], c, 0.8 * c, 0.25 * c, 0.25 * c,
            STANDARD["e0"], STANDARD["v0"], STANDARD["r"], dt_s, n, drive(seed, n, dt_s, 0.002),
        )["eeg"]
        cfg = J.configuration().network(name="JR", n=1).emitter(
            family="jansen_rit", jansen_rit_params={"C": c},
            jansen_rit_drive={"kind": "uniform", "low": P_LOW, "high": P_HIGH, "hold_ms": 2.0},
        )
        sim = J.Simulation(duration_ms=t_s * 1000.0, dt_ms=0.1, seed=seed, runtime=J.RuntimeConfig(dtype="float64"))
        got = np.asarray(J.construct(cfg).simulate(sim).V_m)[:, 0]
        assert np.array_equal(got, want)
    finally:
        jax.config.update("jax_enable_x64", False)


def test_jansenrit1995_p6_live_alpha_smoke():
    row = run_c(135.0, seed=100, t_s=6.0, dt_s=0.0001, hold_s=0.002, discard_s=1.0)
    assert row["finite"] is True
    assert 8.0 <= row["f_peak_hz"] <= 13.0
