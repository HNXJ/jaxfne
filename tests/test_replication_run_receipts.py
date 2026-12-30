"""Runners, scorers and stored receipts of replication runs in ``artifacts/etudes/papers``."""

from __future__ import annotations

from pathlib import Path
import importlib.util
import json
import re

import numpy as np


# Verification tests for Izhikevich 2003 Fig. 1 (model traces only, Option A).

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG1_DIR = REPO_ROOT / "artifacts" / "etudes" / "papers" / "izhikevich2003" / "fig1"
RUN_FIG1 = FIG1_DIR / "run_fig1.py"
FIG1_SCORE_JSON = FIG1_DIR / "scores" / "fig1_score.json"


def _load_run_fig1():
    spec = importlib.util.spec_from_file_location("run_fig1_under_test", RUN_FIG1)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fig1_receipt_matches_fresh_evaluation():
    saved = json.loads(FIG1_SCORE_JSON.read_text(encoding="utf-8"))
    mod = _load_run_fig1()
    fresh = mod.evaluate_fig1()
    assert saved["panel_statuses"] == fresh["panel_statuses"]
    for key in ("F1-RS", "F1-IB", "F1-FS"):
        assert saved["criteria"][key]["verdict"] == fresh["criteria"][key]["verdict"], key
        assert saved["criteria"][key]["numbers"]["n_spikes"] == fresh["criteria"][key]["numbers"]["n_spikes"], key
    assert saved["panel_statuses"] == {"1 RS": "partial", "1 IB": "partial", "1 FS": "fail"}


def test_fig1_negative_controls_all_fail_as_required():
    saved = json.loads(FIG1_SCORE_JSON.read_text(encoding="utf-8"))
    expected = ("K1-RS", "K1-IB", "K1-FS", "K2-RS", "K2-IB", "K2-FS")
    assert set(saved["controls"]) == set(expected)
    for cid in expected:
        assert saved["controls"][cid]["verdict"] == "fail", cid
        assert saved["controls"][cid]["failed_as_required"] is True, cid


def test_fig1_criteria_reject_planted_failures():
    mod = _load_run_fig1()
    run_izh, _ = mod._load_lane()
    # Constant-ISI RS train (no adaptation) must fail eval_c1.
    const_rows = [100 + 300 * k for k in range(10)]
    assert run_izh.eval_c1(const_rows, mod.EVENT_ROW, mod.DT_MS)["verdict"] == "fail"
    # Slow tonic IB train (no initial burst) must fail eval_c2.
    tonic_rows = [100 + 300 * k for k in range(10)]
    assert run_izh.eval_c2(tonic_rows, mod.EVENT_ROW, mod.DT_MS)["verdict"] == "fail"


# Verification tests for Destexhe 2009 1D and 6B recovery receipt.

REPO_ROOT = Path(__file__).resolve().parents[1]
REC_DIR = REPO_ROOT / "artifacts" / "etudes" / "papers" / "destexhe2009" / "recovery"
RECOVERY_RUNNER = REC_DIR / "run_recovery_1d6b.py"
RECOVERY_SCORE_JSON = REC_DIR / "scores" / "recovery_1d6b_score.json"


def _load_recovery_runner():
    spec = importlib.util.spec_from_file_location("run_recovery_1d6b_under_test", RECOVERY_RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_destexhe_recovery_receipt_schema_and_controls():
    saved = json.loads(RECOVERY_SCORE_JSON.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["backend"] == "cpu"
    assert saved["dtype"] == "float32"

    p1d = saved["panel_1D"]
    assert p1d["criteria"]["claim_pass"] is True
    assert p1d["criteria"]["all_quant_pass"] is True
    assert p1d["criteria"]["K3_breaks_claim"] is True
    assert p1d["control_K3_a0"]["claim_pass"] is False
    assert p1d["verdict"] == "recovery pass (considerable)"

    p6b = saved["panel_6B"]
    assert p6b["heldout_seeds"] == [20, 21, 22, 23, 24]
    assert p6b["criteria"]["C1_6A_dead_all"] is True
    assert p6b["criteria"]["K_no_rec_dead_all"] is True
    assert p6b["criteria"]["n_pass"] == 2
    assert p6b["criteria"]["population_pass"] is False
    assert p6b["verdict"] == "recovery open"

    assert saved["panel_verdicts"] == {
        "1D": "recovery pass (considerable)",
        "6B": "recovery open",
    }


def test_destexhe_1d_recovery_and_k3_reproduce():
    saved = json.loads(RECOVERY_SCORE_JSON.read_text(encoding="utf-8"))
    mod = _load_recovery_runner()
    paper_1d = json.loads(mod.FIG1_JSON.read_text(encoding="utf-8"))["fig1"]["1D"]
    base = dict(mod.DESTEXHE_CELL_DEFAULTS["LTS"])

    rec = mod.score_1d(dict(base, **mod.REC_1D_CHANGES), paper_1d)
    assert rec["verdict"] == "PASS"
    assert rec["claim_pass"] is True
    assert rec["all_quant_pass"] is True
    assert abs(rec["isi_ratio"] - saved["panel_1D"]["recovery"]["isi_ratio"]) < 1e-4
    assert rec["rebound_count"] == saved["panel_1D"]["recovery"]["rebound_count"]

    k3_row = dict(base, **mod.REC_1D_CHANGES)
    k3_row["a_nS"] = 0.0
    k3 = mod.score_1d(k3_row, paper_1d)
    assert k3["verdict"] == "FAIL"
    assert k3["claim_pass"] is False
    assert k3["rebound_count"] == 0


# Unit tests for CAMINOS Fig. 5B top spiking raster runner, scorer, and receipt.

REPO_ROOT = Path(__file__).resolve().parents[1]
RASTER_DIR = REPO_ROOT / "artifacts" / "etudes" / "papers" / "caminos" / "mf45" / "raster_5b"
RUNNER_PATH = RASTER_DIR / "run_5b_raster.py"
RASTER_SCORE_JSON = RASTER_DIR / "scores" / "5b_raster_score.json"


def _load_raster_runner():
    spec = importlib.util.spec_from_file_location("run_5b_raster", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synth_osc(
    freq_hz: float = 33.5,
    duration_s: float = 1.5,
    dt_bin_s: float = 1e-3,
    lag_pv_to_som_ms: float = 4.0,
    decay_rate: float = 0.0,
) -> np.ndarray:
    t = np.arange(int(round(duration_s / dt_bin_s))) * dt_bin_s
    env = np.exp(-decay_rate * t)
    omega = 2.0 * np.pi * freq_hz
    lag_s = lag_pv_to_som_ms * 1e-3
    r_e = 1.0 + 0.6 * env * np.sin(omega * t)
    r_pv = 0.8 + 0.5 * env * np.sin(omega * t - 0.3)
    r_som = 6.0 + 3.0 * env * np.sin(omega * (t - lag_s) - 0.3)
    return np.column_stack([r_e, r_pv, r_som])


def test_compute_population_rates_exact():
    mod = _load_raster_runner()
    # 20 steps at 0.1 ms = 2 bins at 1.0 ms; N_E=2, N_PV=1, N_SOM=1
    spk = np.zeros((20, 4), dtype=bool)
    spk[0, 0] = True  # bin 0: E=1 spike -> 1 / (2 * 0.001) = 500 Hz
    spk[5, 1] = True  # bin 0: E=2 spikes -> 1000 Hz
    spk[12, 2] = True  # bin 1: PV=1 spike -> 1000 Hz
    spk[19, 3] = True  # bin 1: SOM=1 spike -> 1000 Hz
    t_ms, rates = mod.compute_population_rates(spk, n_e=2, n_pv=1, n_som=1, dt_ms=0.1, bin_ms=1.0)
    assert t_ms.shape == (2,)
    assert rates.shape == (2, 3)
    np.testing.assert_allclose(rates[0], [1000.0, 0.0, 0.0])
    np.testing.assert_allclose(rates[1], [0.0, 1000.0, 1000.0])


def test_score_oscillation_synthetic_positive():
    mod = _load_raster_runner()
    rates = _synth_osc(freq_hz=33.5, lag_pv_to_som_ms=4.0)
    res = mod.score_oscillation(rates, dt_bin_s=1e-3)
    assert res["T1"] is True
    assert res["T2"] is True
    assert res["T3"] is True
    assert 29.75 <= res["freq_hz"] <= 40.25
    assert abs(res["lag_ms"] - 4.0) <= 1.0


def test_score_oscillation_synthetic_negatives():
    mod = _load_raster_runner()

    # 1. Flat zero trace (drive=0)
    flat = np.zeros((1500, 3), dtype=np.float64)
    r_flat = mod.score_oscillation(flat, dt_bin_s=1e-3)
    assert r_flat["T1"] is False
    assert r_flat["T2"] is False
    assert r_flat["T3"] is False

    # 2. Broadband noise passes the frozen T1 (limit 5); the real runs lie at 234.8 to 440.1 (RESULT_5b_raster.md)
    rng = np.random.default_rng(42)
    noise = 2.0 + rng.normal(0.0, 0.5, size=(1500, 3))
    r_noise = mod.score_oscillation(noise, dt_bin_s=1e-3)
    assert mod.SPECTRAL_DOMINANCE_MIN <= r_noise["e_peak_power_ratio"] < 20.0
    receipt = json.loads(RASTER_SCORE_JSON.read_text(encoding="utf-8"))
    assert min(run["e_peak_power_ratio"] for run in receipt["runs"]) > 10 * r_noise["e_peak_power_ratio"]

    # Verify decaying trace fails T1
    decay = _synth_osc(freq_hz=33.5, lag_pv_to_som_ms=4.0, decay_rate=3.0)
    r_decay = mod.score_oscillation(decay, dt_bin_s=1e-3)
    assert r_decay["T1"] is False
    assert r_decay["T2"] is False
    assert r_decay["T3"] is False

    # 3. Wrong frequency fails T2
    low_f = _synth_osc(freq_hz=15.0, lag_pv_to_som_ms=4.0)
    r_low = mod.score_oscillation(low_f, dt_bin_s=1e-3)
    assert r_low["T1"] is True
    assert r_low["T2"] is False

    # 4. Reversed lag (SOM leads PV) fails T3
    rev = _synth_osc(freq_hz=33.5, lag_pv_to_som_ms=-4.0)
    r_rev = mod.score_oscillation(rev, dt_bin_s=1e-3)
    assert r_rev["T1"] is True
    assert r_rev["T2"] is True
    assert r_rev["T3"] is False


def test_receipt_schema_sha_and_drive0_control():
    assert RASTER_SCORE_JSON.is_file(), f"missing receipt {RASTER_SCORE_JSON}"
    receipt = json.loads(RASTER_SCORE_JSON.read_text(encoding="utf-8"))

    for key in (
        "code_sha",
        "backend",
        "dtype",
        "owner_signed",
        "params",
        "seeds",
        "criteria",
        "fig5b_reference",
        "summary",
        "runs",
        "drive0_control",
        "delay0_sensitivity",
    ):
        assert key in receipt, f"missing receipt key {key!r}"

    sha = receipt["code_sha"]
    assert isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha)
    # The commit was rebased before it was pushed; a checkout does not hold it, so the result names both.
    result = (RASTER_DIR / "RESULT_5b_raster.md").read_text(encoding="utf-8")
    assert sha in result and "`a69d8c0a`" in result

    assert receipt["backend"] == "cpu"
    assert receipt["dtype"] == "float32"
    assert receipt["owner_signed"] is False
    assert receipt["seeds"] == [1, 2, 3]
    assert len(receipt["runs"]) == 3

    for run in receipt["runs"]:
        for k in ("T1", "T2", "T3", "freq_hz", "lag_ms", "populations", "rates_5ms", "seed"):
            assert k in run
        assert set(run["populations"].keys()) == {"E", "PV", "SOM"}

    drive0 = receipt["drive0_control"]
    assert drive0["nu_ext_hz"] == 0.0
    assert drive0["T1"] is False
    assert receipt["summary"]["drive0_fails_T1"] is True

    delay0 = receipt["delay0_sensitivity"]
    assert delay0["delay_steps"] == 1
    assert delay0["nu_ext_hz"] == 1.0


# --- GSDR 2026 Fig. 2 held-out recovery receipt (consolidated from test_gsdr_fig2_recovery.py) ---


def _gsdr_load_runner():
    import importlib.util

    runner = REPO_ROOT / "artifacts" / "etudes" / "papers" / "gsdr2026" / "fig2" / "recovery" / "run_fig2_recovery.py"
    spec = importlib.util.spec_from_file_location("run_fig2_recovery_under_test", runner)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gsdr_fig2_recovery_receipt_schema_and_controls():
    import re

    score_json = REPO_ROOT / "artifacts" / "etudes" / "papers" / "gsdr2026" / "fig2" / "recovery" / "scores" / "fig2_recovery_score.json"
    saved = json.loads(score_json.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["k_basin"]["reach"] is True
    assert saved["criteria"]["R1_population_pass"] is True
    assert saved["criteria"]["R3_nostoch_breaks_pass"] is True
    assert saved["criteria"]["R6_k_basin_pass"] is True
    assert saved["mcnemar_recovery_vs_nostoch"]["exact_two_sided_p"] < 0.001
    assert saved["panel_verdicts"] == {
        "2A": "recovery pass (considerable)",
        "2B": "recovery pass (considerable)",
        "2C": "recovery open",
    }


def test_gsdr_fig2_recovery_panel_seeds_reproduce():
    score_json = REPO_ROOT / "artifacts" / "etudes" / "papers" / "gsdr2026" / "fig2" / "recovery" / "scores" / "fig2_recovery_score.json"
    saved = json.loads(score_json.read_text(encoding="utf-8"))
    mod = _gsdr_load_runner()
    for pid, seed in mod.PANEL_SEEDS.items():
        fresh = mod.run_one(("recovery", seed, (0.0, 0.0), mod.START))
        want = saved["panels"][pid]["recovery"]["distance"]
        assert abs(fresh["distance"] - want) < 1e-5, (pid, fresh["distance"], want)
        assert fresh["reach"] == saved["panels"][pid]["recovery"]["reach"], pid


def test_caminos_recovery_tvcode_receipt():
    import re

    score_json = (
        REPO_ROOT
        / "artifacts"
        / "etudes"
        / "papers"
        / "caminos"
        / "mf45"
        / "recovery_tvcode"
        / "scores"
        / "recovery_tvcode_score.json"
    )
    saved = json.loads(score_json.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["dtype"] == "float64"
    assert saved["4B_bottom"]["recovery_pass"] is True
    assert saved["4B_bottom"]["controls"]["K_4B_nopulse"]["breaks_as_required"] is True
    assert saved["4B_bottom"]["controls"]["K_4B_ratio1"]["breaks_as_required"] is True
    assert saved["5A_right"]["recovery_pass"] is True
    assert saved["5A_right"]["other_panel_5a_left_unchanged"] == "partial"
    assert saved["5A_right"]["controls"]["K_5A_no_somsom"]["breaks_as_required"] is True
    assert saved["5A_right"]["controls"]["K_5A_swap_pvsom"]["breaks_as_required"] is True
    assert all(saved["5B_bottom"]["criteria"].values())
    assert saved["5B_bottom"]["controls"]["K_5B_nodrive"]["breaks_as_required"] is True
    assert saved["5B_bottom"]["controls"]["K_5B_nosom"]["breaks_as_required"] is True
    assert saved["panel_verdicts"] == {
        "4B bottom": "recovery pass (considerable)",
        "5A right": "recovery pass (considerable)",
        "5B bottom left": "recovery pass (considerable)",
        "5B bottom right": "recovery pass (considerable)",
    }


def test_izhikevich_fig1_fs_recovery_receipt():
    import re

    score_json = (
        REPO_ROOT
        / "artifacts"
        / "etudes"
        / "papers"
        / "izhikevich2003"
        / "fig1"
        / "recovery"
        / "scores"
        / "fig1_fs_recovery_score.json"
    )
    saved = json.loads(score_json.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["primary_fs"]["pass_tail_c4"] is True
    assert saved["float64_check"]["pass_tail_c4"] is True
    assert saved["controls"]["K_FS_zeroI"]["breaks_as_required"] is True
    assert saved["controls"]["K_FS_rs"]["breaks_as_required"] is True
    assert saved["diagnostics"]["K_FS_slow_a"]["pass_tail_c4"] is False
    assert saved["panel_verdict"] == "recovery pass (minimal)"


def test_destexhe_6b_v2_recovery_receipt():
    import re

    score_json = (
        REPO_ROOT
        / "artifacts"
        / "etudes"
        / "papers"
        / "destexhe2009"
        / "recovery"
        / "scores"
        / "recovery_6b_v2_score.json"
    )
    saved = json.loads(score_json.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["heldout_seeds"] == [30, 31, 32, 33, 34]
    assert saved["summary"]["n_alive"] == 3
    assert saved["summary"]["n_pass"] == 2
    assert saved["summary"]["c1_dead_of_2"] == 2
    assert saved["summary"]["k_no_rec_dead_of_2"] == 2
    assert saved["panel_verdict"] == "recovery open"


def test_soplata_fig5_recovery_receipt():
    import re

    score_json = (
        REPO_ROOT
        / "artifacts"
        / "etudes"
        / "papers"
        / "soplata2017"
        / "recovery_fig5"
        / "scores"
        / "recovery_fig5_score.json"
    )
    saved = json.loads(score_json.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["dtype"] == "float64"
    assert saved["heldout_seeds"] == [201, 202, 203]
    assert len(saved["baseline_spm1"]) == 3
    assert all(r["F5_WANE"] and r["F5_REBOUND"] for r in saved["baseline_spm1"])
    assert len(saved["propofol_spm3"]) == 3
    assert all(r["F5_PROP_SUST"] for r in saved["propofol_spm3"])
    assert saved["controls"]["K_no_iH"]["breaks_as_required"] is True
    assert saved["controls"]["K_no_gabaa"]["breaks_as_required"] is True
    assert saved["panel_verdict"] == "recovery pass (minimal)"


def test_destexhe_fig8_receipt():
    score_json = (
        REPO_ROOT
        / "artifacts"
        / "etudes"
        / "papers"
        / "destexhe2009"
        / "fig7b"
        / "scores"
        / "fig8_score.json"
    )
    saved = json.loads(score_json.read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", saved["code_sha"])
    assert saved["backend"] == "cpu"
    assert saved["dtype"] == "float32"
    assert saved["scored"] is True
    assert saved["heldout_seeds"] == [401, 402, 403, 404, 405]
    assert len(saved["lts_runs"]) == 5
    assert len(saved["control_K_no_lts"]) == 5
    assert saved["criteria"] == {
        "H1_alive": True,
        "H2_peak_lag": False,
        "H3_peak_above_null": True,
        "H4_k_no_lts": True,
    }
    assert saved["summary"]["n_alive_lts"] == 4
    assert saved["summary"]["n_pass_lts"] == 4
    assert saved["summary"]["n_alive_no_lts"] == 1
    assert saved["summary"]["n_pass_no_lts"] == 1
    assert saved["verdict"] == "partial"
