"""Analytical, memory-trace, STDP, and paradigm tests for Wacongne et al. (2012)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from artifacts.etudes.papers.wacongne2012.wacongne2012_api import (
    WacongneConfig,
    build_network,
    make_tone_schedule,
    simulate_protocol,
    simulate_single_neuron,
    single_receptor_step,
)


def test_w2_receptor_analytical_and_rk4_controls():
    cfg = WacongneConfig(dt_ms=0.1)
    # 1. Single-spike AMPA (tau=2ms) and GABA (tau=10ms) exponential decay
    s_a = jnp.array([1.0], dtype=jnp.float32)
    s_g = jnp.array([1.0], dtype=jnp.float32)
    x_n = jnp.array([1.0], dtype=jnp.float32)
    s_n = jnp.array([0.0], dtype=jnp.float32)
    zero = jnp.array([0.0], dtype=jnp.float32)

    n_steps = 200  # 20.0 ms
    for _ in range(n_steps):
        s_a, s_g, x_n, s_n = single_receptor_step(s_a, s_g, x_n, s_n, zero, zero, cfg)

    t = n_steps * cfg.dt_ms
    np.testing.assert_allclose(float(s_a[0]), math.exp(-t / cfg.tau_AMPA_ms), rtol=1e-4)
    np.testing.assert_allclose(float(s_g[0]), math.exp(-t / cfg.tau_GABA_ms), rtol=1e-4)
    assert 0.0 <= float(s_n[0]) <= 1.0

    # 2. 2-state saturating NMDA vs high-res RK4 (dt=0.01ms)
    dt_ref = 0.01
    x_ref, s_ref = 1.0, 0.0
    for _ in range(int(round(t / dt_ref))):
        x_mid = x_ref * math.exp(-0.5 * dt_ref / cfg.tau_NMDA_rise_ms)
        x_end = x_ref * math.exp(-dt_ref / cfg.tau_NMDA_rise_ms)
        k1 = -s_ref / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_ref * (1.0 - s_ref)
        k2 = -(s_ref + 0.5 * dt_ref * k1) / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_mid * (
            1.0 - (s_ref + 0.5 * dt_ref * k1)
        )
        k3 = -(s_ref + 0.5 * dt_ref * k2) / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_mid * (
            1.0 - (s_ref + 0.5 * dt_ref * k2)
        )
        k4 = -(s_ref + dt_ref * k3) / cfg.tau_NMDA_decay_ms + cfg.alpha_NMDA * x_end * (
            1.0 - (s_ref + dt_ref * k3)
        )
        s_ref = min(1.0, max(0.0, s_ref + (dt_ref / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)))
        x_ref = x_end
    np.testing.assert_allclose(float(s_n[0]), s_ref, rtol=1e-2, atol=1e-4)


def test_w2_izhikevich_rs_vs_fs_and_rheobase():
    n_steps = 400  # 200 ms at dt=0.5
    i_ext = jnp.full((n_steps,), 10.0, dtype=jnp.float32)
    _, spk_rs = simulate_single_neuron(n_steps, i_ext, a=0.02, b=0.2, c=-65.0, d=8.0, dt_ms=0.5)
    _, spk_fs = simulate_single_neuron(n_steps, i_ext, a=0.10, b=0.2, c=-65.0, d=2.0, dt_ms=0.5)
    assert int(jnp.sum(spk_fs)) > int(jnp.sum(spk_rs)) > 3

    # Silent at zero drive
    _, spk_zero = simulate_single_neuron(n_steps, jnp.zeros((n_steps,), dtype=jnp.float32), dt_ms=0.5)
    assert int(jnp.sum(spk_zero)) == 0


def test_w3_delay_line_wave_propagation_and_stdp_latency():
    cfg = WacongneConfig(dt_ms=0.5)
    net = build_network(cfg, seed=0)

    # 1. Single A tone at 50 ms -> wave propagates along M_A_E over ~350-450 ms
    n_steps = 1100  # 550 ms
    sched_single = make_tone_schedule(n_steps, cfg.dt_ms, [(50.0, "A")], cfg.tone_amp, cfg.tone_dur_ms)
    res_wave = simulate_protocol(
        cfg, net, sched_single, plasticity_on=False, seed=0, record_delay_line=True
    )
    spk_ma = res_wave["spk_M_A_E"]  # (1100, 400)
    # Check silent baseline before 50 ms
    assert float(np.mean(spk_ma[:80, :])) < 0.01

    # Find median spike time of early (20..40) vs middle (180..200) vs late (340..360) stages
    def stage_latency_ms(lo: int, hi: int) -> tuple[float, float]:
        t_idx, _ = np.where(spk_ma[:, lo:hi] > 0.0)
        if t_idx.size == 0:
            return float("nan"), float("nan")
        times = t_idx * cfg.dt_ms
        return float(np.median(times)), float(np.std(times))

    t_early, _ = stage_latency_ms(20, 40)
    t_mid, _ = stage_latency_ms(180, 200)
    t_late, _ = stage_latency_ms(340, 360)
    assert np.isfinite(t_early) and np.isfinite(t_mid) and np.isfinite(t_late)
    assert t_early < t_mid < t_late
    assert 200.0 <= (t_late - 50.0) <= 450.0
    # Trial-to-trial Weber-law timing jitter across 6 seeds at single-group resolution
    early_trials, late_trials = [], []
    for s_tr in range(6):
        r_tr = simulate_protocol(cfg, net, sched_single, plasticity_on=False, seed=s_tr, record_delay_line=True)
        sm = r_tr["spk_M_A_E"]
        ti_e, _ = np.where(sm[:, 20:24] > 0.0)
        ti_l, _ = np.where(sm[:, 340:344] > 0.0)
        early_trials.append(float(np.median(ti_e)) * cfg.dt_ms)
        late_trials.append(float(np.median(ti_l)) * cfg.dt_ms)
    assert float(np.std(late_trials)) >= float(np.std(early_trials))

    # 2. Repeated A -> B (150 ms ISI) learns M_A -> P_B peak > M_A -> P_A
    events = []
    for k in range(25):
        t0 = 50.0 + k * 450.0
        events.append((t0, "A"))
        events.append((t0 + 150.0, "B"))
    n_learn = int((50.0 + 25 * 450.0 + 200.0) / cfg.dt_ms)
    sched_learn = make_tone_schedule(n_learn, cfg.dt_ms, events, cfg.tone_amp, cfg.tone_dur_ms)
    res_learn = simulate_protocol(cfg, net, sched_learn, plasticity_on=True, seed=1)
    W_MP = res_learn["W_MP_final"]  # (800, 80): rows 0..399 M_A, cols 0..39 P_A, 40..79 P_B
    w_ma_pa = float(np.mean(W_MP[:400, :40]))
    w_ma_pb = float(np.mean(W_MP[:400, 40:]))
    assert w_ma_pb > w_ma_pa


def test_w4_fast_omission_and_nmda_dissociation():
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import run_fig7_omission_study

    cfg = WacongneConfig(dt_ms=0.5)
    res = run_fig7_omission_study(cfg, n_seeds=1, n_train_pairs=35, n_test_pairs=25)
    m = res["metrics"]
    assert m["omit_PB_ampa"][0] > m["aonly_PB_ampa"][0]
    assert m["omit_DB_rate"][0] < m["std_DB_rate"][0]
    assert res["expr_nmda_PB_ampa_retained_frac"] > 0.50
    assert res["learn_nmda_PB_ampa_reduction_frac"] > 0.60


def test_w5_fast_oddball_and_deterministic_repeatability():
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import run_fig2_fig4_oddball_study

    cfg = WacongneConfig(dt_ms=0.5)
    net = build_network(cfg, seed=0)
    sched = make_tone_schedule(400, cfg.dt_ms, [(50.0, "A"), (150.0, "B")], cfg.tone_amp, cfg.tone_dur_ms)
    r1 = simulate_protocol(cfg, net, sched, plasticity_on=True, seed=7)
    r2 = simulate_protocol(cfg, net, sched, plasticity_on=True, seed=7)
    np.testing.assert_allclose(r1["rate_D_B"], r2["rate_D_B"], atol=1e-6)
    np.testing.assert_allclose(r1["W_MP_final"], r2["W_MP_final"], atol=1e-6)

    res_odd = run_fig2_fig4_oddball_study(cfg, n_seeds=1, n_tones=80)
    p10 = res_odd["by_prob"]["10pct"]
    assert p10["stats_D_rate"]["mean_a"] > p10["stats_D_rate"]["mean_b"]
    assert p10["smmn_layer_nmda_mean"] > 0.0


def test_equation_audit_mg_modes_and_m08_sign():
    # Exact analytical B(-65) and B(-20) for all 3 [Mg2+] conventions
    b_lit_65 = 1.0 / (1.0 + 1e-3 * math.exp(-0.062 * (-65.0) / 3.57))
    b_mM_65 = 1.0 / (1.0 + 1.0 * math.exp(-0.062 * (-65.0) / 3.57))
    b_bw_65 = 1.0 / (1.0 + (1.0 / 3.57) * math.exp(-0.062 * (-65.0)))
    b_bw_20 = 1.0 / (1.0 + (1.0 / 3.57) * math.exp(-0.062 * (-20.0)))
    np.testing.assert_allclose([b_lit_65, b_mM_65, b_bw_65, b_bw_20], [0.99692, 0.24437, 0.05967, 0.50814], atol=1e-4)

    # m08 literal_sym induces early W_AA self-echo whereas anticausal_ltd suppresses it
    cfg_sym = WacongneConfig(dt_ms=0.5, m08_mode="literal_sym")
    cfg_anti = WacongneConfig(dt_ms=0.5, m08_mode="anticausal_ltd")
    net = build_network(cfg_anti, seed=0)
    events = [(50.0 + k * 200.0, "A") for k in range(30)]
    sched = make_tone_schedule(int((50.0 + 30 * 200.0 + 200.0) / 0.5), 0.5, events, cfg_anti.tone_amp, cfg_anti.tone_dur_ms)
    w_sym = simulate_protocol(cfg_sym, net, sched, plasticity_on=True, seed=0)["W_MP_final"]
    w_anti = simulate_protocol(cfg_anti, net, sched, plasticity_on=True, seed=0)["W_MP_final"]
    echo_sym = float(np.max(np.mean(w_sym[:56, :40], axis=1)))
    echo_anti = float(np.max(np.mean(w_anti[:56, :40], axis=1)))
    assert echo_sym > 0.10 and echo_anti < 0.05


def test_vmap_batch_determinism_and_fig8_duration_contrast():
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import (
        run_fig8_duration_and_irregularity_study,
        simulate_protocol_batch,
    )

    cfg = WacongneConfig(dt_ms=0.5)
    nets = [build_network(cfg, seed=s) for s in range(2)]
    sched = make_tone_schedule(400, cfg.dt_ms, [(50.0, "A"), (150.0, "B")], cfg.tone_amp, cfg.tone_dur_ms)
    b1 = simulate_protocol_batch(cfg, nets, sched, plasticity_on=True, seeds=[1, 2])
    b2 = simulate_protocol_batch(cfg, nets, sched, plasticity_on=True, seeds=[1, 2])
    for i in range(2):
        np.testing.assert_allclose(b1[i]["rate_P_B"], b2[i]["rate_P_B"], atol=1e-6)
        np.testing.assert_allclose(b1[i]["W_MP_final"], b2[i]["W_MP_final"], atol=1e-6)

    f8 = run_fig8_duration_and_irregularity_study(cfg, n_seeds=1, n_trials=40)
    assert f8["stats_ident150_late_omit_PB_ampa"]["mean_a"] > f8["stats_ident150_late_omit_PB_ampa"]["mean_b"]


def test_extended_delay_line_135_groups():
    cfg = WacongneConfig(dt_ms=0.5, n_mem_groups=135)
    net = build_network(cfg, seed=0)
    assert net["W_AMPA"].shape == (1670, 1670)
    assert net["M_P_mask"].shape == (1080, 80)
    sched = make_tone_schedule(200, cfg.dt_ms, [(50.0, "A")], cfg.tone_amp, cfg.tone_dur_ms)
    res = simulate_protocol(cfg, net, sched, plasticity_on=True, seed=0)
    assert res["W_MP_final"].shape == (1080, 80)
    assert np.all(np.isfinite(res["W_MP_final"]))
    assert np.all(np.isfinite(res["I_NMDA_P_A"]))


def test_fig9_zero_w_no_plasticity_arm():
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import run_fig9_prediction_vs_habituation_study

    cfg = WacongneConfig(dt_ms=0.5)
    out = run_fig9_prediction_vs_habituation_study(
        cfg, n_seeds=1, n_pairs=30, plasticity_on=False, zero_w_mp=True
    )
    assert out["W_MA_PB_win_mean"] == 0.0
    assert out["W_MA_PA_win_mean"] == 0.0
    assert "stats_AA_vs_AB_D_gaba" in out
    assert np.isfinite(out["stats_AA_vs_AB_D_rate"]["mean_diff"])


def test_fig5_alternating_indices_are_tone_A():
    n_tones = 240
    seq = ["A" if i % 2 == 0 else "B" for i in range(n_tones)]
    rep_idx = list(range(41, n_tones - 4, 24))
    for idx in rep_idx:
        seq[idx] = "A"
    alt_idx = [
        i for i in range(42, n_tones - 2, 2)
        if i not in rep_idx and (i - 1) not in rep_idx and (i + 1) not in rep_idx
    ]
    assert all(seq[i] == "A" for i in rep_idx)
    assert all(seq[i] == "A" for i in alt_idx)


def test_select_standards_time_matched_spans_the_run():
    """Time-matched standards sit beside the deviants; the old slice takes the earliest ones."""
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import select_standards

    std_idx = list(range(20, 1000, 2))
    dev_idx = [150, 400, 650, 900]
    early = select_standards(std_idx, dev_idx, 8, "early")
    matched = select_standards(std_idx, dev_idx, 8, "time_matched")
    assert early == std_idx[:8], "old selection stays the first n standards"
    assert len(matched) == 8 and len(set(matched)) == 8 and matched == sorted(matched)
    assert set(matched) <= set(std_idx)
    assert abs(np.mean(matched) - np.mean(dev_idx)) < 20.0, "centre of mass follows the deviants"
    assert abs(np.mean(early) - np.mean(dev_idx)) > 300.0, "early standards do not"
    for d in dev_idx:
        assert min(abs(m - d) for m in matched) <= 2, "every deviant has a standard next to it"


def test_select_standards_refuses_unknown_mode_and_short_pool():
    import pytest

    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import select_standards

    with pytest.raises(ValueError, match="standard_selection"):
        select_standards([1, 2, 3], [2], 1, "latest")
    assert select_standards([1, 2, 3], [2], 9, "time_matched") == [1, 2, 3], "short pool returns all"


def test_oddball_study_records_standard_selection():
    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import run_fig2_fig4_oddball_study

    import inspect

    from artifacts.etudes.papers.wacongne2012.wacongne2012_api import run_fig5_alternating_study

    for fn in (run_fig2_fig4_oddball_study, run_fig5_alternating_study):
        default = inspect.signature(fn).parameters["standard_selection"].default
        assert default == "early", f"{fn.__name__} default keeps the old selection"
    cfg = WacongneConfig(dt_ms=0.5)
    new = run_fig2_fig4_oddball_study(cfg, n_seeds=1, n_tones=80, standard_selection="time_matched")
    assert new["standard_selection"] == "time_matched"
    assert np.isfinite(new["by_prob"]["10pct"]["stats_D_rate"]["mean_a"])


class _Stop(Exception):
    pass


def _record_selection(monkeypatch, api):
    seen: list[str] = []

    def _rec(std_idx, dev_idx, n, mode="early"):
        seen.append(mode)
        raise _Stop

    monkeypatch.setattr(api, "select_standards", _rec)
    return seen


def test_diagnostic_oddballs_route_through_select_standards(monkeypatch):
    """diag1 and diag2 pass standard_selection to select_standards (stubbed simulator)."""
    import inspect

    import pytest

    from artifacts.etudes.papers.wacongne2012 import wacongne2012_api as api

    monkeypatch.setattr(api, "run_fig7_omission_study", lambda *a, **k: {})
    monkeypatch.setattr(
        api,
        "run_fig3_oddball_snapshot",
        lambda *a, **k: {"t_rel_ms": np.arange(-50.0, 300.0), "B": {"P": {"mean_v": np.zeros(350)}}},
    )
    monkeypatch.setattr(api, "build_network", lambda *a, **k: None)
    monkeypatch.setattr(api, "make_tone_schedule", lambda *a, **k: None)
    monkeypatch.setattr(api, "simulate_protocol_batch", lambda *a, **k: [])
    cfg = WacongneConfig(dt_ms=0.5)
    for fn in (api.run_diag1_scaling_identifiability, api.run_diag2_physiological_mg_qualification):
        assert inspect.signature(fn).parameters["standard_selection"].default == "early"
        for mode in ("early", "time_matched"):
            seen = _record_selection(monkeypatch, api)
            with pytest.raises(_Stop):
                fn(cfg, n_seeds=1, standard_selection=mode)
            assert seen == [mode], f"{fn.__name__} ignored standard_selection={mode}"


def test_full_1to1_and_canonical_pass_standard_selection(monkeypatch):
    import inspect

    import pytest

    from artifacts.etudes.papers.wacongne2012 import wacongne2012_api as api

    cfg = WacongneConfig(dt_ms=0.5)
    n_mem_e = api._layout(cfg)[0]
    fake = {"W_MP_final": np.zeros((2 * n_mem_e, 2 * api.N_SUB)), "I_NMDA_P_B": np.zeros(2000)}
    monkeypatch.setattr(api, "build_network", lambda *a, **k: None)
    monkeypatch.setattr(api, "make_tone_schedule", lambda *a, **k: None)
    monkeypatch.setattr(api, "simulate_protocol_batch", lambda *a, **k: [fake] * 5)
    monkeypatch.setattr(api, "run_c2_weber_delay_line_control", lambda *a, **k: {"stage_latency_stats": {}, "rest_spk_mean": 0.0})
    assert inspect.signature(api.run_full_1to1_investigation).parameters["standard_selection"].default == "early"
    for mode in ("early", "time_matched"):
        seen = _record_selection(monkeypatch, api)
        with pytest.raises(_Stop):
            api.run_full_1to1_investigation(cfg, standard_selection=mode)
        assert seen == [mode]

    calls: list[str] = []

    def _fig2(*a, **k):
        calls.append(k.get("standard_selection", "early"))
        raise _Stop

    monkeypatch.setattr(api, "run_fig2_fig4_oddball_study", _fig2)
    assert inspect.signature(api.run_canonical_single_config_audit).parameters["standard_selection"].default == "early"
    with pytest.raises(_Stop):
        api.run_canonical_single_config_audit(cfg, standard_selection="time_matched")
    assert calls == ["time_matched"]


def test_suite_runner_defaults_to_time_matched_and_post_hoc_names():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent / "run" / "run_wacongne2012_suite.py"
    spec = importlib.util.spec_from_file_location("_w12_suite_runner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args([])
    assert args.standard_selection == "time_matched"
    assert mod.post_hoc_name("wacongne2012_receipts.json", "time_matched") == "wacongne2012_receipts_post_hoc_time_matched.json"
    assert mod.post_hoc_name("wacongne2012_receipts.json", "early") == "wacongne2012_receipts_post_hoc_early.json"


def _suite_runner():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent / "run" / "run_wacongne2012_suite.py"
    spec = importlib.util.spec_from_file_location("_w12_suite_runner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sites_that_drop_the_option(source, takers):
    """(caller, callee) of each call to a function in ``takers`` that does not pass on its own standard_selection."""
    import ast

    bad, seen = [], 0
    for fn in (n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)):
        has = "standard_selection" in [a.arg for a in fn.args.args + fn.args.kwonlyargs]
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
            if call.func.id == "select_standards":
                values = call.args[3:4]
            elif call.func.id in takers:
                values = [k.value for k in call.keywords if k.arg == "standard_selection"]
            else:
                continue
            seen += 1
            if not (has and values and isinstance(values[0], ast.Name) and values[0].id == "standard_selection"):
                bad.append((fn.name, call.func.id))
    return bad, seen


def test_every_call_site_passes_standard_selection_on():
    import inspect
    from pathlib import Path

    from artifacts.etudes.papers.wacongne2012 import wacongne2012_api as api

    takers = {n for n, f in vars(api).items() if inspect.isfunction(f)
              and "standard_selection" in inspect.signature(f).parameters}
    assert "run_diag3_delay_line_secondary_peak" in takers
    assert all(inspect.signature(getattr(api, n)).parameters["standard_selection"].default == "early" for n in takers)
    for path in (Path(api.__file__), Path(_suite_runner().__file__)):
        source = path.read_text(encoding="utf-8")
        bad, seen = _sites_that_drop_the_option(source, takers)
        assert seen >= 8 and bad == [], (path.name, seen, bad)
    # The check can fail: a call without the option, and a caller that has no such parameter.
    assert _sites_that_drop_the_option("def f(standard_selection):\n    g(1)\n", {"g"})[0] == [("f", "g")]
    assert _sites_that_drop_the_option("def f():\n    g(standard_selection=standard_selection)\n", {"g"})[0]


def test_each_runner_mode_passes_the_option_and_writes_only_post_hoc_files(monkeypatch, tmp_path):
    import inspect
    import json

    mod = _suite_runner()
    stats = {"n_seeds": 1, "isi_ms": 150.0, "stats_D_A_rate": {}, "stats_P_A_nmda": {}}
    got = []

    def stub(name, takes):
        def f(*a, **k):
            if takes:
                got.append((name, k.get("standard_selection")))
            return dict(stats)
        return f

    for name, f in list(vars(mod).items()):
        if name.startswith("_plot_"):
            monkeypatch.setattr(mod, name, lambda *a, **k: None)
        elif inspect.isfunction(f) and name.startswith("run_") and f.__module__ != mod.__name__:
            monkeypatch.setattr(mod, name, stub(name, "standard_selection" in inspect.signature(f).parameters))
    monkeypatch.setattr(mod, "__file__", str(tmp_path / "run" / "run_wacongne2012_suite.py"))
    modes = {"main": "wacongne2012_receipts", "run_diagnostics_only": "wacongne2012_mechanistic_diagnostics",
             "run_full_1to1_only": "wacongne2012_full1to1_receipts",
             "run_lineages_only": "wacongne2012_lineage_investigation",
             "run_canonical_only": "wacongne2012_canonical_single_config"}
    for mode, stem in modes.items():
        for selection in ("time_matched", "early"):
            got.clear()
            before = set(tmp_path.rglob("*.json"))
            getattr(mod, mode)(selection)
            assert got and all(s == selection for _, s in got), (mode, got)
            new = set(tmp_path.rglob("*.json")) - before
            assert [q.name for q in new] == [f"{stem}_post_hoc_{selection}.json"], (mode, new)
            record = json.loads(new.pop().read_text())
            assert record["standard_selection"] == selection and record["status"] == "post hoc, unsigned"
