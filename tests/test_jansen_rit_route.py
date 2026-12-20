"""Configuration route for the ``jansen_rit`` emitter family (``_construct_jansen_rit``).

Acceptance (the approved design is in the git history of this file; the route is described in
``jaxfne/_construct_jansen_rit.py`` and ``artifacts/etudes/papers/jansenrit1995/p6/RESULT_P6.md``):
T1 route ``V_m`` equals ``simulate_jansen_rit(...)["eeg"]`` bit for bit for the Fig. 3 ``C`` values;
T3 named refusals; a planted-defect control for each constant the route expands.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.emitters_jansen_rit import simulate_jansen_rit

STANDARD = {"A": 3.25, "B": 22.0, "a": 100.0, "b": 50.0, "e0": 2.5, "v0": 6.0, "r": 0.56}
FIG3_C = (68.0, 128.0, 135.0, 270.0, 675.0, 1350.0)
DT_MS = 0.1
DURATION_MS = 500.0
N_STEPS = 5000


def _fn_drive(seed, n_steps, dt_s, hold_s, low=120.0, high=320.0, column=0):
    """The reference drive of ``run_jr_fig3.drive`` (column 0), spelled out independently."""
    per = max(1, int(round(hold_s / dt_s)))
    n_draw = -(-n_steps // per)
    rng = np.random.default_rng(seed) if column == 0 else np.random.default_rng([seed, column])
    return np.repeat(rng.uniform(low, high, n_draw), per)[:n_steps]


def _fn_eeg(c, seed, *, ratios=(1.0, 0.8, 0.25, 0.25), column=0):
    dt_s = DT_MS / 1000.0
    cs = tuple(c * x for x in ratios)
    out = simulate_jansen_rit(
        STANDARD["A"], STANDARD["B"], STANDARD["a"], STANDARD["b"], *cs,
        STANDARD["e0"], STANDARD["v0"], STANDARD["r"], dt_s, N_STEPS,
        _fn_drive(seed, N_STEPS, dt_s, 0.002, column=column),
    )
    return out["eeg"]


def _cfg(n=1, params=None, drive=None, **emitter_extra):
    emitter = {"family": "jansen_rit"}
    if params is not None:
        emitter["jansen_rit_params"] = params
    if drive is not None:
        emitter["jansen_rit_drive"] = drive
    emitter.update(emitter_extra)
    return (
        jtfne.configuration()
        .network(name="JR", kind="population", n=n)
        .emitter(**emitter)
    )


def _sim(**kw):
    kw.setdefault("duration_ms", DURATION_MS)
    kw.setdefault("dt_ms", DT_MS)
    # Model.simulate reads the storage dtype from Simulation.runtime; x64 tests store float64.
    if "runtime" not in kw and jax.config.jax_enable_x64:
        kw["runtime"] = jtfne.RuntimeConfig(dtype="float64")
    return jtfne.Simulation(**kw)


@pytest.mark.x64
@pytest.mark.parametrize("c", FIG3_C)
def test_t1_route_equals_function_level_eeg_bit_for_bit(c):
    model = jtfne.construct(_cfg(params={"C": c}))
    sig = model.simulate(_sim(seed=100))
    got = np.asarray(sig.V_m)
    assert got.shape == (N_STEPS, 1) and got.dtype == np.float64
    assert np.array_equal(got[:, 0], _fn_eeg(c, 100))


@pytest.mark.x64
def test_ratio_defects_are_visible_to_the_comparison():
    # Negative control: a route that dropped the 0.8 ratio (C2 = C) must fail T1.
    model = jtfne.construct(_cfg(params={"C": 135.0}))
    got = np.asarray(model.simulate(_sim(seed=100)).V_m)[:, 0]
    assert not np.array_equal(got, _fn_eeg(135.0, 100, ratios=(1.0, 1.0, 0.25, 0.25)))
    assert not np.array_equal(got, _fn_eeg(135.0, 100, ratios=(1.0, 0.8, 0.8, 0.8)))


@pytest.mark.x64
def test_explicit_c_overrides_win_over_the_expansion():
    model = jtfne.construct(_cfg(params={"C": 100.0, "C2": 33.0}))
    got = np.asarray(model.simulate(_sim(seed=3)).V_m)[:, 0]
    dt_s = DT_MS / 1000.0
    want = simulate_jansen_rit(
        STANDARD["A"], STANDARD["B"], STANDARD["a"], STANDARD["b"],
        100.0, 33.0, 25.0, 25.0, STANDARD["e0"], STANDARD["v0"], STANDARD["r"],
        dt_s, N_STEPS, _fn_drive(3, N_STEPS, dt_s, 0.002),
    )["eeg"]
    assert np.array_equal(got, want)


@pytest.mark.x64
def test_defaults_are_the_paper_standard_set_and_drive():
    got = np.asarray(jtfne.construct(_cfg()).simulate(_sim(seed=5)).V_m)[:, 0]
    assert np.array_equal(got, _fn_eeg(135.0, 5))


@pytest.mark.x64
def test_columns_are_independent_and_column_zero_matches_the_function():
    model = jtfne.construct(_cfg(n=3, params={"C": 135.0}))
    got = np.asarray(model.simulate(_sim(seed=7)).V_m)
    assert got.shape == (N_STEPS, 3)
    assert np.array_equal(got[:, 0], _fn_eeg(135.0, 7, column=0))
    assert np.array_equal(got[:, 1], _fn_eeg(135.0, 7, column=1))
    assert np.array_equal(got[:, 2], _fn_eeg(135.0, 7, column=2))
    assert not np.array_equal(got[:, 0], got[:, 1])


@pytest.mark.x64
def test_drive_declaration_is_consumed():
    drive = {"kind": "uniform", "low": 200.0, "high": 240.0, "hold_ms": 5.0}
    got = np.asarray(jtfne.construct(_cfg(drive=drive)).simulate(_sim(seed=9)).V_m)[:, 0]
    dt_s = DT_MS / 1000.0
    want = simulate_jansen_rit(
        STANDARD["A"], STANDARD["B"], STANDARD["a"], STANDARD["b"],
        135.0, 108.0, 33.75, 33.75, STANDARD["e0"], STANDARD["v0"], STANDARD["r"],
        dt_s, N_STEPS, _fn_drive(9, N_STEPS, dt_s, 0.005, low=200.0, high=240.0),
    )["eeg"]
    assert np.array_equal(got, want)


def test_seed_is_consumed_and_runs_repeat():
    model = jtfne.construct(_cfg())
    a = np.asarray(model.simulate(_sim(duration_ms=100.0, seed=1)).V_m)
    b = np.asarray(model.simulate(_sim(duration_ms=100.0, seed=1)).V_m)
    c = np.asarray(model.simulate(_sim(duration_ms=100.0, seed=2)).V_m)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_signals_contract_and_metadata():
    sig = jtfne.construct(_cfg(n=2, params={"C": 68.0})).simulate(
        _sim(duration_ms=50.0, seed=0)
    )
    n_steps = 500
    assert np.asarray(sig.V_m).shape == (n_steps, 2)
    assert np.asarray(sig.spikes).shape == (n_steps, 2) and not np.asarray(sig.spikes).any()
    assert sig.sources is None and sig.field is None
    assert np.asarray(sig.time_ms).shape == (n_steps,)
    meta = sig.metadata
    assert meta["emitter_family"] == "jansen_rit"
    assert meta["not_recorded"] == ["sources", "field", "y"]
    assert meta["physical_amplitude_calibrated"] is False
    assert meta["n_columns"] == 2
    assert meta["V_m_unit"] == "mV"
    assert "y1 - y2" in meta["V_m_readout"] and "proxy" in meta["V_m_readout"]
    assert meta["jansen_rit_params"]["C1"] == 68.0 and meta["jansen_rit_params"]["C2"] == pytest.approx(54.4)
    assert meta["jansen_rit_drive"]["hold_ms"] == 2.0
    assert meta["dt_ms"] == DT_MS and meta["n_steps"] == n_steps


def test_no_spike_metric_is_reported_as_zero():
    # An all-False placeholder is not a measurement: spike metrics are absent, not 0.
    model = jtfne.construct(_cfg())
    sig = model.simulate(_sim(duration_ms=20.0))
    for metric in ("spike_rate_hz", "spike_count"):
        (res,) = model.compute_readout(sig, [jtfne.ReadoutSpec(name="x", metric=metric)])
        assert res.status == "no_spikes" and res.value is None
    (mv,) = model.compute_readout(sig, [jtfne.ReadoutSpec(name="m", metric="mean_V_m")])
    assert mv.status == "computed" and mv.value is not None
    assert sig.summary()["spike_count_total"] is None and sig.summary()["spike_rate_hz_mean"] is None
    receipt = model.run_receipt(sig)
    assert receipt.truth["source_calibration_status"] == "not_applicable_neural_mass_no_sources"
    assert "izhikevich" not in str(receipt.backend["source_calibration_status"])


def test_network_kind_is_recorded_not_ignored():
    cfg = jtfne.configuration().network(name="J", kind="column_label", n=1).emitter(family="jansen_rit")
    sig = jtfne.construct(cfg).simulate(_sim(duration_ms=10.0))
    assert sig.metadata["network_kind"] == "column_label"
    assert sig.metadata["V_m_storage_dtype"] == "float32"


def test_hold_longer_than_the_run_is_one_draw_not_a_memory_error():
    drive = {"kind": "uniform", "low": 120.0, "high": 320.0, "hold_ms": 1e12}
    sig = jtfne.construct(_cfg(drive=drive)).simulate(_sim(duration_ms=10.0, seed=4))
    v = np.asarray(sig.V_m)
    assert v.shape == (100, 1) and np.isfinite(v).all()


def test_partial_c_set_without_c_is_refused():
    with pytest.raises(ValueError, match="C2"):
        jtfne.construct(_cfg(params={"C1": 100.0}))
    # all four explicit is a complete set and needs no C
    assert jtfne.construct(_cfg(params={"C1": 100.0, "C2": 80.0, "C3": 25.0, "C4": 25.0})) is not None


def test_cell_types_column_is_accepted_other_types_refused():
    cfg = jtfne.configuration().network(name="JR", n=2, cell_types={"column": 1.0}).emitter(family="jansen_rit")
    assert jtfne.construct(cfg) is not None
    bad = jtfne.configuration().network(name="JR", n=2, cell_types={"E": 0.8, "PV": 0.2}).emitter(family="jansen_rit")
    with pytest.raises(ValueError, match="cell_types"):
        jtfne.construct(bad)


@pytest.mark.parametrize(
    "params, match",
    [
        ({"Z": 1.0}, "Z"),
        ({"A": -1.0}, "A"),
        ({"C": True}, "C"),
        ({"a": float("nan")}, "a"),
        ({"C": "135"}, "C"),
    ],
)
def test_bad_params_are_refused_by_name(params, match):
    with pytest.raises(ValueError, match=match):
        jtfne.construct(_cfg(params=params))


@pytest.mark.parametrize(
    "drive, match",
    [
        ({"kind": "poisson"}, "kind"),
        ({"kind": "uniform", "low": 5.0, "high": 5.0, "hold_ms": 2.0}, "low"),
        ({"kind": "uniform", "low": 1.0, "high": 2.0, "hold_ms": 0.0}, "hold_ms"),
        ({"kind": "uniform", "low": 1.0, "high": 2.0, "hold_ms": 2.0, "extra": 1}, "extra"),
        ({"kind": "uniform", "low": "a", "high": 2.0, "hold_ms": 2.0}, "low"),
    ],
)
def test_bad_drive_is_refused_by_name(drive, match):
    with pytest.raises(ValueError, match=match):
        jtfne.construct(_cfg(drive=drive))


def test_jansen_rit_keys_are_refused_on_other_families():
    with pytest.raises(ValueError, match="jansen_rit_params"):
        jtfne.configuration().emitter(family="izhikevich", jansen_rit_params={"C": 1.0})
    with pytest.raises(ValueError, match="jansen_rit_drive"):
        jtfne.configuration().emitter(family="adex", jansen_rit_drive={"kind": "uniform"})


def test_construct_refuses_unconsumed_configuration():
    base = jtfne.configuration().network(name="JR", kind="population", n=1).emitter(family="jansen_rit")
    for name, cfg, match in (
        ("connections", base.mechanisms(name="m", kind="receptor", params={"tau_ms": 1.0, "reversal_mV": 0.0})
         .connections(name="c", source={"cell_type": "column"}, target={"cell_type": "column"},
                      probability=1.0, weight=1.0, mechanism="m"), "circuit"),
        ("field", base.field(domain="laminar_column"), "fields"),
        ("probe", base.probe(name="p"), "probes"),
        ("p_connect", jtfne.configuration().network(name="JR", n=1, p_connect=0.5).emitter(family="jansen_rit"),
         "p_connect"),
    ):
        with pytest.raises(ValueError, match=match):
            jtfne.construct(cfg)


def test_construct_refuses_geometry():
    with pytest.raises(ValueError, match="geometry"):
        jtfne.construct(_cfg(), geometry=object())


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"poisson_drive": {"rate_hz": 2.0, "amplitude": 0.5}}, "poisson_drive"),
        ({"background_noise": {"rate_hz": 2.0, "amplitude": 0.5, "seed": 1}}, "background_noise"),
        ({"gaussian_drive": {"std_by_cell_type": {"column": 1.0}}}, "gaussian_drive"),
        ({"silence": {"fractions": {"column": 0.5}, "onset_ms": 1.0, "seed": 1}}, "silence"),
        ({"replace": {"fractions": {"column": 0.5}, "rate_hz": {"column": 1.0}, "seed": 1}}, "replace"),
        ({"ablation": "disconnect"}, "ablation"),
        ({"axial_source_mode": "i_ax_solved"}, "axial_source_mode"),
        ({"record_sources": False}, "record_sources"),
        ({"record_fields": False}, "record_fields"),
    ],
)
def test_simulation_fields_without_a_consumer_are_refused_by_name(kwargs, match):
    model = jtfne.construct(_cfg())
    with pytest.raises(ValueError, match=match):
        model.simulate(_sim(duration_ms=20.0, **kwargs))


def test_simulate_refuses_paradigm_continuation_and_runtime_options():
    model = jtfne.construct(_cfg())
    sim = _sim(duration_ms=20.0)
    with pytest.raises(ValueError, match="paradigm"):
        model.simulate(sim, paradigm=object())
    with pytest.raises(ValueError, match="continuation"):
        model.simulate(sim, continuation=object())
    with pytest.raises(ValueError, match="return_state"):
        model.simulate(sim, return_state=True)
    for runtime, match in (
        (jtfne.RuntimeConfig(enable_hdp=True), "enable_hdp"),
        (jtfne.RuntimeConfig(enable_homeostasis=True), "enable_homeostasis"),
        (jtfne.RuntimeConfig(vmap=True), "vmap"),
        (jtfne.RuntimeConfig(recurrent_backend="dense"), "recurrent_backend"),
    ):
        with pytest.raises(ValueError, match=match):
            model.simulate(_sim(duration_ms=20.0, runtime=runtime))


# Walk of every public Model method on a jansen_rit model (the adex-route pattern, tests/test_adex_route.py):
# each method returns a checked result or refuses by name; a method with no entry fails the walk.
PUBLIC_MODEL_METHODS = sorted(name for name in dir(jtfne.Model) if not name.startswith("_"))
WALK_NAMED = {
    "checkpoint": NotImplementedError,
    "dense_recurrent_weights": NotImplementedError,
    "manifest": NotImplementedError,
    "simulate_batch": NotImplementedError,
    "simulate_condition": ValueError,
    "summary": NotImplementedError,
    "tune": NotImplementedError,
    "with_emitter_parameters": NotImplementedError,
    "with_hdp_initial_state": NotImplementedError,
    "with_recurrent_coupling": NotImplementedError,
}
WALK_N = 2


def _walk_sim():
    return jtfne.Simulation(duration_ms=20.0, dt_ms=0.1)


WALK_CALLS = {
    "checkpoint": lambda m, s, p: m.checkpoint(str(p / "walk")),
    "compile_connections": lambda m, s, p: m.compile_connections(seed=1),
    "compute_readout": lambda m, s, p: m.compute_readout(
        s, [jtfne.ReadoutSpec(name="rate", metric="spike_rate_hz")]
    ),
    "connectivity_summary": lambda m, s, p: m.connectivity_summary(),
    "dense_recurrent_weights": lambda m, s, p: m.dense_recurrent_weights(),
    "edge_table": lambda m, s, p: m.edge_table(),
    "evaluate": lambda m, s, p: m.evaluate(s, jtfne.Objective(name="walk")),
    "evaluate_report": lambda m, s, p: m.evaluate_report(s, jtfne.Objective(name="walk")),
    "last_hdp_diagnostics": lambda m, s, p: m.last_hdp_diagnostics(),
    "last_homeostasis_diagnostics": lambda m, s, p: m.last_homeostasis_diagnostics(),
    "manifest": lambda m, s, p: m.manifest(s),
    "neuron_table": lambda m, s, p: m.neuron_table(),
    "probe": lambda m, s, p: m.probe(s, ["spikes", "V_m"]),
    "record": lambda m, s, p: m.record(s, ["spikes"]),
    "restore": lambda m, s, p: m.restore(str(p / "missing"), m.cfg),
    "run_receipt": lambda m, s, p: m.run_receipt(s),
    "run_trials": lambda m, s, p: m.run_trials(
        jtfne.TrialBatch(trials=(jtfne.TrialSpec("a", seed=0),)), _walk_sim()
    ),
    "select": lambda m, s, p: m.select(cell_type="column"),
    "simulate": lambda m, s, p: m.simulate(_walk_sim()),
    "simulate_batch": lambda m, s, p: m.simulate_batch(_walk_sim(), n_seeds=2),
    "simulate_condition": lambda m, s, p: m.simulate_condition(
        _walk_sim(), jtfne.ParadigmCondition(name="walk", sequence=("A",))
    ),
    "summary": lambda m, s, p: m.summary(),
    "tune": lambda m, s, p: m.tune(objective=jtfne.Objective(name="walk")),
    "with_emitter_parameters": lambda m, s, p: m.with_emitter_parameters(a=0.02),
    "with_hdp_initial_state": lambda m, s, p: m.with_hdp_initial_state(H0=np.ones(WALK_N)),
    "with_recurrent_coupling": lambda m, s, p: m.with_recurrent_coupling(),
    "x_sources": lambda m, s, p: m.x_sources,
}


def _check_walk_result(name, result, signals):
    if name == "compile_connections":
        assert np.asarray(result.edge_pre).shape == (0,), "the route has no edges"
    elif name == "compute_readout":
        (rate,) = result
        assert rate.status == "no_spikes" and rate.value is None, rate
    elif name == "connectivity_summary":
        assert result["n_edges"] == 0
    elif name == "edge_table":
        assert list(result) == []
    elif name == "evaluate":
        assert result["objective_name"] == "walk"
    elif name == "evaluate_report":
        assert result.objective_name == "walk"
    elif name in ("last_hdp_diagnostics", "last_homeostasis_diagnostics"):
        assert result is None
    elif name == "neuron_table":
        assert [r["cell_type"] for r in result] == ["column"] * WALK_N
    elif name in ("probe", "record"):
        assert result["spikes"] is signals.spikes
    elif name == "run_receipt":
        assert result.receipt_id
        assert result.signals_summary["spike_rate_hz_mean"] is None
        assert result.signals_summary["spike_count_total"] is None
        assert result.truth["source_calibration_status"] == "not_applicable_neural_mass_no_sources"
    elif name == "run_trials":
        (trial,) = result.results
        assert trial.success and np.asarray(trial.signals.V_m).shape == (200, WALK_N), trial
    elif name == "select":
        assert np.asarray(result).tolist() == list(range(WALK_N))
    elif name == "simulate":
        assert np.asarray(result.V_m).shape == (200, WALK_N)
    elif name == "x_sources":
        assert result == ()
    else:
        raise AssertionError(f"no check for Model.{name}(): add one with its walk entry")


@pytest.fixture(scope="module")
def walk_model():
    return jtfne.construct(_cfg(n=WALK_N))


@pytest.fixture(scope="module")
def walk_signals(walk_model):
    return walk_model.simulate(_walk_sim())


def test_walk_table_names_every_public_method():
    assert sorted(WALK_CALLS) == PUBLIC_MODEL_METHODS


@pytest.mark.parametrize("name", PUBLIC_MODEL_METHODS)
def test_public_model_method_on_jansen_rit_returns_checked_or_refuses_by_name(
    name, walk_model, walk_signals, tmp_path
):
    call = WALK_CALLS[name]
    if name == "restore":
        with pytest.raises(FileNotFoundError):
            call(walk_model, walk_signals, tmp_path)
    elif name in WALK_NAMED:
        with pytest.raises(WALK_NAMED[name]) as info:
            call(walk_model, walk_signals, tmp_path)
        assert f"{name}(" in str(info.value), str(info.value)
    else:
        _check_walk_result(name, call(walk_model, walk_signals, tmp_path), walk_signals)
