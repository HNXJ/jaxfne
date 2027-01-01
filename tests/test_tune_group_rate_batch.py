"""Tests for vectorized group_rate_targets scoring in Model.tune(batch_candidates=True)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne._signals import Objective, _compute_group_rates_batch


def _dense_model(n: int = 20):
    cfg = (
        jtfne.configuration()
        .network(name="V1", kind="cortical_column", n=n, cell_types={"E": 0.8, "PV": 0.2})
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="laminar_probe", modes=["spikes", "V_m", "LFP"])
    )
    return jtfne.construct(cfg)


def _assert_tune_parity(res_serial, res_batch, *, rtol: float = 1e-6, atol: float = 1e-6):
    assert res_serial.summary["candidate_batch_mode"] == "serial"
    assert res_batch.summary["candidate_batch_mode"] == "jax_vmap"
    assert res_batch.summary["best_parameter_value"] == res_serial.summary["best_parameter_value"]
    assert res_batch.summary["same_model_unchanged"] == res_serial.summary["same_model_unchanged"]

    s_best = res_serial.summary["best_score"]
    b_best = res_batch.summary["best_score"]
    assert (s_best is None) == (b_best is None)
    if s_best is not None:
        assert np.isclose(b_best, s_best, rtol=rtol, atol=atol)
        assert np.isclose(res_batch.best_score, res_serial.best_score, rtol=rtol, atol=atol)
    else:
        assert res_batch.best_score == res_serial.best_score

    for hs, hb in zip(
        res_serial.summary["candidate_history"],
        res_batch.summary["candidate_history"],
        strict=True,
    ):
        assert hs["step"] == hb["step"]
        assert hs["candidate_value"] == hb["candidate_value"]
        assert hs["all_gates_pass"] == hb["all_gates_pass"]
        assert hs["accepted_as_best"] == hb["accepted_as_best"]
        assert hs["evaluation_status"] == hb["evaluation_status"]
        assert hs["rejection_reasons"] == hb["rejection_reasons"]
        assert (hs["score"] is None) == (hb["score"] is None)
        if hs["score"] is not None:
            assert np.isclose(hs["score"], hb["score"], rtol=rtol, atol=atol)


@pytest.mark.parametrize("record_fields", [False, True])
@pytest.mark.parametrize("steps", [8, 16])
@pytest.mark.parametrize(
    "window_kwargs",
    [
        {"burn_in_ms": 0.0, "window_end_ms": None},
        {"burn_in_ms": 10.0, "window_end_ms": None},
        {"burn_in_ms": 8.0, "window_end_ms": 32.0},
    ],
)
def test_group_rate_targets_batch_parity_multigroup_and_windows(
    record_fields, steps, window_kwargs
):
    model = _dense_model(20)
    sim = jtfne.Simulation(
        duration_ms=40.0,
        dt_ms=0.2,
        seed=3,
        record_fields=record_fields,
        record_sources=True,
    )
    # Non-vacuous check: fixture produces non-zero spiking activity in the window.
    probe_sig = model.simulate(sim)
    assert float(np.asarray(probe_sig.spikes).sum()) > 0.0

    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 12.0, "I": 30.0},
        weights={"E": 1.0, "I": 0.5},
        **window_kwargs,
    )
    res_serial = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=steps,
        seed=13,
        simulation=sim,
        parameter="drive_gain",
        bounds=(0.5, 2.5),
    )
    res_batch = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=steps,
        seed=13,
        simulation=sim,
        parameter="drive_gain",
        bounds=(0.5, 2.5),
        batch_candidates=True,
    )
    _assert_tune_parity(res_serial, res_batch)
    assert res_batch.summary["n_unique_scores"] > 1


def test_group_rate_targets_batch_uses_arrays_path_with_zero_signals_wraps(monkeypatch):
    import jaxfne._model_simulate as sim_mod

    model = _dense_model(20)
    sim = jtfne.Simulation(
        duration_ms=30.0,
        dt_ms=0.2,
        seed=5,
        record_fields=False,
        record_sources=True,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 10.0, "I": 25.0},
        burn_in_ms=5.0,
        window_end_ms=25.0,
    )

    counts = {"arrays": 0, "signals_batch": 0, "signals_wrap": 0, "device_get": 0}
    orig_arrays = sim_mod._simulate_scalar_candidate_batch_arrays
    orig_sigs_batch = sim_mod._simulate_scalar_candidate_batch
    orig_signals_cls = sim_mod.Signals
    orig_device_get = jax.device_get

    def spy_arrays(*args, **kwargs):
        counts["arrays"] += 1
        return orig_arrays(*args, **kwargs)

    def spy_sigs_batch(*args, **kwargs):
        counts["signals_batch"] += 1
        return orig_sigs_batch(*args, **kwargs)

    def spy_signals(*args, **kwargs):
        counts["signals_wrap"] += 1
        return orig_signals_cls(*args, **kwargs)

    def spy_device_get(*args, **kwargs):
        counts["device_get"] += 1
        return orig_device_get(*args, **kwargs)

    monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch_arrays", spy_arrays)
    monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch", spy_sigs_batch)
    monkeypatch.setattr(sim_mod, "Signals", spy_signals)
    monkeypatch.setattr(jax, "device_get", spy_device_get)

    res = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=8,
        seed=9,
        simulation=sim,
        parameter="drive_gain",
        bounds=(0.5, 2.0),
        batch_candidates=True,
    )
    assert res.summary["candidate_batch_mode"] == "jax_vmap"
    assert counts["arrays"] == 1
    assert counts["signals_batch"] == 0
    assert counts["signals_wrap"] == 0
    assert counts["device_get"] == 1


def test_group_rate_targets_empty_group_and_fallbacks_match_serial(monkeypatch):
    model = _dense_model(16)
    sim = jtfne.Simulation(
        duration_ms=20.0,
        dt_ms=0.2,
        seed=4,
        record_fields=False,
        record_sources=True,
    )

    cases = [
        # Partially empty group
        jtfne.rate_targets(
            groups={"E": list(range(12)), "empty": []},
            targets_hz={"E": 10.0, "empty": 5.0},
        ),
        # All-empty group
        jtfne.rate_targets(
            groups={"empty": []},
            targets_hz={"empty": 5.0},
        ),
        # Empty measurement window (burn_in_ms >= duration_ms)
        jtfne.rate_targets(
            groups={"all": list(range(16))},
            targets_hz={"all": 10.0},
            burn_in_ms=25.0,
        ),
        # Missing metadata
        Objective(name="missing_meta", kind="group_rate_targets"),
        # Regularizer attached (must fall back cleanly to serial evaluation)
        jtfne.rate_targets(
            groups={"all": list(range(16))},
            targets_hz={"all": 10.0},
        ).regularizer("h_reg", metric="hdp_H_abs_max", target=0.0, weight=0.1),
        # Out-of-bounds group index (must fall back cleanly)
        jtfne.rate_targets(
            groups={"oob": [0, 99]},
            targets_hz={"oob": 10.0},
        ),
    ]
    for obj in cases:
        r_ser = model.tune(
            obj,
            optimizer="RANDOM_SEARCH",
            steps=4,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
        )
        r_bat = model.tune(
            obj,
            optimizer="RANDOM_SEARCH",
            steps=4,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
            batch_candidates=True,
        )
        _assert_tune_parity(r_ser, r_bat)

    # Custom overridden evaluate must still run once per candidate.
    calls: list[int] = []
    orig_eval = type(model).evaluate

    def wrapped_eval(self, signals, objective, readout=None, strict=False, state_diagnostics=None):
        calls.append(1)
        return orig_eval(
            self,
            signals,
            objective,
            readout=readout,
            strict=strict,
            state_diagnostics=state_diagnostics,
        )

    monkeypatch.setattr(type(model), "evaluate", wrapped_eval)
    obj_std = jtfne.rate_targets(groups={"all": list(range(16))}, targets_hz={"all": 10.0})
    r_custom = model.tune(
        obj_std,
        optimizer="RANDOM_SEARCH",
        steps=3,
        seed=7,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    assert r_custom.summary["candidate_batch_mode"] == "jax_vmap"
    assert len(calls) == 3


def test_group_rate_targets_direct_helper_edge_clamping_and_nonfinite(monkeypatch):
    spikes = np.zeros((4, 10, 6), dtype=np.float32)
    spikes[:, 2:6, [0, 1]] = 1.0  # rate in [2, 6) = 1.0 * (1000 / 0.5) = 2000 Hz
    spikes[:, 0:10, [4, 5]] = 0.5  # rate in [0, 10) = 0.5 * 2000 = 1000 Hz
    spikes[2, 3, 2] = np.nan

    voltages = np.zeros((4, 10, 6), dtype=np.float32)
    voltages[1, 0, 0] = np.inf

    sources = np.zeros((4, 10, 6), dtype=np.float32)
    sources[3, 4, 1] = np.nan

    syncs = 0
    orig_device_get = jax.device_get

    def spy_device_get(*args, **kwargs):
        nonlocal syncs
        syncs += 1
        return orig_device_get(*args, **kwargs)

    monkeypatch.setattr(jax, "device_get", spy_device_get)

    rates, finite = _compute_group_rates_batch(
        jnp.asarray(spikes),
        0.5,
        {"g0": (2, 6), "g1": (-5, 999), "empty": (0, 10), "empty_win": (5, 5)},
        {"g0": [0, 1], "g1": [4, 5], "empty": [], "empty_win": [0]},
        voltages_b=jnp.asarray(voltages),
        sources_b=jnp.asarray(sources),
    )
    assert syncs == 1
    assert finite == [True, False, False, False]
    assert np.isclose(rates[0]["g0"], 2000.0)
    assert np.isclose(rates[0]["g1"], 1000.0)
    assert rates[0]["empty"] is None
    assert rates[0]["empty_win"] is None

    # When sources_b is omitted (record_sources=False), NaN in sources is ignored.
    _, finite_no_src = _compute_group_rates_batch(
        jnp.asarray(spikes),
        0.5,
        (2, 6),
        {"g0": [0, 1]},
        voltages_b=jnp.asarray(voltages),
        sources_b=None,
    )
    assert finite_no_src == [True, False, False, True]

    with pytest.raises(ValueError, match="dt_ms"):
        _compute_group_rates_batch(jnp.asarray(spikes), 0.0, (0, 10), {"g0": [0]})


@pytest.mark.parametrize("dt_ms", [0.1, 0.3])
def test_group_rate_targets_non_dyadic_dt_windowed_parity(dt_ms):
    model = _dense_model(20)
    sim = jtfne.Simulation(
        duration_ms=100 * dt_ms,
        dt_ms=dt_ms,
        seed=2,
        record_fields=False,
        record_sources=True,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 15.0, "I": 25.0},
        burn_in_ms=10 * dt_ms,
        window_end_ms=80 * dt_ms,
    )
    r_ser = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=6, seed=11, simulation=sim, parameter="drive_gain"
    )
    r_bat = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=11,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    _assert_tune_parity(r_ser, r_bat)


def test_group_rate_targets_crn_and_winner_reeval_parity():
    model = _dense_model(20)
    sim = jtfne.Simulation(duration_ms=30.0, dt_ms=0.2, seed=0, record_fields=False)
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 12.0, "I": 20.0},
        burn_in_ms=5.0,
    )
    r_ser = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=7,
        simulation=sim,
        parameter="drive_gain",
        common_random_numbers=True,
        reevaluate_winner=True,
        reevaluate_seeds=2,
    )
    r_bat = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=7,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
        common_random_numbers=True,
        reevaluate_winner=True,
        reevaluate_seeds=2,
    )
    _assert_tune_parity(r_ser, r_bat)
    assert r_bat.summary["reevaluation_seeds_disjoint"] is True
    assert math.isfinite(r_bat.summary["reevaluated_best_score"])
    assert np.isclose(
        r_bat.summary["reevaluated_best_score"],
        r_ser.summary["reevaluated_best_score"],
        rtol=1e-6,
        atol=1e-6,
    )


def test_group_rate_targets_overflowing_rate_fails_candidate_matching_serial(monkeypatch):
    """When state is finite but a group's mean rate overflows to inf (None), fail the candidate."""
    import jaxfne._model_simulate as sim_mod
    from jaxfne._signals import Signals

    model = _dense_model(16)
    sim = jtfne.Simulation(
        duration_ms=10.0,
        dt_ms=0.2,
        seed=3,
        record_fields=False,
        record_sources=True,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(12)), "I": list(range(12, 16))},
        targets_hz={"E": 12.0, "I": 25.0},
        weights={"E": 1.0, "I": 0.5},
    )

    n_steps = sim.n_steps
    time_ms = jnp.arange(n_steps, dtype=jnp.float32) * jnp.asarray(sim.dt_ms, dtype=jnp.float32)
    voltages_b = jnp.zeros((2, n_steps, 16), dtype=jnp.float32)
    sources_b = jnp.zeros((2, n_steps, 16), dtype=jnp.float32)
    # Candidate 0: finite float32 spikes whose mean * (1000 / 0.2) overflows float32 to inf for E.
    spikes_np = np.zeros((2, n_steps, 16), dtype=np.float32)
    spikes_np[0, :, :12] = np.float32(1e36)
    spikes_np[0, :, 12:] = np.float32(0.005)
    spikes_np[1, :, :12] = np.float32(0.002)
    spikes_np[1, :, 12:] = np.float32(0.005)
    spikes_b = jnp.asarray(spikes_np, dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(spikes_b)))

    def fake_arrays(*args, **kwargs):
        return time_ms, voltages_b, spikes_b, sources_b, None, {"effective_jit": True}

    def fake_sigs_batch(*args, **kwargs):
        return [
            Signals(
                time_ms=time_ms,
                V_m=voltages_b[i],
                spikes=spikes_b[i],
                sources=sources_b[i],
                field=None,
                metadata={"dt_ms": float(sim.dt_ms)},
            )
            for i in range(2)
        ]

    # Serial reference via evaluate() directly.
    sigs = fake_sigs_batch()
    for test_obj in (
        obj,
        jtfne.rate_targets(
            groups={"E": list(range(12)), "I": list(range(12, 16))},
            targets_hz={"E": 12.0, "I": 25.0},
            weights={"E": 0.0, "I": 0.5},
        ),
    ):
        rep0 = model.evaluate(sigs[0], test_obj)
        assert rep0["total_loss"] is None
        assert rep0["all_gates_pass"] is False

        monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch_arrays", fake_arrays)
        monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch", fake_sigs_batch)

        res_bat = model.tune(
            test_obj,
            optimizer="RANDOM_SEARCH",
            steps=2,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
            batch_candidates=True,
        )
        assert res_bat.summary["candidate_batch_mode"] == "jax_vmap"
        h0, h1 = res_bat.summary["candidate_history"]
        assert h0["score"] is None
        assert h0["all_gates_pass"] is False
        assert h0["accepted_as_best"] is False
        assert h0["rejection_reasons"] == ["failed_objective_gates", "non_finite_loss"]
        assert h1["score"] is not None
        assert h1["all_gates_pass"] is True
        assert h1["accepted_as_best"] is True


def test_group_rate_targets_record_sources_false_parity():
    model = _dense_model(20)
    sim = jtfne.Simulation(
        duration_ms=30.0,
        dt_ms=0.2,
        seed=5,
        record_fields=False,
        record_sources=False,
    )
    obj = jtfne.rate_targets(
        groups={"E": list(range(16)), "I": list(range(16, 20))},
        targets_hz={"E": 12.0, "I": 20.0},
        burn_in_ms=5.0,
    )
    r_ser = model.tune(
        obj, optimizer="RANDOM_SEARCH", steps=6, seed=11, simulation=sim, parameter="drive_gain"
    )
    r_bat = model.tune(
        obj,
        optimizer="RANDOM_SEARCH",
        steps=6,
        seed=11,
        simulation=sim,
        parameter="drive_gain",
        batch_candidates=True,
    )
    _assert_tune_parity(r_ser, r_bat)


def test_group_rate_targets_oob_negative_and_bool_indices_bypass_arrays(monkeypatch):
    import jaxfne._model_simulate as sim_mod
    import jaxfne._signals as sig_mod

    model = _dense_model(16)
    sim = jtfne.Simulation(duration_ms=15.0, dt_ms=0.2, seed=4, record_fields=False)

    bool_obj = Objective(
        name="bool_idx",
        kind="group_rate_targets",
    ).gate(
        name="rate_targets_metadata",
        threshold=0,
        criterion="below",
        metadata={
            "groups": {"bad": [True, False]},
            "targets_hz": {"bad": 10.0},
        },
    )
    cases = [
        jtfne.rate_targets(groups={"oob": [0, 99]}, targets_hz={"oob": 10.0}),
        jtfne.rate_targets(groups={"neg": [-1, 0]}, targets_hz={"neg": 10.0}),
        bool_obj,
    ]

    orig_sigs_batch = sim_mod._simulate_scalar_candidate_batch
    orig_signals_cls = sim_mod.Signals
    orig_group_rates = sig_mod._compute_group_rates_batch

    for obj in cases:
        counts = {"signals_batch": 0, "signals_wrap": 0, "group_rates": 0}

        def spy_sigs_batch(*args, _c=counts, **kwargs):
            _c["signals_batch"] += 1
            return orig_sigs_batch(*args, **kwargs)

        def spy_signals(*args, _c=counts, **kwargs):
            _c["signals_wrap"] += 1
            return orig_signals_cls(*args, **kwargs)

        def spy_group_rates(*args, _c=counts, **kwargs):
            _c["group_rates"] += 1
            return orig_group_rates(*args, **kwargs)

        # Note: _simulate_scalar_candidate_batch internally delegates to
        # _simulate_scalar_candidate_batch_arrays, so verify fallback directly via
        # signals_batch==1, signals_wrap==steps, and group_rates==0.
        monkeypatch.setattr(sim_mod, "_simulate_scalar_candidate_batch", spy_sigs_batch)
        monkeypatch.setattr(sim_mod, "Signals", spy_signals)
        monkeypatch.setattr(sig_mod, "_compute_group_rates_batch", spy_group_rates)

        # Reset after serial tune so spies measure only the batch_candidates=True call.
        r_ser = model.tune(
            obj, optimizer="RANDOM_SEARCH", steps=3, seed=7, simulation=sim, parameter="drive_gain"
        )
        counts["signals_batch"] = 0
        counts["signals_wrap"] = 0
        counts["group_rates"] = 0
        r_bat = model.tune(
            obj,
            optimizer="RANDOM_SEARCH",
            steps=3,
            seed=7,
            simulation=sim,
            parameter="drive_gain",
            batch_candidates=True,
        )
        assert counts["signals_batch"] == 1
        assert counts["signals_wrap"] == 3
        assert counts["group_rates"] == 0
        _assert_tune_parity(r_ser, r_bat)
