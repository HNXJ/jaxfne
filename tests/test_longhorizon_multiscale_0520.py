"""Long-horizon continuous non-reset multi-timescale regression tests (task-0520-longhorizon-multiscale).

Verifies:
1. Multi-timescale non-reset continuation parity (fast membrane/synapse + slow HDP plasticity)
   across 1 monolithic span vs 4 chained continuation chunks.
2. Public ``simulate_adex_chunks`` exact boundary parity (20 s) and streaming over a
   continuous 200 s (200,000-step) AdEx SFA run: arrays of earlier chunks are released
   (weak references, with a planted-retention control) and RSS growth stays bounded.
3. ``run_stdp_stream`` chunk parity, finiteness, weight change, native Tsodyks-Markram STD
   (validation guards, analytical periodic oracle, chunk parity), 200 s coupled multi-timescale
   stream, and ``float32`` against ``float64`` tracking and ULP-stall detection.
"""

from __future__ import annotations

import gc
import resource
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne.emitters_adex import simulate_adex_chunks
from jaxfne.streaming import simulate_stdp_euler_step


def _rss_mib() -> float:
    """Current process resident set size (MiB) on Linux, falling back to ru_maxrss."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _build_adex_model(n_neurons: int = 32):
    cfg = (
        jtfne.configuration()
        .network(name="V1_long", n=n_neurons, cell_types={"E": 0.75, "PV": 0.25})
        .emitter(family="adex", adex_decay="exp")
        .mechanisms(name="AMPA", kind="receptor", params={"tau_ms": 2.0, "reversal_mV": 0.0})
        .connections(
            name="e_e",
            source={"cell_type": "E"},
            target={"cell_type": "E"},
            probability=0.25,
            weight=35.0,
            mechanism="AMPA",
            delay_ms=1.0,
        )
    )
    return jtfne.construct(cfg)


def _adex_sim(duration_ms: float, dt_ms: float = 1.0, seed: int = 13):
    return jtfne.simulation(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        poisson_drive={
            "n_sources": 4,
            "rate_hz": 250.0,
            "weight_nS": 2.5,
            "mechanism": "AMPA",
            "target_cell_types": ["E", "PV"],
            "delay_ms": 1.0,
            "seed": seed,
        },
    )


def _build_stdp_inputs(n_neurons: int = 12, n_steps: int = 2000, dt_ms: float = 0.5, seed: int = 7, dtype=jnp.float32):
    _, exc_mask, inh_mask, W = jtfne.make_ei_cloud_network(n_neurons, seed=seed)
    rng = np.random.default_rng(seed)
    stim = jnp.asarray(rng.uniform(4.0, 14.0, size=(n_steps, n_neurons)), dtype=dtype)
    noise = jnp.zeros((n_steps, n_neurons), dtype=dtype)
    return {
        "v_init": jnp.full(n_neurons, -65.0, dtype=dtype),
        "u_init": jnp.zeros(n_neurons, dtype=dtype),
        "s_init": jnp.zeros(n_neurons, dtype=dtype),
        "stdp_state": jtfne.STDPState(
            W=jnp.asarray(W, dtype=dtype),
            trace_pre=jnp.zeros(n_neurons, dtype=dtype),
            trace_post=jnp.zeros(n_neurons, dtype=dtype),
        ),
        "stim_drive": stim,
        "noise": noise,
        "solver_config": jtfne.SolverConfig(method="euler", dt=dt_ms),
        "plasticity_config": jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012),
        "plasticity_scale": 0.1,
        "exc_mask": exc_mask,
        "inh_mask": inh_mask,
        "a": jnp.full(n_neurons, 0.02, dtype=dtype),
        "b": jnp.full(n_neurons, 0.2, dtype=dtype),
        "c": jnp.full(n_neurons, -65.0, dtype=dtype),
        "d": jnp.full(n_neurons, 8.0, dtype=dtype),
    }


def test_multiscale_nonreset_hdp_continuation_4way_parity():
    """4 chained non-reset continuation chunks match 1 monolithic span with slow HDP plasticity."""
    cfg = jtfne.suite2_net1_config(seed=11, n=8, duration_ms=40.0, dt_ms=0.5)
    model = jtfne.construct(cfg)
    runtime = jtfne.RuntimeConfig(
        dtype="float32",
        recurrent_backend="edge_list",
        enable_hdp=True,
        hdp_params={
            "K_HDP": 0.01,
            "K_ctrl": 0.15,
            "K_w_ctrl": 1e-4,
            "tau_0_ms": 5000.0,
            "alpha": 0.01,
            "barrier_c": 0.01,
            "barrier_d": 0.01,
            "noise_scale": 0.1,
        },
    )
    full, full_state = jtfne.simulate(
        model,
        duration_ms=40.0,
        dt_ms=0.5,
        seed=17,
        runtime=runtime,
        record_sources=True,
        record_fields=False,
        return_state=True,
    )

    segs = []
    state = None
    for idx in range(4):
        sig, state = jtfne.simulate(
            model,
            duration_ms=10.0,
            dt_ms=0.5,
            seed=17 if idx == 0 else 999 + idx,
            runtime=runtime,
            record_sources=True,
            record_fields=False,
            continuation=state,
            return_state=True,
        )
        segs.append(sig)

    assert state.step_index == full_state.step_index == 80
    np.testing.assert_allclose(
        np.asarray(full.V_m),
        np.concatenate([np.asarray(s.V_m) for s in segs], axis=0),
        atol=1e-5,
    )
    np.testing.assert_array_equal(
        np.asarray(full.spikes),
        np.concatenate([np.asarray(s.spikes) for s in segs], axis=0),
    )
    np.testing.assert_allclose(
        np.asarray(full.sources),
        np.concatenate([np.asarray(s.sources) for s in segs], axis=0),
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(full_state.dynamic.w), np.asarray(state.dynamic.w), atol=1e-6)
    np.testing.assert_allclose(np.asarray(full_state.dynamic.H), np.asarray(state.dynamic.H), atol=1e-6)


def _check_released(earlier: list, chunk: dict) -> None:
    """Fail if an array of an earlier chunk is still alive, then track this chunk's.

    Sees the yielded arrays and views of them, not copies or device arrays kept inside the stream.
    """
    held = sum(ref() is not None for ref in earlier)
    assert held == 0, f"stream retains {held} array(s) of earlier chunks"
    earlier.extend(weakref.ref(v) for v in chunk.values() if isinstance(v, np.ndarray))


@pytest.mark.parametrize("keep", [lambda ch: ch, lambda ch: ch["spikes"][:1]], ids=["chunk", "view"])
def test_release_check_rejects_planted_chunk_retention(keep):
    model = _build_adex_model(n_neurons=32)
    sim = _adex_sim(duration_ms=3000.0)

    def _retaining():
        kept = []
        for chunk in simulate_adex_chunks(model, sim, chunk_steps=1000, record_v=False):
            kept.append(keep(chunk))
            yield chunk

    earlier: list = []
    with pytest.raises(AssertionError, match="stream retains"):
        for ch in _retaining():
            _check_released(earlier, ch)


def test_adex_chunks_20s_exact_parity_and_200s_bounded_memory():
    """AdEx chunked stream matches monolithic 20 s run and streams 200 s with bounded RSS."""
    model = _build_adex_model(n_neurons=32)

    # 20 s parity check (20,000 steps at dt=1.0 ms)
    sim20 = _adex_sim(duration_ms=20_000.0, dt_ms=1.0, seed=13)
    ref = model.simulate(sim20)
    chunks20 = list(simulate_adex_chunks(model, sim20, chunk_steps=2000, record_v=False))
    assert len(chunks20) == 10
    assert chunks20[0]["step_start"] == 0 and chunks20[-1]["step_stop"] == 20_000
    spk_cat = np.concatenate([c["spikes"] for c in chunks20], axis=0)
    np.testing.assert_array_equal(spk_cat, np.asarray(ref.spikes, dtype=bool))

    # 200 s continuous non-reset stream (200,000 steps in 20 chunks of 10,000 steps)
    sim200 = _adex_sim(duration_ms=200_000.0, dt_ms=1.0, seed=13)
    total_spikes = 0
    rss_after_warmup = None
    rss_end = None
    last_stop = 0
    earlier: list = []
    for idx, ch in enumerate(simulate_adex_chunks(model, sim200, chunk_steps=10_000, record_v=False)):
        _check_released(earlier, ch)
        assert ch["step_start"] == last_stop
        last_stop = int(ch["step_stop"])
        assert np.all(np.isfinite(ch["spikes"]))
        total_spikes += int(np.sum(ch["spikes"]))
        if idx == 1:
            rss_after_warmup = _rss_mib()
        rss_end = _rss_mib()

    assert last_stop == 200_000
    assert total_spikes > 0
    assert rss_after_warmup is not None and rss_end is not None
    assert (rss_end - rss_after_warmup) < 64.0, (
        f"RSS grew unexpectedly across 200 s stream: start={rss_after_warmup:.1f} MiB end={rss_end:.1f} MiB"
    )


def test_run_stdp_stream_parity_and_weight_change():
    """Chunked run_stdp_stream matches the single-chunk run and changes the weights."""
    # 1 s parity check at dt=0.5 ms -> 2000 steps = 1000 ms
    n_steps_parity = 2000
    in_single = _build_stdp_inputs(n_neurons=12, n_steps=n_steps_parity, dt_ms=0.5, seed=7)
    in_multi = _build_stdp_inputs(n_neurons=12, n_steps=n_steps_parity, dt_ms=0.5, seed=7)
    w_init = np.asarray(in_single["stdp_state"].W, dtype=np.float32)

    (v1, u1, s1, st1), tr1 = jtfne.run_stdp_stream(
        **in_single, chunk_size_ms=1000.0, downsample_factor=100,
    )
    (v2, u2, s2, st2), tr2 = jtfne.run_stdp_stream(
        **in_multi, chunk_size_ms=200.0, downsample_factor=100,
    )
    assert len(tr1["chunk_summaries"]) == 1
    assert len(tr2["chunk_summaries"]) == 5
    np.testing.assert_allclose(np.asarray(v1), np.asarray(v2), atol=1e-4)
    np.testing.assert_allclose(np.asarray(u1), np.asarray(u2), atol=1e-4)
    np.testing.assert_allclose(np.asarray(s1), np.asarray(s2), atol=1e-4)
    np.testing.assert_allclose(np.asarray(st1.W), np.asarray(st2.W), atol=1e-5)

    # All finite, and the weights changed
    w_final = np.asarray(st2.W, dtype=np.float32)
    assert np.all(np.isfinite(w_final))
    assert float(np.max(np.abs(w_final - w_init))) > 0.0

    # Compare float32 (default mode) against float64 reference (x64 mode) from identical initial arrays
    _, exc_mask, inh_mask, W_base = jtfne.make_ei_cloud_network(12, seed=7)
    rng = np.random.default_rng(7)
    stim_np = rng.uniform(4.0, 14.0, size=(200, 12))

    def _run_from_base(dtype):
        inp = {
            "v_init": jnp.full(12, -65.0, dtype=dtype),
            "u_init": jnp.zeros(12, dtype=dtype),
            "s_init": jnp.zeros(12, dtype=dtype),
            "stdp_state": jtfne.STDPState(
                W=jnp.asarray(W_base, dtype=dtype),
                trace_pre=jnp.zeros(12, dtype=dtype),
                trace_post=jnp.zeros(12, dtype=dtype),
            ),
            "stim_drive": jnp.asarray(stim_np, dtype=dtype),
            "noise": jnp.zeros((200, 12), dtype=dtype),
            "solver_config": jtfne.SolverConfig(method="euler", dt=0.5),
            "plasticity_config": jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012),
            "plasticity_scale": 0.1,
            "exc_mask": exc_mask,
            "inh_mask": inh_mask,
            "a": jnp.full(12, 0.02, dtype=dtype),
            "b": jnp.full(12, 0.2, dtype=dtype),
            "c": jnp.full(12, -65.0, dtype=dtype),
            "d": jnp.full(12, 8.0, dtype=dtype),
        }
        (_, _, _, st), _ = jtfne.run_stdp_stream(**inp, chunk_size_ms=100.0, downsample_factor=10)
        return np.asarray(st.W, dtype=np.float64)

    w_f32 = _run_from_base(jnp.float32)
    with jax.enable_x64():
        w_f64 = _run_from_base(jnp.float64)
    max_w_diff = float(np.max(np.abs(w_f64 - w_f32)))
    assert np.isfinite(max_w_diff) and max_w_diff < 1e-4


def test_run_stdp_stream_std_validation_guards():
    """STD parameter and initial resource validation fails closed with ValueError."""
    inp = _build_stdp_inputs(n_neurons=6, n_steps=10, dt_ms=1.0, seed=3)

    for bad_u in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="std_u_dep"):
            jtfne.run_stdp_stream(**inp, chunk_size_ms=10.0, downsample_factor=1, std_u_dep=bad_u)

    for bad_tau in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="std_tau_rec_ms"):
            jtfne.run_stdp_stream(
                **inp, chunk_size_ms=10.0, downsample_factor=1,
                std_u_dep=0.2, std_tau_rec_ms=bad_tau,
            )

    with pytest.raises(ValueError, match="std_tau_rec_ms"):
        jtfne.run_stdp_stream(
            **inp, chunk_size_ms=10.0, downsample_factor=1,
            std_u_dep=0.0, std_tau_rec_ms=0.0,
            std_x_init=jnp.full(6, 0.8, dtype=jnp.float32),
        )

    bad_x_cases = [
        jnp.ones((1, 6), dtype=jnp.float32),
        jnp.ones((5,), dtype=jnp.float32),
        jnp.full((6,), -0.01, dtype=jnp.float32),
        jnp.full((6,), 1.01, dtype=jnp.float32),
        jnp.array([1.0, float("nan"), 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32),
        jnp.array([1.0, float("inf"), 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32),
    ]
    for bad_x in bad_x_cases:
        with pytest.raises(ValueError, match="std_x_init"):
            jtfne.run_stdp_stream(
                **inp, chunk_size_ms=10.0, downsample_factor=1,
                std_u_dep=0.2, std_x_init=bad_x,
            )

    # Direct simulate_stdp_euler_step with legacy 6-tuple and active std_u_dep must fail closed.
    state6 = (
        inp["v_init"], inp["u_init"], inp["s_init"],
        inp["stdp_state"].trace_pre, inp["stdp_state"].trace_post, inp["stdp_state"].W,
    )
    with pytest.raises(ValueError, match="std_u_dep"):
        simulate_stdp_euler_step(
            state6, (0.0, 0.0, 0.01, 0.012),
            inp["a"], inp["b"], inp["c"], inp["d"],
            inp["exc_mask"], inp["inh_mask"],
            1.0, 0.1, 0.0, 1.5, 20.0, 20.0,
            std_u_dep=0.2, std_tau_rec_ms=200.0,
        )

    # Direct simulate_stdp_euler_step with invalid state tuple length must fail closed.
    for bad_state in (state6[:-1], (*state6, jnp.ones(6, dtype=jnp.float32), jnp.ones(6, dtype=jnp.float32))):
        with pytest.raises(ValueError, match="Expected 6- or 7-tuple state"):
            simulate_stdp_euler_step(
                bad_state, (0.0, 0.0, 0.01, 0.012),
                inp["a"], inp["b"], inp["c"], inp["d"],
                inp["exc_mask"], inp["inh_mask"],
                1.0, 0.1, 0.0, 1.5, 20.0, 20.0,
            )


def test_run_stdp_stream_std_recovery_only():
    """With std_u_dep=0.0 and std_x_init=0.5, resource recovers exponentially toward 1.0 despite spikes."""
    n_neurons = 2
    dt_ms = 1.0
    n_steps = 100
    tau_rec = 200.0
    x_init = 0.5
    x_expected = 1.0 - (1.0 - x_init) * np.exp(-n_steps * dt_ms / tau_rec)

    with jax.enable_x64():
        stim_np = np.full((n_steps, n_neurons), 16.0, dtype=np.float64)
        stim_np[np.arange(0, n_steps, 20), 1] = 115.0  # force neuron 1 to spike 5 times
        (_, _, _, _), tr = jtfne.run_stdp_stream(
            v_init=jnp.full(n_neurons, -65.0, dtype=jnp.float64),
            u_init=jnp.zeros(n_neurons, dtype=jnp.float64),
            s_init=jnp.zeros(n_neurons, dtype=jnp.float64),
            stdp_state=jtfne.STDPState(
                W=jnp.zeros((n_neurons, n_neurons), dtype=jnp.float64),
                trace_pre=jnp.zeros(n_neurons, dtype=jnp.float64),
                trace_post=jnp.zeros(n_neurons, dtype=jnp.float64),
            ),
            stim_drive=jnp.asarray(stim_np),
            noise=jnp.zeros((n_steps, n_neurons), dtype=jnp.float64),
            solver_config=jtfne.SolverConfig(method="euler", dt=dt_ms),
            plasticity_config=jtfne.STDPPlasticityConfig(A_plus=0.0, A_minus=0.0),
            plasticity_scale=0.0,
            exc_mask=jnp.array([True, True]),
            inh_mask=jnp.array([False, False]),
            a=jnp.zeros(n_neurons, dtype=jnp.float64),
            b=jnp.zeros(n_neurons, dtype=jnp.float64),
            c=jnp.full(n_neurons, -65.0, dtype=jnp.float64),
            d=jnp.zeros(n_neurons, dtype=jnp.float64),
            chunk_size_ms=50.0,
            downsample_factor=1,
            std_u_dep=0.0,
            std_tau_rec_ms=tau_rec,
            std_x_init=jnp.full(n_neurons, x_init, dtype=jnp.float64),
        )
        assert tr["spk"][:, 1].sum() == 5
        assert tr["spk"][:, 0].sum() == 0
        assert "std_x_final" in tr
        x_final = np.asarray(tr["std_x_final"], dtype=np.float64)
        np.testing.assert_allclose(x_final, np.full(n_neurons, x_expected), atol=1e-12, rtol=1e-12)
        assert np.all(x_final > x_init) and np.all(x_final < 1.0)


def test_run_stdp_stream_std_analytical_periodic_oracle_and_parity():
    """Analytical Tsodyks-Markram periodic steady state, legacy bitwise parity, and chunk parity."""
    # Exact analytical oracle with 2 neurons:
    # Neuron 1 spikes every period_steps=50 steps (T = 50 ms at dt = 1.0 ms); neuron 0 stays silent.
    # At v = -65.0 with a=b=d=0 and u=s=0, dv = 0.04*(-65)^2 + 5*(-65) + 140 = -16.0,
    # so stim = 16.0 pins v = -65.0 exactly, and stim = 115.0 drives v -> +34.0 (spike, reset to -65.0).
    u_dep = 0.3
    tau_rec = 200.0
    dt_ms = 1.0
    period_steps = 50
    n_periods = 100
    n_steps = period_steps * n_periods
    T_ms = period_steps * dt_ms
    x_inf_exact = (1.0 - np.exp(-T_ms / tau_rec)) / (1.0 - (1.0 - u_dep) * np.exp(-T_ms / tau_rec))

    with jax.enable_x64():
        stim_np = np.full((n_steps, 2), 16.0, dtype=np.float64)
        spike_idx = np.arange(0, n_steps, period_steps)
        stim_np[spike_idx, 1] = 115.0
        W_syn = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=jnp.float64)
        base_kwargs = dict(
            v_init=jnp.full(2, -65.0, dtype=jnp.float64),
            u_init=jnp.zeros(2, dtype=jnp.float64),
            s_init=jnp.zeros(2, dtype=jnp.float64),
            stdp_state=jtfne.STDPState(
                W=W_syn,
                trace_pre=jnp.zeros(2, dtype=jnp.float64),
                trace_post=jnp.zeros(2, dtype=jnp.float64),
            ),
            stim_drive=jnp.asarray(stim_np),
            noise=jnp.zeros((n_steps, 2), dtype=jnp.float64),
            solver_config=jtfne.SolverConfig(method="euler", dt=dt_ms),
            plasticity_config=jtfne.STDPPlasticityConfig(A_plus=0.0, A_minus=0.0),
            plasticity_scale=0.0,
            exc_mask=jnp.array([True, True]),
            inh_mask=jnp.array([False, False]),
            a=jnp.zeros(2, dtype=jnp.float64),
            b=jnp.zeros(2, dtype=jnp.float64),
            c=jnp.full(2, -65.0, dtype=jnp.float64),
            d=jnp.zeros(2, dtype=jnp.float64),
        )
        (_, _, _, _), tr = jtfne.run_stdp_stream(
            **base_kwargs,
            chunk_size_ms=1000.0,
            downsample_factor=1,
            std_u_dep=u_dep,
            std_tau_rec_ms=tau_rec,
        )
        assert tr["spk"][:, 1].sum() == n_periods
        assert tr["spk"][:, 0].sum() == 0
        assert "std_x_final" in tr
        x_final = np.asarray(tr["std_x_final"], dtype=np.float64)
        assert x_final.shape == (2,)
        np.testing.assert_allclose(x_final[1], x_inf_exact, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(x_final[0], 1.0, atol=1e-12)
        for cs in tr["chunk_summaries"]:
            assert "std_x_mean" in cs and np.isfinite(cs["std_x_mean"])

        # One additional spike step verifies postsynaptic current receives W[0, 1] * x_inf_exact.
        stim_one = jnp.array([[16.0, 115.0]], dtype=jnp.float64)
        step_kwargs = dict(base_kwargs, stim_drive=stim_one, noise=jnp.zeros((1, 2), dtype=jnp.float64))
        (_, _, s_after, _), tr_after = jtfne.run_stdp_stream(
            **step_kwargs,
            chunk_size_ms=1.0,
            downsample_factor=1,
            std_u_dep=u_dep,
            std_tau_rec_ms=tau_rec,
            std_x_init=jnp.asarray(x_final, dtype=jnp.float64),
        )
        np.testing.assert_allclose(float(s_after[0]), x_inf_exact, atol=1e-7, rtol=1e-7)
        x_after_dep = x_inf_exact * (1.0 - u_dep)
        x_after_rec = 1.0 - (1.0 - x_after_dep) * np.exp(-dt_ms / tau_rec)
        np.testing.assert_allclose(float(tr_after["std_x_final"][1]), x_after_rec, atol=1e-7, rtol=1e-7)

    # Bitwise parity when std_u_dep=0.0 and std_x_init=None.
    in_legacy = _build_stdp_inputs(n_neurons=12, n_steps=400, dt_ms=0.5, seed=9)
    (vl, ul, sl, stl), trl = jtfne.run_stdp_stream(**in_legacy, chunk_size_ms=100.0, downsample_factor=10)
    (vz, uz, sz, stz), trz = jtfne.run_stdp_stream(
        **in_legacy, chunk_size_ms=100.0, downsample_factor=10,
        std_u_dep=0.0, std_tau_rec_ms=200.0, std_x_init=None,
    )
    assert "std_x_final" not in trl and "std_x_final" not in trz
    assert all("std_x_mean" not in cs for cs in trz["chunk_summaries"])
    np.testing.assert_array_equal(np.asarray(vl), np.asarray(vz))
    np.testing.assert_array_equal(np.asarray(ul), np.asarray(uz))
    np.testing.assert_array_equal(np.asarray(sl), np.asarray(sz))
    np.testing.assert_array_equal(np.asarray(stl.W), np.asarray(stz.W))

    # Chunk parity with STD active.
    in_c1 = _build_stdp_inputs(n_neurons=12, n_steps=2000, dt_ms=0.5, seed=7)
    in_c2 = _build_stdp_inputs(n_neurons=12, n_steps=2000, dt_ms=0.5, seed=7)
    (v1, u1, s1, st1), tr1 = jtfne.run_stdp_stream(
        **in_c1, chunk_size_ms=1000.0, downsample_factor=100,
        std_u_dep=0.25, std_tau_rec_ms=150.0,
    )
    (v2, u2, s2, st2), tr2 = jtfne.run_stdp_stream(
        **in_c2, chunk_size_ms=200.0, downsample_factor=100,
        std_u_dep=0.25, std_tau_rec_ms=150.0,
    )
    assert len(tr1["chunk_summaries"]) == 1
    assert len(tr2["chunk_summaries"]) == 5
    np.testing.assert_allclose(np.asarray(v1), np.asarray(v2), atol=1e-4)
    np.testing.assert_allclose(np.asarray(u1), np.asarray(u2), atol=1e-4)
    np.testing.assert_allclose(np.asarray(s1), np.asarray(s2), atol=1e-4)
    np.testing.assert_allclose(np.asarray(st1.W), np.asarray(st2.W), atol=1e-5)
    np.testing.assert_allclose(np.asarray(tr1["std_x_final"]), np.asarray(tr2["std_x_final"]), atol=1e-5)


def test_run_stdp_stream_200s_coupled_multiscale():
    """200 s coupled fast-STD + slow-adaptation + slow-STDP stream stays finite with bounded RSS."""
    n_neurons = 12
    dt_ms = 1.0
    n_steps = 200_000  # 200 s
    inp = _build_stdp_inputs(n_neurons=n_neurons, n_steps=n_steps, dt_ms=dt_ms, seed=19, dtype=jnp.float32)
    inp["a"] = jnp.full(n_neurons, 0.002, dtype=jnp.float32)
    inp["d"] = jnp.full(n_neurons, 8.0, dtype=jnp.float32)
    inp["plasticity_scale"] = 1e-4
    w_init = np.asarray(inp["stdp_state"].W, dtype=np.float32).copy()
    u_init = np.asarray(inp["u_init"], dtype=np.float32).copy()

    # Warm up compilation on a short call before measuring RSS growth.
    short_inp = dict(inp, stim_drive=inp["stim_drive"][:2000], noise=inp["noise"][:2000])
    jtfne.run_stdp_stream(
        **short_inp, chunk_size_ms=2000.0, downsample_factor=1000,
        std_u_dep=0.2, std_tau_rec_ms=200.0,
    )
    gc.collect()
    rss_before = _rss_mib()

    (v_f, u_f, s_f, st_f), tr = jtfne.run_stdp_stream(
        **inp, chunk_size_ms=20_000.0, downsample_factor=1000,
        std_u_dep=0.2, std_tau_rec_ms=200.0,
    )
    gc.collect()
    rss_after = _rss_mib()

    assert len(tr["chunk_summaries"]) == 10
    assert tr["vm"].shape == (200, n_neurons)
    assert tr["spk"].shape == (200, n_neurons)
    for arr in (v_f, u_f, s_f, st_f.W, st_f.trace_pre, st_f.trace_post, tr["std_x_final"]):
        assert np.all(np.isfinite(np.asarray(arr)))
    for cs in tr["chunk_summaries"]:
        assert cs["finite_status"] is True
        assert "std_x_mean" in cs and np.isfinite(cs["std_x_mean"])

    x_mean = float(np.mean(tr["std_x_final"]))
    u_delta = float(np.max(np.abs(np.asarray(u_f) - u_init)))
    w_delta = float(np.max(np.abs(np.asarray(st_f.W) - w_init)))
    assert 0.1 < x_mean < 0.99, f"Expected non-trivial STD depletion, got mean std_x_final={x_mean}"
    assert u_delta > 0.0, "Expected non-trivial adaptation movement in u"
    assert w_delta > 0.0, "Expected non-trivial STDP weight change"
    assert (rss_after - rss_before) < 64.0, (
        f"RSS grew unexpectedly across 200 s STD+STDP stream: before={rss_before:.1f} MiB after={rss_after:.1f} MiB"
    )


def test_run_stdp_stream_float32_vs_float64_stall_check():
    """Verify non-stalled float32 tracking at normal scale and ULP stagnation at tiny scale."""
    n_neurons = 12
    n_steps = 400
    dt_ms = 0.5
    _, exc_mask, inh_mask, W_raw = jtfne.make_ei_cloud_network(n_neurons, seed=7)
    rng = np.random.default_rng(7)
    stim_np = rng.uniform(8.0, 18.0, size=(n_steps, n_neurons))

    # Ensure excitatory off-diagonal weights are >= 0.5 so ulp_f32(W) >= 5.96e-8.
    W_base = np.asarray(W_raw, dtype=np.float64).copy()
    exc_np = np.asarray(exc_mask, dtype=bool)
    non_diag = ~np.eye(n_neurons, dtype=bool)
    exc_edges = exc_np[None, :] & non_diag
    W_base[exc_edges] = np.maximum(np.abs(W_base[exc_edges]), 0.5)
    W_base[~non_diag] = 0.0

    def _run(dtype, plasticity_scale: float):
        inp = {
            "v_init": jnp.full(n_neurons, -65.0, dtype=dtype),
            "u_init": jnp.zeros(n_neurons, dtype=dtype),
            "s_init": jnp.zeros(n_neurons, dtype=dtype),
            "stdp_state": jtfne.STDPState(
                W=jnp.asarray(W_base, dtype=dtype),
                trace_pre=jnp.zeros(n_neurons, dtype=dtype),
                trace_post=jnp.zeros(n_neurons, dtype=dtype),
            ),
            "stim_drive": jnp.asarray(stim_np, dtype=dtype),
            "noise": jnp.zeros((n_steps, n_neurons), dtype=dtype),
            "solver_config": jtfne.SolverConfig(method="euler", dt=dt_ms),
            "plasticity_config": jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012),
            "plasticity_scale": plasticity_scale,
            "exc_mask": exc_mask,
            "inh_mask": inh_mask,
            "a": jnp.full(n_neurons, 0.02, dtype=dtype),
            "b": jnp.full(n_neurons, 0.2, dtype=dtype),
            "c": jnp.full(n_neurons, -65.0, dtype=dtype),
            "d": jnp.full(n_neurons, 8.0, dtype=dtype),
        }
        (_, _, _, st), tr = jtfne.run_stdp_stream(
            **inp, chunk_size_ms=100.0, downsample_factor=1,
            std_u_dep=0.2, std_tau_rec_ms=200.0,
        )
        return st.W, int(np.sum(tr["spk"]))

    # (a) Non-stalled tracking at normal plasticity_scale.
    w32_n, spk32_n = _run(jnp.float32, 0.1)
    with jax.enable_x64():
        w64_n, spk64_n = _run(jnp.float64, 0.1)
    assert w32_n.dtype == jnp.float32 and w64_n.dtype == jnp.float64
    assert spk32_n > 0 and spk64_n > 0
    w32_n_np = np.asarray(w32_n, dtype=np.float64)
    w64_n_np = np.asarray(w64_n, dtype=np.float64)
    assert float(np.max(np.abs(w32_n_np - W_base))) > 0.0
    assert float(np.max(np.abs(w64_n_np - W_base))) > 0.0
    assert float(np.max(np.abs(w64_n_np - w32_n_np))) < 1e-4

    # (b) Explicit ULP stagnation in float32 while float64 still accumulates.
    W_base_f32_as_f64 = np.asarray(W_base.astype(np.float32), dtype=np.float64)
    tiny_scale = 1e-9
    w32_s, spk32_s = _run(jnp.float32, tiny_scale)
    with jax.enable_x64():
        w64_s, spk64_s = _run(jnp.float64, tiny_scale)
    assert spk32_s > 0 and spk64_s > 0
    dw32 = float(np.max(np.abs(np.asarray(w32_s, dtype=np.float64) - W_base_f32_as_f64)))
    dw64 = float(np.max(np.abs(np.asarray(w64_s, dtype=np.float64) - W_base)))
    assert dw32 == 0.0, f"Expected float32 ULP stall at scale={tiny_scale}, got dw32={dw32}"
    assert dw64 > 0.0, f"Expected float64 to accumulate at scale={tiny_scale}, got dw64={dw64}"
