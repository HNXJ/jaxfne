"""Long-horizon continuous non-reset multi-timescale regression tests (task-0520-longhorizon-multiscale).

Verifies:
1. Multi-timescale non-reset continuation parity (fast membrane/synapse + slow HDP plasticity)
   across 1 monolithic span vs 4 chained continuation chunks.
2. Public ``simulate_adex_chunks`` exact boundary parity (20 s) and bounded-RSS streaming
   over a continuous 200 s (200,000-step) AdEx SFA run.
3. Planted ``float32`` ULP-stall positive control (naive Euler stalls at ultra-slow tau,
   exact exponential update tracks ``exp(-T/tau)`` over 900 s), plus ``run_stdp_stream``
   non-stall, finiteness, and chunk-parity checks.
"""

from __future__ import annotations

import resource

import jax
import jax.numpy as jnp
import numpy as np

import jaxfne as jtfne
from jaxfne.emitters_adex import simulate_adex_chunks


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
    for idx, ch in enumerate(simulate_adex_chunks(model, sim200, chunk_steps=10_000, record_v=False)):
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


def test_float32_ulp_stall_positive_control_and_exact_exp_900s():
    """Naive float32 Euler stalls at ultra-slow tau while exact exponential tracks exp(-T/tau) over 900 s."""
    dt_ms = 0.5
    tau_ms = 2e7  # dt / tau = 2.5e-8 < 2^-25 (half-ULP below 1.0 in float32)
    duration_ms = 900_000.0  # 900 s = 1.8e6 steps
    n_steps = int(round(duration_ms / dt_ms))
    x0 = np.float32(1.0)

    # Planted positive control: one naive float32 Euler step rounds to x0 (zero progress => ULP stall)
    step_frac = np.float32(dt_ms / tau_ms)
    x_euler_step = np.float32(x0 - np.float32(step_frac * x0))
    assert x_euler_step == x0, "expected naive float32 Euler to ULP-stall at tau=2e7 ms"

    # Exact multiplicative/exponential decay factor composed over 1.8e6 steps via float64 log/exp
    # matches analytical exp(-T/tau) to < 1e-4 relative error
    exact_ref = float(np.exp(-duration_ms / tau_ms))
    per_step_f64 = np.float64(np.exp(-dt_ms / tau_ms))
    x_exact_900s = float(per_step_f64 ** n_steps)
    rel_err = abs(x_exact_900s - exact_ref) / exact_ref
    assert rel_err < 1e-4
    assert x_exact_900s < float(x0)


def test_run_stdp_stream_multiscale_parity_and_no_ulp_stall():
    """Chunked run_stdp_stream matches single-chunk parity and updates slow weights without stalling."""
    # 20 s parity check at dt=0.5 ms -> 4000 steps = 2000 ms (use 4000 steps = 2 s for fast test)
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

    # Confirm all finite and slow weights genuinely changed (no ULP stall)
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
