"""Validation, phase-alignment, finiteness, and dtype guard tests for jaxfne.streaming."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne as jtfne
from jaxfne import streaming


def _build_inputs(n_neurons: int = 8, n_steps: int = 23, dt_ms: float = 0.5, seed: int = 11):
    _, exc_mask, inh_mask, W = jtfne.make_ei_cloud_network(n_neurons, seed=seed)
    rng = np.random.RandomState(seed)
    stim = jnp.asarray(rng.uniform(0.0, 6.0, size=(n_steps, n_neurons)), dtype=jnp.float32)
    noise = jnp.zeros((n_steps, n_neurons), dtype=jnp.float32)
    zeros = jnp.zeros(n_neurons, dtype=jnp.float32)
    return dict(
        v_init=jnp.full(n_neurons, -65.0, dtype=jnp.float32),
        u_init=zeros,
        s_init=zeros,
        stdp_state=jtfne.STDPState(W=jnp.asarray(W, dtype=jnp.float32), trace_pre=zeros, trace_post=zeros),
        stim_drive=stim,
        noise=noise,
        solver_config=jtfne.SolverConfig(method="euler", dt=dt_ms),
        plasticity_config=jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012),
        plasticity_scale=0.1,
        exc_mask=exc_mask,
        inh_mask=inh_mask,
        a=jnp.full(n_neurons, 0.02, dtype=jnp.float32),
        b=jnp.full(n_neurons, 0.2, dtype=jnp.float32),
        c=jnp.full(n_neurons, -65.0, dtype=jnp.float32),
        d=jnp.full(n_neurons, 8.0, dtype=jnp.float32),
    )


@pytest.mark.parametrize("bad_factor", [0, -1, -4, 1.5, True, False, "2", None])
def test_run_stdp_stream_rejects_invalid_downsample_factor(bad_factor):
    inp = _build_inputs(n_steps=10)
    with pytest.raises(ValueError, match="downsample_factor"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=bad_factor)


@pytest.mark.parametrize(
    "n_steps, chunk_size_ms, downsample_factor",
    [
        (23, 2.5, 4),          # chunk_steps=5, 5 % 4 != 0
        (17, 1.5, 5),          # chunk_steps=3, 3 % 5 != 0
        (11, 0.5, 4),          # chunk_steps=1, chunks without any sampled step
        (20, 3.5, np.int64(3)),  # numpy integer accepted, chunk_steps=7
    ],
)
def test_run_stdp_stream_downsample_matches_unchunked_phase(n_steps, chunk_size_ms, downsample_factor):
    inp_ref = _build_inputs(n_steps=n_steps, dt_ms=0.5)
    inp_chunked = _build_inputs(n_steps=n_steps, dt_ms=0.5)

    _, traj_ref = jtfne.run_stdp_stream(
        **inp_ref,
        chunk_size_ms=n_steps * 0.5,
        downsample_factor=1,
    )
    _, traj_chunked = jtfne.run_stdp_stream(
        **inp_chunked,
        chunk_size_ms=chunk_size_ms,
        downsample_factor=downsample_factor,
    )

    step = int(downsample_factor)
    np.testing.assert_allclose(traj_chunked["vm"], traj_ref["vm"][::step], atol=1e-4)
    np.testing.assert_array_equal(traj_chunked["spk"], traj_ref["spk"][::step])


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf"), float("-inf")])
def test_run_stdp_stream_rejects_nonpositive_or_nonfinite_dt(bad_dt):
    inp = _build_inputs(n_steps=10)
    inp["solver_config"] = jtfne.SolverConfig(method="euler", dt=bad_dt)
    with pytest.raises(ValueError, match="dt_ms"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


@pytest.mark.parametrize("bad_chunk_ms", [0.0, -5.0, float("nan"), float("inf"), float("-inf"), 1e-9])
def test_run_stdp_stream_rejects_invalid_chunk_size_ms(bad_chunk_ms):
    inp = _build_inputs(n_steps=10, dt_ms=0.5)
    with pytest.raises(ValueError, match="chunk_size_ms"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=bad_chunk_ms, downsample_factor=1)


@pytest.mark.parametrize("tau_name", ["tau_plus", "tau_minus"])
@pytest.mark.parametrize("bad_tau", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_run_stdp_stream_rejects_invalid_stdp_taus(tau_name, bad_tau):
    inp = _build_inputs(n_steps=10, dt_ms=0.5)
    cfg = jtfne.STDPPlasticityConfig(A_plus=0.01, A_minus=0.012)
    setattr(cfg, tau_name, bad_tau)
    inp["plasticity_config"] = cfg
    with pytest.raises(ValueError, match=tau_name):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


def test_run_stdp_stream_rejects_empty_stim_drive():
    inp = _build_inputs(n_steps=0, dt_ms=0.5)
    with pytest.raises(ValueError, match="at least 1 time step"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


@pytest.mark.parametrize("bad_noise_shape", [(5, 8), (15, 8), (10, 7)])
def test_run_stdp_stream_rejects_mismatched_noise_shape(bad_noise_shape):
    inp = _build_inputs(n_steps=10, dt_ms=0.5)
    inp["noise"] = jnp.zeros(bad_noise_shape, dtype=jnp.float32)
    with pytest.raises(ValueError, match="noise shape"):
        jtfne.run_stdp_stream(**inp, chunk_size_ms=5.0, downsample_factor=1)


@pytest.mark.parametrize("field, bad_val", [
    ("v_init", float("nan")),
    ("u_init", float("inf")),
    ("s_init", float("nan")),
])
def test_run_stdp_stream_finite_status_detects_nonfinite_state(field, bad_val):
    inp = _build_inputs(n_steps=6, dt_ms=0.5)
    inp["stim_drive"] = jnp.zeros_like(inp["stim_drive"])
    inp[field] = inp[field].at[0].set(bad_val)

    (_, _, _, final_state), traj = jtfne.run_stdp_stream(**inp, chunk_size_ms=3.0, downsample_factor=1)
    assert bool(jnp.all(jnp.isfinite(final_state.W))), "fixture requires finite W"
    assert traj["chunk_summaries"][0]["finite_status"] is False


@pytest.mark.parametrize(
    "state_idx, bad_val, std_active",
    [
        (3, float("nan"), False),  # trace_pre
        (4, float("inf"), False),  # trace_post
        (6, float("nan"), True),   # std x
    ],
)
def test_run_stdp_stream_finite_status_detects_nonfinite_traces_and_std_x(
    monkeypatch, state_idx, bad_val, std_active
):
    def _corrupt_step(state, *args, **kwargs):
        corrupted = list(state)
        corrupted[state_idx] = corrupted[state_idx].at[0].set(bad_val)
        return tuple(corrupted), (state[0], jnp.zeros_like(state[0], dtype=bool))

    monkeypatch.setattr(streaming, "simulate_stdp_euler_step", _corrupt_step)
    inp = _build_inputs(n_steps=4, dt_ms=0.5)
    inp["stim_drive"] = jnp.zeros_like(inp["stim_drive"])
    extra = dict(std_u_dep=0.2, std_tau_rec_ms=200.0) if std_active else {}
    (_, _, _, final_state), traj = jtfne.run_stdp_stream(
        **inp, chunk_size_ms=2.0, downsample_factor=1, **extra
    )
    assert bool(jnp.all(jnp.isfinite(final_state.W))), "fixture requires finite W"
    assert traj["chunk_summaries"][0]["finite_status"] is False


def test_run_stdp_stream_a_plus_a_minus_match_v_init_dtype(monkeypatch):
    seen_dtypes = []

    def _recording_step(state, inputs, *args, **kwargs):
        _, _, a_plus, a_minus = inputs
        seen_dtypes.append((a_plus.dtype, a_minus.dtype))
        return state, (state[0], jnp.zeros_like(state[0], dtype=bool))

    monkeypatch.setattr(streaming, "simulate_stdp_euler_step", _recording_step)
    inp = _build_inputs(n_steps=4, dt_ms=0.5)
    with jax.enable_x64():
        jtfne.run_stdp_stream(**inp, chunk_size_ms=2.0, downsample_factor=1)

    assert seen_dtypes, "expected step to be traced"
    for dt_plus, dt_minus in seen_dtypes:
        assert dt_plus == jnp.float32
        assert dt_minus == jnp.float32
