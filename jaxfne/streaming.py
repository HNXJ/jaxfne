"""Memory-safe chunked streaming simulation runner for jaxfne."""

from __future__ import annotations
from typing import Any, Dict, Tuple
import jax
import jax.numpy as jnp
import numpy as np
from .solvers import SolverConfig
from .plasticity import STDPPlasticityConfig, STDPState, stdp_weight_update

# Izhikevich 2003 regular-spiking dynamics
# (dv/dt = Q2*v^2 + LIN*v + BIAS - u + I, spike cutoff V_CUT_MV).
# a/b/c/d stay per-neuron arguments; the fixed coefficients below are the
# published RS values. SYN_TAU_MS matches the receptor-exponential
# synapse scale used for the post-synaptic current decay.
IZH_Q2 = 0.04
IZH_LIN = 5.0
IZH_BIAS = 140.0
V_SPIKE_CUT_MV = 30.0
SYN_TAU_MS = 5.0

def simulate_stdp_euler_step(
    state: Tuple[jnp.ndarray, ...],
    inputs: Tuple[float, float, float, float],
    a: jnp.ndarray,
    b: jnp.ndarray,
    c: jnp.ndarray,
    d: jnp.ndarray,
    exc_mask: jnp.ndarray,
    inh_mask: jnp.ndarray,
    dt_ms: float,
    plasticity_scale: float,
    w_min: float,
    w_max: float,
    tau_plus: float,
    tau_minus: float,
    std_u_dep: float = 0.0,
    std_tau_rec_ms: float = 200.0,
) -> Tuple[Tuple[jnp.ndarray, ...], Tuple[jnp.ndarray, jnp.ndarray]]:
    """Single ODE Euler step for Izhikevich neurons and STDP trace/weight updates.

    Accepts either the legacy 6-tuple state ``(v, u, s, trace_pre, trace_post, W)``
    or a 7-tuple state ``(v, u, s, trace_pre, trace_post, W, x)`` to enable
    Tsodyks-Markram short-term depression on presynaptic resource ``x``.
    """
    if len(state) == 7:
        v, u, s, trace_pre, trace_post, W, x = state
        has_std = True
    elif len(state) == 6:
        if float(std_u_dep) != 0.0:
            raise ValueError(
                f"std_u_dep={std_u_dep} requires a 7-tuple state including presynaptic resource x."
            )
        v, u, s, trace_pre, trace_post, W = state
        has_std = False
    else:
        raise ValueError(f"Expected 6- or 7-tuple state, got length {len(state)}.")
    stim_val, noise_val, A_plus, A_minus = inputs
    
    # ODE Euler solver updates for Izhikevich state variables
    I_drive = stim_val + noise_val + s
    dv = IZH_Q2 * v * v + IZH_LIN * v + IZH_BIAS - u + I_drive
    v_next = v + dt_ms * dv
    
    du = a * (b * v - u)
    u_next = u + dt_ms * du
    
    # Spike detection & reset
    spiked = v_next >= V_SPIKE_CUT_MV
    v_next = jnp.where(spiked, c, v_next)
    u_next = jnp.where(spiked, u_next + d, u_next)
    spiked_f = spiked.astype(v.dtype)
    
    # Post-synaptic current decay (with optional Tsodyks-Markram STD resource x)
    if has_std:
        eff_spike = spiked_f * x
        s_next = s * (1.0 - dt_ms / SYN_TAU_MS) + jnp.dot(W, eff_spike)
        x_post = jnp.where(spiked, x * (1.0 - std_u_dep), x)
        rec_decay = jnp.exp(jnp.asarray(-dt_ms / std_tau_rec_ms, dtype=x.dtype))
        x_next = 1.0 - (1.0 - x_post) * rec_decay
    else:
        s_next = s * (1.0 - dt_ms / SYN_TAU_MS) + jnp.dot(W, spiked_f)
    
    # STDP continuous decay
    trace_pre_next = trace_pre * (1.0 - dt_ms / tau_plus) + spiked_f
    trace_post_next = trace_post * (1.0 - dt_ms / tau_minus) + spiked_f
    
    # Shared STDP weight kernel (see plasticity.stdp_weight_update). Presynaptic columns flagged in
    # inh_mask are frozen even where exc_mask also flags them; complementary masks change nothing.
    W_next = stdp_weight_update(
        W, trace_pre, trace_post, spiked, exc_mask & ~inh_mask,
        A_plus, A_minus, plasticity_scale, w_min, w_max,
    )
    
    if has_std:
        return (v_next, u_next, s_next, trace_pre_next, trace_post_next, W_next, x_next), (v_next, spiked)
    return (v_next, u_next, s_next, trace_pre_next, trace_post_next, W_next), (v_next, spiked)

def run_stdp_stream(
    v_init: jnp.ndarray,
    u_init: jnp.ndarray,
    s_init: jnp.ndarray,
    stdp_state: STDPState,
    stim_drive: jnp.ndarray,
    noise: jnp.ndarray,
    solver_config: SolverConfig,
    plasticity_config: STDPPlasticityConfig,
    plasticity_scale: float,
    exc_mask: jnp.ndarray,
    inh_mask: jnp.ndarray,
    a: jnp.ndarray,
    b: jnp.ndarray,
    c: jnp.ndarray,
    d: jnp.ndarray,
    chunk_size_ms: float = 10000.0,
    downsample_factor: int = 10,
    std_u_dep: float = 0.0,
    std_tau_rec_ms: float = 200.0,
    std_x_init: jnp.ndarray | None = None,
) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, STDPState], Dict[str, Any]]:
    """Runs simulation in a chunked, streaming fashion to avoid memory explosion.

    STDP updates the outgoing weights (columns of ``W``) of presynaptic neurons in ``exc_mask`` that
    are not in ``inh_mask``; the outgoing weights of every ``inh_mask`` neuron stay fixed.

    Optional Tsodyks-Markram short-term depression (STD) is enabled when ``std_u_dep > 0.0`` or
    ``std_x_init is not None``. When inactive, the legacy computation is preserved bitwise.

    Returns:
        tuple: (v_final, u_final, s_final, final_stdp_state)
        dict: traj_dict containing downsampled trajectories, chunk statistics, and (when STD is
            active) ``std_x_final`` plus ``std_x_mean`` in each chunk summary.
    """
    dt_ms = solver_config.dt
    if not np.isfinite(dt_ms) or dt_ms <= 0.0:
        raise ValueError(f"dt_ms={dt_ms} must be finite and > 0.0.")
    if dt_ms > SYN_TAU_MS:
        raise ValueError(
            f"dt_ms={dt_ms} exceeds SYN_TAU_MS={SYN_TAU_MS} (minor batch): "
            "the synaptic decay factor (1 - dt/tau) would go negative."
        )
    for name in ("tau_plus", "tau_minus"):
        tau = float(getattr(plasticity_config, name))
        if not np.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"{name}={tau} must be finite and > 0.0.")
        if dt_ms > tau:
            raise ValueError(
                f"dt_ms={dt_ms} exceeds {name}={tau}: the STDP trace decay factor "
                "(1 - dt/tau) would go negative."
            )
    if (
        not isinstance(downsample_factor, (int, np.integer))
        or isinstance(downsample_factor, bool)
        or downsample_factor < 1
    ):
        raise ValueError(
            f"downsample_factor={downsample_factor!r} must be a positive integer."
        )
    downsample_factor_i = int(downsample_factor)
    chunk_size_ms_f = float(chunk_size_ms)
    if not np.isfinite(chunk_size_ms_f) or chunk_size_ms_f <= 0.0:
        raise ValueError(f"chunk_size_ms={chunk_size_ms} must be finite and > 0.0.")
    std_u_dep_f = float(std_u_dep)
    if not np.isfinite(std_u_dep_f) or std_u_dep_f < 0.0 or std_u_dep_f >= 1.0:
        raise ValueError(
            f"std_u_dep={std_u_dep} must be finite and in [0.0, 1.0)."
        )
    std_active = (std_u_dep_f > 0.0) or (std_x_init is not None)
    std_tau_rec_f = float(std_tau_rec_ms)
    if std_active and (not np.isfinite(std_tau_rec_f) or std_tau_rec_f <= 0.0):
        raise ValueError(
            f"std_tau_rec_ms={std_tau_rec_ms} must be finite and > 0.0 when STD is active."
        )
    if std_x_init is not None:
        std_x_np = np.asarray(std_x_init)
        if std_x_np.ndim != 1 or std_x_np.shape != (v_init.shape[0],):
            raise ValueError(
                f"std_x_init must be 1D with shape ({v_init.shape[0]},), got shape {std_x_np.shape}."
            )
        if not np.all(np.isfinite(std_x_np)) or np.any(std_x_np < 0.0) or np.any(std_x_np > 1.0):
            raise ValueError("std_x_init values must all be finite and in [0.0, 1.0].")
        x: jnp.ndarray | None = jnp.asarray(std_x_init, dtype=v_init.dtype)
    elif std_active:
        x = jnp.ones((v_init.shape[0],), dtype=v_init.dtype)
    else:
        x = None

    total_steps = stim_drive.shape[0]
    if total_steps < 1:
        raise ValueError(
            f"stim_drive must have at least 1 time step, got shape {stim_drive.shape}."
        )
    if noise.shape != stim_drive.shape:
        raise ValueError(
            f"noise shape {noise.shape} must match stim_drive shape {stim_drive.shape}."
        )
    from ._signals import _grid_step_index

    chunk_steps = _grid_step_index(chunk_size_ms_f, dt_ms)
    if chunk_steps < 1:
        raise ValueError(
            f"chunk_size_ms={chunk_size_ms} maps to {chunk_steps} steps at dt_ms={dt_ms}; must be >= 1."
        )
    n_chunks = int(np.ceil(total_steps / chunk_steps))
    
    v, u, s = v_init, u_init, s_init
    trace_pre = stdp_state.trace_pre
    trace_post = stdp_state.trace_post
    W = stdp_state.W
    
    vm_collected = []
    spk_collected = []
    chunk_summaries = []

    # Hoisted out of the per-chunk loop: previously this @jax.jit closure was
    # redefined as a fresh function object on every chunk_idx iteration, which
    # defeats jax.jit's identity-based cache and forces a recompile per chunk
    # even when consecutive chunks share the same input shape. Defining it once
    # (closing only over the loop-invariant a/b/c/d/masks/dt_ms/plasticity
    # constants) lets JAX cache by trace signature: same chunk_steps shape
    # across chunks -> one compile, reused; only the final (possibly shorter)
    # chunk triggers a second compile for its own shape.
    @jax.jit
    def run_chunk_scan(st, ip):
        """Documented public function `run_chunk_scan`."""
        def step_wrapper(state, inputs):
            """Documented public function `step_wrapper`."""
            return simulate_stdp_euler_step(
                state, inputs, a, b, c, d, exc_mask, inh_mask, dt_ms,
                plasticity_scale, plasticity_config.w_min, plasticity_config.w_max,
                plasticity_config.tau_plus, plasticity_config.tau_minus,
                std_u_dep=std_u_dep_f, std_tau_rec_ms=std_tau_rec_f,
            )
        return jax.lax.scan(step_wrapper, st, ip)

    for chunk_idx in range(n_chunks):
        start_step = chunk_idx * chunk_steps
        end_step = min(start_step + chunk_steps, total_steps)
        n_steps_curr = end_step - start_step
        if n_steps_curr <= 0:
            break

        stim_chunk = stim_drive[start_step:end_step]
        noise_chunk = noise[start_step:end_step]

        # Prepare inputs for scan
        inputs_in = (
            stim_chunk,
            noise_chunk,
            jnp.full((n_steps_curr,), plasticity_config.A_plus, dtype=v_init.dtype),
            jnp.full((n_steps_curr,), plasticity_config.A_minus, dtype=v_init.dtype),
        )

        if std_active:
            state_init: Tuple[jnp.ndarray, ...] = (v, u, s, trace_pre, trace_post, W, x)  # type: ignore[assignment]
            state_final, (vm_traj, spk_traj) = run_chunk_scan(state_init, inputs_in)
            v, u, s, trace_pre, trace_post, W, x = state_final
        else:
            state_init = (v, u, s, trace_pre, trace_post, W)
            state_final, (vm_traj, spk_traj) = run_chunk_scan(state_init, inputs_in)
            v, u, s, trace_pre, trace_post, W = state_final
        
        # Compute chunk summaries (strictly finite checks)
        chunk_spk_rate = float(jnp.mean(spk_traj) * 1000.0 / dt_ms)
        chunk_w_mean = float(jnp.mean(W))
        all_finite = (
            jnp.all(jnp.isfinite(W))
            & jnp.all(jnp.isfinite(v))
            & jnp.all(jnp.isfinite(u))
            & jnp.all(jnp.isfinite(s))
            & jnp.all(jnp.isfinite(trace_pre))
            & jnp.all(jnp.isfinite(trace_post))
        )
        if std_active:
            all_finite = all_finite & jnp.all(jnp.isfinite(x))
        summary = {
            "chunk_index": chunk_idx,
            "mean_firing_rate_hz": chunk_spk_rate,
            "mean_weight": chunk_w_mean,
            "finite_status": bool(all_finite),
        }
        if std_active:
            summary["std_x_mean"] = float(jnp.mean(x))
        chunk_summaries.append(summary)
        
        # Collect downsampled trajectories aligned to the global step index
        offset = (-start_step) % downsample_factor_i
        vm_collected.append(np.array(vm_traj[offset::downsample_factor_i]))
        spk_collected.append(np.array(spk_traj[offset::downsample_factor_i]))
        
    final_state = STDPState(W=W, trace_pre=trace_pre, trace_post=trace_post)
    
    trajectories: Dict[str, Any] = {
        "vm": np.concatenate(vm_collected, axis=0),
        "spk": np.concatenate(spk_collected, axis=0),
        "chunk_summaries": chunk_summaries
    }
    if std_active:
        trajectories["std_x_final"] = np.array(x)
    
    return (v, u, s, final_state), trajectories
