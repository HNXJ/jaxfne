"""STDP plasticity rules, state models, and analysis utilities."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
import jax
import jax.numpy as jnp
import numpy as np

from ._runtime_config import is_finite_real_scalar

@dataclass
class STDPPlasticityConfig:
    """Configuration class for STDP activity-dependent plasticity."""
    A_plus: float = 0.01
    A_minus: float = 0.012
    tau_plus: float = 20.0  # ms
    tau_minus: float = 20.0 # ms
    w_min: float = 0.0
    w_max: float = 1.5

    def __post_init__(self) -> None:
        for name in ("A_plus", "A_minus", "tau_plus", "tau_minus", "w_min", "w_max"):
            value = getattr(self, name)
            if not is_finite_real_scalar(value):
                raise ValueError(
                    f"STDPPlasticityConfig.{name} must be a finite real scalar; got {value!r}."
                )
        if float(self.tau_plus) <= 0.0:
            raise ValueError(
                f"STDPPlasticityConfig.tau_plus must be > 0; got {self.tau_plus!r}."
            )
        if float(self.tau_minus) <= 0.0:
            raise ValueError(
                f"STDPPlasticityConfig.tau_minus must be > 0; got {self.tau_minus!r}."
            )
        if float(self.w_min) > float(self.w_max):
            raise ValueError(
                f"STDPPlasticityConfig requires w_min <= w_max; "
                f"got w_min={self.w_min!r}, w_max={self.w_max!r}."
            )

@dataclass
class STDPState:
    """Container for the state variables of the STDP synapse model."""
    W: jnp.ndarray          # shape (n_neurons, n_neurons)
    trace_pre: jnp.ndarray   # shape (n_neurons,)
    trace_post: jnp.ndarray  # shape (n_neurons,)

def summarize_stdp_adaptation(W_before: np.ndarray, W_after: np.ndarray) -> Dict[str, Any]:
    """Computes synapse-by-synapse adaptation statistics.
    
    Args:
        W_before: Weight matrix before adaptation.
        W_after: Weight matrix after adaptation.
        
    Returns:
        dict: Summary metrics.
    """
    delta_W = W_after - W_before
    
    ltp_count = int(np.sum(delta_W > 1e-6))
    ltd_count = int(np.sum(delta_W < -1e-6))
    unchanged_count = int(np.sum(np.abs(delta_W) <= 1e-6))
    
    W_before_mean = float(np.mean(W_before))
    W_after_mean = float(np.mean(W_after))
    
    # Sparsity = fraction of zero weights
    W_after_sparsity = float(np.mean(np.abs(W_after) < 1e-9))
    
    delta_W_min = float(np.min(delta_W))
    delta_W_max = float(np.max(delta_W))
    
    finite_checks = bool(np.all(np.isfinite(W_after)))
    
    # Sign preservation check: W_before and W_after must have the same sign (excluding zeros)
    sign_preservation = bool(np.all(W_before * W_after >= -1e-9))
    
    return {
        "ltp_count": ltp_count,
        "ltd_count": ltd_count,
        "unchanged_count": unchanged_count,
        "W_before_mean": W_before_mean,
        "W_after_mean": W_after_mean,
        "W_after_sparsity": W_after_sparsity,
        "delta_W_min": delta_W_min,
        "delta_W_max": delta_W_max,
        "finite_checks": finite_checks,
        "sign_preservation": sign_preservation
    }



def stdp_weight_update(
    W: jax.Array,
    trace_pre: jax.Array,
    trace_post: jax.Array,
    spiked: jax.Array,
    exc_mask: jax.Array,
    A_plus: float,
    A_minus: float,
    plasticity_scale: float,
    w_min: float,
    w_max: float,
) -> jax.Array:
    """Shared STDP weight kernel (minor batch): LTP/LTD, E/I sign
    preservation, [w_min, w_max] clip, no self-connections. W[i, j] is
    pre-synaptic j to post-synaptic i. Both `update_stdp_weights_jax` and
    the streaming step call this; one implementation, one behavior."""
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(
            f"stdp_weight_update requires a square 2-D weight matrix W; got shape {W.shape}."
        )
    if not isinstance(w_min, jax.core.Tracer) and not isinstance(w_max, jax.core.Tracer):
        w_min_arr = np.asarray(w_min)
        w_max_arr = np.asarray(w_max)
        if (
            w_min_arr.ndim != 0
            or w_max_arr.ndim != 0
            or not np.issubdtype(w_min_arr.dtype, np.number)
            or np.issubdtype(w_min_arr.dtype, np.complexfloating)
            or not np.issubdtype(w_max_arr.dtype, np.number)
            or np.issubdtype(w_max_arr.dtype, np.complexfloating)
            or not np.isfinite(w_min_arr)
            or not np.isfinite(w_max_arr)
            or float(w_min_arr) > float(w_max_arr)
        ):
            raise ValueError(
                f"stdp_weight_update requires finite real w_min <= w_max; "
                f"got w_min={w_min!r}, w_max={w_max!r}."
            )
    post_spike = spiked[:, None]
    pre_spike = spiked[None, :]
    dW_ltp = post_spike * trace_pre[None, :] * A_plus
    dW_ltd = pre_spike * trace_post[:, None] * A_minus
    dW = plasticity_scale * (dW_ltp - dW_ltd)
    update_mask = exc_mask[None, :] & (~jnp.eye(W.shape[0], dtype=bool))
    W_next = W + jnp.where(update_mask, dW, 0.0)
    W_next = jnp.where(exc_mask[None, :], jnp.clip(W_next, w_min, w_max), W_next)
    W_next = jnp.where(jnp.eye(W.shape[0], dtype=bool), jnp.zeros((), dtype=W.dtype), W_next)
    return W_next


@jax.jit
def update_stdp_weights_jax(
    W: jax.Array,
    trace_pre: jax.Array,
    trace_post: jax.Array,
    spiked: jax.Array,
    exc_mask: jax.Array,
    A_plus: float,
    A_minus: float,
    plasticity_scale: float,
    w_min: float,
    w_max: float,
) -> jax.Array:
    """JAX-native plasticity weight update kernel (STDP).

    Parameters
    ----------
    W : jax.Array
        Synaptic weight matrix of shape (n_neurons, n_neurons).
    trace_pre : jax.Array
        Presynaptic traces of shape (n_neurons,).
    trace_post : jax.Array
        Postsynaptic traces of shape (n_neurons,).
    spiked : jax.Array
        Boolean spike indicator array of shape (n_neurons,).
    exc_mask : jax.Array
        Excitatory cell mask of shape (n_neurons,).
    A_plus, A_minus : float
        LTP and LTD rate parameters.
    plasticity_scale : float
        Global scaling factor.
    w_min, w_max : float
        Synaptic weight limits.

    Returns
    -------
    jax.Array
        Updated weight matrix of shape (n_neurons, n_neurons).
    """
    return stdp_weight_update(
        W, trace_pre, trace_post, spiked, exc_mask,
        A_plus, A_minus, plasticity_scale, w_min, w_max,
    )

