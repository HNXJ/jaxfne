"""Geometry helper functions for jaxfne."""

from __future__ import annotations
import numbers
from typing import Tuple
import jax.numpy as jnp
import jax.random as jr
import numpy as np

# E/I split and uniform initial-weight range for the random cloud helper
# (relative scaffold values, not calibrated biology).
EXC_FRACTION = 0.7
W_INIT_MIN = 0.01
W_INIT_MAX = 0.1

def make_ei_cloud_network(n_neurons: int = 100, seed: int = 0) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Generates geometry and initial weights for a 100-neuron E-I cloud network.
    
    Returns:
        positions: (n_neurons, 3) positions inside a unit sphere.
        exc_mask: (n_neurons,) boolean mask for excitatory neurons.
        inh_mask: (n_neurons,) boolean mask for inhibitory neurons.
        W: (n_neurons, n_neurons) initial signed weight matrix W[post, pre] (W[dst, src]).
    """
    if isinstance(n_neurons, (bool, np.bool_)) or not isinstance(n_neurons, numbers.Integral) or int(n_neurons) <= 0:
        raise ValueError(f"n_neurons must be a positive integer, got {n_neurons!r}")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    n_neurons = int(n_neurons)
    seed = int(seed)

    key = jr.PRNGKey(seed)
    pos_key, w_key = jr.split(key)
    phi_key, costheta_key, u_key = jr.split(pos_key, 3)

    # Generate positions inside a unit sphere
    phi = jr.uniform(phi_key, (n_neurons,), minval=0.0, maxval=2 * jnp.pi)
    costheta = jr.uniform(costheta_key, (n_neurons,), minval=-1.0, maxval=1.0)
    u = jr.uniform(u_key, (n_neurons,), minval=0.0, maxval=1.0)
    
    theta = jnp.arccos(costheta)
    r = u ** (1.0 / 3.0)
    
    x = r * jnp.sin(theta) * jnp.cos(phi)
    y = r * jnp.sin(theta) * jnp.sin(phi)
    z = r * jnp.cos(theta)
    
    positions = jnp.stack([x, y, z], axis=1)
    
    # Excitatory/Inhibitory split (EXC_FRACTION of neurons excitatory)
    n_exc = (7 * n_neurons) // 10 if EXC_FRACTION == 0.7 else int(EXC_FRACTION * n_neurons)
    exc_mask = jnp.arange(n_neurons) < n_exc
    inh_mask = ~exc_mask
    
    # Generate initial weights W[post, pre]
    W = jr.uniform(w_key, (n_neurons, n_neurons), minval=W_INIT_MIN, maxval=W_INIT_MAX)
    
    # Apply signs based on presynaptic source type (pre-synaptic is column index j)
    W_signed = jnp.where(exc_mask[None, :], W, -W)
    
    # Enforce no autapses/self-connections
    W_signed = W_signed * (1.0 - jnp.eye(n_neurons))
    
    return positions, exc_mask, inh_mask, W_signed
