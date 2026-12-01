"""Time -> grid step: on-grid times keep their own step under float error; readout windows are [t0, t1).

Opus review 2026-11-30 (D1): ``int(ms / dt)`` dropped a step whenever ``ms / dt`` came out just below an
integer (float32 ``dt_ms`` 0.1, or ``0.7 / 0.1`` in float64), so ``compute_readout`` with
``time_window_ms=(100, 200)`` on a float32 0.1 ms grid read steps 999-1998.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import jaxfne
from jaxfne._signals import Signals, _grid_step_index

F32_DT = float(np.float32(0.1))


@pytest.mark.parametrize("t_ms, dt_ms, step", [
    (0.7, 0.1, 7),          # float64: int(0.7 / 0.1) == 6
    (100.0, F32_DT, 1000),  # float32 dt: 100 / dt == 999.99998
    (500.0, F32_DT, 5000),
    (0.0, 0.1, 0),
    (0.75, 0.5, 2),         # off grid: next step
    (-1.0, 0.5, -2),
    (1000000.3, 1.0, 1000001),  # tolerance is capped: far off grid at large step counts still takes the next step
    (1.1, 0.1, 11),             # 1.1 / 0.1 == 11.000000000000002: plain ceil gave 12
])
def test_grid_step_index(t_ms, dt_ms, step):
    assert _grid_step_index(t_ms, dt_ms) == step


def _signals(n_steps=5000, n=3):
    t = jnp.arange(n_steps, dtype=jnp.float32) * jnp.float32(0.1)
    spikes = jnp.zeros((n_steps, n), dtype=bool).at[1000, 0].set(True).at[1999, 1].set(True)
    return Signals(time_ms=t, V_m=jnp.zeros((n_steps, n), dtype=jnp.float32), spikes=spikes,
                   sources=None, field=None, metadata={})


def test_readout_window_reads_its_own_steps_on_float32_grid():
    """Window (100, 200) ms on a float32 0.1 ms grid covers steps 1000-1999, both edge spikes included."""
    sig = _signals()
    assert sig.time_ms.dtype == jnp.float32
    model = jaxfne.construct(
        jaxfne.Configuration().runtime(duration_ms=500, dt_ms=0.1, seed=0)
        .column("V1", layers=["L4"], n=3).cell_types({"E": 1.0}).connectivity()
        .set_emitter(family="izhikevich").probes(["spikes", "V_m"]))
    res = model.compute_readout(sig, [jaxfne.ReadoutSpec(name="w", metric="spike_count",
                                                         time_window_ms=(100.0, 200.0))])
    assert res[0].status == "computed"
    assert res[0].value == 2.0
