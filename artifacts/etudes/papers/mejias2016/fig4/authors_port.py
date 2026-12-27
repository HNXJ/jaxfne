"""Plain NumPy transcription of the authors' Fig. 4 trial loop. Imports nothing from jaxfne.

Source: OpenSourceBrain/MejiasEtAl2016, Matlab/fig4/{a,b}/{main,parameters,trial}.m, commit
06ff50f06f152aec759bd04beb9afbc2984baa42. Unit order per area: L2/3 E, L2/3 I, L5/6 E, L5/6 I.
"""

import numpy as np

DT_S = 0.2e-3
TAU_S = np.array([0.006, 0.015, 0.030, 0.075])
SIGMA = np.array([0.3, 0.3, 0.45, 0.45])
J = np.array([[1.5, -3.25, 0.0, 0.0],
              [3.5, -2.5, 0.75, 0.0],
              [1.0, 0.0, 1.5, -3.25],
              [0.0, 0.0, 3.5, -2.5]])
S = 0.1
FB = np.array([S, 0.5, 1.0 - S, 0.5])  # V4 L5/6 E onto the four units of V1
FF = np.array([1.0, 0.0, 0.0, 0.0])    # V1 L2/3 E onto the four units of V4


def simulate(i_ext, n_trials, t_s, seed, gw=1.0, floor=None, j=J):
    """E rates of shape (steps, trials, area, layer); ``i_ext`` has shape (area, 4), ``j`` is the local weight matrix.

    ``floor`` is not in the authors' code: 0.0 clips the rates as the jaxfne kernel does (see checks/check_floor.py)."""
    rng = np.random.default_rng(seed)
    n = int(round(t_s / DT_S))
    a, b = DT_S / TAU_S, np.sqrt(DT_S * SIGMA ** 2 / TAU_S)
    r = 5.0 * (1.0 + np.tanh(2.0 * rng.standard_normal((n_trials, 2, 4))))
    out = np.empty((n, n_trials, 2, 2), dtype=np.float32)
    for k in range(n):
        out[k] = r[:, :, [0, 2]]
        x = i_ext + r @ j.T
        x[:, 0] += gw * FB * r[:, 1, 2:3]
        x[:, 1] += gw * FF * r[:, 0, 0:1]
        phi = np.where(np.abs(x) < 1e-9, 1.0, x / -np.expm1(-x))
        r = r + a * (phi - r) + b * rng.standard_normal(r.shape)
        if floor is not None:
            r = np.maximum(r, floor)
    return out
