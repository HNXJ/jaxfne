"""Checks of ladder.py on counts and couplings whose answer is known."""
import numpy as np
import pytest

import ladder

DESIGN = {"args": {"b": 3, "d": 2, "a0": 0.1, "al": 0.9, "rho": 0.6, "re": 4.0, "ri": 8.0, "gi_e": 9.0, "gi_i": 9.0},
          "r_star": 1.8, "Ge_E": 7.0, "Ge_I": 7.5, "slopes_E": [14.0, -9.0], "slopes_I": [12.0, -7.0]}
CELLS = {"E": {"recurrent": 14.0, "inhibition": -9.0, "f0": 0.8}, "I": {"recurrent": 12.0, "inhibition": -7.0, "f0": 0.7}}


def test_contrasts_are_an_orthonormal_basis():
    basis = np.concatenate([ladder.contrasts(np.eye(27), 3, 3, lev) for lev in range(4)])
    np.testing.assert_allclose(basis @ basis.T, np.eye(27), atol=1e-12)


def test_independent_poisson_counts_give_one_at_every_level():
    c = np.random.default_rng(0).poisson(3.0, (16, 200_000))
    F, dof = ladder.measured(c, 2, 4, 2.0, 20.0)
    assert np.all(np.abs(F - 1) < 5 * np.sqrt(2 / dof)), F


@pytest.mark.parametrize("lev", [0, 1, 2])
def test_variance_added_at_one_level_appears_there_alone(lev):
    rng = np.random.default_rng(lev)
    H = ladder.contrasts(np.eye(9), 3, 2, lev)
    c = 100 + 5 * rng.standard_normal((9, 50_000)) + H.T @ (20 * rng.standard_normal((H.shape[0], 50_000)))
    F, _ = ladder.measured(c, 3, 2, 1.0, 1.0)
    want = np.full(3, 0.25)
    want[lev] = 4.25
    np.testing.assert_allclose(F, want, rtol=0.05)


def test_prediction_against_a_direct_solution_of_the_whole_network():
    """Every module written out: the covariance of the full linear system projected on the contrasts."""
    des = ladder.at_point(DESIGN, CELLS, (3.6, 8.4))
    b, d, n = 3, 2, 9
    for shuffled in (False, True):
        a, c = ladder.couplings(des, 0.7, shuffled)
        W = np.zeros((2 * n, 2 * n))
        for i in range(n):
            for j in range(n):
                h = 0 if i == j else 1 if i // b == j // b else 2
                count = 1 if h == 0 else (b - 1) * b ** (h - 1)
                W[i, j], W[n + i, j] = a[h] / count, c[h] / count
            W[i, n + i], W[n + i, n + i] = -des["B"], -des["D"]
        M = np.linalg.inv(np.eye(2 * n) - W)
        noise = np.diag(np.repeat([0.8 * 3.6 / ladder.N_E, 0.7 * 8.4 / ladder.N_I], n))
        cov = (M @ noise @ M.T)[:n, :n] / (3.6 / ladder.N_E)
        want = [np.diag(H @ cov @ H.T).mean() for H in (ladder.contrasts(np.eye(n), b, d, lev) for lev in range(d + 1))]
        np.testing.assert_allclose(ladder.predicted(des, 0.7, shuffled), want, rtol=1e-10)


def test_long_windows_reach_the_zero_frequency_value():
    des = ladder.at_point(DESIGN, CELLS)
    np.testing.assert_allclose(ladder.predicted(des, 0.5, window_ms=5000.0), ladder.predicted(des, 0.5), rtol=0.03)
