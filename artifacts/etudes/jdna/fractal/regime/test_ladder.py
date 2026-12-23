"""Checks of ladder.py on counts and couplings whose answer is known."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import evaluate  # noqa: E402
import evaluate_response  # noqa: E402
import insitu_slope  # noqa: E402
import ladder  # noqa: E402
import level_response  # noqa: E402
import private_noise  # noqa: E402
import sources  # noqa: E402

DESIGN = {"args": {"b": 3, "d": 2, "a0": 0.1, "al": 0.9, "rho": 0.6, "re": 4.0, "ri": 8.0, "gi_e": 9.0, "gi_i": 9.0},
          "r_star": 1.8, "Ge_E": 7.0, "Ge_I": 7.5, "slopes_E": [14.0, -9.0], "slopes_I": [12.0, -7.0]}
CELLS = {"E": {"external": 14.0, "recurrent": 14.0, "inhibition": -9.0, "f0": 0.8}, "I": {"recurrent": 12.0, "inhibition": -7.0, "f0": 0.7}}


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
        # the driven module is number 4: 3 and 5 are its siblings, the other six are one level further away
        np.testing.assert_allclose(ladder.response(des, 0.7, shuffled), M[[4, 3, 0], 4], rtol=1e-10)


def test_at_the_critical_ratio_the_response_stays_in_the_driven_module():
    des = ladder.at_point(DESIGN, CELLS)
    des["r_star"] = (1 + des["D"]) / des["B"]
    chi = (1 + des["D"]) / ladder.dets(des, 1.0)
    np.testing.assert_allclose(chi, chi[0], rtol=1e-12)
    np.testing.assert_allclose(ladder.response(des, 1.0), [chi[0], 0, 0], atol=1e-12)
    assert ladder.response(des, 0.5)[1] > 0.1 and ladder.response(des, 2.0)[1] < -0.1


@pytest.mark.parametrize("b,d", [(2, 4), (3, 3)])
def test_a_stimulus_pattern_lives_on_one_level(b, d):
    rng = np.random.default_rng(1)
    for lev in range(d + 1):
        s = level_response.pattern(b, d, lev, rng)
        power = [float((ladder.contrasts(s[:, None], b, d, q) ** 2).sum()) for q in range(d + 1)]
        np.testing.assert_allclose(power, np.where(np.arange(d + 1) == lev, s @ s, 0.0), atol=1e-12)
        assert s @ s == (b**d if lev == d or b == 2 else 2 * b ** (d - 1))


def test_level_patterns_of_the_whole_network_are_amplified_by_chi():
    """Every module written out: a pattern of level ``l`` comes back multiplied by ``chi_l``, and ``project`` reads it."""
    des = ladder.at_point(DESIGN, CELLS, (3.6, 8.4))
    b, d, n = 3, 2, 9
    rng = np.random.default_rng(2)
    for ratio, shuffled in ((0.5, False), (2.0, False), (0.5, True)):
        a, c = ladder.couplings(des, ratio, shuffled)
        h = np.array([[0 if i == j else 1 if i // b == j // b else 2 for j in range(n)] for i in range(n)])
        count = np.array([1, 2, 6])
        eye = np.eye(n)
        M = np.linalg.inv(np.block([[eye - (a / count)[h], des["B"] * eye], [-(c / count)[h], (1 + des["D"]) * eye]]))
        for lev, chi in enumerate(ladder.amplification(des, ratio, shuffled)):
            s = level_response.pattern(b, d, lev, rng)
            x = 0.05 * M[:n, :n] @ s
            np.testing.assert_allclose(x, 0.05 * chi * s, atol=1e-12)
            assert level_response.project(100 * (1 + x), 100 * (1 - x), s) == pytest.approx(0.05 * chi)


def test_long_windows_reach_the_zero_frequency_value():
    des = ladder.at_point(DESIGN, CELLS)
    np.testing.assert_allclose(ladder.predicted(des, 0.5, window_ms=5000.0), ladder.predicted(des, 0.5), rtol=0.03)


def test_slopes_in_the_network_scale_every_input_of_the_cell():
    """With both ratios at ``k`` the couplings are ``k`` times those of unconnected cells, inhibition included."""
    one, k = ladder.at_point(DESIGN, CELLS), ladder.at_point(DESIGN, CELLS, None, (1.3, 0.8))
    want = ladder.level_lambda(one, 0.7, 1, 0.0)[0] * np.array([[1.3], [0.8]])
    np.testing.assert_allclose(ladder.level_lambda(k, 0.7, 1, 0.0)[0], want, rtol=1e-12)


def test_halves_leave_the_drive_of_every_module_and_type_unchanged():
    s = insitu_slope.halves((80, 20), 9, np.random.default_rng(0))
    assert s.shape == (9, 100) and set(np.unique(s)) == {-1.0, 1.0}
    assert (s[:, :80].sum(1) == 0).all() and (s[:, 80:].sum(1) == 0).all()
    assert not np.array_equal(s[0], s[1])
    with pytest.raises(ValueError, match="odd"):
        insitu_slope.halves((81, 20), 9, np.random.default_rng(0))


CASES = ((0.5, False), (1.0, False), (2.0, False), (0.5, True))


def _rows(design, case, noise, rng, k=(1.25, 1.1)):
    """Three seeds of a network that obeys the theory with slope ratios ``k``."""
    rows = []
    for seed in (7, 8, 9):
        r, q = evaluate_response.prediction(design, CELLS, (4.0, 8.0), case, 0.004, k)
        r1, q1 = evaluate_response.prediction(design, CELLS, (4.0, 8.0), case, 0.004)
        rows.append({"seed": seed, "rates": [4.0, 8.0], "response": r * np.exp(noise * rng.standard_normal(r.size)), "se": noise * r,
                     "i_over_e": q + 0.2 * noise * rng.standard_normal(r.size), "network": r, "network_i_over_e": q, "unconnected": r1, "unconnected_i_over_e": q1})
    return rows


def test_response_criteria_pass_on_the_theory_and_fail_on_its_rivals():
    des = ladder.at_point(DESIGN, CELLS, None, (1.25, 1.1))
    design = {**DESIGN, "r_star": (1 + des["D"]) / des["B"]}
    des["r_star"] = design["r_star"]
    rng = np.random.default_rng(0)
    data = {c: _rows(design, c, 0.02, rng) for c in CASES}
    fano = {c: ladder.predicted(des, *c) for c in CASES}
    names = ("S1", "S2", "S3", "S4", "S5", "S6")

    def verdicts(rows, f=fano, seeds=(7, 8, 9), cases=CASES):
        res = evaluate_response.evaluate(rows, seeds, cases, f)
        return {k for k in names if res[k]["pass"]}

    assert verdicts(data) == set(names)
    assert verdicts(data, seeds=(7, 8, 9, 10)) == set() and verdicts(data, cases=(*CASES, (3.0, False))) == set()
    flat = {c: [{**r, "response": np.full(3, 0.07)} for r in rows] for c, rows in data.items()}
    assert verdicts(flat) == {"S3", "S6"}
    alone = {c: [{**r, "response": r["unconnected"]} for r in rows] for c, rows in data.items()}
    assert not {"S2", "S4"} & verdicts(alone)
    off = {c: [{**r, "i_over_e": 1.2 * r["i_over_e"]} for r in rows] for c, rows in data.items()}
    assert verdicts(off) == set(names) - {"S6"}
    assert "S5" not in verdicts(data, {c: v[::-1] for c, v in fano.items()})


def test_the_two_source_theory_agrees_with_the_ladder_and_with_simulated_counts(tmp_path):
    des = ladder.at_point(DESIGN, CELLS, (3.6, 8.4))
    for shuffled in (False, True):
        P = sources.theory(des, 0.7, shuffled, 200.0)
        np.testing.assert_allclose(P[:, 0], ladder.predicted(des, 0.7, shuffled, 200.0), rtol=1e-10)
        # windows of 20 and 40 s, extrapolated to an endless one: the zero-frequency matrix of each level
        endless = 2 * sources.theory(des, 0.7, shuffled, 4e4) - sources.theory(des, 0.7, shuffled, 2e4)
        for lev, got in enumerate(endless):
            M = np.linalg.inv(np.eye(2) - ladder.level_lambda(des, 0.7, lev, 0.0, shuffled)[0].real)
            C = M @ np.diag([0.8 * 3.6 / ladder.N_E, 0.7 * 8.4 / ladder.N_I]) @ M.T
            want = C[0, 0] * ladder.N_E / 3.6, C[1, 1] * ladder.N_I / 8.4, C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
            np.testing.assert_allclose(got, want, rtol=5e-3)
    # independent Poisson counts of two types, then the same with a shared part
    rng = np.random.default_rng(3)
    for shared, F, corr in ((0.0, (1.0, 1.0), 0.0), (2.0, (1.0, 1.0), 2 / np.sqrt(8 * 6))):
        c = np.stack([rng.poisson(8.0 - shared, (9, 40_000)), rng.poisson(6.0 - shared, (9, 40_000))], 1) + rng.poisson(shared, (9, 1, 40_000))
        np.savez(tmp_path / "x_s1.npz", counts=c, meta='{"bin_ms": 2.0}')
        S, rates = sources.moments([tmp_path / "x_s1.npz"], 3, 2, 2.0)
        np.testing.assert_allclose(S, np.tile([*F, corr], (3, 1)), atol=0.03)
        np.testing.assert_allclose(rates, [8.0 / 800 / 2e-3, 6.0 / 200 / 2e-3], rtol=0.01)


def test_private_noise_gives_back_the_sources_of_a_linear_network():
    """Cells written out: random wiring with the genome's weight spread, a source of known size in every cell, and a fluctuation common to all."""
    rng = np.random.default_rng(5)
    N, r, f = (400, 200), np.array([4.0, 8.0]), (0.6, 0.4)
    slope = {"EE": 1.5, "EI": -3.0, "IE": 1.2, "II": -3.5}
    edge = {"E": slice(0, N[0]), "I": slice(N[0], sum(N))}
    W = np.zeros((sum(N), sum(N)))
    for name, s in slope.items():  # name: target, source
        post, pre = edge[name[0]], edge[name[1]]
        for i in range(post.start, post.stop):
            j = pre.start + rng.integers(0, pre.stop - pre.start, 40)
            np.add.at(W[i], j, s * (1 + rng.uniform(-0.5, 0.5, 40)) / 40)
    rate = np.repeat(r, N)
    W = W * rate[:, None] / rate  # relative changes to counts
    mean = rate * 0.5
    M = np.linalg.inv(np.eye(sum(N)) - W)
    noise = rng.standard_normal((1500, sum(N))) * np.sqrt(np.repeat(f, N) * mean) + 0.2 * rng.standard_normal((1500, 1)) * mean
    x = mean + noise @ M.T
    priv, _, raw = private_noise.private_fano([np.stack([x[:, edge[q]]] * 2, 1) for q in "EI"])
    cells = {"E": {"inhibition": slope["EI"], "recurrent": slope["EE"]}, "I": {"inhibition": slope["II"], "recurrent": slope["IE"]}}
    row = {"k_IE": 40, "k_EE": [40], "k_II": 40, "k_EI_from_E": [40], "recurrent_share_E": 1.0, "recurrent_share_I": 1.0}
    got = private_noise.source(priv, private_noise.gains(cells, row, (1.0, 1.0), r))
    np.testing.assert_allclose(got, f, rtol=0.03)
    assert priv[0] > 1.1 * f[0] and raw[0] > priv[0] and priv[1] > 1.1 * f[1]  # neither step is idle


def test_the_stored_sources_follow_from_the_stored_counts():
    here = Path(__file__).parent / "data"
    for d, rows in json.loads((here / "private_noise.json").read_text()).items():
        design, cells = (json.loads((here / f"{x}_{d}.json").read_text()) for x in ("design", "cells"))
        for v in rows:
            row = next(q for q in design["rows"] if q["ratio_over_r_star"] == float(v["genome"].split("_")[1][1:]))
            k = json.loads((here / f"in_network_{d}" / f"{v['genome']}.json").read_text())["ratio"]
            P = private_noise.gains(cells, row, k, v["rates_hz"])
            np.testing.assert_allclose([P[x] for x in ("EI", "EE", "II", "IE")], [v["P"][x] for x in ("EI", "EE", "II", "IE")], rtol=1e-9)
            np.testing.assert_allclose(private_noise.source(v["F_private"], P), [v["f_E"], v["f_I"]], rtol=1e-9)


UNEVEN = {"E": {"external": 16.0, "recurrent": 15.4, "inhibition": -9.0, "f0": 0.8}, "I": {"recurrent": 10.8, "inhibition": -7.0, "f0": 0.7}}


def test_gains_and_level_responses_worked_out_by_hand():
    """Rates 3.6 and 8.4 Hz where the design wants 4 and 8; slopes in the network 1.25 and 1.1 times those of unconnected cells."""
    des = ladder.at_point(DESIGN, UNEVEN, (3.6, 8.4), (1.25, 1.1))
    # E to E: 1.25 * 15.4/14 * 3.6/4; E to inhibitory: 1.1 * 10.8/12 * 8.4/8; B: 1.25 * 3.6/8.4 * 9; D: 1.1 * 7
    np.testing.assert_allclose([des["gain_a"], des["gain_c"], des["B"], des["D"]], [1.2375, 1.0395, 4.8214286, 7.7], rtol=1e-7)
    # shares .1 at home, .9 * (.625, .375) of the long-range part at distance 1 and 2; E to inhibitory .5 * 1.8 of that
    near, far = 0.5625, 0.3375
    A = 1.2375 * np.array([0.1 - near / 2, 0.1 + near - far / 2, 1.0])
    C = 1.0395 * 0.9 * np.array([-near / 2, near - far / 2, 0.9])
    want = 0.004 * 1.25 * 16.0 * 8.7 / ((1 - A) * 8.7 + 4.8214286 * C)
    got, inhibitory = evaluate_response.prediction(DESIGN, UNEVEN, (3.6, 8.4), (0.5, False), 0.004, (1.25, 1.1))
    np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_allclose(inhibitory, C / 8.7, rtol=1e-6)


def test_runs_are_read_by_level_and_scored_with_their_own_rates(tmp_path):
    level = np.array([2, 0, 1, 0, 1, 2])
    x = np.array([[0.30, 0.06], [0.10, -0.01], [0.20, 0.02], [0.12, -0.03], [0.22, 0.04], [0.34, 0.10]])
    meta = {"genome": {"name": "ladder_q0.5", "seed": 7, "d": 2}, "gain": 0.004, "rates_hz": [3.6, 8.4]}
    np.savez(tmp_path / "ladder_q0.5_s7.npz", level=level, response=x, meta=json.dumps(meta))
    k = {"ladder_q0.5": (1.25, 1.1)}
    (row,) = evaluate_response.load(DESIGN, UNEVEN, [tmp_path / "ladder_q0.5_s7.npz"], k)[(0.5, False)]
    np.testing.assert_allclose(row["response"], [0.11, 0.21, 0.32])
    np.testing.assert_allclose(row["i_over_e"], np.array([-0.02 / 0.11, 0.03 / 0.21, 0.08 / 0.32]) * 8.4 / 3.6)
    np.testing.assert_allclose(row["se"], [0.01, 0.01, 0.02])
    np.testing.assert_allclose(row["network"], evaluate_response.prediction(DESIGN, UNEVEN, (3.6, 8.4), (0.5, False), 0.004, (1.25, 1.1))[0])
    np.testing.assert_allclose(row["unconnected"], evaluate_response.prediction(DESIGN, UNEVEN, (3.6, 8.4), (0.5, False), 0.004)[0])
    (other,) = evaluate_response.load(DESIGN, UNEVEN, [tmp_path / "ladder_q0.5_s7.npz"], k, {"ladder_q0.5": (4.0, 8.0)})[(0.5, False)]
    np.testing.assert_allclose(other["network"], evaluate_response.prediction(DESIGN, UNEVEN, (4.0, 8.0), (0.5, False), 0.004, (1.25, 1.1))[0])
    np.testing.assert_allclose(other["i_over_e"], row["i_over_e"])


def test_size_criterion_uses_the_levels_with_a_determinant_of_at_least_three(tmp_path):
    """Counts of independent Poisson modules, seeds 2 and 3, at rates off the target: the levels that count are those of ``dets`` at the target rates."""
    des = json.loads((Path(__file__).parent / "data/design_B.json").read_text())
    cells = json.loads((Path(__file__).parent / "data/cells_B.json").read_text())
    b, d, rng = des["args"]["b"], des["args"]["d"], np.random.default_rng(4)
    for name in ("ladder_q0.5", "ladder_q1", "ladder_q2", "ladder_q0.5_shuffled"):
        for seed in (2, 3):
            meta = {"genome": {"name": name, "seed": seed, "b": b, "d": d}, "bin_ms": 50.0, "rates_hz": [3.0, 9.0]}
            np.savez(tmp_path / f"{name}_s{seed}.npz", counts=rng.poisson(160.0, (b**d, 1, 400)), meta=json.dumps(meta))
    res = evaluate.evaluate(des, cells, sorted(tmp_path.glob("*.npz")))
    det = {c: ladder.dets(ladder.at_point(des, cells), *c) for c in evaluate.CASES}
    low = [int((v < 3).sum()) for v in det.values()]
    assert res["R2"]["levels"] == 4 * (d + 1) - sum(low) and sum(low) == 2
    F, P = (np.array([v[k] for v in res["cases"].values()]) for k in ("F_mean", "F_predicted"))
    np.testing.assert_allclose(F, 1, atol=0.6)
    np.testing.assert_allclose(P, [ladder.predicted(ladder.at_point(des, cells, (3.0, 9.0)), *c, 500.0) for c in evaluate.CASES])
    assert any(((ladder.dets(ladder.at_point(des, cells, (3.0, 9.0)), *c) < 3) != (det[c] < 3)).any() for c in evaluate.CASES)
    off = np.abs(np.log(F / P))[np.array(list(det.values())) >= 3]
    assert res["R2"]["largest_factor"] == pytest.approx(np.exp(off.max())) and res["R2"]["median_factor"] == pytest.approx(np.exp(np.median(off)))
    assert not (res["R1"]["pass"] or res["R2"]["pass"] or res["R4"]["pass"])


def test_private_variance_with_few_windows_and_few_cells_is_unbiased():
    """Ten windows and twelve cells: a wrong degree of freedom shifts the result by 8 % or more."""
    rng = np.random.default_rng(6)
    n, common = 6000, 3.0
    parts = [100 + common * rng.standard_normal((10, n, 1)) + np.sqrt(f * 100) * rng.standard_normal((10, n, 12)) for f in (0.5, 0.3)]
    priv, se, raw = private_noise.private_fano(parts)
    np.testing.assert_allclose(priv, [0.5, 0.3], rtol=0.02)
    np.testing.assert_allclose(raw, [0.5 + common**2 / 100, 0.3 + common**2 / 100], rtol=0.03)
    assert max(se) < 0.004


def test_the_stored_variances_with_measured_sources_follow_from_the_stored_runs():
    here = Path(__file__).parent / "data"
    for d, rows in json.loads((here / "private_noise.json").read_text()).items():
        design, cells, held, table = (json.loads((here / f"{x}_{d}.json").read_text()) for x in ("design", "cells", "heldout", "sources"))
        for v in rows:
            ratio = float(v["genome"].split("_")[1][1:])
            k = json.loads((here / f"in_network_{d}" / f"{v['genome']}.json").read_text())["ratio"]
            pt = ladder.at_point(design, cells, np.mean(held["cases"][f"{ratio:g}"]["rates_hz"], 0), k)
            use = ladder.dets(ladder.at_point(design, cells, None, k), ratio) >= 3
            got = table["genomes"][v["genome"]]["windows"]["500"]
            S = np.array(got["measured"])[use, :2]
            for label, f in (("f_E and f_I", (v["f_E"], v["f_I"])), ("f_E alone", (v["f_E"], pt["f0"][1])), ("f_I alone", (pt["f0"][0], v["f_I"]))):
                want = np.exp(np.log(sources.theory({**pt, "f0": f}, ratio, False, 500.0)[use, :2] / S).mean(0))
                np.testing.assert_allclose(got["with_private_noise_over_measured"][label], want, rtol=2e-3)
