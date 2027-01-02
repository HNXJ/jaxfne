"""Tests of theory f1 f2, merged from 2 files; each part starts with its old file name."""
from __future__ import annotations

import json
import math
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import artifacts.etudes.theory.theory_f1.f1_check as F  # noqa: E402
import artifacts.etudes.theory.theory_f1.l5_check as L5  # noqa: E402
import artifacts.etudes.theory.theory_f2.f2_divergence as F_theory_f2
import jaxfne  # noqa: F401

# --- theory_f1 ---
# F1 (state reduction for HDP traces): L1-L3 checks and a hand case. See artifacts/etudes/theory/theory_f1/README.md.
assert "site-packages" not in sys.modules["jaxfne"].__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)


def test_l5_refuted_ltd_accumulator_factors_exactly():
    assert L5.exact_equal(0)


def test_l5_factored_form_loses_precision_in_float64():
    assert L5.float64_rel_err(300) < 1e-12
    assert L5.float64_rel_err(3000) > 1e-3


def test_l1_factored_equals_direct_float64():
    for name, (M, b) in F.cases().items():
        for seed in F.SEEDS:
            rel = F.check1_rel(M, b, seed)
            assert rel <= 1e-12, (name, seed, rel)


def test_l2_lazy_equals_eager_float64():
    for name, (M, b) in F.cases().items():
        for seed in F.SEEDS:
            rel = F.check2_rel(M, b, seed)
            assert rel <= 1e-12, (name, seed, rel)


def test_l3_negative_control_exceeds_1e3():
    for seed in F.SEEDS:
        diff = F.check3_diff(seed)
        assert diff > 1e-3, (seed, diff)


def test_l4_float32_difference_is_float32_sized_and_within_bound():
    # A float64 run would differ by ~1e-15; a float32 run by ~1e-7 to 1e-5 (measured C 0.012-0.057).
    for a in (F.A_SLOW, F.A_FAST):
        diff = F.check4_diff(a, 0)
        C = diff / (F.U32 / (1 - a) ** 2)
        assert diff > 1e-9, (a, diff)
        assert C <= 1.0, (a, C)


def test_fixture_trains_have_spikes_and_resets():
    for seed in F.SEEDS:
        s, r = F.trains(seed)
        assert s.shape == (F.T,) and r.shape == (F.T,)
        assert int(s.sum()) >= 10, (seed, int(s.sum()))
        assert int(r.sum()) >= 10, (seed, int(r.sum()))


def test_hand_case_a_half_spikes_at_0_and_3_reset_at_2():
    # s = [1, 0, 0, 1], r = [0, 0, 1, 0], M = a = 0.5, b = 1, all states start at 0.
    # Direct: Ahat(0) = 0.5*0 + 1 = 1; Ahat(1) = 0.5*1 = 0.5; Ahat(2) = 0.5*0.5 = 0.25;
    #         Ahat(3) = 0.5*0 + 1 = 1. Reset at t=2 gives A(2) = 0.
    #         So A = [1, 0.5, 0, 1] and Ahat = [1, 0.5, 0.25, 1].
    # Factored: x = [1, 0.5, 0.25, 1.125]; S(2) = x(2) = 0.25 (reset);
    #         Ahat(3) = x(3) - 0.5*S(2) = 1.125 - 0.125 = 1; A(2) = 0.25 - 0.25 = 0.
    s = np.array([1.0, 0.0, 0.0, 1.0])
    r = np.array([0.0, 0.0, 1.0, 0.0])
    M = np.array([[0.5]])
    b = np.array([1.0])

    Ahat, A = F.direct(M, b, s, r)
    np.testing.assert_allclose(A[:, 0], [1.0, 0.5, 0.0, 1.0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(Ahat[:, 0], [1.0, 0.5, 0.25, 1.0], rtol=1e-12, atol=1e-15)

    for lazy in (False, True):
        Fh, Fa = F.factored(M, b, s, r, lazy=lazy)
        np.testing.assert_allclose(Fa[:, 0], [1.0, 0.5, 0.0, 1.0], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(Fh[:, 0], [1.0, 0.5, 0.25, 1.0], rtol=1e-12, atol=1e-15)


# --- theory_f2 ---
# F2 divergence: verdict logic on synthetic series, and the lockstep base arm against pcl_column_hdp.block.
assert "site-packages" not in sys.modules["jaxfne"].__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
N = 600


def _write(tmp_path, seed, dw_nudge, dw_ref, ds_frozen):
    zeros = [0.0] * N
    pairs = {
        "base_nudge": {"D_w": [float(x) for x in dw_nudge], "D_s": zeros},
        "base_ref": {"D_w": [float(x) for x in dw_ref], "D_s": zeros},
        "frozen": {"D_w": zeros, "D_s": [float(x) for x in ds_frozen]},
    }
    path = tmp_path / f"synthetic_seed{seed}.json"
    path.write_text(json.dumps(dict(seed=seed, n_seq=N, pairs=pairs)))
    return path


def test_verdicts_recovers_exponential_rate_window_and_horizon(tmp_path):
    n = np.arange(1, N + 1)
    lam, d_sat = 0.05, 0.5
    dw_nudge = 1e-6 * np.exp(lam * n)  # noiseless: ln D_w is exactly linear in n
    ds_flat = 0.1 + 0.01 * np.random.default_rng(0).standard_normal(N)
    path = _write(tmp_path, 20, dw_nudge, np.full(N, d_sat), ds_flat)
    out = F_theory_f2.verdicts([path])
    an = out["per_seed"][20]
    assert an["d_sat"] == pytest.approx(d_sat)
    assert an["growth"]["lambda_per_seq"] == pytest.approx(lam, rel=0.01)
    # window: 1e-6 <= D_w <= 0.1 * D_sat = 0.05  <=>  n <= ln(5e4) / 0.05 = 216.4
    assert an["growth"]["window"] == [1, 216]
    assert an["growth"]["n_window"] == 216
    # horizon: D_w >= 0.5 * D_sat = 0.25  <=>  n >= ln(2.5e5) / 0.05 = 248.6
    assert an["n_star"] == math.ceil(math.log(0.5 * d_sat / 1e-6) / lam) == 249
    assert an["verdicts"] == {"H2.1": "supported", "H2.2": "supported", "H2.3": "supported"}
    assert out["aggregate"]["H2.2"] == "supported"


def test_flat_growth_rejects_h21(tmp_path):
    noise = np.random.default_rng(1).standard_normal(N)
    dw_flat = 1e-4 * np.exp(0.01 * noise)  # flat in ln D_w, with 1% scatter
    path = _write(tmp_path, 21, dw_flat, np.full(N, 0.5), np.full(N, 0.1))
    an = F_theory_f2.verdicts([path])["per_seed"][21]
    assert an["growth"]["n_window"] == N  # every sequence is inside the window
    lo, hi = an["growth"]["ci95"]
    assert lo <= 0 <= hi, (lo, hi)
    assert an["verdicts"]["H2.1"] == "rejected"
    assert an["n_star"] is None and an["verdicts"]["H2.2"] == "rejected"


def test_lockstep_base_equals_block_after_three_sequences(tmp_path):
    seed = 20
    t0 = time.time()
    res = F_theory_f2.main(["--seed", str(seed), "--n-seq", "3", "--out", str(tmp_path / "smoke.json")])
    doc = json.loads((tmp_path / "smoke.json").read_text())
    assert doc["n_seq"] == 3 and len(doc["pairs"]["base_nudge"]["D_w"]) == 3

    # reference: pcl_column_hdp.main's phase-1 setup and P.block on the same keys with n_exc = 3
    P = F_theory_f2.P
    P.K.DT = P.DT
    amp, w_cancel = P.K.calibrate()
    s = w_cancel / 5.3
    rng = np.random.default_rng(seed)
    k_p1 = jax.random.split(jax.random.PRNGKey(seed), 4)[0]
    w0 = P.nudge_ulp(P.init_weights(rng, s, (0, 1, 4, 5)), 0)
    w_ref, *_ = P.block(P.make_runner(s, amp, (0, 1, 4, 5)), jnp.asarray(w0, jnp.float32), k_p1, 3)
    w_ref = np.asarray(w_ref)

    assert np.any(w_ref != np.asarray(w0, np.float32)), "fixture must move the weights"
    np.testing.assert_array_equal(res["w_base_final"], w_ref)
    print(f"test_lockstep wall {time.time() - t0:.1f} s")
