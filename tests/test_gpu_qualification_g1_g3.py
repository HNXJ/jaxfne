"""GPU qualification tests for B04: G1 recursive Higham bounds and G3 multi-seed TOST/McNemar."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne.emitters import EdgeList, IzhikevichParams, simulate_edge_recurrent_izhikevich
from jaxfne.hdp_rule import _trace_decay_dH
from jaxfne.emitters_adex import make_adex_params, simulate_adex
from jaxfne.emitters_lif import make_lif_params, simulate_lif_edge

REPO = Path(__file__).resolve().parents[1]
F32_U = 2.0 ** -24


def _gamma(k: int, u: float = F32_U) -> float:
    return (k * u) / (1.0 - k * u)


def affine_higham_bound(I_ext: np.ndarray, W_proj: np.ndarray, u: float = F32_U) -> np.ndarray:
    """True Higham forward bound for I_ext @ W_proj.T using gamma_n (n = W_proj.shape[1])."""
    n = int(W_proj.shape[1])
    return 2.0 * _gamma(n, u) * (np.abs(I_ext.astype(np.float64)) @ np.abs(W_proj.astype(np.float64)).T)


def lif_higham_bound(
    V_trace: np.ndarray,
    I_trace: np.ndarray,
    tau_m_ms: np.ndarray,
    dt_ms: float,
    u: float = F32_U,
) -> np.ndarray:
    """Recursive Higham forward bound for LIF exact exponential decay with CUDA expf (4u)."""
    alpha = np.exp(-float(dt_ms) / np.asarray(tau_m_ms, dtype=np.float64))
    n_steps, n_cells = V_trace.shape
    err = np.zeros((n_steps, n_cells), dtype=np.float64)
    e_prev = np.zeros(n_cells, dtype=np.float64)
    g1 = _gamma(1, u)
    for t in range(n_steps):
        v_abs = np.abs(V_trace[t].astype(np.float64))
        i_abs = np.abs(I_trace[t].astype(np.float64))
        e_step = alpha * e_prev + (4.0 * u * alpha + g1) * (v_abs + i_abs)
        err[t] = e_step
        e_prev = e_step
    return err


def adex_higham_bound(
    V_trace: np.ndarray,
    w_trace: np.ndarray,
    g_trace: np.ndarray,
    *,
    E_r: np.ndarray,
    g_L: np.ndarray,
    C_pF: np.ndarray,
    Delta_T: np.ndarray,
    V_T: np.ndarray,
    tau_w_ms: np.ndarray,
    a_nS: np.ndarray,
    dt_ms: float,
    u: float = F32_U,
) -> np.ndarray:
    """Recursive Higham forward bound for AdEx Euler including g_L*dt/C_pF, expf, bilinear g*(E_r-V), e_w, Delta_T=0."""
    n_steps, n_cells = V_trace.shape
    err_v = np.zeros((n_steps, n_cells), dtype=np.float64)
    e_v = np.zeros(n_cells, dtype=np.float64)
    e_w = np.zeros(n_cells, dtype=np.float64)
    g2 = _gamma(2, u)
    dt_c = float(dt_ms) / np.asarray(C_pF, dtype=np.float64)
    gL_dt_c = np.asarray(g_L, dtype=np.float64) * dt_c
    dt_tw = float(dt_ms) / np.asarray(tau_w_ms, dtype=np.float64)
    has_exp = np.asarray(Delta_T, dtype=np.float64) > 0.0
    for t in range(n_steps):
        v = V_trace[t].astype(np.float64)
        w = w_trace[t].astype(np.float64)
        g = g_trace[t].astype(np.float64)
        e_g = g2 * np.abs(g)
        bilinear = e_g * np.abs(E_r - v) + np.abs(g) * e_v + e_g * e_v
        exp_err = np.where(
            has_exp,
            4.0 * u * np.asarray(Delta_T, dtype=np.float64) * np.exp(np.clip((v - V_T) / np.where(has_exp, Delta_T, 1.0), -20.0, 20.0)),
            0.0,
        )
        e_v_next = (1.0 + gL_dt_c) * e_v + dt_c * (bilinear + e_w + gL_dt_c * exp_err) + 4.0 * u * (np.abs(v) + 1.0)
        e_w_next = (1.0 + dt_tw) * e_w + dt_tw * np.asarray(a_nS, dtype=np.float64) * e_v + 2.0 * u * (np.abs(w) + 1.0)
        err_v[t] = e_v_next
        e_v = e_v_next
        e_w = e_w_next
    return err_v


def izhikevich_higham_bound(
    V_trace: np.ndarray,
    u_trace: np.ndarray,
    I_trace: np.ndarray,
    spikes_trace: np.ndarray,
    *,
    a: np.ndarray,
    b: np.ndarray,
    d: np.ndarray,
    v_lin: np.ndarray,
    dt_ms: float,
    u: float = F32_U,
) -> np.ndarray:
    """Recursive Higham bound for Izhikevich with per-cell v_lin, 4-term I, and reset u rounding."""
    n_steps, n_cells = V_trace.shape
    err_v = np.zeros((n_steps, n_cells), dtype=np.float64)
    e_v = np.zeros(n_cells, dtype=np.float64)
    e_u = np.zeros(n_cells, dtype=np.float64)
    g1 = _gamma(1, u)
    g4 = _gamma(4, u)
    for t in range(n_steps):
        v = V_trace[t].astype(np.float64)
        uu = u_trace[t].astype(np.float64)
        ii = I_trace[t].astype(np.float64)
        spk = spikes_trace[t].astype(np.float64) > 0.5
        gain_v = np.abs(1.0 + float(dt_ms) * (0.08 * v + v_lin))
        e_i = g4 * (np.abs(ii) + 1.0)
        e_v_next = gain_v * e_v + float(dt_ms) * (e_u + e_i) + 4.0 * u * (np.abs(v) + np.abs(ii) + 1.0)
        e_u_next = np.abs(1.0 - float(dt_ms) * a) * e_u + float(dt_ms) * np.abs(a * b) * e_v + 2.0 * u * (np.abs(uu) + 1.0)
        e_u_next = np.where(spk, e_u_next + 2.0 * g1 * (np.abs(uu) + np.abs(d)), e_u_next)
        e_v_next = np.where(spk, 0.0, e_v_next)
        err_v[t] = e_v_next
        e_v = e_v_next
        e_u = e_u_next
    return err_v


def tost_equivalence_check(
    gpu_vals: np.ndarray,
    cpu_vals: np.ndarray,
    *,
    delta_max_sigma: float = 0.25,
) -> dict[str, float | bool]:
    """Paired two one-sided t-test (TOST, alpha=0.05 -> 90% CI) on |mu_gpu - mu_cpu| < delta_max."""
    g = np.asarray(gpu_vals, dtype=np.float64)
    c = np.asarray(cpu_vals, dtype=np.float64)
    if g.shape != c.shape or g.ndim != 1 or g.size < 2:
        raise ValueError("gpu_vals and cpu_vals must be 1D arrays of equal length >= 2")
    diff = g - c
    n = int(diff.size)
    sigma_seed = float(np.std(c, ddof=1))
    delta_max = float(delta_max_sigma * sigma_seed)
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1)) / math.sqrt(n)
    # Normal/t critical at df >= 29 (1.699 for df=29, 1.645 large n; use exact df=29 or scipy if available).
    try:
        from scipy import stats  # type: ignore

        t_crit = float(stats.t.ppf(0.95, df=n - 1))
    except Exception:
        t_crit = 1.6991270265334972 if n == 30 else 1.96
    ci_lo = mean_diff - t_crit * se_diff
    ci_hi = mean_diff + t_crit * se_diff
    passed = (delta_max > 0.0) and (ci_lo > -delta_max) and (ci_hi < delta_max)
    return {
        "n": n,
        "mean_diff": mean_diff,
        "se_diff": se_diff,
        "ci90_lo": ci_lo,
        "ci90_hi": ci_hi,
        "sigma_seed": sigma_seed,
        "delta_max": delta_max,
        "passed": bool(passed),
    }


def mcnemar_symmetry_check(
    gpu_pass: np.ndarray,
    cpu_pass: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """Exact two-sided binomial McNemar symmetry test on discordant verdict pairs.

    Tests asymmetry between CPU-only and GPU-only failures only; non-rejection
    (p >= alpha) does NOT prove equivalence when discordant flips are symmetric.
    Pair with :func:`paired_verdict_equivalence_check` for equivalence.
    """
    g = np.asarray(gpu_pass, dtype=bool)
    c = np.asarray(cpu_pass, dtype=bool)
    if g.shape != c.shape or g.ndim != 1:
        raise ValueError("gpu_pass and cpu_pass must be 1D boolean arrays of equal length")
    b = int(np.sum(c & (~g)))
    c_cnt = int(np.sum((~c) & g))
    k_tot = b + c_cnt
    if k_tot == 0:
        p_val = 1.0
    else:
        k_min = min(b, c_cnt)
        cdf = sum(math.comb(k_tot, i) * (0.5 ** k_tot) for i in range(k_min + 1))
        p_val = min(1.0, 2.0 * cdf)
    return {"b_cpu_only": b, "c_gpu_only": c_cnt, "discordant": k_tot, "p_value": float(p_val), "passed": bool(p_val >= alpha)}


def _clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for k / n."""
    if k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - alpha ** (1.0 / n))
    try:
        from scipy import stats  # type: ignore

        return float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))
    except Exception:
        # Bisection on exact binomial lower-tail P(X <= k | p) = alpha.
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            tail = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
            if tail > alpha:
                lo = mid
            else:
                hi = mid
        return float(0.5 * (lo + hi))


def paired_verdict_equivalence_check(
    gpu_pass: np.ndarray,
    cpu_pass: np.ndarray,
    *,
    delta_p_max: float = 0.10,
    max_discordant_rate: float = 0.15,
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """Paired equivalence check on binary verdicts with explicit CIs on p_gpu - p_cpu
    and an upper bound on the discordant flip fraction (k / n).

    Unlike McNemar's test (which tests asymmetry only), this rejects high symmetric
    flip rates via ``discordant_rate <= max_discordant_rate`` and requires the 90%
    TOST confidence interval for ``d = p_gpu - p_cpu`` to lie strictly inside
    ``(-delta_p_max, +delta_p_max)``.
    """
    g = np.asarray(gpu_pass, dtype=bool)
    c = np.asarray(cpu_pass, dtype=bool)
    if g.shape != c.shape or g.ndim != 1 or g.size < 2:
        raise ValueError("gpu_pass and cpu_pass must be 1D boolean arrays of equal length >= 2")
    n = int(g.size)
    b = int(np.sum(c & (~g)))
    c_cnt = int(np.sum((~c) & g))
    k_tot = b + c_cnt
    d_hat = float((c_cnt - b) / n)
    var = max(0.0, (b + c_cnt) / (n ** 2) - ((c_cnt - b) ** 2) / (n ** 3))
    se = math.sqrt(var)
    try:
        from scipy import stats  # type: ignore

        z90 = float(stats.norm.ppf(1.0 - alpha))
        z95 = float(stats.norm.ppf(1.0 - alpha / 2.0))
    except Exception:
        z90 = 1.6448536269514722
        z95 = 1.959963984540054
    ci90_lo = d_hat - z90 * se
    ci90_hi = d_hat + z90 * se
    ci95_lo = d_hat - z95 * se
    ci95_hi = d_hat + z95 * se
    discordant_rate = float(k_tot / n)
    discordant_ci95_hi = _clopper_pearson_upper(k_tot, n, alpha=alpha)
    passed = (
        (ci90_lo > -delta_p_max)
        and (ci90_hi < delta_p_max)
        and (discordant_rate <= max_discordant_rate)
    )
    return {
        "n": n,
        "b_cpu_only": b,
        "c_gpu_only": c_cnt,
        "discordant": k_tot,
        "discordant_rate": discordant_rate,
        "discordant_ci95_hi": discordant_ci95_hi,
        "diff": d_hat,
        "se_diff": se,
        "ci90_lo": ci90_lo,
        "ci90_hi": ci90_hi,
        "ci95_lo": ci95_lo,
        "ci95_hi": ci95_hi,
        "delta_p_max": float(delta_p_max),
        "max_discordant_rate": float(max_discordant_rate),
        "passed": bool(passed),
    }


def test_g1_higham_bound_helpers_and_planted_falsifiers():
    rng = np.random.default_rng(0)
    I_ext = rng.normal(size=(10, 20)).astype(np.float32)
    W_proj = rng.normal(size=(8, 20)).astype(np.float32)
    b_aff = affine_higham_bound(I_ext, W_proj)
    assert b_aff.shape == (10, 8) and np.all(b_aff > 0.0)
    # Planted W[0,0] + 1e-4 perturbation exceeds rounding bound.
    W_bad = W_proj.copy()
    W_bad[0, 0] += np.float32(1e-4)
    diff = np.abs(I_ext.astype(np.float64) @ W_bad.astype(np.float64).T - I_ext.astype(np.float64) @ W_proj.astype(np.float64).T)
    assert float(np.max(diff)) > float(np.max(b_aff))

    # LIF bound monotonicity & falsifier.
    v_lif = np.full((10, 4), -60.0, dtype=np.float32)
    i_lif = np.full((10, 4), 2.0, dtype=np.float32)
    b_lif = lif_higham_bound(v_lif, i_lif, np.full(4, 20.0), 0.1)
    assert np.all(np.diff(b_lif, axis=0) > 0.0)
    assert 0.5 > float(np.max(b_lif))

    # AdEx bound & +0.5 pA falsifier.
    p_adex = make_adex_params(["E", "PV", "E"])
    adex_base = simulate_adex(p_adex, n_steps=40, dt_ms=0.1, decay="exp", record_v=True)
    adex_pert = simulate_adex(
        p_adex, n_steps=40, dt_ms=0.1, decay="exp",
        I_ext_pA=jnp.full((40, 3), 0.5, dtype=jnp.float32), record_v=True,
    )
    b_adex = adex_higham_bound(
        np.asarray(adex_base["V_mV"]),
        np.zeros((40, 3)),
        np.zeros((40, 3)),
        E_r=np.asarray(p_adex.EL_mV),
        g_L=np.asarray(p_adex.gL_nS),
        C_pF=np.asarray(p_adex.C_pF),
        Delta_T=np.asarray(p_adex.Delta_mV),
        V_T=np.asarray(p_adex.VT_mV),
        tau_w_ms=np.asarray(p_adex.tauw_ms),
        a_nS=np.asarray(p_adex.a_nS),
        dt_ms=0.1,
    )
    assert float(np.max(np.abs(np.asarray(adex_pert["V_mV"]) - np.asarray(adex_base["V_mV"])))) > float(np.max(b_adex))

    # Izhikevich subthreshold vs spiking compounding demarcation.
    v_sub = np.full((50, 3), -68.0)
    u_sub = np.full((50, 3), -14.0)
    i_sub = np.zeros((50, 3))
    spk_sub = np.zeros((50, 3))
    b_sub = izhikevich_higham_bound(
        v_sub, u_sub, i_sub, spk_sub,
        a=np.full(3, 0.02), b=np.full(3, 0.2), d=np.full(3, 8.0),
        v_lin=np.array([5.0, 5.0, 4.1]), dt_ms=0.5,
    )
    v_spk = np.full((50, 3), -40.0)
    b_spk = izhikevich_higham_bound(
        v_spk, u_sub, i_sub, spk_sub,
        a=np.full(3, 0.02), b=np.full(3, 0.2), d=np.full(3, 8.0),
        v_lin=np.array([5.0, 5.0, 4.1]), dt_ms=0.5,
    )
    assert float(np.max(b_spk)) > 100.0 * float(np.max(b_sub))


def test_trace_decay_dh_host_folds_concrete_dt_ms():
    """Verify _trace_decay_dH uses host np.expm1(-dt_ms / tau) when dt_ms is concrete and traces under jax.jit."""
    H = jnp.array([1.0, 2.0], dtype=jnp.float32)
    spk = jnp.array([0.0, 1.0], dtype=jnp.float32)
    got = _trace_decay_dH(H, spk, jnp.float32(0.5), 17.0, dt_ms=0.5)
    expm1_v = np.float32(np.expm1(-np.float32(0.5) / np.float32(17.0)))
    want = (expm1_v * np.asarray(H) + (np.float32(1.0) + expm1_v) * np.asarray(spk)) / np.float32(0.5)
    np.testing.assert_array_equal(np.asarray(got), want)
    traced = jax.jit(lambda h, s, dt: _trace_decay_dH(h, s, dt, 17.0, dt_ms=None))(H, spk, jnp.float32(0.5))
    assert np.all(np.isfinite(np.asarray(traced)))


def test_trace_decay_dh_small_dt_float32_accuracy():
    """Small dt/tau avoids exp(-dt/tau) - 1 cancellation in float32."""
    H = jnp.array([1.0], dtype=jnp.float32)
    spk = jnp.array([0.0], dtype=jnp.float32)
    dt = 1e-4
    tau = 100.0
    got = float(np.asarray(_trace_decay_dH(H, spk, jnp.float32(dt), tau, dt_ms=dt))[0])
    want = float(np.expm1(-dt / tau) / dt)
    np.testing.assert_allclose(got, want, rtol=1e-4)


def test_g3_tost_and_mcnemar_planted_falsifiers():
    rng = np.random.default_rng(7)
    cpu = 8.0 + rng.normal(0.0, 0.5, size=30)
    gpu_ok = cpu + rng.normal(0.0, 0.01, size=30)
    res_ok = tost_equivalence_check(gpu_ok, cpu, delta_max_sigma=0.25)
    assert res_ok["passed"] is True

    # Planted +0.5*sigma shift must FAIL TOST.
    gpu_shift = cpu + 0.5 * float(np.std(cpu, ddof=1))
    res_shift = tost_equivalence_check(gpu_shift, cpu, delta_max_sigma=0.25)
    assert res_shift["passed"] is False

    # Symmetric vs asymmetric McNemar flips, plus explicit equivalence CI falsifiers.
    c_bool = np.array([True] * 20 + [False] * 10)
    g_sym = np.array([True] * 18 + [False, False] + [True, True] + [False] * 8)
    assert mcnemar_symmetry_check(g_sym, c_bool)["passed"] is True
    g_asym = np.array([True] * 10 + [False] * 20)
    assert mcnemar_symmetry_check(g_asym, c_bool)["passed"] is False

    # 1. Zero flips (b=0, c=0, n=30): passes with tight discordant_ci95_hi < 0.10.
    eq_zero = paired_verdict_equivalence_check(c_bool, c_bool)
    assert eq_zero["passed"] is True
    assert eq_zero["discordant"] == 0
    assert eq_zero["discordant_ci95_hi"] < 0.10
    assert math.isfinite(eq_zero["ci90_lo"]) and math.isfinite(eq_zero["ci95_hi"])

    # 2. Symmetric high flip rate (b=5, c=5, n=30, discordant_rate=0.333):
    # McNemar symmetry passes (p=1.0), but equivalence MUST FAIL.
    g_high_sym = np.array([True] * 15 + [False] * 5 + [True] * 5 + [False] * 5)
    assert mcnemar_symmetry_check(g_high_sym, c_bool)["passed"] is True
    eq_high_sym = paired_verdict_equivalence_check(g_high_sym, c_bool)
    assert eq_high_sym["passed"] is False
    assert eq_high_sym["discordant"] == 10

    # 3. Asymmetric flip rate (b=8, c=0, n=30): MUST FAIL both equivalence and McNemar.
    g_high_asym = np.array([True] * 12 + [False] * 8 + [False] * 10)
    assert mcnemar_symmetry_check(g_high_asym, c_bool)["passed"] is False
    assert paired_verdict_equivalence_check(g_high_asym, c_bool)["passed"] is False


def _require_cpu_and_gpu_devices():
    if jax.default_backend() != "gpu":
        pytest.skip("live GPU qualification requires CUDA backend")
    try:
        cpu_dev = jax.devices("cpu")[0]
    except RuntimeError:
        pytest.skip("CPU backend excluded by JAX_PLATFORMS (need JAX_PLATFORMS=cuda,cpu)")
    return cpu_dev, jax.devices("gpu")[0]


def test_g1_live_gpu_bounded_vs_spiking_demarcation():
    cpu_dev, gpu_dev = _require_cpu_and_gpu_devices()

    # 1. LIF bounded-gain fixture
    p_lif = make_lif_params(["simple"] * 4)
    i_lif = jnp.full((50, 4), 10.0, dtype=jnp.float32)
    with jax.default_device(cpu_dev):
        out_c = simulate_lif_edge(p_lif, n_steps=50, dt_ms=0.1, I_ext_pA=i_lif, record_v=True)
    with jax.default_device(gpu_dev):
        out_g = simulate_lif_edge(p_lif, n_steps=50, dt_ms=0.1, I_ext_pA=i_lif, record_v=True)
    np.testing.assert_array_equal(np.asarray(out_g["spikes"]), np.asarray(out_c["spikes"]))
    b_lif = lif_higham_bound(np.asarray(out_c["V_mV"]), np.asarray(i_lif), np.asarray(p_lif.tau_m_ms), 0.1)
    assert np.all(np.abs(np.asarray(out_g["V_mV"]) - np.asarray(out_c["V_mV"])) <= b_lif)

    # 2. AdEx bounded-gain fixture
    p_adex = make_adex_params(["E", "PV", "E"])
    with jax.default_device(cpu_dev):
        adex_c = simulate_adex(p_adex, n_steps=40, dt_ms=0.1, decay="exp", record_v=True)
    with jax.default_device(gpu_dev):
        adex_g = simulate_adex(p_adex, n_steps=40, dt_ms=0.1, decay="exp", record_v=True)
    np.testing.assert_array_equal(np.asarray(adex_g["spikes"]), np.asarray(adex_c["spikes"]))
    b_adex_live = adex_higham_bound(
        np.asarray(adex_c["V_mV"]),
        np.zeros((40, 3)),
        np.zeros((40, 3)),
        E_r=np.asarray(p_adex.EL_mV),
        g_L=np.asarray(p_adex.gL_nS),
        C_pF=np.asarray(p_adex.C_pF),
        Delta_T=np.asarray(p_adex.Delta_mV),
        V_T=np.asarray(p_adex.VT_mV),
        tau_w_ms=np.asarray(p_adex.tauw_ms),
        a_nS=np.asarray(p_adex.a_nS),
        dt_ms=0.1,
    )
    assert np.all(np.abs(np.asarray(adex_g["V_mV"]) - np.asarray(adex_c["V_mV"])) <= b_adex_live)

    # 3. Izhikevich spiking margin demarcation (L_v > 1 grows bound past threshold margin)
    p_izh = IzhikevichParams(
        a=jnp.full(3, 0.02), b=jnp.full(3, 0.2), c=jnp.full(3, -65.0), d=jnp.full(3, 8.0),
        v0=jnp.full(3, -55.0), u0=jnp.full(3, -14.0), drive=jnp.full(3, 12.0),
        sign=jnp.ones(3), W=jnp.zeros((3, 3)), source_scale=jnp.ones(3), labels=("E", "E", "E"),
    )
    edges = EdgeList(
        pre=jnp.array([0], dtype=jnp.int32),
        post=jnp.array([1], dtype=jnp.int32),
        weight=jnp.zeros(1, dtype=jnp.float32),
        receptor_index=jnp.zeros(1, dtype=jnp.int32),
        tau_ms=jnp.full(1, 5.0, dtype=jnp.float32),
    )
    noise = np.zeros((150, 3), dtype=np.float32)
    v_iz_c, s_iz_c, _, diag_c = simulate_edge_recurrent_izhikevich(
        p_izh, edges, 150, 0.5, jax.random.PRNGKey(0), noise_scale=0.0, noise_schedule=noise, record_u_trace=True, record_current_trace=True
    )
    b_iz = izhikevich_higham_bound(
        np.asarray(v_iz_c), np.asarray(diag_c["u_trace"]), np.asarray(diag_c["current_trace"]), np.asarray(s_iz_c),
        a=np.full(3, 0.02), b=np.full(3, 0.2), d=np.full(3, 8.0), v_lin=np.full(3, 5.0), dt_ms=0.5,
    )
    assert float(np.max(b_iz)) > 100.0 * float(np.max(b_lif))  # Demarcates compounding burst gain vs bounded LIF.


def test_g3_live_gpu_izh2003_multiseed_tost_and_mcnemar():
    cpu_dev, gpu_dev = _require_cpu_and_gpu_devices()
    spec = importlib.util.spec_from_file_location(
        "izh_core",
        REPO / "artifacts" / "etudes" / "papers" / "izhikevich2003" / "core" / "run_izh_core.py",
    )
    assert spec is not None and spec.loader is not None
    core = importlib.util.module_from_spec(spec)
    sys.modules["izh_core"] = core
    spec.loader.exec_module(core)

    cpu_dev = jax.devices("cpu")[0]
    gpu_dev = jax.devices("gpu")[0]
    theta, alpha_band = core.lane.load_calibration()
    cpu_rates = []
    gpu_rates = []
    cpu_n3 = []
    gpu_n3 = []
    for seed in range(1, 31):
        with jax.default_device(cpu_dev):
            rc, cc, nsc, _ = core.run_kernel_seed(seed, core.lane.FIG3_T)
            sc = core.score_seed(rc, cc, nsc, theta, alpha_band)
        with jax.default_device(gpu_dev):
            rg, cg, nsg, _ = core.run_kernel_seed(seed, core.lane.FIG3_T)
            sg = core.score_seed(rg, cg, nsg, theta, alpha_band)
        cpu_rates.append(float(sc["N1"]["numbers"]["mean_rate_hz"]))
        gpu_rates.append(float(sg["N1"]["numbers"]["mean_rate_hz"]))
        cpu_n3.append(sc["N3"]["verdict"] == "PASS")
        gpu_n3.append(sg["N3"]["verdict"] == "PASS")
    tost = tost_equivalence_check(np.asarray(gpu_rates), np.asarray(cpu_rates), delta_max_sigma=0.25)
    mcnemar = mcnemar_symmetry_check(np.asarray(gpu_n3), np.asarray(cpu_n3), alpha=0.05)
    verdict_eq = paired_verdict_equivalence_check(np.asarray(gpu_n3), np.asarray(cpu_n3), delta_p_max=0.10, max_discordant_rate=0.15, alpha=0.05)
    assert tost["passed"] is True, tost
    assert mcnemar["passed"] is True, mcnemar
    assert verdict_eq["passed"] is True, verdict_eq


def test_cycle3_gpu_tf32_elimination_and_hdp_dt_parity(monkeypatch):
    """Live CPU-vs-GPU parity for F1a-F1e (Precision.HIGHEST) and F9 (HDPRuleContext.dt_ms)."""
    cpu_dev, gpu_dev = _require_cpu_and_gpu_devices()
    from jaxfne import (
        emitters_adex as ea,
        emitters_adex2comp as a2c,
        hdp_rule,
        project_laminar_sources,
    )
    from jaxfne.fields.kernel_lfp import kernel_lfp
    from jaxfne.fields.solvers import experimental_poisson_1d
    from jaxfne.fields.head import (
        SphereForward,
        column_dipole,
        line_source_lfp,
        meg_sphere_leadfield,
        sphere_sensor_cap,
    )
    from jaxfne.emitters import simulate_eig_izhikevich

    key = jax.random.PRNGKey(42)
    k_src, k_pos = jax.random.split(key)
    src = jax.random.normal(k_src, (64, 32), dtype=jnp.float32)
    pos = jax.random.uniform(k_pos, (32, 3), minval=0.0, maxval=1000.0, dtype=jnp.float32)

    # F1a: project_laminar_sources CSD parity (pass column_height_mm=1000.0 matching pos)
    with jax.default_device(cpu_dev):
        csd_c = np.asarray(
            project_laminar_sources(src, pos, n_contacts=16, column_height_mm=1000.0).csd_proxy
        )
    with jax.default_device(gpu_dev):
        csd_g = np.asarray(
            project_laminar_sources(src, pos, n_contacts=16, column_height_mm=1000.0).csd_proxy
        )
    assert float(np.max(np.abs(csd_c))) > 1.0, "F1a fixture must produce non-zero CSD"
    np.testing.assert_allclose(csd_g, csd_c, rtol=1e-4, atol=1e-4)

    # F1b: experimental_poisson_1d N=41 residual parity
    src_p = np.sin(np.linspace(0.0, np.pi, 41, dtype=np.float32))
    src_p = src_p - np.mean(src_p)
    with jax.default_device(cpu_dev):
        phi_c, _, man_c = experimental_poisson_1d(src_p, 1.0, 0.05, precision="float32")
    with jax.default_device(gpu_dev):
        phi_g, _, man_g = experimental_poisson_1d(src_p, 1.0, 0.05, precision="float32")
    np.testing.assert_allclose(np.asarray(phi_g), np.asarray(phi_c), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(man_g["residual_norm"], man_c["residual_norm"], rtol=1e-4, atol=1e-5)

    # F1c: AdEx2Comp group_masks identical-voltage std must stay < 1e-5 on GPU
    p2 = a2c.make_adex2comp_explicit_params(["E"] * 32, Cs_pF=200.0, Cd_pF=100.0, gLs_nS=10.0, gLd_nS=5.0, gc_nS=20.0)
    gm = jnp.ones((1, 32), dtype=bool)
    with jax.default_device(gpu_dev):
        out_gm = a2c.simulate_adex2comp(
            p2,
            decay="exp",
            n_steps=20,
            dt_ms=0.1,
            V0_mV=jnp.full((32,), -65.3, dtype=jnp.float32),
            V0_d_mV=jnp.full((32,), -65.3, dtype=jnp.float32),
            group_masks=gm,
        )
    assert float(np.max(np.abs(np.asarray(out_gm["v_s_std_mV"])))) < 1e-5

    # F1d: head forward + kernel_lfp CPU vs GPU parity
    depths = jnp.linspace(0.0, 1000.0, 8, dtype=jnp.float32)
    sens, nrm = sphere_sensor_cap(4, 0.12)
    lf = meg_sphere_leadfield(sens, nrm, jnp.asarray([[0.0, 0.0, 0.07]]), jnp.asarray([[1.0, 0.0, 0.0]]))
    fwd = SphereForward("meg", lf, "sarvas_1987_sphere", "T/(A m)")
    sp_k = jax.random.uniform(key, (64, 4), dtype=jnp.float32)
    ker_k = jax.random.normal(key, (4, 6, 16), dtype=jnp.float32)
    with jax.default_device(cpu_dev):
        cd_c = np.asarray(column_dipole(src, pos))
        ls_c = np.asarray(line_source_lfp(src, pos, depths, dendrite_length=0.2, min_distance=0.05))
        fw_c = np.asarray(fwd.apply(src[:, :1]))
        kl_c = np.asarray(kernel_lfp(sp_k, ker_k))
    with jax.default_device(gpu_dev):
        cd_g = np.asarray(column_dipole(src, pos))
        ls_g = np.asarray(line_source_lfp(src, pos, depths, dendrite_length=0.2, min_distance=0.05))
        fw_g = np.asarray(fwd.apply(src[:, :1]))
        kl_g = np.asarray(kernel_lfp(sp_k, ker_k))
    np.testing.assert_allclose(cd_g, cd_c, rtol=1e-5, atol=1e-5 * float(np.max(np.abs(cd_c))))
    np.testing.assert_allclose(ls_g, ls_c, rtol=1e-5, atol=1e-5 * float(np.max(np.abs(ls_c))))
    np.testing.assert_allclose(fw_g, fw_c, rtol=1e-5, atol=1e-5 * float(np.max(np.abs(fw_c))))
    np.testing.assert_allclose(kl_g, kl_c, rtol=1e-5, atol=1e-4 * float(np.max(np.abs(kl_c))))

    # F1e: dense Izhikevich net_m CPU vs GPU short-horizon parity
    p_iz = IzhikevichParams(
        a=jnp.full(8, 0.02), b=jnp.full(8, 0.2), c=jnp.full(8, -65.0), d=jnp.full(8, 8.0),
        v0=jnp.full(8, -50.0), u0=jnp.full(8, -14.0), drive=jnp.full(8, 15.0),
        sign=jnp.ones(8), W=jax.random.uniform(key, (8, 8), dtype=jnp.float32) * 0.37,
        source_scale=jnp.ones(8), labels=("E",) * 8,
    )
    with jax.default_device(cpu_dev):
        iz_c = simulate_eig_izhikevich(p_iz, n_steps=10, dt_ms=1.0, key=key, noise_scale=0.0, update_order="net_m")
    with jax.default_device(gpu_dev):
        iz_g = simulate_eig_izhikevich(p_iz, n_steps=10, dt_ms=1.0, key=key, noise_scale=0.0, update_order="net_m")
    np.testing.assert_array_equal(np.asarray(iz_g[1]), np.asarray(iz_c[1]))
    np.testing.assert_allclose(np.asarray(iz_g[0]), np.asarray(iz_c[0]), rtol=5e-5, atol=2e-3)

    # F9: HDPRuleContext.dt_ms forwarded in adex, adex2comp, and lif
    import jaxfne._hdp_family_kernel as hdp_fk
    import jaxfne.emitters_lif as elif_mod

    seen_dt = []
    orig_apply = hdp_fk.apply_registered_rule_update

    def _spy_apply(*args, **kwargs):
        seen_dt.append(("apply", kwargs.get("dt_ms")))
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(hdp_rule, "apply_registered_rule_update", _spy_apply)
    monkeypatch.setattr(hdp_fk, "apply_registered_rule_update", _spy_apply)
    p_a1 = ea.make_adex_params(["E", "PV"])
    ea.simulate_adex_hdp_registered(
        p_a1, n_steps=2, dt_ms=0.25, decay="exp", hdp_rule="trace_stdp",
        receptor_reversal_mV=(0.0,), receptor_tau_ms=(5.0,),
        edge_pre=[0], edge_post=[1], edge_weight_nS=[1.0], edge_receptor=[0], edge_delay_steps=[1],
    )
    a2c.simulate_adex2comp_hdp_registered(
        a2c.make_adex2comp_explicit_params(["E", "PV"], Cs_pF=200.0, Cd_pF=100.0, gLs_nS=10.0, gLd_nS=5.0, gc_nS=20.0),
        n_steps=2, dt_ms=0.25, decay="exp", hdp_rule="trace_stdp",
        receptor_comp=(0,), receptor_reversal_mV=(0.0,), receptor_tau_ms=(5.0,),
        edge_pre=[0], edge_post=[1], edge_weight_nS=[1.0], edge_receptor=[0], edge_delay_steps=[1],
    )
    orig_get = hdp_rule.get_hdp_rule

    def _spy_get(name, *args, **kwargs):
        desc, step_fn = orig_get(name, *args, **kwargs)
        def _wrapped_step(ctx):
            seen_dt.append(("lif_step", float(ctx.dt_ms)))
            return step_fn(ctx)
        return desc, _wrapped_step

    monkeypatch.setattr(hdp_rule, "get_hdp_rule", _spy_get)
    lif_p = elif_mod.make_lif_params(["complex", "simple"])
    elif_mod.simulate_lif_edge(
        lif_p, n_steps=2, dt_ms=0.25, hdp_rule="synthetic_presyn_gain",
        edge_pre=[0], edge_post=[1], edge_weight=[1.0], edge_delay_steps=[1],
    )
    assert len(seen_dt) == 3 and all(d == 0.25 for _, d in seen_dt)
