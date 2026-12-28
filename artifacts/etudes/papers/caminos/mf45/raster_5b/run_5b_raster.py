"""Runner and scorer for CAMINOS Fig. 5B top reduced-system spiking raster.

Uses jaxfne.emitters_adex.simulate_adex directly (no oracle import).
Matches mf45/run_mf45.py:reduced_params and PLoS CB 2026 Tables 1-2:
  a = b = 0 (all types), E_L_SOM = -75 mV, Q(ext, PV) = 0, nu_ext = 1.0 Hz.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python artifacts/etudes/papers/caminos/mf45/raster_5b/run_5b_raster.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent
while _REPO_ROOT.parent != _REPO_ROOT and not (_REPO_ROOT / "pyproject.toml").exists():
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from jaxfne.emitters_adex import AdExParams, make_adex_params, simulate_adex  # noqa: E402

NE, NPV, NSOM = 8000, 750, 750
N_TOT = NE + NPV + NSOM
P_CONN = 0.07
EXT_SOURCES = 560
EXT_WEIGHT_NS = 2.5
DT_MS = 0.1
DURATION_S = 2.0
BURN_IN_S = 0.5
BIN_MS = 1.0
SEEDS = (1, 2, 3)

# Criteria constants (PREREG_5b_raster.md)
STD_FLOOR_HZ = 0.1
SUSTAIN_RATIO = 0.8
SPECTRAL_DOMINANCE_MIN = 5.0
FREQ_MIN_HZ = 29.75
FREQ_MAX_HZ = 40.25

FIG5B_REF = {
    "freq_hz": 33.5,
    "E_min_hz": 0.4,
    "E_max_hz": 1.6,
    "PV_min_hz": 0.3,
    "PV_max_hz": 1.35,
    "SOM_min_hz": 2.7,
    "SOM_max_hz": 9.4,
}

_HERE = Path(__file__).resolve().parent
_SCORE_PATH = _HERE / "scores" / "5b_raster_score.json"


def _git_sha() -> str:
    proc = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def make_reduced_params_f32() -> AdExParams:
    """Build float32 AdExParams for the reduced CAMINOS Fig. 5B network."""
    labels = ["E"] * NE + ["PV"] * NPV + ["SOM"] * NSOM
    overrides = {
        "E": {"a_nS": 0.0, "b_pA": 0.0},
        "PV": {"a_nS": 0.0, "b_pA": 0.0},
        "SOM": {"a_nS": 0.0, "b_pA": 0.0, "EL_mV": -75.0},
    }
    p64 = make_adex_params(labels, overrides=overrides)
    return AdExParams(
        C_pF=p64.C_pF.astype(jnp.float32),
        gL_nS=p64.gL_nS.astype(jnp.float32),
        EL_mV=p64.EL_mV.astype(jnp.float32),
        VT_mV=p64.VT_mV.astype(jnp.float32),
        Delta_mV=p64.Delta_mV.astype(jnp.float32),
        Vreset_mV=p64.Vreset_mV.astype(jnp.float32),
        tauw_ms=p64.tauw_ms.astype(jnp.float32),
        a_nS=p64.a_nS.astype(jnp.float32),
        b_pA=p64.b_pA.astype(jnp.float32),
        Tref_ms=p64.Tref_ms.astype(jnp.float32),
        Vpeak_mV=p64.Vpeak_mV.astype(jnp.float32),
        labels=p64.labels,
    )


def build_edges(rng: np.random.Generator, delay_steps: int) -> tuple[np.ndarray, ...]:
    """Bernoulli connectivity for E/PV/SOM (no autapses in E->E, PV->PV; no PV->SOM, SOM->SOM)."""
    slices = {"E": (0, NE), "PV": (NE, NE + NPV), "SOM": (NE + NPV, N_TOT)}
    specs = (
        ("E", "E", 2.0, 0, True),
        ("E", "PV", 3.0, 0, False),
        ("E", "SOM", 3.0, 0, False),
        ("PV", "E", 5.0, 1, False),
        ("PV", "PV", 5.0, 1, True),
        ("SOM", "E", 5.0, 1, False),
        ("SOM", "PV", 5.0, 1, False),
    )
    pres, posts, ws, recs = [], [], [], []
    for pre, post, w_ns, rec, no_diag in specs:
        s0, s1 = slices[pre]
        t0, t1 = slices[post]
        mask = rng.random((s1 - s0, t1 - t0), dtype=np.float32) < P_CONN
        if no_diag:
            np.fill_diagonal(mask, False)
        ii, jj = np.nonzero(mask)
        pres.append((ii + s0).astype(np.int32))
        posts.append((jj + t0).astype(np.int32))
        ws.append(np.full(ii.size, w_ns, dtype=np.float32))
        recs.append(np.full(ii.size, rec, dtype=np.int32))
    edge_pre = np.concatenate(pres)
    edge_post = np.concatenate(posts)
    edge_w = np.concatenate(ws)
    edge_r = np.concatenate(recs)
    edge_d = np.full(edge_pre.size, int(delay_steps), dtype=np.int32)
    return edge_pre, edge_post, edge_w, edge_r, edge_d


def compute_population_rates(
    spikes: np.ndarray,
    n_e: int = NE,
    n_pv: int = NPV,
    n_som: int = NSOM,
    dt_ms: float = DT_MS,
    bin_ms: float = BIN_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin boolean spike raster [n_steps, N] into population firing rates [n_bins, 3] (Hz)."""
    steps_per_bin = int(round(bin_ms / dt_ms))
    if steps_per_bin < 1:
        raise ValueError(f"bin_ms={bin_ms} must be >= dt_ms={dt_ms}")
    n_bins = spikes.shape[0] // steps_per_bin
    trimmed = spikes[: n_bins * steps_per_bin]
    bin_s = (steps_per_bin * dt_ms) * 1e-3
    counts_e = trimmed[:, :n_e].sum(axis=1).reshape(n_bins, steps_per_bin).sum(axis=1)
    counts_pv = trimmed[:, n_e : n_e + n_pv].sum(axis=1).reshape(n_bins, steps_per_bin).sum(axis=1)
    counts_som = trimmed[:, n_e + n_pv : n_e + n_pv + n_som].sum(axis=1).reshape(n_bins, steps_per_bin).sum(axis=1)
    rates = np.column_stack([counts_e / (n_e * bin_s), counts_pv / (n_pv * bin_s), counts_som / (n_som * bin_s)])
    t_ms = (np.arange(n_bins, dtype=np.float64) + 0.5) * steps_per_bin * dt_ms
    return t_ms, rates.astype(np.float64)


def _spectrum_info(trace: np.ndarray, dt_s: float) -> tuple[float, float]:
    """Return (peak_freq_hz, peak_power_over_median) for mean-removed trace."""
    x = trace - trace.mean()
    power = np.abs(np.fft.rfft(x)) ** 2
    if power.size <= 1:
        return 0.0, 0.0
    pos = power[1:]
    freqs = np.fft.rfftfreq(trace.size, dt_s)[1:]
    max_val = float(pos.max())
    if max_val <= 0.0:
        return 0.0, 0.0
    peak_idx = int(np.argmax(pos))
    med_val = float(np.median(pos))
    ratio = max_val / med_val if med_val > 0.0 else float("inf")
    return float(freqs[peak_idx]), float(ratio)


def _pv_som_lag_ms(pv_trace: np.ndarray, som_trace: np.ndarray, freq_hz: float, dt_s: float) -> float | None:
    """Cross-correlation lag (ms) in [-period/2, +period/2]; positive means PV leads SOM."""
    if freq_hz <= 0.0:
        return None
    period_s = 1.0 / freq_hz
    span = int(period_s / dt_s / 2.0)
    if span < 1 or 2 * span >= pv_trace.size:
        return None
    pv = pv_trace - pv_trace.mean()
    som = som_trace - som_trace.mean()
    pv_mid = pv[span:-span]
    lags = range(-span, span + 1)
    corr = [float(np.dot(pv_mid, som[span + k : som.size - span + k])) for k in lags]
    best_lag = list(lags)[int(np.argmax(corr))]
    return float(best_lag * dt_s * 1000.0)


def score_oscillation(rates_hz: np.ndarray, dt_bin_s: float) -> dict[str, Any]:
    """Score T1-T3 on [n_bins, 3] population rates (already trimmed to the analysis window)."""
    if rates_hz.ndim != 2 or rates_hz.shape[1] != 3:
        raise ValueError(f"rates_hz must have shape [n_bins, 3], got {rates_hz.shape}")
    half = rates_hz.shape[0] // 2
    h1, h2 = rates_hz[:half], rates_hz[half : 2 * half]
    names = ("E", "PV", "SOM")

    pop_stats: dict[str, dict[str, float]] = {}
    sustained_all = True
    for idx, name in enumerate(names):
        tr = rates_hz[:, idx]
        std1 = float(h1[:, idx].std())
        std2 = float(h2[:, idx].std())
        ptp1 = float(np.ptp(h1[:, idx]))
        ptp2 = float(np.ptp(h2[:, idx]))
        f_hz, dom = _spectrum_info(tr, dt_bin_s)
        pop_ok = bool(std2 > STD_FLOOR_HZ and std2 >= SUSTAIN_RATIO * std1)
        if not pop_ok:
            sustained_all = False
        pop_stats[name] = {
            "mean_hz": float(tr.mean()),
            "min_hz": float(tr.min()),
            "max_hz": float(tr.max()),
            "std_h1_hz": std1,
            "std_h2_hz": std2,
            "std_ratio": float(std2 / std1) if std1 > 0.0 else 0.0,
            "ptp_h1_hz": ptp1,
            "ptp_h2_hz": ptp2,
            "ptp_ratio": float(ptp2 / ptp1) if ptp1 > 0.0 else 0.0,
            "freq_hz": f_hz,
            "peak_power_ratio": dom,
            "sustained_std": pop_ok,
        }

    e_freq = pop_stats["E"]["freq_hz"]
    e_dom = pop_stats["E"]["peak_power_ratio"]
    t1 = bool(sustained_all and e_dom >= SPECTRAL_DOMINANCE_MIN)
    t2 = bool(t1 and FREQ_MIN_HZ <= e_freq <= FREQ_MAX_HZ)
    period_ms = (1000.0 / e_freq) if e_freq > 0.0 else None
    lag_ms = _pv_som_lag_ms(rates_hz[:, 1], rates_hz[:, 2], e_freq, dt_bin_s) if t1 else None
    t3 = bool(t1 and lag_ms is not None and period_ms is not None and 0.0 < lag_ms < period_ms / 2.0)

    return {
        "T1": t1,
        "T2": t2,
        "T3": t3,
        "freq_hz": e_freq,
        "period_ms": period_ms,
        "lag_ms": lag_ms,
        "e_peak_power_ratio": e_dom,
        "populations": pop_stats,
    }


def _bin_stats(spikes_win: np.ndarray, bin_ms: float) -> dict[str, dict[str, float]]:
    _, rates = compute_population_rates(spikes_win, NE, NPV, NSOM, DT_MS, bin_ms=bin_ms)
    return {
        name: {
            "mean_hz": float(rates[:, i].mean()),
            "min_hz": float(rates[:, i].min()),
            "max_hz": float(rates[:, i].max()),
        }
        for i, name in enumerate(("E", "PV", "SOM"))
    }


def run_condition(
    params: AdExParams,
    seed: int,
    nu_ext_hz: float,
    delay_steps: int,
    label: str,
) -> dict[str, Any]:
    """Run one 2.0 s reduced-system simulation and score T1-T3 on [0.5, 2.0) s."""
    n_steps = int(round(DURATION_S * 1000.0 / DT_MS))
    burn_steps = int(round(BURN_IN_S * 1000.0 / DT_MS))
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    edge_pre, edge_post, edge_w, edge_r, edge_d = build_edges(rng, delay_steps=delay_steps)
    ext_targets = np.arange(NE, dtype=np.int32)
    ext_lambda = float(EXT_SOURCES) * float(nu_ext_hz) * (DT_MS * 1e-3)

    res = simulate_adex(
        params,
        n_steps=n_steps,
        dt_ms=DT_MS,
        edge_pre=edge_pre,
        edge_post=edge_post,
        edge_weight_nS=edge_w,
        edge_receptor=edge_r,
        edge_delay_steps=edge_d,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 8.0),
        decay="euler",
        ext_targets=ext_targets,
        ext_lambda=ext_lambda,
        ext_weight_nS=EXT_WEIGHT_NS,
        ext_receptor=0,
        ext_delay_steps=int(delay_steps),
        key=jax.random.PRNGKey(seed),
        edge_delivery="event",
    )
    spikes = res["spikes"]
    jax.block_until_ready(spikes)
    runtime_s = time.perf_counter() - t0
    spk_np = np.asarray(spikes, dtype=bool)
    spk_win = spk_np[burn_steps:]

    _, rates_1ms = compute_population_rates(spk_win, NE, NPV, NSOM, DT_MS, bin_ms=BIN_MS)
    metrics = score_oscillation(rates_1ms, dt_bin_s=BIN_MS * 1e-3)
    metrics["label"] = label
    metrics["seed"] = int(seed)
    metrics["nu_ext_hz"] = float(nu_ext_hz)
    metrics["delay_steps"] = int(delay_steps)
    metrics["delay_ms"] = float(delay_steps * DT_MS)
    metrics["n_edges"] = int(edge_pre.size)
    metrics["runtime_s"] = float(runtime_s)
    metrics["event_delivery"] = res.get("event_delivery")
    metrics["rates_5ms"] = _bin_stats(spk_win, bin_ms=5.0)
    metrics["total_spikes_win"] = {
        "E": int(spk_win[:, :NE].sum()),
        "PV": int(spk_win[:, NE : NE + NPV].sum()),
        "SOM": int(spk_win[:, NE + NPV :].sum()),
    }
    return metrics


def main() -> None:
    params = make_reduced_params_f32()
    code_sha = _git_sha()
    backend = jax.default_backend()
    t_start = time.perf_counter()

    seed_runs = []
    for seed in SEEDS:
        print(f"Running seed {seed} (nu_ext=1.0 Hz, delay=2.0 ms)...", flush=True)
        out = run_condition(params, seed=seed, nu_ext_hz=1.0, delay_steps=20, label=f"seed_{seed}")
        seed_runs.append(out)
        print(
            f"  seed {seed}: T1={out['T1']} T2={out['T2']} T3={out['T3']} "
            f"f={out['freq_hz']:.2f}Hz lag={out['lag_ms']}ms "
            f"E={out['populations']['E']['mean_hz']:.2f} "
            f"PV={out['populations']['PV']['mean_hz']:.2f} "
            f"SOM={out['populations']['SOM']['mean_hz']:.2f} Hz ({out['runtime_s']:.1f}s)",
            flush=True,
        )

    print("Running drive=0 negative control (seed 1, delay=2.0 ms)...", flush=True)
    drive0 = run_condition(params, seed=1, nu_ext_hz=0.0, delay_steps=20, label="drive0_control")
    print(
        f"  drive0: T1={drive0['T1']} total_spikes={drive0['total_spikes_win']} ({drive0['runtime_s']:.1f}s)",
        flush=True,
    )

    print("Running delay=0.1 ms (1-step floor) sensitivity (seed 1, nu_ext=1.0 Hz)...", flush=True)
    delay0 = run_condition(params, seed=1, nu_ext_hz=1.0, delay_steps=1, label="delay0_1step_sensitivity")
    print(
        f"  delay0: T1={delay0['T1']} T2={delay0['T2']} T3={delay0['T3']} "
        f"f={delay0['freq_hz']:.2f}Hz lag={delay0['lag_ms']}ms "
        f"E={delay0['populations']['E']['mean_hz']:.2f} "
        f"PV={delay0['populations']['PV']['mean_hz']:.2f} "
        f"SOM={delay0['populations']['SOM']['mean_hz']:.2f} Hz ({delay0['runtime_s']:.1f}s)",
        flush=True,
    )

    receipt: dict[str, Any] = {
        "code_sha": code_sha,
        "backend": backend,
        "dtype": "float32",
        "owner_signed": False,
        "prereg": "artifacts/etudes/papers/caminos/mf45/raster_5b/PREREG_5b_raster.md",
        "params": {
            "NE": NE,
            "NPV": NPV,
            "NSOM": NSOM,
            "p": P_CONN,
            "dt_ms": DT_MS,
            "duration_s": DURATION_S,
            "burn_in_s": BURN_IN_S,
            "bin_ms": BIN_MS,
            "nu_ext_hz": 1.0,
            "ext_sources": EXT_SOURCES,
            "ext_weight_nS": EXT_WEIGHT_NS,
            "delay_steps": 20,
            "a_nS": 0.0,
            "b_pA": 0.0,
            "E_L_SOM_mV": -75.0,
            "Q_ext_PV_nS": 0.0,
            "edge_delivery": "event",
            "decay": "euler",
        },
        "seeds": list(SEEDS),
        "criteria": {
            "std_floor_hz": STD_FLOOR_HZ,
            "sustain_ratio": SUSTAIN_RATIO,
            "spectral_dominance_min": SPECTRAL_DOMINANCE_MIN,
            "freq_min_hz": FREQ_MIN_HZ,
            "freq_max_hz": FREQ_MAX_HZ,
        },
        "fig5b_reference": FIG5B_REF,
        "summary": {
            "T1_pass_count": sum(1 for r in seed_runs if r["T1"]),
            "T2_pass_count": sum(1 for r in seed_runs if r["T2"]),
            "T3_pass_count": sum(1 for r in seed_runs if r["T3"]),
            "T1_all": all(r["T1"] for r in seed_runs),
            "T2_all": all(r["T2"] for r in seed_runs),
            "T3_all": all(r["T3"] for r in seed_runs),
            "drive0_fails_T1": not drive0["T1"],
            "total_runtime_s": float(time.perf_counter() - t_start),
        },
        "runs": seed_runs,
        "drive0_control": drive0,
        "delay0_sensitivity": delay0,
    }
    _SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _SCORE_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {_SCORE_PATH}", flush=True)


if __name__ == "__main__":
    main()
