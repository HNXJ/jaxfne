"""Mazzoni et al. (2015) RWS LFP proxy replication, library-path runner.

Builds the current-based E/I LIF network only from the jaxfne public API
(``NeuronalTensor + RuntimeConfiguration(emitter="lif") -> construct ->
Model -> simulate -> Signals``) and computes the candidate LFP proxies
(FR, Vm, AMPA, -GABA, sum_I, sum_abs_I, and RWS with alpha=1.65, tau_AMPA=6 ms,
tau_GABA=0 ms) from core ``jaxfne.fields.exponential_synaptic_trace``.

Multi-depth ground-truth LFP uses ``jaxfne.fields.kernel_lfp`` with
``hagen2016_cell("L23E", ...)`` as the explicitly declared substitute ground
truth S-GT1 (``PORT_SPEC.md`` gap G3) until Dryad/LFPy data is evaluated.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[4]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import numpy as np

import jaxfne as J
assert "site-packages" not in J.__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)
from jaxfne import neuronal_tensor as nt
from jaxfne.analysis import activity_regime
from jaxfne.fields import (
    exponential_synaptic_trace,
    kernel_lfp,
    synapse_kernel,
    synapse_weights_in_depth_range,
)
from jaxfne.fields.hagen2016_cells import SOURCE_BOUNDS_UM, hagen2016_cell
from scripts import lane_kit

# Network and proxy constants (SOURCE_P1.md / PORT_SPEC.md).
CONNECTIVITY_P = 0.2
DELAY_MS = 1.0
TAU_AMPA_MS = 2.0
TAU_GABA_MS = 5.0
RWS_ALPHA = 1.65
RWS_AMPA_LAG_MS = 6.0
RWS_GABA_LAG_MS = 0.0

_LIF_E = dict(
    tau_m_ms=20.0,
    v_thresh_mV=18.0,
    v_reset_mV=11.0,
    v_min_mV=-1000.0,
    eta_rp_mV=0.0,
    tau_rp_ms=2.0,
    t_ref_ms=2.0,
    tau_sra_ms=100.0,
    delta_sra_mV=0.0,
)
_LIF_I = dict(
    tau_m_ms=10.0,
    v_thresh_mV=18.0,
    v_reset_mV=11.0,
    v_min_mV=-1000.0,
    eta_rp_mV=0.0,
    tau_rp_ms=1.0,
    t_ref_ms=1.0,
    tau_sra_ms=100.0,
    delta_sra_mV=0.0,
)


def zoh_lif_drive_mV(rate_mV_per_ms: float, tau_m_ms: float, dt_ms: float) -> float:
    """Convert continuous drive rate (mV/ms) to per-step ZOH ``lif_step`` increment."""
    import math
    return float(rate_mV_per_ms) * float(tau_m_ms) * (-math.expm1(-float(dt_ms) / float(tau_m_ms)))


def build_spec(
    n_e: int = 400,
    n_i: int = 100,
    *,
    seed: int = 0,
    w_scale: float = 1.0,
    drive_e_mV: float = 0.0,
    drive_i_mV: float = 0.0,
    drive_e_mV_per_ms: float | None = None,
    drive_i_mV_per_ms: float | None = None,
    dt_ms: float | None = None,
):
    """Build the Mazzoni et al. (2015) E/I LIF network via ``NeuronalTensor``."""
    del seed  # wiring uses RuntimeConfiguration seed at construct time
    if drive_e_mV_per_ms is not None:
        if dt_ms is None:
            raise ValueError("dt_ms is required when drive_e_mV_per_ms is set")
        drive_e_mV = zoh_lif_drive_mV(drive_e_mV_per_ms, _LIF_E["tau_m_ms"], dt_ms)
    if drive_i_mV_per_ms is not None:
        if dt_ms is None:
            raise ValueError("dt_ms is required when drive_i_mV_per_ms is set")
        drive_i_mV = zoh_lif_drive_mV(drive_i_mV_per_ms, _LIF_I["tau_m_ms"], dt_ms)
    n_e = int(n_e)
    n_i = int(n_i)
    n_total = n_e + n_i
    frac_e = n_e / float(n_total)
    frac_i = n_i / float(n_total)

    # Scale synaptic weights inversely with sqrt(N / 5000) so scaled pilots keep comparable drive.
    scale = float(w_scale) * float(np.sqrt(5000.0 / float(n_total)))
    weights = {
        ("E", "E"): 0.42 * scale,
        ("E", "I"): 0.70 * scale,
        ("I", "E"): 1.70 * scale,
        ("I", "I"): 2.70 * scale,
    }
    rules = []
    for src in ("E", "I"):
        mech = "AMPA" if src == "E" else "GABA_A"
        dt_syn = TAU_AMPA_MS if src == "E" else TAU_GABA_MS
        for tgt in ("E", "I"):
            rules.append(nt.AreaConnection(
                source_area="V1", source_layer="L23", source_neuron_type=src,
                target_area="V1", target_layer="L23", target_neuron_type=tgt,
                mechanism=mech,
                static=nt.StaticParams(dT_ms=dt_syn),
                plastic=nt.PlasticParams(w_mech=weights[(src, tgt)]),
                delay_ms=DELAY_MS,
                probability=CONNECTIVITY_P,
            ))
    return nt.NeuronalTensor(
        name="mazzoni2015-lif",
        areas=[nt.Area(name="V1", layers=[nt.Layer(
            name="L23",
            n_neurons=n_total,
            neuron_types=[
                nt.NeuronType.make("E", fraction=frac_e, emitter="lif",
                                   emitter_params=dict(_LIF_E), drive=float(drive_e_mV)),
                nt.NeuronType.make("I", fraction=frac_i, emitter="lif",
                                   emitter_params=dict(_LIF_I), drive=float(drive_i_mV)),
            ],
        )])],
        area_connections=rules,
    )


def build_sim(thalamic_rate_per_ms: float = 1.5, *, T_s: float = 1.0, dt_ms: float = 0.5, seed: int = 0):
    """Build the ``Simulation`` with thalamic Poisson drive (spikes/ms)."""
    rate_hz = float(thalamic_rate_per_ms) * 1000.0
    return J.Simulation(
        duration_ms=float(T_s) * 1000.0,
        dt_ms=float(dt_ms),
        seed=int(seed),
        poisson_drive={"rate_hz": rate_hz, "amplitude": 0.55, "seed": int(seed)},
        runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
    )


def _shift_causal(arr: np.ndarray, lag_steps: int) -> np.ndarray:
    """Shift signal causally by ``lag_steps`` (``out[t] = arr[t - lag_steps]`` for ``t >= lag``)."""
    out = np.zeros_like(arr, dtype=np.float64)
    if lag_steps == 0:
        return np.asarray(arr, dtype=np.float64).copy()
    if lag_steps > 0:
        if lag_steps < len(arr):
            out[lag_steps:] = arr[:-lag_steps]
    else:
        k = -lag_steps
        if k < len(arr):
            out[:-k] = arr[k:]
    return out


def _zscore(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    std = float(np.std(x))
    if std <= 1e-12:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / std


def compute_rws_proxies(
    spikes: np.ndarray,
    cell_types: np.ndarray,
    dt_ms: float,
    *,
    v_m: np.ndarray | None = None,
    alpha: float = RWS_ALPHA,
    tau_ampa_lag_ms: float = RWS_AMPA_LAG_MS,
    tau_gaba_lag_ms: float = RWS_GABA_LAG_MS,
) -> dict[str, np.ndarray]:
    """Compute Mazzoni et al. (2015) candidate LFP proxies and RWS (Eqs. 2-4).

    Sign convention (Mazzoni 2015 L915-918): AMPA current is positive and GABA
    current is negative, so ``sum_I = AMPA - |GABA|``, ``sum_abs_I = AMPA + |GABA|``,
    and ``RWS(t) = Norm[AMPA(t - tau_AMPA) + alpha * |GABA|(t - tau_GABA)]``.
    """
    spk = np.asarray(spikes, dtype=np.float32)
    is_e = np.asarray(cell_types) == "E"
    is_i = ~is_e

    # Presynaptic E and I spike traces filtered at AMPA and GABA decay constants.
    ampa_mag = np.asarray(
        exponential_synaptic_trace(spk[:, is_e], TAU_AMPA_MS, dt_ms), dtype=np.float64
    ).mean(axis=1) if is_e.any() else np.zeros(spk.shape[0], dtype=np.float64)
    gaba_mag = np.asarray(
        exponential_synaptic_trace(spk[:, is_i], TAU_GABA_MS, dt_ms), dtype=np.float64
    ).mean(axis=1) if is_i.any() else np.zeros(spk.shape[0], dtype=np.float64)

    fr_e = spk[:, is_e].mean(axis=1).astype(np.float64) * (1000.0 / float(dt_ms)) if is_e.any() else np.zeros(spk.shape[0])
    lag_a = int(round(float(tau_ampa_lag_ms) / float(dt_ms)))
    lag_g = int(round(float(tau_gaba_lag_ms) / float(dt_ms)))
    rws_raw = _shift_causal(ampa_mag, lag_a) + float(alpha) * _shift_causal(gaba_mag, lag_g)

    out = {
        "FR": _zscore(fr_e),
        "AMPA": _zscore(ampa_mag),
        "neg_GABA": _zscore(gaba_mag),
        "sum_I": _zscore(ampa_mag - gaba_mag),
        "sum_abs_I": _zscore(ampa_mag + gaba_mag),
        "RWS": _zscore(rws_raw),
        "_ampa_mag": ampa_mag,
        "_gaba_mag": gaba_mag,
    }
    if v_m is not None:
        vm = np.asarray(v_m, dtype=np.float64)
        out["Vm"] = _zscore(vm[:, is_e].mean(axis=1) if is_e.any() else vm.mean(axis=1))
    return out


def compute_hagen_substitute_lfp(
    spikes: np.ndarray,
    cell_types: np.ndarray,
    dt_ms: float,
    *,
    contact_depths_um: np.ndarray | None = None,
    kernel_steps: int = 80,
    ampa_max_um: float = 280.0,
    gaba_min_um: float = 300.0,
    cm_uF_cm2: float = 1.0,
    rm_ohm_cm2: float = 20000.0,
    ra_ohm_cm: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Substitute multi-depth ground truth S-GT1 via ``jaxfne.fields.kernel_lfp``.

    Uses Hagen et al. (2016) ``L23E`` reduced cable with AMPA placed on the
    apical zone (``min..ampa_max_um``) and GABA on the somatic/basal zone
    (``gaba_min_um..max``), matching Mazzoni et al. (2015) Fig. 1B asymmetric layout.
    """
    if contact_depths_um is None:
        contact_depths_um = np.linspace(60.0, 500.0, 6)
    depths = np.asarray(contact_depths_um, dtype=np.float64)
    cell = hagen2016_cell("L23E", SOURCE_BOUNDS_UM, merge=4)
    w_ampa = synapse_weights_in_depth_range(cell, float(cell.mid.min()), float(ampa_max_um))
    w_gaba = synapse_weights_in_depth_range(cell, float(gaba_min_um), float(cell.mid.max()))
    radii = 250.0 * np.sqrt((np.arange(8) + 0.5) / 8.0)

    k_ampa = synapse_kernel(
        cell, w_ampa, depths,
        tau_syn_ms=TAU_AMPA_MS, dt_ms=dt_ms, n_steps=kernel_steps,
        cm_uF_cm2=float(cm_uF_cm2), rm_ohm_cm2=float(rm_ohm_cm2), ra_ohm_cm=float(ra_ohm_cm),
        radii_um=radii, sigma_S_m=0.3, min_distance_um=15.0,
    )
    k_gaba = synapse_kernel(
        cell, w_gaba, depths,
        tau_syn_ms=TAU_GABA_MS, dt_ms=dt_ms, n_steps=kernel_steps,
        cm_uF_cm2=float(cm_uF_cm2), rm_ohm_cm2=float(rm_ohm_cm2), ra_ohm_cm=float(ra_ohm_cm),
        radii_um=radii, sigma_S_m=0.3, min_distance_um=15.0,
    )
    # Inward AMPA depolarizing (+1 nA), outward GABA hyperpolarizing (-1 nA).
    kernels = np.stack([k_ampa, -k_gaba], axis=0).astype(np.float32)

    spk = np.asarray(spikes, dtype=np.float32)
    is_e = np.asarray(cell_types) == "E"
    counts = np.stack([spk[:, is_e].sum(axis=1), spk[:, ~is_e].sum(axis=1)], axis=1)
    lfp = np.asarray(kernel_lfp(counts, kernels), dtype=np.float64)
    return lfp, depths


def _best_lag_r2(target: np.ndarray, pred: np.ndarray, max_lag_steps: int) -> tuple[float, int]:
    """Max squared Pearson correlation over integer lags in ``[-max_lag_steps, +max_lag_steps]``."""
    t_z = _zscore(target)
    if float(np.std(t_z)) <= 1e-12 or float(np.std(pred)) <= 1e-12:
        return 0.0, 0
    best_r2 = -1.0
    best_lag = 0
    n = len(t_z)
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        p_s = _shift_causal(pred, lag)
        p_z = _zscore(p_s)
        r = float(np.dot(t_z, p_z) / max(n, 1))
        r2 = r * r
        if r2 > best_r2:
            best_r2 = r2
            best_lag = lag
    return float(best_r2), int(best_lag)


def evaluate_proxy_r2(
    lfp: np.ndarray,
    proxies: dict[str, np.ndarray],
    dt_ms: float,
    *,
    discard_ms: float = 100.0,
    max_lag_ms: float = 10.0,
) -> dict[str, dict]:
    """Compute per-depth and mean ``R^2`` across depths for each proxy plus WS fit."""
    start = min(int(round(discard_ms / float(dt_ms))), max(0, lfp.shape[0] - 10))
    lfp_w = lfp[start:]
    max_lag_steps = max(0, int(round(max_lag_ms / float(dt_ms))))
    names = [k for k in proxies if not k.startswith("_")]

    summary: dict[str, dict] = {}
    for name in names:
        p_w = proxies[name][start:]
        if name == "RWS":
            # RWS has fixed delays (tau_AMPA=6 ms, tau_GABA=0 ms), evaluate at lag=0 as Eq. 4 specifies.
            r2s = [_best_lag_r2(lfp_w[:, c], p_w, 0)[0] for c in range(lfp_w.shape[1])]
        else:
            r2s = [_best_lag_r2(lfp_w[:, c], p_w, max_lag_steps)[0] for c in range(lfp_w.shape[1])]
        summary[name] = {
            "mean_r2": float(np.mean(r2s)),
            "per_depth_r2": [float(x) for x in r2s],
        }

    # Quick WS (Eq. 3) grid fit over alpha and AMPA lag on S-GT1.
    ampa_w = proxies["_ampa_mag"][start:]
    gaba_w = proxies["_gaba_mag"][start:]
    best_alphas = []
    best_r2s = []
    for c in range(lfp_w.shape[1]):
        col = lfp_w[:, c]
        col_best = -1.0
        col_alpha = 1.0
        for tau_a in (4.0, 6.0, 8.0):
            la = int(round(tau_a / float(dt_ms)))
            a_s = _shift_causal(ampa_w, la)
            for a_val in (0.5, 1.0, 1.5, 1.65, 2.0, 2.5, 3.0):
                r2, _ = _best_lag_r2(col, a_s + a_val * gaba_w, 0)
                if r2 > col_best:
                    col_best = r2
                    col_alpha = a_val
        best_alphas.append(float(col_alpha))
        best_r2s.append(float(col_best))
    summary["WS_fit"] = {
        "mean_r2": float(np.mean(best_r2s)),
        "mean_alpha": float(np.mean(best_alphas)),
        "per_depth_alpha": best_alphas,
    }
    return summary


def run_pilot(
    seed: int = 0,
    tag: str = "b8_pilot",
    out_dir: str | Path | None = None,
    *,
    n_e: int = 400,
    n_i: int = 100,
    T_s: float = 1.0,
    dt_ms: float = 0.5,
    thalamic_rate_per_ms: float = 1.5,
    signed: bool = False,
) -> dict:
    """Run an unscored B8 pilot, compute S-GT1 LFP + proxies, and write ``manifest.json``."""
    import tempfile
    import time

    import jax

    if out_dir is None:
        out_dir = Path(tempfile.gettempdir()) / "jaxfne_mazzoni2015_pilot"
    lane_kit.refuse_scored_dir(out_dir, signed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname = f"mazzoni_seed{int(seed)}_{tag}.npz"
    sha = lane_kit.git_sha(_repo_root)
    prior = lane_kit.refuse_existing(out, fname, sha, signed=signed)
    entries = {e["file"]: e for e in prior["runs"]} if prior else {}

    t0 = time.perf_counter()
    model = J.construct(
        build_spec(n_e=n_e, n_i=n_i, seed=seed),
        nt.RuntimeConfiguration(seed=int(seed), duration_ms=float(T_s) * 1000.0,
                                dt_ms=float(dt_ms), emitter="lif"),
    )
    t_construct = time.perf_counter() - t0
    sim = build_sim(thalamic_rate_per_ms=thalamic_rate_per_ms, T_s=T_s, dt_ms=dt_ms, seed=seed)
    signals = model.simulate(sim)
    t_simulate = time.perf_counter() - t0 - t_construct

    spikes = np.asarray(signals.spikes, dtype=bool)
    v_m = np.asarray(signals.V_m, dtype=np.float32)
    cell_types = np.array([str(r["cell_type"]) for r in model.neuron_table()])
    regime = activity_regime(spikes, dt_ms=dt_ms)

    proxies = compute_rws_proxies(spikes, cell_types, dt_ms, v_m=v_m)
    lfp, depths = compute_hagen_substitute_lfp(spikes, cell_types, dt_ms)
    r2_summary = evaluate_proxy_r2(lfp, proxies, dt_ms)

    tmp = out / (fname + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, lfp=lfp, rws=proxies["RWS"], depths=depths)
    os.replace(tmp, out / fname)

    backend = jax.default_backend()
    entry = {
        "seed": int(seed),
        "tag": tag,
        "file": fname,
        "n_e": int(n_e),
        "n_i": int(n_i),
        "dt_ms": float(dt_ms),
        "duration_ms": float(T_s) * 1000.0,
        "thalamic_rate_per_ms": float(thalamic_rate_per_ms),
        "dtype": "float32",
        "backend": backend,
        "ground_truth": "S-GT1: hagen2016 L23E kernel_lfp",
        "wall_s": {"construct": t_construct, "simulate": t_simulate},
        "regime": regime,
        "r2_summary": r2_summary,
    }
    entries[fname] = entry
    manifest = {
        "git_sha": sha,
        "dtype": "float32",
        "backend": backend,
        "runs": list(entries.values()),
    }
    lane_kit.write_manifest(out, "manifest.json", manifest, sha=sha)
    return entry


def _causal_design_matrix(sig_a: np.ndarray, sig_g: np.ndarray, n_taps: int) -> np.ndarray:
    """Build causal Toeplitz design matrix ``[T, 2 * n_taps + 1]`` with bias."""
    T = len(sig_a)
    cols = [np.ones(T, dtype=np.float64)]
    for k in range(n_taps):
        cols.append(_shift_causal(sig_a, k))
    for k in range(n_taps):
        cols.append(_shift_causal(sig_g, k))
    return np.column_stack(cols)


def _ols_fit(X: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Solve ``(X^T X + ridge * I) w = X^T y`` without regularizing the bias column."""
    p = X.shape[1]
    reg = np.eye(p, dtype=np.float64) * float(ridge)
    reg[0, 0] = 0.0
    xtx = X.T @ X + reg
    xty = X.T @ y
    return np.linalg.solve(xtx + 1e-12 * np.eye(p), xty)


def fit_nested_transfer_models(
    i_ampa: np.ndarray,
    i_gaba: np.ndarray,
    lfp: np.ndarray,
    dt_ms: float,
    *,
    max_delay_ms: float = 10.0,
    kernel_ms: float = 16.0,
    ridge: float = 1e-4,
) -> dict:
    """Fit nested current-to-field models M0, M1, M2 (and OLS-scaled RWS) on training data."""
    a = np.asarray(i_ampa, dtype=np.float64)
    g = np.asarray(i_gaba, dtype=np.float64)
    y = np.asarray(lfp, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    n_ch = y.shape[1]
    max_lag = max(0, int(round(float(max_delay_ms) / float(dt_ms))))
    n_taps = max(1, int(round(float(kernel_ms) / float(dt_ms))) + 1)

    # M0: instantaneous weighted sum [1, I_A(t), I_G(t)]
    X0 = np.column_stack([np.ones(len(a)), a, g])
    w_m0 = _ols_fit(X0, y, ridge=1e-10)

    # Fixed Mazzoni RWS (tau_A=6 ms, tau_G=0, alpha=1.65) scaled per depth by OLS
    rws_feat = _shift_causal(a, int(round(RWS_AMPA_LAG_MS / float(dt_ms)))) + RWS_ALPHA * g
    Xr = np.column_stack([np.ones(len(a)), rws_feat])
    w_rws = _ols_fit(Xr, y, ridge=1e-10)

    # M1: receptor-specific amplitude and delay (tau_A, tau_G in 0..max_delay_ms)
    step_inc = max(1, max_lag // 10)
    lags = list(range(0, max_lag + 1, step_inc))
    w_m1 = np.zeros((3, n_ch), dtype=np.float64)
    delays_m1 = []
    for c in range(n_ch):
        yc = y[:, c]
        best_err = float("inf")
        best_w = np.zeros(3, dtype=np.float64)
        best_pair = (0, 0)
        for la in lags:
            sa = _shift_causal(a, la)
            for lg in lags:
                X1 = np.column_stack([np.ones(len(a)), sa, _shift_causal(g, lg)])
                wc = _ols_fit(X1, yc, ridge=1e-10)
                err = float(np.mean((yc - X1 @ wc) ** 2))
                if err < best_err:
                    best_err = err
                    best_w = wc
                    best_pair = (la, lg)
        w_m1[:, c] = best_w
        delays_m1.append(best_pair)

    # M2: compartment-specific causal FIR transfer kernels K_A(z, tau), K_G(z, tau)
    X2 = _causal_design_matrix(a, g, n_taps)
    # Scale ridge relative to signal variance so FIR regularization is scale-invariant
    scale_var = max(float(np.mean(np.var(a) + np.var(g))), 1e-12)
    w_m2 = _ols_fit(X2, y, ridge=float(ridge) * len(a) * scale_var)

    return {
        "dt_ms": float(dt_ms),
        "n_taps": n_taps,
        "w_m0": w_m0,
        "w_rws": w_rws,
        "w_m1": w_m1,
        "delays_m1": delays_m1,
        "w_m2": w_m2,
    }


def predict_nested_transfer_models(
    fitted: dict,
    i_ampa: np.ndarray,
    i_gaba: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate fitted M0, M1, M2, and RWS on a held-out current trajectory."""
    a = np.asarray(i_ampa, dtype=np.float64)
    g = np.asarray(i_gaba, dtype=np.float64)
    dt_ms = float(fitted["dt_ms"])
    n_ch = fitted["w_m0"].shape[1]

    pred_m0 = np.column_stack([np.ones(len(a)), a, g]) @ fitted["w_m0"]
    rws_feat = _shift_causal(a, int(round(RWS_AMPA_LAG_MS / dt_ms))) + RWS_ALPHA * g
    pred_rws = np.column_stack([np.ones(len(a)), rws_feat]) @ fitted["w_rws"]

    pred_m1 = np.zeros((len(a), n_ch), dtype=np.float64)
    for c, (la, lg) in enumerate(fitted["delays_m1"]):
        X1 = np.column_stack([np.ones(len(a)), _shift_causal(a, la), _shift_causal(g, lg)])
        pred_m1[:, c] = X1 @ fitted["w_m1"][:, c]

    X2 = _causal_design_matrix(a, g, int(fitted["n_taps"]))
    pred_m2 = X2 @ fitted["w_m2"]

    return {"RWS": pred_rws, "M0": pred_m0, "M1": pred_m1, "M2": pred_m2}


def evaluate_heldout_fidelity(
    phi_true: np.ndarray,
    phi_pred: np.ndarray,
    dt_ms: float,
    *,
    discard_ms: float = 50.0,
    max_lag_ms: float = 15.0,
) -> dict[str, float]:
    """Evaluate amplitude (R^2, NRMSE), phase (deg), latency (ms), and spectral fidelity."""
    yt = np.asarray(phi_true, dtype=np.float64)
    yp = np.asarray(phi_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
    if yp.ndim == 1:
        yp = yp[:, None]
    start = min(int(round(float(discard_ms) / float(dt_ms))), max(0, yt.shape[0] - 16))
    yt = yt[start:]
    yp = yp[start:]

    dt_s = float(dt_ms) / 1000.0
    freqs = np.fft.rfftfreq(yt.shape[0], d=dt_s)
    max_lag_steps = max(0, int(round(float(max_lag_ms) / float(dt_ms))))

    r2s, nrmses, lat_ms, ph_low, ph_gam, psd_maes, psd_corrs = [], [], [], [], [], [], []
    m_low = (freqs >= 5.0) & (freqs < 30.0)
    m_gam = (freqs >= 30.0) & (freqs <= 80.0)
    m_spec = (freqs >= 1.0) & (freqs <= 150.0)

    for c in range(yt.shape[1]):
        yc = yt[:, c]
        pc = yp[:, c]
        y_var = float(np.sum((yc - np.mean(yc)) ** 2))
        y_norm = float(np.linalg.norm(yc))
        if y_var <= 1e-24 or y_norm <= 1e-12:
            r2s.append(1.0 if float(np.linalg.norm(pc - yc)) <= 1e-12 else 0.0)
            nrmses.append(0.0 if float(np.linalg.norm(pc - yc)) <= 1e-12 else 1.0)
            lat_ms.append(0.0)
            ph_low.append(0.0)
            ph_gam.append(0.0)
            psd_maes.append(0.0)
            psd_corrs.append(1.0)
            continue

        r2s.append(float(1.0 - np.sum((yc - pc) ** 2) / y_var))
        nrmses.append(float(np.linalg.norm(pc - yc) / y_norm))

        # Cross-correlation peak latency
        best_r = -1.0
        best_lag = 0
        yc_z = _zscore(yc)
        for lag in range(-max_lag_steps, max_lag_steps + 1):
            pz = _zscore(_shift_causal(pc, lag))
            r = float(np.dot(yc_z, pz) / max(len(yc_z), 1))
            if r > best_r:
                best_r = r
                best_lag = lag
        lat_ms.append(abs(float(best_lag) * float(dt_ms)))

        # Spectral & phase fidelity
        fy = np.fft.rfft(yc - np.mean(yc))
        fp = np.fft.rfft(pc - np.mean(pc))
        cross = fy * np.conj(fp)
        if m_low.any():
            ph_low.append(float(np.mean(np.abs(np.angle(cross[m_low], deg=True)))))
        if m_gam.any():
            ph_gam.append(float(np.mean(np.abs(np.angle(cross[m_gam], deg=True)))))

        py = np.log10(np.maximum(np.abs(fy[m_spec]) ** 2, 1e-24))
        pp = np.log10(np.maximum(np.abs(fp[m_spec]) ** 2, 1e-24))
        psd_maes.append(float(np.mean(np.abs(py - pp))))
        if float(np.std(py)) > 1e-12 and float(np.std(pp)) > 1e-12:
            psd_corrs.append(float(np.corrcoef(py, pp)[0, 1]))
        else:
            psd_corrs.append(0.0)

    return {
        "r2": float(np.mean(r2s)),
        "nrmse": float(np.mean(nrmses)),
        "latency_err_ms": float(np.mean(lat_ms)),
        "phase_err_low_deg": float(np.mean(ph_low)) if ph_low else 0.0,
        "phase_err_gamma_deg": float(np.mean(ph_gam)) if ph_gam else 0.0,
        "log10_psd_mae": float(np.mean(psd_maes)),
        "psd_corr": float(np.mean(psd_corrs)),
    }


def build_cable_operators(
    *,
    contact_depths_um: np.ndarray | None = None,
    ampa_max_um: float = 280.0,
    gaba_min_um: float = 300.0,
    cm_uF_cm2: float = 1.0,
    rm_ohm_cm2: float = 20000.0,
    ra_ohm_cm: float = 150.0,
    sigma_S_m: float = 0.3,
    min_distance_um: float = 15.0,
) -> dict:
    """Build exact passive cable ``(C, G, L_eff, B_syn)`` matching ``kernel_lfp.py`` units."""
    from jaxfne.fields import line_source_matrix

    if contact_depths_um is None:
        contact_depths_um = np.linspace(60.0, 500.0, 6)
    depths = np.asarray(contact_depths_um, dtype=np.float64)
    cell = hagen2016_cell("L23E", SOURCE_BOUNDS_UM, merge=4)
    w_ampa = synapse_weights_in_depth_range(cell, float(cell.mid.min()), float(ampa_max_um))
    w_gaba = synapse_weights_in_depth_range(cell, float(gaba_min_um), float(cell.mid.max()))
    radii = 250.0 * np.sqrt((np.arange(8) + 0.5) / 8.0)

    n = cell.n_comp
    c_nF = float(cm_uF_cm2) * cell.area_cm2 * 1e3
    gl_uS = cell.area_cm2 / float(rm_ohm_cm2) * 1e6
    r_half = float(ra_ohm_cm) * (cell.length * 1e-4 / 2.0) / (np.pi * (cell.diam * 1e-4 / 2.0) ** 2)
    lap = np.zeros((n, n), dtype=np.float64)
    for k, p in enumerate(cell.parent):
        if p >= 0:
            g = 1e6 / (r_half[k] + r_half[p])
            lap[k, k] += g
            lap[p, p] += g
            lap[k, p] -= g
            lap[p, k] -= g

    C = np.diag(c_nF)
    G = np.diag(gl_uS) + lap
    L_ls = line_source_matrix(
        cell, depths, radii_um=radii, sigma_S_m=float(sigma_S_m), min_distance_um=float(min_distance_um),
    )
    L_eff = -L_ls @ lap
    B_syn = np.column_stack([w_ampa, -w_gaba])
    return {"cell": cell, "depths": depths, "C": C, "G": G, "L_eff": L_eff, "B_syn": B_syn}


def cable_modal_decomposition(ops: dict) -> dict:
    """Solve ``G u_k = mu_k C u_k`` and compute modal residues ``R_k = (L_eff u_k)(u_k^T B_syn)``."""
    import scipy.linalg

    C, G = ops["C"], ops["G"]
    L_eff, B_syn = ops["L_eff"], ops["B_syn"]
    mu, U = scipy.linalg.eigh(G, C)  # u_j^T C u_k = delta_jk, mu in ms^-1
    tau_ms = 1.0 / np.maximum(mu, 1e-12)

    # R_k has shape [n_comp, n_contacts, 2]
    LU = L_eff @ U          # [n_contacts, n_comp]
    UB = U.T @ B_syn        # [n_comp, 2]
    residues = np.einsum("ck,kr->kcr", LU, UB)
    h2_energy = np.linalg.norm(residues.reshape(len(mu), -1), axis=1) / np.sqrt(2.0 * np.maximum(mu, 1e-12))
    total_e2 = float(np.sum(h2_energy ** 2))
    energy_frac = (h2_energy ** 2) / max(total_e2, 1e-24)

    # Order nonzero modes by H2 energy descending (mode 0 is uniform charging mode).
    ranked = np.argsort(-h2_energy)
    return {
        "mu_ms_inv": mu,
        "tau_ms": tau_ms,
        "U": U,
        "residues": residues,
        "h2_energy": h2_energy,
        "energy_frac": energy_frac,
        "ranked_indices": ranked,
        "uniform_mode_residue_norm": float(np.linalg.norm(residues[0])),
    }


def _filter_exponential_mode(sig: np.ndarray, mu: float, dt_ms: float) -> np.ndarray:
    """Exact ZOH exponential filter for ``dz/dt = -mu z + sig(t)``."""
    x = np.asarray(sig, dtype=np.float64)
    a = float(np.exp(-float(mu) * float(dt_ms)))
    b = (1.0 - a) / float(mu)
    z = np.empty_like(x)
    cur = 0.0
    for t in range(len(x)):
        cur = a * cur + b * x[t]
        z[t] = cur
    return z


def fit_m3_modal_transfer(
    i_ampa: np.ndarray,
    i_gaba: np.ndarray,
    lfp: np.ndarray,
    dt_ms: float,
    modal: dict,
    *,
    n_modes: int = 2,
    ridge: float = 1e-6,
) -> dict:
    """Fit physically constrained M3 reduced-order transfer on top-K cable modes."""
    a = np.asarray(i_ampa, dtype=np.float64)
    g = np.asarray(i_gaba, dtype=np.float64)
    y = np.asarray(lfp, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    # Select top-K modes with non-negligible residue
    nz_ranked = [int(idx) for idx in modal["ranked_indices"] if modal["h2_energy"][idx] > 1e-12]
    sel = nz_ranked[:int(n_modes)]
    mus = [float(modal["mu_ms_inv"][idx]) for idx in sel]

    cols = [np.ones(len(a), dtype=np.float64)]
    for mu in mus:
        cols.append(_filter_exponential_mode(a, mu, dt_ms))
        cols.append(_filter_exponential_mode(g, mu, dt_ms))
    X = np.column_stack(cols)
    scale_var = max(float(np.mean(np.var(X[:, 1:], axis=0))), 1e-12) if X.shape[1] > 1 else 1.0
    w = _ols_fit(X, y, ridge=float(ridge) * len(a) * scale_var)
    return {
        "dt_ms": float(dt_ms),
        "selected_modes": sel,
        "mus_ms_inv": mus,
        "taus_ms": [1.0 / mu for mu in mus],
        "w_m3": w,
        "n_params_per_depth": int(X.shape[1]),
    }


def predict_m3_modal_transfer(fitted_m3: dict, i_ampa: np.ndarray, i_gaba: np.ndarray) -> np.ndarray:
    """Evaluate fitted M3 modal transfer on held-out receptor currents."""
    a = np.asarray(i_ampa, dtype=np.float64)
    g = np.asarray(i_gaba, dtype=np.float64)
    dt_ms = float(fitted_m3["dt_ms"])
    cols = [np.ones(len(a), dtype=np.float64)]
    for mu in fitted_m3["mus_ms_inv"]:
        cols.append(_filter_exponential_mode(a, mu, dt_ms))
        cols.append(_filter_exponential_mode(g, mu, dt_ms))
    return np.column_stack(cols) @ fitted_m3["w_m3"]


def exact_h2_truncation_metrics(modal: dict, k_list: tuple[int, ...] = (1, 2, 3)) -> dict:
    """Compute exact Gram-matrix H2 norm and truncation error including modal cross-terms.

    For ``H_S(w) = sum_{k in S} R_k / (mu_k + i*w)``, Parseval's theorem gives
    ``||H_S||_{H2}^2 = sum_{j,k in S} tr(R_j^T R_k) / (mu_j + mu_k)``.
    """
    mu = np.asarray(modal["mu_ms_inv"], dtype=np.float64)
    R = np.asarray(modal["residues"], dtype=np.float64).reshape(len(mu), -1)
    gram = (R @ R.T) / (mu[:, None] + mu[None, :])
    total_h2_sq = float(np.sum(gram))
    diag_total_sq = float(np.sum(np.diag(gram)))
    nz_ranked = [int(idx) for idx in modal["ranked_indices"] if modal["h2_energy"][idx] > 1e-12]

    by_k = {}
    for k in k_list:
        sel = nz_ranked[:int(k)]
        rem = [i for i in range(len(mu)) if i not in sel]
        kept_h2_sq = float(np.sum(gram[np.ix_(sel, sel)])) if sel else 0.0
        err_h2_sq = float(np.sum(gram[np.ix_(rem, rem)])) if rem else 0.0
        rel_h2_err = float(np.sqrt(max(err_h2_sq, 0.0) / max(total_h2_sq, 1e-24)))
        diag_frac = float(np.sum(np.diag(gram)[sel]) / max(diag_total_sq, 1e-24)) if sel else 0.0
        by_k[int(k)] = {
            "rel_h2_err": rel_h2_err,
            "exact_h2_energy_captured": float(1.0 - rel_h2_err ** 2),
            "exact_kept_over_total": float(kept_h2_sq / max(total_h2_sq, 1e-24)),
            "diagonal_only_frac": diag_frac,
        }
    return {
        "total_h2_sq": total_h2_sq,
        "diag_only_h2_sq": diag_total_sq,
        "by_k": by_k,
    }


def compute_mazzoni_table4_cable_lfp(
    spikes: np.ndarray,
    cell_types: np.ndarray,
    dt_ms: float,
    *,
    contact_depths_um: np.ndarray | None = None,
    kernel_steps: int = 80,
    rm_ohm_cm2: float = 30000.0,
    ra_ohm_cm: float = 150.0,
    cm_uF_cm2: float = 1.0,
    gaba_min_um: float = 300.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Mazzoni et al. (2015) Table 4 multicompartment layout ``M-GT1``.

    Uses pyramidal passive parameters (``Rm=30000 ohm*cm^2``, ``Ra=150 ohm*cm``,
    ``Cm=1.0 uF/cm^2``) with homogeneous AMPA synapses across the full dendritic
    span (``min..max``) and perisomatic GABA (``gaba_min_um..max``).
    """
    cell = hagen2016_cell("L23E", SOURCE_BOUNDS_UM, merge=4)
    return compute_hagen_substitute_lfp(
        spikes,
        cell_types,
        dt_ms,
        contact_depths_um=contact_depths_um,
        kernel_steps=kernel_steps,
        ampa_max_um=float(cell.mid.max()) + 1e-6,
        gaba_min_um=float(gaba_min_um),
        cm_uF_cm2=float(cm_uF_cm2),
        rm_ohm_cm2=float(rm_ohm_cm2),
        ra_ohm_cm=float(ra_ohm_cm),
    )


def evaluate_complex_cross_spectral_agreement(
    phi_true: np.ndarray,
    phi_pred: np.ndarray,
    dt_ms: float,
    *,
    low_band: tuple[float, float] = (2.0, 15.0),
    gamma_band: tuple[float, float] = (30.0, 80.0),
    window_ms: float = 204.8,
    nperseg: int | None = None,
) -> dict[str, float | list[float]]:
    """Evaluate complex cross-spectral coherence and gamma phase error across depths."""
    from scipy.signal import csd, welch

    y_true = np.asarray(phi_true, dtype=np.float64)
    y_pred = np.asarray(phi_pred, dtype=np.float64)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    fs = 1000.0 / float(dt_ms)
    target_seg = int(nperseg) if nperseg is not None else int(round(float(window_ms) / float(dt_ms)))
    n_seg = max(16, min(target_seg, y_true.shape[0]))
    n_ch = y_true.shape[1]

    coh_low_list: list[float] = []
    coh_gamma_list: list[float] = []
    complex_corr_gamma_list: list[float] = []
    per_depth_phase_deg: list[float] = []

    for c in range(n_ch):
        xt = y_true[:, c] - np.mean(y_true[:, c])
        yp = y_pred[:, c] - np.mean(y_pred[:, c])
        freqs, sxx = welch(xt, fs=fs, nperseg=n_seg)
        _, syy = welch(yp, fs=fs, nperseg=n_seg)
        _, sxy = csd(xt, yp, fs=fs, nperseg=n_seg)
        coh = (np.abs(sxy) ** 2) / np.maximum(sxx * syy, 1e-24)

        m_low = (freqs >= float(low_band[0])) & (freqs <= float(low_band[1]))
        m_gam = (freqs >= float(gamma_band[0])) & (freqs <= float(gamma_band[1]))
        coh_low_list.append(float(np.mean(coh[m_low])) if np.any(m_low) else 0.0)
        coh_gamma_list.append(float(np.mean(coh[m_gam])) if np.any(m_gam) else 0.0)

        if np.any(m_gam):
            sxy_g = sxy[m_gam]
            denom_g = float(np.sqrt(np.sum(sxx[m_gam]) * np.sum(syy[m_gam])))
            complex_corr_gamma_list.append(float(np.abs(np.sum(sxy_g)) / max(denom_g, 1e-24)))
            mean_vec = np.sum(sxy_g)
            phase_deg = float(np.degrees(np.angle(mean_vec))) if np.abs(mean_vec) > 1e-24 else 0.0
            per_depth_phase_deg.append(phase_deg)
        else:
            complex_corr_gamma_list.append(0.0)
            per_depth_phase_deg.append(0.0)

    angles_rad = np.radians(np.asarray(per_depth_phase_deg, dtype=np.float64))
    resultant = np.mean(np.exp(1j * angles_rad))
    return {
        "coherence_low": float(np.mean(coh_low_list)),
        "coherence_gamma": float(np.mean(coh_gamma_list)),
        "circ_phase_err_gamma_deg": float(np.degrees(np.angle(resultant))),
        "abs_phase_err_gamma_deg": float(np.mean(np.abs(per_depth_phase_deg))),
        "phase_resultant_gamma": float(np.abs(resultant)),
        "complex_corr_gamma": float(np.mean(complex_corr_gamma_list)),
        "per_depth_gamma_phase_deg": per_depth_phase_deg,
    }


def evaluate_dryad_j5r51_reference(dryad_dir: str | Path) -> dict[str, object]:
    """Load and summarize Dryad ``dryad.j5r51`` reference LFP files when present locally.

    Dryad API v2 metadata confirms ``electrode_LFP15.out`` (8,242,400 B) and
    ``lfp_15.1.out`` (18,686,712 B) at 20 kHz, while download endpoints currently
    return HTTP 401/403 without an interactive browser/token.
    """
    base = Path(dryad_dir)
    expected = {
        "electrode_LFP15.out": {
            "bytes": 8242400,
            "sha256": "cbe761d5658f212de8ab966eb565fde6aebae59aa39614393efdc09fa5abe4ea",
        },
        "lfp_15.1.out": {
            "bytes": 18686712,
            "sha256": "3b7ca8efaf6773e55b3d0e42e033d6fa2e92a0240c8f32dc27d062df201bd76d",
        },
    }
    present = {name: (base / name) for name in expected if (base / name).is_file()}
    if not present:
        return {
            "available": False,
            "reason": "Dryad API v2 download returns HTTP 401/403 without interactive token; files not present locally",
            "expected_files": expected,
        }
    summaries: dict[str, object] = {}
    for name, path in present.items():
        arr = np.loadtxt(path, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        summaries[name] = {
            "n_samples": int(arr.shape[0]),
            "n_channels": int(arr.shape[1]),
            "dt_ms": 0.05,
            "std_per_channel": [float(x) for x in np.std(arr, axis=0)],
        }
    return {"available": True, "files": summaries}


def evaluate_timestep_sensitivity_matched_grid(
    spikes_fine_fit: np.ndarray,
    spikes_fine_test: np.ndarray,
    cell_types: np.ndarray,
    *,
    dt_fine_ms: float = 0.05,
    dts_ms: tuple[float, ...] = (0.05, 0.1, 0.2),
    burn_ms: float = 100.0,
    cm_uF_cm2: float = 2.0,
    rm_ohm_cm2: float = 20000.0,
    ra_ohm_cm: float = 600.0,
    ampa_max_um: float = 120.0,
) -> dict[str, object]:
    """Evaluate LFP operator & M3_K3 timestep sensitivity on identical spike inputs and matched grid.

    Aggregates identical fine-grid spike realizations (``dt_fine_ms``) onto each
    ``dt`` in ``dts_ms``, fits ``M3_K3`` at ``dt``, and projects both true and
    predicted LFPs onto the coarsest observation grid ``dt_obs = max(dts_ms)``.
    """
    dts = tuple(sorted(float(d) for d in dts_ms))
    dt_obs = max(dts)
    max_factor = int(round(dt_obs / float(dt_fine_ms)))
    n_fit = (spikes_fine_fit.shape[0] // max_factor) * max_factor
    n_test = (spikes_fine_test.shape[0] // max_factor) * max_factor
    spk_fit_base = np.asarray(spikes_fine_fit[:n_fit], dtype=np.float64)
    spk_test_base = np.asarray(spikes_fine_test[:n_test], dtype=np.float64)

    ops = build_cable_operators(
        cm_uF_cm2=cm_uF_cm2, rm_ohm_cm2=rm_ohm_cm2, ra_ohm_cm=ra_ohm_cm, ampa_max_um=ampa_max_um
    )
    mod = cable_modal_decomposition(ops)

    def _agg_spikes(spk: np.ndarray, dt: float) -> np.ndarray:
        k = int(round(dt / float(dt_fine_ms)))
        if k == 1:
            return spk.copy()
        return spk.reshape(spk.shape[0] // k, k, spk.shape[1]).sum(axis=1)

    def _to_obs_grid(arr: np.ndarray, dt: float) -> np.ndarray:
        k = int(round(dt_obs / dt))
        if k == 1:
            return arr
        m = (arr.shape[0] // k) * k
        return arr[:m].reshape(m // k, k, arr.shape[1]).mean(axis=1)

    per_dt: dict[str, dict[str, object]] = {}
    fine_obs_ref: np.ndarray | None = None
    spike_totals: list[float] = []

    for dt in dts:
        sf = _agg_spikes(spk_fit_base, dt)
        st = _agg_spikes(spk_test_base, dt)
        spike_totals.append(float(st.sum()))
        k_steps = max(80, int(round(16.0 / dt)))
        burn = int(round(float(burn_ms) / dt))

        lfp_f, _ = compute_hagen_substitute_lfp(
            sf, cell_types, dt, kernel_steps=k_steps,
            cm_uF_cm2=cm_uF_cm2, rm_ohm_cm2=rm_ohm_cm2, ra_ohm_cm=ra_ohm_cm, ampa_max_um=ampa_max_um,
        )
        lfp_t, _ = compute_hagen_substitute_lfp(
            st, cell_types, dt, kernel_steps=k_steps,
            cm_uF_cm2=cm_uF_cm2, rm_ohm_cm2=rm_ohm_cm2, ra_ohm_cm=ra_ohm_cm, ampa_max_um=ampa_max_um,
        )
        pf = compute_rws_proxies(sf, cell_types, dt)
        pt = compute_rws_proxies(st, cell_types, dt)

        m3 = fit_m3_modal_transfer(pf["_ampa_mag"][burn:], pf["_gaba_mag"][burn:], lfp_f[burn:], dt, mod, n_modes=3)
        pred_t = predict_m3_modal_transfer(m3, pt["_ampa_mag"][burn:], pt["_gaba_mag"][burn:])

        true_obs = _to_obs_grid(lfp_t[burn:], dt)
        pred_obs = _to_obs_grid(pred_t, dt)
        if fine_obs_ref is None:
            fine_obs_ref = true_obs
            lfp_vs_fine_r2 = 1.0
        else:
            m = min(len(true_obs), len(fine_obs_ref))
            denom = float(np.sum((fine_obs_ref[:m] - np.mean(fine_obs_ref[:m], axis=0, keepdims=True)) ** 2))
            lfp_vs_fine_r2 = float(1.0 - np.sum((true_obs[:m] - fine_obs_ref[:m]) ** 2) / max(denom, 1e-24))

        key = f"dt_{str(dt).replace('.', 'p')}ms"
        per_dt[key] = {
            "dt_ms": dt,
            "lfp_vs_fine_r2_matched_grid": lfp_vs_fine_r2,
            "m3_k3_matched_grid": {
                **evaluate_heldout_fidelity(true_obs, pred_obs, dt_obs),
                "cross_spec": evaluate_complex_cross_spectral_agreement(true_obs, pred_obs, dt_obs, window_ms=204.8),
            },
        }

    return {
        "observation_grid_dt_ms": dt_obs,
        "input_spike_totals_equal": bool(max(spike_totals) - min(spike_totals) < 1e-6),
        "per_dt": per_dt,
    }
