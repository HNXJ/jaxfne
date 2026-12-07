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
    tau_sra_ms=100.0,
    delta_sra_mV=0.0,
)


def build_spec(n_e: int = 400, n_i: int = 100, *, seed: int = 0, w_scale: float = 1.0):
    """Build the Mazzoni et al. (2015) E/I LIF network via ``NeuronalTensor``."""
    del seed  # wiring uses RuntimeConfiguration seed at construct time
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
                                   emitter_params=dict(_LIF_E), drive=0.0),
                nt.NeuronType.make("I", fraction=frac_i, emitter="lif",
                                   emitter_params=dict(_LIF_I), drive=0.0),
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
) -> tuple[np.ndarray, np.ndarray]:
    """Substitute multi-depth ground truth S-GT1 via ``jaxfne.fields.kernel_lfp``.

    Uses Hagen et al. (2016) ``L23E`` reduced cable with AMPA distributed across
    the full dendritic tree and GABA restricted to the lower/somatic zone
    (300..max um), matching Mazzoni et al. (2015) Fig. 1B asymmetric layout.
    """
    if contact_depths_um is None:
        contact_depths_um = np.linspace(60.0, 500.0, 6)
    depths = np.asarray(contact_depths_um, dtype=np.float64)
    cell = hagen2016_cell("L23E", SOURCE_BOUNDS_UM, merge=4)
    w_ampa = synapse_weights_in_depth_range(cell, float(cell.mid.min()), 280.0)
    w_gaba = synapse_weights_in_depth_range(cell, 300.0, float(cell.mid.max()))
    radii = 250.0 * np.sqrt((np.arange(8) + 0.5) / 8.0)

    k_ampa = synapse_kernel(
        cell, w_ampa, depths,
        tau_syn_ms=TAU_AMPA_MS, dt_ms=dt_ms, n_steps=kernel_steps,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
        radii_um=radii, sigma_S_m=0.3, min_distance_um=15.0,
    )
    k_gaba = synapse_kernel(
        cell, w_gaba, depths,
        tau_syn_ms=TAU_GABA_MS, dt_ms=dt_ms, n_steps=kernel_steps,
        cm_uF_cm2=1.0, rm_ohm_cm2=20000.0, ra_ohm_cm=150.0,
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
    out_dir: str | Path = "/home/hamm/.cache/claude-tmp/track2_pilots/mazzoni2015",
    *,
    n_e: int = 400,
    n_i: int = 100,
    T_s: float = 1.0,
    dt_ms: float = 0.5,
    thalamic_rate_per_ms: float = 1.5,
    signed: bool = False,
) -> dict:
    """Run an unscored B8 pilot, compute S-GT1 LFP + proxies, and write ``manifest.json``."""
    import time

    import jax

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
