"""Destexhe 2009 Figs. 1D and 6B recovery runner (PREREG_recovery_1d6b.md).

Uses direct jaxfne imports (no oracle imports, no spec_from_file_location).
Runs CPU float32 and writes scores/recovery_1d6b_score.json.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jaxfne as jtfne  # noqa: E402
from jaxfne._construct_adex import adex_kernel_args  # noqa: E402
from jaxfne.adex_destexhe import (  # noqa: E402
    DESTEXHE_CELL_DEFAULTS,
    apply_destexhe_params,
    subset_drive_kwargs,
)
from jaxfne.analysis import (  # noqa: E402
    cv_isi,
    mean_rate_hz,
    pairwise_cc_binned_disjoint,
)
from jaxfne.emitters_adex import AdExParams, simulate_adex  # noqa: E402
from scripts import lane_kit  # noqa: E402

assert "site-packages" not in jtfne.__file__, "must run checkout jaxfne"

_HERE = Path(__file__).resolve().parent
FIG1_JSON = _HERE.parent / "figs1_4" / "fig1_digitized.json"
OUT_JSON = _HERE / "scores" / "recovery_1d6b_score.json"

FIELDS = (
    "C_pF",
    "gL_nS",
    "EL_mV",
    "VT_mV",
    "Delta_mV",
    "Vreset_mV",
    "tauw_ms",
    "a_nS",
    "b_pA",
    "Tref_ms",
    "Vpeak_mV",
)

# 1D frozen protocol
ONSET_MS = 200.0
PULSE_MS = 400.0
TOTAL_MS = 1000.0
AMP_PA = 250.0
DT_MS = 0.1
REC_1D_CHANGES = {"Vpeak_mV": -40.0, "VT_mV": -48.0, "a_nS": 30.0}
SENS_1D_VPEAK_ONLY = {"Vpeak_mV": -40.0}

# 6B frozen protocol
N_RS = 1600
N_FS = 400
P_CONN = 0.02
GE_NS = 6.0
GI_BASE_NS = 67.0
GI_REC_NS = 75.0
RS_B_WEAK_PA = 5.0
RS_B_STRONG_PA = 40.0
KICK_MS = 50.0
KICK_FRAC = 0.25
KICK_RATE_HZ = 286.0
FREE_T_S = 10.0
HELDOUT_SEEDS_6B = (20, 21, 22, 23, 24)
CONTROL_SEEDS_6B = (20, 21)
TARGET_CV = 2.47
TARGET_CC = 0.005
TOL_E_CV = 0.05
TOL_ABS_CC = 0.01


def _single_run_1d(row: dict[str, float], current_pA: float, *, dt_ms: float = DT_MS):
    cols = {k: jnp.asarray([row[k]], dtype=jnp.float32) for k in FIELDS}
    steps = int(round(TOTAL_MS / dt_ms))
    lo = int(round(ONSET_MS / dt_ms))
    hi = int(round((ONSET_MS + PULSE_MS) / dt_ms))
    stim = np.zeros((steps, 1), dtype=np.float32)
    stim[lo:hi, 0] = current_pA
    out = simulate_adex(
        AdExParams(labels=("x",), **cols),
        n_steps=steps,
        dt_ms=dt_ms,
        receptor_reversal_mV=(),
        receptor_tau_ms=(),
        decay="exp",
        I_ext_pA=stim,
        record_v=True,
    )
    return np.asarray(out["spikes"])[:, 0], np.asarray(out["V_mV"])[:, 0]


def _trace_metrics_1d(row: dict[str, float], protocol: str, *, dt_ms: float = DT_MS):
    amp = AMP_PA if protocol == "depol" else -AMP_PA
    sp, v = _single_run_1d(row, amp, dt_ms=dt_ms)
    t = np.flatnonzero(sp) * dt_ms - ONSET_MS
    rest = float(v[int(round(ONSET_MS / dt_ms)) - 1])
    return {
        "spike_ms": [round(float(s), 1) for s in t],
        "reset_minus_rest_mV": round(float(row["Vreset_mV"]) - rest, 2),
        "v_min_mV": round(float(v.min()) - rest, 2),
        "rest_mV": round(rest, 2),
        "finite": bool(np.isfinite(v).all()),
    }


def _isi(spikes: list[float], pulse_ms: float) -> np.ndarray:
    return np.diff([s for s in spikes if s <= pulse_ms + 5.0])


def _ratio(spikes: list[float], pulse_ms: float) -> float | None:
    isi = _isi(spikes, pulse_ms)
    return float(isi[-1] / isi[0]) if isi.size >= 2 else None


def score_1d(row: dict[str, float], paper_1d: dict) -> dict:
    md = _trace_metrics_1d(row, "depol")
    mh = _trace_metrics_1d(row, "hyper")
    pd, ph = paper_1d["depol"], paper_1d["hyper"]
    ms, ps = md["spike_ms"], pd["spike_ms"]
    n, y = len(ms), len(ps)
    first = ms[0] if ms else None
    zi, yi = _isi(ms, PULSE_MS), _isi(ps, PULSE_MS)
    zm = round(float(zi.mean()), 2) if zi.size else None
    ym = round(float(yi.mean()), 2)
    r = _ratio(ms, PULSE_MS)
    zr = [s - PULSE_MS for s in mh["spike_ms"] if s > PULSE_MS]
    yr = [s - PULSE_MS for s in ph["spike_ms"] if s > PULSE_MS - 10.0]

    checks = [
        {"id": "D1 spikes", "model": n, "paper": y, "pass": abs(n - y) <= max(1, round(0.1 * y))},
        {
            "id": "D2 first spike ms",
            "model": first,
            "paper": ps[0],
            "pass": first is not None and abs(first - ps[0]) <= max(5.0, 0.15 * ps[0]),
        },
        {
            "id": "D3 mean ISI ms",
            "model": zm,
            "paper": ym,
            "pass": zm is not None and abs(zm - ym) <= 0.15 * ym,
        },
        {
            "id": "D4 reset - rest mV",
            "model": md["reset_minus_rest_mV"],
            "paper": pd["reset_minus_rest_mV"],
            "pass": abs(md["reset_minus_rest_mV"] - pd["reset_minus_rest_mV"]) <= 2.0,
        },
        {"id": "H1 rebound spikes", "model": len(zr), "paper": len(yr), "pass": abs(len(zr) - len(yr)) <= 1},
        {
            "id": "H2 rebound latency ms",
            "model": round(zr[0], 1) if zr else None,
            "paper": round(yr[0], 1),
            "pass": bool(zr) and abs(zr[0] - yr[0]) <= max(10.0, 0.25 * abs(yr[0])),
        },
        {
            "id": "H3 min V - rest mV",
            "model": mh["v_min_mV"],
            "paper": ph["v_min_mV"],
            "pass": abs(mh["v_min_mV"] - ph["v_min_mV"]) <= 0.15 * abs(ph["v_min_mV"]),
        },
    ]
    claim = r is not None and r >= 1.2 and len(zr) >= 1
    all_quant = all(c["pass"] for c in checks)
    return {
        "params": {k: float(row[k]) for k in FIELDS},
        "isi_ratio": None if r is None else round(r, 4),
        "rebound_count": len(zr),
        "claim_pass": bool(claim),
        "all_quant_pass": bool(all_quant),
        "verdict": "PASS" if (claim and all_quant) else ("PARTIAL" if claim else "FAIL"),
        "checks": checks,
        "model": {"depol": md, "hyper": mh},
    }


def run_6b_one(
    seed: int,
    *,
    ge_nS: float = GE_NS,
    gi_nS: float = GI_REC_NS,
    rs_b_pA: float = RS_B_WEAK_PA,
    kick_weight_nS: float = GE_NS,
) -> dict:
    t0 = time.time()
    n = N_RS + N_FS
    frac_e = N_RS / n
    cfg = (
        jtfne.Configuration()
        .network(name="destexhe-cortex", n=n, cell_types={"E": frac_e, "PV": 1.0 - frac_e})
        .emitter(family="adex", adex_decay="exp", adex_step_order="default")
        .mechanisms(name="ampa", kind="receptor", params={"tau_ms": 5.0, "reversal_mV": 0.0})
        .mechanisms(name="gaba", kind="receptor", params={"tau_ms": 10.0, "reversal_mV": -80.0})
    )
    for name, pre, post, w, mech in (
        ("rs_rs", "E", "E", ge_nS, "ampa"),
        ("rs_fs", "E", "PV", ge_nS, "ampa"),
        ("fs_rs", "PV", "E", gi_nS, "gaba"),
        ("fs_fs", "PV", "PV", gi_nS, "gaba"),
    ):
        cfg = cfg.connections(
            name=name,
            source={"cell_type": pre},
            target={"cell_type": post},
            probability=float(P_CONN),
            weight=float(w),
            mechanism=mech,
            delay_ms=DT_MS,
            sampling="capped_bernoulli",
        )
    model = apply_destexhe_params(
        jtfne.construct(cfg.connectivity(edge_seed=int(seed))),
        {"E": "RSweak", "PV": "FS"},
    )
    em = model.params["emitter"]
    labels = np.array(em.labels)
    b_arr = np.array(em.b_pA)
    b_arr[labels == "E"] = float(rs_b_pA)
    params = dict(model.params)
    params["emitter"] = em._replace(b_pA=jnp.asarray(b_arr))
    model = dataclasses.replace(model, params=params)

    kick_steps = int(round(KICK_MS / DT_MS))
    free_steps = int(round(FREE_T_S * 1000.0 / DT_MS))
    drive = {
        "n_sources": 1,
        "rate_hz": float(KICK_RATE_HZ),
        "weight_nS": float(kick_weight_nS),
        "mechanism": "ampa",
        "target_cell_types": ["E"],
        "delay_ms": DT_MS,
        "seed": int(seed),
        "t_start_ms": 0.0,
        "t_stop_ms": KICK_MS,
    }
    sim = jtfne.Simulation(
        duration_ms=KICK_MS + FREE_T_S * 1000.0,
        dt_ms=DT_MS,
        poisson_drive=drive,
    )
    kwargs = adex_kernel_args(model, DT_MS, dtype=sim.resolved_runtime.actual_dtype)
    drive_kwargs = subset_drive_kwargs(model, sim, KICK_FRAC)
    out = simulate_adex(
        **kwargs,
        **drive_kwargs,
        n_steps=kick_steps + free_steps,
        dt_ms=DT_MS,
        record_v=False,
    )
    jax.block_until_ready(out["spikes"])
    sp = np.asarray(out["spikes"])[kick_steps:]
    wall_s = time.time() - t0

    alive = bool(sp[-int(round(1000.0 / DT_MS)) :, :].sum() > 0)
    fired = np.flatnonzero(sp.any(axis=1))
    last_spike_s = float(fired[-1] * DT_MS / 1000.0) if fired.size else 0.0
    cv = float(cv_isi(sp, DT_MS))
    cc = float(pairwise_cc_binned_disjoint(sp, DT_MS, seed=seed))
    rate = float(mean_rate_hz(sp, DT_MS))
    rs_rate = float(mean_rate_hz(sp[:, labels == "E"], DT_MS))
    fs_rate = float(mean_rate_hz(sp[:, labels == "PV"], DT_MS))

    active_cc = None
    active_end_ms = 0.0
    if fired.size:
        width = int(round(5.0 / DT_MS))
        end = min((int(fired[-1]) // width + 1) * width, sp.shape[0])
        active_end_ms = end * DT_MS
        raw_cc = float(pairwise_cc_binned_disjoint(sp[:end], DT_MS, seed=seed))
        active_cc = raw_cc if math.isfinite(raw_cc) else None

    e_cv = abs(cv - TARGET_CV) / TARGET_CV if math.isfinite(cv) else None
    abs_cc = abs(cc - TARGET_CC) if math.isfinite(cc) else None
    pass_e2 = e_cv is not None and e_cv <= TOL_E_CV
    pass_e3 = abs_cc is not None and abs_cc <= TOL_ABS_CC
    return {
        "seed": int(seed),
        "ge_nS": float(ge_nS),
        "gi_nS": float(gi_nS),
        "rs_b_pA": float(rs_b_pA),
        "alive_last_s": alive,
        "last_spike_s": round(last_spike_s, 4),
        "cv_isi": round(cv, 4) if math.isfinite(cv) else None,
        "e_cv": round(e_cv, 5) if e_cv is not None else None,
        "cc": round(cc, 5) if math.isfinite(cc) else None,
        "abs_cc_err": round(abs_cc, 5) if abs_cc is not None else None,
        "active_window_end_ms": round(active_end_ms, 1),
        "active_window_cc": round(active_cc, 5) if active_cc is not None else None,
        "mean_rate_hz": round(rate, 2),
        "rs_rate_hz": round(rs_rate, 2),
        "fs_rate_hz": round(fs_rate, 2),
        "E1_alive": alive,
        "E2_cv_pass": bool(pass_e2),
        "E3_cc_pass": bool(pass_e3),
        "pass": bool(alive and pass_e2 and pass_e3),
        "wall_s": round(wall_s, 1),
    }


def main() -> None:
    paper_1d = json.loads(FIG1_JSON.read_text(encoding="utf-8"))["fig1"]["1D"]
    base_1d = dict(DESTEXHE_CELL_DEFAULTS["LTS"])
    rec_1d_row = dict(base_1d, **REC_1D_CHANGES)
    k3_1d_row = dict(rec_1d_row, a_nS=0.0)
    vpk_1d_row = dict(base_1d, **SENS_1D_VPEAK_ONLY)

    res_1d_base = score_1d(base_1d, paper_1d)
    res_1d_rec = score_1d(rec_1d_row, paper_1d)
    res_1d_k3 = score_1d(k3_1d_row, paper_1d)
    res_1d_vpk = score_1d(vpk_1d_row, paper_1d)

    ok_1d = bool(
        res_1d_rec["claim_pass"]
        and res_1d_rec["all_quant_pass"]
        and not res_1d_k3["claim_pass"]
    )
    verdict_1d = "recovery pass (considerable)" if ok_1d else "recovery open"
    print(
        f"1D: rec={res_1d_rec['verdict']} r={res_1d_rec['isi_ratio']} "
        f"reb={res_1d_rec['rebound_count']} K3={res_1d_k3['verdict']} -> {verdict_1d}",
        flush=True,
    )

    rec_6b_rows = []
    for s in HELDOUT_SEEDS_6B:
        r = run_6b_one(s, gi_nS=GI_REC_NS, rs_b_pA=RS_B_WEAK_PA)
        rec_6b_rows.append(r)
        print(f"6B rec seed={s}: pass={r['pass']} alive={r['alive_last_s']} cv={r['cv_isi']} cc={r['cc']} rate={r['mean_rate_hz']} ({r['wall_s']}s)", flush=True)

    c1_rows = []
    for s in CONTROL_SEEDS_6B:
        r = run_6b_one(s, gi_nS=GI_REC_NS, rs_b_pA=RS_B_STRONG_PA)
        c1_rows.append(r)
        print(f"6B C1(6A) seed={s}: alive={r['alive_last_s']} last={r['last_spike_s']}s ({r['wall_s']}s)", flush=True)

    norec_rows = []
    for s in CONTROL_SEEDS_6B:
        r = run_6b_one(s, ge_nS=0.0, gi_nS=0.0, rs_b_pA=RS_B_WEAK_PA, kick_weight_nS=GE_NS)
        norec_rows.append(r)
        print(f"6B K_no_rec seed={s}: alive={r['alive_last_s']} last={r['last_spike_s']}s ({r['wall_s']}s)", flush=True)

    n_pass_6b = sum(1 for r in rec_6b_rows if r["pass"])
    c1_pass = all(not r["alive_last_s"] for r in c1_rows)
    norec_pass = all(not r["alive_last_s"] for r in norec_rows)
    ok_6b = bool(n_pass_6b >= 4 and c1_pass and norec_pass)
    verdict_6b = "recovery pass (minimal)" if ok_6b else "recovery open"
    print(f"6B: {n_pass_6b}/5 pass, C1_dead={c1_pass}, K_no_rec_dead={norec_pass} -> {verdict_6b}", flush=True)

    payload = {
        "paper": "destexhe2009",
        "protocol": "artifacts/etudes/papers/destexhe2009/recovery/PREREG_recovery_1d6b.md",
        "code_sha": lane_kit.git_sha(_REPO_ROOT),
        "backend": jax.default_backend(),
        "dtype": "float32",
        "jax_version": jax.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "panel_1D": {
            "adjustment_size": "considerable",
            "changes": REC_1D_CHANGES,
            "baseline": res_1d_base,
            "recovery": res_1d_rec,
            "control_K3_a0": res_1d_k3,
            "sensitivity_vpeak_only": res_1d_vpk,
            "criteria": {
                "claim_pass": res_1d_rec["claim_pass"],
                "all_quant_pass": res_1d_rec["all_quant_pass"],
                "K3_breaks_claim": not res_1d_k3["claim_pass"],
            },
            "verdict": verdict_1d,
        },
        "panel_6B": {
            "adjustment_size": "minimal",
            "changes": {"gi_nS": {"from": GI_BASE_NS, "to": GI_REC_NS}},
            "heldout_seeds": list(HELDOUT_SEEDS_6B),
            "control_seeds": list(CONTROL_SEEDS_6B),
            "runs": rec_6b_rows,
            "control_C1_6A": c1_rows,
            "control_K_no_rec": norec_rows,
            "criteria": {
                "n_pass": n_pass_6b,
                "required_pass": 4,
                "population_pass": n_pass_6b >= 4,
                "C1_6A_dead_all": c1_pass,
                "K_no_rec_dead_all": norec_pass,
            },
            "verdict": verdict_6b,
        },
        "panel_verdicts": {
            "1D": verdict_1d,
            "6B": verdict_6b,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
