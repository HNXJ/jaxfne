"""Confirmation runner for Soplata et al. (2017) Fig. 5 deterministic recovery.

Matches authors' Fig. 5 runscript (p1d1w2f5s1to6r1_20170107_spindling_comparison.m):
  use_poisson=False, N_TC=50, N_RE=50, gH=0.0032, Iapp=0.1, total_ms=8000, spm=1 vs 3.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
_SOPLATA_DIR = _HERE.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SOPLATA_DIR) not in sys.path:
    sys.path.insert(0, str(_SOPLATA_DIR))

import jax  # noqa: E402
import jaxfne  # noqa: E402
import soplata2017_api as S  # noqa: E402

assert "site-packages" not in jaxfne.__file__, f"must run checkout jaxfne, got {jaxfne.__file__}"

SEEDS = (201, 202, 203)
OUT_JSON = _HERE / "scores" / "recovery_fig5_score.json"


def _git_sha() -> str:
    proc = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _run_arm(
    seed: int,
    *,
    spm: float,
    g_h: float = 0.0032,
    g_gabaa_base: float = 0.069,
    iapp: float = 0.1,
    total_ms: float = 8000.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = S.SoplataConfig(
        n_tc=50,
        n_re=50,
        dt_ms=0.01,
        lineage="L0_literal",
        seed=seed,
        g_gabaa_base=g_gabaa_base,
    )
    res = S.simulate_soplata_network(
        cfg,
        total_ms=total_ms,
        spm_schedule=spm,
        g_h_schedule=g_h,
        i_app_tc_schedule=iapp,
        i_app_re_schedule=iapp,
        use_poisson=False,
    )
    v_mean = np.asarray(res["v_tc_mean"], dtype=np.float64)
    r_tc = np.asarray(res["tc_rate_hz"], dtype=np.float64)
    rate_1s = [round(float(r_tc[k : k + 1000].mean()), 4) for k in range(0, 8000, 1000)]
    alpha_0_1 = float(S.compute_peak_alpha_metrics(v_mean[0:1000], dt_s=1e-3, transient_s=0.0)["alpha_power"])
    alpha_1_4 = float(S.compute_peak_alpha_metrics(v_mean[1000:4000], dt_s=1e-3, transient_s=0.0)["alpha_power"])
    alpha_4_8 = float(S.compute_peak_alpha_metrics(v_mean[4000:8000], dt_s=1e-3, transient_s=0.0)["alpha_power"])
    rate_2_4 = float(r_tc[2000:4000].mean())
    rate_6_8 = float(r_tc[6000:8000].mean())
    return {
        "seed": seed,
        "spm": spm,
        "g_h": g_h,
        "g_gabaa_base": g_gabaa_base,
        "iapp": iapp,
        "tc_rate_1s_bins_hz": rate_1s,
        "alpha_0_1_mV2": round(alpha_0_1, 6),
        "alpha_1_4_mV2": round(alpha_1_4, 6),
        "alpha_4_8_mV2": round(alpha_4_8, 6),
        "tc_rate_2_4_hz": round(rate_2_4, 4),
        "tc_rate_6_8_hz": round(rate_6_8, 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    base_rows = []
    prop_rows = []
    for s in SEEDS:
        b = _run_arm(s, spm=1.0)
        b["F5_WANE"] = bool(b["alpha_1_4_mV2"] < 0.10 * b["alpha_0_1_mV2"] and b["tc_rate_2_4_hz"] < 0.25)
        b["F5_REBOUND"] = bool(b["tc_rate_6_8_hz"] >= 0.5)
        base_rows.append(b)
        print(f"base s={s}: WANE={b['F5_WANE']} REBOUND={b['F5_REBOUND']} bins={b['tc_rate_1s_bins_hz']}", flush=True)

        p = _run_arm(s, spm=3.0)
        p["F5_PROP_SUST"] = bool(p["alpha_4_8_mV2"] >= 50.0 and p["tc_rate_2_4_hz"] >= 5.0)
        prop_rows.append(p)
        print(f"prop s={s}: SUST={p['F5_PROP_SUST']} a48={p['alpha_4_8_mV2']:.2f} r24={p['tc_rate_2_4_hz']:.2f}", flush=True)

    k_no_ih = _run_arm(SEEDS[0], spm=1.0, g_h=0.0)
    k_no_ih["breaks_as_required"] = bool(k_no_ih["tc_rate_6_8_hz"] < 0.1)
    print(f"K_no_iH s={SEEDS[0]}: r68={k_no_ih['tc_rate_6_8_hz']:.4f} breaks={k_no_ih['breaks_as_required']}", flush=True)

    k_no_gabaa = _run_arm(SEEDS[0], spm=3.0, g_gabaa_base=0.0)
    k_no_gabaa["breaks_as_required"] = bool(k_no_gabaa["alpha_4_8_mV2"] < 5.0 and k_no_gabaa["tc_rate_2_4_hz"] < 0.25)
    print(
        f"K_no_gabaa s={SEEDS[0]}: a48={k_no_gabaa['alpha_4_8_mV2']:.4f} r24={k_no_gabaa['tc_rate_2_4_hz']:.4f} "
        f"breaks={k_no_gabaa['breaks_as_required']}",
        flush=True,
    )

    all_pass = (
        all(r["F5_WANE"] and r["F5_REBOUND"] for r in base_rows)
        and all(r["F5_PROP_SUST"] for r in prop_rows)
        and k_no_ih["breaks_as_required"]
        and k_no_gabaa["breaks_as_required"]
    )
    receipt = {
        "prereg": "artifacts/etudes/papers/soplata2017/recovery_fig5/PREREG_recovery_fig5.md",
        "code_sha": _git_sha(),
        "backend": str(jax.default_backend()),
        "dtype": "float64",
        "adjustment": "use_poisson=False, N=50+50, 8000 ms, first-spindle window [0..1] vs [1..4] s (size: minimal)",
        "heldout_seeds": list(SEEDS),
        "baseline_spm1": base_rows,
        "propofol_spm3": prop_rows,
        "controls": {
            "K_no_iH": k_no_ih,
            "K_no_gabaa": k_no_gabaa,
        },
        "panel_verdict": "recovery pass (minimal)" if all_pass else "recovery open",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"VERDICT: {receipt['panel_verdict']} -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
