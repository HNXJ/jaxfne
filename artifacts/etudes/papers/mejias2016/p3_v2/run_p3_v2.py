"""Frozen P3 v2 held-out execution (seeds 20-24) for Mejias et al. (2016)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PAPER_DIR = _HERE.parent
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(_PAPER_DIR))

import jax  # noqa: E402
import jaxfne as J  # noqa: E402
import numpy as np  # noqa: E402

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside repo", J.__file__)

from jaxfne import neuronal_tensor as nt  # noqa: E402
from jaxfne.analysis import granger_spectral, rate_welch_psd  # noqa: E402
from mejias2016_api import (  # noqa: E402
    DAI_DENOM_EPS,
    FREQS_ALPHA_HZ,
    FREQS_GAMMA_HZ,
    build_mejias_original_rate_spec,
    safe_band_dai,
    var_companion_spectral_radius,
)

SEEDS = (20, 21, 22, 23, 24)


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def float64_rel_diff(f32_row: dict, f64_row: dict) -> float:
    """Relative difference of ``v1_l23_mean`` between a float32 run and a float64 run.

    Refuses rows whose realized array dtype is not what the label says: the
    first receipt ran its "float64" control in float32 and recorded 0.0.
    """
    if str(f64_row.get("dtype")) != "float64":
        raise ValueError("float64 control ran as dtype %r, not float64" % (f64_row.get("dtype"),))
    if str(f32_row.get("dtype")) != "float32":
        raise ValueError("float32 baseline ran as dtype %r, not float32" % (f32_row.get("dtype"),))
    a, b = float(f64_row["v1_l23_mean"]), float(f32_row["v1_l23_mean"])
    return abs(a - b) / max(abs(a), 1e-12)


def _run_seed(
    seed: int, *, t_total_s: float = 12.0, burn_s: float = 2.0, dt_ms: float = 0.2, dtype: str = "float32"
) -> dict:
    model = J.construct(
        build_mejias_original_rate_spec(two_area=True, s=0.05, gw=1.0, i_e=8.0, seed=seed),
        nt.RuntimeConfiguration(
            seed=int(seed),
            duration_ms=float(t_total_s) * 1000.0,
            dt_ms=float(dt_ms),
            dtype=dtype,
            emitter="rate",
        ),
    )
    sim = J.Simulation(
        duration_ms=float(t_total_s) * 1000.0,
        dt_ms=float(dt_ms),
        seed=int(seed),
        runtime=J.RuntimeConfig(recurrent_backend="edge_list", dtype=dtype),
    )
    sig = model.simulate(sim)
    rates = np.asarray(sig.V_m, dtype=np.float64)
    finite = bool(np.isfinite(rates).all()) and bool(np.all(rates >= 0.0))
    dtype_str = str(np.asarray(sig.V_m).dtype)

    burn = int(round(float(burn_s) * 1000.0 / float(dt_ms)))
    rows = model.neuron_table()
    areas = np.array([str(r["area"]) for r in rows])
    layers = np.array([str(r["layer"]) for r in rows])
    types = np.array([str(r["cell_type"]) for r in rows])

    v1_l23_e = rates[burn:, (areas == "V1") & (layers == "L23") & (types == "E")].mean(axis=1)
    v1_l56_e = rates[burn:, (areas == "V1") & (layers == "L56") & (types == "E")].mean(axis=1)
    v4_l23_e = rates[burn:, (areas == "V4") & (layers == "L23") & (types == "E")].mean(axis=1)
    v4_l56_e = rates[burn:, (areas == "V4") & (layers == "L56") & (types == "E")].mean(axis=1)
    v1_sig = 0.2 * v1_l23_e + 0.8 * v1_l56_e
    v4_sig = 0.2 * v4_l23_e + 0.8 * v4_l56_e

    dt_s = float(dt_ms) / 1000.0
    f23, p23 = rate_welch_psd(v1_l23_e, dt_s, win_s=1.0)
    f56, p56 = rate_welch_psd(v1_l56_e, dt_s, win_s=1.0)

    def _band_frac(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
        tot_mask = (freqs >= 1.0) & (freqs <= 100.0)
        band_mask = (freqs >= lo) & (freqs <= hi)
        return float(np.sum(psd[band_mask]) / max(float(np.sum(psd[tot_mask])), 1e-24))

    l23_gam_frac = _band_frac(f23, p23, 30.0, 70.0)
    l56_gam_frac = _band_frac(f56, p56, 30.0, 70.0)
    l23_alp_frac = _band_frac(f23, p23, 6.0, 18.0)
    l56_alp_frac = _band_frac(f56, p56, 6.0, 18.0)

    # 20x block-mean decimation -> 4.0 ms (250 Hz)
    n_ds = (len(v1_sig) // 20) * 20
    v1_ds = v1_sig[:n_ds].reshape(-1, 20).mean(axis=1)
    v4_ds = v4_sig[:n_ds].reshape(-1, 20).mean(axis=1)
    dt_ds = float(dt_ms) * 20.0

    var_rho = var_companion_spectral_radius(v1_ds, v4_ds, 12)
    gc_a = granger_spectral(v1_ds, v4_ds, dt_ds, 12, np.asarray(FREQS_ALPHA_HZ, dtype=float))
    gc_g = granger_spectral(v1_ds, v4_ds, dt_ds, 12, np.asarray(FREQS_GAMMA_HZ, dtype=float))
    dai_a_info = safe_band_dai(gc_a["gc_xy"], gc_a["gc_yx"], denom_eps=DAI_DENOM_EPS)
    dai_g_info = safe_band_dai(gc_g["gc_xy"], gc_g["gc_yx"], denom_eps=DAI_DENOM_EPS)
    dai_a = dai_a_info["mean_dai"]
    dai_g = dai_g_info["mean_dai"]
    mdai = float(0.5 * (dai_g - dai_a)) if (dai_g is not None and dai_a is not None) else None

    seed_pass = bool(
        finite
        and np.std(v1_l23_e) > 0.0
        and np.std(v1_l56_e) > 0.0
        and l23_gam_frac > l56_gam_frac
        and l56_alp_frac > l23_alp_frac
        and mdai is not None
        and mdai > 0.0
    )
    return {
        "seed": int(seed),
        "dtype": dtype_str,
        "finite": finite,
        "v1_l23_mean": float(v1_l23_e.mean()),
        "v1_l56_mean": float(v1_l56_e.mean()),
        "l23_gamma_frac": l23_gam_frac,
        "l56_gamma_frac": l56_gam_frac,
        "l23_alpha_frac": l23_alp_frac,
        "l56_alpha_frac": l56_alp_frac,
        "var_spectral_radius": var_rho,
        "dai_alpha": dai_a,
        "dai_gamma": dai_g,
        "dai_alpha_info": dai_a_info,
        "dai_gamma_info": dai_g_info,
        "mdai": mdai,
        "seed_level_pass": seed_pass,
    }


def main() -> int:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()
    seed_rows = [_run_seed(s) for s in SEEDS]

    with jax.enable_x64():
        f64_row = _run_seed(20, dtype="float64")
    f32_row = seed_rows[0]
    f64_rel_diff = float64_rel_diff(f32_row, f64_row)

    n_seed_pass = sum(1 for r in seed_rows if r["seed_level_pass"])
    mean_dai_g = float(np.mean([r["dai_gamma"] for r in seed_rows if r["dai_gamma"] is not None]))
    mean_dai_a = float(np.mean([r["dai_alpha"] for r in seed_rows if r["dai_alpha"] is not None]))
    mean_mdai = float(np.mean([r["mdai"] for r in seed_rows if r["mdai"] is not None]))

    criteria = {
        "MEJ-P3-V2-FINITE": {
            "pass": bool(all(r["finite"] for r in seed_rows) and f64_rel_diff < 1e-3),
            "float64_rel_diff": float(f64_rel_diff),
        },
        "MEJ-P3-V2-VAR-STABLE": {
            "pass": bool(
                all(
                    r["var_spectral_radius"] < 1.0
                    and r["dai_alpha_info"]["n_valid_bins"] > 0
                    and r["dai_gamma_info"]["n_valid_bins"] > 0
                    for r in seed_rows
                )
            ),
        },
        "MEJ-P3-V2-SEED-LEVEL": {
            "pass": bool(n_seed_pass >= 4),
            "n_pass": n_seed_pass,
            "n_total": len(seed_rows),
        },
        "MEJ-P3-V2-AGGREGATE": {
            "pass": bool(mean_dai_g > 0.0 and mean_dai_a < 0.0 and mean_mdai > 0.0),
            "mean_dai_gamma": mean_dai_g,
            "mean_dai_alpha": mean_dai_a,
            "mean_mdai": mean_mdai,
        },
        "MEJ-P3-V2-30AREA": {
            "pass": False,
            "status": "BLOCKED",
            "note": "30-area core-nets.org FLN/SLN matrix remains login-walled",
        },
    }
    local_pass = all(
        criteria[k]["pass"]
        for k in ("MEJ-P3-V2-FINITE", "MEJ-P3-V2-VAR-STABLE", "MEJ-P3-V2-SEED-LEVEL", "MEJ-P3-V2-AGGREGATE")
    )
    verdict = "local-two-area PASS; 30-area BLOCKED" if local_pass else "FAIL"

    payload = {
        "paper": "mejias2016",
        "stage": "P3_v2",
        "git_sha": sha,
        "backend": backend,
        "seeds": list(SEEDS),
        "frozen_params": {
            "t_total_s": 12.0,
            "burn_s": 2.0,
            "dt_ms": 0.2,
            "eta": 0.2,
            "freqs_alpha_hz": list(FREQS_ALPHA_HZ),
            "freqs_gamma_hz": list(FREQS_GAMMA_HZ),
            "dai_denom_eps": DAI_DENOM_EPS,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "float64_seed20": f64_row,
        "criteria": criteria,
        "seed_rows": seed_rows,
        "verdict": verdict,
    }
    manifest = {
        "git_sha": sha,
        "backend": backend,
        "dtype": "float32 (+float64 seed 20)",
        "seeds": list(SEEDS),
        "regime": "mejias2016_p3_v2_heldout",
    }
    (_HERE / "score_p3_v2.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary_md = (
        "# RESULT_P3_V2 — Mejias et al. (2016) Held-Out Evaluation (Seeds 20–24)\n\n"
        f"**Verdict:** `{verdict}` · **Git SHA:** `{sha}` · **Elapsed:** `{payload['elapsed_s']} s`\n\n"
        f"- `MEJ-P3-V2-FINITE`: `{criteria['MEJ-P3-V2-FINITE']['pass']}` (`float64` rel diff `{f64_rel_diff:.3e}`)\n"
        f"- `MEJ-P3-V2-VAR-STABLE`: `{criteria['MEJ-P3-V2-VAR-STABLE']['pass']}`\n"
        f"- `MEJ-P3-V2-SEED-LEVEL`: `{criteria['MEJ-P3-V2-SEED-LEVEL']['pass']}` (`{n_seed_pass}/5`)\n"
        f"- `MEJ-P3-V2-AGGREGATE`: `{criteria['MEJ-P3-V2-AGGREGATE']['pass']}` "
        f"(`mean_dai_gamma={mean_dai_g:.4f}`, `mean_dai_alpha={mean_dai_a:.4f}`, `mean_mdai={mean_mdai:.4f}`)\n"
        "- `MEJ-P3-V2-30AREA`: `BLOCKED` (30-area `core-nets.org` remains login-walled)\n"
    )
    (_HERE / "RESULT_P3_V2.md").write_text(summary_md, encoding="utf-8")
    print(json.dumps({"verdict": verdict, "criteria": criteria}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
