"""P6 public-API qualification for Mejias et al. (2016) laminar multi-area circuit.

Executes fresh-seed (100, 101) rate-route simulations via ``jaxfne.construct`` +
``model.simulate`` + ``jaxfne.analysis.{rate_welch_psd, granger_spectral,
directionality_index}``, plus linearized eigenmode / pole-residue / generation-vs-
expression decomposition, while preserving open Supplementary Methods weight gap (G6).
"""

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

assert "site-packages" not in J.__file__, ("P-025: jaxfne resolved outside the repo", J.__file__)

from jaxfne import neuronal_tensor as nt  # noqa: E402
from jaxfne.analysis import directionality_index, granger_spectral, rate_welch_psd  # noqa: E402
from mejias2016_api import (  # noqa: E402
    DT_MS,
    build_mejias_linear_circuit,
    build_rate_spec,
    generation_vs_expression_demo,
    pole_residue_decomposition,
)


def _git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def run_p6(*, seeds: tuple[int, ...] = (100, 101), t_s: float = 4.0, dt_ms: float = DT_MS) -> dict:
    t0 = time.perf_counter()
    sha = _git_sha()
    backend = jax.default_backend()
    seed_rows = []
    realized_dtype = "float32"

    for seed in seeds:
        model = J.construct(
            build_rate_spec(two_area=True, sigma=0.3, seed=seed),
            nt.RuntimeConfiguration(
                seed=int(seed),
                duration_ms=float(t_s) * 1000.0,
                dt_ms=float(dt_ms),
                emitter="rate",
            ),
        )
        sim = J.Simulation(
            duration_ms=float(t_s) * 1000.0,
            dt_ms=float(dt_ms),
            seed=int(seed),
            runtime=J.RuntimeConfig(recurrent_backend="edge_list"),
        )
        sig = model.simulate(sim)
        rates = np.asarray(sig.V_m, dtype=np.float64)
        assert bool(np.isfinite(rates).all()), f"non-finite rate state at seed {seed}"
        realized_dtype = str(np.asarray(sig.V_m).dtype)

        rows = model.neuron_table()
        areas = np.array([str(r["area"]) for r in rows])
        layers = np.array([str(r["layer"]) for r in rows])
        types = np.array([str(r["cell_type"]) for r in rows])

        v1_l23_e = rates[:, (areas == "V1") & (layers == "L23") & (types == "E")].mean(axis=1)
        v1_l56_e = rates[:, (areas == "V1") & (layers == "L56") & (types == "E")].mean(axis=1)
        v1_sig = rates[:, (areas == "V1") & (types == "E")].mean(axis=1)
        v4_sig = rates[:, (areas == "V4") & (types == "E")].mean(axis=1)

        dt_s = float(dt_ms) / 1000.0
        win_s = min(1.0, float(len(v1_l23_e)) * dt_s * 0.5)
        f23, p23 = rate_welch_psd(v1_l23_e, dt_s, win_s=win_s)
        f56, p56 = rate_welch_psd(v1_l56_e, dt_s, win_s=win_s)
        gc = granger_spectral(v1_sig, v4_sig, float(dt_ms), 4, np.array([10.0, 40.0]))
        dai = directionality_index(gc["gc_xy"], gc["gc_yx"])
        seed_rows.append(
            {
                "seed": int(seed),
                "finite": True,
                "v1_l23_mean": float(v1_l23_e.mean()),
                "v1_l56_mean": float(v1_l56_e.mean()),
                "l23_peak_hz": float(f23[int(np.argmax(p23[1:])) + 1]),
                "l56_peak_hz": float(f56[int(np.argmax(p56[1:])) + 1]),
                "dai_10hz": float(dai[0]),
                "dai_40hz": float(dai[1]),
            }
        )

    sys_dict = build_mejias_linear_circuit(two_area=True)
    decomp = pole_residue_decomposition(sys_dict["J"], sys_dict["B"], labels=sys_dict["labels"])
    gen_exp = generation_vs_expression_demo(sys_dict)
    osc_modes = [m for m in decomp["modes"] if m["freq_hz"] > 1.0]
    max_q = max(float(m["quality_factor_Q"]) for m in osc_modes)

    suppression_ratio = float(
        gen_exp["std_gamma_residue_norm"] / max(gen_exp["perp_gamma_residue_norm"], 1e-30)
    )

    criteria = {
        "MEJ-P6-API": {"pass": all(r["finite"] for r in seed_rows)},
        "MEJ-P6-EIGEN": {"pass": bool(max_q < 0.5 and suppression_ratio > 1e12)},
        "MEJ-P3-PRESERVED": {
            "pass": False,
            "note": "Unsigned P3_v2_draft.md; Supplementary Methods weights remain open (G6)",
        },
    }
    score_payload = {
        "paper": "mejias2016",
        "stage": "P6",
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "duration_s": float(t_s),
        "dt_ms": float(dt_ms),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "criteria": criteria,
        "seed_rows": seed_rows,
        "eigenmode_summary": {
            "max_quality_factor_Q": float(max_q),
            "std_gamma_residue": float(gen_exp["std_gamma_residue_norm"]),
            "orth_gamma_residue": float(gen_exp["perp_gamma_residue_norm"]),
            "suppression_ratio": suppression_ratio,
        },
        "verdict": "in progress",
    }
    manifest_payload = {
        "git_sha": sha,
        "backend": backend,
        "dtype": realized_dtype,
        "seeds": list(seeds),
        "regime": "mejias2016_p6_public_api_fresh_seeds",
    }
    (_HERE / "score_p6.json").write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")
    (_HERE / "manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return score_payload


if __name__ == "__main__":
    res = run_p6()
    print(json.dumps({"verdict": res["verdict"], "elapsed_s": res["elapsed_s"], "criteria": res["criteria"]}, indent=2))
