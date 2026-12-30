"""Mechanism-verified post-transient steady-state recovery for Izhikevich 2003 Fig. 1 FS.

Criteria: ``artifacts/etudes/papers/izhikevich2003/fig1/recovery/PREREG_fig1_fs_recovery.md``
(draft, not owner-signed; frozen before running this script).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LANE_DIR = HERE.parent.parent
REPO_ROOT = Path(__file__).resolve().parents[6]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVENT_ROW = 100
N_STEPS = 3200
DT_MS = 0.1
SKIP_FIRST_ISIS = 3
MIN_TAIL_ISIS = 10
MIN_RATE_HZ = 50.0
MAX_TAIL_RATIO = 1.2


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return out or "unknown"
    except OSError:
        return "unknown"


def _vstar(b: float) -> float:
    return float((-(5.0 - b) - np.sqrt((5.0 - b) ** 2 - 4.0 * 0.04 * 140.0)) / (2.0 * 0.04))


def _run_and_score(a: float, b: float, c: float, d: float, amp: float, dtype: str = "float32") -> dict:
    import jax
    import jax.numpy as jnp

    from jaxfne.emitters import IzhikevichParams, simulate_eig_izhikevich

    if dtype == "float64" and not bool(jax.config.read("jax_enable_x64")):
        jax.config.update("jax_enable_x64", True)
    jdtype = jnp.float64 if dtype == "float64" else jnp.float32
    v0 = _vstar(b)
    params = IzhikevichParams(
        a=jnp.asarray([a], dtype=jdtype),
        b=jnp.asarray([b], dtype=jdtype),
        c=jnp.asarray([c], dtype=jdtype),
        d=jnp.asarray([d], dtype=jdtype),
        drive=jnp.zeros((1,), dtype=jdtype),
        sign=jnp.ones((1,), dtype=jdtype),
        W=jnp.zeros((1, 1), dtype=jdtype),
        v0=jnp.asarray([v0], dtype=jdtype),
        u0=jnp.asarray([b * v0], dtype=jdtype),
        source_scale=jnp.ones((1,), dtype=jdtype),
        labels=("cell",),
    )
    sched = np.zeros((N_STEPS, 1), dtype=np.float64 if dtype == "float64" else np.float32)
    sched[EVENT_ROW:, 0] = amp
    _, spikes, _ = simulate_eig_izhikevich(
        params,
        N_STEPS,
        DT_MS,
        jax.random.PRNGKey(0),
        dtype=dtype,
        drive_schedule=jnp.asarray(sched, dtype=jdtype),
        noise_scale=0.0,
    )
    rows = [int(r) for r in np.flatnonzero(np.asarray(spikes[:, 0])) if r >= EVENT_ROW]
    n_spikes = len(rows)
    dur_s = (N_STEPS - EVENT_ROW) * DT_MS / 1000.0
    rate_hz = float(n_spikes / dur_s)
    isis = (np.diff(np.asarray(rows, dtype=np.int64)) * DT_MS).tolist() if n_spikes >= 2 else []
    full_ratio = float(isis[-1] / isis[0]) if len(isis) >= 2 and isis[0] > 0 else None
    tail = isis[SKIP_FIRST_ISIS:]
    tail_ratio = float(tail[-1] / tail[0]) if len(tail) >= 2 and tail[0] > 0 else None
    passed = bool(
        rate_hz >= MIN_RATE_HZ
        and len(tail) >= MIN_TAIL_ISIS
        and tail_ratio is not None
        and tail_ratio <= MAX_TAIL_RATIO
    )
    return {
        "params": {"a": a, "b": b, "c": c, "d": d, "I": amp},
        "dtype": dtype,
        "n_spikes": n_spikes,
        "rate_hz": round(rate_hz, 4),
        "first_four_isis_ms": [round(x, 3) for x in isis[:4]],
        "full_isi_ratio": round(full_ratio, 6) if full_ratio is not None else None,
        "n_tail_isis": len(tail),
        "tail_isi_ratio": round(tail_ratio, 6) if tail_ratio is not None else None,
        "pass_tail_c4": passed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Izhikevich 2003 Fig. 1 FS steady-state recovery.")
    ap.add_argument("--out", type=Path, default=HERE / "scores")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    primary = _run_and_score(0.1, 0.2, -65.0, 2.0, 10.0, dtype="float32")
    primary_f64 = _run_and_score(0.1, 0.2, -65.0, 2.0, 10.0, dtype="float64")
    k_zero = _run_and_score(0.1, 0.2, -65.0, 2.0, 0.0, dtype="float32")
    k_rs = _run_and_score(0.02, 0.2, -65.0, 8.0, 10.0, dtype="float32")
    k_slow_a = _run_and_score(0.02, 0.2, -65.0, 2.0, 10.0, dtype="float32")
    k_high_d = _run_and_score(0.1, 0.2, -65.0, 8.0, 10.0, dtype="float32")

    k_zero["breaks_as_required"] = not k_zero["pass_tail_c4"]
    k_rs["breaks_as_required"] = not k_rs["pass_tail_c4"]

    ok = bool(
        primary["pass_tail_c4"]
        and primary_f64["pass_tail_c4"]
        and k_zero["breaks_as_required"]
        and k_rs["breaks_as_required"]
    )
    verdict = "recovery pass (minimal)" if ok else "recovery open"

    payload = {
        "prereg": "artifacts/etudes/papers/izhikevich2003/fig1/recovery/PREREG_fig1_fs_recovery.md",
        "code_sha": _git_sha(),
        "backend": "cpu",
        "dtype": "float32",
        "adjustment": "evaluate eval_c4 isi_ratio after skipping first 3 onset ISIs (size: minimal)",
        "primary_fs": primary,
        "float64_check": primary_f64,
        "controls": {
            "K_FS_zeroI": k_zero,
            "K_FS_rs": k_rs,
        },
        "diagnostics": {
            "K_FS_slow_a": k_slow_a,
            "K_FS_high_d": k_high_d,
        },
        "panel_verdict": verdict,
    }
    out_file = args.out / "fig1_fs_recovery_score.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_file}")
    print(json.dumps({"panel_verdict": verdict}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
