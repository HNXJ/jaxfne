"""Destexhe 2009 Fig. 6B recovery runner v2 (PREREG_recovery_6b_v2.md).

Single-parameter adjustment: gi_nS = 78.0 nS (vs printed 67.0 nS).
Fresh held-out confirmation seeds: 30, 31, 32, 33, 34.
Controls on seeds 30, 31: C1 (b=40 pA, gi=78 nS) and K_no_rec (ge=0, gi=0).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_recovery_1d6b as R  # noqa: E402

GI_REC_V2_NS = 78.0
HELDOUT_SEEDS = (30, 31, 32, 33, 34)
CONTROL_SEEDS = (30, 31)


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


def main() -> int:
    rows = []
    for s in HELDOUT_SEEDS:
        r = R.run_6b_one(s, ge_nS=R.GE_NS, gi_nS=GI_REC_V2_NS, rs_b_pA=R.RS_B_WEAK_PA)
        rows.append(r)
        print(
            f"6B seed {s}: alive={r['E1_alive']} cv={r['cv_isi']} e={r['e_cv']} "
            f"cc={r['cc']} rate={r['mean_rate_hz']} pass={r['pass']} t={r['wall_s']}s",
            flush=True,
        )

    c1_rows = []
    knr_rows = []
    for s in CONTROL_SEEDS:
        c1 = R.run_6b_one(s, ge_nS=R.GE_NS, gi_nS=GI_REC_V2_NS, rs_b_pA=R.RS_B_STRONG_PA)
        c1_rows.append(c1)
        print(f"C1 seed {s}: alive={c1['E1_alive']} last={c1['last_spike_s']}s", flush=True)
        knr = R.run_6b_one(s, ge_nS=0.0, gi_nS=0.0, rs_b_pA=R.RS_B_WEAK_PA)
        knr_rows.append(knr)
        print(f"K_no_rec seed {s}: alive={knr['E1_alive']} last={knr['last_spike_s']}s", flush=True)

    n_pass = sum(1 for r in rows if r["pass"])
    n_alive = sum(1 for r in rows if r["E1_alive"])
    c1_dead = sum(1 for r in c1_rows if not r["E1_alive"])
    knr_dead = sum(1 for r in knr_rows if not r["E1_alive"])
    ok = bool(n_pass >= 4 and c1_dead == len(CONTROL_SEEDS) and knr_dead == len(CONTROL_SEEDS))
    verdict = "recovery pass (minimal)" if ok else "recovery open"

    payload = {
        "prereg": "artifacts/etudes/papers/destexhe2009/recovery/PREREG_recovery_6b_v2.md",
        "code_sha": _git_sha(),
        "backend": "cpu",
        "dtype": "float32",
        "adjustment": "gi_nS: 67.0 -> 78.0 nS (+16.4%, size: minimal)",
        "heldout_seeds": list(HELDOUT_SEEDS),
        "heldout_rows": rows,
        "summary": {
            "n_alive": n_alive,
            "n_pass": n_pass,
            "c1_dead_of_2": c1_dead,
            "k_no_rec_dead_of_2": knr_dead,
        },
        "controls": {
            "C1_strong_adaptation_b40": c1_rows,
            "K_no_rec_ge0_gi0": knr_rows,
        },
        "panel_verdict": verdict,
    }
    out_file = HERE / "scores" / "recovery_6b_v2_score.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_file}")
    print(json.dumps({"summary": payload["summary"], "panel_verdict": verdict}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
