"""Mechanism-verified tv_form='code' recovery for CAMINOS Figs. 4B bottom, 5A right, 5B bottom left/right.

Criteria: ``artifacts/etudes/papers/caminos/mf45/recovery_tvcode/PREREG_recovery_tvcode.md``
(draft, not owner-signed; frozen before running this script).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MF45_DIR = HERE.parent
CAMINOS_DIR = MF45_DIR.parent
REPO_ROOT = Path(__file__).resolve().parents[6]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(CAMINOS_DIR) not in sys.path:
    sys.path.insert(0, str(CAMINOS_DIR))
if str(MF45_DIR) not in sys.path:
    sys.path.insert(0, str(MF45_DIR))

import run_mf45 as V1  # noqa: E402
import run_mf45_v2 as V2  # noqa: E402
import run_mf45_v3 as V3  # noqa: E402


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


def _run_4b() -> dict:
    jobs = {}
    for ratio, (ph, err) in V2.PHASE.items():
        key = f"code_ratio{ratio}"
        jobs[key + "/read"] = (ratio, "code", V2.AMP, ph, V2.WIDTH_S, 1e-4)
        jobs[key + "/phase_lo"] = (ratio, "code", V2.AMP, round(ph - err, 2), V2.WIDTH_S, 1e-4)
        jobs[key + "/phase_hi"] = (ratio, "code", V2.AMP, round(ph + err, 2), V2.WIDTH_S, 1e-4)
        jobs[key + "/A0"] = (ratio, "code", 0.0, ph, V2.WIDTH_S, 1e-4)
        jobs[key + "/Aneg"] = (ratio, "code", -V2.AMP, ph, V2.WIDTH_S, 1e-4)
        if ratio == 1:
            for k in range(20):
                jobs[key + f"/scan{k:02d}"] = (ratio, "code", V2.AMP, round(0.05 * k, 2), V2.WIDTH_S, 1e-4)
        else:
            for k in range(20):
                jobs[key + f"/scan{k:02d}"] = (ratio, "code", V2.AMP, round(0.05 * k, 2), V2.WIDTH_S, 1e-4)

    runs = {k: V2.pulse_run(j) for k, j in jobs.items()}
    judged = V2.judge_4b(runs, "code")
    nopulse = runs["code_ratio4/A0"]
    ratio1_scan_hits = sum(1 for k in range(20) if runs[f"code_ratio1/scan{k:02d}"]["reaches_200"])
    controls = {
        "K_4B_nopulse": {
            "peak_E_hz": nopulse["peak_hz"]["E"],
            "seizure_like": nopulse["seizure_like"],
            "breaks_as_required": bool(not nopulse["reaches_200_whole_run"]),
        },
        "K_4B_ratio1": {
            "phases_reaching_200_of_20": ratio1_scan_hits,
            "breaks_as_required": bool(ratio1_scan_hits == 0),
        },
    }
    rec_pass = bool(judged["bottom_4B"] == "pass" and all(V2.judge_4b(runs, "code")["P2_read_lo_hi"]))
    ctrls_ok = all(c["breaks_as_required"] for c in controls.values())
    return {
        "judged": judged,
        "read_ratio4": runs["code_ratio4/read"],
        "read_ratio1": runs["code_ratio1/read"],
        "recovery_pass": rec_pass,
        "controls": controls,
        "verdict": "recovery pass (considerable)" if (rec_pass and ctrls_ok) else "recovery open",
    }


def _run_5a_right() -> dict:
    sweep_path = CAMINOS_DIR / "scores" / "mf45" / "fig5a_sweep_tvcode_8a6ccfc4.json"
    raw = sweep_path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    stored = V1.fig5a_posthoc()["code"]
    judged_all = V3.judge(stored, data)
    p = judged_all["5A_right"]
    at_zero = next(r for r in data["SOMSOM"]["results"] if round(r["g_ns"], 1) == 0.0)
    swap_g_rows = V3.curves(data["PVSOM"]["results"], "SOMSOM")
    pv_end = stored["PVSOM"]["first_stable_ns"]
    swap_g_ok = pv_end is not None and abs(pv_end - V3.G_END["SOMSOM"]) <= V3.TOL_END_NS + V3.EPS
    controls = {
        "K_5A_no_somsom": {
            "oscillating_at_0_nS": bool((not at_zero["stable"]) and at_zero["freq_hz"] > 0),
            "freq_hz": float(at_zero["freq_hz"]),
            "breaks_as_required": bool((not at_zero["stable"]) and abs(at_zero["freq_hz"] - 35.0) <= 1.0),
        },
        "K_5A_swap_pvsom": {
            "pvsom_against_somsom_H_pass": bool(swap_g_rows["H"]),
            "pvsom_against_somsom_G_pass": bool(swap_g_ok),
            "pvsom_first_stable_ns": pv_end,
            "somsom_target_end_ns": V3.G_END["SOMSOM"],
            "breaks_as_required": bool((not swap_g_rows["H"]) and (not swap_g_ok)),
        },
    }
    rec_pass = p["verdict"] == "pass"
    ctrls_ok = all(c["breaks_as_required"] for c in controls.values())
    return {
        "receipt": "scores/mf45/fig5a_sweep_tvcode_8a6ccfc4.json",
        "receipt_sha256": hashlib.sha256(raw).hexdigest(),
        "panel_5a_right": {k: p[k] for k in ("verdict", "A1", "A2", "A3", "G", "H", "E", "F", "first_stable_ns", "max_dev")},
        "other_panel_5a_left_unchanged": judged_all["5A_left"]["verdict"],
        "recovery_pass": rec_pass,
        "controls": controls,
        "verdict": "recovery pass (considerable)" if (rec_pass and ctrls_ok) else "recovery open",
    }


def _run_5b_bottom() -> dict:
    points = [V2.point_job(("code", c, g)) for c in ("PVSOM", "SOMSOM") for g in V1.G_GRID]
    j = V2.judge_5b("code", points)
    crit = j["criteria"]
    no_drive = V1.reduced_point(V1.reduced_params(tv="code", drive=0.0))

    p_nosom = V1.reduced_params(tv="code")
    p_nosom["Q"] = dict(p_nosom["Q"])
    p_nosom["Q"][("SOM", "E")] = 0.0
    p_nosom["Q"][("SOM", "PV")] = 0.0
    nosom = V1.reduced_point(p_nosom)
    nosom_breaks = bool((not nosom["oscillating"]) or abs(nosom["freq_hz"] - 33.5) > 1.0)

    controls = {
        "K_5B_nodrive": {
            "oscillating": bool(no_drive["oscillating"]),
            "freq_hz": float(no_drive["freq_hz"]),
            "breaks_as_required": bool(not no_drive["oscillating"]),
        },
        "K_5B_nosom": {
            "oscillating": bool(nosom["oscillating"]),
            "freq_hz": float(nosom["freq_hz"]),
            "mean_hz": nosom["mean_hz"],
            "breaks_as_required": nosom_breaks,
        },
    }
    left_pass = all(crit[k] for k in ("T1", "T2", "T3", "L1", "L2", "L3", "F1", "F2", "F4"))
    right_pass = all(crit[k] for k in ("T1", "T2", "T3", "R1", "R2", "R3", "F1", "F3", "F4"))
    ctrls_ok = all(c["breaks_as_required"] for c in controls.values())
    return {
        "criteria": crit,
        "top": j["top"],
        "extrema_hz": j["extrema_hz"],
        "first_stable_ns": {c: j["sweeps"][c]["first_stable_ns"] for c in ("PVSOM", "SOMSOM")},
        "controls": controls,
        "left_recovery_pass": bool(left_pass),
        "right_recovery_pass": bool(right_pass),
        "verdict_5B_bottom_left": "recovery pass (considerable)" if (left_pass and ctrls_ok) else "recovery open",
        "verdict_5B_bottom_right": "recovery pass (considerable)" if (right_pass and ctrls_ok) else "recovery open",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CAMINOS tv_form='code' mechanism-verified recovery.")
    ap.add_argument("--out", type=Path, default=HERE / "scores")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    r4b = _run_4b()
    r5a = _run_5a_right()
    r5b = _run_5b_bottom()

    panel_verdicts = {
        "4B bottom": r4b["verdict"],
        "5A right": r5a["verdict"],
        "5B bottom left": r5b["verdict_5B_bottom_left"],
        "5B bottom right": r5b["verdict_5B_bottom_right"],
    }
    payload = {
        "prereg": "artifacts/etudes/papers/caminos/mf45/recovery_tvcode/PREREG_recovery_tvcode.md",
        "code_sha": _git_sha(),
        "backend": "cpu",
        "dtype": "float64",
        "adjustment": "tv_form='printed' -> 'code' (size: considerable)",
        "4B_bottom": r4b,
        "5A_right": r5a,
        "5B_bottom": r5b,
        "panel_verdicts": panel_verdicts,
    }
    out_file = args.out / "recovery_tvcode_score.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_file}")
    print(json.dumps({"panel_verdicts": panel_verdicts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
