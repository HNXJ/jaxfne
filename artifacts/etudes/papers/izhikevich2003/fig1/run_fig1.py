"""Runner and scorer for Izhikevich 2003 Fig. 1 (model traces only, Option A).

Criteria: ``artifacts/etudes/papers/izhikevich2003/fig1/PREREG_fig1.md``
(draft, not owner-signed; written before any Fig. 1 run).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

HERE = Path(__file__).resolve().parent
LANE_DIR = HERE.parent
EVENT_ROW = 100
N_STEPS = 3200
DT_MS = 0.1
PRIMARY_I = 10.0
SENSITIVITY_IS = (5.0, 7.5, 10.0, 14.0, 20.0)


def _load_lane():
    run_spec = importlib.util.spec_from_file_location("run_izh_for_fig1", LANE_DIR / "run_izh.py")
    run_izh = importlib.util.module_from_spec(run_spec)
    run_spec.loader.exec_module(run_izh)
    izh_spec = importlib.util.spec_from_file_location("izh_analysis_for_fig1", LANE_DIR / "izh_analysis.py")
    izh = importlib.util.module_from_spec(izh_spec)
    izh_spec.loader.exec_module(izh)
    return run_izh, izh


def _run_custom_cell(run_izh, a, b, c, d, segments, n_steps=N_STEPS, dt_ms=DT_MS, dtype="float32"):
    """Run one single-cell trace with explicit (a, b, c, d) parameters."""
    import jax
    import jax.numpy as jnp

    from jaxfne.emitters import IzhikevichParams, simulate_eig_izhikevich

    if dtype == "float64" and not bool(jax.config.read("jax_enable_x64")):
        jax.config.update("jax_enable_x64", True)
    vstar = run_izh.fixed_point_vstar(b)
    jdtype = jnp.float64 if dtype == "float64" else jnp.float32
    params = IzhikevichParams(
        a=jnp.asarray([a], dtype=jdtype),
        b=jnp.asarray([b], dtype=jdtype),
        c=jnp.asarray([c], dtype=jdtype),
        d=jnp.asarray([d], dtype=jdtype),
        drive=jnp.zeros((1,), dtype=jdtype),
        sign=jnp.ones((1,), dtype=jdtype),
        W=jnp.zeros((1, 1), dtype=jdtype),
        v0=jnp.asarray([vstar], dtype=jdtype),
        u0=jnp.asarray([b * vstar], dtype=jdtype),
        source_scale=jnp.ones((1,), dtype=jdtype),
        labels=("custom",),
    )
    sched = run_izh._segments_to_schedule(segments, n_steps, dt_ms)
    voltages, spikes, _ = simulate_eig_izhikevich(
        params,
        n_steps,
        dt_ms,
        jax.random.PRNGKey(0),
        dtype=dtype,
        drive_schedule=jnp.asarray(sched, dtype=jdtype).reshape(n_steps, 1),
        noise_scale=0.0,
    )
    v = np.asarray(voltages[:, 0], dtype=float)
    rows = [int(r) for r in np.flatnonzero(np.asarray(spikes[:, 0]))]
    return v, rows, str(voltages.dtype)


def _eval_by_type(run_izh, cell_type: str, rows: list[int], dt_ms: float = DT_MS) -> dict:
    if cell_type == "RS":
        return run_izh.eval_c1(rows, EVENT_ROW, dt_ms)
    if cell_type == "IB":
        return run_izh.eval_c2(rows, EVENT_ROW, dt_ms)
    if cell_type == "FS":
        return run_izh.eval_c4(rows, EVENT_ROW, dt_ms)
    raise ValueError(f"unexpected cell type: {cell_type!r}")


def _fs_steady_state_diag(izh, rows: list[int], dt_ms: float = DT_MS) -> dict:
    win = izh.window_rows(rows, EVENT_ROW, dt_ms)
    isis_ms = (np.diff(np.asarray(win, dtype=np.int64)) * dt_ms).tolist()
    tail_isis = isis_ms[3:]
    ratio = float(tail_isis[-1] / tail_isis[0]) if len(tail_isis) >= 2 and tail_isis[0] > 0 else None
    return {
        "first_four_isis_ms": [round(x, 3) for x in isis_ms[:4]],
        "n_tail_isis": len(tail_isis),
        "tail_isi_ratio": ratio,
        "passes_1p2_after_3_isis": bool(ratio is not None and ratio <= 1.2),
    }


def evaluate_fig1() -> dict:
    run_izh, izh = _load_lane()
    types = ("RS", "IB", "FS")
    primary_segs = ((10.0, 0.0), (310.0, PRIMARY_I))

    criteria = {}
    fs_rows_primary = []
    for t in types:
        _, rows = run_izh.run_single_cell(t, primary_segs, N_STEPS, dt_ms=DT_MS, dtype="float32")
        res = _eval_by_type(run_izh, t, rows, DT_MS)
        criteria[f"F1-{t}"] = dict(res, cell_type=t, I=PRIMARY_I, params=list(run_izh.FIG2_TYPES[t]))
        if t == "FS":
            fs_rows_primary = rows

    controls = {}
    zero_segs = ((10.0, 0.0), (310.0, 0.0))
    for t in types:
        _, rows = run_izh.run_single_cell(t, zero_segs, N_STEPS, dt_ms=DT_MS, dtype="float32")
        res = _eval_by_type(run_izh, t, rows, DT_MS)
        controls[f"K1-{t}"] = dict(res, target=f"F1-{t}", perturbation="I=0.0", failed_as_required=res["verdict"] == "fail")

    _, b_rs, c_rs, _ = run_izh.FIG2_TYPES["RS"]
    _, rows_k2_rs, _ = _run_custom_cell(run_izh, 0.0, b_rs, c_rs, 0.0, primary_segs)
    res_k2_rs = run_izh.eval_c1(rows_k2_rs, EVENT_ROW, DT_MS)
    controls["K2-RS"] = dict(
        res_k2_rs,
        target="F1-RS",
        perturbation="a=0.0, d=0.0 at I=10.0",
        failed_as_required=res_k2_rs["verdict"] == "fail",
    )

    a_ib, b_ib, _, _ = run_izh.FIG2_TYPES["IB"]
    _, rows_k2_ib, _ = _run_custom_cell(run_izh, a_ib, b_ib, -65.0, 8.0, primary_segs)
    res_k2_ib = run_izh.eval_c2(rows_k2_ib, EVENT_ROW, DT_MS)
    controls["K2-IB"] = dict(
        res_k2_ib,
        target="F1-IB",
        perturbation="RS reset c=-65.0, d=8.0 at I=10.0",
        failed_as_required=res_k2_ib["verdict"] == "fail",
    )

    _, rows_k2_fs = run_izh.run_single_cell("FS", ((10.0, 0.0), (310.0, 1.0)), N_STEPS, dt_ms=DT_MS, dtype="float32")
    res_k2_fs = run_izh.eval_c4(rows_k2_fs, EVENT_ROW, DT_MS)
    controls["K2-FS"] = dict(
        res_k2_fs,
        target="F1-FS",
        perturbation="low step I=1.0",
        failed_as_required=res_k2_fs["verdict"] == "fail",
    )

    panel_statuses = {}
    for t in types:
        crit_ok = criteria[f"F1-{t}"]["verdict"] == "pass"
        ctrls_ok = controls[f"K1-{t}"]["failed_as_required"] and controls[f"K2-{t}"]["failed_as_required"]
        panel_statuses[f"1 {t}"] = "partial" if (crit_ok and ctrls_ok) else "fail"

    sensitivity_i = {}
    for t in types:
        rows_out = []
        for amp in SENSITIVITY_IS:
            _, rows = run_izh.run_single_cell(t, ((10.0, 0.0), (310.0, amp)), N_STEPS, dt_ms=DT_MS, dtype="float32")
            res = _eval_by_type(run_izh, t, rows, DT_MS)
            rows_out.append({"I": amp, "verdict": res["verdict"], "numbers": res["numbers"]})
        sensitivity_i[t] = rows_out

    fs_diag = _fs_steady_state_diag(izh, fs_rows_primary, DT_MS)

    float64_check = {}
    for t in types:
        a, b, c, d = run_izh.FIG2_TYPES[t]
        _, rows64, out_dtype = _run_custom_cell(run_izh, a, b, c, d, primary_segs, dtype="float64")
        res64 = _eval_by_type(run_izh, t, rows64, DT_MS)
        float64_check[f"F1-{t}"] = {
            "output_dtype": out_dtype,
            "verdict": res64["verdict"],
            "same_verdict_as_f32": res64["verdict"] == criteria[f"F1-{t}"]["verdict"],
            "n_spikes_f64": res64["numbers"]["n_spikes"],
            "n_spikes_f32": criteria[f"F1-{t}"]["numbers"]["n_spikes"],
            "isi_ratio_f64": res64["numbers"]["isi_ratio"],
            "isi_ratio_f32": criteria[f"F1-{t}"]["numbers"]["isi_ratio"],
        }

    return {
        "prereg": "artifacts/etudes/papers/izhikevich2003/fig1/PREREG_fig1.md",
        "code_sha": run_izh._git_sha(),
        "backend": run_izh._jax_backend(),
        "kernel": "jaxfne.emitters.simulate_eig_izhikevich",
        "dtype": "float32",
        "dt_ms": DT_MS,
        "n_steps": N_STEPS,
        "event_row": EVENT_ROW,
        "primary_I": PRIMARY_I,
        "criteria": criteria,
        "controls": controls,
        "panel_statuses": panel_statuses,
        "sensitivity_I": sensitivity_i,
        "fs_steady_state_diagnostic": fs_diag,
        "float64_check": float64_check,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Izhikevich 2003 Fig. 1 model traces (Option A).")
    parser.add_argument("--out", type=Path, default=HERE / "scores")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    result = evaluate_fig1()
    out_file = args.out / "fig1_score.json"
    out_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_file}")
    print(json.dumps({"panel_statuses": result["panel_statuses"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
