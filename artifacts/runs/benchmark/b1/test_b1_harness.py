"""B1 harness smoke: one tiny cell in-process; every receipt field present/finite."""

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "b1_harness", Path(__file__).with_name("b1_harness.py"))
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


def _spec(recording: str) -> dict:
    return {"model": "M1", "n": 100, "dtype": "float32", "device": "cpu",
            "batch": 1, "recording": recording, "seeds": [1],
            "duration_ms": 10.0, "dt_ms": 0.1}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def test_tiny_cell_receipt_fields():
    rec = H.run_cell(_spec("full"))
    assert rec["status"] == "MEASURED", rec.get("error")
    for key in ("cell", "model", "n", "n_steps", "duration_ms", "dt_ms",
                "dtype", "device_requested", "device_used", "backend",
                "batch", "recording", "seeds", "warmup_seed", "build_seed",
                "compile_s", "construct_s", "warmup_s", "run_s",
                "run_s_median", "run_s_q1", "run_s_q3", "run_s_iqr",
                "throughput_neuron_steps_s", "ensemble_s", "ensemble_mode",
                "peak_gpu_mem", "peak_host_rss_mb", "transfer_s",
                "numerical_agreement", "validity", "env", "scaling_rule",
                "lane_refs", "prereg", "notes", "wall_s"):
        assert key in rec, f"missing receipt field {key}"
    assert rec["n_steps"] == 100
    for key in ("compile_s", "construct_s", "warmup_s", "run_s_median",
                "run_s_q1", "run_s_q3", "run_s_iqr",
                "throughput_neuron_steps_s", "peak_host_rss_mb", "wall_s"):
        assert _finite(rec[key]), f"{key}={rec[key]!r} not finite"
    assert len(rec["run_s"]) == 1 and all(_finite(x) for x in rec["run_s"])
    put, get = rec["transfer_s"]["put_s"], rec["transfer_s"]["get_s"]
    assert _finite(put) and _finite(get), (put, get)
    ag = rec["numerical_agreement"]
    assert ag["total_spikes"] >= 0 and _finite(ag["total_spikes"])
    assert set(ag["spike_counts"]) == set(ag["mean_rate_hz"]) >= {"E", "PV"}
    for pop, rate in ag["mean_rate_hz"].items():
        assert _finite(rate), (pop, rate)
    assert rec["validity"]["spikes_gt_zero"] == (ag["total_spikes"] > 0)
    env = rec["env"]
    for key in ("sha", "prereg_sha256", "jax", "jaxlib", "jaxfne_version",
                "device_string", "dtype", "threads", "seed_list", "platform",
                "nvidia_smi_before", "nvidia_smi_after"):
        assert key in env, f"missing env field {key}"
    assert len(env["prereg_sha256"]) == 64
    assert env["seed_list"] == [1]


def test_m3_tiny_cell_receipt_fields():
    spec = {"model": "M3", "n": 1, "dtype": "float32", "device": "cpu",
            "batch": 1, "recording": "full", "seeds": [1],
            "duration_ms": 10.0, "dt_ms": 0.1}
    rec = H.run_cell(spec)
    assert rec["status"] == "MEASURED", rec.get("error")
    for key in ("cell", "model", "n", "n_steps", "duration_ms", "dt_ms",
                "dtype", "device_requested", "device_used", "backend",
                "batch", "recording", "seeds", "warmup_seed", "build_seed",
                "compile_s", "construct_s", "warmup_s", "run_s",
                "run_s_median", "run_s_q1", "run_s_q3", "run_s_iqr",
                "throughput_neuron_steps_s", "ensemble_s", "ensemble_mode",
                "peak_gpu_mem", "peak_host_rss_mb", "transfer_s",
                "numerical_agreement", "validity", "env", "scaling_rule",
                "lane_refs", "prereg", "notes", "wall_s"):
        assert key in rec, f"missing receipt field {key}"
    assert rec["n_steps"] == 100
    ag = rec["numerical_agreement"]
    assert ag["total_spikes"] > 0, "I_ext=10 must drive HH spikes"
    assert rec["validity"]["spikes_gt_zero"] is True
    assert rec["validity"]["mean_E_rate_hz"] > 0


@pytest.mark.parametrize("model,n", [("M1", 100), ("M3", 2)])
def test_receipt_records_one_e_rate_per_timed_seed(model, n):
    """Amendment 3 reads the seed-mean E rate; the last entry is the last seed's in-cell rate."""
    spec = {"model": model, "n": n, "dtype": "float32", "device": "cpu", "batch": 1,
            "recording": "off", "seeds": [1, 2, 3], "duration_ms": 200.0, "dt_ms": 0.1}
    rec = H.run_cell(spec)
    assert rec["status"] == "MEASURED", rec.get("error")
    v = rec["validity"]
    assert v["mean_E_rate_hz"] > 0, "precondition: the last seed's E population spikes"
    assert len(v["seed_E_rates_hz"]) == 3 and all(_finite(r) for r in v["seed_E_rates_hz"])
    assert v["seed_E_rates_hz"][-1] == pytest.approx(v["mean_E_rate_hz"], rel=1e-12)
    assert v["mean_E_rate_seeds_hz"] == pytest.approx(sum(v["seed_E_rates_hz"]) / 3, rel=1e-12)


@pytest.mark.parametrize("builder", ["_build_M1", "_build_M2"])
def test_timed_seed_reaches_the_drive(builder):
    """Prereg: 5 timed runs on seeds 1-5, each used once; a drive keyed by build_seed makes them one run."""
    import numpy as np

    model, make_sim, _ = getattr(H, builder)(100, "float32", 1, 200.0, 0.1)
    a, b = (np.asarray(model.simulate(make_sim(s, "off")).spikes) for s in (1, 2))
    assert a.sum() > 0 and b.sum() > 0, "precondition: both runs spike"
    assert not np.array_equal(a, b), "seeds 1 and 2 gave the same raster"


def _vrec(tool, rate, model="M1", n=100, seeds=(1, 2), recording="full", spikes=True, cell=None):
    rec = {"status": "MEASURED", "model": model, "n": n, "seeds": list(seeds), "recording": recording,
           "cell": cell or f"{model}_N{n}_{tool}_{recording}",
           "validity": {"spikes_gt_zero": spikes, "mean_E_rate_seeds_hz": rate}}
    if tool != "jaxfne":
        rec["simulator"] = tool
    return rec


@pytest.mark.parametrize("rate,status", [(10.0, "VALID"), (11.9, "VALID"), (12.0, "VALID"),
                                         (8.0, "VALID"), (12.5, "INVALID"), (7.9, "INVALID"),
                                         (0.0, "INVALID")])
def test_reference_validity_applies_the_20_percent_bound(rate, status):
    got = H.reference_validity(_vrec("jaxfne", rate), _vrec("brian2", 10.0))
    assert got["status"] == status, got


def test_reference_validity_holds_at_the_bound_despite_rounding():
    # 8.4 vs 7.0 is 20% exactly; in floats |8.4 - 7.0| / 7.0 = 0.20000000000000004.
    assert H.reference_validity(_vrec("jaxfne", 8.4), _vrec("brian2", 7.0))["status"] == "VALID"
    assert H.reference_validity(_vrec("jaxfne", 8.41), _vrec("brian2", 7.0))["status"] == "INVALID"


def test_check_validity_pairs_on_the_seed_list(tmp_path):
    _write(tmp_path, _vrec("jaxfne", 10.0, seeds=(1, 2)))
    _write(tmp_path, _vrec("brian2", 10.0, seeds=(1, 3)))
    rows = {r["cell"]: r for r in H.check_validity([tmp_path])}
    assert rows["M1_N100_jaxfne_full"]["status"] == "UNKNOWN", rows
    assert "0 brian2" in rows["M1_N100_jaxfne_full"]["reason"]


def test_reference_validity_needs_spikes_on_both_sides_and_a_rate():
    assert H.reference_validity(_vrec("jaxfne", 10.0, spikes=False), _vrec("brian2", 10.0))["status"] == "INVALID"
    assert H.reference_validity(_vrec("jaxfne", 10.0), _vrec("brian2", 10.0, spikes=False))["status"] == "INVALID"
    assert H.reference_validity(_vrec("jaxfne", None), _vrec("brian2", 10.0))["status"] == "UNKNOWN"
    with pytest.raises(ValueError, match="seeds differs"):
        H.reference_validity(_vrec("jaxfne", 10.0, seeds=(1, 2)), _vrec("brian2", 10.0, seeds=(1, 3)))


def _write(d, rec):
    (d / (rec["cell"] + ".json")).write_text(json.dumps(rec), encoding="utf-8")


def test_check_validity_pairs_each_receipt_with_its_reference_tool(tmp_path):
    base, ref = tmp_path / "b2", tmp_path / "ref"
    base.mkdir(), ref.mkdir()
    _write(base, _vrec("jaxfne", 10.5))                                # within 20% of brian2
    _write(base, _vrec("jaxfne", 14.0, recording="off"))                # falls back to the one ref; 40% off
    _write(base, _vrec("jaxfne", 3.0, n=1000))                          # no brian2 at N=1000
    _write(ref, _vrec("brian2", 10.0))
    _write(ref, _vrec("nest", 9.0, recording="off"))                    # NEST is checked against brian2 too
    _write(ref, _vrec("jaxley", 4.0, model="M3", n=1))
    _write(base, _vrec("jaxfne", 4.4, model="M3", n=1))
    (base / "plan.json").write_text("{}", encoding="utf-8")
    (base / "manifest.json").write_text("{}", encoding="utf-8")
    rows = {r["cell"]: r for r in H.check_validity([base, ref])}
    assert len(rows) == 7, sorted(rows)
    assert rows["M1_N100_jaxfne_full"]["status"] == "VALID"
    assert rows["M1_N100_jaxfne_off"]["status"] == "INVALID"
    assert rows["M1_N1000_jaxfne_full"]["status"] == "UNKNOWN"
    assert rows["M1_N100_nest_off"]["status"] == "VALID"
    assert rows["M1_N100_nest_off"]["recording_match"] is False      # one brian2 ref, at "full"
    assert rows["M1_N100_jaxfne_full"]["recording_match"] is True
    assert rows["M1_N100_brian2_full"]["reference"] == "self"
    assert rows["M3_N1_jaxfne_full"]["status"] == "VALID"
    assert rows["M3_N1_jaxfne_full"]["reference"] == "M3_N1_jaxley_full"


def test_check_validity_nest_off_pairs_exactly_with_brian2_off(tmp_path):
    for rec_level in ("full", "reduced", "off"):
        _write(tmp_path, _vrec("brian2", 10.0, recording=rec_level))
    _write(tmp_path, _vrec("nest", 9.0, recording="off"))
    row = {r["cell"]: r for r in H.check_validity([tmp_path])}["M1_N100_nest_off"]
    assert row["status"] == "VALID" and row["reference"] == "M1_N100_brian2_off" and row["recording_match"] is True


def test_check_validity_two_references_is_unknown_not_a_guess(tmp_path):
    _write(tmp_path, _vrec("jaxfne", 10.0, recording="off"))
    _write(tmp_path, _vrec("brian2", 10.0, recording="full"))
    _write(tmp_path, _vrec("brian2", 10.0, recording="reduced"))
    rows = {r["cell"]: r for r in H.check_validity([tmp_path])}
    assert rows["M1_N100_jaxfne_off"]["status"] == "UNKNOWN"
    assert "2 brian2" in rows["M1_N100_jaxfne_off"]["reason"]


@pytest.mark.parametrize("model,n", [("M1", 100), ("M3", 1)])
def test_float64_cell_runs_in_x64(tmp_path, model, n):
    # Half the grid is float64: M1/M2 refused it without x64 and M3 ran float32 under a float64 label.
    out = tmp_path / "cell.json"
    cmd = [sys.executable, str(Path(__file__).with_name("b1_harness.py")), "--cell", "--model", model,
           "--n", str(n), "--dtype", "float64", "--recording", "full", "--seeds", "1",
           "--duration-ms", "20", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       env={**__import__("os").environ, "JAX_PLATFORMS": "cpu"})
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["status"] == "MEASURED", (rec.get("error"), r.stderr[-400:])
    assert rec["env"]["jax_enable_x64"] is True
    assert rec["env"]["state_dtype"] == "float64"


def test_check_validity_cli_exit_codes(tmp_path):
    script = Path(__file__).with_name("b1_harness.py")
    base = [sys.executable, str(script), "--check-validity", "--receipt-dir", str(tmp_path)]
    _write(tmp_path, _vrec("jaxfne", 10.0))
    _write(tmp_path, _vrec("brian2", 10.0))
    ok = subprocess.run(base, capture_output=True, text=True, timeout=60)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "validity: receipts=2 VALID=2 INVALID=0 UNKNOWN=0" in ok.stdout, ok.stdout
    _write(tmp_path, _vrec("jaxfne", 10.0, n=1000))
    bad = subprocess.run(base, capture_output=True, text=True, timeout=60)
    assert bad.returncode == 1 and "UNKNOWN=1" in bad.stdout, bad.stdout


class _DeviceLeaf:
    """Stands in for a device array: waitable, and refuses a host copy."""

    def __init__(self):
        self.waited = 0

    def block_until_ready(self):
        self.waited += 1
        return self

    def __array__(self, *args, **kwargs):
        raise AssertionError("host copy inside the timed window")


class _Signals:
    def __init__(self, sources):
        self.spikes, self.V_m = _DeviceLeaf(), _DeviceLeaf()
        self.sources = _DeviceLeaf() if sources else None


def test_timed_wait_makes_no_host_copy():
    """Prereg E1: run_s is the compiled run's wall time; the device-to-host copy is timed apart (get_s)."""
    for with_sources in (True, False):
        sig = _Signals(with_sources)
        H._block_signals(sig)
        leaves = [sig.spikes, sig.V_m] + ([sig.sources] if with_sources else [])
        assert all(leaf.waited == 1 for leaf in leaves), "every device leaf must be waited on"


def test_cell_timeout_is_reported_not_raised():
    import sys

    out = H._run_cell_process([sys.executable, "-c", "import time; time.sleep(30)"], 0.5)
    assert out.startswith("TIMEOUT"), out
    ok = H._run_cell_process([sys.executable, "-c", "print('done')"], 30)
    assert ok.startswith("rc=0") and "done" in ok, ok


def test_recording_off_rss_reported():
    full = H.run_cell(_spec("full"))
    off = H.run_cell(_spec("off"))
    assert full["status"] == "MEASURED" and off["status"] == "MEASURED"
    # Presence (not a magnitude): both modes report peak host RSS.
    assert _finite(full["peak_host_rss_mb"])
    assert _finite(off["peak_host_rss_mb"])


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tiny_plan(tmp_path):
    """Plan in the driver's format (first three grid cells); receipts live in tmp_path."""
    cells = H.grid_cells()[:3]
    for c in cells:
        c["receipt"] = str(tmp_path / (c["cell_id"] + ".json"))
    plan = tmp_path / "plan.json"
    plan.write_bytes(json.dumps({"prereg_sha256": H._prereg_sha256(), "cells": cells},
                                indent=1).encode("utf-8"))
    return plan, cells


def _receipt(tmp_path, cell, status="MEASURED") -> bytes:
    data = json.dumps({"cell": cell["cell_id"], "status": status, "run_s": [0.5, 0.6]},
                      indent=1).encode("utf-8")
    (tmp_path / (cell["cell_id"] + ".json")).write_bytes(data)
    return data


def test_manifest_pins_present_receipts(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    assert len(cells) == 3
    data = [_receipt(tmp_path, cells[0]), _receipt(tmp_path, cells[1])]
    m = H.write_manifest(tmp_path, plan)
    assert m["n_cells"] == 3 and m["n_present"] == 2
    assert m["missing"] == [cells[2]["cell_id"]]
    ids = sorted([cells[0]["cell_id"], cells[1]["cell_id"]])
    assert [c["cell_id"] for c in m["cells"]] == ids
    by_id = {c["cell_id"]: c for c in m["cells"]}
    for cid, blob in zip((cells[0]["cell_id"], cells[1]["cell_id"]), data):
        entry = by_id[cid]
        assert entry["receipt"] == cid + ".json"
        assert entry["sha256"] == _sha(blob)
        assert entry["bytes"] == len(blob)
        assert entry["status"] == "MEASURED"
    assert m["plan_sha256"] == _sha(plan.read_bytes())
    assert m["prereg_sha256"] == H._prereg_sha256()
    assert m["git_sha"] == H._git_sha()
    on_disk = (tmp_path / "manifest.json").read_bytes()
    assert json.loads(on_disk) == m
    assert on_disk == (json.dumps(m, indent=1, sort_keys=True) + "\n").encode("utf-8")


def test_manifest_bytes_are_stable(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    H.write_manifest(tmp_path, plan)
    first = (tmp_path / "manifest.json").read_bytes()
    H.write_manifest(tmp_path, plan)
    assert (tmp_path / "manifest.json").read_bytes() == first
    assert first.endswith(b"\n") and b"\r" not in first


def test_manifest_records_plan_prereg_and_check_flags_a_change(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    old = "0" * 64
    assert old != H._prereg_sha256(), "fixture must differ from the current prereg"
    blob = json.loads(plan.read_bytes())
    blob["prereg_sha256"] = old
    plan.write_bytes(json.dumps(blob, indent=1).encode("utf-8"))
    _receipt(tmp_path, cells[0])
    assert H.write_manifest(tmp_path, plan)["prereg_sha256"] == old
    assert H.check_manifest(tmp_path) == ["prereg sha mismatch: PREREG_B1_0510.md changed since the plan"]


@pytest.mark.parametrize("blob", [b"[]", b"{}", b'{"cells": 3}', b"not json"])
def test_check_malformed_manifest_is_a_problem_not_a_crash(tmp_path, blob):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    H.write_manifest(tmp_path, plan)
    (tmp_path / "manifest.json").write_bytes(blob)
    assert H.check_manifest(tmp_path) == ["manifest missing, unreadable or malformed: manifest.json"]


def test_receipt_that_is_not_an_object_refuses(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    (tmp_path / (cells[0]["cell_id"] + ".json")).write_bytes(b"[1, 2]")
    with pytest.raises(ValueError, match="not a JSON object"):
        H.write_manifest(tmp_path, plan)


def test_check_untouched_dir_is_clean(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    _receipt(tmp_path, cells[1])
    H.write_manifest(tmp_path, plan)
    assert H.check_manifest(tmp_path) == []


def test_manifest_tampered_receipt_names_cell(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    _receipt(tmp_path, cells[1])
    H.write_manifest(tmp_path, plan)
    p = tmp_path / (cells[1]["cell_id"] + ".json")
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0x01
    p.write_bytes(bytes(data))
    problems = H.check_manifest(tmp_path)
    assert len(problems) == 1, problems
    assert cells[1]["cell_id"] in problems[0]
    assert cells[0]["cell_id"] not in problems[0]


def test_manifest_deleted_receipt_is_reported(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    _receipt(tmp_path, cells[1])
    H.write_manifest(tmp_path, plan)
    (tmp_path / (cells[0]["cell_id"] + ".json")).unlink()
    problems = H.check_manifest(tmp_path)
    assert len(problems) == 1, problems
    assert cells[0]["cell_id"] in problems[0] and "absent" in problems[0]


def test_manifest_unlisted_receipt_is_reported(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    H.write_manifest(tmp_path, plan)
    _receipt(tmp_path, cells[2])  # appears after pinning: must not pass silently
    problems = H.check_manifest(tmp_path)
    assert len(problems) == 1, problems
    assert cells[2]["cell_id"] in problems[0]


def test_manifest_plan_change_is_reported(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    H.write_manifest(tmp_path, plan)
    plan.write_bytes(plan.read_bytes() + b" ")
    problems = H.check_manifest(tmp_path)
    assert len(problems) == 1, problems
    assert "plan" in problems[0]


def test_manifest_stray_receipt_raises(tmp_path):
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    (tmp_path / "stray_M9_N1_float32_cpu_B1_full.json").write_bytes(b"{}")
    try:
        H.write_manifest(tmp_path, plan)
    except ValueError as e:
        assert "stray_M9_N1_float32_cpu_B1_full.json" in str(e), e
    else:
        raise AssertionError("stray receipt was pinned silently")
    assert not (tmp_path / "manifest.json").exists()


def test_manifest_cli_exit_codes(tmp_path):
    script = Path(__file__).with_name("b1_harness.py")
    plan, cells = _tiny_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    _receipt(tmp_path, cells[1])
    base = [sys.executable, str(script), "--receipt-dir", str(tmp_path)]
    w = subprocess.run(base + ["--manifest"], capture_output=True, text=True, timeout=60)
    assert w.returncode == 0, w.stderr
    ok = subprocess.run(base + ["--check-manifest"], capture_output=True, text=True, timeout=60)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "manifest: cells=3 present=2 missing=1 not_run=0 problems=0" in ok.stdout, ok.stdout
    p = tmp_path / (cells[0]["cell_id"] + ".json")
    p.write_bytes(p.read_bytes() + b"\n")
    bad = subprocess.run(base + ["--check-manifest"], capture_output=True, text=True, timeout=60)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "manifest: cells=3 present=2 missing=1 not_run=0 problems=1" in bad.stdout, bad.stdout


def test_grid_marks_amendment_4_and_6_cells_not_run():
    cells = H.grid_cells()
    marked = [c for c in cells if c.get("not_run")]
    a4 = [c for c in marked if "amendment 4" in c["not_run"]]
    a6_m2 = [c for c in marked if c["not_run"].startswith("amendment 6") and c["model"] == "M2"]
    a6_e3 = [c for c in marked if c["not_run"].startswith("amendment 6") and c["model"] == "M1"]
    # 2 dtype x 2 device x 3 batch x 3 recording = 36 per (model, N); M1 N1e4 E3: 2 dtype x 2 device x 2 batch x 3 rec
    assert len(cells) == 396 and len(a4) == 72 and len(a6_m2) == 36 and len(a6_e3) == 24
    assert len(marked) == 72 + 36 + 24
    assert {(c["model"], c["n"]) for c in a4} == {("M1", 100000), ("M2", 100000)}
    assert {(c["model"], c["n"]) for c in a6_m2} == {("M2", 10000)}
    assert {(c["n"], c["batch"]) for c in a6_e3} == {(10000, 8), (10000, 32)}
    run = [c for c in cells if not c.get("not_run")]
    assert all(c["n"] < 10000 or (c["model"] == "M1" and c["batch"] == 1) for c in run)
    assert sum(1 for c in run if c["n"] == 10000) == 12  # M1 N1e4 B1: 2 dtype x 2 device x 3 recording


def test_baselines_mark_m2_n1e4_not_run():
    cells = H.baseline_cells()
    a6 = [c for c in cells if c.get("not_run", "").startswith("amendment 6")]
    assert {c["cell_id"] for c in a6} == {"brian2_M2_N10000_full", "brian2_M2_N10000_reduced",
                                          "brian2_M2_N10000_off", "nest_M2_N10000"}
    assert not any(c.get("not_run") for c in cells if c["model"] == "M1" and c["n"] == 10000)


@pytest.mark.parametrize(("model", "batch"), [("M2", "1"), ("M1", "8"), ("M1", "32")])
def test_cell_cli_refuses_amendment_6_cells(tmp_path, model, batch):
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("b1_harness.py")), "--cell",
                        "--model", model, "--n", "10000", "--batch", batch, "--out", str(out)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "amendment 6" in r.stderr, r.stdout + r.stderr
    assert not out.exists()


def _not_run_plan(tmp_path):
    """Two run cells and one not-run cell (M1 N1e5) in the driver's plan format."""
    grid = H.grid_cells()
    cells = [grid[0], grid[1], next(c for c in grid if c.get("not_run") and c["n"] == 100000)]
    for c in cells:
        c["receipt"] = str(tmp_path / (c["cell_id"] + ".json"))
    plan = tmp_path / "plan.json"
    plan.write_bytes(json.dumps({"prereg_sha256": H._prereg_sha256(), "cells": cells},
                                indent=1).encode("utf-8"))
    return plan, cells


def test_manifest_lists_not_run_cells_and_refuses_their_receipts(tmp_path):
    plan, cells = _not_run_plan(tmp_path)
    _receipt(tmp_path, cells[0])
    m = H.write_manifest(tmp_path, plan)
    assert m["not_run"] == [cells[2]["cell_id"]]
    assert m["missing"] == [cells[1]["cell_id"]]
    assert m["n_cells"] == 3 and m["n_present"] == 1
    assert H.check_manifest(tmp_path) == []
    _receipt(tmp_path, cells[2])
    with pytest.raises(ValueError, match="not-run cell"):
        H.write_manifest(tmp_path, plan)


def test_cell_cli_refuses_not_run_cells(tmp_path):
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("b1_harness.py")), "--cell",
                        "--model", "M2", "--n", "100000", "--out", str(out)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "amendment 4" in r.stderr, r.stdout + r.stderr
    assert not out.exists()


def test_driver_skips_not_run_cells(tmp_path, monkeypatch, capsys):
    grid = H.grid_cells()
    cells = [next(c for c in grid if c.get("not_run") and c["n"] == 100000)]
    monkeypatch.setattr(H, "grid_cells", lambda: [dict(c) for c in cells])

    def boom(cmd, timeout_s):
        raise AssertionError(f"driver launched a not-run cell: {cmd}")

    monkeypatch.setattr(H, "_run_cell_process", boom)
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--receipt-dir", str(tmp_path)])
    assert H.main() == 0
    assert "driver done: ran=0 skipped=0 not_run=1" in capsys.readouterr().out
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert plan["cells"][0]["not_run"].startswith("amendment 4")


def _cpu_cells(model_ns):
    return [c for c in H.grid_cells() if (c["model"], c["n"]) in model_ns and c["device"] == "cpu"
            and c["batch"] == 1 and c["recording"] == "off" and c["dtype"] == "float32"]


def test_driver_runs_ascending_n_and_defers_above_max_n(tmp_path, monkeypatch, capsys):
    cells = _cpu_cells({("M2", 1000), ("M1", 10000), ("M1", 100), ("M3", 1)})
    assert [c["n"] for c in cells] != sorted(c["n"] for c in cells), "fixture: plan order must not be N-ascending"
    monkeypatch.setattr(H, "grid_cells", lambda: [dict(c) for c in cells])
    order = []

    def fake(cmd, t):
        order.append(int(cmd[cmd.index("--n") + 1]))
        Path(cmd[cmd.index("--out") + 1]).write_text('{"status": "MEASURED"}', encoding="utf-8")
        return "rc=0 ok"

    monkeypatch.setattr(H, "_run_cell_process", fake)
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--max-n", "1000", "--receipt-dir", str(tmp_path)])
    assert H.main() == 0
    assert order == [1, 100, 1000]
    assert "ran=3 skipped=0 not_run=0 deferred=1" in capsys.readouterr().out
    rec = json.loads((tmp_path / (next(c for c in cells if c["n"] == 1)["cell_id"] + ".json")).read_text())
    assert rec["status"] == "MEASURED" and rec["host"]["logical_cpus"] == os.cpu_count()
    assert set(rec["host"]) == {"cpu_model", "logical_cpus", "mem_total_kb", "driver_python", "machine"}
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert len(plan["cells"]) == 4  # the plan keeps deferred cells


@pytest.mark.parametrize("result,receipt,reason", [
    ("TIMEOUT after 5 s (no receipt)", None, "TIMEOUT"),
    ("rc=1 boom", None, "nonzero exit"),
    ("rc=0 ok", None, "no receipt"),
    ("rc=0 ok", '{"status": "FAILED"}', "receipt status FAILED"),
    ("rc=0 ok", '{"cell": "x"}', "receipt status None"),
    ("rc=0 ok", '[1, 2]', "receipt status None"),
    ("rc=0 ok", '{"status": "MEASURED", "run_s": [1.0, NaN]}', "nonfinite metric run_s[1]"),
    ("rc=0 ok", '{"status": "MEASURED", "validity": {"mean_E_rate_hz": Infinity}}',
     "nonfinite metric validity.mean_E_rate_hz"),
    ("rc=0 ok", '{"status": "MEASURED", "validity": {"valid": false}}', "in-cell validity failed"),
])
def test_driver_stops_on_a_failed_cell(tmp_path, monkeypatch, capsys, result, receipt, reason):
    cells = _cpu_cells({("M3", 1), ("M3", 10)})
    monkeypatch.setattr(H, "grid_cells", lambda: [dict(c) for c in cells])
    launched = []

    def fake(cmd, t):
        launched.append(cmd)
        if receipt is not None:
            Path(cmd[cmd.index("--out") + 1]).write_text(receipt, encoding="utf-8")
        return result

    monkeypatch.setattr(H, "_run_cell_process", fake)
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--receipt-dir", str(tmp_path)])
    assert H.main() == 1
    assert len(launched) == 1
    assert f"driver stopped at {cells[0]['cell_id']}: {reason}" in capsys.readouterr().out


def test_driver_resume_stops_on_an_existing_failed_receipt(tmp_path, monkeypatch, capsys):
    cells = _cpu_cells({("M3", 1), ("M3", 10)})
    monkeypatch.setattr(H, "grid_cells", lambda: [dict(c) for c in cells])
    (tmp_path / (cells[0]["cell_id"] + ".json")).write_text('{"status": "FAILED"}', encoding="utf-8")
    (tmp_path / (cells[1]["cell_id"] + ".json")).write_text('{"status": "MEASURED"}', encoding="utf-8")
    monkeypatch.setattr(H, "_run_cell_process", lambda cmd, t: pytest.fail(f"launched {cmd}"))
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--receipt-dir", str(tmp_path)])
    assert H.main() == 1
    assert f"driver stopped at {cells[0]['cell_id']}: existing receipt status FAILED" in capsys.readouterr().out
    (tmp_path / (cells[0]["cell_id"] + ".json")).write_text('{"status": "MEASURED"}', encoding="utf-8")
    assert H.main() == 0
    assert "ran=0 skipped=2" in capsys.readouterr().out


def _timed_driver(tmp_path, monkeypatch, cells, walls, estimates):
    """Driver over `cells` whose cells take `walls` seconds on a fake clock, with an estimates file."""
    monkeypatch.setattr(H, "grid_cells", lambda: [dict(c) for c in cells])
    ticks = iter([t for w in walls for t in (0.0, w)])
    monkeypatch.setattr(H, "_clock", lambda: next(ticks))
    launched = []

    def fake(cmd, t):
        launched.append(cmd)
        Path(cmd[cmd.index("--out") + 1]).write_text('{"status": "MEASURED"}', encoding="utf-8")
        return "rc=0 ok"

    monkeypatch.setattr(H, "_run_cell_process", fake)
    est = tmp_path / "estimates.json"
    est.write_text(json.dumps(estimates), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--estimates", str(est),
                                      "--receipt-dir", str(tmp_path / "r")])
    return launched


def test_driver_stops_after_a_cell_over_twice_its_estimate(tmp_path, monkeypatch, capsys):
    cells = _cpu_cells({("M3", 1), ("M3", 10)})
    launched = _timed_driver(tmp_path, monkeypatch, cells, [20.5, 1.0], {c["cell_id"]: 10.0 for c in cells})
    assert H.main() == 1
    assert len(launched) == 1
    assert (f"driver stopped at {cells[0]['cell_id']}: over stop threshold (20.5 s > 20 s; estimate 10 s)"
            in capsys.readouterr().out)
    rec = json.loads((tmp_path / "r" / (cells[0]["cell_id"] + ".json")).read_text())
    assert rec["status"] == "MEASURED" and rec["driver"]["wall_s"] == 20.5 and rec["driver"]["estimate_s"] == 10.0
    assert rec["driver"]["stop_threshold_s"] == 20.0
    assert len(rec["driver"]["loadavg_before"]) == 3 and len(rec["driver"]["loadavg_after"]) == 3


def test_driver_resume_stays_stopped_on_an_over_estimate_receipt_until_re_costed(tmp_path, monkeypatch, capsys):
    cells = _cpu_cells({("M3", 1), ("M3", 10)})
    launched = _timed_driver(tmp_path, monkeypatch, cells, [20.5, 1.0, 1.0], {c["cell_id"]: 10.0 for c in cells})
    assert H.main() == 1
    capsys.readouterr()
    assert H.main() == 1  # plain rerun: the kept receipt still reads over 2x the unchanged estimate
    assert len(launched) == 1
    assert (f"{cells[0]['cell_id']}: existing over stop threshold (20.5 s > 20 s; estimate 10 s)"
            in capsys.readouterr().out)
    est = tmp_path / "estimates.json"
    est.write_text(json.dumps({c["cell_id"]: 10.25 for c in cells}), encoding="utf-8")  # re-costed
    assert H.main() == 0
    assert len(launched) == 2 and "ran=1 skipped=1" in capsys.readouterr().out


@pytest.mark.parametrize("value", [0, -1.0, True, "10", None, float("nan")])
def test_driver_refuses_an_estimates_file_with_a_bad_value(tmp_path, monkeypatch, capsys, value):
    cells = _cpu_cells({("M3", 1)})
    launched = _timed_driver(tmp_path, monkeypatch, cells, [1.0], {cells[0]["cell_id"]: value})
    assert H.main() == 2
    assert not launched and "estimates refused" in capsys.readouterr().err


@pytest.mark.parametrize("est,wall,stops", [
    (0.6, 9.99, False), (0.6, 10.0, False), (0.6, 10.01, True),     # short cell: the 10 s floor (Hamm 2026-11-29)
    (4.0, 9.0, False), (5.0, 10.0, False), (5.0, 10.01, True),      # 2x and the floor meet at 5 s
    (3600.0, 7200.0, False), (3600.0, 7200.5, True),                # long cell keeps 2x
])
def test_driver_stop_threshold_is_twice_the_estimate_with_a_10_s_floor(tmp_path, monkeypatch, capsys, est, wall, stops):
    cells = _cpu_cells({("M3", 1), ("M3", 10)})
    launched = _timed_driver(tmp_path, monkeypatch, cells, [wall, 1.0], {c["cell_id"]: est for c in cells})
    assert H.main() == (1 if stops else 0)
    assert len(launched) == (1 if stops else 2)
    rec = json.loads((tmp_path / "r" / (cells[0]["cell_id"] + ".json")).read_text())
    assert rec["driver"]["wall_s"] == wall  # the measured timing is reported unchanged
    assert rec["driver"]["estimate_s"] == est and rec["driver"]["stop_threshold_s"] == max(2 * est, 10.0)
    assert H.CELL_TIMEOUT_S == 72 * 3600


@pytest.mark.parametrize("wall,stops", [(8.0, False), (10.0, False), (10.5, True)])
def test_driver_resume_applies_the_10_s_floor_to_a_kept_receipt(tmp_path, monkeypatch, capsys, wall, stops):
    cells = _cpu_cells({("M3", 1)})
    launched = _timed_driver(tmp_path, monkeypatch, cells, [1.0], {cells[0]["cell_id"]: 0.6})
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / (cells[0]["cell_id"] + ".json")).write_text(
        json.dumps({"status": "MEASURED", "driver": {"wall_s": wall, "estimate_s": 0.6}}), encoding="utf-8")
    assert H.main() == (1 if stops else 0)
    assert not launched
    assert ("existing over stop threshold" in capsys.readouterr().out) == stops


def test_driver_continues_at_twice_the_estimate(tmp_path, monkeypatch, capsys):
    cells = _cpu_cells({("M3", 1), ("M3", 10)})
    launched = _timed_driver(tmp_path, monkeypatch, cells, [20.0, 19.9], {c["cell_id"]: 10.0 for c in cells})
    assert H.main() == 0
    assert len(launched) == 2 and "ran=2" in capsys.readouterr().out


def test_driver_refuses_a_cell_without_an_estimate(tmp_path, monkeypatch, capsys):
    cells = _cpu_cells({("M3", 1), ("M3", 10)})
    launched = _timed_driver(tmp_path, monkeypatch, cells, [1.0, 1.0], {cells[0]["cell_id"]: 10.0})
    assert H.main() == 1
    assert len(launched) == 1
    assert f"driver stopped at {cells[1]['cell_id']}: no estimate" in capsys.readouterr().out


def test_baseline_plan_cells():
    cells = H.baseline_cells()
    by_tool = {t: [c for c in cells if c["tool"] == t] for t in H.BASELINE_TOOLS}
    assert len(by_tool["brian2"]) == 24 and len(by_tool["nest"]) == 8 and len(by_tool["jaxley"]) == 3
    assert len({c["cell_id"] for c in cells}) == len(cells) == 35
    assert {c["recording"] for c in by_tool["brian2"]} == set(H.GRID_RECORDING)
    assert all(c["device"] == "cpu" and c["seeds"] == H.GRID_SEEDS for c in cells)
    assert {c["dtype"] for c in cells if c["tool"] != "jaxley"} == {"float64"}
    assert {c["dtype"] for c in by_tool["jaxley"]} == {"float32"}  # Jaxley solves float32 (b1_jaxley.py)
    assert {c["recording"] for c in by_tool["nest"]} == {"off"}  # spikes only (b1_nest.py)
    assert {c["recording"] for c in by_tool["jaxley"]} == {"full"}  # V of every cell (b1_jaxley.py)
    marked = [c for c in cells if c.get("not_run")]
    assert len(marked) == 8 + 4  # amendment 4 (N1e5) + amendment 6 (M2 N1e4: Brian2 x3 recordings, NEST)
    assert {(c["model"], c["n"]) for c in marked} == {("M1", 100000), ("M2", 100000), ("M2", 10000)}


def test_cell_cmd_routes_each_tool(tmp_path):
    b3 = "/venv/b3/python"
    seen = {}
    for c in H.baseline_cells() + H.grid_cells()[:1]:
        c["receipt"] = str(tmp_path / (c["cell_id"] + ".json"))
        cmd = H._cell_cmd(c, b3)
        assert cmd[cmd.index("--out") + 1] == c["receipt"]
        assert cmd[cmd.index("--seeds") + 1] == "1,2,3,4,5"
        assert cmd[cmd.index("--recording") + 1] == c["recording"]  # every tool receives the plan's level
        seen[c.get("tool", "jaxfne")] = cmd
    assert seen["brian2"][0] == b3 and seen["brian2"][1].endswith("b1_brian2.py")
    assert seen["brian2"][seen["brian2"].index("--dtype") + 1] == "float64"
    assert seen["brian2"][seen["brian2"].index("--target") + 1] == "numpy"
    assert seen["nest"][0] == b3 and seen["nest"][1].endswith("b1_nest.py")
    assert seen["jaxley"][0] == sys.executable and seen["jaxley"][1].endswith("b1_jaxley.py")
    assert seen["jaxfne"][1].endswith("b1_harness.py") and "--batch" in seen["jaxfne"]


def test_driver_only_device_and_baselines_need_b3(tmp_path, monkeypatch, capsys):
    grid = [c for c in H.grid_cells() if c["model"] == "M3" and c["n"] == 1 and c["batch"] == 1
            and c["recording"] == "off" and c["dtype"] == "float32"]
    assert {c["device"] for c in grid} == {"cpu", "gpu"}
    monkeypatch.setattr(H, "grid_cells", lambda: [dict(c) for c in grid])
    launched = []
    def fake(cmd, t):
        launched.append((cmd, t))
        Path(cmd[cmd.index("--out") + 1]).write_text('{"status": "MEASURED"}', encoding="utf-8")
        return "rc=0 ok"

    monkeypatch.setattr(H, "_run_cell_process", fake)
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--only-device", "cpu",
                                      "--receipt-dir", str(tmp_path)])
    assert H.main() == 0
    assert len(launched) == 1 and launched[0][0][launched[0][0].index("--device") + 1] == "cpu"
    assert launched[0][1] == H.CELL_TIMEOUT_S >= 51 * 3600
    assert "ran=1 skipped=1 not_run=0" in capsys.readouterr().out
    launched.clear()
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--only-device", "cpu", "--cell-timeout-s", "123",
                                      "--receipt-dir", str(tmp_path / "t")])
    assert H.main() == 0
    assert [t for _, t in launched] == [123.0]
    monkeypatch.setattr(sys, "argv", ["b1_harness.py", "--driver", "--baselines", "--receipt-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        H.main()
