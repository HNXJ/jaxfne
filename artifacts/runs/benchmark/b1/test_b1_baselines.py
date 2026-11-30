"""B1 simulator baselines: receipt shape, null-with-reason, spikes>0.

Brian2/NEST/Jaxley run_cell receipts mirror b1_harness.py fields; every
null leaf carries a reason in ``unavailable``.
"""
import ast
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "artifacts/runs/benchmark/b1")


def test_m3_default_grid_matches_signed_prereg():
    """B1 M3 signed-grid contract: defaults must not silently select a pilot grid."""
    baseline = Path(__file__).resolve().parent / "b1_jaxley.py"
    tree = ast.parse(baseline.read_text(encoding="utf-8"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {
                    "GRID_DURATION_MS", "GRID_DT_MS"
                }:
                    constants[target.id] = ast.literal_eval(node.value)
    assert constants == {"GRID_DURATION_MS": 1000.0, "GRID_DT_MS": 0.1}


def check_receipt(rec):
    assert rec["status"] == "MEASURED", rec.get("error")
    assert rec["simulator_version"], "simulator_version must be reported"
    agr = rec["numerical_agreement"]
    assert agr["total_spikes"] > 0
    assert agr["total_spikes"] == sum(agr["spike_counts"].values())
    assert rec["validity"]["spikes_gt_zero"] is True
    assert rec["validity"]["valid"] is True
    for entry in rec["unavailable"]:
        assert set(entry) >= {"field", "reason"}, entry
        assert entry["reason"], entry
    assert rec["wall_s"] > 0
    # One E rate per timed seed; the last equals the agreement block's E rate (same run, own code path).
    val = rec["validity"]
    assert len(val["seed_E_rates_hz"]) == len(rec["seeds"])
    assert val["seed_E_rates_hz"][-1] == pytest.approx(val["mean_E_rate_hz"], rel=1e-12)
    assert val["mean_E_rate_seeds_hz"] == pytest.approx(sum(val["seed_E_rates_hz"]) / len(rec["seeds"]), rel=1e-12)


def test_brian2_m1():
    pytest.importorskip("brian2")
    from b1_brian2 import run_cell
    rec = run_cell({"model": "M1", "n": 100, "dtype": "float32",
                    "target": "numpy", "recording": "off", "seeds": [7, 8],
                    "duration_ms": 100.0, "dt_ms": 0.1})
    check_receipt(rec)


def test_brian2_m2():
    pytest.importorskip("brian2")
    from b1_brian2 import run_cell
    rec = run_cell({"model": "M2", "n": 100, "dtype": "float32",
                    "target": "numpy", "recording": "off", "seeds": [7, 8],
                    "duration_ms": 100.0, "dt_ms": 0.1})
    check_receipt(rec)


def test_nest_m1():
    pytest.importorskip("nest")
    from b1_nest import run_cell
    rec = run_cell({"model": "M1", "n": 100, "dtype": "float64",
                    "recording": "off", "seeds": [7, 8],
                    "duration_ms": 100.0, "dt_ms": 0.1})
    check_receipt(rec)


def test_nest_m2():
    pytest.importorskip("nest")
    from b1_nest import run_cell
    rec = run_cell({"model": "M2", "n": 100, "dtype": "float64",
                    "recording": "off", "seeds": [7, 8],
                    "duration_ms": 100.0, "dt_ms": 0.1})
    check_receipt(rec)


def test_brian2_m1_input_reaches_threshold_check_undecayed():
    """Delta-jump LIF order is decay, input, threshold (jaxfne emitters_lif, NEST iaf_psc_delta).

    Brian2's default schedule checks the threshold before the step's input and
    decays it first, which raises the effective threshold by theta*dt/tau = J;
    with forward Euler the external-only M1 rate read 2.72 Hz against 3.36 Hz fixed (P-078).
    """
    brian2 = pytest.importorskip("brian2")
    import b1_brian2 as h

    p, _ = h._m1_params(100)
    net, G, _ = h._build_M1(brian2, 100, p, 0, 0.1)
    inputs = [o for o in net.objects if isinstance(o, brian2.PoissonInput)]
    inputs += [c for o in net.objects if isinstance(o, brian2.Synapses) for c in o.contained_objects
               if isinstance(c, brian2.synapses.synapses.SynapticPathway)]
    assert len(inputs) == 3, inputs
    assert {o.when for o in inputs} == {"before_thresholds"}
    assert G["g"].state_updater.method_choice == "exact"


def test_nest_m2_recurrent_jump_is_weight_times_dt():
    """NEST izhikevich adds a spike weight to V directly; the lane and Brian2 jump by w*dt."""
    nest = pytest.importorskip("nest")
    import numpy as np

    import b1_nest as h

    nest.set_verbosity("M_ERROR")
    nest.ResetKernel()
    nest.SetKernelStatus({"resolution": 0.1})
    p, _ = h._m2_params(100)
    nodes, _ = h._build_M2(nest, 100, p, 0.1, np.random.default_rng(0))
    w = np.asarray(nest.GetConnections(nodes, nodes).get("weight"))
    assert w.size == 100 * 100
    assert w.max() <= 0.1 and w.min() >= -0.2
    assert w.max() > 0.09 and w.min() < -0.18  # scaled ranges are realized, not clipped


def test_baselines_refuse_recording_they_do_not_run(capsys):
    from b1_nest import run_cell as nest_cell
    with pytest.raises(ValueError, match="spikes only"):
        nest_cell({"model": "M1", "n": 100, "recording": "full", "seeds": [7]})
    from b1_jaxley import run_cell as jaxley_cell
    with pytest.raises(ValueError, match="V of every cell"):
        jaxley_cell({"model": "M3", "n": 1, "recording": "off", "seeds": [7]})
    import b1_jaxley
    import b1_nest
    for mod, other in ((b1_nest, "full"), (b1_jaxley, "off")):  # the CLI refuses too (argparse exits 2)
        with pytest.raises(SystemExit) as e:
            mod.main(["--recording", other])
        assert e.value.code == 2
        assert "invalid choice" in capsys.readouterr().err  # the flag exists and limits the value


def test_jaxley_m3():
    pytest.importorskip("jaxley")
    from b1_jaxley import run_cell
    rec = run_cell({"model": "M3", "n": 1, "dtype": "float32",
                    "recording": "full", "seeds": [7, 8],
                    "duration_ms": 100.0, "dt_ms": 0.025})
    check_receipt(rec)
    # Jaxley's agreement rate shares the per-seed formula; check against spikes / (n * t) from the receipt.
    expect = rec["numerical_agreement"]["total_spikes"] / (rec["n"] * rec["duration_ms"] / 1000.0)
    assert rec["validity"]["seed_E_rates_hz"][-1] == pytest.approx(expect, rel=1e-12)
