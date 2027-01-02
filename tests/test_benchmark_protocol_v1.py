"""Focused, non-timing tests for scripts/benchmark_protocol_v1.py (P-06).

Deliberately no timing thresholds and no large benchmarks: the script's real
workloads (N=1000) stay out of the test lane. These tests cover the
deterministic contract: arg parsing/defaults, structured GPU skip, JSON
schema, and a tiny CPU-safe measurement path.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_protocol_v1.py"

REQUIRED_KEYS = {
    "schema_version",
    "claim_level",
    "status",
    "backend_requested",
    "backend_resolved",
    "backend_note",
    "device",
    "jax_version",
    "jaxlib_version",
    "dtype",
    "jit_policy_resolved",
    "workload",
    "flags",
    "modes",
}


def _load_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark_protocol_v1", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_exists_and_imports():
    assert SCRIPT_PATH.exists()
    module = _load_module()
    for name in ("parse_args", "resolve_backend", "measure_mode",
                 "gpu_skip_report", "build_report", "main"):
        assert hasattr(module, name)


def test_cli_defaults():
    """The documented flag contract: conservative defaults, no surprises."""
    module = _load_module()
    ns = module.parse_args([])
    assert ns.backend == "auto"
    assert ns.runs == 3
    assert ns.warmup == 1
    assert ns.seed == 0
    assert ns.mode == "both"
    assert ns.record_fields == "off"
    assert ns.record_weight_trace == "off"
    assert ns.preset == "default"
    assert ns.json_out is None


def test_cli_rejects_invalid_backend_mode():
    module = _load_module()
    with pytest.raises(SystemExit):
        module.parse_args(["--backend", "tpu"])
    with pytest.raises(SystemExit):
        module.parse_args(["--mode", "both_hdp"])


def test_gpu_skip_report_is_structured_and_json_safe():
    module = _load_module()
    report = module.gpu_skip_report()
    assert report["status"] == "skipped"
    assert report["backend_requested"] == "gpu"
    assert report["backend_resolved"] is None
    assert "no CPU fallback" in report["skip_reason"]
    assert report["schema_version"] == module.SCHEMA_VERSION
    assert not report["modes"]
    json.dumps(report, allow_nan=False)


def test_gpu_skip_when_no_gpu(monkeypatch, tmp_path, capsys):
    """main() with --backend gpu on a GPU-less machine: structured skip, exit 0."""
    module = _load_module()

    def _no_gpu(platform_=None):
        raise RuntimeError("Unknown backend: 'gpu' requested ... Platforms present are: cpu")

    monkeypatch.setattr(module.jax, "devices", _no_gpu)
    out_path = tmp_path / "gpu_skip.json"
    exit_code = module.main(["--backend", "gpu", "--json-out", str(out_path)])
    assert exit_code == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["status"] == "skipped"
    assert "SKIP" in capsys.readouterr().out


def test_report_schema_and_json_safe(tmp_path):
    """build_report produces the documented schema on a mocked path."""
    module = _load_module()
    fake_args = module.parse_args(["--seed", "7", "--preset", "large"])
    fake_modes = {
        "standard": {
            "mode": "standard",
            "warmup_runs": 1,
            "measured_runs": 2,
            "timings_seconds": [0.5, 0.6],
            "median_seconds": 0.55,
            "min_seconds": 0.5,
            "max_seconds": 0.6,
            "shape_summary": {"V_m": [100, 8]},
            "finite_summary": {"V_m": True},
        }
    }
    report = module.build_report(
        args=fake_args,
        backend_resolved="cpu",
        backend_note="forced",
        mode_results=fake_modes,
        n_steps=100,
    )
    assert REQUIRED_KEYS <= set(report.keys())
    assert report["status"] == "ok"
    assert report["workload"]["seed"] == 7
    assert report["workload"]["preset"] == "large"
    json.dumps(report, allow_nan=False)  # strict JSON-safe
    out = tmp_path / "r.json"
    module._write_report(report, str(out))
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "ok"


def _tiny_standard_run(module):
    cfg = (
        module.jtfne.configuration()
        .network(name="t", kind="cortical_column", n=8)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(domain="laminar_column", conductivity="proxy",
               boundary="mean_zero_neumann", gauge="mean_zero")
        .probe(name="probe", modes=["spikes", "V_m"])
    )
    model = module.jtfne.construct(cfg)
    return module.measure_mode(
        mode="standard",
        model=model,
        n_neurons=8,
        duration_ms=20.0,
        dt_ms=2.0,
        seed=0,
        backend="cpu",
        warmup=0,
        runs=1,
        record_fields=False,
        record_weight_trace=False,
    )


def test_measure_mode_tiny_end_to_end():
    """A tiny CPU-safe run returns real structure with valid shape/finite fields."""
    module = _load_module()
    result = _tiny_standard_run(module)
    assert result["mode"] == "standard"
    assert result["measured_runs"] == 1
    assert result["timings_seconds"][0] >= 0.0
    assert result["median_seconds"] == result["timings_seconds"][0]
    assert result["shape_summary"]["V_m"][0] == 10  # 20ms / 2ms
    assert result["finite_summary"]["V_m"] is True


PAPER_BENCH_SCRIPT = REPO_ROOT / "paper" / "source_to_field" / "run_paper_benchmarks.py"

PAPER_PROVENANCE_KEYS = {
    "git_sha",
    "git_sha_short",
    "dirty",
    "jax_version",
    "jaxfne_version",
    "python_version",
    "device",
    "backend",
    "x64_enabled",
    "matmul_precision",
    "repeats",
    "smoke",
}

CORE_BENCH_KEYS = {
    "poisson_1d_N41",
    "poisson_1d_N256",
    "poisson_1d_N1024",
    "jansen_rit_1000",
    "rate_N32_2000",
    "adex2comp_gm_N512_G8_500",
    "izhikevich_edge_N128_E1024_500",
    "model_tune_izh_N20_4steps",
}


def _load_paper_bench_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("run_paper_benchmarks", PAPER_BENCH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paper_bench_refuses_stored_data_dir(tmp_path, monkeypatch):
    """Refuses writing directly into, beneath, or via symlink/TMPDIR to paper/source_to_field/data/."""
    import tempfile

    mod = _load_paper_bench_module()
    stored = REPO_ROOT / "paper" / "source_to_field" / "data"
    with pytest.raises(ValueError, match="stored paper data"):
        mod._resolve_out_dir(str(stored))
    with pytest.raises(ValueError, match="stored paper data"):
        mod._resolve_out_dir(str(stored / "nested_sub"))

    link = tmp_path / "data_link"
    link.symlink_to(stored)
    with pytest.raises(ValueError, match="stored paper data"):
        mod._resolve_out_dir(str(link))
    with pytest.raises(ValueError, match="stored paper data"):
        mod._resolve_out_dir(str(link / "nested_sub"))

    monkeypatch.setattr(tempfile, "tempdir", str(stored))
    with pytest.raises(ValueError, match="stored paper data"):
        mod._resolve_out_dir(None)


def test_paper_bench_block_ready_mixed_pytree():
    """_block_ready synchronizes JAX arrays and leaves NumPy/scalars untouched."""
    import jax.numpy as jnp
    import numpy as np

    mod = _load_paper_bench_module()
    payload = {
        "jax_arr": jnp.arange(4, dtype=jnp.float32),
        "np_arr": np.ones(2, dtype=np.float64),
        "nested": (jnp.asarray(3.0), 42, "ok", None),
    }
    out = mod._block_ready(payload)
    assert out is payload
    assert float(out["jax_arr"][-1]) == 3.0
    assert float(out["np_arr"][0]) == 1.0


def test_paper_bench_smoke_core_hh_phase_b_schemas(tmp_path):
    """Smoke CPU runs emit stored-compatible schemas with full provenance and warm runs."""
    mod = _load_paper_bench_module()
    out_dir = tmp_path / "bench_out"

    assert mod.main(["--mode", "core", "--smoke", "--repeats", "2", "--out-dir", str(out_dir)]) == 0
    core = json.loads((out_dir / "phase2_benchmarks.json").read_text(encoding="utf-8"))
    assert {"sha", "backend", "tree", "benchmarks", "provenance"} <= set(core.keys())
    assert PAPER_PROVENANCE_KEYS <= set(core["provenance"].keys())
    assert core["provenance"]["repeats"] == 2
    assert core["provenance"]["smoke"] is True
    assert set(core["benchmarks"].keys()) == CORE_BENCH_KEYS
    for key in CORE_BENCH_KEYS - {"model_tune_izh_N20_4steps"}:
        entry = core["benchmarks"][key]
        assert {"cold_s", "warm_med_s", "warm_runs_s"} <= set(entry.keys())
        assert len(entry["warm_runs_s"]) == 2
    assert "wall_s" in core["benchmarks"]["model_tune_izh_N20_4steps"]

    assert (
        mod.main(["--mode", "hh_multi", "--smoke", "--repeats", "2", "--out-dir", str(out_dir)]) == 0
    )
    hh = json.loads((out_dir / "phase2_hh_multi.json").read_text(encoding="utf-8"))
    assert isinstance(hh, list) and len(hh) == 2
    for row in hh:
        assert {
            "C",
            "N",
            "n_steps",
            "backend",
            "cold_s",
            "warm_s",
            "warm_runs_s",
            "v_final_mean",
            "provenance",
        } <= set(row.keys())
        assert len(row["warm_runs_s"]) == 2
        assert PAPER_PROVENANCE_KEYS <= set(row["provenance"].keys())

    assert (
        mod.main(
            ["--mode", "phase_b_cpu", "--smoke", "--repeats", "2", "--out-dir", str(out_dir)]
        )
        == 0
    )
    pb = json.loads((out_dir / "phase_b_cpu.json").read_text(encoding="utf-8"))
    assert {
        "mode",
        "device",
        "N",
        "n_edges",
        "T_s",
        "dt_ms",
        "n_steps",
        "spikes_only",
        "adex2comp_group_masks_streaming",
        "record_v",
        "peak_rss_mb",
        "gpu_memory_stats",
        "provenance",
    } <= set(pb.keys())
    assert PAPER_PROVENANCE_KEYS <= set(pb["provenance"].keys())
    assert pb["provenance"]["backend"] == "cpu"
    assert pb["device"].startswith("cpu")
    assert len(pb["spikes_only"]["adex"]["steady_runs_s"]) == 2
    assert len(pb["spikes_only"]["adex2comp"]["steady_runs_s"]) == 2
    assert len(pb["adex2comp_group_masks_streaming"]["steady_runs_s"]) == 2
    assert len(pb["record_v"]["adex"]["steady_runs_s"]) == 2
    assert len(pb["record_v"]["adex2comp"]["steady_runs_s"]) == 2


def test_paper_bench_closure_skips_cl1_without_ref_repo(tmp_path):
    """Closure mode skips cl1_t2_parity cleanly when --cl1-ref-repo is omitted."""
    mod = _load_paper_bench_module()
    cl1 = mod.measure_cl1_t2_parity(None)
    assert cl1 == {"status": "skipped", "reason": "no --cl1-ref-repo supplied"}
    out_dir = tmp_path / "closure_out"
    assert (
        mod.main(["--mode", "closure", "--smoke", "--repeats", "2", "--out-dir", str(out_dir)]) == 0
    )
    qual = json.loads((out_dir / "phase_b_closure_qual.json").read_text(encoding="utf-8"))
    assert {"ocma_cancellation", "kcl_4cell", "cl1_t2_parity", "isolated_vmhwm", "provenance"} <= (
        set(qual.keys())
    )
    assert qual["cl1_t2_parity"]["status"] == "skipped"
    assert len(qual["ocma_cancellation"]) == 9
    assert {"cpu_f32", "cpu_f64"} <= set(qual["kcl_4cell"].keys())
    assert "kcl_sum_residual_pA" in qual["kcl_4cell"]["cpu_f32"]
    assert "adex2comp_record_v" in qual["isolated_vmhwm"]["cpu"]
    assert PAPER_PROVENANCE_KEYS <= set(qual["provenance"].keys())


def test_paper_bench_tree_size_gate():
    """Repo stays within the tracked-file budget."""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_tree_size.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "violations=0" in proc.stdout
