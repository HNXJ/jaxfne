"""Regression tests for workload-defaults benchmark and batch/record contracts (0.5.20)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import numpy as np

from _receipt_hygiene import _assert_no_private_strings, _reject_non_rfc8259_constant
from jaxfne import RuntimeConfig, Simulation, configuration, construct
from jaxfne._runtime_config import _device_scope
from jaxfne.emitters import simulate_edge_recurrent_izhikevich, simulate_eig_izhikevich

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "artifacts" / "runs" / "benchmark" / "workload_defaults_0520"
BENCH_JSON = BENCH_DIR / "workload_defaults_0520.json"
BENCH_SCRIPT = BENCH_DIR / "bench_workload_defaults_0520.py"
POSTHOIST_JSON = BENCH_DIR / "workload_defaults_0520_posthoist.json"
POSTHOIST_SCRIPT = BENCH_DIR / "bench_workload_defaults_0520_posthoist.py"


def _build_model(n_neurons: int = 32):
    cfg = (
        configuration()
        .network(n=n_neurons)
        .emitter(family="izhikevich", preset="cortical_eig")
        .field(
            domain="laminar_column",
            conductivity="proxy",
            boundary="mean_zero_neumann",
            gauge="mean_zero",
        )
        .probe(name="p", n_contacts=4)
    )
    return construct(cfg)


def test_simulate_batch_zero_noise_parity_vs_serial_model_simulate():
    """Public Model.simulate_batch matches Model.simulate exactly when noise_scale=0."""
    n_neurons = 32
    duration_ms = 50.0
    dt_ms = 0.5
    n_steps = 100
    batch_size = 4
    seed = 7

    model = _build_model(n_neurons)
    rt_batch = RuntimeConfig(
        backend="cpu",
        dtype="float32",
        jit=True,
        vmap=True,
        recurrent_backend="dense",
        hdp_params={"noise_scale": 0.0},
    )
    rt_serial = RuntimeConfig(
        backend="cpu",
        dtype="float32",
        jit=True,
        vmap=False,
        recurrent_backend="dense",
        hdp_params={"noise_scale": 0.0},
    )
    sim_batch = Simulation(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        seed=seed,
        record_sources=True,
        record_fields=False,
        runtime=rt_batch,
    )
    sim_serial = Simulation(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        seed=seed,
        record_sources=True,
        record_fields=False,
        runtime=rt_serial,
    )

    batch_out = model.simulate_batch(sim_batch, n_seeds=batch_size, seed=seed)
    serial_out = model.simulate(sim_serial)

    assert batch_out["V_m"].shape == (batch_size, n_steps, n_neurons)
    assert batch_out["spikes"].shape == (batch_size, n_steps, n_neurons)
    assert batch_out["sources"].shape == (batch_size, n_steps, n_neurons)
    assert np.all(np.isfinite(np.asarray(batch_out["V_m"])))
    assert np.all(np.isfinite(np.asarray(batch_out["sources"])))

    bv0 = np.asarray(batch_out["V_m"][0], dtype=np.float32)
    sv = np.asarray(serial_out.V_m, dtype=np.float32)
    bs0 = np.asarray(batch_out["spikes"][0], dtype=np.float32)
    ss = np.asarray(serial_out.spikes, dtype=np.float32)
    assert np.array_equal(bs0, ss)
    assert float(np.max(np.abs(bv0 - sv))) <= 1e-4


def test_simulate_batch_noisy_member0_parity_vs_serial_kernel():
    """With default noise, simulate_batch member 0 matches serial kernel on split key 0."""
    n_neurons = 32
    duration_ms = 50.0
    dt_ms = 0.5
    n_steps = 100
    batch_size = 4
    seed = 3

    model = _build_model(n_neurons)
    emitter = model.params["emitter"]
    rt = RuntimeConfig(
        backend="cpu",
        dtype="float32",
        jit=True,
        vmap=True,
        recurrent_backend="dense",
    )
    sim = Simulation(
        duration_ms=duration_ms,
        dt_ms=dt_ms,
        seed=seed,
        record_sources=True,
        record_fields=False,
        runtime=rt,
    )
    batch_out = model.simulate_batch(sim, n_seeds=batch_size, seed=seed)
    with _device_scope("cpu"):
        key0 = jax.random.split(jax.random.PRNGKey(seed), batch_size)[0]
        sv, ss, ssrc = simulate_eig_izhikevich(emitter, n_steps, dt_ms, key0, dtype="float32")

    assert batch_out["V_m"].shape == (batch_size, n_steps, n_neurons)
    assert np.all(np.isfinite(np.asarray(batch_out["V_m"])))
    assert np.all(np.isfinite(np.asarray(batch_out["sources"])))

    bv0 = np.asarray(batch_out["V_m"][0], dtype=np.float32)
    bs0 = np.asarray(batch_out["spikes"][0], dtype=np.float32)
    bsrc0 = np.asarray(batch_out["sources"][0], dtype=np.float32)
    sv_np = np.asarray(sv, dtype=np.float32)
    ss_np = np.asarray(ss, dtype=np.float32)
    ssrc_np = np.asarray(ssrc, dtype=np.float32)

    assert np.array_equal(bs0, ss_np)
    assert int(np.sum(bs0 > 0.5)) == int(np.sum(ss_np > 0.5))
    assert float(np.max(np.abs(bv0 - sv_np))) <= 1e-4
    assert float(np.max(np.abs(bsrc0 - ssrc_np))) <= 1e-4


def test_record_v_and_record_sources_reduce_bytes_with_identical_spikes():
    """Omitting voltages and/or sources lowers output nbytes while keeping exact spikes."""
    model = _build_model(32)
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    n_steps = 80
    dt_ms = 0.5
    key = jax.random.PRNGKey(0)

    results = {}
    for rv, rs in ((True, True), (False, True), (True, False), (False, False)):
        voltages, spikes, sources, _ = simulate_edge_recurrent_izhikevich(
            emitter,
            edges,
            n_steps,
            dt_ms,
            key,
            dtype="float32",
            record_v=rv,
            record_sources=rs,
        )
        total_bytes = (
            (0 if voltages is None else int(np.asarray(voltages).nbytes))
            + int(np.asarray(spikes).nbytes)
            + (0 if sources is None else int(np.asarray(sources).nbytes))
        )
        results[(rv, rs)] = (voltages, np.asarray(spikes, dtype=np.float32), sources, total_bytes)

    ref_v, ref_spk, ref_src, ref_bytes = results[(True, True)]
    assert ref_v is not None and ref_src is not None
    assert results[(False, True)][0] is None and results[(False, True)][2] is not None
    assert results[(True, False)][0] is not None and results[(True, False)][2] is None
    assert results[(False, False)][0] is None and results[(False, False)][2] is None

    for combo in ((False, True), (True, False), (False, False)):
        _, spk, _, nbytes = results[combo]
        assert np.array_equal(spk, ref_spk), f"Spike mismatch for (record_v, record_sources)={combo}"
        assert nbytes < ref_bytes, f"Expected fewer bytes for {combo}: {nbytes} >= {ref_bytes}"


def test_workload_defaults_benchmark_receipt_and_script_hygiene():
    """Verify strict RFC 8259 JSON schema, privacy hygiene, and key measured inequalities."""
    assert BENCH_SCRIPT.is_file(), f"Missing benchmark script: {BENCH_SCRIPT}"
    _assert_no_private_strings(BENCH_SCRIPT.read_text(encoding="utf-8"), BENCH_SCRIPT.name)

    assert BENCH_JSON.is_file(), f"Missing benchmark receipt: {BENCH_JSON}"
    raw = BENCH_JSON.read_text(encoding="utf-8")
    _assert_no_private_strings(raw, BENCH_JSON.name)

    data = json.loads(raw, parse_constant=_reject_non_rfc8259_constant)
    assert data["schema"] == "jaxfne_workload_defaults_0520_v1"
    assert data["defaults_changed"] is False
    assert isinstance(data["host_load_note"], str) and data["host_load_note"].strip()
    assert data["jax_version"]
    assert data["jaxfne_version"] == "0.5.20"
    assert data["device"]

    crossover = data["small_n_crossover"]["rows"]
    assert [r["N"] for r in crossover] == [32, 64, 128, 256, 512]
    for r in crossover:
        assert math.isfinite(r["cpu_median_ms"]) and r["cpu_median_ms"] > 0
        assert math.isfinite(r["gpu_median_ms"]) and r["gpu_median_ms"] > 0
        assert math.isfinite(r["max_abs_dV_mV"])

    batch_rows = {int(r["B"]): r for r in data["batched_gpu_throughput"]["rows"]}
    assert set(batch_rows) == {1, 16, 64}
    assert batch_rows[64]["amortized_ms_per_sim"] < batch_rows[1]["median_wall_ms"]
    for b in (1, 16, 64):
        assert batch_rows[b]["parity_seed0_vs_serial"]["spikes_exact_equal"] is True
        assert batch_rows[b]["v_m_shape"][0] == b

    rec_rows = {
        (bool(r["record_v"]), bool(r["record_sources"])): r
        for r in data["record_flags_tradeoff"]["rows"]
    }
    assert set(rec_rows) == {(True, True), (False, True), (True, False), (False, False)}
    full_bytes = rec_rows[(True, True)]["total_trace_nbytes"]
    full_spikes = rec_rows[(True, True)]["spike_count"]
    assert rec_rows[(False, False)]["total_trace_nbytes"] < full_bytes
    assert rec_rows[(False, True)]["total_trace_nbytes"] < full_bytes
    assert rec_rows[(True, False)]["total_trace_nbytes"] < full_bytes
    any_gpu_spike_diff = False
    for (rv, rs), row in rec_rows.items():
        assert row["v_m_is_none"] is (not rv)
        assert row["sources_is_none"] is (not rs)
        assert math.isfinite(row["median_wall_ms"]) and row["median_wall_ms"] > 0
        if not row["spikes_exact_equal_to_full"]:
            any_gpu_spike_diff = True
            assert abs(row["spike_count"] - full_spikes) <= max(5, int(0.005 * full_spikes))
    if any_gpu_spike_diff:
        note = data["record_flags_tradeoff"].get("gpu_parity_note", "")
        assert isinstance(note, str) and note.strip(), (
            "gpu_parity_note must document observed GPU spike differences"
        )


def test_workload_defaults_posthoist_receipt_and_script_hygiene():
    """Verify post-hoist GPU receipt, tune(batch_candidates=True) schema, finiteness, and privacy."""
    assert POSTHOIST_SCRIPT.is_file(), f"Missing post-hoist benchmark script: {POSTHOIST_SCRIPT}"
    _assert_no_private_strings(POSTHOIST_SCRIPT.read_text(encoding="utf-8"), POSTHOIST_SCRIPT.name)

    assert POSTHOIST_JSON.is_file(), f"Missing post-hoist benchmark receipt: {POSTHOIST_JSON}"
    raw = POSTHOIST_JSON.read_text(encoding="utf-8")
    _assert_no_private_strings(raw, POSTHOIST_JSON.name)

    data = json.loads(raw, parse_constant=_reject_non_rfc8259_constant)
    assert data["schema"] == "jaxfne_workload_defaults_0520_posthoist_v1"
    assert data["defaults_changed"] is False
    assert data["jaxfne_version"] == "0.5.20"
    assert len(data["base_commit"]) == 40
    assert data["jax_version"]
    assert data["device"]
    assert isinstance(data["host_load_note"], str) and data["host_load_note"].strip()

    snap = data["host_load_snapshot"]
    expected_snap_keys = {
        "active_jobs",
        "active_ram_gib",
        "active_cpus",
        "active_vram_gib",
        "host_ram_avail_gib",
        "host_ram_total_gib",
        "host_cpus",
        "gpu_vram_free_gib",
        "gpu_vram_total_gib",
        "exclusive_lock_state",
        "queue_state",
    }
    assert set(snap) == expected_snap_keys
    for key, val in snap.items():
        if isinstance(val, (int, float)):
            assert math.isfinite(float(val)), f"Non-finite host_load_snapshot[{key!r}]"

    crossover = data["small_n_crossover"]["rows"]
    assert [r["N"] for r in crossover] == [32, 64, 128, 256, 512]
    for r in crossover:
        assert math.isfinite(r["cpu_median_ms"]) and r["cpu_median_ms"] > 0
        assert math.isfinite(r["gpu_median_ms"]) and r["gpu_median_ms"] > 0
        assert math.isfinite(r["max_abs_dV_mV"])

    batch_rows = {int(r["B"]): r for r in data["batched_gpu_throughput"]["rows"]}
    assert set(batch_rows) == {1, 16, 64}
    assert batch_rows[64]["amortized_ms_per_sim"] < batch_rows[1]["median_wall_ms"]
    for b in (1, 16, 64):
        assert batch_rows[b]["parity_seed0_vs_serial"]["spikes_exact_equal"] is True
        assert batch_rows[b]["v_m_shape"][0] == b

    rec_rows = {
        (bool(r["record_v"]), bool(r["record_sources"])): r
        for r in data["record_flags_tradeoff"]["rows"]
    }
    assert set(rec_rows) == {(True, True), (False, True), (True, False), (False, False)}
    full_bytes = rec_rows[(True, True)]["total_trace_nbytes"]
    full_spikes = rec_rows[(True, True)]["spike_count"]
    any_gpu_spike_diff = False
    for (rv, rs), row in rec_rows.items():
        assert row["v_m_is_none"] is (not rv)
        assert row["sources_is_none"] is (not rs)
        assert math.isfinite(row["median_wall_ms"]) and row["median_wall_ms"] > 0
        if not row["spikes_exact_equal_to_full"]:
            any_gpu_spike_diff = True
            assert abs(row["spike_count"] - full_spikes) <= max(5, int(0.005 * full_spikes))
    assert rec_rows[(False, False)]["total_trace_nbytes"] < full_bytes
    if any_gpu_spike_diff:
        note = data["record_flags_tradeoff"].get("gpu_parity_note", "")
        assert isinstance(note, str) and note.strip()

    tune_block = data["tune_batch_candidates"]
    tune_rows = {int(r["B"]): r for r in tune_block["rows"]}
    assert set(tune_rows) == {16, 64}
    any_tune_diff = False
    for b in (16, 64):
        row = tune_rows[b]
        assert row["serial_candidate_batch_mode"] == "serial"
        assert row["batched_candidate_batch_mode"] == "jax_vmap"
        assert math.isfinite(row["serial_steady_median_ms"]) and row["serial_steady_median_ms"] > 0
        assert math.isfinite(row["batched_steady_median_ms"]) and row["batched_steady_median_ms"] > 0
        assert math.isfinite(row["batched_simulate_only_steady_median_ms"])
        assert row["batched_steady_median_ms"] < row["serial_steady_median_ms"]
        parity = row["parity"]
        assert parity["n_candidates_compared"] == b
        assert parity["candidate_values_exact_equal"] is True
        assert parity["all_gates_pass_exact_equal"] is True
        assert parity["all_scores_finite"] is True
        assert parity["best_parameter_equal"] is True
        assert parity["best_score_abs_diff"] == 0.0
        assert math.isfinite(parity["max_abs_candidate_score_diff"])
        if not parity["candidate_scores_allclose_1e6"]:
            any_tune_diff = True
    if any_tune_diff:
        note = tune_block.get("gpu_parity_note", "")
        assert isinstance(note, str) and note.strip()
    bk = tune_block["bottleneck_breakdown_b64"]
    assert math.isfinite(bk["pure_vmap_kernel_ms"]) and bk["pure_vmap_kernel_ms"] > 0
    assert math.isfinite(bk["python_slice_wrap_ms"]) and bk["python_slice_wrap_ms"] >= 0
    assert math.isfinite(bk["simulate_scalar_candidate_batch_ms"])
