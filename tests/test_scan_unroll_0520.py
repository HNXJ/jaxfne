"""Parity and receipt-hygiene tests for scan_unroll in (1, 10, 20) (0.5.20)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxfne import RuntimeConfig, configuration, construct
from jaxfne.emitters import (
    simulate_edge_recurrent_izhikevich,
    simulate_eig_izhikevich,
)
from jaxfne.emitters_adex2comp import AdEx2CompParams, simulate_adex2comp

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "artifacts" / "runs" / "benchmark" / "scan_unroll_0520"
BENCH_SCRIPT = BENCH_DIR / "bench_scan_unroll_0520.py"
BENCH_JSON = BENCH_DIR / "scan_unroll_0520.json"

UNROLLS = (1, 10, 20)
N_STEPS = 40  # Divisible by 1, 10, and 20 for fast CPU tests.
DT_MS = 0.5

_LOCAL_PATH_RE = re.compile(r"/(?:home|mnt|Users)/[^\s'\",]+|[A-Za-z]:\\")
_JOB_LABEL_RE = re.compile(r"\blabel\s*=\s*['\"]?[^\s,;)]+", re.IGNORECASE)


def _reject_non_rfc8259_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def _assert_no_private_strings(text: str, label: str) -> None:
    m_path = _LOCAL_PATH_RE.search(text)
    assert m_path is None, f"Local filesystem path {m_path.group(0)!r} found in {label}"
    m_lbl = _JOB_LABEL_RE.search(text)
    assert m_lbl is None, f"Job label token {m_lbl.group(0)!r} found in {label}"


def _build_izh_model(n_neurons: int = 32):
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


def _build_adex2_fixture(n_neurons: int, dtype_name: str):
    np_dtype = np.float64 if dtype_name == "float64" else np.float32
    j_dtype = jnp.float64 if dtype_name == "float64" else jnp.float32
    rng = np.random.default_rng(700 + n_neurons)
    n_exc = int(round(0.75 * n_neurons))
    labels = tuple("E" if i < n_exc else "I" for i in range(n_neurons))
    params = AdEx2CompParams(
        Cs_pF=jnp.asarray(np.full(n_neurons, 120.0, dtype=np_dtype), dtype=j_dtype),
        Cd_pF=jnp.asarray(np.full(n_neurons, 100.0, dtype=np_dtype), dtype=j_dtype),
        gLs_nS=jnp.asarray(np.full(n_neurons, 6.0, dtype=np_dtype), dtype=j_dtype),
        gLd_nS=jnp.asarray(np.full(n_neurons, 5.0, dtype=np_dtype), dtype=j_dtype),
        ELs_mV=jnp.asarray(np.full(n_neurons, -70.0, dtype=np_dtype), dtype=j_dtype),
        ELd_mV=jnp.asarray(np.full(n_neurons, -70.0, dtype=np_dtype), dtype=j_dtype),
        gc_nS=jnp.asarray(np.full(n_neurons, 5.0, dtype=np_dtype), dtype=j_dtype),
        gL_exp_nS=jnp.asarray(np.full(n_neurons, 10.0, dtype=np_dtype), dtype=j_dtype),
        VT_mV=jnp.asarray(np.full(n_neurons, -50.0, dtype=np_dtype), dtype=j_dtype),
        Delta_mV=jnp.asarray(np.full(n_neurons, 2.0, dtype=np_dtype), dtype=j_dtype),
        Vreset_mV=jnp.asarray(np.full(n_neurons, -58.0, dtype=np_dtype), dtype=j_dtype),
        tauw_ms=jnp.asarray(np.full(n_neurons, 100.0, dtype=np_dtype), dtype=j_dtype),
        a_nS=jnp.asarray(np.full(n_neurons, 2.0, dtype=np_dtype), dtype=j_dtype),
        b_pA=jnp.asarray(np.full(n_neurons, 20.0, dtype=np_dtype), dtype=j_dtype),
        Tref_ms=jnp.asarray(np.full(n_neurons, 2.0, dtype=np_dtype), dtype=j_dtype),
        Vpeak_mV=jnp.asarray(np.full(n_neurons, 0.0, dtype=np_dtype), dtype=j_dtype),
        labels=labels,
    )
    pre = np.arange(n_neurons, dtype=np.int32)
    post = (pre + 1) % n_neurons
    rec = np.where(pre < n_exc, 0, 1).astype(np.int32)
    w = np.where(pre < n_exc, 2.0, 3.0).astype(np_dtype)
    delay = np.ones(n_neurons, dtype=np.int32)
    i_ext = jnp.asarray(rng.uniform(420.0, 580.0, size=(N_STEPS, n_neurons)).astype(np_dtype), dtype=j_dtype)
    return params, pre, post, rec, w, delay, i_ext


def test_default_scan_unroll_remains_one():
    assert RuntimeConfig().scan_unroll == 1


@pytest.mark.parametrize("unroll", [10, 20])
def test_scan_unroll_emitters_dense_and_edge_float32(unroll):
    model = _build_izh_model(32)
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    key = jax.random.PRNGKey(3)

    v_ref, s_ref, _ = simulate_eig_izhikevich(emitter, N_STEPS, DT_MS, key, dtype="float32", unroll=1)
    v_out, s_out, _ = simulate_eig_izhikevich(emitter, N_STEPS, DT_MS, key, dtype="float32", unroll=unroll)
    assert v_ref.dtype == jnp.float32 and v_out.dtype == jnp.float32
    assert int(np.sum(np.asarray(s_ref) > 0.5)) > 0
    np.testing.assert_allclose(np.asarray(v_out), np.asarray(v_ref), atol=1e-5, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(s_out), np.asarray(s_ref))

    ev_ref, es_ref, _, _ = simulate_edge_recurrent_izhikevich(
        emitter, edges, N_STEPS, DT_MS, key, dtype="float32", edge_delivery="all_edges", unroll=1
    )
    ev_out, es_out, _, _ = simulate_edge_recurrent_izhikevich(
        emitter, edges, N_STEPS, DT_MS, key, dtype="float32", edge_delivery="all_edges", unroll=unroll
    )
    assert ev_ref is not None and ev_out is not None
    assert ev_ref.dtype == jnp.float32 and ev_out.dtype == jnp.float32
    assert int(np.sum(np.asarray(es_ref) > 0.5)) > 0
    np.testing.assert_allclose(np.asarray(ev_out), np.asarray(ev_ref), atol=1e-5, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(es_out), np.asarray(es_ref))


@pytest.mark.x64
@pytest.mark.parametrize("unroll", [10, 20])
def test_scan_unroll_emitters_dense_and_edge_float64(unroll):
    model = _build_izh_model(32)
    emitter = model.params["emitter"]
    edges = model.params["edge_list"]
    key = jax.random.PRNGKey(3)

    v_ref, s_ref, _ = simulate_eig_izhikevich(emitter, N_STEPS, DT_MS, key, dtype="float64", unroll=1)
    v_out, s_out, _ = simulate_eig_izhikevich(emitter, N_STEPS, DT_MS, key, dtype="float64", unroll=unroll)
    assert v_ref.dtype == jnp.float64 and v_out.dtype == jnp.float64
    assert int(np.sum(np.asarray(s_ref) > 0.5)) > 0
    np.testing.assert_allclose(np.asarray(v_out), np.asarray(v_ref), atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(s_out), np.asarray(s_ref))

    ev_ref, es_ref, _, _ = simulate_edge_recurrent_izhikevich(
        emitter, edges, N_STEPS, DT_MS, key, dtype="float64", edge_delivery="all_edges", unroll=1
    )
    ev_out, es_out, _, _ = simulate_edge_recurrent_izhikevich(
        emitter, edges, N_STEPS, DT_MS, key, dtype="float64", edge_delivery="all_edges", unroll=unroll
    )
    assert ev_ref is not None and ev_out is not None
    assert ev_ref.dtype == jnp.float64 and ev_out.dtype == jnp.float64
    assert int(np.sum(np.asarray(es_ref) > 0.5)) > 0
    np.testing.assert_allclose(np.asarray(ev_out), np.asarray(ev_ref), atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(np.asarray(es_out), np.asarray(es_ref))


@pytest.mark.parametrize("edge_delivery", ["event", "all_edges"])
def test_scan_unroll_adex2comp_float32(edge_delivery):
    """Test unroll=10 (full unroll=20 receipts live in scan_unroll_0520.json; ~60 s/compile on CPU).

    Uses dt_ms=0.25 and a non-stiff spiking regime so exact spikes match while checking
    bounded IEEE-754 reassociation from unroll=10 (without hiding unreset Vd_cand blowup).
    """
    params, pre, post, rec, w, delay, i_ext = _build_adex2_fixture(16, "float32")
    kw = dict(
        n_steps=40,
        dt_ms=0.25,
        decay="exp",
        edge_pre=pre,
        edge_post=post,
        edge_weight_nS=w,
        edge_receptor=rec,
        edge_delay_steps=delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        receptor_comp=(0, 1),
        I_ext_s_pA=i_ext,
        record_v=True,
        edge_delivery=edge_delivery,
    )
    ref = simulate_adex2comp(params, unroll=1, **kw)
    out = simulate_adex2comp(params, unroll=10, **kw)
    assert ref["V_s_mV"].dtype == jnp.float32 and out["V_s_mV"].dtype == jnp.float32
    assert int(np.sum(np.asarray(ref["spikes"]) > 0.5)) > 0
    # Measured unroll=10 float32 upstroke reassociation: max |dV_s| = 4.98e-3 mV at step 35 (V_s ~ -6 mV),
    # identical for event and all_edges; spikes remain bit-exact.
    np.testing.assert_allclose(np.asarray(out["V_s_mV"]), np.asarray(ref["V_s_mV"]), atol=1e-2, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(out["V_d_mV"]), np.asarray(ref["V_d_mV"]), atol=1e-2, rtol=1e-3)
    np.testing.assert_array_equal(np.asarray(out["spikes"]), np.asarray(ref["spikes"]))


@pytest.mark.x64
@pytest.mark.parametrize("edge_delivery", ["event", "all_edges"])
def test_scan_unroll_adex2comp_float64(edge_delivery):
    """Test unroll=10 in float64 (full unroll=20 receipts live in scan_unroll_0520.json)."""
    params, pre, post, rec, w, delay, i_ext = _build_adex2_fixture(16, "float64")
    kw = dict(
        n_steps=40,
        dt_ms=0.25,
        decay="exp",
        edge_pre=pre,
        edge_post=post,
        edge_weight_nS=w,
        edge_receptor=rec,
        edge_delay_steps=delay,
        receptor_reversal_mV=(0.0, -80.0),
        receptor_tau_ms=(2.0, 10.0),
        receptor_comp=(0, 1),
        I_ext_s_pA=i_ext,
        record_v=True,
        edge_delivery=edge_delivery,
    )
    ref = simulate_adex2comp(params, unroll=1, **kw)
    out = simulate_adex2comp(params, unroll=10, **kw)
    assert ref["V_s_mV"].dtype == jnp.float64 and out["V_s_mV"].dtype == jnp.float64
    assert int(np.sum(np.asarray(ref["spikes"]) > 0.5)) > 0
    np.testing.assert_allclose(np.asarray(out["V_s_mV"]), np.asarray(ref["V_s_mV"]), atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(out["V_d_mV"]), np.asarray(ref["V_d_mV"]), atol=1e-8, rtol=1e-10)
    np.testing.assert_array_equal(np.asarray(out["spikes"]), np.asarray(ref["spikes"]))


def _check_section_rows(
    section: dict,
    expected_ns: list[int],
    expected_dtype: str,
    *,
    require_exact_spikes: bool,
    voltage_tol: float | None = None,
) -> bool:
    """Validate receipt rows and return True if any row diverged from unroll=1."""
    rows = section["rows"]
    expected_pairs = {(n, u) for n in expected_ns for u in UNROLLS}
    seen_pairs = {(int(r["N"]), int(r["unroll"])) for r in rows}
    assert seen_pairs == expected_pairs
    any_divergence = False
    for r in rows:
        assert r["dtype"] == expected_dtype
        assert r["all_finite"] is True
        assert math.isfinite(r["cold_compile_and_first_call_ms"]) and r["cold_compile_and_first_call_ms"] > 0.0
        assert math.isfinite(r["warmed_median_ms"]) and r["warmed_median_ms"] > 0.0
        assert len(r["warmed_samples_ms"]) == 3
        assert math.isfinite(r["max_abs_dV_mV"])
        assert r["spike_count"] > 0
        if int(r["unroll"]) == 1:
            assert r["spikes_exact_equal"] is True
            assert r["max_abs_dV_mV"] == 0.0
            assert r["spike_count"] == r["spike_count_ref"]
        elif require_exact_spikes:
            assert r["spikes_exact_equal"] is True
            assert r["spike_count"] == r["spike_count_ref"]
            if voltage_tol is not None:
                assert r["max_abs_dV_mV"] <= voltage_tol
            elif r["max_abs_dV_mV"] > 1e-5:
                any_divergence = True
        else:
            if not r["spikes_exact_equal"] or r["max_abs_dV_mV"] > 0.0:
                any_divergence = True
    return any_divergence


def test_scan_unroll_benchmark_receipt_and_script_hygiene():
    assert BENCH_SCRIPT.is_file(), f"Missing benchmark script: {BENCH_SCRIPT}"
    _assert_no_private_strings(BENCH_SCRIPT.read_text(encoding="utf-8"), BENCH_SCRIPT.name)

    assert BENCH_JSON.is_file(), f"Missing benchmark receipt: {BENCH_JSON}"
    raw = BENCH_JSON.read_text(encoding="utf-8")
    _assert_no_private_strings(raw, BENCH_JSON.name)

    data = json.loads(raw, parse_constant=_reject_non_rfc8259_constant)
    assert data["schema"] == "jaxfne_scan_unroll_0520_v1"
    assert data["jaxfne_version"] == "0.5.20"
    assert data["default_scan_unroll"] == 1
    assert data["defaults_changed"] is False
    assert data["duration_ms"] == 200.0
    assert data["dt_ms"] == 0.5
    assert data["n_steps"] == 400
    assert data["unrolls"] == [1, 10, 20]
    assert data["timed_repeats"] == 3

    note = data["host_load_note"]
    assert isinstance(note, str) and note.strip()
    assert re.search(r"\b(?:shared|uncontended)\b", note, re.IGNORECASE)
    assert re.search(r"\b(?:vram|gib|ram|cpu|jobs?)\b", note, re.IGNORECASE)

    any_adex_div = False
    for key, expected_backend, expected_dtype in (
        ("cpu_float32", "cpu", "float32"),
        ("cpu_float64", "cpu", "float64"),
    ):
        suite = data[key]
        assert suite["backend"] == expected_backend
        assert suite["dtype"] == expected_dtype
        tol = 1e-12 if expected_dtype == "float64" else 1e-5
        _check_section_rows(
            suite["emitters_dense"], [128, 500, 1000], expected_dtype, require_exact_spikes=True, voltage_tol=tol
        )
        _check_section_rows(
            suite["emitters_edge"], [128, 500, 1000], expected_dtype, require_exact_spikes=True, voltage_tol=tol
        )
        if _check_section_rows(
            suite["emitters_adex2comp"], [64, 256], expected_dtype, require_exact_spikes=False
        ):
            any_adex_div = True

    any_gpu_div = False
    assert data["gpu_status"] in ("measured", "deferred")
    if data["gpu_status"] == "measured":
        gpu_suite = data["gpu_float32"]
        assert gpu_suite is not None
        assert gpu_suite["backend"] == "gpu"
        assert gpu_suite["dtype"] == "float32"
        if _check_section_rows(
            gpu_suite["emitters_dense"], [128, 500, 1000], "float32", require_exact_spikes=True, voltage_tol=None
        ):
            any_gpu_div = True
        if _check_section_rows(
            gpu_suite["emitters_edge"], [128, 500, 1000], "float32", require_exact_spikes=False
        ):
            any_gpu_div = True
        if _check_section_rows(
            gpu_suite["emitters_adex2comp"], [64, 256], "float32", require_exact_spikes=False
        ):
            any_adex_div = True
        if any_gpu_div:
            gpu_note = data.get("gpu_parity_note", "")
            assert isinstance(gpu_note, str) and gpu_note.strip(), (
                "gpu_parity_note must document observed cuda:0 float32 divergence"
            )
    else:
        assert data["gpu_float32"] is None
        reason = data["gpu_deferred_reason"]
        assert isinstance(reason, str) and reason.strip()
        _assert_no_private_strings(reason, "gpu_deferred_reason")

    if any_adex_div:
        adex_note = data.get("adex2comp_parity_note", "")
        assert isinstance(adex_note, str) and adex_note.strip(), (
            "adex2comp_parity_note must document observed adex2comp unroll divergence"
        )
