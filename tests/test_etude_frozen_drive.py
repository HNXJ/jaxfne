"""The multiscale and heterogeneous etudes run at the emitter default drive (T-1).

Their frozen figures were made while the declared E/PV drive of 8.0 was inert
(Configuration.cell_type_drives, P-014); a baseline drive in the config would
change the realized model and the figures.
"""

from __future__ import annotations

import scripts.run_heterogeneous_emitters_etude as hetero
import scripts.run_multiscale_observation_etude as multiscale
import sys
import numpy as np
import jaxfne  # noqa: F401
import artifacts.etudes.papers.pcl.pcl_column as C  # noqa: E402
import artifacts.etudes.papers.pcl.pcl_orient_control as O  # noqa: E402
import jax
import artifacts.etudes.bundles.hdp_balance.balance as B
import pytest
from jaxfne.protocol_d_biological_rbs.d1_execution import _drive_schedule
from jaxfne.protocol_d_biological_rbs.d1_protocol import load_d1_spec
from jaxfne.protocol_d_biological_rbs.d2b_execution import _drive_off_index
import importlib.util
import json
import pathlib
from jaxfne.protocol_c import PROTOCOL_ID, PROTOCOL_SPEC_PATH, load_protocol_spec
import argparse
import io
from contextlib import redirect_stdout
from artifacts.etudes.papers.destexhe2009 import run_destexhe as R
from jaxfne import billeh2020 as b
from pathlib import Path
import subprocess
from scripts.gdss_telemetry import summarize_samples, update_sha256sums, validate_receipt
import jax.numpy as jnp
from jaxfne.experiment_a.canonical import freeze_canonical_dataset
from jaxfne.experiment_a.observe import (
    apply_independent_probe,
    materialize_field,
    verify_b2_invariants,
    write_b2_receipt,
)
from jaxfne.fields import lfp_proxy_probe, sample_phi_at_probe_depths

def _baseline_drive(cfg):
    drive = cfg.metadata.get("drive", {})
    return drive.get("baseline_drive_by_cell_type") if isinstance(drive, dict) else None


def test_multiscale_config_declares_no_baseline_drive():
    cfg = multiscale.build_config()
    assert set(cfg.metadata), "fixture: the config carries metadata"
    assert _baseline_drive(cfg) is None


def test_heterogeneous_izh_config_declares_no_baseline_drive():
    cfg = hetero.izh_config()
    assert set(cfg.metadata), "fixture: the config carries metadata"
    assert _baseline_drive(cfg) is None


# --- Consolidated from tests/test_pcl_orient_control.py ---




assert "site-packages" not in sys.modules["jaxfne"].__file__, (
    "P-025: expected the repo jaxfne on sys.path, not site-packages"
)



def test_oriented_kernels_lobes_and_normalization():
    k = O.oriented_kernels().reshape(C.FS, C.RF, C.RF, 2)
    # orientation 0: horizontal bar, normal along +y; q = 0 puts ON one row below centre, OFF one row above
    on, off = k[0, ..., 0], k[0, ..., 1]
    assert np.argmax(on.sum(1)) == 4 and np.argmax(off.sum(1)) == 2
    assert np.allclose(on.std(1), 0) and np.allclose(off.std(1), 0)  # flat along the bar
    assert np.allclose(k[1, ..., 0], off) and np.allclose(k[1, ..., 1], on)  # q = 1 swaps the lobes
    # orientation 4: vertical bar, lobes in columns
    assert np.argmax(k[8, ..., 0].sum(0)) in (2, 4) and np.allclose(k[8, ..., 0].std(0), 0)
    W = np.asarray(C.normalize(O.oriented_kernels(), C.MASKS["s_exc"], "s_exc"))
    assert np.allclose(W.sum(1), C.CONN["s_exc"][3] * C.RF * C.RF * 2, rtol=1e-5)


# --- Consolidated from tests/test_balance_etude.py ---




def _run(conds, eta):
    W, plastic, S0, etas, perm = B.build_batch([3] * len(conds), conds, eta)
    carry = B.init_carry(W, jax.random.PRNGKey(0))
    carry, _ = B.run_phase(carry, etas, perm, plastic, S0, n_bins=1, bin_steps=300)
    return np.asarray(W), np.asarray(carry[7]), np.asarray(plastic)


def test_frozen_unchanged_learning_changes_and_budget_held():
    W0, W1, plastic = _run(["frozen", "full", "shuffled", "shuffled"], 1.0)
    assert np.array_equal(W0[0], W1[0])
    for k in (1, 2):
        assert not np.array_equal(W0[k], W1[k])
        np.testing.assert_allclose((W1[k] * plastic[k]).sum(-1), (W0[k] * plastic[k]).sum(-1), rtol=1e-4)
        assert np.array_equal(W1[k][~plastic[k]], W0[k][~plastic[k]])


def test_shuffled_modulator_differs_from_own():
    _, Wf, _ = _run(["full", "full"], 1.0)
    _, Ws, _ = _run(["shuffled", "shuffled"], 1.0)
    assert not np.array_equal(Wf[0], Ws[0])


def test_sensory_motor_scope_restricts_plasticity(monkeypatch):
    monkeypatch.setattr(B, "PLASTIC_SCOPE", "sensory_motor")
    _, plastic = B.init_network(0)
    rows, cols = np.nonzero(plastic)
    assert rows.size and np.isin(rows, np.r_[B.MP, B.MM]).all() and np.isin(cols, B.S).all()


def test_wired_control_is_correct_sign():
    W, _ = B.init_network(0, wired=True)
    assert B.motor_map_index(W) > 0


# --- Consolidated from tests/test_protocol_d_drive_window.py ---




def _with_drive(**drive):
    spec = load_d1_spec()
    sim = dict(spec["simulation_policy"])
    sim["drive"] = {**sim["drive"], **drive}
    return {**spec, "simulation_policy": sim}


def test_frozen_drive_window_is_unchanged():
    spec = load_d1_spec()
    sim = spec["simulation_policy"]
    sched = _drive_schedule(spec)
    on = sched[:, 0] != 0.0
    assert on.any(), "fixture must drive cell 0"
    first = int(on.argmax())
    assert first == int(round(float(sim["drive"]["onset_ms"]) / float(sim["dt_ms"])))
    assert _drive_off_index(spec, sim) == first + int(on.sum())


@pytest.mark.parametrize("drive", [{"onset_ms": -5.0}, {"duration_ms": 0.0}, {"duration_ms": -1.0},
                                   {"onset_ms": float("nan")}])
def test_drive_window_refuses_bad_values(drive):
    spec = _with_drive(**drive)
    with pytest.raises(ValueError, match="drive"):
        _drive_schedule(spec)
    with pytest.raises(ValueError, match="drive"):
        _drive_off_index(spec, spec["simulation_policy"])


# --- Consolidated from tests/test_ed10_release_archive.py ---



def _load():
    p = pathlib.Path(__file__).parent.parent / "scripts" / "ed10_release_archive_receipt.py"
    spec = importlib.util.spec_from_file_location("ed10", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ed10_release_archive_structure_and_gates(tmp_path):
    ed10 = _load()
    archive, digest, out = ed10.run(out_dir=str(tmp_path / "ed10"))

    # release identity bound in
    assert archive["package_version"]  # non-empty
    prov = archive["provenance"]
    assert "sha" in prov and "branch" in prov and "dirty" in prov

    # evidence chain: hashes only existing artifacts, never fabricates
    chain = archive["evidence_chain"]
    for name, h in chain["artifact_sha256"].items():
        assert len(h) == 64
        assert name in chain["archived_artifacts"]
    # an archived artifact must actually exist on disk
    for rel in chain["archived_artifacts"].values():
        assert (pathlib.Path(__file__).parent.parent / rel).is_file()
    assert chain["complete"] is (len(chain["missing_artifacts"]) == 0)

    # conservative truth gates carried, never escalated
    g = archive["truth_gates"]
    assert g["claim_level"] == "computational_scaffold"
    assert g["field_solver_status"] == "linear_solver"
    assert g["physical_amplitude_calibrated"] is False
    assert g["biological_learning_claim"] is False
    assert g["mechanism_claim_status"] == "not_claimed"

    # self-hashed receipt written
    assert len(digest) == 64
    assert (pathlib.Path(out) / "ed10_release_archive.json").exists()
    receipt_path = pathlib.Path(out) / "ed10_receipt.json"
    assert receipt_path.exists()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["sha256"] == digest
    assert receipt["truth_status"].startswith("provenance")


# --- Consolidated from tests/test_ed10_pairwise_ei_evidence.py ---



def _ed10_pairwise_ei_evidence__load():
    p = pathlib.Path(__file__).parent.parent / "scripts" / "ed10_hdp_pairwise_ei_selective_rescue.py"
    spec = importlib.util.spec_from_file_location("ed10_pairwise_ei", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ed10_bundle_structure_and_selective_mechanism(tmp_path):
    ed10 = _ed10_pairwise_ei_evidence__load()
    bundle, digest, out = ed10.run(
        n=8, seeds=3, duration_ms=1000.0, dt_ms=0.5,
        out_dir=str(tmp_path / "ed10_pairwise_ei"))

    assert set(bundle["conditions"]) == {
        "healthy_reference", "damaged_no_rescue", "damaged_uniform_rescue", "damaged_selective_rescue",
    }
    s = bundle["summary"]

    # The "damaged" condition (weak inhibitory drive) really does suppress E activity
    # relative to the healthy reference.
    assert s["damaged_e_activity"] < s["healthy_e_activity"]

    # Both uniform and selective rescue substantially recover E activity toward healthy.
    assert s["uniform_rescue_fraction"] is not None and s["uniform_rescue_fraction"] > 0.5
    assert s["selective_rescue_fraction"] is not None and s["selective_rescue_fraction"] > 0.5

    # The mechanistic claim this evidence bundle actually supports: selective (k_ie-boosted,
    # others-damped) gains redirect adaptation onto the boosted I->E pathway and away from
    # E-E, relative to uniform gains -- NOT that selective rescue is "better."
    assert s["selective_perturbs_g_ee_less_than_uniform"] is True
    uniform_gie = bundle["conditions"]["damaged_uniform_rescue"]["g_ie_mean_abs_change"]["mean"]
    selective_gie = bundle["conditions"]["damaged_selective_rescue"]["g_ie_mean_abs_change"]["mean"]
    assert selective_gie > uniform_gie

    # Truth gates: method evidence only, no biological/mechanism/disorder claim.
    assert bundle["claim_status"] == "computational_control_proxy_not_biological_mechanism"
    assert bundle["biological_learning_claim"] is False
    assert bundle["mechanism_claim_status"] == "not_claimed"
    assert bundle["disorder_relevance_claim"] is False

    assert len(digest) == 64
    assert (pathlib.Path(out) / "ed10_evidence.json").exists()
    assert (pathlib.Path(out) / "ed10_receipt.json").exists()


# --- Consolidated from tests/test_protocol_c_c0_wave_spec.py ---




def test_c0_protocol_frozen_and_id():
    spec = load_protocol_spec()
    assert spec["status"] == "FROZEN"
    assert spec["protocol_id"] == PROTOCOL_ID
    assert spec["write_once"] is True


def test_c0_separates_delay_wave_and_feedback():
    sep = load_protocol_spec()["scope_separation"]
    assert sep["C_D"]["status"] == "OUT_OF_SCOPE_FOR_C_IMPLEMENTATION"
    assert sep["C_W"]["status"] == "IN_SCOPE"
    assert sep["C_F"]["status"] == "CLOSED"


def test_c0_estimator_cannot_feed_upstream():
    spec = load_protocol_spec()
    assert spec["causal_hierarchy"]["upstream_feed_prohibited"] is True
    assert spec["causal_hierarchy"]["estimator_symbol"] == "W_hat"


def test_c0_three_way_classification():
    labels = load_protocol_spec()["classification_labels"]
    assert set(labels.keys()) >= {"TRAVELING_WAVE", "NO_WAVE", "UNRESOLVED"}
    assert "UNRESOLVED -> NO_WAVE" in labels["forbidden_collapse"]


def test_c0_synthetic_controls_preregistered():
    spec = load_protocol_spec()
    pos = spec["synthetic_controls"]["positive_planar_wave"]
    assert "v_phase = omega/|k|" in pos["known_quantities"][2] or "v_phase" in str(pos["known_quantities"])
    negs = {c["id"] for c in spec["synthetic_controls"]["negative_controls"]}
    assert "sync_k_zero" in negs
    assert "noise_only" in negs


def test_c0_no_implementation_at_c0():
    receipt = json.loads(
        (PROTOCOL_SPEC_PATH.parent / "c0_wave_protocol_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["checkpoint"] == "C0"
    assert receipt["implementation_authorized"] is False


def test_c0_excludes_field_feedback_and_figures():
    excluded = set(load_protocol_spec()["excluded_from_0417_C"])
    assert "field_ephaptic_feedback_C_F" in excluded
    assert "manuscript_figure_generation" in excluded


def test_c0_experiment_a_must_not_force_wave():
    assert load_protocol_spec()["experiment_a_integration"]["must_not_force_wave_on_experiment_a"]


def test_c0_operational_wave_requires_more_than_phase_diff():
    op = load_protocol_spec()["operational_wave_definition"]
    assert op["requires_more_than_phase_difference"] is True


# --- Consolidated from tests/test_t23_regime_destexhe.py ---




_T23_REGIME_DESTEXHE__REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _score_raster(tmp_path, spikes, dt_ms=0.1):
    """Score a synthetic raster through the CLI scorer; return its report."""
    with open(tmp_path / "spikes_seed1_t.npz", "wb") as f:
        np.savez(f, spikes=np.asarray(spikes, dtype=bool), dt_ms=np.float64(dt_ms))
    args = argparse.Namespace(seed=1, tag="t", out=str(tmp_path), report=None)
    buf = io.StringIO()
    with redirect_stdout(buf):
        R.cmd_score(args)
    return json.loads(buf.getvalue())


def _spiking_raster():
    """4 cells, 2 s at dt 0.1 ms: every cell fires regularly; must not be silent."""
    steps, n = 20000, 4
    spikes = np.zeros((steps, n), dtype=bool)
    for j in range(n):
        spikes[np.arange(100 + j, steps, 500), j] = True
    assert int(spikes.sum()) > 100, "fixture must spike"
    return spikes


def test_score_reports_whole_network_regime(tmp_path):
    rep = _score_raster(tmp_path, _spiking_raster())
    regime = rep["activity_regime"]
    assert set(regime["populations"]) == {"all"}
    assert regime["labels"] == {"all": regime["populations"]["all"]["label"]}
    assert regime["labels"]["all"] != "silent", "spiking raster must not label silent"
    assert regime["window_steps"] == [0, 20000]
    assert regime["bin_ms"] == 5.0 and regime["dt_ms"] == 0.1
    assert rep["n"] == 4 and rep["steps"] == 20000  # scored fields intact


def test_score_silent_raster_labels_silent(tmp_path):
    rep = _score_raster(tmp_path, np.zeros((20000, 4), dtype=bool))
    regime = rep["activity_regime"]
    assert regime["labels"] == {"all": "silent"}
    assert regime["populations"]["all"]["active_fraction"] == 0.0
    assert rep["alive_last_s"] is False  # scored field intact


# --- Consolidated from tests/test_billeh2020.py ---




def test_table_is_complete_and_spot_values_match_the_release():
    assert len(b.POPULATIONS) == 17
    for table in (b.A_LITERATURE, b.SIGMA_UM, b.B_RATIO, b.NSYN_RANGE):
        assert set(table) == {(p, q) for p in b.POPULATIONS for q in b.POPULATIONS}
    # cells read independently from v1_conn_props.json
    assert b.R0_UM == 75.0
    assert b.A_LITERATURE[("e2", "i2P")] == 0.395
    assert b.A_LITERATURE[("i2S", "i2P")] == 0.857
    assert b.A_LITERATURE[("i5S", "e5")] == 0.317
    assert b.A_LITERATURE[("e6", "e2")] == 0.0
    assert b.SIGMA_UM[("e2", "e2")] == 114.0 and b.SIGMA_UM[("i5S", "e5")] == 85.0
    assert b.B_RATIO[("e2", "e5")] == 0.8 and b.B_RATIO[("e2", "i2P")] is None
    assert b.NSYN_RANGE[("e2", "i2P")] == (3, 8)


@pytest.mark.parametrize("pair", [("e2", "e2"), ("e4", "i4P"), ("i5S", "e5"), ("i1H", "i2H")])
def test_disk_mean_of_p_equals_a_literature(pair):
    assert b.peak_probability(*pair) < 1.0, "fixture must stay below the cap"
    r = (np.arange(200000) + 0.5) * b.R0_UM / 200000
    mean = np.sum(b.connection_probability(*pair, r) * 2 * r) * (b.R0_UM / 200000) / b.R0_UM ** 2
    np.testing.assert_allclose(mean, b.A_LITERATURE[pair], rtol=1e-8)


def test_probability_is_capped_and_decays():
    pair = ("i2S", "i2P")
    assert b.peak_probability(*pair) > 1.0, "fixture must exceed the cap"
    p = b.connection_probability(*pair, np.array([0.0, 50.0, 400.0]))
    assert p[0] == 1.0 and p[2] < p[1] <= 1.0
    np.testing.assert_allclose(b.connection_probability("e2", "e2", 114.0),
                               b.peak_probability("e2", "e2") * np.exp(-1.0), rtol=1e-12)


def test_unknown_pair_and_bad_distance_are_refused():
    with pytest.raises(ValueError):
        b.connection_probability("e3", "e2", 0.0)
    with pytest.raises(ValueError):
        b.connection_probability("e2", "e2", -1.0)
    with pytest.raises(ValueError):
        b.connection_probability("e2", "e2", np.nan)


def test_billeh_pair_requires_str_keys():
    class _FakeStr:
        def __str__(self):
            return "e2"

    for bad in (_FakeStr(), b"e2", bytearray(b"e2"), 123, None, True):
        with pytest.raises(ValueError, match="str"):
            b.peak_probability(bad, "e2")
        with pytest.raises(ValueError, match="str"):
            b.connection_probability("e2", bad, 0.0)


def test_billeh_distance_rejects_non_numeric_and_handles_huge_finite_without_warning():
    import warnings
    import jax.numpy as jnp

    bad_r = [
        True,
        False,
        np.bool_(True),
        jnp.bool_(True),
        np.array(True),
        10**400,
        1 + 2j,
        "12.0",
        b"12",
        bytearray(b"12"),
        np.array("12.0"),
        np.array(b"12"),
        np.array(12.0, dtype=object),
    ]
    for r in bad_r:
        with pytest.raises(ValueError, match="r_um"):
            b.connection_probability("e2", "e2", r)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        out = b.connection_probability("e2", "e2", np.array([1e200, 1e308]))
    assert not caught, f"unexpected RuntimeWarning: {[str(w.message) for w in caught]}"
    np.testing.assert_array_equal(out, np.array([0.0, 0.0]))


def test_billeh_distance_refuses_mixed_bool_leaves_in_sequences():
    import jax.numpy as jnp

    for bad in (
        [1.0, True],
        (1.0, np.bool_(False)),
        [1.0, jnp.bool_(True)],
        [[1.0, True], [2.0, 3.0]],
    ):
        with pytest.raises(ValueError, match="r_um"):
            b.connection_probability("e2", "e2", bad)


# --- Consolidated from tests/test_w7_dense_nxn_inventory.py ---


_W7_DENSE_NXN_INVENTORY__ROOT = Path(__file__).resolve().parents[1]
INVENTORY = _W7_DENSE_NXN_INVENTORY__ROOT / "artifacts" / "audit" / "baselines" / "w7_dense_nxn_inventory.json"


def test_w7_inventory_exists_and_closed():
    assert INVENTORY.is_file(), "run scripts/audit_w7_dense_nxn_sites.py to generate inventory"
    data = json.loads(INVENTORY.read_text(encoding="utf-8"))
    assert data["w7_verdict"] == "CLOSED"
    assert data["unexplained_count"] == 0
    assert data["static_site_count"] >= 16
    assert len(data["measurements"]) >= 4


def test_w7_bounded_degree_dual_storage_W_documented():
    """W10/W11: edge_list backend can still retain a dense emitter.W (COMPATIBILITY_ONLY)."""
    data = json.loads(INVENTORY.read_text(encoding="utf-8"))
    cell = next(c for c in data["measurements"] if c["cell"] == "bounded_degree_N1000_K100")
    assert cell["realized"]["recurrent_backend"] == "edge_list"
    assert cell["realized"]["k_max_in_realized"] == 100
    w = next(a for a in cell["nxn_arrays_materialized"] if ".W" in a["ARRAY"])
    assert tuple(w["SHAPE"]) == (1000, 1000)
    assert w["R_k"] > 1000  # class-shared / unused dense W (see W10 U_k=0)


def test_w7_sparse_direct_has_no_nxn_persistent_arrays():
    data = json.loads(INVENTORY.read_text(encoding="utf-8"))
    cell = next(c for c in data["measurements"] if c["cell"] == "sparse_direct_N6000_p01")
    assert cell["realized"]["recurrent_backend"] == "edge_list"
    assert cell["nxn_count"] == 0
    assert cell["nxn_bytes_total"] == 0


# --- Consolidated from tests/test_gdss_telemetry.py ---




def _valid_receipt() -> dict:
    return {
        "item_id": "C03",
        "baseline_sha": "bdfa1faf6efe70a3b32115bf8adf21bd34c054be",
        "result_sha": "1234567890abcdef1234567890abcdef12345678",
        "environment": {
            "host": "vlix",
            "cpu": "x86_64",
            "gpu": "none",
            "python": "3.14.4",
            "jax": "0.10.2",
            "backend": "cpu",
            "dtype": "float32",
        },
        "workload": "test_workload",
        "repetitions": 5,
        "metric": "output_bytes",
        "before_val": 6000000.0,
        "after_val": 2000000.0,
        "delta_pct": -66.6667,
        "uncertainty": {"std": 0.0, "ci95": 0.0},
        "command": "python scripts/gdss_telemetry.py",
        "guard_passed": True,
        "reviewer_verdict": "ACCEPT",
    }


def test_g04_valid_receipt_and_planted_missing_field_rejections(tmp_path: Path):
    doc = _valid_receipt()
    assert validate_receipt(doc) == []

    for bad_key in ("baseline_sha", "uncertainty"):
        bad = dict(doc)
        bad.pop(bad_key)
        assert validate_receipt(bad), f"expected rejection when {bad_key} missing"

    bad_rep = dict(doc, repetitions=0)
    assert validate_receipt(bad_rep)

    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    sums = update_sha256sums(tmp_path)
    assert "r.json" in sums.read_text(encoding="utf-8")
    res = subprocess.run([sys.executable, "scripts/gdss_telemetry.py", "--check", str(p)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0


def test_g04_summarize_samples_delta():
    stats = summarize_samples([10.0, 10.0, 10.0], [4.0, 4.0, 4.0])
    assert stats["delta_pct"] == -60.0
    assert stats["uncertainty"]["std"] == 0.0


def test_g04_strict_validation_and_empty_and_symlink(tmp_path: Path):
    doc = _valid_receipt()

    for bad_num in (True, False, float("nan"), float("inf"), float("-inf"), "1.0", None):
        for key in ("before_val", "after_val", "delta_pct"):
            assert validate_receipt(dict(doc, **{key: bad_num})), f"{key}={bad_num!r} should fail"

    for bad_std in (-0.1, float("nan"), float("inf"), True, "0"):
        assert validate_receipt(dict(doc, uncertainty={"std": bad_std, "ci95": 0.0}))

    for bad_ci in (-0.1, float("nan"), True, [2.0, 1.0], [float("nan"), 1.0], [True, 1.0], [1.0], "0"):
        assert validate_receipt(dict(doc, uncertainty={"std": 0.0, "ci95": bad_ci}))

    assert validate_receipt(dict(doc, uncertainty={"std": 0.0, "ci95": [0.1, 0.5]})) == []

    for bad_env in (None, False, "", "   ", 123):
        env = dict(doc["environment"], host=bad_env)
        assert validate_receipt(dict(doc, environment=env)), f"env host={bad_env!r} should fail"

    for raw in (
        '{"item_id": NaN}',
        '{"item_id": Infinity}',
        '{"item_id": "C03", "item_id": "C03"}',
        '[]',
    ):
        p = tmp_path / "bad.json"
        p.write_text(raw, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, "scripts/gdss_telemetry.py", "--check", str(p)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert res.returncode != 0, f"CLI accepted bad JSON: {raw}"

    with pytest.raises(ValueError):
        summarize_samples([], [])

    d = tmp_path / "sums"
    d.mkdir()
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    (d / "link.json").symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        update_sha256sums(d)


# --- Consolidated from tests/test_experiment_a_b2_probes.py ---





def test_lfp_proxy_probe_pass_through_without_contact_depths():
    phi = jnp.ones((10, 4), dtype=jnp.float32)
    out = lfp_proxy_probe(phi)
    np.testing.assert_array_equal(np.asarray(out.data), np.asarray(phi))


def test_lfp_proxy_probe_resamples_at_contact_depths():
    t, c = 20, 8
    field_z = jnp.linspace(0.0, 1.0, c, dtype=jnp.float32)
    # phi increases with depth at each time row
    phi = (field_z[None, :] + 0.1) * jnp.arange(1, t + 1, dtype=jnp.float32)[:, None]
    shallow = lfp_proxy_probe(phi, contact_depths=jnp.asarray([0.1]), field_contact_depths=field_z)
    deep = lfp_proxy_probe(phi, contact_depths=jnp.asarray([0.9]), field_contact_depths=field_z)
    assert shallow.data.shape == (t, 1)
    assert float(shallow.data[5, 0]) < float(deep.data[5, 0])


def test_sample_phi_at_probe_depths_superposition_not_required():
    phi = jnp.array([[0.0, 1.0, 2.0]], dtype=jnp.float32)
    field_z = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
    y = sample_phi_at_probe_depths(phi, field_z, jnp.asarray([0.5]))
    np.testing.assert_allclose(np.asarray(y), [[1.0]], rtol=1e-5)


def test_b2_q_invariant_probe_distinct_on_canonical():
    ds = freeze_canonical_dataset(duration_ms=80.0, package_head="test_b2")
    results = verify_b2_invariants(ds)
    assert results["q_hash_invariant"]
    assert results["probe_distinct"]
    assert results["Q_zero_implies_Y_zero"]


def test_b2_factorized_path_does_not_touch_Q():
    ds = freeze_canonical_dataset(duration_ms=40.0, package_head="test_b2")
    q0 = ds.Q.copy()
    field = materialize_field(ds)
    apply_independent_probe(ds, field, "lfp_contact_shallow")
    apply_independent_probe(ds, field, "lfp_contact_deep")
    np.testing.assert_array_equal(ds.Q, q0)


def test_b2_receipt_writes(tmp_path):
    ds = freeze_canonical_dataset(duration_ms=40.0, package_head="test")
    receipt = write_b2_receipt(verify_b2_invariants(ds), tmp_path / "b2.json")
    assert receipt["checkpoint"] == "B2"
    loaded = json.loads((tmp_path / "b2.json").read_text(encoding="utf-8"))
    assert loaded["invariants"]["probe_distinct"]


# --- Consolidated from tests/test_scaling_benchmark.py ---



_SCALING_BENCHMARK__REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = _SCALING_BENCHMARK__REPO_ROOT / "scripts" / "benchmarks" / "scaling_benchmark.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("scaling_benchmark", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_exists_and_imports():
    assert SCRIPT_PATH.exists()
    module = _load_module()
    assert hasattr(module, "run_case_isolated")
    assert hasattr(module, "main")


def test_run_case_isolated_tiny_n():
    """A tiny-N case runs end to end in an isolated subprocess and returns real timings."""
    module = _load_module()
    result = module.run_case_isolated("n_tiny", n_neurons=8, duration_ms=5.0, dt_ms=0.5)

    assert result["case_name"] == "n_tiny"
    assert result["n_neurons"] == 8
    for phase in ("configuration_setup_ms", "construct_ms", "simulate_ms", "probe_ms"):
        assert phase in result["timings"]
        assert result["timings"][phase] >= 0.0
    assert result["total_ms"] >= 0.0
    assert result["peak_rss_mb"] > 0.0


def test_report_is_json_safe(tmp_path, monkeypatch):
    """The report dict written by main()'s logic round-trips through strict JSON."""
    module = _load_module()
    r1 = module.run_case_isolated("a", n_neurons=8, duration_ms=5.0, dt_ms=0.5)
    r2 = module.run_case_isolated("b", n_neurons=16, duration_ms=5.0, dt_ms=0.5)

    growth = [{
        "from": r1["case_name"],
        "to": r2["case_name"],
        "n_ratio": r2["n_neurons"] / r1["n_neurons"],
        "construct_ratio": r2["timings"]["construct_ms"] / max(r1["timings"]["construct_ms"], 1e-6),
        "simulate_ratio": r2["timings"]["simulate_ms"] / max(r1["timings"]["simulate_ms"], 1e-6),
        "rss_ratio": r2["peak_rss_mb"] / max(r1["peak_rss_mb"], 1e-6),
    }]

    report = {
        "benchmark_series": "test_series",
        "claim_level": "local_environment_receipt_only",
        "results": [r1, r2],
        "growth_ratios": growth,
    }
    json_str = json.dumps(report, allow_nan=False)
    assert json.loads(json_str) == report
