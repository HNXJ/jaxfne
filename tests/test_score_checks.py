"""Tests of score checks, merged from 4 files; each part starts with its old file name."""

from pathlib import Path

import pytest
from _shared_fixtures import load_score

# --- score_emitter_checks ---
# The emitter scorer writes one {error, tolerance, pass, reference} row per closed-form check.
REPO = Path(__file__).resolve().parents[1]
SCORER = REPO / "scripts" / "score_emitter_checks.py"
SCORE = REPO / "artifacts" / "etudes" / "core_checks" / "emitters" / "score.json"
README = SCORE.parent / "README.md"
CHECK_IDS = (
    "lif_membrane_decay",
    "lif_refractory_subtraction",
    "adex_lif_limit",
    "hh_gate_exponential_euler",
    "graded_synapse_steady_state",
    "rate_ou_stationary_variance",
    "rate_transfer_functions",
)


def test_scorer_script_exists_with_repo_root_guard():
    text = SCORER.read_text(encoding="utf-8")
    assert "sys.path.insert" in text and "site-packages" in text, (
        "the scorer must carry the P-025 repo-root guard like scripts/benchmark_jaxfne.py"
    )


def test_score_file_holds_seven_checks_in_score_form():
    doc = load_score(SCORE)
    assert set(doc["checks"]) == set(CHECK_IDS), f"checks are {sorted(doc['checks'])}"
    assert isinstance(doc["pass"], bool), "top-level pass is a boolean"
    for cid in CHECK_IDS:
        row = doc["checks"][cid]
        assert {"error", "tolerance", "pass", "reference"} <= set(row), cid
        assert row["reference"], f"{cid} names its independent reference"
        assert isinstance(row["pass"], bool), cid
        assert row["error"] <= row["tolerance"], f"{cid}: error above tolerance"


def test_every_computed_check_passes():
    doc = load_score(SCORE)
    bad = sorted(c for c, r in doc["checks"].items() if not r["pass"])
    assert not bad, f"failing emitter checks: {bad}"


def test_score_readme_names_checks_and_rerun():
    text = README.read_text(encoding="utf-8")
    for cid in CHECK_IDS:
        assert cid in text, f"README names {cid}"
    assert "score_emitter_checks.py --check" in text


def test_recomputed_pass_is_error_within_tolerance():
    from scripts import score_emitter_checks as scorer

    rows = scorer.compute_all()["checks"]
    assert set(rows) == set(CHECK_IDS)
    for cid, row in rows.items():
        assert row["pass"] == (row["error"] <= row["tolerance"]), cid
        assert row["tolerance"] > 0, cid


def test_tightened_tolerance_flips_a_pass_to_false(monkeypatch):
    from scripts import score_emitter_checks as scorer

    row = scorer.check_lif_membrane_decay()
    assert row["error"] > 0, "fixture must carry a non-zero residual"
    assert row["pass"], "the pinned check must pass before tightening"
    monkeypatch.setitem(scorer.TOLERANCES, "lif_membrane_decay",
                        tuple(v * 1e-6 for v in scorer.TOLERANCES["lif_membrane_decay"]))
    assert scorer.check_lif_membrane_decay()["pass"] is False


def _doc(**rows):
    return {"checks": rows, "pass": True, "skipped": []}


def _row(error, tolerance=1.0):
    return {"error": error, "tolerance": tolerance, "pass": error <= tolerance, "reference": "r"}


def test_compare_accepts_rounding_residuals_and_refuses_real_changes():
    from scripts import score_emitter_checks as scorer

    # Both residuals below a tenth of the tolerance: a platform difference, no verdict at stake.
    assert scorer.compare(_doc(a=_row(4e-6, 2e-4)), _doc(a=_row(3e-6, 2e-4))) == []
    # A residual near the tolerance must reproduce.
    assert scorer.compare(_doc(a=_row(0.5)), _doc(a=_row(0.6))) != []
    # The tolerance itself always reproduces.
    assert scorer.compare(_doc(a=_row(1e-6, 1.0)), _doc(a=_row(1e-6, 1.1))) != []


def test_recompute_matches_within_rtol_1e_9():
    from scripts import score_emitter_checks as scorer

    assert scorer.compare(load_score(SCORE), scorer.compute_all(), rtol=1e-9) == []


def test_rate_ou_variance_propagates_nan(monkeypatch):
    import math

    from scripts import score_emitter_checks as scorer

    monkeypatch.setattr(scorer, "_ou_relative_error", lambda dt: float("nan") if dt == 1.0 else 0.0)
    row = scorer.check_rate_ou_stationary_variance()
    assert math.isnan(row["error"])
    assert row["pass"] is False


# --- score_head_forward_checks ---
# The head-forward scorer writes one {error, tolerance, pass, reference} row per analytic check.
SCORER_score_head_forward_checks = REPO / "scripts" / "score_head_forward_checks.py"
SCORE_score_head_forward_checks = REPO / "artifacts" / "etudes" / "core_checks" / "probes" / "head_forward" / "score.json"
README_score_head_forward_checks = SCORE_score_head_forward_checks.parent / "README.md"
CHECK_IDS_score_head_forward_checks = (
    "meg_radial",
    "meg_full_vector",
    "meg_radial_silence",
    "eeg_neumann",
    "eeg_mne",
    "eeg_scaling",
    "eeg_reference",
    "line_lfp_quadrature",
    "line_lfp_far_field",
)


def test_scorer_script_exists_with_repo_root_guard_score_head_forward_checks():
    text = SCORER_score_head_forward_checks.read_text(encoding="utf-8")
    assert "sys.path.insert" in text and "site-packages" in text, (
        "the scorer must carry the P-025 repo-root guard like scripts/benchmark_jaxfne.py"
    )


def test_score_file_holds_nine_checks_in_score_form():
    doc = load_score(SCORE_score_head_forward_checks)
    assert set(doc["checks"]) == set(CHECK_IDS_score_head_forward_checks), f"checks are {sorted(doc['checks'])}"
    assert isinstance(doc["pass"], bool), "top-level pass is a boolean"
    for cid in CHECK_IDS_score_head_forward_checks:
        row = doc["checks"][cid]
        assert {"error", "tolerance", "pass", "reference"} <= set(row), cid
        assert row["reference"], f"{cid} names its independent reference"
        if "skipped" in row:
            assert row["error"] is None and row["tolerance"] is None and row["pass"] is None, cid
            assert row["skipped"], f"{cid} states why it skipped"
        else:
            assert isinstance(row["pass"], bool), cid
            assert row["error"] <= row["tolerance"], f"{cid}: error above tolerance"


def test_every_computed_check_passes_score_head_forward_checks():
    doc = load_score(SCORE_score_head_forward_checks)
    live = {c: r for c, r in doc["checks"].items() if "skipped" not in r}
    assert live, "at least one check must compute"
    bad = sorted(c for c, r in live.items() if not r["pass"])
    assert not bad, f"failing analytic checks: {bad}"


def test_score_readme_states_references_and_rerun():
    text = README_score_head_forward_checks.read_text(encoding="utf-8")
    for cid in CHECK_IDS_score_head_forward_checks:
        assert cid in text, f"README names {cid}"
    assert "score_head_forward_checks.py --check" in text


def test_recomputed_pass_is_error_within_tolerance_score_head_forward_checks():
    from scripts import score_head_forward_checks as scorer

    rows = scorer.compute_all()["checks"]
    live = {c: r for c, r in rows.items() if "skipped" not in r}
    assert live, "fixture must compute at least one check"
    for cid, row in live.items():
        assert row["pass"] == (row["error"] <= row["tolerance"]), cid
        assert row["tolerance"] > 0, cid


def test_tightened_tolerance_flips_a_pass_to_false_score_head_forward_checks(monkeypatch):
    from scripts import score_head_forward_checks as scorer

    row = scorer.check_meg_radial_silence()
    assert row["error"] > 0, "fixture must carry a non-zero residual"
    assert row["pass"], "the pinned check must pass before tightening"
    monkeypatch.setitem(scorer.TOLERANCES, "meg_radial_silence",
                        tuple(v * 1e-6 for v in scorer.TOLERANCES["meg_radial_silence"]))
    assert scorer.check_meg_radial_silence()["pass"] is False


def test_compare_accepts_rounding_residuals_and_refuses_real_changes_score_head_forward_checks():
    from scripts import score_head_forward_checks as scorer

    # Both residuals below a tenth of the tolerance: a platform difference, no verdict at stake.
    assert scorer.compare(_doc(a=_row(4e-6, 2e-4)), _doc(a=_row(3e-6, 2e-4))) == []
    # A residual near the tolerance must reproduce.
    assert scorer.compare(_doc(a=_row(0.5)), _doc(a=_row(0.6))) != []
    # The tolerance itself always reproduces.
    assert scorer.compare(_doc(a=_row(1e-6, 1.0)), _doc(a=_row(1e-6, 1.1))) != []


def test_compare_lets_a_missing_optional_dependency_stand_on_the_stored_row():
    from scripts import score_head_forward_checks as scorer

    skipped = {"error": None, "tolerance": None, "pass": None, "reference": "r", "skipped": "mne not installed"}
    assert scorer.compare(_doc(a=_row(1e-5)), _doc(a=skipped)) == []
    # The reverse, a stored skip that now computes, is a change to record.
    assert scorer.compare(_doc(a=skipped), _doc(a=_row(1e-5))) == ["a: skipped True != False"]


@pytest.mark.recorded_on("cpu")
def test_recompute_matches_within_rtol_1e_9_score_head_forward_checks():
    from scripts import score_head_forward_checks as scorer

    assert scorer.compare(load_score(SCORE_score_head_forward_checks), scorer.compute_all(), rtol=1e-9) == []


# --- score_objective_optimizer_checks ---
# The objective and optimizer scorer writes one {error, tolerance, pass, reference, stage} row per core-method check.
SCORER_score_objective_optimizer_checks = REPO / "scripts" / "score_objective_optimizer_checks.py"
SCORE_score_objective_optimizer_checks = REPO / "artifacts" / "etudes" / "core_checks" / "objectives" / "score.json"
README_score_objective_optimizer_checks = SCORE_score_objective_optimizer_checks.parent / "README.md"
STAGES = {
    "polarity_null_flips_sign": "objective",
    "layer_shuffle_null_permutes": "objective",
    "uniform_gain_null_scales": "objective",
    "synchrony_metric_limits": "objective",
    "null_samples_closed_form": "objective",
    "spectrolaminar_score_known_profile": "objective",
    "box_projection_is_clip": "optimizer",
    "sdr_quadratic_minimum": "optimizer",
    "gsdr_quadratic_minimum": "optimizer",
    "agsdr_quadratic_minimum": "optimizer",
    "gsgd_quadratic_minimum": "optimizer",
}
CHECK_IDS_score_objective_optimizer_checks = tuple(STAGES)
DROPPED_IDS = ("phase_null_keeps_power", "optax_adam_quadratic_minimum")


def test_scorer_script_exists_with_repo_root_guard_score_objective_optimizer_checks():
    text = SCORER_score_objective_optimizer_checks.read_text(encoding="utf-8")
    assert "sys.path.insert" in text and "site-packages" in text, (
        "the scorer must carry the P-025 repo-root guard like scripts/score_head_forward_checks.py"
    )


def test_score_file_holds_eleven_checks_in_score_form():
    doc = load_score(SCORE_score_objective_optimizer_checks)
    assert set(doc["checks"]) == set(CHECK_IDS_score_objective_optimizer_checks), f"checks are {sorted(doc['checks'])}"
    assert isinstance(doc["pass"], bool), "top-level pass is a boolean"
    for cid in CHECK_IDS_score_objective_optimizer_checks:
        row = doc["checks"][cid]
        assert {"error", "tolerance", "pass", "reference", "stage"} <= set(row), cid
        assert row["reference"], f"{cid} names its independent reference"
        assert row["stage"] == STAGES[cid], f"{cid} stage is {row['stage']!r}"
        assert isinstance(row["pass"], bool), cid
        assert row["error"] <= row["tolerance"], f"{cid}: error above tolerance"


def test_dropped_checks_are_recorded_with_reasons():
    doc = load_score(SCORE_score_objective_optimizer_checks)
    assert set(doc["dropped"]) == set(DROPPED_IDS), f"dropped are {sorted(doc['dropped'])}"
    for cid in DROPPED_IDS:
        assert doc["dropped"][cid], f"{cid} states why it was dropped"
        assert cid not in doc["checks"], f"{cid} is dropped, so it has no row"


def test_every_check_passes():
    doc = load_score(SCORE_score_objective_optimizer_checks)
    bad = sorted(c for c, r in doc["checks"].items() if not r["pass"])
    assert not bad, f"failing checks: {bad}"
    assert doc["pass"] is True


def test_score_readme_states_references_stages_and_rerun():
    text = README_score_objective_optimizer_checks.read_text(encoding="utf-8")
    for cid in CHECK_IDS_score_objective_optimizer_checks + DROPPED_IDS:
        assert cid in text, f"README names {cid}"
    assert "score_objective_optimizer_checks.py --check" in text
    assert "objective" in text and "optimizer" in text


@pytest.mark.parametrize("cid", CHECK_IDS_score_objective_optimizer_checks)
def test_each_check_recomputes_to_pass(cid):
    from scripts import score_objective_optimizer_checks as scorer

    row = dict(scorer.CHECKS)[cid]()
    assert row["stage"] == STAGES[cid], cid
    assert row["tolerance"] > 0, cid
    assert row["error"] <= row["tolerance"], f"{cid}: error {row['error']!r} above {row['tolerance']!r}"
    assert row["pass"] is True, cid


def test_recompute_matches_within_rtol_1e_9_score_objective_optimizer_checks():
    from scripts import score_objective_optimizer_checks as scorer

    assert scorer.compare(load_score(SCORE_score_objective_optimizer_checks), scorer.compute_all(), rtol=1e-9) == []


@pytest.mark.parametrize("factor_at", [
    lambda step: 0.5,                         # every core update halved
    lambda step: 2.0 if step == 0 else 1.0,   # first update doubled: a_0 = 0 in place of 0.5
], ids=["halved_step", "alpha0_zero"])
def test_agsdr_row_kills_a_perturbed_core_update(monkeypatch, factor_at):
    from scripts import score_objective_optimizer_checks as scorer

    row = scorer.check_agsdr_quadratic_minimum()
    assert row["pass"] is True, "the unperturbed agsdr row must pass"
    real = scorer.oc.agsdr_transform

    def perturbed_transform(**kwargs):
        tx = real(**kwargs)
        calls = []

        def update(updates, state, params=None, **kw):
            out, state = tx.update(updates, state, params, **kw)
            calls.append(None)
            return factor_at(len(calls) - 1) * out, state

        return type(tx)(init=tx.init, update=update)

    monkeypatch.setattr(scorer.oc, "agsdr_transform", perturbed_transform)
    mutant = scorer.check_agsdr_quadratic_minimum()
    assert mutant["error"] > 10 * mutant["tolerance"], mutant
    assert mutant["pass"] is False, "a perturbed core update must fail the agsdr agreement row"


def test_tightened_tolerance_flips_a_pass_to_false_score_objective_optimizer_checks(monkeypatch):
    from scripts import score_objective_optimizer_checks as scorer

    row = scorer.check_gsgd_quadratic_minimum()
    assert row["error"] > 0, "fixture must carry a non-zero residual"
    assert row["pass"], "the pinned check must pass before tightening"
    monkeypatch.setitem(scorer.TOLERANCES, "gsgd_quadratic_minimum",
                        tuple(v * 1e-6 for v in scorer.TOLERANCES["gsgd_quadratic_minimum"]))
    assert scorer.check_gsgd_quadratic_minimum()["pass"] is False


def test_layer_shuffle_null_rejects_unmoved_gamma_or_wrong_perm(monkeypatch):
    from scripts import score_objective_optimizer_checks as scorer

    monkeypatch.setattr(
        scorer.ob,
        "layer_shuffle_null",
        lambda r, rng=None: {
            "alpha_beta_shuffled": r["alpha_beta"][::-1].copy(),
            "gamma_shuffled": r["gamma"].copy(),
            "null_type": "layer_shuffle",
        },
    )
    with pytest.raises(AssertionError, match="gamma"):
        scorer.check_layer_shuffle_null_permutes()


def test_layer_shuffle_null_rejects_different_permutation_for_gamma(monkeypatch):
    import numpy as np

    from scripts import score_objective_optimizer_checks as scorer

    def _mismatched(r, rng=None):
        p1 = rng.permutation(len(r["alpha_beta"]))
        p2 = np.roll(p1, 1)
        return {
            "alpha_beta_shuffled": r["alpha_beta"][p1],
            "gamma_shuffled": r["gamma"][p2],
            "null_type": "layer_shuffle",
        }

    monkeypatch.setattr(scorer.ob, "layer_shuffle_null", _mismatched)
    row = scorer.check_layer_shuffle_null_permutes()
    assert row["pass"] is False


# --- score_plasticity_checks ---
# The plasticity scorer writes one {error, tolerance, pass, reference} row per hand-value check.
SCORER_score_plasticity_checks = REPO / "scripts" / "score_plasticity_checks.py"
SCORE_score_plasticity_checks = REPO / "artifacts" / "etudes" / "core_checks" / "plasticity" / "score.json"
README_score_plasticity_checks = SCORE_score_plasticity_checks.parent / "README.md"
CHECK_IDS_score_plasticity_checks = (
    "istdp_alpha_paper_value",
    "istdp_pre_depresses",
    "istdp_post_potentiates",
    "hdp_barrier_ratio_100",
    "hdp_barrier_ratio_1",
    "rbd_d2a_analytic_bracket",
)


def test_scorer_script_exists_with_repo_root_guard_score_plasticity_checks():
    text = SCORER_score_plasticity_checks.read_text(encoding="utf-8")
    assert "sys.path.insert" in text and "site-packages" in text, (
        "the scorer must carry the P-025 repo-root guard like scripts/benchmark_jaxfne.py"
    )


def test_score_file_holds_six_checks_in_score_form():
    doc = load_score(SCORE_score_plasticity_checks)
    assert set(doc["checks"]) == set(CHECK_IDS_score_plasticity_checks), f"checks are {sorted(doc['checks'])}"
    assert isinstance(doc["pass"], bool), "top-level pass is a boolean"
    for cid in CHECK_IDS_score_plasticity_checks:
        row = doc["checks"][cid]
        assert {"error", "tolerance", "pass", "reference"} <= set(row), cid
        assert row["reference"], f"{cid} names its independent reference"
        assert isinstance(row["pass"], bool), cid
        assert row["error"] <= row["tolerance"], f"{cid}: error above tolerance"


def test_every_computed_check_passes_score_plasticity_checks():
    doc = load_score(SCORE_score_plasticity_checks)
    bad = sorted(c for c, r in doc["checks"].items() if not r["pass"])
    assert not bad, f"failing plasticity checks: {bad}"


def test_score_readme_states_references_and_rerun_score_plasticity_checks():
    text = README_score_plasticity_checks.read_text(encoding="utf-8")
    for cid in CHECK_IDS_score_plasticity_checks:
        assert cid in text, f"README names {cid}"
    assert "score_plasticity_checks.py --check" in text
    assert "out-degree 1" in text, "README states the iSTDP checks use out-degree 1"


def test_recomputed_pass_is_error_within_tolerance_score_plasticity_checks():
    from scripts import score_plasticity_checks as scorer

    rows = scorer.compute_all()["checks"]
    assert set(rows) == set(CHECK_IDS_score_plasticity_checks)
    for cid, row in rows.items():
        assert row["pass"] == (row["error"] <= row["tolerance"]), cid
        assert row["tolerance"] > 0, cid


def test_tightened_tolerance_flips_a_pass_to_false_score_plasticity_checks(monkeypatch):
    from scripts import score_plasticity_checks as scorer

    row = scorer.check_hdp_barrier_ratio_100()
    assert row["error"] > 0, "fixture must carry a non-zero residual"
    assert row["pass"], "the pinned check must pass before tightening"
    monkeypatch.setitem(scorer.TOLERANCES, "hdp_barrier_ratio_100",
                        tuple(v * 1e-6 for v in scorer.TOLERANCES["hdp_barrier_ratio_100"]))
    assert scorer.check_hdp_barrier_ratio_100()["pass"] is False


def test_relative_error_requires_exact_zeros():
    from scripts import score_plasticity_checks as scorer

    assert scorer._relative_error([0.0, 1.0], [0.0, 1.0]) == 0.0
    assert scorer._relative_error([1e-18, 1.0], [0.0, 1.0]) == float("inf")
    assert scorer._relative_error([1.0 + 5e-13], [1.0]) == pytest.approx(5e-13, rel=1e-6)


def test_compare_accepts_rounding_residuals_and_refuses_real_changes_score_plasticity_checks():
    from scripts import score_plasticity_checks as scorer

    # Both residuals below a tenth of the tolerance: a platform difference, no verdict at stake.
    assert scorer.compare(_doc(a=_row(4e-6, 2e-4)), _doc(a=_row(3e-6, 2e-4))) == []
    # A residual near the tolerance must reproduce.
    assert scorer.compare(_doc(a=_row(0.5)), _doc(a=_row(0.6))) != []
    # The tolerance itself always reproduces.
    assert scorer.compare(_doc(a=_row(1e-6, 1.0)), _doc(a=_row(1e-6, 1.1))) != []


def test_recompute_matches_within_rtol_1e_9_score_plasticity_checks():
    from scripts import score_plasticity_checks as scorer

    assert scorer.compare(load_score(SCORE_score_plasticity_checks), scorer.compute_all(), rtol=1e-9) == []


def test_max_err_propagates_nan():
    import math

    from scripts import _score_common

    assert math.isnan(_score_common.max_err((0.1, float("nan"), 0.5)))
    assert math.isnan(_score_common.max_err((float("nan"), 0.1)))
    assert _score_common.max_err((0.1, 0.5, 0.2)) == 0.5


def test_score_common_check_rejects_bad_json_and_schema(tmp_path):
    from scripts import _score_common

    good = _doc(a=_row(0.0, 1.0))
    for name, body in (
        ("nan.json", '{"checks":{"a":{"error":NaN,"tolerance":1.0,"pass":false,"reference":"r"}},"pass":false}'),
        ("inf.json", '{"checks":{"a":{"error":Infinity,"tolerance":1.0,"pass":false,"reference":"r"}},"pass":false}'),
        ("dup.json", '{"checks":{"a":{"error":0.0,"error":0.0,"tolerance":1.0,"pass":true,"reference":"r"}},"pass":true}'),
        ("bad_utf8.json", b"\xff\xfe"),
        ("list_schema.json", "[]"),
    ):
        p = tmp_path / name
        if isinstance(body, bytes):
            p.write_bytes(body)
        else:
            p.write_text(body, encoding="utf-8")
        assert _score_common.check(good, p, rtol=1e-9, noise_fraction=0.1) == 1, name


def test_score_common_write_is_atomic_and_rejects_symlinks_and_nan(tmp_path):
    from scripts import _score_common

    score_path = tmp_path / "score.json"
    readme_path = tmp_path / "README.md"
    score_path.write_text("ORIGINAL", encoding="utf-8")
    with pytest.raises(ValueError):
        _score_common.write(
            _doc(a=_row(float("nan"), 1.0)),
            tmp_path,
            score_path,
            readme_path,
            "readme",
        )
    assert score_path.read_text(encoding="utf-8") == "ORIGINAL"

    target = tmp_path / "real.json"
    target.write_text("KEEP", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        _score_common.write(_doc(a=_row(0.0, 1.0)), tmp_path, link, readme_path, "readme")
    assert target.read_text(encoding="utf-8") == "KEEP"


def test_score_common_compare_rejects_non_finite_tolerance_and_failing_skip():
    from scripts import _score_common

    assert _score_common.compare(
        _doc(a=_row(0.0, float("inf"))),
        _doc(a=_row(1e9, float("inf"))),
        rtol=1e-9,
        noise_fraction=0.1,
    ) != []
    old_fail = {
        "checks": {"a": {"error": 2.0, "tolerance": 1.0, "pass": False, "reference": "r"}},
        "pass": False,
        "skipped": [],
    }
    new_skip = {
        "checks": {"a": {"error": None, "tolerance": None, "pass": None, "reference": "r", "skipped": "missing"}},
        "pass": True,
        "skipped": ["a"],
    }
    assert _score_common.compare(old_fail, new_skip, rtol=1e-9, noise_fraction=0.1, skippable=True) != []


def test_relative_error_rejects_shape_mismatch_and_propagates_nan():
    import math

    from scripts import score_plasticity_checks as scorer

    with pytest.raises(ValueError, match="shape mismatch"):
        scorer._relative_error([1.0, 2.0], [1.0])
    assert math.isnan(scorer._relative_error([0.0, float("nan")], [1.0, 1.0]))
