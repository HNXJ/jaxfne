"""The objective and optimizer scorer writes one {error, tolerance, pass, reference, stage} row per core-method check."""

from pathlib import Path

import pytest

from _shared_fixtures import load_score

REPO = Path(__file__).resolve().parents[1]
SCORER = REPO / "scripts" / "score_objective_optimizer_checks.py"
SCORE = REPO / "artifacts" / "etudes" / "core_checks" / "objectives" / "score.json"
README = SCORE.parent / "README.md"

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
CHECK_IDS = tuple(STAGES)
DROPPED_IDS = ("phase_null_keeps_power", "optax_adam_quadratic_minimum")


def test_scorer_script_exists_with_repo_root_guard():
    text = SCORER.read_text(encoding="utf-8")
    assert "sys.path.insert" in text and "site-packages" in text, (
        "the scorer must carry the P-025 repo-root guard like scripts/score_head_forward_checks.py"
    )


def test_score_file_holds_eleven_checks_in_score_form():
    doc = load_score(SCORE)
    assert set(doc["checks"]) == set(CHECK_IDS), f"checks are {sorted(doc['checks'])}"
    assert isinstance(doc["pass"], bool), "top-level pass is a boolean"
    for cid in CHECK_IDS:
        row = doc["checks"][cid]
        assert {"error", "tolerance", "pass", "reference", "stage"} <= set(row), cid
        assert row["reference"], f"{cid} names its independent reference"
        assert row["stage"] == STAGES[cid], f"{cid} stage is {row['stage']!r}"
        assert isinstance(row["pass"], bool), cid
        assert row["error"] <= row["tolerance"], f"{cid}: error above tolerance"


def test_dropped_checks_are_recorded_with_reasons():
    doc = load_score(SCORE)
    assert set(doc["dropped"]) == set(DROPPED_IDS), f"dropped are {sorted(doc['dropped'])}"
    for cid in DROPPED_IDS:
        assert doc["dropped"][cid], f"{cid} states why it was dropped"
        assert cid not in doc["checks"], f"{cid} is dropped, so it has no row"


def test_every_check_passes():
    doc = load_score(SCORE)
    bad = sorted(c for c, r in doc["checks"].items() if not r["pass"])
    assert not bad, f"failing checks: {bad}"
    assert doc["pass"] is True


def test_score_readme_states_references_stages_and_rerun():
    text = README.read_text(encoding="utf-8")
    for cid in CHECK_IDS + DROPPED_IDS:
        assert cid in text, f"README names {cid}"
    assert "score_objective_optimizer_checks.py --check" in text
    assert "objective" in text and "optimizer" in text


@pytest.mark.parametrize("cid", CHECK_IDS)
def test_each_check_recomputes_to_pass(cid):
    from scripts import score_objective_optimizer_checks as scorer

    row = dict(scorer.CHECKS)[cid]()
    assert row["stage"] == STAGES[cid], cid
    assert row["tolerance"] > 0, cid
    assert row["error"] <= row["tolerance"], f"{cid}: error {row['error']!r} above {row['tolerance']!r}"
    assert row["pass"] is True, cid


def test_recompute_matches_within_rtol_1e_9():
    from scripts import score_objective_optimizer_checks as scorer

    assert scorer.compare(load_score(SCORE), scorer.compute_all(), rtol=1e-9) == []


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


def test_tightened_tolerance_flips_a_pass_to_false(monkeypatch):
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
