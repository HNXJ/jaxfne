"""The field-invariant scorer writes one {error, tolerance, pass, reference} row per check."""

from pathlib import Path

import numpy as np
import pytest

from _shared_fixtures import load_score
from _stored_value_policy import is_recording_target

# Measured non-FMA AVX abs drift on float32 field checks (others are 0.0).
FIELD_FALLBACK_ABS_TOL = {
    "cable_filter_transfer": 1e-7,      # measured 2.12e-8
    "poisson_1d_flux_magnitude": 1e-7,  # measured 1.91e-8
    "poisson_1d_flux_span": 2e-7,       # measured 6.86e-8
}


def check_field_score_fallback(want_doc: dict, got_doc: dict) -> None:
    """Non-recording-target comparison for field invariant score rows."""
    want = want_doc["checks"]
    got = got_doc["checks"]
    assert set(got) == set(CHECK_IDS)
    for cid in CHECK_IDS:
        assert got[cid]["pass"] is True, cid
        assert got[cid]["error"] <= got[cid]["tolerance"], cid
        we = float(want[cid]["error"])
        ge = float(got[cid]["error"])
        if cid in FIELD_FALLBACK_ABS_TOL:
            bound = FIELD_FALLBACK_ABS_TOL[cid]
            assert abs(ge - we) <= bound, (
                f"{cid}: |{ge!r} - {we!r}| = {abs(ge - we)!r} > {bound!r}"
            )
        else:
            np.testing.assert_allclose(ge, we, rtol=1e-9, atol=0.0, err_msg=cid)

REPO = Path(__file__).resolve().parents[1]
SCORER = REPO / "scripts" / "score_field_invariant_checks.py"
SCORE = REPO / "artifacts" / "etudes" / "core_checks" / "fields" / "score.json"
README = SCORE.parent / "README.md"

CHECK_IDS = (
    "operator_superposition",
    "csd_flat_potential_zero",
    "csd_quadratic_potential",
    "cable_filter_transfer",
    "poisson_1d_flux_magnitude",
    "poisson_1d_flux_span",
)


def test_scorer_script_exists_with_repo_root_guard():
    text = SCORER.read_text(encoding="utf-8")
    assert "sys.path.insert" in text and "site-packages" in text, (
        "the scorer must carry the P-025 repo-root guard like scripts/score_head_forward_checks.py"
    )


def test_score_file_holds_six_checks_in_score_form():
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
    assert not bad, f"failing field checks: {bad}"


def test_score_readme_states_references_seed_and_rerun():
    text = README.read_text(encoding="utf-8")
    for cid in CHECK_IDS:
        assert cid in text, f"README names {cid}"
    assert "score_field_invariant_checks.py --check" in text
    assert "seed 100" in text, "the stochastic superposition fixture records its seed"


def test_recomputed_pass_is_error_within_tolerance():
    from scripts import score_field_invariant_checks as scorer

    rows = scorer.compute_all()["checks"]
    assert set(rows) == set(CHECK_IDS), f"checks are {sorted(rows)}"
    for cid, row in rows.items():
        assert row["pass"] == (row["error"] <= row["tolerance"]), cid
        assert row["tolerance"] > 0, cid


def test_tightened_tolerance_flips_a_pass_to_false(monkeypatch):
    from scripts import score_field_invariant_checks as scorer

    row = scorer.check_cable_filter_transfer()
    assert row["error"] > 0, "fixture must carry a non-zero residual"
    assert row["pass"], "the cable-filter check must pass before tightening"
    monkeypatch.setitem(scorer.TOLERANCES, "cable_filter_transfer",
                        tuple(v * 1e-3 for v in scorer.TOLERANCES["cable_filter_transfer"]))
    assert scorer.check_cable_filter_transfer()["pass"] is False


@pytest.mark.recorded_on("cpu")
def test_recompute_matches_within_rtol_1e_9():
    from scripts import score_field_invariant_checks as scorer

    want_doc = load_score(SCORE)
    got_doc = scorer.compute_all()
    if is_recording_target():
        assert scorer.compare(want_doc, got_doc, rtol=1e-9) == []
    else:
        check_field_score_fallback(want_doc, got_doc)


def test_recompute_satisfies_physical_tolerances_and_cable_bound():
    """Cross-backend physical check + O(1e-7) float32 cable rounding bound."""
    from scripts import score_field_invariant_checks as scorer

    want = load_score(SCORE)["checks"]
    got = scorer.compute_all()["checks"]
    assert set(got) == set(CHECK_IDS)
    for cid in CHECK_IDS:
        assert got[cid]["pass"] and got[cid]["error"] <= got[cid]["tolerance"], cid
    assert abs(float(got["cable_filter_transfer"]["error"]) - float(want["cable_filter_transfer"]["error"])) <= 1e-7


def test_cable_reference_has_unit_dc_gain():
    """The one-pole cascade has unit DC gain: alpha / (1 - (1 - alpha)) = 1 for any order."""
    from scripts import score_field_invariant_checks as scorer

    assert scorer.discrete_cascade_gain(0.0, 0.02, 0.5, order=2) == pytest.approx(1.0)


def test_cable_reference_matches_the_complex_transfer_on_the_unit_circle():
    """The closed-form |H| equals |alpha / (1 - (1 - alpha) e^{-j 2 pi f dt})|**order evaluated directly."""
    from scripts import score_field_invariant_checks as scorer

    tau, dt_ms = 0.02, 0.5
    alpha = 1.0 - np.exp(-(dt_ms / 1000.0) / tau)
    for f in (5.0, 20.0, 100.0):
        z = np.exp(-1j * 2.0 * np.pi * f * dt_ms / 1000.0)
        direct = abs(alpha / (1.0 - (1.0 - alpha) * z)) ** 2
        assert scorer.discrete_cascade_gain(f, tau, dt_ms, order=2) == pytest.approx(direct, rel=1e-12)


def test_csd_quadratic_reference_is_minus_second_derivative():
    """csd_tensor is -(second difference) with no conductivity: a quadratic a z^2 gives -2a."""
    from scripts import score_field_invariant_checks as scorer

    assert scorer.csd_quadratic_reference(2.5) == pytest.approx(-5.0)
    assert scorer.csd_quadratic_reference(-0.5) == pytest.approx(1.0)


def test_poisson_flux_magnitude_propagates_nan(monkeypatch):
    import math

    from scripts import score_field_invariant_checks as scorer

    def _nan_case(n, q=2.0):
        return 1.0, 0, 2, np.array([float("nan"), float("nan")]), 0.0

    monkeypatch.setattr(scorer, "_poisson_case", _nan_case)
    row = scorer.check_poisson_1d_flux_magnitude()
    assert math.isnan(row["error"])
    assert row["pass"] is False
