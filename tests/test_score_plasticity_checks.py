"""The plasticity scorer writes one {error, tolerance, pass, reference} row per hand-value check."""

from pathlib import Path

import pytest

from _shared_fixtures import load_score

REPO = Path(__file__).resolve().parents[1]
SCORER = REPO / "scripts" / "score_plasticity_checks.py"
SCORE = REPO / "artifacts" / "etudes" / "core_checks" / "plasticity" / "score.json"
README = SCORE.parent / "README.md"

CHECK_IDS = (
    "istdp_alpha_paper_value",
    "istdp_pre_depresses",
    "istdp_post_potentiates",
    "hdp_barrier_ratio_100",
    "hdp_barrier_ratio_1",
    "rbd_d2a_analytic_bracket",
)


def test_scorer_script_exists_with_repo_root_guard():
    text = SCORER.read_text(encoding="utf-8")
    assert "sys.path.insert" in text and "site-packages" in text, (
        "the scorer must carry the P-025 repo-root guard like scripts/benchmark_jaxfne.py"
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
    assert not bad, f"failing plasticity checks: {bad}"


def test_score_readme_states_references_and_rerun():
    text = README.read_text(encoding="utf-8")
    for cid in CHECK_IDS:
        assert cid in text, f"README names {cid}"
    assert "score_plasticity_checks.py --check" in text
    assert "out-degree 1" in text, "README states the iSTDP checks use out-degree 1"


def test_recomputed_pass_is_error_within_tolerance():
    from scripts import score_plasticity_checks as scorer

    rows = scorer.compute_all()["checks"]
    assert set(rows) == set(CHECK_IDS)
    for cid, row in rows.items():
        assert row["pass"] == (row["error"] <= row["tolerance"]), cid
        assert row["tolerance"] > 0, cid


def test_tightened_tolerance_flips_a_pass_to_false(monkeypatch):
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


def _doc(**rows):
    return {"checks": rows, "pass": True, "skipped": []}


def _row(error, tolerance=1.0):
    return {"error": error, "tolerance": tolerance, "pass": error <= tolerance, "reference": "r"}


def test_compare_accepts_rounding_residuals_and_refuses_real_changes():
    from scripts import score_plasticity_checks as scorer

    # Both residuals below a tenth of the tolerance: a platform difference, no verdict at stake.
    assert scorer.compare(_doc(a=_row(4e-6, 2e-4)), _doc(a=_row(3e-6, 2e-4))) == []
    # A residual near the tolerance must reproduce.
    assert scorer.compare(_doc(a=_row(0.5)), _doc(a=_row(0.6))) != []
    # The tolerance itself always reproduces.
    assert scorer.compare(_doc(a=_row(1e-6, 1.0)), _doc(a=_row(1e-6, 1.1))) != []


def test_recompute_matches_within_rtol_1e_9():
    from scripts import score_plasticity_checks as scorer

    assert scorer.compare(load_score(SCORE), scorer.compute_all(), rtol=1e-9) == []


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
