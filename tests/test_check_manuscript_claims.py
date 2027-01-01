"""Tests for scripts/check_manuscript_claims.py.

Each failing case builds a small ledger and manuscript in tmp_path and asserts the
checker reports the defect. The passing case asserts what it examined. One test runs
the checker on the repo as committed and asserts only the shape of its counts. The
checker runs as a subprocess, so no repo import is needed.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_manuscript_claims.py"
COUNT_KEYS = {"cited_not_in_ledger", "uncited_ledger_ids", "status_outside_tier", "orphan_candidates"}

CLEAN_ABSTRACT = "# Abstract\n\nA registered validation found no traveling waves.\n"
CLEAN_RESULTS = "# Results\n\nThe estimator passed its synthetic controls [CL-01].\n"


def row(cid: str, status: str = "SUPPORTED") -> dict:
    return {"claim_id": cid, "status": status, "manuscript_destination": f"Results ({cid})"}


def make_case(tmp_path: pathlib.Path, rows: list[dict], files: dict[str, str]):
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"ledger": rows}), encoding="utf-8")
    mdir = tmp_path / "manuscript"
    mdir.mkdir()
    texts = {"abstract.md": CLEAN_ABSTRACT, "results.md": CLEAN_RESULTS}
    texts.update(files)
    for name, text in texts.items():
        (mdir / name).write_text(text, encoding="utf-8")
    return ledger, mdir


def run(ledger: pathlib.Path, mdir: pathlib.Path, *flags: str):
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--ledger", str(ledger), "--manuscript-dir", str(mdir), "--json", *flags,
        ],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


def test_passing_case_examines_its_inputs(tmp_path):
    rows = [row("CL-01"), row("CL-02", "NEGATIVE")]
    files = {
        "results.md": (
            "# Results\n\n"
            "Fig. 2 shows the canonical source Q with 9 cells [CL-02].\n\n"
            "The toy readout [CL-01] uses 3 seeds [CL-01].\n"
        ),
        "discussion.md": "Both CL-01 and CL-02 are discussed here.\n",
    }
    ledger, mdir = make_case(tmp_path, rows, files)
    rc, rep = run(ledger, mdir, "--strict")
    assert rc == 0 and rep["failed"] == []
    assert rep["counts"] == {key: 0 for key in COUNT_KEYS}
    assert rep["examined"]["ledger_rows"] == 2
    assert rep["examined"]["cited_ids_distinct"] == 2
    # The figure and number paragraphs must have been examined and found cited.
    assert rep["examined"]["orphan_paragraphs"] >= 2


def test_cited_id_missing_from_ledger(tmp_path):
    rows = [row("CL-01")]
    files = {"discussion.md": "The claim CL-01 holds, and CL-09 is cited here.\n"}
    ledger, mdir = make_case(tmp_path, rows, files)
    rc, rep = run(ledger, mdir, "--check")
    assert rc == 1
    assert "cited_not_in_ledger" in rep["failed"]
    assert rep["counts"]["cited_not_in_ledger"] == 1
    hit = rep["cited_not_in_ledger"][0]
    assert hit["id"] == "CL-09" and hit["file"] == "discussion.md"


def test_uncited_ledger_id(tmp_path):
    rows = [row("CL-01"), row("CL-02")]
    files = {"discussion.md": "Only CL-01 is discussed here.\n"}
    ledger, mdir = make_case(tmp_path, rows, files)
    rc_check, rep = run(ledger, mdir, "--check")
    assert rc_check == 0, "uncited ids are not a --check failure"
    assert rep["counts"]["uncited_ledger_ids"] == 1
    assert rep["uncited_ledger_ids"][0] == {
        "id": "CL-02",
        "manuscript_destination": "Results (CL-02)",
    }
    rc_strict, strict_rep = run(ledger, mdir, "--strict")
    assert rc_strict == 1
    assert "uncited_ledger_ids" in strict_rep["failed"]


def test_status_outside_tier_set(tmp_path):
    rows = [row("CL-01", "MAYBE")]
    ledger, mdir = make_case(tmp_path, rows, {})
    rc, rep = run(ledger, mdir, "--check")
    assert rc == 1
    assert "status_outside_tier" in rep["failed"]
    assert rep["counts"]["status_outside_tier"] == 1
    assert rep["status_outside_tier"][0] == {"id": "CL-01", "status": "MAYBE"}


def test_orphan_paragraph(tmp_path):
    rows = [row("CL-01")]
    files = {
        "results.md": (
            "# Results\n\n"
            "Fig. 3 reports 0.0521 mm/s in the H4 assay.\n\n"
            "The estimator passed its controls [CL-01].\n"
        ),
    }
    ledger, mdir = make_case(tmp_path, rows, files)
    rc_check, rep = run(ledger, mdir, "--check")
    assert rc_check == 0, "orphan candidates are a --strict failure only"
    assert rep["counts"]["orphan_candidates"] == 1
    orphan = rep["orphan_candidates"][0]
    assert orphan["file"] == "results.md" and orphan["line"] == 3
    assert set(orphan["reasons"]) == {"figure", "number_with_unit"}
    rc_strict, strict_rep = run(ledger, mdir, "--strict")
    assert rc_strict == 1
    assert "orphan_candidates" in strict_rep["failed"]


TRACE = (
    "# map\n\n"
    "### [P1] First — `{CL-01}`\n\nP1 text.\n\n"
    "### [P2]–[P3] Second and third — `{CL-02..CL-03, Q01}`\n\nP2-P3 text.\n"
)
SECTIONED_RESULTS = (
    "# Results\n\n"
    "## First\n\nFig. 1 shows 9 cells.\n\n"
    "## Second\n\nFig. 2 shows 3 seeds.\n\n"
    "## Third\n\nFig. 3 shows 4 sites.\n\n"
    "## Appendix\n\nA table of 48 cases.\n"
)


def test_trace_map_carries_section_ids(tmp_path):
    rows = [row("CL-01"), row("CL-02"), row("CL-03")]
    ledger, mdir = make_case(tmp_path, rows, {"results.md": SECTIONED_RESULTS})
    trace = tmp_path / "trace.md"
    trace.write_text(TRACE, encoding="utf-8")
    rc, rep = run(ledger, mdir, "--trace", str(trace))
    assert rep["examined"]["trace_sections"] == 3, "fixture: the map labels sections 1 to 3"
    # Sections 1-3 take their ids from the map; the unmapped appendix stays an orphan.
    assert [(o["file"], o["line"]) for o in rep["orphan_candidates"]] == [("results.md", 17)]
    assert rep["counts"]["uncited_ledger_ids"] == 0, "ids the map carries count as cited"
    _, bare = run(ledger, mdir)
    assert bare["counts"]["orphan_candidates"] == 4, "without the map every section is an orphan"


def test_trace_map_past_the_last_section_is_unknown(tmp_path):
    ledger, mdir = make_case(tmp_path, [row("CL-01")], {})
    trace = tmp_path / "trace.md"
    trace.write_text(TRACE, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--ledger", str(ledger), "--manuscript-dir", str(mdir),
         "--trace", str(trace)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert proc.returncode == 2
    assert "names P3" in proc.stderr


def test_missing_ledger_is_unknown_not_clean(tmp_path):
    missing = tmp_path / "no_such_ledger.json"
    mdir = tmp_path / "manuscript"
    mdir.mkdir()
    (mdir / "abstract.md").write_text(CLEAN_ABSTRACT, encoding="utf-8")
    (mdir / "results.md").write_text(CLEAN_RESULTS, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--ledger", str(missing), "--manuscript-dir", str(mdir)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "cannot read ledger" in proc.stderr


def test_live_repo_reports_four_counts():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--json"],
        capture_output=True, text=True, encoding="utf-8", check=False, cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(proc.stdout)
    assert set(rep["counts"]) == COUNT_KEYS
    assert all(isinstance(v, int) and v >= 0 for v in rep["counts"].values())
    assert rep["examined"]["ledger_rows"] > 0
    # P21 maps the results appendix to CL-05 and CL-06 (Hamm 2026-10-28).
    assert rep["examined"]["trace_sections"] == 21, "the repo's traceability map labels P1 to P21"


def _load_claims_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_manuscript_claims_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_locator_containment_rejects_escape(tmp_path):
    mod = _load_claims_module()
    outside = tmp_path / "outside.py"
    outside.write_text("import jaxfne\n", encoding="utf-8")
    root = tmp_path / "repo"
    (root / "jaxfne").mkdir(parents=True)
    (root / "jaxfne" / "__init__.py").write_text("", encoding="utf-8")
    link = root / "link.py"
    link.symlink_to(outside)

    for bad in ("../outside.py", str(outside), "link.py", "a\x00b.py", "../*.py"):
        assert mod._normalize_ledger_locators(bad, root) == [], f"must reject {bad!r}"
    assert mod._ast_watched_paths(["../outside.py", str(outside), "link.py", "a\x00b.py"], root) == []


def test_empty_orphan_file_is_unknown(tmp_path):
    for bad_name, bad_content in (("abstract.md", ""), ("results.md", "# Results\n\n")):
        sub = tmp_path / bad_name.replace(".", "_")
        sub.mkdir()
        ledger, mdir = make_case(sub, [row("CL-01")], {bad_name: bad_content})
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--ledger", str(ledger), "--manuscript-dir", str(mdir)],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        assert proc.returncode == 2, f"empty {bad_name} must exit 2, got {proc.returncode}"


def test_build_ontology_graph_missing_sidecars_fails_closed(tmp_path):
    import pytest

    mod = _load_claims_module()
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"ledger": [{"claim_id": "CL-01", "claim": "c", "status": "SUPPORTED"}]}), encoding="utf-8")
    atlas = tmp_path / "atlas.json"
    atlas.write_text(json.dumps({"requirements": []}), encoding="utf-8")
    repl = tmp_path / "repl.json"
    repl.write_text(json.dumps({"entries": []}), encoding="utf-8")

    with pytest.raises(mod.InputError):
        mod.build_ontology_graph(ledger, atlas_path=atlas, replications_path=tmp_path / "missing_repl.json", repo_root=tmp_path)
    with pytest.raises(mod.InputError):
        mod.build_ontology_graph(ledger, atlas_path=tmp_path / "missing_atlas.json", replications_path=repl, repo_root=tmp_path)


def test_trace_map_rejects_inverted_and_duplicate_ranges(tmp_path):
    for label, text in (
        ("inv_cl", "### [P1] A — `{CL-10..CL-05}`\n"),
        ("inv_p", "### [P5]–[P3] A — `{CL-01}`\n"),
        ("dup_p", "### [P1] A — `{CL-01}`\n### [P1]–[P2] B — `{CL-02}`\n"),
    ):
        sub = tmp_path / label
        sub.mkdir()
        ledger, mdir = make_case(sub, [row("CL-01")], {"results.md": SECTIONED_RESULTS})
        trace = sub / "trace.md"
        trace.write_text(text, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--ledger", str(ledger), "--manuscript-dir", str(mdir), "--trace", str(trace)],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        assert proc.returncode == 2, f"{label} must exit 2, got {proc.returncode}: {proc.stderr}"


def test_malformed_json_and_non_utf8_exit_2(tmp_path):
    import pytest

    mod = _load_claims_module()
    sub = tmp_path / "bad_utf8"
    sub.mkdir()
    ledger, mdir = make_case(sub, [row("CL-01")], {})
    (mdir / "abstract.md").write_bytes(b"\xff\xfe")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--ledger", str(ledger), "--manuscript-dir", str(mdir)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert proc.returncode == 2

    atlas = tmp_path / "atlas_list.json"
    atlas.write_text("[]", encoding="utf-8")
    repl = tmp_path / "repl_list.json"
    repl.write_text("[]", encoding="utf-8")
    good_atlas = tmp_path / "atlas_ok.json"
    good_atlas.write_text(json.dumps({"requirements": []}), encoding="utf-8")
    good_repl = tmp_path / "repl_ok.json"
    good_repl.write_text(json.dumps({"entries": []}), encoding="utf-8")
    valid_ledger = tmp_path / "ledger_ok.json"
    valid_ledger.write_text(json.dumps({"ledger": [{"claim_id": "CL-01", "claim": "c", "status": "SUPPORTED"}]}), encoding="utf-8")
    with pytest.raises(mod.InputError):
        mod.build_ontology_graph(valid_ledger, atlas_path=atlas, replications_path=good_repl, repo_root=tmp_path)
    with pytest.raises(mod.InputError):
        mod.build_ontology_graph(valid_ledger, atlas_path=good_atlas, replications_path=repl, repo_root=tmp_path)


def test_ontology_graph_cli_input_error_exits_2(tmp_path):
    bad_ledger = tmp_path / "bad.json"
    bad_ledger.write_text("[]", encoding="utf-8")
    for flag in ("--check-ontology-graph", "--emit-ontology-graph"):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--ledger", str(bad_ledger), flag],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        assert proc.returncode == 2, f"{flag} must exit 2 on InputError, got {proc.returncode}"
