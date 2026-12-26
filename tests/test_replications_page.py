"""docs/start/replications.md is generated from dashboard/sources.json and lists every paper."""

import json
from pathlib import Path

from scripts.generate_replications_page import DASHBOARD, OUT, SOURCES, main, render


def test_page_is_current():
    assert main(["--check"]) == 0


def test_every_paper_links_its_dashboard_page():
    papers = json.loads(SOURCES.read_text(encoding="utf-8"))["papers"]
    assert papers, "fixture must list papers"
    text = OUT.read_text(encoding="utf-8")
    for p in papers:
        assert f"({DASHBOARD}#model/{p['id']})" in text, p["id"]


def test_pipe_in_a_title_does_not_split_the_row():
    sources = {"papers": [{"id": "x", "title": "A | B", "citation": "C", "class": "reproduced (conditional)",
                           "release": "0.5.6", "stage": "P5", "verdict": "reproduced"}]}
    row = [ln for ln in render(sources).splitlines() if "#model/x" in ln][0]
    assert row.count(" | ") == 4


def test_replica_in_the_strict_result_shows_the_score_or_nothing():
    base = {"title": "T", "citation": "C", "class": "in progress", "release": "0.5.9", "stage": "P3"}
    doc = {"papers": [dict(base, id="x", replica={"score": 38}), dict(base, id="y", replica={"score": None}),
                      dict(base, id="z")]}
    rows = {ln.split("#model/")[1][0]: ln for ln in render(doc).splitlines() if "#model/" in ln}
    assert rows["x"].rstrip().endswith("| in progress; replica 38/100 |"), rows["x"]
    assert rows["y"].rstrip().endswith("| in progress |") and rows["z"].rstrip().endswith("| in progress |")


def test_page_columns_mirror_the_verdicts_and_core_methods_have_their_own_table():
    doc = {"papers": [
        {"id": "x", "title": "T", "citation": "C", "class": "mixed", "release": "0.5.7",
         "stage": "P6", "verdict": "mixed", "verdict_note": "R4 missed",
         "verdict_summary": {"kind": "paper", "paper": "mixed",
                             "library": {"stage": "P6", "verdict": "pass"}, "methods": None}},
        {"id": "y", "title": "U", "citation": "D", "class": "core method", "release": "0.5.8",
         "stage": None, "verdict": None,
         "verdict_summary": {"kind": "core_method", "paper": None,
                             "library": None, "methods": "pass"}},
    ]}
    text = render(doc)
    rows = [ln for ln in text.splitlines() if "#model/" in ln]
    assert len(rows) == 2
    assert rows[0].rstrip().endswith("| mixed; library P6 PASS |"), "the paper and library verdicts share the row"
    assert rows[1].count(" | ") == 2 and rows[1].rstrip().endswith("| pass |"), rows[1]
    assert text.index("#model/x") < text.index("## Core method checks") < text.index("#model/y")


def _lesson_page(*papers):
    base = {"title": "T", "citation": "C", "class": "mixed", "release": "0.5.9", "stage": "P3"}
    return render({"papers": [dict(base, id=f"p{i}", **p) for i, p in enumerate(papers)]})


def test_lesson_columns_show_the_first_sentence_the_state_and_the_conditions():
    lesson = {"claim": "Cells fire in bursts (Fig. 2). Rates follow the drive.", "state": "shown with conditions",
              "conditions": [{"kind": "scoring", "text": "a"}, {"kind": "numerics", "text": "b"},
                             {"kind": "scoring", "text": "c"}]}
    row = [ln for ln in _lesson_page({"lesson": lesson}).splitlines() if "#model/p0" in ln][0]
    cells = [c.strip() for c in row.split(" | ")]
    assert cells[1] == "Cells fire in bursts (Fig. 2).", "a figure number does not end the sentence"
    assert cells[2] == "shown with conditions"
    assert cells[3] == "3 (numerics, scoring)"
    assert cells[4].startswith("mixed")


def test_a_paper_without_a_lesson_says_so_and_a_clean_lesson_has_no_conditions():
    page = _lesson_page({}, {"lesson": {"claim": "One thing.", "state": "shown", "conditions": []}})
    none_row = [ln for ln in page.splitlines() if "#model/p0" in ln][0]
    clean_row = [ln for ln in page.splitlines() if "#model/p1" in ln][0]
    assert "| main lesson not stated yet | not stated | — |" in none_row, none_row
    assert "| One thing. | shown | — |" in clean_row, clean_row


def test_strict_verdicts_stay_visible_beside_the_lesson_state():
    derived = json.loads((Path(__file__).resolve().parents[1] / "dashboard" / "data" / "replications.json")
                         .read_text(encoding="utf-8"))["papers"]
    rows = {ln for ln in OUT.read_text(encoding="utf-8").splitlines() if "#model/" in ln}
    seen = 0
    for p in derived:
        if p["class"] == "core method":
            continue
        row = next(r for r in rows if f"#model/{p['id']})" in r)
        state = p["lesson"]["state"] if p.get("lesson") else "not stated"
        assert f"| {state} |" in row, p["id"]
        assert row.split(" | ")[4].startswith(p["class"]), p["id"]
        seen += 1
    assert seen >= 10


def test_page_shows_the_derived_library_and_methods_verdicts():
    # sources.json carries no derived verdicts; the page takes them from the dashboard data.
    root = Path(__file__).resolve().parents[1]
    derived = json.loads((root / "dashboard" / "data" / "replications.json").read_text(encoding="utf-8"))["papers"]
    text = OUT.read_text(encoding="utf-8")
    rows = {ln for ln in text.splitlines() if "#model/" in ln}
    with_lib = [p for p in derived if (p.get("verdict_summary") or {}).get("library")]
    with_methods = [p for p in derived if (p.get("verdict_summary") or {}).get("methods")]
    assert with_lib and with_methods, "fixture must hold a library and a methods verdict"
    for p in with_lib:
        lib = p["verdict_summary"]["library"]
        row = next(r for r in rows if f"#model/{p['id']})" in r)
        assert f"{lib['stage']} {str(lib['verdict']).upper()}" in row, p["id"]
    for p in with_methods:
        row = next(r for r in rows if f"#model/{p['id']})" in r)
        assert row.rstrip().endswith(f"| {p['verdict_summary']['methods']} |"), p["id"]
        assert text.index(f"#model/{p['id']})") > text.index("## Core method checks"), p["id"]


def test_stage_and_verdict_wording_agree_across_the_records():
    # One verdict per paper across receipt, registry, dashboard and docs (open stack O-61):
    # the CAMINOS lag is a finding (CALIBRATION section 10), the Queue rows carry the stage the
    # calibration records state, and no dashboard open item calls an attempted library path unattempted.
    root = Path(__file__).resolve().parents[1]
    papers = {p["id"]: p for p in json.loads(SOURCES.read_text(encoding="utf-8"))["papers"]}
    caminos = root / "artifacts" / "etudes" / "papers" / "caminos"
    ledger = (caminos / "LEDGER.md").read_text(encoding="utf-8")
    r2 = next(ln for ln in ledger.splitlines() if ln.startswith("| CAM-R2 "))
    assert "finding: needs X" in r2 and "reproduced" not in r2.split("|")[4]
    assert "lag" not in papers["caminos"]["summary"].split("reproduce")[0][-40:]
    assert not any("P6 library path not attempted" in o for o in papers["caminos"]["open"])
    queue = (root / "artifacts" / "etudes" / "meta" / "REPLICATIONS.md").read_text(encoding="utf-8")
    examined = 0
    for pid, key in (("potjans2014", "| Potjans and Diesmann 2014"), ("vogels2011", "| Vogels TP"),
                     ("mejias2016", "| Mejias, Murray")):
        row = next(ln for ln in queue.splitlines() if ln.startswith(key))
        assert row.split(" | ")[2].strip() == papers[pid]["stage"], pid
        calib = (root / "artifacts" / "etudes" / "papers" / pid / "CALIBRATION.md").read_text(encoding="utf-8")
        assert f"Status: {papers[pid]['stage']} " in calib, pid
        examined += 1
    assert examined == 3


def test_promoted_section_groups_verified_papers_first_without_duplicates():
    base = {"title": "T", "citation": "C", "release": "0.5.9", "stage": "P5"}
    doc = {"papers": [
        dict(base, id="active_one", **{"class": "in progress"}),
        dict(base, id="cond_class", **{"class": "reproduced (conditional)"}),
        dict(base, id="shown_lesson", **{"class": "mixed",
                                         "lesson": {"claim": "Holds.", "state": "shown with conditions", "conditions": []}}),
        dict(base, id="core_one", **{"class": "core method", "stage": None, "verdict": None}),
    ]}
    rendered = render(doc)
    promo_idx = rendered.index("## Promoted and verified replications")
    active_idx = rendered.index("## Active, partial, and in-progress replications")
    core_idx = rendered.index("## Core method checks")
    assert promo_idx < rendered.index("#model/cond_class)") < active_idx
    assert promo_idx < rendered.index("#model/shown_lesson)") < active_idx
    assert active_idx < rendered.index("#model/active_one)") < core_idx < rendered.index("#model/core_one)")
    assert rendered.count("#model/cond_class)") == 1
    assert rendered.count("#model/shown_lesson)") == 1

    # Generated page keeps promoted rows above active rows and duplicates zero #model/ links.
    page = OUT.read_text(encoding="utf-8")
    links = [ln.split("#model/")[1].split(")")[0] for ln in page.splitlines() if "#model/" in ln]
    assert len(links) == len(set(links)), f"duplicate #model/ links: {links}"
    p_promo = page.index("## Promoted and verified replications")
    p_active = page.index("## Active, partial, and in-progress replications")
    p_core = page.index("## Core method checks")
    assert p_promo < p_active < p_core
    derived = json.loads((Path(__file__).resolve().parents[1] / "dashboard" / "data" / "replications.json")
                         .read_text(encoding="utf-8"))["papers"]
    for p in derived:
        if p["class"] == "core method":
            continue
        pos = page.index(f"#model/{p['id']})")
        is_promoted = (
            p.get("class") in ("reproduced", "reproduced (conditional)")
            or (p.get("lesson") or {}).get("state") in ("shown", "shown with conditions")
        )
        if is_promoted:
            assert p_promo < pos < p_active, p["id"]
        else:
            assert p_active < pos < p_core, p["id"]


def test_page_is_in_the_nav():
    nav = (Path(__file__).resolve().parents[1] / "mkdocs.yml").read_text(encoding="utf-8")
    assert "      - Replications: start/replications.md\n" in nav.replace("\r\n", "\n")
