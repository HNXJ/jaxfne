#!/usr/bin/env python3
"""Generate docs/start/replications.md from dashboard/sources.json.

One row per paper on the replication dashboard, linking its page there, plus the roadmap and, when the
derived data holds one, the reference audit.

Usage:
    python scripts/generate_replications_page.py --write
    python scripts/generate_replications_page.py --check
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "dashboard" / "sources.json"
DERIVED = ROOT / "dashboard" / "data" / "replications.json"
OUT = ROOT / "docs" / "start" / "replications.md"
DASHBOARD = "https://hnxj.github.io/jaxfne/dashboard/"


def _reject_non_finite_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _load_json_strict(path: Path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_non_finite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    if path.is_symlink():
        raise OSError(f"refusing to write symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def verdict_cells(p: dict) -> list:
    """Paper, library-path and methods verdicts from the derived summary, falling back to the
    recorded verdict for rows that predate it. A missing verdict shows as an em dash."""
    summary = p.get("verdict_summary") or {}
    paper_v = summary.get("paper", p.get("verdict"))
    lib = summary.get("library") or {}
    library_v = f"{lib['stage']} {str(lib['verdict']).upper()}" if lib else None
    return [paper_v, library_v, summary.get("methods")]


NO_LESSON = "main lesson not stated yet"


def title_cell(p: dict) -> str:
    return f"[{cell(p['title'])}]({DASHBOARD}#model/{p['id']})<br>{cell(p['citation'])}"


def claim_line(claim: str) -> str:
    """The first sentence of a lesson claim, as the dashboard card shows it (a figure number such as
    "Fig. 2" does not end a sentence), cut at a word boundary after 200 characters."""
    first = re.split(r"\.\s+(?=[A-Z])", claim)[0]
    if len(first) <= 200:
        return first + ("." if len(first) < len(claim) and not first.endswith(".") else "")
    return re.sub(r"\s+\S*$", "", first[:200]) + "…"


def conditions_cell(lesson: dict | None) -> str:
    """How many conditions the pass carries and their kinds; the text is on the paper's page."""
    conditions = (lesson or {}).get("conditions") or []
    if not conditions:
        return "—"
    kinds = sorted({c["kind"] for c in conditions})
    return f"{len(conditions)} ({', '.join(kinds)})"


def strict_result(p: dict) -> str:
    """Class, the paper verdict when it differs from the class, replica and library path."""
    paper_v, library_v, _ = verdict_cells(p)
    parts = [p["class"]]
    if paper_v and paper_v != p["class"]:
        parts.append(f"verdict {paper_v}")
    score = (p.get("replica") or {}).get("score")
    if score is not None:
        parts.append(f"replica {score}/100")
    if library_v:
        parts.append(f"library {library_v}")
    return "; ".join(parts)


AUDIT_KEY =("H1 mechanism realized in the core, H2 reproduction evidence, H3 dashboard readiness; each is "
             "scored -1 to +1 by a three-model council. Action is the first rule of the OCMA glossary that the "
             "scores meet.")


def score(v) -> str:
    """Two decimals, halves rounded up in magnitude as JavaScript toFixed does; null as an en dash."""
    if v is None:
        return "–"
    return str(Decimal(v).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def audit_section(audit: dict) -> list:
    """The Reference audit section: the factor key, then one table row per audited reference."""
    lines = ["", "## Reference audit (OCMA)", "", AUDIT_KEY, "",
             "| Reference | Section | H1 | H2 | H3 | Action |", "|---|---|---|---|---|---|"]
    for r in audit["rows"]:
        lines.append(f"| {cell(r['reference'])} | {cell(r['section'])} | {score(r['H1'])} | {score(r['H2'])} "
                     f"| {score(r['H3'])} | {cell(r['action'])} |")
    return lines


def _is_promoted_verified(p: dict) -> bool:
    """True when the strict class is reproduced (or conditional) or the lesson is shown (or with conditions)."""
    return (
        p.get("class") in ("reproduced", "reproduced (conditional)")
        or (p.get("lesson") or {}).get("state") in ("shown", "shown with conditions")
    )


def _paper_row(p: dict) -> str:
    lesson = p.get("lesson")
    return (
        f"| {title_cell(p)} | {cell(claim_line(lesson['claim'])) if lesson else NO_LESSON} "
        f"| {cell(lesson['state']) if lesson else 'not stated'} | {conditions_cell(lesson)} "
        f"| {cell(strict_result(p))} |"
    )


def render(sources: dict, audit: dict | None = None) -> str:
    lines = [
        "# Replications",
        "",
        "Published models rerun with jaxfne. Each paper has a page on the",
        f"[replication dashboard]({DASHBOARD}) with its question, preregistration, criteria,",
        "verdicts, figures, and exported notebooks on the dashboard's Notebooks tab. Stages P0–P7 run from selection to insight; a replication counts",
        "as done with jaxfne only when it runs through the library (P6).",
        "",
        f"[Open the replication dashboard]({DASHBOARD})",
        "",
        "Main lesson is what the paper itself says its model shows. State says how far checks that could",
        "have failed show it. It takes one of five values: shown, shown with conditions (the departures from the",
        "paper are listed on its page), partly shown, or one of the two states that fall short (not shown and",
        "not tested). Strict result is the verdict",
        "from the signed criteria, unchanged. Replica is the share of the paper's result panels reproduced, out of 100",
        "(pass 1, partial 0.5, fail or not run 0).",
        "",
        "Each result panel also has a state beside its strict result (the verdict under the written criteria,",
        "without any adjustment): conditional pass, recovery pass (minimal or considerable adjustment), recovery",
        "open (a free paper and public code of the panel's model are recorded and no working recovery exists yet),",
        "missing, or the strict result itself; a failed panel reads fail when no such record is listed here, though",
        "the paper may still be open. The dashboard explains them; the replica score counts only the strict result.",
    ]
    papers = [p for p in sources["papers"] if p["class"] != "core method"]
    core = [p for p in sources["papers"] if p["class"] == "core method"]
    promoted = [p for p in papers if _is_promoted_verified(p)]
    active = [p for p in papers if not _is_promoted_verified(p)]
    table_head = [
        "| Paper | Main lesson | State | Conditions | Strict result |",
        "|---|---|---|---|---|",
    ]
    if promoted:
        lines += [
            "",
            "## Promoted and verified replications",
            "",
            "Replications whose strict class is reproduced (including conditional) or whose main lesson is shown (including with conditions).",
            "",
            *table_head,
            *[_paper_row(p) for p in promoted],
        ]
    if active:
        lines += [
            "",
            "## Active, partial, and in-progress replications",
            "",
            *table_head,
            *[_paper_row(p) for p in active],
        ]
    if core:
        lines += ["", "## Core method checks", "",
                  "Checks of jaxfne's own code against closed forms and independent references. They have no paper "
                  "lesson.", "", "| Check | Release | Result |", "|---|---|---|"]
        for p in core:
            lines.append(f"| {title_cell(p)} | {cell(p['release'])} | {cell(verdict_cells(p)[2] or '—')} |")
    roadmap = sources.get("roadmap", [])
    if roadmap:
        lines += ["", "## Not started", "", "| Release | Model | Needs |", "|---|---|---|"]
        lines += [f"| {cell(r['release'])} | {cell(r['model'])} | {cell(r['needs'])} |" for r in roadmap]
    if audit:
        lines += audit_section(audit)
    lines += ["", "Generated by `scripts/generate_replications_page.py` from `dashboard/sources.json`.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    sources = _load_json_strict(SOURCES)
    # sources.json holds no derived verdicts; the library and methods columns come from the
    # derived data that `build_dashboard_data.py` writes, so the page shows what the dashboard shows.
    audit = None
    if DERIVED.exists():
        derived_doc = _load_json_strict(DERIVED)
        derived = {p["id"]: p for p in derived_doc["papers"]}
        for p in sources["papers"]:
            built = derived.get(p["id"], {})
            if built.get("verdict_summary"):
                p["verdict_summary"] = built["verdict_summary"]
            # The derived score, so the page shows what the dashboard shows (same_as resolved).
            p["replica"] = built.get("replica")
            # The lesson and its derived state come from the built data too.
            p["lesson"] = built.get("lesson")
        audit = derived_doc.get("audit")
    text = render(sources, audit)
    if args.write:
        _atomic_write_bytes(OUT, text.encode("utf-8"))
        print(f"wrote {OUT.relative_to(ROOT)}")
        return 0
    if args.check:
        current = OUT.read_bytes().decode("utf-8") if OUT.exists() else None
        if current != text:
            print(f"{OUT.relative_to(ROOT)} is stale: run --write", file=sys.stderr)
            return 1
        print("replications page current")
        return 0
    parser.error("pass --write or --check")


if __name__ == "__main__":
    raise SystemExit(main())
