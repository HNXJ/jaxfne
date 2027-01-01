"""Read-only agreement check between the manuscript and the publication claim ledger.

Reports four measures:
  (1) CL ids cited in the manuscript that the ledger does not contain;
  (2) ledger claims that the manuscript never cites (with manuscript_destination);
  (3) ledger statuses outside the declared tier set;
  (4) orphan candidates: paragraphs in abstract.md and results.md that cite a
      figure (Fig, Figure) or state a number with a unit, and carry no CL id.

results.md carries its ids in the traceability map: a heading
"### [Pa]–[Pb] Title — `{CL-xx, CL-yy..CL-zz, Qnn}`" gives the ids of the a-th to
b-th "## " sections of results.md, and a paragraph in such a section counts as
citing them. The map is `../results_reconstruction/traceability/traceability_map.md`
beside the manuscript directory when present, or --trace PATH.

Usage: python scripts/check_manuscript_claims.py [--ledger PATH]
       [--manuscript-dir PATH] [--trace PATH] [--check] [--strict] [--json]

Relative paths resolve against the repository root that holds this script.
--check exits 1 when (1) or (3) fails. --strict exits 1 when any of (1) to (4)
fails. Exit 2 when an input is missing or unparseable: the result is unknown,
never reported as clean. Reads only; no network; no repository imports.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = "artifacts/publication/publication_claim_ledger.json"
DEFAULT_MANUSCRIPT_DIR = "artifacts/programme/paper/publication/manuscript"
ORPHAN_FILES = ("abstract.md", "results.md")
# Status kinds named in the ledger's `purpose` field. The ledger test asserts four
# of them and reserves UNSUPPORTED. No code owns this set; it is copied from prose.
TIER_SET = frozenset({"SUPPORTED", "NEGATIVE", "UNRESOLVED", "METHOD_ONLY", "UNSUPPORTED"})
CL_RE = re.compile(r"\bCL-\d+\b")
FIG_RE = re.compile(r"\bFig(?:ure)?s?\b|\bFig\d")
UNIT_RE = re.compile(
    r"\d[\d.]*[\s-]?(?:%|(?:k?Hz|ms|s|mV|mm|[µμ]m|nm|pA|nA|mM)(?![A-Za-z])"
    r"|(?:cells?|neurons?|seeds?|sites?|areas?|steps?|points?|conditions?|cases?"
    r"|trajectories|runs?|arms?|spikes?|edges?)\b)"
)
TRACE_BESIDE = Path("results_reconstruction") / "traceability" / "traceability_map.md"
TRACE_HEAD_RE = re.compile(r"^### \[P(\d+)\](?:\s*[–-]\s*\[P(\d+)\])?.*`\{([^}]*)\}`")
CL_RANGE_RE = re.compile(r"CL-(\d+)\.\.CL-(\d+)")


class InputError(Exception):
    """A required input is missing or unparseable, so the check is unknown."""


def resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def safe(text: object) -> str:
    return str(text).encode("ascii", "backslashreplace").decode("ascii")


def _read_lines(path: Path, label: str) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read {label} {path}: {exc}") from exc


def _load_json_dict(path: Path, label: str) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise InputError(f"{label} {path} must be a JSON object")
    return doc


def _contained_repo_path(rel_path: str, repo_root: Path) -> Path | None:
    if not rel_path or "\x00" in rel_path:
        return None
    norm = rel_path.replace("\\", "/")
    if Path(rel_path).is_absolute() or norm.startswith("/") or PureWindowsPath(rel_path).drive:
        return None
    if ".." in norm.split("/"):
        return None
    try:
        root_res = repo_root.resolve()
        candidate = (repo_root / rel_path).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_relative_to(root_res):
        return None
    return candidate


def load_ledger(path: Path) -> list[dict]:
    doc = _load_json_dict(path, "ledger")
    rows = doc.get("ledger")
    if not isinstance(rows, list) or not rows:
        raise InputError(f"ledger {path} has no non-empty 'ledger' list")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("claim_id"), str):
            raise InputError(f"ledger row {index} has no string claim_id")
    return rows


def paragraphs(lines: list[str]):
    """Yield (first line number, joined text) for runs of non-blank, non-heading lines."""
    buf: list[str] = []
    start = 0
    for number, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text or text.startswith("#"):
            if buf:
                yield start, " ".join(buf)
                buf = []
            continue
        if not buf:
            start = number
        buf.append(text)
    if buf:
        yield start, " ".join(buf)


def load_trace(path: Path) -> tuple[dict[int, list[str]], list[tuple[str, int]]]:
    """(section number in "## " order of results.md -> its CL ids, [(CL id, map line)])."""
    lines = _read_lines(path, "trace map")
    sections: dict[int, list[str]] = {}
    citations: list[tuple[str, int]] = []
    for number, line in enumerate(lines, start=1):
        match = TRACE_HEAD_RE.match(line)
        if not match:
            continue
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if last < first:
            raise InputError(f"trace map {path}:{number} has inverted section range [P{first}]-[P{last}]")
        tags = match.group(3)
        ids: list[str] = []
        for a_s, b_s in CL_RANGE_RE.findall(tags):
            a, b = int(a_s), int(b_s)
            if b < a:
                raise InputError(f"trace map {path}:{number} has inverted claim range CL-{a_s}..CL-{b_s}")
            ids.extend(f"CL-{n:02d}" for n in range(a, b + 1))
        ids += CL_RE.findall(CL_RANGE_RE.sub("", tags))
        citations += [(cid, number) for cid in ids]
        for section in range(first, last + 1):
            if section in sections:
                raise InputError(f"trace map {path}:{number} duplicates section [P{section}]")
            sections[section] = ids
    if not sections:
        raise InputError(f"trace map {path} labels no section")
    return sections, citations


def section_of(lines: list[str]) -> list[int]:
    """For each line, how many "## " headings precede or start it."""
    out, count = [], 0
    for raw in lines:
        if raw.startswith("## "):
            count += 1
        out.append(count)
    return out


def scan(ledger_path: Path, manuscript_dir: Path, trace_path: Path | None = None) -> dict:
    rows = load_ledger(ledger_path)
    if not manuscript_dir.is_dir():
        raise InputError(f"manuscript dir {manuscript_dir} does not exist")
    md_files = sorted(manuscript_dir.glob("*.md"))
    if not md_files:
        raise InputError(f"no .md files in {manuscript_dir}")
    for name in ORPHAN_FILES:
        if not (manuscript_dir / name).is_file():
            raise InputError(f"orphan-check file {name} missing from {manuscript_dir}")

    if trace_path is None and (manuscript_dir.parent / TRACE_BESIDE).is_file():
        trace_path = manuscript_dir.parent / TRACE_BESIDE
    trace: dict[int, list[str]] = {}
    known = {row["claim_id"] for row in rows}
    cited: dict[str, list[tuple[str, int]]] = {}
    if trace_path is not None:
        trace, citations = load_trace(trace_path)
        results_lines = _read_lines(manuscript_dir / "results.md", "manuscript file")
        n_sections = sum(raw.startswith("## ") for raw in results_lines)
        if max(trace) > n_sections:
            raise InputError(
                f"trace map {trace_path} names P{max(trace)}; results.md has {n_sections} sections"
            )
        for cid, number in citations:
            cited.setdefault(cid, []).append((trace_path.name, number))
    for md in md_files:
        lines = _read_lines(md, "manuscript file")
        for number, line in enumerate(lines, start=1):
            for match in CL_RE.finditer(line):
                cited.setdefault(match.group(), []).append((md.name, number))

    cited_not_in_ledger = [
        {"id": cid, "file": name, "line": number}
        for cid in sorted(cited)
        if cid not in known
        for name, number in cited[cid]
    ]
    uncited = [
        {"id": row["claim_id"], "manuscript_destination": row.get("manuscript_destination")}
        for row in rows
        if row["claim_id"] not in cited
    ]
    status_outside = [
        {"id": row["claim_id"], "status": row.get("status")}
        for row in rows
        if not (isinstance(row.get("status"), str) and row.get("status") in TIER_SET)
    ]

    orphans = []
    examined = 0
    for name in ORPHAN_FILES:
        lines = _read_lines(manuscript_dir / name, "orphan-check file")
        sections = section_of(lines)
        file_paragraphs = 0
        for number, text in paragraphs(lines):
            file_paragraphs += 1
            examined += 1
            reasons = []
            if FIG_RE.search(text):
                reasons.append("figure")
            if UNIT_RE.search(text):
                reasons.append("number_with_unit")
            mapped = name == "results.md" and trace.get(sections[number - 1])
            if reasons and not CL_RE.search(text) and not mapped:
                orphans.append(
                    {"file": name, "line": number, "reasons": reasons, "excerpt": text[:100]}
                )
        if file_paragraphs == 0:
            raise InputError(f"orphan-check file {name} has no paragraphs in {manuscript_dir}")

    observed = Counter(safe(row.get("status")) for row in rows)
    return {
        "ledger": str(ledger_path),
        "manuscript_dir": str(manuscript_dir),
        "trace": str(trace_path) if trace_path is not None else None,
        "examined": {
            "ledger_rows": len(rows),
            "cited_ids_distinct": len(cited),
            "manuscript_files": len(md_files),
            "orphan_paragraphs": examined,
            "trace_sections": len(trace),
        },
        "observed_statuses": dict(observed),
        "tier_set": sorted(TIER_SET),
        "cited_not_in_ledger": cited_not_in_ledger,
        "uncited_ledger_ids": uncited,
        "status_outside_tier": status_outside,
        "orphan_candidates": orphans,
        "counts": {
            "cited_not_in_ledger": len(cited_not_in_ledger),
            "uncited_ledger_ids": len(uncited),
            "status_outside_tier": len(status_outside),
            "orphan_candidates": len(orphans),
        },
    }


def failed_checks(counts: dict, check: bool, strict: bool) -> list[str]:
    failed: list[str] = []
    if check or strict:
        failed += [k for k in ("cited_not_in_ledger", "status_outside_tier") if counts[k]]
    if strict:
        failed += [k for k in ("uncited_ledger_ids", "orphan_candidates") if counts[k]]
    return failed


def print_text(report: dict) -> None:
    ex = report["examined"]
    print(f"ledger: {report['ledger']} ({ex['ledger_rows']} rows)")
    print(
        f"manuscript: {report['manuscript_dir']} ({ex['manuscript_files']} files, "
        f"{ex['cited_ids_distinct']} distinct CL ids cited)"
    )
    print(f"trace map: {report['trace'] or 'none'} ({ex['trace_sections']} results.md sections mapped)")
    observed = ", ".join(f"{k}={v}" for k, v in sorted(report["observed_statuses"].items()))
    print(f"observed statuses: {observed}")
    print(f"tier set (declared): {', '.join(report['tier_set'])}")
    print(f"(1) cited ids not in ledger: {report['counts']['cited_not_in_ledger']}")
    for item in report["cited_not_in_ledger"]:
        print(f"    {item['file']}:{item['line']}  {item['id']}")
    print(f"(2) uncited ledger ids: {report['counts']['uncited_ledger_ids']}")
    for item in report["uncited_ledger_ids"]:
        print(f"    {item['id']}  manuscript_destination: {safe(item['manuscript_destination'])}")
    print(f"(3) status outside tier set: {report['counts']['status_outside_tier']}")
    for item in report["status_outside_tier"]:
        print(f"    {item['id']}  status={safe(item['status'])}")
    print(f"(4) orphan candidates (abstract.md, results.md): {report['counts']['orphan_candidates']}")
    for item in report["orphan_candidates"]:
        reasons = ",".join(item["reasons"])
        print(f"    {item['file']}:{item['line']}  [{reasons}]  {safe(item['excerpt'])}")
    c = report["counts"]
    print(
        f"COUNTS cited_not_in_ledger={c['cited_not_in_ledger']} "
        f"uncited_ledger_ids={c['uncited_ledger_ids']} "
        f"status_outside_tier={c['status_outside_tier']} "
        f"orphan_candidates={c['orphan_candidates']}"
    )


V2_FIELDS = ("reproduced_at", "at_head", "controls", "verdict_history")


def build_v2_view(ledger_path: Path) -> dict:
    """Build a schema-v2 projection over publication_claim_ledger.json and validate v2 fields."""
    rows = load_ledger(ledger_path)
    projected = []
    qualified_count = 0
    for row in rows:
        cid = row["claim_id"]
        present = [k for k in V2_FIELDS if k in row]
        if present:
            missing = [k for k in V2_FIELDS if k not in row]
            if missing:
                raise InputError(f"{cid}: partial schema-v2 metadata missing {missing}")
            if not isinstance(row["reproduced_at"], str) or not row["reproduced_at"].strip():
                raise InputError(f"{cid}: reproduced_at must be a non-empty string")
            if not isinstance(row["at_head"], bool):
                raise InputError(f"{cid}: at_head must be a boolean")
            if not isinstance(row["controls"], list) or not row["controls"]:
                raise InputError(f"{cid}: controls must be a non-empty list")
            if not isinstance(row["verdict_history"], list) or not row["verdict_history"]:
                raise InputError(f"{cid}: verdict_history must be a non-empty list")
            qualified_count += 1
        projected.append(
            {
                "claim_id": cid,
                "status": row.get("status"),
                "v2_qualified": bool(present),
                "reproduced_at": row.get("reproduced_at"),
                "at_head": row.get("at_head"),
                "controls": row.get("controls") if present else ([row["null_or_control"]] if row.get("null_or_control") else []),
                "verdict_history": row.get("verdict_history") if present else [row.get("status")],
                "evidence_artifacts": row.get("evidence_artifacts", []),
                "manuscript_destination": row.get("manuscript_destination"),
            }
        )
    return {
        "schema": "jaxfne.publication.claim_ledger.v2_view",
        "ledger": str(ledger_path),
        "total_rows": len(rows),
        "qualified_v2_rows": qualified_count,
        "rows": projected,
    }


def _normalize_ledger_locators(raw_path: str, repo_root: Path) -> list[str]:
    """Normalize #fragment and fig0* globs into existing repo-relative locators inside repo_root."""
    base = raw_path.split("#", 1)[0]
    if not base or "\x00" in base:
        return []
    norm = base.replace("\\", "/")
    if Path(base).is_absolute() or norm.startswith("/") or PureWindowsPath(base).drive:
        return []
    if ".." in norm.split("/"):
        return []
    if "*" in base:
        root_res = repo_root.resolve()
        try:
            matches = sorted(repo_root.glob(base))
        except (OSError, ValueError):
            return []
        out: list[str] = []
        for m in matches:
            try:
                m_res = m.resolve()
            except (OSError, ValueError):
                continue
            if m_res.is_relative_to(root_res) and m_res.is_file():
                out.append(f"repo:{m.relative_to(repo_root).as_posix()}")
        return out
    candidate = _contained_repo_path(base, repo_root)
    return [f"repo:{base}"] if candidate is not None and candidate.is_file() else []


def _ast_watched_paths(rel_paths: list[str], repo_root: Path) -> list[str]:
    """Derive watched jaxfne/* source paths via AST import closure of test/script files."""
    import ast

    watched: set[str] = set()
    for rel in rel_paths:
        p = _contained_repo_path(rel, repo_root)
        if p is None or not p.is_file() or p.suffix != ".py":
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("jaxfne"):
                        mod = alias.name.replace(".", "/")
                        for cand in (f"{mod}.py", f"{mod}/__init__.py"):
                            if (repo_root / cand).is_file():
                                watched.add(cand)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("jaxfne"):
                mod = node.module.replace(".", "/")
                for cand in (f"{mod}.py", f"{mod}/__init__.py"):
                    if (repo_root / cand).is_file():
                        watched.add(cand)
                for alias in node.names:
                    sub = f"{mod}/{alias.name}.py"
                    if (repo_root / sub).is_file():
                        watched.add(sub)
    return sorted(watched)


def _git_head_and_changed(repo_root: Path, base_shas: set[str]) -> tuple[str, dict[str, dict]]:
    import subprocess

    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=8", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "HEAD", {}
    vc: dict[str, dict] = {}
    for sha in sorted(base_shas):
        if not sha or sha == head:
            continue
        try:
            changed = subprocess.check_output(
                ["git", "-C", str(repo_root), "diff", "--name-only", f"{sha}..HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).splitlines()
        except (OSError, subprocess.CalledProcessError):
            continue
        vc[f"{head}@{sha}"] = {"base_version": sha, "changed_paths": [c for c in changed if c.strip()]}
    return head, vc


def build_ontology_graph(
    ledger_path: Path,
    *,
    atlas_path: Path | None = None,
    replications_path: Path | None = None,
    repo_root: Path = ROOT,
) -> dict:
    """Project existing read-only JaxFNE ledgers/receipts into an OCMA ontology graph."""
    rows = load_ledger(ledger_path)
    atlas_p = atlas_path if atlas_path is not None else repo_root / "artifacts/programme/coverage/atlas_coverage.json"
    repl_p = replications_path if replications_path is not None else repo_root / "dashboard/data/replications.json"

    propositions: list[dict] = []
    evidence: list[dict] = []
    artifacts: list[dict] = []
    relations: list[dict] = []
    current_versions: dict[str, str] = {}
    ev_seen: set[str] = set()
    art_seen: set[str] = set()
    base_shas: set[str] = set()

    def _add_ev(eid: str, summary: str, locs: list[str]) -> None:
        if eid not in ev_seen and locs:
            ev_seen.add(eid)
            evidence.append({"id": eid, "summary": summary, "locators": locs})

    def _add_art(aid: str, summary: str, locs: list[str]) -> None:
        if aid not in art_seen and locs:
            art_seen.add(aid)
            artifacts.append({"id": aid, "summary": summary, "locators": locs})

    head_sha = "HEAD"
    # Collect pinned SHAs first
    for row in rows:
        if isinstance(row.get("reproduced_at"), str) and row["reproduced_at"].strip():
            base_shas.add(row["reproduced_at"].strip())
    if not repl_p.is_file():
        raise InputError(f"missing replications file {repl_p}")
    repl_data = _load_json_dict(repl_p, "replications")
    raw_entries = repl_data.get("entries") if "entries" in repl_data else repl_data.get("papers")
    if raw_entries is None:
        raw_entries = []
    if not isinstance(raw_entries, list) or not all(isinstance(e, dict) for e in raw_entries):
        raise InputError(f"replications {repl_p} must hold a list of entry objects")
    repl_entries: list[dict] = raw_entries
    for entry in repl_entries:
        lsha = (entry.get("lane") or {}).get("sha")
        if isinstance(lsha, str) and lsha.strip():
            base_shas.add(lsha.strip())
    head_sha, version_changes = _git_head_and_changed(repo_root, base_shas)

    for row in rows:
        cid = row["claim_id"]
        if not isinstance(row.get("claim"), str):
            raise InputError(f"ledger row {cid} has no string claim")
        status = row.get("status", "UNSUPPORTED")
        ver = str(row.get("reproduced_at") or "0.4.17")
        eval_ver = f"{head_sha}@{ver}" if f"{head_sha}@{ver}" in version_changes else ver
        raw_locs = list(row.get("evidence_artifacts") or [])
        norm_locs: list[str] = []
        rel_files: list[str] = []
        for rl in raw_locs:
            for nl in _normalize_ledger_locators(rl, repo_root):
                if nl not in norm_locs:
                    norm_locs.append(nl)
                    rel_files.append(nl[len("repo:") :])
        watched = _ast_watched_paths(rel_files, repo_root)
        prop_d: dict = {"id": cid, "statement": row["claim"], "version": ver}
        if watched:
            prop_d["watched_paths"] = watched
        if status == "METHOD_ONLY":
            prop_d["required_domain"] = ["representational"]
        propositions.append(prop_d)
        current_versions[cid] = eval_ver

        if norm_locs:
            eid, aid = f"E_{cid}", f"V_{cid}"
            _add_ev(eid, f"Ledger evidence for {cid}", norm_locs)
            _add_art(aid, f"Ledger artifact for {cid}", norm_locs)
            if status == "NEGATIVE":
                relations.append({
                    "type": "Contradicts",
                    "source": eid,
                    "target": cid,
                    "assumptions": str(row.get("evidence_regime", "ledger")),
                    "method": str(row.get("statistical_validation", "ledger_check")),
                    "version": ver,
                })
            elif status in ("SUPPORTED", "METHOD_ONLY"):
                relations.append({
                    "type": "Supports",
                    "source": eid,
                    "target": cid,
                    "assumptions": str(row.get("evidence_regime", "ledger")),
                    "method": str(row.get("statistical_validation", "ledger_check")),
                    "version": ver,
                })
                q_edge: dict = {
                    "type": "Qualifies",
                    "source": aid,
                    "target": cid,
                    "domain": str(row.get("evidence_regime", "ledger")),
                    "tolerance": str(row.get("quantitative_result", "pinned")),
                    "outcome": "PASS",
                    "version": ver,
                }
                if status == "METHOD_ONLY":
                    q_edge["domain_tags"] = ["representational"]
                relations.append(q_edge)

    if not atlas_p.is_file():
        raise InputError(f"missing atlas coverage file {atlas_p}")
    atlas = _load_json_dict(atlas_p, "atlas coverage")
    reqs = atlas.get("requirements", [])
    if not isinstance(reqs, list) or not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in reqs):
        raise InputError(f"atlas coverage {atlas_p} must hold a list of requirement objects with string id")
    for req in reqs:
        rid = req["id"]
        st = req.get("state", "PLANNED")
        ev_rel = req.get("evidence")
        locs = _normalize_ledger_locators(ev_rel, repo_root) if isinstance(ev_rel, str) else []
        watched = _ast_watched_paths([nl[len("repo:") :] for nl in locs], repo_root)
        prop_d = {"id": rid, "statement": req.get("requirement", rid), "version": str(req.get("release", "0.5.5"))}
        if watched:
            prop_d["watched_paths"] = watched
        if st == "OUT_OF_SCOPE":
            prop_d["required_domain"] = ["in_scope"]
        propositions.append(prop_d)
        current_versions[rid] = prop_d["version"]
        if locs and st in ("VALIDATED", "CANONICAL", "SUPPORTED"):
            eid, aid = f"E_{rid}", f"V_{rid}"
            _add_ev(eid, f"Atlas evidence for {rid}", locs)
            _add_art(aid, f"Atlas artifact for {rid}", locs)
            relations.append({
                "type": "Supports", "source": eid, "target": rid,
                "assumptions": "atlas_coverage", "method": str(req.get("capability", "atlas")), "version": prop_d["version"],
            })
            relations.append({
                "type": "Qualifies", "source": aid, "target": rid,
                "domain": str(req.get("sim", "all")), "tolerance": "atlas_gate", "outcome": "PASS", "version": prop_d["version"],
            })

    repl_prop_seen: set[str] = set()
    for entry_idx, entry in enumerate(repl_entries):
        eid_base = entry.get("id") or entry.get("name") or f"entry_{entry_idx}"
        lsha = str((entry.get("lane") or {}).get("sha") or head_sha)
        eval_ver = f"{head_sha}@{lsha}" if f"{head_sha}@{lsha}" in version_changes else lsha
        entry_ev = entry.get("evidence") or {}
        entry_path = entry_ev.get("path") if isinstance(entry_ev, dict) else None
        for crit_idx, crit in enumerate(entry.get("criteria") or []):
            cid = f"REPL:{eid_base}:{crit.get('id')}"
            if cid in repl_prop_seen:
                cid = f"{cid}#{crit_idx}"
            repl_prop_seen.add(cid)
            verdict = str(crit.get("verdict", "UNSCORED")).upper()
            crit_ev = crit.get("evidence") or {}
            ev_path = crit_ev.get("path") if isinstance(crit_ev, dict) else entry_path
            locs = _normalize_ledger_locators(ev_path, repo_root) if isinstance(ev_path, str) else []
            watched = _ast_watched_paths([nl[len("repo:") :] for nl in locs], repo_root)
            prop_d = {
                "id": cid,
                "statement": str(crit.get("claim") or crit.get("name") or cid),
                "version": lsha,
            }
            if watched:
                prop_d["watched_paths"] = watched
            propositions.append(prop_d)
            current_versions[cid] = eval_ver
            if locs and verdict in ("PASS", "FAIL"):
                evid_id, art_id = f"E_{cid}", f"V_{cid}"
                _add_ev(evid_id, f"Replication receipt for {cid}", locs)
                _add_art(art_id, f"Replication artifact for {cid}", locs)
                if verdict == "FAIL":
                    relations.append({
                        "type": "Contradicts", "source": evid_id, "target": cid,
                        "assumptions": "prereg_criterion", "method": "replication_scorer", "version": lsha,
                    })
                else:
                    relations.append({
                        "type": "Supports", "source": evid_id, "target": cid,
                        "assumptions": "prereg_criterion", "method": "replication_scorer", "version": lsha,
                    })
                    relations.append({
                        "type": "Qualifies", "source": art_id, "target": cid,
                        "domain": str(eid_base), "tolerance": str(crit.get("value", "scored")), "outcome": "PASS", "version": lsha,
                    })

    return {
        "case": "JaxFNE zero-registry projection (ledger + atlas + replications)",
        "current_versions": current_versions,
        "version_changes": version_changes,
        "propositions": propositions,
        "evidence": evidence,
        "artifacts": artifacts,
        "relations": relations,
    }


def validate_ontology_projection(graph: dict, repo_root: Path = ROOT) -> dict:
    """Validate projected graph using OCMA's ontology_graph if available, else local locator/cycle checks."""
    ocma_og = repo_root.parent / "ocma" / "tools" / "ontology_graph.py"
    if ocma_og.is_file():
        import importlib.util

        spec = importlib.util.spec_from_file_location("ocma_ontology_graph", ocma_og)
        if spec is None or spec.loader is None:
            raise InputError(f"Could not load {ocma_og}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("ocma_ontology_graph", mod)
        spec.loader.exec_module(mod)
        return mod.evaluate_report(graph, repo_root)
    # Standalone fallback for isolated clones without sibling ocma/
    prop_ids = [p["id"] for p in graph["propositions"]]
    ev_ids = [e["id"] for e in graph["evidence"]]
    art_ids = [a["id"] for a in graph["artifacts"]]
    all_ids = [*prop_ids, *ev_ids, *art_ids]
    if len(set(all_ids)) != len(all_ids):
        raise InputError("Duplicate entity id in projected ontology graph")
    id_set = set(all_ids)
    resolved_root = repo_root.resolve()
    for ent in (*graph["evidence"], *graph["artifacts"]):
        for loc in ent["locators"]:
            p = (repo_root / loc[len("repo:") :]).resolve()
            if not p.is_relative_to(resolved_root) or not p.is_file():
                raise InputError(f"Unresolved or out-of-root locator {loc}")
    deps: dict[str, list[str]] = {}
    for rel in graph["relations"]:
        src, tgt = rel.get("source"), rel.get("target")
        if src not in id_set or tgt not in id_set:
            raise InputError(f"Dangling relation endpoint: {src} -> {tgt}")
        if rel.get("type") == "DependsOn":
            deps.setdefault(src, []).append(tgt)
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> None:
        if node in visiting:
            raise InputError(f"Cycle detected in DependsOn at {node}")
        if node in visited:
            return
        visiting.add(node)
        for nxt in deps.get(node, ()):
            _dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for pid in prop_ids:
        _dfs(pid)
    return {
        "ok": True,
        "structural_valid": True,
        "semantic_truth_certified": False,
        "epistemic_scope_note": "Structural claim-graph validity only; does not establish scientific truth.",
        "statuses": {p["id"]: "PROJECTED" for p in graph["propositions"]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check manuscript CL citations against the ledger")
    parser.add_argument("--ledger", default=DEFAULT_LEDGER, help="path to the claim ledger JSON")
    parser.add_argument(
        "--manuscript-dir", default=DEFAULT_MANUSCRIPT_DIR, help="directory of manuscript .md files"
    )
    parser.add_argument(
        "--trace", default=None, help="traceability map for results.md (default: the one beside the manuscript)"
    )
    parser.add_argument("--check", action="store_true", help="exit 1 when (1) or (3) fails")
    parser.add_argument("--strict", action="store_true", help="exit 1 when any of (1) to (4) fails")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--emit-v2-view",
        action="store_true",
        help="validate v2 metadata and emit a schema-v2 projection JSON to stdout",
    )
    parser.add_argument(
        "--emit-ontology-graph",
        action="store_true",
        help="project ledger+atlas+replications into an OCMA ontology graph JSON to stdout",
    )
    parser.add_argument(
        "--check-ontology-graph",
        action="store_true",
        help="validate the projected OCMA ontology graph and exit 1 on failure",
    )
    args = parser.parse_args(argv)

    if args.emit_v2_view:
        try:
            view = build_v2_view(resolve(args.ledger))
        except InputError as exc:
            print(f"check_manuscript_claims: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(view, indent=2))
        return 0

    if args.emit_ontology_graph or args.check_ontology_graph:
        try:
            graph = build_ontology_graph(resolve(args.ledger), repo_root=ROOT)
            report = validate_ontology_projection(graph, repo_root=ROOT)
        except InputError as exc:
            print(f"check_manuscript_claims: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"check_manuscript_claims: ontology projection failed: {exc}", file=sys.stderr)
            return 1
        if args.emit_ontology_graph:
            print(json.dumps({"graph": graph, "report": report}, indent=2))
            if not args.check_ontology_graph:
                return 0
        else:
            counts = dict(sorted(Counter(report["statuses"].values()).items()))
            print(json.dumps({
                "ok": report["ok"],
                "structural_valid": report["structural_valid"],
                "semantic_truth_certified": report["semantic_truth_certified"],
                "propositions": len(graph["propositions"]),
                "relations": len(graph["relations"]),
                "status_counts": counts,
            }))
        return 0 if report.get("ok") else 1

    try:
        trace = resolve(args.trace) if args.trace else None
        report = scan(resolve(args.ledger), resolve(args.manuscript_dir), trace)
    except InputError as exc:
        print(f"check_manuscript_claims: {exc}", file=sys.stderr)
        return 2

    mode = "strict" if args.strict else "check" if args.check else "report"
    failed = failed_checks(report["counts"], args.check, args.strict)
    report["mode"] = mode
    report["failed"] = failed
    report["exit_code"] = 1 if failed else 0
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_text(report)
        print(f"mode={mode} failed={','.join(failed) or 'none'} exit={report['exit_code']}")
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
