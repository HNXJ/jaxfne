"""Ledger/coverage agreement check for artifacts/programme/coverage/claim_ledger_055.md (0.5.5 ATLAS, manuscript item 11).

The ledger's State and evidence-path columns are mechanically generated from
artifacts/programme/coverage/atlas_coverage.json and must never be hand-drifted. This
script reads both files and exits 0 only when every coverage id appears exactly
once in the ledger and each row's state and evidence path agree with the
coverage row (coverage evidence "" matches ledger `none`; non-empty evidence
matches the ledger cell with backticks stripped). Read-only over both files.

Usage: python scripts/check_claim_ledger_055.py [--ledger PATH] [--coverage PATH]
Exit 0 when valid, 1 otherwise. No network, no jaxfne import.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = "artifacts/programme/coverage/claim_ledger_055.md"
DEFAULT_COVERAGE = "artifacts/programme/coverage/atlas_coverage.json"
ROW_RE = re.compile(r"^\|\s*(AT-\d{2}-R\d+)\s*\|")
EMPTY_EVIDENCE = ("", "none", "n/a")
WORDING = frozenset(
    {
        "numerical test confirms",
        "model produced",
        "within specified tolerance",
        "tolerance comparison, failures kept",
        "under the tested conditions",
        "supported only",
        "do not promote",
    }
)


def parse_ledger(
    ledger_path: pathlib.Path,
) -> tuple[dict[str, tuple[str, str, str]], list[str]]:
    """Return {id: (state, evidence, wording)} and error strings for table-row defects.

    Evidence "" means the ledger names no path (`none` / `n/a`).
    """
    rows: dict[str, tuple[str, str, str]] = {}
    errors: list[str] = []
    try:
        text = ledger_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {}, [f"cannot load {ledger_path}: {exc!r}"]
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.startswith("|"):
            continue
        m = ROW_RE.match(line)
        if m is None:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rid = m.group(1)
        if len(cells) != 7:
            errors.append(f"{rid}: ledger row {lineno} has {len(cells)} cells, want 7")
            continue
        state, evidence_cell, wording = cells[3], cells[4], cells[6]
        if wording not in WORDING:
            errors.append(f"{rid}: wording {wording!r} is not a permitted class")
        if state == "OUT_OF_SCOPE" and wording != "do not promote":
            errors.append(f"{rid}: OUT_OF_SCOPE wording must be 'do not promote'")
        if state == "SUPPORTED" and wording != "supported only":
            errors.append(f"{rid}: SUPPORTED wording must be 'supported only'")
        ev_norm = evidence_cell.strip("`").strip()
        is_empty_ev = ev_norm.lower() in EMPTY_EVIDENCE
        if state == "PLANNED" and not is_empty_ev:
            errors.append(f"{rid}: PLANNED row names evidence {evidence_cell!r}")
        if state != "PLANNED" and is_empty_ev:
            errors.append(f"{rid}: non-PLANNED row names no evidence path")
        evidence = "" if is_empty_ev else evidence_cell.strip("`")
        if rid in rows:
            errors.append(f"{rid}: duplicate ledger row")
        rows[rid] = (state, evidence, wording)
    return rows, errors


def _reject_dups(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token!r}")


def check(ledger_path: pathlib.Path, coverage_path: pathlib.Path) -> list[str]:
    """Return a list of error strings; empty means the ledger agrees."""
    errors: list[str] = []
    try:
        doc = json.loads(
            coverage_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_dups,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return [f"cannot load {coverage_path}: {exc!r}"]
    if not isinstance(doc, dict):
        return [
            f"atlas_coverage.json: JSON root must be an object, got {type(doc).__name__}"
        ]
    coverage_rows = doc.get("requirements")
    if not isinstance(coverage_rows, list) or not coverage_rows:
        return ["atlas_coverage.json: requirements must be a non-empty list"]

    ledger_rows, ledger_errors = parse_ledger(ledger_path)
    errors.extend(ledger_errors)

    seen_ids: set[str] = set()
    for i, row in enumerate(coverage_rows):
        if not isinstance(row, dict):
            errors.append(f"row[{i}]: coverage row is not an object")
            continue
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            errors.append(f"row[{i}]: invalid coverage id {rid!r}")
            continue
        if rid in seen_ids:
            errors.append(f"{rid}: duplicate coverage row")
            continue
        seen_ids.add(rid)
        if rid not in ledger_rows:
            errors.append(f"{rid}: coverage row missing from ledger")
            continue
        state, evidence, _wording = ledger_rows[rid]
        want_state = row.get("state")
        if state != want_state:
            errors.append(f"{rid}: state {state!r} != coverage state {want_state!r}")
        want_ev_raw = row.get("evidence")
        if want_ev_raw is None:
            want_evidence = ""
        elif isinstance(want_ev_raw, str):
            want_evidence = want_ev_raw
        else:
            errors.append(f"{rid}: coverage evidence must be str or null, got {want_ev_raw!r}")
            continue
        if evidence != want_evidence:
            errors.append(f"{rid}: evidence {evidence!r} != coverage evidence {want_evidence!r}")

    for rid in ledger_rows:
        if rid not in seen_ids:
            errors.append(f"{rid}: ledger row not present in coverage")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check claim_ledger_055.md against atlas_coverage.json"
    )
    parser.add_argument(
        "--ledger", default=REPO_ROOT / DEFAULT_LEDGER, help="path to the ledger markdown"
    )
    parser.add_argument(
        "--coverage", default=REPO_ROOT / DEFAULT_COVERAGE, help="path to atlas_coverage.json"
    )
    args = parser.parse_args(argv)
    ledger = pathlib.Path(args.ledger)
    coverage = pathlib.Path(args.coverage)

    errors = check(ledger, coverage)
    if errors:
        print(f"claim_ledger_055 INVALID ({len(errors)} mismatches):")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        "claim_ledger_055 VALID: every coverage id appears once; "
        "states, evidence paths, and wording classes agree"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())