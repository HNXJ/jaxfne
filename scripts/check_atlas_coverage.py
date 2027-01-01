"""Coverage check for artifacts/programme/coverage/atlas_coverage.json (0.5.1 ATLAS item 8b).

Validates: schema tag, unique well-formed IDs, release values, states,
sim/ID consistency; every non-PLANNED row must name an evidence path that
exists (relative to the repo root). A row owned by a release listed in
``sealed_releases`` may not stay PLANNED; a candidate row there is reported
as a warning instead, since only the human can promote it or mark it
OUT_OF_SCOPE. Read-only over the JSON: never edits it (dispatcher-only file).

Usage: PYTHONPATH=. python scripts/check_atlas_coverage.py [--check]
       [--coverage PATH] [--root PATH]
Exit 0 when valid, 1 otherwise. Runs in CI; every later seal uses it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

SCHEMA_TAG = "jaxfne.atlas_coverage.v1"
KNOWN_STATES = ("PLANNED", "SUPPORTED", "VALIDATED", "CANONICAL", "OUT_OF_SCOPE")
REQUIRED_FIELDS = (
    "id",
    "sim",
    "requirement",
    "capability",
    "release",
    "candidate",
    "evidence",
    "state",
)
ID_RE = re.compile(r"AT-\d{2}-R\d+$")
RELEASE_RE = re.compile(r"0\.5\.[1-5](-0\.5\.[1-5])?$")
SIM_RE = re.compile(r"S([1-9]|10)$")


def _valid_release(rel: object) -> bool:
    if not isinstance(rel, str) or not RELEASE_RE.fullmatch(rel):
        return False
    if "-" in rel:
        start, end = rel.split("-", 1)
        start_v = tuple(int(p) for p in start.split("."))
        end_v = tuple(int(p) for p in end.split("."))
        return start_v < end_v
    return True


def _resolve_evidence(ev: str, root: pathlib.Path) -> tuple[pathlib.Path | None, str | None]:
    if "\x00" in ev:
        return None, "contains NUL byte"
    pure = pathlib.PurePosixPath(ev.replace("\\", "/"))
    if (
        pathlib.Path(ev).is_absolute()
        or pure.is_absolute()
        or (len(ev) >= 2 and ev[1] == ":")
    ):
        return None, "must be a relative path"
    if ".." in pure.parts or pure.parts == (".",) or not pure.parts:
        return None, "must be a safe relative path without '..' or '.'"
    root_resolved = root.resolve()
    target = (root / ev).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        return None, "escapes repository root"
    return target, None


def _reject_dups(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token!r}")


def _load_json_strict(path: pathlib.Path) -> object:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_dups,
        parse_constant=_reject_constant,
    )


def _check_doc(
    doc: object,
    coverage_path: pathlib.Path,
    root: pathlib.Path,
    warnings: list[str],
) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        return [f"{coverage_path}: JSON root must be an object, got {type(doc).__name__}"]

    if doc.get("schema") != SCHEMA_TAG:
        errors.append(f"schema tag must be {SCHEMA_TAG!r}, got {doc.get('schema')!r}")
    if not isinstance(doc.get("states"), dict) or set(doc["states"]) != set(KNOWN_STATES):
        errors.append(f"states table must define exactly {list(KNOWN_STATES)}")
    if not doc.get("seal_rule"):
        errors.append("missing seal_rule")

    sealed = doc.get("sealed_releases", [])
    if not isinstance(sealed, list) or not all(_valid_release(r) for r in sealed):
        errors.append(f"sealed_releases must be a list of releases, got {sealed!r}")
        sealed = []

    rows = doc.get("requirements")
    if not isinstance(rows, list) or not rows:
        return errors + ["requirements must be a non-empty list"]

    seen: set[str] = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"row[{i}]: not an object")
            continue
        raw_id = row.get("id")
        where = raw_id if isinstance(raw_id, str) else f"row[{i}]"
        missing = [f for f in REQUIRED_FIELDS if f not in row]
        if missing:
            errors.append(f"{where}: missing fields {missing}")
            continue

        rid = row["id"]
        if not isinstance(rid, str):
            errors.append(f"{where}: bad id {rid!r} (want AT-0n-R<k>)")
            label = where
        else:
            label = rid
            if not ID_RE.fullmatch(rid):
                errors.append(f"{label}: bad id {rid!r} (want AT-0n-R<k>)")
            if rid in seen:
                errors.append(f"{label}: duplicate id")
            seen.add(rid)

        sim = row["sim"]
        num = rid.split("-")[1] if isinstance(rid, str) and "-" in rid else None
        if num == "00":
            if sim != "all":
                errors.append(f"{label}: AT-00 row must have sim 'all', got {sim!r}")
        elif isinstance(sim, str) and SIM_RE.fullmatch(sim):
            if num is not None and sim != f"S{int(num)}":
                errors.append(f"{label}: sim {sim!r} inconsistent with id number {num}")
        else:
            errors.append(f"{label}: bad sim {sim!r} (want 'all' or S1..S10)")

        if not _valid_release(row["release"]):
            errors.append(f"{label}: bad release {row['release']!r}")
        if not isinstance(row["state"], str) or row["state"] not in KNOWN_STATES:
            errors.append(f"{label}: bad state {row['state']!r}")
        if not isinstance(row["candidate"], bool):
            errors.append(f"{label}: candidate must be bool, got {row['candidate']!r}")
        if not isinstance(row["requirement"], str) or not row["requirement"].strip():
            errors.append(f"{label}: empty requirement")
        if not isinstance(row["capability"], str) or not row["capability"].strip():
            errors.append(f"{label}: empty capability")

        if (
            row["state"] == "PLANNED"
            and isinstance(row["release"], str)
            and row["release"] in sealed
        ):
            msg = f"{label}: PLANNED in sealed release {row['release']}"
            if row["candidate"] is True:
                warnings.append(msg + " (candidate: human promote or OUT_OF_SCOPE)")
            else:
                errors.append(msg)

        ev = row["evidence"]
        if row["state"] == "PLANNED":
            if ev is not None:
                if not isinstance(ev, str):
                    errors.append(f"{label}: PLANNED evidence must be str or null, got {ev!r}")
                elif ev != "":
                    target, reason = _resolve_evidence(ev, root)
                    if target is None:
                        errors.append(f"{label}: PLANNED evidence {ev!r} invalid: {reason}")
                    elif not target.is_file():
                        errors.append(f"{label}: PLANNED evidence names a missing file {ev!r}")
        else:
            if not isinstance(ev, str) or not ev:
                errors.append(f"{label}: non-PLANNED row must name an evidence path")
            else:
                target, reason = _resolve_evidence(ev, root)
                if target is None:
                    errors.append(f"{label}: evidence path {ev!r} invalid: {reason}")
                elif not target.is_file():
                    errors.append(
                        f"{label}: evidence path does not exist or is not a file: {ev!r}"
                    )
    return errors


def check(
    coverage_path: pathlib.Path,
    root: pathlib.Path,
    warnings: list[str] | None = None,
) -> list[str]:
    """Return a list of error strings; empty means VALID.

    Candidate rows left PLANNED in a sealed release go to ``warnings``.
    """
    if warnings is None:
        warnings = []
    try:
        doc = _load_json_strict(coverage_path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return [f"cannot load {coverage_path}: {exc!r}"]
    return _check_doc(doc, coverage_path, root, warnings)


def summary(doc: dict) -> str:
    rows = doc.get("requirements", [])
    by_state: dict[str, int] = {}
    by_release: dict[str, int] = {}
    for row in rows:
        by_state[row["state"]] = by_state.get(row["state"], 0) + 1
        by_release[row["release"]] = by_release.get(row["release"], 0) + 1
    lines = [f"rows: {len(rows)}"]
    lines.append("by state: " + ", ".join(f"{k}={by_state[k]}" for k in sorted(by_state)))
    lines.append("by release: " + ", ".join(f"{k}={by_release[k]}" for k in sorted(by_release)))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate atlas_coverage.json")
    parser.add_argument(
        "--check", action="store_true", help="CI spelling: validate, exit code only"
    )
    parser.add_argument(
        "--coverage",
        default="artifacts/programme/coverage/atlas_coverage.json",
        help="path to atlas_coverage.json (repo-relative or absolute)",
    )
    parser.add_argument("--root", default=".", help="repo root for evidence paths")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root)
    coverage = pathlib.Path(args.coverage)
    if not coverage.is_absolute():
        coverage = root / coverage

    warnings: list[str] = []
    try:
        doc = _load_json_strict(coverage)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        errors = [f"cannot load {coverage}: {exc!r}"]
    else:
        errors = _check_doc(doc, coverage, root, warnings)
    for warn in warnings:
        print(f"warning: {warn}")
    if errors:
        print(f"atlas_coverage INVALID ({len(errors)} errors):")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("atlas_coverage VALID")
    if not args.check:
        print(summary(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
